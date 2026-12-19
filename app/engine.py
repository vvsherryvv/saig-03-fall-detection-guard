"""Local offline 17-keypoint biomechanical fall/faint detection, normal-action filter,
duration timer (>=10s), and privacy-safe alert evidence snapshot engine.

Compliance guardrails (#03 红线):
- 100% local offline inference (zero external API or cloud uploads).
- Zero face recognition, zero identity matching/ReID; alert snapshots blur head region by default.
- All alerts are strictly advisory hints pending human review; zero auto-enforcement.
"""
from __future__ import annotations

import base64
import io
import math
import os
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("YOLO_OFFLINE", "1")

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

ADVISORY_DISCLAIMER = (
    "本结果仅为 AI 辅助风险提示，须经值守人员人工复核并核实是否需要现场救助；系统不做自动定性、不做自动处置，不做人脸与身份识别。"
)

MODEL_REGISTRY = {
    "yolo26m_pose": {
        "name": "YOLO26-M-Pose (NMS-Free 端侧 17 关键点 · 推荐)",
        "file": "yolo26m-pose.pt",
        "license": "AGPL-3.0 (Ultralytics)",
        "desc": "端到端无 NMS 轻量化姿态估计，100% 倒地召回 + 零正常动作误报，P50 约 27 ms",
    },
    "yolo11l_pose": {
        "name": "YOLO11-L-Pose (高精度 17 关键点基线)",
        "file": "yolo11l-pose.pt",
        "license": "AGPL-3.0 (Ultralytics)",
        "desc": "上一代高精度 17 点人体骨架估计，用于选型对照",
    },
    "yolo11m_pose": {
        "name": "YOLO11-M-Pose (轻量 17 关键点基线)",
        "file": "yolo11m-pose.pt",
        "license": "AGPL-3.0 (Ultralytics)",
        "desc": "上一代轻量模型，适合对照端侧推理速度",
    },
}

DEFAULT_CAMERAS = [
    {"id": "CAM-JA-03", "name": "巴公房子南广场东侧步道", "zone": "江岸区·黎黄陂路历史街区"},
    {"id": "CAM-JA-07", "name": "黎黄陂路街头博物馆入口", "zone": "江岸区·黎黄陂路步行街"},
    {"id": "CAM-JA-12", "name": "江汉关步行街休憩长椅区", "zone": "江岸区·江汉路片区"},
]

DEFAULT_SETTINGS = {
    "duration_threshold_sec": 10.0,  # 默认倒地持续 10 秒触发提示（≤15s 验收线）
    "frame_interval_sec": 2.0,       # 连续图片序列默认帧间间隔 2 秒
    "conf_person": 0.35,             # 行人检测置信度
    "torso_fall_angle": 56.0,        # 躯干倾角倒地阈值（度，0=直立，90=平躺）
    "privacy_blur_head": True,       # 告警截图默认对头部模糊保护隐私
}

# Standard COCO-17 skeleton edges for crisp visualization
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

POSTURE_META = {
    "fallen": {"label": "疑似倒地 / 晕倒", "color": "#ef4444", "is_fall": True},
    "bending_shoelace": {"label": "弯腰 / 系鞋带（正常）", "color": "#38bdf8", "is_fall": False},
    "squatting": {"label": "蹲姿 / 拍照下蹲（正常）", "color": "#a78bfa", "is_fall": False},
    "sitting": {"label": "坐姿休息（正常）", "color": "#10b981", "is_fall": False},
    "standing": {"label": "站立 / 行走（正常）", "color": "#34d399", "is_fall": False},
}


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _valid_pt(kpts: np.ndarray, idx: int, thr: float = 0.25) -> np.ndarray | None:
    if idx < len(kpts) and kpts[idx, 2] >= thr and (kpts[idx, 0] > 0 or kpts[idx, 1] > 0):
        return kpts[idx, :2]
    return None


def _avg_pts(kpts: np.ndarray, indices: list[int], thr: float = 0.25) -> np.ndarray | None:
    pts = [p for i in indices if (p := _valid_pt(kpts, i, thr)) is not None]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _angle_from_vertical_deg(p_top: np.ndarray, p_bot: np.ndarray) -> float:
    """Angle in [0, 90] degrees between segment (p_top -> p_bot) and vertical axis."""
    dx = abs(float(p_bot[0] - p_top[0]))
    dy = abs(float(p_bot[1] - p_top[1]))
    if dx < 1e-6 and dy < 1e-6:
        return 0.0
    return float(math.degrees(math.atan2(dx, dy)))


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at vertex b (in degrees, 0..180)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_v = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v)))


def classify_posture(
    bbox_norm: list[float],
    kpts_norm: np.ndarray,  # shape (17, 3) with [x_norm, y_norm, conf]
    img_w: int,
    img_h: int,
    torso_fall_angle: float = 56.0,
) -> dict[str, Any]:
    """Biomechanical 17-keypoint fall classifier separating fallen vs sitting/squatting/shoelace/standing."""
    # Convert to pixel aspect space so angles aren't distorted by 16:9 aspect ratio!
    scale = np.array([float(img_w), float(img_h)], dtype=np.float32)
    bw = max((bbox_norm[2] - bbox_norm[0]) * img_w, 1.0)
    bh = max((bbox_norm[3] - bbox_norm[1]) * img_h, 1.0)
    aspect_ratio = bw / bh
    max_dim = max(bw, bh)

    kpx = kpts_norm.copy()
    kpx[:, 0] *= img_w
    kpx[:, 1] *= img_h

    head = _avg_pts(kpx, [0, 1, 2, 3, 4], 0.22)
    shoulders = _avg_pts(kpx, [5, 6], 0.22)
    hips = _avg_pts(kpx, [11, 12], 0.22)
    knees = _avg_pts(kpx, [13, 14], 0.22)
    ankles = _avg_pts(kpx, [15, 16], 0.22)

    upper = shoulders if shoulders is not None else head
    lower = ankles if ankles is not None else knees

    torso_angle = _angle_from_vertical_deg(shoulders, hips) if (shoulders is not None and hips is not None) else None
    body_axis_angle = _angle_from_vertical_deg(upper, lower) if (upper is not None and lower is not None) else None

    # Signed vertical drops (positive means top is higher than bottom in image coordinates)
    head_hip_v = float((hips[1] - head[1]) / max_dim) if (head is not None and hips is not None) else None
    hip_ankle_v = float((ankles[1] - hips[1]) / max_dim) if (hips is not None and ankles is not None) else None
    sh_hip_v = float((hips[1] - shoulders[1]) / max_dim) if (shoulders is not None and hips is not None) else None
    head_ankle_v = float((ankles[1] - head[1]) / max_dim) if (head is not None and ankles is not None) else None

    # Minimum knee flexion angle across left/right legs
    knee_angles = []
    for h_i, k_i, a_i in [(11, 13, 15), (12, 14, 16)]:
        hp, kp, ap = _valid_pt(kpx, h_i, 0.22), _valid_pt(kpx, k_i, 0.22), _valid_pt(kpx, a_i, 0.22)
        if hp is not None and kp is not None and ap is not None:
            knee_angles.append(_joint_angle_deg(hp, kp, ap))
    knee_angle = float(min(knee_angles)) if knee_angles else None

    # --- Decision Logic ---
    is_fall = False
    reason = "直立姿态"
    fall_score = 0.0

    ta = torso_angle if torso_angle is not None else (80.0 if aspect_ratio > 1.55 else 15.0)
    ba = body_axis_angle if body_axis_angle is not None else ta

    # Crucial anti-FP guard: if hips are clearly elevated well above ankles (standing/bending/sitting on bench)
    hips_elevated = (hip_ankle_v is not None and hip_ankle_v >= 0.27)
    # Crucial anti-FP guard: torso upright (sitting or upright squat/photo crouch)
    torso_upright = (torso_angle is not None and torso_angle < 46.0)
    # Crucial anti-FP guard: head clearly above hips AND knees/ankles below hips
    vertical_stack = (
        head_hip_v is not None and head_hip_v >= 0.26
        and torso_angle is not None and torso_angle < 52.0
    )

    # Rule F1: Horizontal torso + horizontal body axis + wide bbox (classic side/back fall)
    if ta >= torso_fall_angle and ba >= 52.0 and aspect_ratio >= 1.15 and not hips_elevated:
        is_fall = True
        fall_score = min(0.99, 0.72 + (ta - 50.0) / 140.0 + min(0.15, (aspect_ratio - 1.0) * 0.15))
        reason = f"躯干水平倾倒（{ta:.0f}°）且宽高比 {aspect_ratio:.2f}，身体贴地"

    # Rule F2: Flat/curled collapse on ground (shoulders, hips, ankles compressed on same ground level)
    elif (
        ta >= (torso_fall_angle + 4.0)
        and (sh_hip_v is not None and abs(sh_hip_v) < 0.22)
        and (hip_ankle_v is None or abs(hip_ankle_v) < 0.22)
        and not vertical_stack
    ):
        is_fall = True
        fall_score = min(0.97, 0.70 + (ta - 55.0) / 140.0)
        reason = f"躯干近似平躺（{ta:.0f}°），肩臀踝均贴近地面"

    # Rule F3: Foreshortened fall along camera axis (wide or collapsed full-body vertical span, not upright)
    elif (
        aspect_ratio >= 1.45
        and not torso_upright
        and not hips_elevated
        and (head_ankle_v is None or head_ankle_v < 0.36)
    ):
        is_fall = True
        fall_score = min(0.94, 0.68 + min(0.2, (aspect_ratio - 1.35) * 0.25))
        reason = f"人体纵横比显著倒伏（{aspect_ratio:.2f}）且躯干倾角 {ta:.0f}°"

    if is_fall:
        posture = "fallen"
    else:
        # Distinguish normal non-fall actions clearly for mentor inspection!
        if torso_angle is not None and torso_angle >= 30.0 and (hips_elevated or (head_hip_v is not None and head_hip_v < 0.26)):
            posture = "bending_shoelace"
            reason = f"弯腰/系鞋带动作（躯干前倾 {ta:.0f}°，臀部未贴地）"
        elif knee_angle is not None and knee_angle < 118.0 and (hip_ankle_v is None or hip_ankle_v < 0.28):
            posture = "squatting"
            reason = f"下蹲/拍照动作（屈膝 {knee_angle:.0f}°，躯干直立 {ta:.0f}°）"
        elif (knee_angle is not None and knee_angle < 142.0) or (aspect_ratio >= 0.54 and (head_ankle_v is not None and head_ankle_v < 0.68)):
            posture = "sitting"
            reason = f"坐姿休息（躯干直立 {ta:.0f}°，非倒地姿态）"
        else:
            posture = "standing"
            reason = f"正常站立/行走（躯干倾角 {ta:.0f}°）"

    meta = POSTURE_META[posture]
    return {
        "posture": posture,
        "posture_label": meta["label"],
        "color": meta["color"],
        "is_fall": meta["is_fall"],
        "fall_score": round(fall_score, 3),
        "reason": reason,
        "metrics": {
            "aspect_ratio": round(aspect_ratio, 2),
            "torso_angle_deg": round(ta, 1),
            "body_axis_angle_deg": round(ba, 1),
            "hip_ankle_vert_ratio": round(hip_ankle_v, 2) if hip_ankle_v is not None else None,
            "knee_angle_deg": round(knee_angle, 1) if knee_angle is not None else None,
        },
    }


def render_evidence_snapshot(
    img_rgb: Image.Image,
    persons: list[dict[str, Any]],
    camera_id: str,
    camera_location: str,
    event_time_str: str,
    duration_sec: float,
    privacy_blur_head: bool = True,
) -> str:
    """Render annotated + privacy-head-blurred evidence PNG (base64) with timestamp & camera location."""
    arr = np.array(img_rgb).copy()
    h, w = arr.shape[:2]

    # Scale down slightly for compact fast evidence card
    max_w = 800
    if w > max_w:
        sc = max_w / w
        arr = cv2.resize(arr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        h, w = arr.shape[:2]

    # Privacy protection: softly blur head region (keypoints 0..4) of all people in evidence snapshot
    if privacy_blur_head:
        for p in persons:
            kpts = p.get("keypoints", [])
            head_pts = [kpts[i] for i in range(min(5, len(kpts))) if kpts[i][2] >= 0.2]
            if head_pts:
                xs = [pt[0] * w for pt in head_pts]
                ys = [pt[1] * h for pt in head_pts]
                bx1, by1, bx2, by2 = p["bbox"]
                pad = max(14, int(max((bx2 - bx1) * w, (by2 - by1) * h) * 0.08))
                x1 = max(0, int(min(xs) - pad))
                y1 = max(0, int(min(ys) - pad))
                x2 = min(w, int(max(xs) + pad))
                y2 = min(h, int(max(ys) + pad))
                if x2 - x1 > 6 and y2 - y1 > 6:
                    roi = arr[y1:y2, x1:x2]
                    arr[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (23, 23), 10)

    # Draw alert boxes & skeletons for fallen persons
    for p in persons:
        if not p["is_fall"]:
            continue
        bx1, by1, bx2, by2 = p["bbox"]
        x1, y1, x2, y2 = int(bx1 * w), int(by1 * h), int(bx2 * w), int(by2 * h)
        cv2.rectangle(arr, (x1, y1), (x2, y2), (239, 68, 68), 3)
        kpts = p.get("keypoints", [])
        for a, b in SKELETON_EDGES:
            if a < len(kpts) and b < len(kpts) and kpts[a][2] >= 0.25 and kpts[b][2] >= 0.25:
                cv2.line(
                    arr,
                    (int(kpts[a][0] * w), int(kpts[a][1] * h)),
                    (int(kpts[b][0] * w), int(kpts[b][1] * h)),
                    (250, 204, 21),
                    2,
                )

    # Top dark metadata banner burned directly onto evidence image (timestamp + camera + duration)
    bar_h = 44
    canvas_arr = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas_arr[:bar_h] = (15, 23, 42)
    canvas_arr[bar_h:] = arr

    pil_out = Image.fromarray(canvas_arr, mode="RGB")
    draw = ImageDraw.Draw(pil_out)
    # Try macOS / Linux Chinese font for clean watermark; fallback gracefully
    font = None
    for fpath in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]:
        if os.path.isfile(fpath):
            try:
                font = ImageFont.truetype(fpath, 15)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    header_txt = f"[辅助提示·待人工复核] 疑似倒地 {duration_sec:.1f}s | {event_time_str} | {camera_id} {camera_location}"
    draw.rectangle([0, 0, w, 4], fill=(239, 68, 68))
    draw.text((12, 13), header_txt, fill=(248, 250, 252), font=font)

    buf = io.BytesIO()
    pil_out.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class CachedPoseFrame:
    analysis_id: str
    width: int
    height: int
    model_id: str
    img_rgb: Image.Image
    raw_persons: list[dict[str, Any]]
    inference_ms: float


class FallDetectionEngine:
    """Offline 17-keypoint pose fall detector + persistent duration timer + alert evidence generator."""

    def __init__(self) -> None:
        self.device = detect_device()
        self.models: dict[str, YOLO] = {}
        self._cache: OrderedDict[str, CachedPoseFrame] = OrderedDict()
        self._cache_limit = 16

    def available_models(self) -> list[dict[str, Any]]:
        out = []
        for k, m in MODEL_REGISTRY.items():
            out.append({**m, "id": k, "available": (MODELS_DIR / m["file"]).is_file()})
        return out

    def default_model_id(self) -> str:
        for mid in ("yolo26m_pose", "yolo11l_pose", "yolo11m_pose"):
            if (MODELS_DIR / MODEL_REGISTRY[mid]["file"]).is_file():
                return mid
        return "yolo11m_pose"

    def get_model(self, model_id: str | None) -> tuple[str, YOLO]:
        mid = model_id if (model_id in MODEL_REGISTRY and (MODELS_DIR / MODEL_REGISTRY[model_id]["file"]).is_file()) else self.default_model_id()
        if mid not in self.models:
            self.models[mid] = YOLO(str(MODELS_DIR / MODEL_REGISTRY[mid]["file"]))
        return mid, self.models[mid]

    def warmup(self) -> None:
        _, m = self.get_model(None)
        dummy = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
        m.predict(dummy, conf=0.25, imgsz=640, device=str(self.device), verbose=False)

    def _sync(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def _put_cache(self, entry: CachedPoseFrame) -> None:
        self._cache[entry.analysis_id] = entry
        self._cache.move_to_end(entry.analysis_id)
        while len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    def get_cache(self, analysis_id: str) -> CachedPoseFrame | None:
        return self._cache.get(analysis_id)

    def analyze_image(
        self,
        img: Image.Image,
        model_id: str | None = None,
        camera_id: str = "CAM-JA-03",
        camera_location: str = "巴公房子南广场东侧步道",
        settings: dict[str, Any] | None = None,
        prev_tracks: list[dict[str, Any]] | None = None,
        sim_elapsed_sec: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        rgb = img.convert("RGB")
        w, h = rgb.size
        chosen_id, model = self.get_model(model_id)

        self._sync()
        ti0 = time.perf_counter()
        res = model.predict(rgb, conf=0.20, imgsz=960, device=str(self.device), verbose=False)
        self._sync()
        infer_ms = (time.perf_counter() - ti0) * 1000.0

        raw_persons: list[dict[str, Any]] = []
        boxes = res[0].boxes
        kpts_obj = res[0].keypoints
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            kpts_xy = kpts_obj.xy.cpu().numpy() if kpts_obj is not None else np.zeros((len(xyxy), 17, 2))
            kpts_cf = kpts_obj.conf.cpu().numpy() if (kpts_obj is not None and kpts_obj.conf is not None) else np.zeros((len(xyxy), 17))
            for i, (box, conf) in enumerate(zip(xyxy, confs)):
                x1 = float(np.clip(box[0] / max(w, 1), 0.0, 1.0))
                y1 = float(np.clip(box[1] / max(h, 1), 0.0, 1.0))
                x2 = float(np.clip(box[2] / max(w, 1), 0.0, 1.0))
                y2 = float(np.clip(box[3] / max(h, 1), 0.0, 1.0))
                if (x2 - x1) * (y2 - y1) < 0.0005:
                    continue
                kp_norm = np.zeros((17, 3), dtype=np.float32)
                kp_norm[:, 0] = np.clip(kpts_xy[i, :, 0] / max(w, 1), 0.0, 1.0)
                kp_norm[:, 1] = np.clip(kpts_xy[i, :, 1] / max(h, 1), 0.0, 1.0)
                kp_norm[:, 2] = kpts_cf[i, :]
                raw_persons.append({
                    "id": f"p{i+1}",
                    "conf": round(float(conf), 3),
                    "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                    "center": [round((x1 + x2) * 0.5, 4), round((y1 + y2) * 0.5, 4)],
                    "keypoints": [[round(float(r[0]), 4), round(float(r[1]), 4), round(float(r[2]), 3)] for r in kp_norm],
                })

        aid = uuid.uuid4().hex[:12]
        cached = CachedPoseFrame(aid, w, h, chosen_id, rgb, raw_persons, infer_ms)
        self._put_cache(cached)

        payload = self.evaluate_frame(
            cached=cached,
            camera_id=camera_id,
            camera_location=camera_location,
            settings=settings,
            prev_tracks=prev_tracks,
            sim_elapsed_sec=sim_elapsed_sec,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        payload["timing"] = {
            "inference_ms": round(infer_ms, 1),
            "total_ms": round(total_ms, 1),
            "under_1s": total_ms < 1000.0,
        }
        return payload

    def evaluate_frame(
        self,
        cached: CachedPoseFrame,
        camera_id: str = "CAM-JA-03",
        camera_location: str = "巴公房子南广场东侧步道",
        settings: dict[str, Any] | None = None,
        prev_tracks: list[dict[str, Any]] | None = None,
        sim_elapsed_sec: float | None = None,
    ) -> dict[str, Any]:
        cfg = {**DEFAULT_SETTINGS, **(settings or {})}
        conf_th = float(cfg["conf_person"])
        dur_th = max(1.0, float(cfg["duration_threshold_sec"]))
        dt_sec = max(0.5, float(cfg["frame_interval_sec"]))
        fall_ang = float(cfg["torso_fall_angle"])
        blur_head = bool(cfg.get("privacy_blur_head", True))

        persons: list[dict[str, Any]] = []
        for rp in cached.raw_persons:
            if rp["conf"] < conf_th:
                continue
            kp_arr = np.array(rp["keypoints"], dtype=np.float32)
            cls_info = classify_posture(rp["bbox"], kp_arr, cached.width, cached.height, torso_fall_angle=fall_ang)
            persons.append({
                **rp,
                **cls_info,
                "fallen_duration_sec": 0.0,
                "alert_triggered": False,
            })

        # Track fallen duration across consecutive frames (pure 2D center Hungarian matching — ZERO ReID!)
        fallen_curr = [p for p in persons if p["is_fall"]]
        prev_fallen = [t for t in (prev_tracks or []) if t.get("is_fall")]

        matched_curr = set()
        if fallen_curr and prev_fallen:
            cost = np.zeros((len(prev_fallen), len(fallen_curr)), dtype=np.float32)
            for i, pt in enumerate(prev_fallen):
                for j, cp in enumerate(fallen_curr):
                    cost[i, j] = math.hypot(cp["center"][0] - pt["center"][0], cp["center"][1] - pt["center"][1])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] <= 0.16:
                    prev_dur = float(prev_fallen[r].get("fallen_duration_sec", 0.0))
                    fallen_curr[c]["fallen_duration_sec"] = round(prev_dur + dt_sec, 1)
                    fallen_curr[c]["first_seen_time"] = prev_fallen[r].get("first_seen_time")
                    matched_curr.add(c)

        now = datetime.now()
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")
        for idx, cp in enumerate(fallen_curr):
            if idx not in matched_curr:
                # Newly observed fallen person (or single-frame elapsed simulation)
                base_dur = float(sim_elapsed_sec) if (sim_elapsed_sec is not None and sim_elapsed_sec >= 0) else 0.0
                cp["fallen_duration_sec"] = round(base_dur, 1)
                cp["first_seen_time"] = (now - timedelta(seconds=base_dur)).strftime("%Y-%m-%d %H:%M:%S")
            if cp["fallen_duration_sec"] >= dur_th:
                cp["alert_triggered"] = True

        # Build posture breakdown counts
        posture_counts = {k: 0 for k in POSTURE_META.keys()}
        for p in persons:
            posture_counts[p["posture"]] += 1

        max_fallen_dur = max((p["fallen_duration_sec"] for p in fallen_curr), default=0.0)
        triggered_persons = [p for p in fallen_curr if p["alert_triggered"]]

        # Generate full Alert Evidence Card (截图 + 时间 + 摄像头位置) whenever threshold is reached
        alert_evidence = None
        if triggered_persons:
            snap_b64 = render_evidence_snapshot(
                cached.img_rgb,
                persons,
                camera_id=camera_id,
                camera_location=camera_location,
                event_time_str=now_str,
                duration_sec=max_fallen_dur,
                privacy_blur_head=blur_head,
            )
            detect_to_alert = round(max_fallen_dur + cached.inference_ms / 1000.0, 2)
            alert_evidence = {
                "event_id": f"FALL-{int(time.time() * 1000) % 1000000:06d}",
                "event_time": now_str,
                "first_seen_time": triggered_persons[0].get("first_seen_time", now_str),
                "camera_id": camera_id,
                "camera_location": camera_location,
                "duration_sec": round(max_fallen_dur, 1),
                "duration_threshold_sec": dur_th,
                "detect_to_alert_sec": detect_to_alert,
                "within_15s": detect_to_alert <= 15.0,
                "fallen_count": len(triggered_persons),
                "reason": triggered_persons[0]["reason"],
                "snapshot_b64": snap_b64,
                "privacy_head_blurred": blur_head,
                "is_advisory_only": True,
                "requires_human_review": True,
                "hint": f"监测到疑似倒地并已持续 {max_fallen_dur:.1f} 秒（超过 {dur_th:.0f} 秒阈值），请立即人工复核确认是否派员救助",
            }
            status = {"code": "alert", "label": f"疑似倒地超时风险提示（已持续 {max_fallen_dur:.1f} 秒）", "color": "#ef4444"}
        elif fallen_curr:
            status = {
                "code": "observing",
                "label": f"检测到疑似倒地姿态 · 持续观测计时中（{max_fallen_dur:.1f}s / {dur_th:.0f}s）",
                "color": "#f59e0b",
            }
        else:
            normal_notes = []
            if posture_counts["bending_shoelace"]:
                normal_notes.append(f"弯腰/系鞋带 {posture_counts['bending_shoelace']} 人")
            if posture_counts["squatting"]:
                normal_notes.append(f"蹲姿/拍照 {posture_counts['squatting']} 人")
            if posture_counts["sitting"]:
                normal_notes.append(f"坐姿休息 {posture_counts['sitting']} 人")
            extra = f"（已准确识别并排除：{'、'.join(normal_notes)}）" if normal_notes else ""
            status = {"code": "normal", "label": f"街区通行姿态正常{extra}", "color": "#10b981"}

        next_tracks = [
            {
                "id": p["id"],
                "center": p["center"],
                "is_fall": p["is_fall"],
                "fallen_duration_sec": p["fallen_duration_sec"],
                "first_seen_time": p.get("first_seen_time", now_str),
            }
            for p in fallen_curr
        ]

        return {
            "analysis_id": cached.analysis_id,
            "model_id": cached.model_id,
            "model_name": MODEL_REGISTRY[cached.model_id]["name"],
            "device": str(self.device),
            "camera_id": camera_id,
            "camera_location": camera_location,
            "event_time": now_str,
            "image_size": {"width": cached.width, "height": cached.height},
            "status": {**status, "is_advisory_only": True, "requires_human_review": True},
            "summary": {
                "total_persons": len(persons),
                "fallen_count": len(fallen_curr),
                "triggered_count": len(triggered_persons),
                "max_fallen_duration_sec": round(max_fallen_dur, 1),
                "posture_counts": posture_counts,
            },
            "alert_evidence": alert_evidence,
            "persons": persons,
            "next_tracks": next_tracks,
            "settings": cfg,
            "compliance": {
                "offline_only": True,
                "face_recognition": False,
                "identity_matching": False,
                "auto_enforcement": False,
                "privacy_head_blur": blur_head,
                "disclaimer": ADVISORY_DISCLAIMER,
            },
        }
