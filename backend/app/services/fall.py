from __future__ import annotations

import math
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from backend.app.algorithms.posture import classify_posture
from backend.app.core.config import (
    ADVISORY_DISCLAIMER,
    DEFAULT_SETTINGS,
    MODEL_REGISTRY,
    MODELS_DIR,
    POSTURE_META,
)
from backend.app.infrastructure.device import detect_device
from backend.app.services.evidence import render_evidence_snapshot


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
        mid = (
            model_id
            if (
                model_id in MODEL_REGISTRY
                and (MODELS_DIR / MODEL_REGISTRY[model_id]["file"]).is_file()
            )
            else self.default_model_id()
        )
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
        res = model.predict(
            rgb, conf=0.20, imgsz=960, device=str(self.device), verbose=False
        )
        self._sync()
        infer_ms = (time.perf_counter() - ti0) * 1000.0

        raw_persons: list[dict[str, Any]] = []
        boxes = res[0].boxes
        kpts_obj = res[0].keypoints
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            kpts_xy = (
                kpts_obj.xy.cpu().numpy()
                if kpts_obj is not None
                else np.zeros((len(xyxy), 17, 2))
            )
            kpts_cf = (
                kpts_obj.conf.cpu().numpy()
                if (kpts_obj is not None and kpts_obj.conf is not None)
                else np.zeros((len(xyxy), 17))
            )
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
                raw_persons.append(
                    {
                        "id": f"p{i + 1}",
                        "conf": round(float(conf), 3),
                        "bbox": [
                            round(x1, 4),
                            round(y1, 4),
                            round(x2, 4),
                            round(y2, 4),
                        ],
                        "center": [
                            round((x1 + x2) * 0.5, 4),
                            round((y1 + y2) * 0.5, 4),
                        ],
                        "keypoints": [
                            [
                                round(float(r[0]), 4),
                                round(float(r[1]), 4),
                                round(float(r[2]), 3),
                            ]
                            for r in kp_norm
                        ],
                    }
                )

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
            cls_info = classify_posture(
                rp["bbox"],
                kp_arr,
                cached.width,
                cached.height,
                torso_fall_angle=fall_ang,
            )
            persons.append(
                {
                    **rp,
                    **cls_info,
                    "fallen_duration_sec": 0.0,
                    "alert_triggered": False,
                }
            )

        # Track fallen duration across consecutive frames (pure 2D center Hungarian matching — ZERO ReID!)
        fallen_curr = [p for p in persons if p["is_fall"]]
        prev_fallen = [t for t in (prev_tracks or []) if t.get("is_fall")]

        matched_curr = set()
        if fallen_curr and prev_fallen:
            cost = np.zeros((len(prev_fallen), len(fallen_curr)), dtype=np.float32)
            for i, pt in enumerate(prev_fallen):
                for j, cp in enumerate(fallen_curr):
                    cost[i, j] = math.hypot(
                        cp["center"][0] - pt["center"][0],
                        cp["center"][1] - pt["center"][1],
                    )
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] <= 0.16:
                    prev_dur = float(prev_fallen[r].get("fallen_duration_sec", 0.0))
                    fallen_curr[c]["fallen_duration_sec"] = round(prev_dur + dt_sec, 1)
                    fallen_curr[c]["first_seen_time"] = prev_fallen[r].get(
                        "first_seen_time"
                    )
                    matched_curr.add(c)

        now = datetime.now()
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")
        for idx, cp in enumerate(fallen_curr):
            if idx not in matched_curr:
                # Newly observed fallen person (or single-frame elapsed simulation)
                base_dur = (
                    float(sim_elapsed_sec)
                    if (sim_elapsed_sec is not None and sim_elapsed_sec >= 0)
                    else 0.0
                )
                cp["fallen_duration_sec"] = round(base_dur, 1)
                cp["first_seen_time"] = (now - timedelta(seconds=base_dur)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            if cp["fallen_duration_sec"] >= dur_th:
                cp["alert_triggered"] = True

        # Build posture breakdown counts
        posture_counts = {k: 0 for k in POSTURE_META.keys()}
        for p in persons:
            posture_counts[p["posture"]] += 1

        max_fallen_dur = max(
            (p["fallen_duration_sec"] for p in fallen_curr), default=0.0
        )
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
            status = {
                "code": "alert",
                "label": f"疑似倒地超时风险提示（已持续 {max_fallen_dur:.1f} 秒）",
                "color": "#ef4444",
            }
        elif fallen_curr:
            status = {
                "code": "observing",
                "label": f"检测到疑似倒地姿态 · 持续观测计时中（{max_fallen_dur:.1f}s / {dur_th:.0f}s）",
                "color": "#f59e0b",
            }
        else:
            normal_notes = []
            if posture_counts["bending_shoelace"]:
                normal_notes.append(
                    f"弯腰/系鞋带 {posture_counts['bending_shoelace']} 人"
                )
            if posture_counts["squatting"]:
                normal_notes.append(f"蹲姿/拍照 {posture_counts['squatting']} 人")
            if posture_counts["sitting"]:
                normal_notes.append(f"坐姿休息 {posture_counts['sitting']} 人")
            extra = (
                f"（已准确识别并排除：{'、'.join(normal_notes)}）"
                if normal_notes
                else ""
            )
            status = {
                "code": "normal",
                "label": f"街区通行姿态正常{extra}",
                "color": "#10b981",
            }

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
            "status": {
                **status,
                "is_advisory_only": True,
                "requires_human_review": True,
            },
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
