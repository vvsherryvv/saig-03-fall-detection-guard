from __future__ import annotations

import base64
import io
import os
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.app.core.config import SKELETON_EDGES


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
            if (
                a < len(kpts)
                and b < len(kpts)
                and kpts[a][2] >= 0.25
                and kpts[b][2] >= 0.25
            ):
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
