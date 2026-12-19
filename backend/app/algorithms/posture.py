from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.algorithms.geometry import (
    _angle_from_vertical_deg,
    _avg_pts,
    _joint_angle_deg,
    _valid_pt,
)
from backend.app.core.config import POSTURE_META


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

    torso_angle = (
        _angle_from_vertical_deg(shoulders, hips)
        if (shoulders is not None and hips is not None)
        else None
    )
    body_axis_angle = (
        _angle_from_vertical_deg(upper, lower)
        if (upper is not None and lower is not None)
        else None
    )

    # Signed vertical drops (positive means top is higher than bottom in image coordinates)
    head_hip_v = (
        float((hips[1] - head[1]) / max_dim)
        if (head is not None and hips is not None)
        else None
    )
    hip_ankle_v = (
        float((ankles[1] - hips[1]) / max_dim)
        if (hips is not None and ankles is not None)
        else None
    )
    sh_hip_v = (
        float((hips[1] - shoulders[1]) / max_dim)
        if (shoulders is not None and hips is not None)
        else None
    )
    head_ankle_v = (
        float((ankles[1] - head[1]) / max_dim)
        if (head is not None and ankles is not None)
        else None
    )

    # Minimum knee flexion angle across left/right legs
    knee_angles = []
    for h_i, k_i, a_i in [(11, 13, 15), (12, 14, 16)]:
        hp, kp, ap = (
            _valid_pt(kpx, h_i, 0.22),
            _valid_pt(kpx, k_i, 0.22),
            _valid_pt(kpx, a_i, 0.22),
        )
        if hp is not None and kp is not None and ap is not None:
            knee_angles.append(_joint_angle_deg(hp, kp, ap))
    knee_angle = float(min(knee_angles)) if knee_angles else None

    # --- Decision Logic ---
    is_fall = False
    reason = "直立姿态"
    fall_score = 0.0

    ta = (
        torso_angle
        if torso_angle is not None
        else (80.0 if aspect_ratio > 1.55 else 15.0)
    )
    ba = body_axis_angle if body_axis_angle is not None else ta

    # Crucial anti-FP guard: if hips are clearly elevated well above ankles (standing/bending/sitting on bench)
    hips_elevated = hip_ankle_v is not None and hip_ankle_v >= 0.27
    # Crucial anti-FP guard: torso upright (sitting or upright squat/photo crouch)
    torso_upright = torso_angle is not None and torso_angle < 46.0
    # Crucial anti-FP guard: head clearly above hips AND knees/ankles below hips
    vertical_stack = (
        head_hip_v is not None
        and head_hip_v >= 0.26
        and torso_angle is not None
        and torso_angle < 52.0
    )

    # Rule F1: Horizontal torso + horizontal body axis + wide bbox (classic side/back fall)
    if (
        ta >= torso_fall_angle
        and ba >= 52.0
        and aspect_ratio >= 1.15
        and not hips_elevated
    ):
        is_fall = True
        fall_score = min(
            0.99, 0.72 + (ta - 50.0) / 140.0 + min(0.15, (aspect_ratio - 1.0) * 0.15)
        )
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
        if (
            torso_angle is not None
            and torso_angle >= 30.0
            and (hips_elevated or (head_hip_v is not None and head_hip_v < 0.26))
        ):
            posture = "bending_shoelace"
            reason = f"弯腰/系鞋带动作（躯干前倾 {ta:.0f}°，臀部未贴地）"
        elif (
            knee_angle is not None
            and knee_angle < 118.0
            and (hip_ankle_v is None or hip_ankle_v < 0.28)
        ):
            posture = "squatting"
            reason = f"下蹲/拍照动作（屈膝 {knee_angle:.0f}°，躯干直立 {ta:.0f}°）"
        elif (knee_angle is not None and knee_angle < 142.0) or (
            aspect_ratio >= 0.54 and (head_ankle_v is not None and head_ankle_v < 0.68)
        ):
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
            "hip_ankle_vert_ratio": round(hip_ankle_v, 2)
            if hip_ankle_v is not None
            else None,
            "knee_angle_deg": round(knee_angle, 1) if knee_angle is not None else None,
        },
    }
