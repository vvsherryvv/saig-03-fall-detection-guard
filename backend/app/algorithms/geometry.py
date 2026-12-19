from __future__ import annotations

import math

import numpy as np


def _valid_pt(kpts: np.ndarray, idx: int, thr: float = 0.25) -> np.ndarray | None:
    if (
        idx < len(kpts)
        and kpts[idx, 2] >= thr
        and (kpts[idx, 0] > 0 or kpts[idx, 1] > 0)
    ):
        return kpts[idx, :2]
    return None


def _avg_pts(
    kpts: np.ndarray, indices: list[int], thr: float = 0.25
) -> np.ndarray | None:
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
