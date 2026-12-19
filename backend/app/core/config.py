from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = BASE_DIR / "models"

ADVISORY_DISCLAIMER = "本结果仅为 AI 辅助风险提示，须经值守人员人工复核并核实是否需要现场救助；系统不做自动定性、不做自动处置，不做人脸与身份识别。"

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
    {
        "id": "CAM-JA-03",
        "name": "巴公房子南广场东侧步道",
        "zone": "江岸区·黎黄陂路历史街区",
    },
    {
        "id": "CAM-JA-07",
        "name": "黎黄陂路街头博物馆入口",
        "zone": "江岸区·黎黄陂路步行街",
    },
    {"id": "CAM-JA-12", "name": "江汉关步行街休憩长椅区", "zone": "江岸区·江汉路片区"},
]

DEFAULT_SETTINGS = {
    "duration_threshold_sec": 10.0,  # 默认倒地持续 10 秒触发提示（≤15s 验收线）
    "frame_interval_sec": 2.0,  # 连续图片序列默认帧间间隔 2 秒
    "conf_person": 0.35,  # 行人检测置信度
    "torso_fall_angle": 56.0,  # 躯干倾角倒地阈值（度，0=直立，90=平躺）
    "privacy_blur_head": True,  # 告警截图默认对头部模糊保护隐私
}

# Standard COCO-17 skeleton edges for crisp visualization
SKELETON_EDGES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

POSTURE_META = {
    "fallen": {"label": "疑似倒地 / 晕倒", "color": "#ef4444", "is_fall": True},
    "bending_shoelace": {
        "label": "弯腰 / 系鞋带（正常）",
        "color": "#38bdf8",
        "is_fall": False,
    },
    "squatting": {
        "label": "蹲姿 / 拍照下蹲（正常）",
        "color": "#a78bfa",
        "is_fall": False,
    },
    "sitting": {"label": "坐姿休息（正常）", "color": "#10b981", "is_fall": False},
    "standing": {"label": "站立 / 行走（正常）", "color": "#34d399", "is_fall": False},
}
