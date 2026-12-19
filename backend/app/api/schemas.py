from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RecalcReq(BaseModel):
    analysis_id: str
    camera_id: str = "CAM-JA-03"
    camera_location: str = "巴公房子南广场东侧步道"
    settings: dict[str, Any] = Field(default_factory=dict)
    prev_tracks: list[dict[str, Any]] | None = None
    sim_elapsed_sec: float | None = None


class ReviewReq(BaseModel):
    analysis_id: str
    event_id: str = ""
    camera_location: str
    alert_label: str
    duration_sec: float = 0.0
    decision: str
    reviewer: str = "值守民警01"
    note: str = ""
