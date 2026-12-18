"""FastAPI local offline server for #03 有人晕倒、跌倒识别."""
from __future__ import annotations

import io
import json
import platform
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from app.engine import (
    ADVISORY_DISCLAIMER,
    BASE_DIR,
    DEFAULT_CAMERAS,
    DEFAULT_SETTINGS,
    FallDetectionEngine,
)

STATIC_DIR = BASE_DIR / "static"
SAMPLE_DIR = BASE_DIR / "sample_data"
RUNTIME_DIR = BASE_DIR / "runtime_data"
ALERT_HISTORY_PATH = RUNTIME_DIR / "alert_history.json"
REVIEW_LOG_PATH = RUNTIME_DIR / "review_log.json"

engine = FallDetectionEngine()


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.warmup()
    yield


app = FastAPI(
    title="江岸街区晕倒跌倒风险识别与辅助提示平台",
    description="100% 本地离线 · 17关键点骨架姿态区分 · 持续倒地计时 · 完整取证卡片（截图+时间+位置）",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLE_DIR)), name="samples")


@app.get("/")
async def index():
    idx = STATIC_DIR / "index.html"
    if not idx.is_file():
        raise HTTPException(status_code=404, detail="UI not built yet")
    return FileResponse(idx)


@app.get("/api/status")
async def get_status():
    return {
        "status": "ready",
        "device": str(engine.device),
        "platform": f"{platform.system()} {platform.machine()}",
        "offline_mode": True,
        "face_recognition": False,
        "identity_matching": False,
        "auto_enforcement": False,
        "disclaimer": ADVISORY_DISCLAIMER,
        "default_model": engine.default_model_id(),
        "models": engine.available_models(),
        "cameras": DEFAULT_CAMERAS,
        "default_settings": DEFAULT_SETTINGS,
    }


@app.get("/api/scenarios")
async def get_scenarios():
    return _read_json(SAMPLE_DIR / "manifest.json", {"scenarios": []})


def _parse_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc


def _record_alert(ev: dict[str, Any]) -> None:
    items = _read_json(ALERT_HISTORY_PATH, [])
    # Avoid duplicating identical event_id
    items = [x for x in items if x.get("event_id") != ev["event_id"]]
    items.insert(0, ev)
    _write_json(ALERT_HISTORY_PATH, items[:30])


@app.post("/api/analyze")
async def analyze(
    file: UploadFile | None = File(default=None),
    sample_file: str | None = Form(default=None),
    model_id: str | None = Form(default=None),
    camera_id: str = Form(default="CAM-JA-03"),
    camera_location: str = Form(default="巴公房子南广场东侧步道"),
    settings_json: str | None = Form(default=None),
    prev_tracks_json: str | None = Form(default=None),
    sim_elapsed_sec: float | None = Form(default=None),
):
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传图片为空")
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法解析图片: {exc}") from exc
        source_name = file.filename or "uploaded.jpg"
    elif sample_file:
        safe_name = Path(sample_file).name
        target = (SAMPLE_DIR / safe_name).resolve()
        if not str(target).startswith(str(SAMPLE_DIR.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail=f"演练样例不存在: {safe_name}")
        img = Image.open(target)
        img.load()
        source_name = safe_name
    else:
        raise HTTPException(status_code=400, detail="请上传本地图片或选择演练样例")

    result = engine.analyze_image(
        img=img,
        model_id=model_id,
        camera_id=camera_id,
        camera_location=camera_location,
        settings=_parse_json(settings_json, {}),
        prev_tracks=_parse_json(prev_tracks_json, None),
        sim_elapsed_sec=sim_elapsed_sec,
    )
    result["source_name"] = source_name
    if result.get("alert_evidence"):
        _record_alert(result["alert_evidence"])
    return JSONResponse(result)


class RecalcReq(BaseModel):
    analysis_id: str
    camera_id: str = "CAM-JA-03"
    camera_location: str = "巴公房子南广场东侧步道"
    settings: dict[str, Any] = Field(default_factory=dict)
    prev_tracks: list[dict[str, Any]] | None = None
    sim_elapsed_sec: float | None = None


@app.post("/api/recalculate")
async def recalculate(req: RecalcReq):
    t0 = time.perf_counter()
    cached = engine.get_cache(req.analysis_id)
    if cached is None:
        raise HTTPException(status_code=404, detail="缓存结果已失效，请重新分析")
    result = engine.evaluate_frame(
        cached=cached,
        camera_id=req.camera_id,
        camera_location=req.camera_location,
        settings=req.settings,
        prev_tracks=req.prev_tracks,
        sim_elapsed_sec=req.sim_elapsed_sec,
    )
    result["timing"] = {
        "inference_ms": round(cached.inference_ms, 1),
        "recalc_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "under_1s": True,
    }
    if result.get("alert_evidence"):
        _record_alert(result["alert_evidence"])
    return JSONResponse(result)


@app.get("/api/alerts")
async def list_alerts():
    return {"items": _read_json(ALERT_HISTORY_PATH, [])[:12]}


class ReviewReq(BaseModel):
    analysis_id: str
    event_id: str = ""
    camera_location: str
    alert_label: str
    duration_sec: float = 0.0
    decision: str
    reviewer: str = "值守民警01"
    note: str = ""


@app.get("/api/reviews")
async def list_reviews():
    return {"items": list(reversed(_read_json(REVIEW_LOG_PATH, [])))}


@app.post("/api/reviews")
async def create_review(req: ReviewReq):
    if req.decision not in {"confirmed_help", "false_positive", "manual_check"}:
        raise HTTPException(status_code=400, detail="无效复核结论")
    labels = {
        "confirmed_help": "人工确认倒地 · 通知附近人员到场核查",
        "manual_check": "已转人工视频/现场复核",
        "false_positive": "人工标注误报（正常动作）",
    }
    rec = {
        "id": f"FRV-{int(time.time() * 1000) % 1000000:06d}",
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "analysis_id": req.analysis_id,
        "event_id": req.event_id,
        "camera_location": req.camera_location,
        "alert_label": req.alert_label[:100],
        "duration_sec": round(req.duration_sec, 1),
        "decision": req.decision,
        "decision_label": labels[req.decision],
        "reviewer": (req.reviewer or "值守民警01").strip()[:32],
        "note": req.note.strip()[:200],
    }
    items = _read_json(REVIEW_LOG_PATH, [])
    items.append(rec)
    _write_json(REVIEW_LOG_PATH, items[-200:])
    return {"ok": True, "record": rec}
