"""FastAPI local offline server for #03 有人晕倒、跌倒识别."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .api.routes import SAMPLE_DIR, STATIC_DIR, engine, router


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


app.include_router(router)
