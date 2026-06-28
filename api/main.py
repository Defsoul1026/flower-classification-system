"""FastAPI 推理服务。"""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from inference.predict import FlowerPredictor
from utils.config import setup_logger

LOGGER = setup_logger(__name__); predictor: FlowerPredictor | None = None; lock = asyncio.Lock()

@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor
    try: predictor = FlowerPredictor(); LOGGER.info("模型已加载，API 服务就绪")
    except Exception as exc: LOGGER.error("模型加载失败：%s", exc)
    yield

app = FastAPI(title="Flower Classification API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
async def health() -> dict[str, str]: return {"status": "ok" if predictor else "model_not_loaded"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if predictor is None: raise HTTPException(503, "模型尚未加载，请先训练或挂载 best_model.keras")
    if not (file.content_type or "").startswith("image/"): raise HTTPException(415, "仅支持图片文件")
    try:
        content = await file.read()
        if len(content) > 15 * 1024 * 1024: raise HTTPException(413, "图片不能大于 15MB")
        async with lock: result = await asyncio.to_thread(predictor.predict, content)
        LOGGER.info("预测成功：%s -> %s", file.filename, result["prediction"])
        return {key: value for key, value in result.items() if key != "probabilities"}
    except HTTPException: raise
    except Exception as exc:
        LOGGER.exception("预测失败"); raise HTTPException(400, f"无法解析图片：{exc}") from exc
