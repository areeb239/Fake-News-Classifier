"""Production API. Only load a locally trained, trusted Joblib artifact."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock
from time import monotonic

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.robust_inference import classify

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "backend" / "models" / "model.joblib"
METRICS_PATH = ROOT / "results" / "metrics.json"

model = None
metadata = None
requests_by_ip = defaultdict(deque)
rate_lock = Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model, metadata
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        model = joblib.load(MODEL_PATH)
        metadata = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if set(map(int, model.classes_)) != {0, 1} or metadata.get("labels") != {"0": "Fake", "1": "Real"}:
            raise RuntimeError("Model classes and published label mapping disagree")
        model.predict(["A model startup check with enough words to verify text preprocessing works."])
    yield


app = FastAPI(title="News Pattern Classifier API", version="2.0.0", lifespan=lifespan)
allowed_origins = [x.strip() for x in os.getenv("ALLOWED_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=allowed_origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class PredictionRequest(BaseModel):
    text: str = Field(min_length=50, max_length=20000)

    @field_validator("text")
    @classmethod
    def meaningful_text(cls, value: str) -> str:
        if len(value.split()) < 8:
            raise ValueError("Please enter at least eight words of news text")
        return value.strip()


class PredictionResponse(BaseModel):
    label: str
    confidence: float | None = Field(default=None, description="Calibrated model score, not a probability that the claim is factually true")
    reason: str | None = None
    model: str
    disclaimer: str


@app.get("/")
def index():
    return {"name": app.title, "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model unavailable")
    return {"status": "ok", "model_available": True}


@app.get("/metrics")
def metrics():
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model metrics unavailable")
    return metadata


@app.get("/model-info")
def model_info():
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model information unavailable")
    keys = ("dataset", "dataset_source", "selected_model", "train_size", "test_size",
            "isot_test_size", "external_validation_size", "external_test_size",
            "fit_rows", "calibration_rows", "indian_dev_size", "prior_dev_size",
            "preprocessing", "features", "labels", "warning")
    return {key: metadata[key] for key in keys if key in metadata}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Prediction model unavailable")
    address = request.client.host if request.client else "unknown"
    now = monotonic()
    with rate_lock:
        recent = requests_by_ip[address]
        while recent and now - recent[0] > 60:
            recent.popleft()
        if len(recent) >= 30:
            raise HTTPException(status_code=429, detail="Too many requests. Please try again in a minute.")
        recent.append(now)
    try:
        if "abstention" in metadata:
            decision = classify(model, metadata, payload.text)
            return PredictionResponse(label=decision["label"],
                                      confidence=None if decision["reason"] else decision["confidence"],
                                      reason=decision["reason"], model=metadata["selected_model"],
                                      disclaimer=metadata["warning"])
        predicted = int(model.predict([payload.text])[0])
        return PredictionResponse(label=metadata["labels"][str(predicted)], model=metadata["selected_model"], disclaimer=metadata["warning"])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

