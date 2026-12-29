"""Verify the staged calibrated pipeline and API use one prediction rule."""
import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from backend import main as service
from src.robust_inference import classify

ROOT = Path(__file__).resolve().parents[1]
STAGED_MODEL = ROOT / "backend" / "models" / "robustness_model.joblib"
STAGED_METRICS = ROOT / "results" / "robustness_metrics.json"


def test_staged_api_matches_direct_python(monkeypatch):
    saved_model, saved_metadata = service.model, service.metadata
    monkeypatch.setattr(service, "MODEL_PATH", STAGED_MODEL)
    monkeypatch.setattr(service, "METRICS_PATH", STAGED_METRICS)
    text = ("India's space agency launched a solar observatory in September 2023. "
            "The mission began its journey toward a position between Earth and the Sun.")
    expected_model = joblib.load(STAGED_MODEL)
    expected_metadata = json.loads(STAGED_METRICS.read_text(encoding="utf-8"))
    expected = classify(expected_model, expected_metadata, text)
    try:
        with TestClient(service.app) as client:
            response = client.post("/predict", json={"text": text})
            assert response.status_code == 200
            assert response.json()["label"] == expected["label"]
            assert response.json()["reason"] == expected["reason"]
            assert response.json()["confidence"] == (
                None if expected["reason"] else expected["confidence"]
            )
            assert client.get("/metrics").json()["external_test_size"] == 184
            short = "A short local report says officials changed their plans today."
            assert client.post("/predict", json={"text": short}).json()["label"] == "Uncertain"
    finally:
        service.model, service.metadata = saved_model, saved_metadata
