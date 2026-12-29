import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from backend.main import app
from src.reliability_preprocessing import normalize_basic, normalize_nltk
from src.reliability_train import REPORTED_CHANDRAYAAN
from src.robust_inference import classify

ROOT = Path(__file__).resolve().parents[1]


def test_source_cleanup_keeps_headline_and_negation():
    sample = "India announces a mission. WASHINGTON (Reuters) - The agency did not cancel it. Read more."
    assert normalize_basic(sample).startswith("india announces a mission")
    assert "reuters" not in normalize_basic(sample)
    assert "not" in normalize_nltk(sample).split()


def test_model_metadata_and_api_use_the_same_predictions():
    metadata = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "backend" / "models" / "model.joblib")
    assert metadata["labels"] == {"0": "Fake", "1": "Real"}
    assert model.classes_.tolist() == [0, 1]
    if not hasattr(model, "calibrated_classifiers_"):
        assert "reuters" not in model.named_steps["vectorizer"].vocabulary_
    external = [json.loads(line) for line in (ROOT / "data" / "external_claims.jsonl").read_text(encoding="utf-8").splitlines()]
    examples = [REPORTED_CHANDRAYAAN] + [item["headline"] + ". " + item["article"] for item in external if item["split"] == "test"][:2]
    with TestClient(app) as client:
        for item in examples:
            direct = (classify(model, metadata, item)["label"] if "abstention" in metadata
                      else metadata["labels"][str(int(model.predict([item])[0]))])
            response = client.post("/predict", json={"text": item})
            assert response.status_code == 200
            assert response.json()["label"] == direct
            assert response.json()["model"] == metadata["selected_model"]
        public_metrics = client.get("/metrics").json()
        assert public_metrics["external_test"] == metadata["external_test"]
        assert public_metrics["external_test_size"] == metadata["external_test_size"]
