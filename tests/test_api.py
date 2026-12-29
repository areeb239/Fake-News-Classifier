from fastapi.testclient import TestClient
from backend.main import app
from src.robust_inference import classify
from backend import main as service


def test_metadata_and_validation():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["model_available"] is True
        assert client.get("/metrics").status_code == 200
        assert client.get("/model-info").status_code == 200
        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={"text": 12}).status_code == 422
        assert client.post("/predict", json={"text": "x " * 11000}).status_code == 422


def test_prediction_uses_model():
    with TestClient(app) as client:
        sample = "The article describes a public meeting and a policy statement published after a committee hearing today."
        response = client.post("/predict", json={"text": sample})
        assert response.status_code == 200
        data = response.json()
        if "abstention" in service.metadata:
            direct = classify(service.model, service.metadata, sample)
            assert data["label"] == direct["label"]
            assert data["reason"] == direct["reason"]
            assert data["confidence"] == (None if direct["reason"] else direct["confidence"])
            short = "A brief local report says officials changed plans today."
            short_response = client.post("/predict", json={"text": short})
            assert short_response.status_code == 200
            assert short_response.json()["label"] == "Uncertain"
            assert short_response.json()["confidence"] is None
        else:
            assert data["label"] in {"Fake", "Real"}
            assert data["confidence"] is None

