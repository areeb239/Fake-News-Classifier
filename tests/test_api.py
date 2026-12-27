from fastapi.testclient import TestClient
from backend.main import app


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
        response = client.post("/predict", json={"text": "The article describes a public meeting and a policy statement published after a committee hearing today."})
        assert response.status_code == 200
        data = response.json()
        assert data["label"] in {"Fake", "Real"}
        assert data["confidence"] is None

