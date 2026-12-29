import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend import main as service

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = json.loads((ROOT / "frontend" / "examples.json").read_text(encoding="utf-8"))


def test_four_site_examples_use_the_saved_model():
    assert set(EXAMPLES) == {"indiaai", "ai4bharat", "laptops", "teachers"}
    with TestClient(service.app) as client:
        for name, article in EXAMPLES.items():
            assert len(article) >= 50 and len(article.split()) >= 8, name
            response = client.post("/predict", json={"text": article})
            assert response.status_code == 200, (name, response.text)
            assert response.json()["model"] == service.metadata["selected_model"]
            assert response.json()["label"] == service.metadata["labels"][
                str(int(service.model.predict([article])[0]))
            ]
