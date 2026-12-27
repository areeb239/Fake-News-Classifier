import json
from pathlib import Path
import joblib
from src.preprocessing import normalize_text


ROOT = Path(__file__).resolve().parents[1]


def test_text_normalization_preserves_negation():
    assert "not true" in normalize_text("<p>NOT true!</p>")
    assert "URL".lower() in normalize_text("Visit https://example.com now")


def test_saved_model_and_metrics_agree():
    model = joblib.load(ROOT / "backend" / "models" / "model.joblib")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    assert set(model.predict(["A new report was released after the committee meeting."])) <= {0, 1}
    assert metrics["selected_model"] in [row["model"] for row in metrics["comparison"]]

