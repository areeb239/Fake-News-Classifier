"""One abstaining prediction rule shared by Python callers and FastAPI."""
from __future__ import annotations

from sklearn.pipeline import FeatureUnion

from src.reliability_preprocessing import normalize_basic


def _word_vocabulary(model) -> set[str]:
    estimator = getattr(model, "estimator", model)
    estimator = getattr(estimator, "estimator", estimator)
    vectorizer = estimator.named_steps["vectorizer"]
    if isinstance(vectorizer, FeatureUnion):
        vectorizer = dict(vectorizer.transformer_list).get("word")
    return set(getattr(vectorizer, "vocabulary_", {}))


def classify(model, metadata: dict, text: str) -> dict:
    """Return calibrated model label or Uncertain using a validated policy."""
    policy = metadata["abstention"]
    tokens = normalize_basic(text).split()
    probabilities = model.predict_proba([text])[0]
    predicted = int(model.classes_[probabilities.argmax()])
    confidence = float(probabilities.max())
    vocabulary = _word_vocabulary(model)
    coverage = len(set(tokens) & vocabulary) / max(1, len(set(tokens))) if vocabulary else 1.0
    reason = None
    if len(tokens) < policy["min_words"]:
        reason = "This input is too short for a supported label."
    elif coverage < policy["min_vocabulary_coverage"]:
        reason = "Much of this wording is unfamiliar to the training data."
    elif confidence < policy["threshold"]:
        reason = "The calibrated model is not confident enough to choose a likely label."
    return {"label": "Uncertain" if reason else f"Likely {metadata['labels'][str(predicted)]}",
            "predicted_class": predicted, "confidence": confidence,
            "vocabulary_coverage": coverage, "reason": reason}
