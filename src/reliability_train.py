"""Audit ISOT shortcuts, compare classical NLP models, and evaluate external claims.

Run from the repository root with ``python -m src.reliability_train --data-dir ...``.
The external test and diagnostic rows are never used for selection or tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.reliability_preprocessing import normalize_basic, normalize_nltk

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = {"0": "Fake", "1": "Real"}
CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
REPORTED_CHANDRAYAAN = (
    "India successfully landed its Chandrayaan-3 spacecraft near the Moon's south polar "
    "region on August 23, 2023, becoming the fourth country to achieve a soft landing on the Moon."
)


def _simhash(text: str) -> int:
    tokens = text.split()[:160]
    grams = (" ".join(tokens[i:i + 3]) for i in range(max(0, len(tokens) - 2)))
    weights = [0] * 64
    for gram in grams:
        value = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    return sum(1 << bit for bit, weight in enumerate(weights) if weight > 0)


def _near_duplicate_groups(texts: list[str]) -> tuple[list[int], int]:
    """Conservatively group articles whose first 160 words have SimHash distance <=3."""
    parent = list(range(len(texts)))
    hashes = [_simhash(text) for text in texts]
    lengths = [len(text.split()) for text in texts]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    matches = 0

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, value in enumerate(hashes):
        candidates = set()
        for band in range(4):
            candidates.update(buckets[(band, (value >> (band * 16)) & 0xffff)])
        for j in candidates:
            if min(lengths[i], lengths[j]) < 20:
                continue
            if max(lengths[i], lengths[j]) > 1.20 * min(lengths[i], lengths[j]):
                continue
            if (value ^ hashes[j]).bit_count() <= 3:
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
                    matches += 1
        for band in range(4):
            buckets[(band, (value >> (band * 16)) & 0xffff)].append(i)
    return [find(i) for i in range(len(texts))], matches


def load_clean_isot(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    frames = []
    for name, label in (("Fake.csv", 0), ("True.csv", 1)):
        frame = pd.read_csv(data_dir / name)
        required = {"title", "text", "subject", "date"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{name} is missing {required - set(frame.columns)}")
        frame["label"] = label
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    raw_counts = raw.label.value_counts().sort_index().to_dict()
    missing = raw.isna().sum().astype(int).to_dict()
    raw["title"] = raw.title.fillna("").astype(str)
    raw["text"] = raw.text.fillna("").astype(str)
    raw["article"] = (raw.title + " " + raw.text).str.strip()
    raw = raw[raw.article.str.len() >= 50].copy()
    raw["clean_key"] = raw.article.map(normalize_basic)
    empty = int((raw.clean_key.str.len() < 30).sum())
    raw = raw[raw.clean_key.str.len() >= 30].copy()
    conflicts = int((raw.groupby("clean_key").label.nunique() > 1).sum())
    if conflicts:
        ambiguous = raw.groupby("clean_key").label.nunique()
        raw = raw[~raw.clean_key.isin(ambiguous[ambiguous > 1].index)].copy()
    exact_removed = int(raw.duplicated("clean_key").sum())
    raw = raw.drop_duplicates("clean_key").reset_index(drop=True)
    groups, near_matches = _near_duplicate_groups(raw.clean_key.tolist())
    raw["near_group"] = groups
    mixed = raw.groupby("near_group").label.nunique()
    mixed_ids = set(mixed[mixed > 1].index)
    mixed_removed = int(raw.near_group.isin(mixed_ids).sum())
    if mixed_ids:
        raw = raw[~raw.near_group.isin(mixed_ids)].copy()
    near_removed = int(raw.duplicated("near_group").sum())
    raw = raw.drop_duplicates("near_group").reset_index(drop=True)
    audit = {"raw_rows": len(frames[0]) + len(frames[1]),
             "raw_class_counts": {str(k): int(v) for k, v in raw_counts.items()},
             "missing_values": missing, "short_or_empty_removed": empty,
             "exact_duplicates_removed": exact_removed,
             "near_duplicate_pairs_or_merges": near_matches,
             "near_duplicates_removed": near_removed,
             "conflicting_exact_groups": conflicts,
             "conflicting_near_rows_removed": mixed_removed,
             "clean_rows": len(raw),
             "clean_class_counts": {str(k): int(v) for k, v in raw.label.value_counts().sort_index().items()},
             "near_duplicate_method": "64-bit SimHash of first 160 normalized words; Hamming <=3 and word-count difference <=20%"}
    return raw[["title", "article", "label"]], audit


def load_external(path: Path) -> pd.DataFrame:
    data = pd.read_json(path, lines=True)
    required = {"id", "topic", "split", "label", "headline", "article", "evidence_url"}
    if not required.issubset(data.columns):
        raise ValueError(f"External evaluation file is missing {required - set(data.columns)}")
    assert data.id.is_unique and set(data.label) == {0, 1}
    assert set(data.split) == {"validation", "test", "diagnostic"}
    assert all(part.label.value_counts().to_dict() == {0: len(part)//2, 1: len(part)//2}
               for _, part in data.groupby("split"))
    assert data.groupby("topic").split.nunique().eq(1).all()
    data["full_text"] = (data.headline + ". " + data.article).str.strip()
    return data


def make_pipeline(preprocessing: str, features: str, classifier) -> Pipeline:
    preprocessor = normalize_basic if preprocessing == "basic" else normalize_nltk
    vectorizer_class = TfidfVectorizer if features == "tfidf" else CountVectorizer
    kwargs = dict(preprocessor=preprocessor, ngram_range=(1, 2), min_df=3,
                  max_df=0.95, max_features=25000)
    if features == "tfidf":
        kwargs["sublinear_tf"] = True
    return Pipeline([("vectorizer", vectorizer_class(**kwargs)), ("classifier", classifier)])


def models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Complement Naive Bayes": ComplementNB(alpha=1.0),
        "Linear SVM": LinearSVC(C=1.0, class_weight="balanced", random_state=SEED),
        "Passive Aggressive": SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1",
                                            eta0=1.0, max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, min_samples_leaf=2, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=60, max_depth=14,
                                                  n_jobs=-1, random_state=SEED),
    }


def measure(model, text, truth) -> dict:
    begin = time.perf_counter()
    prediction = model.predict(text)
    elapsed = time.perf_counter() - begin
    return {"accuracy": float(accuracy_score(truth, prediction)),
            "precision_macro": float(precision_score(truth, prediction, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(truth, prediction, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(truth, prediction, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
            "classification_report": classification_report(truth, prediction, target_names=["Fake", "Real"], zero_division=0),
            "prediction_seconds": float(elapsed), "prediction_ms_per_article": float(1000 * elapsed / len(text))}


def _top_features(model: Pipeline) -> dict:
    names = model.named_steps["vectorizer"].get_feature_names_out()
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
        real = np.argsort(weights)[-20:][::-1]
        fake = np.argsort(weights)[:20]
        return {"real": [[names[i], float(weights[i])] for i in real],
                "fake": [[names[i], float(weights[i])] for i in fake]}
    if hasattr(classifier, "feature_importances_"):
        weights = classifier.feature_importances_
        top = np.argsort(weights)[-30:][::-1]
        return {"top": [[names[i], float(weights[i])] for i in top]}
    if hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        return {"real": [[names[i], float(weights[i])] for i in np.argsort(weights)[-20:][::-1]],
                "fake": [[names[i], float(weights[i])] for i in np.argsort(weights)[:20]]}
    return {}


def _nltk_ready() -> None:
    import nltk
    corpus_dir = ROOT / "data" / "nltk_data"
    corpus_dir.mkdir(exist_ok=True)
    nltk.data.path.insert(0, str(corpus_dir))
    for package in ("stopwords", "wordnet", "omw-1.4"):
        if not nltk.download(package, download_dir=str(corpus_dir), quiet=True):
            raise RuntimeError(f"NLTK resource unavailable: {package}")


def _sample(frame: pd.DataFrame, per_class: int) -> pd.DataFrame:
    return pd.concat([frame[frame.label == label].sample(n=min(per_class, (frame.label == label).sum()), random_state=SEED)
                      for label in (0, 1)]).sample(frac=1, random_state=SEED)


def run(data_dir: Path, *, save: bool = True,
        preloaded: tuple[pd.DataFrame, dict] | None = None) -> dict:
    _nltk_ready()
    external = load_external(ROOT / "data" / "external_claims.jsonl")
    validation = external[external.split == "validation"]
    final_external = external[external.split == "test"]
    diagnostic = external[external.split == "diagnostic"]
    data, audit = preloaded if preloaded is not None else load_clean_isot(data_dir)
    print("Clean ISOT:", audit["clean_rows"], audit["clean_class_counts"], flush=True)
    train, isot_test = train_test_split(data, test_size=0.20, stratify=data.label, random_state=SEED)
    dev = _sample(train, per_class=2000)
    cv_sample = _sample(train, per_class=4000)

    old = joblib.load(ROOT / "backend" / "models" / "legacy_decision_tree.joblib")
    before = {part: measure(old, subset.full_text, subset.label)
              for part, subset in (("validation", validation), ("test", final_external), ("diagnostic", diagnostic))}
    print("Old external test F1:", before["test"]["f1_macro"], flush=True)

    feature_experiments = []
    for preprocessing in ("basic", "nltk"):
        for features in ("bow", "tfidf"):
            candidate = make_pipeline(preprocessing, features, models()["Logistic Regression"])
            begin = time.perf_counter()
            scores = cross_val_score(candidate, dev.article, dev.label, scoring="f1_macro",
                                     cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED), n_jobs=1)
            candidate.fit(dev.article, dev.label)
            val = measure(candidate, validation.full_text, validation.label)
            row = {"preprocessing": preprocessing, "features": features,
                   "cv_f1_macro": float(scores.mean()), "cv_f1_std": float(scores.std()),
                   "validation_f1_macro": val["f1_macro"], "validation_accuracy": val["accuracy"],
                   "training_seconds": time.perf_counter() - begin}
            feature_experiments.append(row)
            print("Feature experiment:", preprocessing, features, row["validation_f1_macro"], flush=True)
    feature_experiments.sort(key=lambda row: (row["validation_f1_macro"], row["cv_f1_macro"], -row["training_seconds"]), reverse=True)
    preprocessing = feature_experiments[0]["preprocessing"]
    features = feature_experiments[0]["features"]
    print("Selected representation:", preprocessing, features, flush=True)

    candidates = {}
    comparison = []
    for name, classifier in models().items():
        candidate = make_pipeline(preprocessing, features, classifier)
        begin = time.perf_counter()
        scores = cross_val_score(candidate, cv_sample.article, cv_sample.label,
                                 scoring="f1_macro", cv=CV, n_jobs=1)
        candidate.fit(train.article, train.label)
        seconds = time.perf_counter() - begin
        candidates[name] = candidate
        val = measure(candidate, validation.full_text, validation.label)
        row = {"model": name, "cv_f1_macro": float(scores.mean()),
               "cv_f1_std": float(scores.std()), "validation": val,
               "training_seconds": float(seconds),
               "train_accuracy": float(accuracy_score(train.label, candidate.predict(train.article)))}
        comparison.append(row)
        print("Model:", name, "CV", row["cv_f1_macro"], "external validation", val["f1_macro"], flush=True)

    ranked = sorted(comparison, key=lambda row: (row["validation"]["f1_macro"], row["cv_f1_macro"],
                                                 -row["cv_f1_std"]), reverse=True)
    grids = {
        "Logistic Regression": {"classifier__C": [0.3, 2.0]},
        "Multinomial Naive Bayes": {"classifier__alpha": [0.3, 2.0]},
        "Complement Naive Bayes": {"classifier__alpha": [0.3, 2.0]},
        "Linear SVM": {"classifier__C": [0.3, 2.0]},
        "Passive Aggressive": {"classifier__eta0": [0.5, 2.0]},
        "Decision Tree": {"classifier__max_depth": [12, 25], "classifier__min_samples_leaf": [2, 5]},
        "Random Forest": {"classifier__max_depth": [10, 18], "classifier__n_estimators": [40, 70]},
    }
    tuned = []
    for row in ranked[:2]:
        name = row["model"]
        begin = time.perf_counter()
        search = GridSearchCV(make_pipeline(preprocessing, features, models()[name]),
                              grids[name], scoring="f1_macro", cv=CV, n_jobs=1, refit=True)
        search.fit(cv_sample.article, cv_sample.label)
        chosen = make_pipeline(preprocessing, features, search.best_estimator_.named_steps["classifier"])
        chosen.fit(train.article, train.label)
        elapsed = time.perf_counter() - begin
        val = measure(chosen, validation.full_text, validation.label)
        candidate_name = name + " (tuned)"
        candidates[candidate_name] = chosen
        tuned.append({"model": candidate_name, "base_model": name, "parameters": search.best_params_,
                      "cv_f1_macro": float(search.best_score_), "validation": val,
                      "training_seconds": float(elapsed),
                      "train_accuracy": float(accuracy_score(train.label, chosen.predict(train.article)))})
        print("Tuned:", candidate_name, "CV", search.best_score_, "external validation", val["f1_macro"], flush=True)

    all_comparisons = comparison + tuned
    winner = max(all_comparisons, key=lambda row: (row["validation"]["f1_macro"], row["cv_f1_macro"],
                                                   -row["validation"]["prediction_ms_per_article"]))
    selected_name = winner["model"]
    selected = candidates[selected_name]
    print("SELECTED BEFORE FINAL TEST:", selected_name, flush=True)
    for row in all_comparisons:
        model = candidates[row["model"]]
        row["isot_test"] = measure(model, isot_test.article, isot_test.label)
        row["isot_train_test_accuracy_gap"] = row["train_accuracy"] - row["isot_test"]["accuracy"]

    external_test = measure(selected, final_external.full_text, final_external.label)
    headline_test = measure(selected, final_external.headline, final_external.label)
    diagnostic_result = measure(selected, diagnostic.full_text, diagnostic.label)
    predictions = []
    for _, item in external.iterrows():
        predictions.append({"id": item.id, "split": item.split, "topic": item.topic,
                            "truth": int(item.label),
                            "old_full": int(old.predict([item.full_text])[0]),
                            "new_full": int(selected.predict([item.full_text])[0]),
                            "new_headline": int(selected.predict([item.headline])[0])})
    reported_examples = {
        "user_chandrayaan_exact": {"text": REPORTED_CHANDRAYAAN, "truth": 1,
                                   "old_prediction": int(old.predict([REPORTED_CHANDRAYAAN])[0]),
                                   "new_prediction": int(selected.predict([REPORTED_CHANDRAYAAN])[0])},
        "who_sourced_paraphrase": {"text": diagnostic.loc[diagnostic.label == 1, "full_text"].iloc[0],
                                  "truth": 1,
                                  "old_prediction": int(old.predict(diagnostic.loc[diagnostic.label == 1, "full_text"])[0]),
                                  "new_prediction": int(selected.predict(diagnostic.loc[diagnostic.label == 1, "full_text"])[0])},
    }
    results = {
        "dataset": "ISOT Fake News Dataset plus source-linked external claim checks",
        "dataset_source": "University of Victoria ISOT Research Lab; external evidence URLs in data/external_claims.jsonl",
        "labels": LABELS, "selected_model": selected_name,
        "selection_rule": "Highest external validation macro F1, then ISOT training-fold CV macro F1; external test sealed until selection",
        "preprocessing": preprocessing, "features": features,
        "audit": audit, "train_size": len(train), "isot_test_size": len(isot_test),
        "external_validation_size": len(validation), "external_test_size": len(final_external),
        "feature_experiments": feature_experiments, "comparison": all_comparisons,
        "external_before": before, "external_test": external_test,
        "external_headline_test": headline_test, "diagnostic": diagnostic_result,
        "external_predictions": predictions, "reported_examples": reported_examples,
        "top_features": _top_features(selected),
        "warning": "A text-style classifier cannot verify facts or the provenance of images and videos. External evaluation is small and may not represent future news."
    }
    if save:
        output = ROOT / "results" / "reliability_metrics.json"
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        joblib.dump(selected, ROOT / "backend" / "models" / "reliability_model.joblib", compress=3)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("ISOT_DATA_DIR", ROOT / "data")))
    args = parser.parse_args()
    run(args.data_dir)
