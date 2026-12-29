"""Second NewsLens experiment: broader data, text representations and abstention.

Run with ISOT_DATA_DIR and EXTERNAL_DATA_DIR set to local cache folders. The
Zenodo collection is loaded only after model and abstention policy selection.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedGroupKFold,
                                     train_test_split, cross_val_score)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.reliability_preprocessing import normalize_basic, normalize_nltk
from src.reliability_train import LABELS, REPORTED_CHANDRAYAAN, _top_features, load_clean_isot, load_external
from src.robust_data import bharat_native_claims, zenodo_final_articles
from src.robust_inference import classify
from src.robust_preprocessing import (TextSignals, entity_candidates, normalize_char,
                                      normalize_preserve, normalize_stem)


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PREPROCESSORS = {"basic": normalize_basic, "nltk_original": normalize_nltk,
                 "lemma_preserve": normalize_preserve, "stem_preserve": normalize_stem}


def representation(kind: str, preprocessing: str = "lemma_preserve", *, max_features: int = 25000,
                   ngrams: tuple[int, int] = (1, 2), min_df: int = 3, max_df: float = .95):
    word = TfidfVectorizer(preprocessor=PREPROCESSORS[preprocessing], ngram_range=ngrams,
                           max_features=max_features, min_df=min_df, max_df=max_df,
                           sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(preprocessor=normalize_char, analyzer="char_wb",
                           ngram_range=(3, 5), max_features=40000, min_df=4,
                           sublinear_tf=True, dtype=np.float32)
    if kind == "bow":
        return CountVectorizer(preprocessor=PREPROCESSORS[preprocessing], ngram_range=ngrams,
                               max_features=max_features, min_df=min_df, max_df=max_df)
    if kind == "word":
        return word
    if kind == "char":
        return char
    if kind == "word_char":
        return FeatureUnion([("word", word), ("char", char)])
    if kind == "word_char_signals":
        return FeatureUnion([("word", word), ("char", char), ("signals", TextSignals())])
    if kind == "word_char_entities":
        entities = CountVectorizer(tokenizer=entity_candidates, token_pattern=None,
                                   lowercase=False, min_df=3, max_features=6000, binary=True)
        return FeatureUnion([("word", word), ("char", char), ("entities", entities)])
    raise ValueError(kind)


def classifiers() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Complement Naive Bayes": ComplementNB(alpha=1.0),
        "Linear SVM": LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000),
        "Passive Aggressive": SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1",
                                            eta0=1.0, max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, min_samples_leaf=2, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=60, max_depth=14,
                                                  n_jobs=-1, random_state=SEED),
        "SGD Classifier": SGDClassifier(loss="modified_huber", alpha=1e-4,
                                        class_weight="balanced", random_state=SEED),
        "Soft Voting": VotingClassifier(estimators=[
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)),
            ("nb", MultinomialNB(alpha=1.0)),
            ("svc", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED,
                                                      max_iter=5000),
                                           method="sigmoid", cv=3))], voting="soft", n_jobs=1),
    }


def metrics(model, texts, labels) -> dict:
    start = time.perf_counter()
    prediction = model.predict(texts)
    elapsed = time.perf_counter() - start
    result = {"accuracy": float(accuracy_score(labels, prediction)),
              "precision_macro": float(precision_score(labels, prediction, average="macro", zero_division=0)),
              "recall_macro": float(recall_score(labels, prediction, average="macro", zero_division=0)),
              "f1_macro": float(f1_score(labels, prediction, average="macro", zero_division=0)),
              "confusion_matrix": confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
              "classification_report": classification_report(labels, prediction,
                                                                 target_names=["Fake", "Real"], zero_division=0),
              "prediction_seconds": elapsed,
              "prediction_ms_per_article": elapsed * 1000 / len(texts)}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(texts)[:, 1]
        result["brier_score"] = float(brier_score_loss(labels, probabilities))
    return result


def _development_score(indian: dict, prior: dict) -> float:
    return (indian["f1_macro"] + prior["f1_macro"]) / 2


def _make_frame(isot, bharat, include_bharat=True):
    a = pd.DataFrame({"text": isot.article, "label": isot.label,
                      "group": [f"isot-{i}" for i in isot.index], "source": "ISOT"})
    if not include_bharat:
        return a.reset_index(drop=True)
    b = pd.DataFrame({"text": bharat.text, "label": bharat.label,
                      "group": [f"bharat-{u}" for u in bharat.group], "source": "BharatGather native"})
    return pd.concat([a, b], ignore_index=True)


def _selective_metrics(model, texts, truth, threshold: float, min_words: int,
                       min_coverage: float, vocab: set[str]) -> dict:
    probabilities = model.predict_proba(texts)
    confidence = probabilities.max(axis=1)
    prediction = model.classes_[probabilities.argmax(axis=1)]
    lengths = np.array([len(normalize_basic(s).split()) for s in texts])
    coverage = np.array([len(set(normalize_basic(s).split()) & vocab) /
                         max(1, len(set(normalize_basic(s).split()))) for s in texts])
    accepted = (confidence >= threshold) & (lengths >= min_words) & (coverage >= min_coverage)
    truth = np.asarray(truth)
    correct = prediction == truth
    return {"accepted": int(accepted.sum()), "total": len(truth),
            "coverage": float(accepted.mean()),
            "accuracy_when_answered": float(correct[accepted].mean()) if accepted.any() else None,
            "macro_f1_when_answered": float(f1_score(truth[accepted], prediction[accepted],
                                                       average="macro", zero_division=0)) if accepted.any() else None,
            "errors_when_answered": int((~correct & accepted).sum()),
            "uncertain": int((~accepted).sum()),
            "raw_accuracy": float(correct.mean()),
            "raw_macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
            "brier_score": float(brier_score_loss(truth, probabilities[:, 1]))}


def _temporal_diagnostic(isot_dir: Path, clean: pd.DataFrame, selected) -> dict:
    """Fit on 2016 ISOT and evaluate on 2017, without changing model selection."""
    raw = []
    for filename, label in (("Fake.csv", 0), ("True.csv", 1)):
        frame = pd.read_csv(isot_dir / filename, usecols=["title", "text", "date"])
        frame["label"] = label
        raw.append(frame)
    frame = pd.concat(raw, ignore_index=True)
    frame["article"] = frame.title.fillna("").astype(str) + " " + frame.text.fillna("").astype(str)
    frame["key"] = frame.article.map(normalize_basic)
    frame["year"] = frame.date.astype(str).str.extract(r"(20\d\d)")[0]
    retained = set(clean.article.map(normalize_basic))
    frame = frame[frame.key.isin(retained)].drop_duplicates("key")
    earlier, later = frame[frame.year == "2016"], frame[frame.year == "2017"]
    assert set(earlier.label) == {0, 1} and set(later.label) == {0, 1}
    candidate = clone(selected)
    start = time.perf_counter()
    candidate.fit(earlier.article, earlier.label)
    result = metrics(candidate, later.article, later.label)
    return {"train_year": 2016, "test_year": 2017,
            "train_rows": len(earlier), "test_rows": len(later),
            "train_class_counts": earlier.label.value_counts().sort_index().to_dict(),
            "test_class_counts": later.label.value_counts().sort_index().to_dict(),
            "training_seconds": time.perf_counter() - start, "test": result}


def run(isot_dir: Path, external_dir: Path, *, save: bool = True) -> dict:
    isot, isot_audit = load_clean_isot(isot_dir)
    bharat_train, bharat_dev, bharat_audit = bharat_native_claims(external_dir)
    prior = load_external(ROOT / "data" / "external_claims.jsonl")
    print("Rows:", len(isot), len(bharat_train), len(bharat_dev), len(prior), flush=True)
    isot_train, isot_test = train_test_split(isot, test_size=.2, stratify=isot.label, random_state=SEED)
    # Original ISOT test remains an internal continuity check; no selection uses it.
    fit_isot, calibration_isot = train_test_split(isot_train, test_size=.15,
                                                 stratify=isot_train.label, random_state=SEED)
    # The group-aware Bharat split already separates native claims by fact-check URL.
    fit = _make_frame(fit_isot, bharat_train)
    calibration = _make_frame(calibration_isot, pd.DataFrame(), include_bharat=False)
    cv_isot = pd.concat([fit_isot[fit_isot.label == label].sample(n=3000, random_state=SEED)
                         for label in (0, 1)])
    cv_frame = _make_frame(cv_isot, bharat_train)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    splits = list(cv.split(cv_frame.text, cv_frame.label, cv_frame.group))
    prior_text = prior.full_text

    def eval_dev(candidate):
        indian = metrics(candidate, bharat_dev.text, bharat_dev.label)
        earlier = metrics(candidate, prior_text, prior.label)
        return indian, earlier, _development_score(indian, earlier)

    # A small representation study keeps expensive candidates from multiplying
    # full-data fits. Vectorizers are within each CV pipeline.
    rep_rows = []
    study = cv_frame.sample(n=min(5000, len(cv_frame)), random_state=SEED)
    study_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    study_splits = list(study_cv.split(study.text, study.label, study.group))
    for preprocessing, kind, ngrams in [
        ("basic", "bow", (1, 2)), ("basic", "word", (1, 2)),
        ("nltk_original", "word", (1, 2)), ("lemma_preserve", "word", (1, 2)),
        ("stem_preserve", "word", (1, 2)), ("lemma_preserve", "word", (1, 3)),
        ("basic", "char", (1, 2)), ("lemma_preserve", "word_char", (1, 2)),
        ("lemma_preserve", "word_char_signals", (1, 2)),
        ("lemma_preserve", "word_char_entities", (1, 2)),
    ]:
        start = time.perf_counter()
        candidate = Pipeline([("vectorizer", representation(kind, preprocessing, ngrams=ngrams)),
                              ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))])
        scores = cross_val_score(candidate, study.text, study.label, cv=study_splits,
                                 scoring="f1_macro", n_jobs=1)
        candidate.fit(study.text, study.label)
        indian, earlier, score = eval_dev(candidate)
        row = {"preprocessing": preprocessing, "features": kind, "ngrams": list(ngrams),
               "cv_f1_macro": float(scores.mean()), "indian_dev_f1": indian["f1_macro"],
               "prior_dev_f1": earlier["f1_macro"], "development_score": score,
               "seconds": time.perf_counter() - start}
        rep_rows.append(row)
        print("Representation", preprocessing, kind, ngrams, score, flush=True)
    best_rep = max(rep_rows, key=lambda x: (x["development_score"], x["cv_f1_macro"]))
    preprocessing, kind, ngrams = best_rep["preprocessing"], best_rep["features"], tuple(best_rep["ngrams"])
    print("Selected representation", best_rep, flush=True)

    candidates = {}
    rows = []
    for name, classifier in classifiers().items():
        # Trees on the combined sparse representation are costly and often
        # fragile; keep their fair word-TFIDF baseline visible in the table.
        used_kind = "word" if kind.startswith("word_char") and name in {"Decision Tree", "Random Forest"} else kind
        candidate = Pipeline([("vectorizer", representation(used_kind, preprocessing, ngrams=ngrams)),
                              ("classifier", classifier)])
        start = time.perf_counter()
        scores = cross_val_score(candidate, cv_frame.text, cv_frame.label, cv=splits,
                                 scoring="f1_macro", n_jobs=1)
        candidate.fit(fit.text, fit.label)
        indian, earlier, score = eval_dev(candidate)
        row = {"model": name, "features": used_kind, "cv_f1_macro": float(scores.mean()),
               "cv_f1_std": float(scores.std()), "indian_dev": indian, "prior_dev": earlier,
               "development_score": score, "training_seconds": time.perf_counter() - start,
               "train_accuracy": float(accuracy_score(fit.label, candidate.predict(fit.text)))}
        rows.append(row)
        candidates[name] = candidate
        print("Model", name, score, flush=True)

    # Tune only the two strongest linear models. The nested pipeline keeps
    # preprocessing and vectorization inside every group-aware training fold.
    tunable = [row for row in sorted(rows, key=lambda x: x["development_score"], reverse=True)
               if row["model"] in {"Logistic Regression", "Linear SVM", "Passive Aggressive", "SGD Classifier"}][:2]
    for row in tunable:
        name = row["model"]
        grid = {"vectorizer__max_features": [20000, 35000],
                "vectorizer__min_df": [2, 4]} if kind in {"word", "char", "bow"} else {
                    "vectorizer__word__min_df": [2, 4],
                    "vectorizer__word__max_features": [20000, 35000]}
        if name in {"Logistic Regression", "Linear SVM"}:
            grid["classifier__C"] = [.3, 2.0]
        elif name == "Passive Aggressive":
            grid["classifier__eta0"] = [.5, 2.0]
        else:
            grid["classifier__alpha"] = [1e-5, 1e-4]
        search = RandomizedSearchCV(Pipeline([("vectorizer", representation(kind, preprocessing, ngrams=ngrams)),
                                              ("classifier", classifiers()[name])]), grid,
                                    n_iter=4, random_state=SEED, cv=splits,
                                    scoring="f1_macro", n_jobs=1, refit=False)
        start = time.perf_counter()
        search.fit(cv_frame.text, cv_frame.label)
        candidate = copy.deepcopy(search.estimator).set_params(**search.best_params_)
        candidate.fit(fit.text, fit.label)
        indian, earlier, score = eval_dev(candidate)
        tuned_name = name + " (tuned)"
        rows.append({"model": tuned_name, "features": kind, "cv_f1_macro": float(search.best_score_),
                     "cv_f1_std": None, "indian_dev": indian, "prior_dev": earlier,
                     "development_score": score, "training_seconds": time.perf_counter() - start,
                     "train_accuracy": float(accuracy_score(fit.label, candidate.predict(fit.text))),
                     "best_params": search.best_params_})
        candidates[tuned_name] = candidate
        print("Tuned", tuned_name, score, flush=True)

    winner = max(rows, key=lambda x: (x["development_score"], x["cv_f1_macro"]))
    selected = candidates[winner["model"]]
    print("Selected before final test", winner["model"], flush=True)
    for row in rows:
        row["internal_test"] = metrics(candidates[row["model"]], isot_test.article, isot_test.label)
        row["train_test_accuracy_gap"] = row["train_accuracy"] - row["internal_test"]["accuracy"]
    isot_only = clone(selected)
    isot_only.fit(fit_isot.article, fit_isot.label)
    isot_only_indian, isot_only_prior, isot_only_score = eval_dev(isot_only)
    bharat_all = pd.concat([bharat_train, bharat_dev], ignore_index=True)
    publisher_test = bharat_all[bharat_all.publisher == "boomlive"]
    publisher_train = bharat_all[bharat_all.publisher != "boomlive"]
    publisher_model = clone(selected)
    publisher_frame = _make_frame(fit_isot, publisher_train)
    publisher_model.fit(publisher_frame.text, publisher_frame.label)
    publisher_diagnostic = {"held_out_publisher": "boomlive", "train_rows": len(publisher_frame),
                            "test_rows": len(publisher_test),
                            "test": metrics(publisher_model, publisher_test.text, publisher_test.label)}
    calibrated = CalibratedClassifierCV(FrozenEstimator(selected), method="sigmoid")
    calibrated.fit(calibration.text, calibration.label)
    # The deployment wrapper is itself a complete estimator: its frozen member
    # contains the text normalizer, fitted vectorizer and classifier.
    if isinstance(selected.named_steps["vectorizer"], FeatureUnion):
        vectorizer = dict(selected.named_steps["vectorizer"].transformer_list)["word"]
    elif isinstance(selected.named_steps["vectorizer"], (CountVectorizer, TfidfVectorizer)) and winner["features"] != "char":
        vectorizer = selected.named_steps["vectorizer"]
    else:
        vectorizer = None
    vocab = set(vectorizer.vocabulary_) if vectorizer is not None else set()
    train_coverage = [len(set(normalize_basic(t).split()) & vocab) /
                      max(1, len(set(normalize_basic(t).split())))
                      for t in fit.text.sample(n=min(2000, len(fit)), random_state=SEED)]
    min_coverage = float(np.quantile(train_coverage, .05)) if vocab else 0.0
    dev_text = pd.concat([bharat_dev.text, prior_text], ignore_index=True)
    dev_label = pd.concat([bharat_dev.label, prior.label], ignore_index=True)
    # Select a nontrivial threshold solely on development cases. If no setting
    # reaches 75% answered accuracy, abstain on low-evidence cases instead of
    # inventing a reliable threshold.
    policies = []
    for threshold in np.arange(.50, .991, .025):
        result = _selective_metrics(calibrated, dev_text, dev_label, float(round(threshold, 3)),
                                    12, min_coverage, vocab)
        policies.append({"threshold": float(round(threshold, 3)), **result})
    viable = [p for p in policies if p["threshold"] >= .65 and p["accepted"] >= 30
              and p["accuracy_when_answered"] >= .75]
    chosen = max(viable, key=lambda p: (p["coverage"], p["accuracy_when_answered"])) if viable else policies[-1]
    policy = {"threshold": chosen["threshold"], "min_words": 12,
              "min_vocabulary_coverage": min_coverage, "development": chosen,
              "validated_target_met": bool(viable), "threshold_study": policies}
    print("Abstention policy", policy, flush=True)

    # Final evaluation starts here. No choice above can use these labels.
    final, final_audit = zenodo_final_articles(external_dir)
    fit_keys = set(fit.text.map(normalize_basic)) | set(calibration.text.map(normalize_basic))
    final_audit["overlap_with_training_or_calibration_removed"] = int(final.key.isin(fit_keys).sum())
    final = final[~final.key.isin(fit_keys)].reset_index(drop=True)
    final_audit["rows_after_overlap_check"] = len(final)
    existing = joblib.load(ROOT / "backend" / "models" / "legacy_passive_aggressive.joblib")
    final_before = metrics(existing, final.text, final.label)
    final_isot_only = metrics(isot_only, final.text, final.label)
    final_after = metrics(calibrated, final.text, final.label)
    final_headlines = metrics(calibrated, final.headline, final.label)
    final_selective = _selective_metrics(calibrated, final.text, final.label,
                                          policy["threshold"], policy["min_words"],
                                          min_coverage, vocab)
    internal_before = metrics(existing, isot_test.article, isot_test.label)
    internal_after = metrics(calibrated, isot_test.article, isot_test.label)
    temporal = _temporal_diagnostic(isot_dir, isot, selected)
    challenge = pd.read_json(ROOT / "data" / "development_challenges.jsonl", lines=True)
    challenge_results = [{"id": item.id, "pair": item.pair, "topic": item.topic,
                          "truth": int(item.label),
                          "old_prediction": int(existing.predict([item.text])[0]),
                          "new_raw_prediction": int(calibrated.predict([item.text])[0]),
                          "new_website_output": classify(calibrated, {"labels": LABELS, "abstention": policy},
                                                         item.text)["label"]}
                         for _, item in challenge.iterrows()]
    print("Final before/after F1", final_before["f1_macro"], final_after["f1_macro"], flush=True)
    results = {"labels": LABELS, "selected_model": winner["model"],
               "preprocessing": preprocessing, "features": kind, "ngrams": list(ngrams),
               "dataset": "Full cleaned ISOT plus group-split native Indian claims",
               "dataset_source": "ISOT, BharatGather CC BY 4.0; Zenodo 22068587 CC BY 4.0 for final test",
               "isot_audit": isot_audit, "bharat_audit": bharat_audit, "final_audit": final_audit,
               "fit_rows": len(fit), "calibration_rows": len(calibration),
               "isot_test_size": len(isot_test), "indian_dev_size": len(bharat_dev),
               "prior_dev_size": len(prior), "external_test_size": len(final),
               "representation_comparison": rep_rows, "comparison": rows,
               "selection_rule": "Mean of Indian development and prior-claim development macro F1, then group-aware CV macro F1; Zenodo test sealed until selection",
               "abstention": policy, "external_before": final_before, "external_test": final_after,
               "isot_only_ablation": {"indian_dev": isot_only_indian, "prior_dev": isot_only_prior,
                                      "development_score": isot_only_score, "external_test": final_isot_only},
               "external_selective": final_selective, "internal_before": internal_before,
               "internal_test": internal_after,
               "external_headline_test": final_headlines,
               "temporal_diagnostic": temporal,
               "publisher_diagnostic": publisher_diagnostic,
               "top_features": _top_features(selected),
               "development_challenges": challenge_results,
               "reported_examples": {"chandrayaan": int(calibrated.predict([REPORTED_CHANDRAYAAN])[0])},
               "warning": "Statistical text classification cannot verify factual claims. Uncertain means the calibrated model lacks sufficient validated evidence for a likely label. Even likely labels can be wrong."}
    if save:
        (ROOT / "results" / "robustness_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        joblib.dump(calibrated, ROOT / "backend" / "models" / "robustness_model.joblib", compress=3)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--isot-dir", type=Path, default=Path(os.getenv("ISOT_DATA_DIR", ROOT / "data")))
    parser.add_argument("--external-dir", type=Path, default=Path(os.getenv("EXTERNAL_DATA_DIR", ROOT / "data")))
    args = parser.parse_args()
    run(args.isot_dir, args.external_dir)
