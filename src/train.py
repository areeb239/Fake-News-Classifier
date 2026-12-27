"""Train and evaluate text classifiers on the original ISOT CSV files."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import normalize_text

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_data(data_dir: Path, max_per_class: int | None):
    frames = []
    source_counts = {}
    for name, label in (("Fake.csv", 0), ("True.csv", 1)):
        frame = pd.read_csv(data_dir / name)
        source_counts[name] = len(frame)
        frame["label"] = label
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    missing = raw.isna().sum().astype(int).to_dict()
    raw["title"] = raw["title"].fillna("").astype(str)
    raw["text"] = raw["text"].fillna("").astype(str)
    raw["article"] = (raw["title"] + " " + raw["text"]).str.strip()
    raw = raw[raw["article"].str.len() >= 50].copy()
    raw["key"] = raw["article"].map(normalize_text)
    conflicts = int((raw.groupby("key")["label"].nunique() > 1).sum())
    duplicates = int(raw.duplicated("key").sum())
    raw = raw.drop_duplicates("key").copy()
    if max_per_class:
        raw = raw.groupby("label", group_keys=False).sample(n=min(max_per_class, raw.groupby("label").size().min()), random_state=SEED)
    return raw.reset_index(drop=True), {"original_rows": source_counts, "missing_values": missing, "duplicate_articles_removed": duplicates, "conflicting_duplicate_groups": conflicts}


def plot_eda(data, audit, figures: Path):
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=data, x="label", order=[0, 1])
    plt.xticks([0, 1], ["Fake", "Real"])
    plt.title("Class distribution after cleaning")
    plt.tight_layout(); plt.savefig(figures / "class_distribution.png", dpi=150); plt.close()
    lengths = data.assign(words=data["article"].str.split().str.len())
    plt.figure(figsize=(7, 4))
    sns.histplot(data=lengths, x="words", hue="label", bins=50, log_scale=True)
    plt.title("Article length in words")
    plt.tight_layout(); plt.savefig(figures / "article_length.png", dpi=150); plt.close()
    subject = data.groupby(["subject", "label"]).size().reset_index(name="articles")
    plt.figure(figsize=(9, 4))
    sns.barplot(data=subject, x="subject", y="articles", hue="label")
    plt.xticks(rotation=35, ha="right")
    plt.title("Subject distribution by label")
    plt.tight_layout(); plt.savefig(figures / "subjects.png", dpi=150); plt.close()
    tokens = Counter()
    for article in data["article"]:
        tokens.update(word for word in normalize_text(article).split() if len(word) > 3)
    common = tokens.most_common(15)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=[count for _, count in common], y=[word for word, _ in common])
    plt.title("Frequent words in the training sample")
    plt.tight_layout(); plt.savefig(figures / "frequent_words.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4))
    sns.barplot(x=list(audit["missing_values"].keys()), y=list(audit["missing_values"].values()))
    plt.xticks(rotation=35, ha="right")
    plt.title("Missing values before cleaning")
    plt.tight_layout(); plt.savefig(figures / "missing_values.png", dpi=150); plt.close()
    return {"rows_after_cleaning": len(data), "class_distribution": {"fake": int((data.label == 0).sum()), "real": int((data.label == 1).sum())}, "median_words": lengths.groupby("label")["words"].median().to_dict(), "frequent_words": common, **audit}


def pipeline(classifier):
    return Pipeline([("tfidf", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), min_df=3, max_df=.95, max_features=30000, sublinear_tf=True)), ("classifier", classifier)])


def run(data_dir: Path, max_per_class: int | None):
    data, audit = load_data(data_dir, max_per_class)
    if data.label.nunique() != 2 or min(data.label.value_counts()) < 20:
        raise ValueError("At least 20 usable articles per class are required")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    eda = plot_eda(data, audit, results / "figures")
    train, test = train_test_split(data, test_size=.2, stratify=data.label, random_state=SEED)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=20, n_jobs=-1, random_state=SEED),
        "Passive Aggressive": SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, max_iter=1000, random_state=SEED),
        "Linear SVM": LinearSVC(random_state=SEED),
    }
    comparisons = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for name, classifier in models.items():
        model = pipeline(classifier)
        cv_f1 = cross_val_score(model, train.article, train.label, scoring="f1_macro", cv=cv, n_jobs=1)
        model.fit(train.article, train.label)
        predicted = model.predict(test.article)
        comparisons.append({"model": name, "cv_f1_macro_mean": float(cv_f1.mean()), "cv_f1_macro_std": float(cv_f1.std()), "test_accuracy": float(accuracy_score(test.label, predicted)), "test_precision_macro": float(precision_score(test.label, predicted, average="macro")), "test_recall_macro": float(recall_score(test.label, predicted, average="macro")), "test_f1_macro": float(f1_score(test.label, predicted, average="macro")), "train_f1_macro": float(f1_score(train.label, model.predict(train.article), average="macro"))})
        print(name, comparisons[-1]["test_f1_macro"], flush=True)
    selected = max(comparisons, key=lambda x: (x["cv_f1_macro_mean"], -x["cv_f1_macro_std"]))
    final = pipeline(clone(models[selected["model"]])).fit(train.article, train.label)
    prediction = final.predict(test.article)
    matrix = confusion_matrix(test.label, prediction, labels=[0, 1]).tolist()
    scores = final.predict_proba(test.article)[:, 1] if hasattr(final, "predict_proba") else None
    metadata = {"dataset": "ISOT Fake News Dataset", "dataset_source": "University of Victoria ISOT Research Lab", "labels": {"0": "Fake", "1": "Real"}, "selected_model": selected["model"], "selection_rule": "Highest training-fold cross-validation macro F1; test set held out", "sample_limit_per_class": max_per_class, "train_size": len(train), "test_size": len(test), "eda": eda, "comparison": comparisons, "selected_metrics": next(item for item in comparisons if item["model"] == selected["model"]), "confusion_matrix": matrix, "roc_auc": float(roc_auc_score(test.label, scores)) if scores is not None else None, "confidence_available": False, "warning": "Dataset labels are source-associated; this model does not verify factual claims."}
    (ROOT / "backend" / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(final, ROOT / "backend" / "models" / "model.joblib", compress=3)
    (results / "metrics.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    plt.figure(figsize=(8, 4)); sns.barplot(x=[x["test_f1_macro"] for x in comparisons], y=[x["model"] for x in comparisons]); plt.xlim(0, 1); plt.xlabel("Held-out macro F1"); plt.tight_layout(); plt.savefig(results / "figures" / "model_comparison.png", dpi=150); plt.close()
    plt.figure(figsize=(5, 4)); sns.heatmap(matrix, annot=True, fmt="d", xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"]); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(results / "figures" / "confusion_matrix.png", dpi=150); plt.close()
    print("Selected:", selected["model"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--max-per-class", type=int, default=None)
    args = parser.parse_args()
    run(args.data_dir, args.max_per_class)
