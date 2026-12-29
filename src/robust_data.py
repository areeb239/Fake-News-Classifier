"""Audited, locally cached external datasets for the robustness experiment.

Raw third-party articles stay outside the repository. The hashes pin the exact
files used for the reported experiment; no model or generated claim supplies labels.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.reliability_preprocessing import normalize_basic
from src.reliability_train import _near_duplicate_groups


SOURCES = {
    "BharatGather_train.json": (
        "https://huggingface.co/datasets/l3cube-pune/BharatGather/resolve/8ef4f2ff27a53420e5ae66e4f634acd9be9dd91e/train.json",
        "0d68c47c24d57178d486a57dfa2c3adf62c6ec8a9d9ac65e13a265778b91a5d4",
    ),
    "BharatGather_test.json": (
        "https://huggingface.co/datasets/l3cube-pune/BharatGather/resolve/8ef4f2ff27a53420e5ae66e4f634acd9be9dd91e/test.json",
        "4c6194051773247bef1f1326c7747916a9841348bca72db4768dde161639ddf3",
    ),
    "zenodo_22068587.zip": (
        "https://zenodo.org/api/records/22068587/files/data_paper_gambarra.zip/content",
        "e2ffcb7e1a62942d2a4814e4a690af6d9e51afb051fab8c89b87cfa604aa7450",
    ),
}


def ensure_source(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    url, expected = SOURCES[name]
    target = folder / name
    if not target.exists():
        with urllib.request.urlopen(url, timeout=180) as response, target.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected hash for {target}: {digest}")
    return target


def bharat_native_claims(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Group-split non-synthetic Indian Fact/Claim fields by original fact-check URL.

    These are short claims/corrections, not whole articles. They are an
    optional, limited source of recent Indian examples and a diagnostic set.
    """
    records = []
    for name in ("BharatGather_train.json", "BharatGather_test.json"):
        records.extend(json.loads(ensure_source(folder, name).read_text(encoding="utf-8")))
    rows = []
    for record in records:
        if (record.get("content_type") != "fact_checked"
                or record.get("language") != "English"
                or str(record.get("src", "")).lower() not in {"factly", "boomlive", "newsmeter"}):
            continue
        value = re.sub(r"(?i)^\s*(?:claim|fact)\s*:\s*", "", str(record.get("training_text") or "")).strip()
        value = re.sub(r"(?i)^\s*(?:the )?claim is (?:false|misleading|fake|true|correct|incorrect)\s*[.!:-]?\s*", "", value)
        value = re.sub(r"(?i)\b(?:hence|therefore),? the claim (?:is|made in the post is) (?:false|misleading|fake|true|incorrect)\.?", "", value)
        if len(value) < 50:
            continue
        rows.append({"id": str(record["id"]), "text": value,
                     "label": int(record["label"]), "group": str(record["url"]),
                     "publisher": str(record["src"]).lower()})
    frame = pd.DataFrame(rows)
    frame["key"] = frame.text.map(normalize_basic)
    conflict_keys = set(frame.groupby("key").label.nunique().loc[lambda series: series > 1].index)
    frame = frame[~frame.key.isin(conflict_keys)].drop_duplicates("key").reset_index(drop=True)
    near_groups, near_pairs = _near_duplicate_groups(frame.key.tolist())
    frame["near_group"] = near_groups
    mixed = set(frame.groupby("near_group").label.nunique().loc[lambda series: series > 1].index)
    mixed_rows = int(frame.near_group.isin(mixed).sum())
    frame = frame[~frame.near_group.isin(mixed)].drop_duplicates("near_group").reset_index(drop=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, dev_idx = next(splitter.split(frame, frame.label, groups=frame.group))
    train, dev = frame.iloc[train_idx].reset_index(drop=True), frame.iloc[dev_idx].reset_index(drop=True)
    assert not (set(train.group) & set(dev.group))
    audit = {"rows": len(frame), "class_counts": frame.label.value_counts().sort_index().to_dict(),
             "publisher_counts": frame.publisher.value_counts().to_dict(),
             "unique_events": frame.group.nunique(), "conflicting_keys_removed": len(conflict_keys),
             "near_duplicate_pairs_or_merges": near_pairs,
             "conflicting_near_rows_removed": mixed_rows,
             "train_rows": len(train), "dev_rows": len(dev),
             "train_class_counts": train.label.value_counts().sort_index().to_dict(),
             "dev_class_counts": dev.label.value_counts().sort_index().to_dict(),
             "note": "Fact/Claim summaries are not whole articles; explicit verdict prefixes removed."}
    return train, dev, audit


def zenodo_final_articles(folder: Path) -> tuple[pd.DataFrame, dict]:
    """Load the 184 original English articles, excluding model-output files."""
    path = ensure_source(folder, "zenodo_22068587.zip")
    rows = []
    with zipfile.ZipFile(path) as archive:
        for category, label in (("falsas", 0), ("verdadeiras", 1)):
            names = sorted(name for name in archive.namelist()
                           if re.fullmatch(rf"dados/noticias/{category}/\d+\.txt", name))
            for name in names:
                value = archive.read(name).decode("utf-8", errors="replace")
                if label == 0:
                    value = re.sub(r"(?im)^url_(?:fake|true)_news(?:_\d+)?\s*=.*$", " ", value)
                    value = re.sub(r"<[^>]+>", " ", value)
                headline = next((line.strip() for line in value.splitlines() if line.strip()), "")
                value = re.sub(r"\s+", " ", value).strip()
                rows.append({"id": name, "headline": headline, "text": value, "label": label})
    frame = pd.DataFrame(rows)
    frame["key"] = frame.text.map(normalize_basic)
    conflicting = set(frame.groupby("key").label.nunique().loc[lambda series: series > 1].index)
    frame = frame[~frame.key.isin(conflicting)].drop_duplicates("key").reset_index(drop=True)
    audit = {"rows": len(frame), "class_counts": frame.label.value_counts().sort_index().to_dict(),
             "conflicting_keys_removed": len(conflicting), "source": "Zenodo 22068587, CC BY 4.0",
             "note": "Original full articles only; publisher text can still create style shortcuts."}
    return frame, audit
