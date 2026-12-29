"""Reproducible classical text variants for the second reliability experiment."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

from src.reliability_preprocessing import _nltk_resources, normalize_basic, strip_source_cues


@lru_cache(maxsize=60000)
def normalize_preserve(text: str) -> str:
    """Keep dates, numbers, names as words, and negation during lemmatization."""
    from nltk.stem import WordNetLemmatizer

    _, ignored, _ = _nltk_resources()
    lemma = WordNetLemmatizer()
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", normalize_basic(text))
    return " ".join(lemma.lemmatize(token) for token in tokens if token not in ignored)


@lru_cache(maxsize=60000)
def normalize_stem(text: str) -> str:
    from nltk.stem import PorterStemmer

    _, ignored, _ = _nltk_resources()
    stemmer = PorterStemmer()
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", normalize_basic(text))
    return " ".join(stemmer.stem(token) for token in tokens if token not in ignored)


@lru_cache(maxsize=60000)
def normalize_char(text: str) -> str:
    return re.sub(r"\s+", " ", strip_source_cues(text).lower()).strip()


class TextSignals(BaseEstimator, TransformerMixin):
    """Small, sparse numeric feature block; compared but never assumed useful."""

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        rows = []
        for text in x:
            value = normalize_basic(text)
            tokens = value.split()
            rows.append([np.log1p(len(tokens)),
                         min(sum(token.isdigit() for token in tokens), 20) / 20,
                         min(sum(token in {"no", "not", "nor", "never"} for token in tokens), 10) / 10,
                         min(len(set(tokens)) / max(1, len(tokens)), 1)])
        return csr_matrix(np.asarray(rows, dtype=np.float32) * 0.1)


def entity_candidates(text: str) -> list[str]:
    """Classical capitalization-based entity candidates, used only for audit."""
    value = strip_source_cues(text)
    return re.findall(r"\b(?:[A-Z][a-z]+(?:[- ][A-Z][a-z]+){0,3}|[A-Z]{2,})\b", value)
