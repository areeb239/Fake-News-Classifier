"""Shared text preprocessing for the reliability study and saved pipeline.

These functions are module-level so Joblib can reload a pipeline in FastAPI.
Publisher and web-page boilerplate are removed for *both* training and serving.
"""
from __future__ import annotations

import html
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path


_SOURCE_CUES = re.compile(
    r"(?i)\b(?:reuters|associated press|ap news|21st century wire|"
    r"featured image|read more|image via|story continues|advertisement)\b"
)
_DATELINE = re.compile(r"(?i)\((?:Reuters|AP)\)\s*[-–—]?")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_HTML = re.compile(r"<[^>]*>")
_PUNCTUATION = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")


def strip_source_cues(text: str) -> str:
    """Remove HTML, URLs and known publisher/page boilerplate."""
    value = html.unescape(str(text))
    value = _HTML.sub(" ", value)
    value = _URL.sub(" ", value)
    value = _DATELINE.sub(" ", value)
    return _SOURCE_CUES.sub(" ", value)


def normalize_basic(text: str) -> str:
    """Deterministic normalization that retains content words and negation."""
    value = strip_source_cues(text).lower()
    value = re.sub(r"n['’]t\b", " not", value)
    value = _PUNCTUATION.sub(" ", value)
    return _SPACES.sub(" ", value).strip()


@lru_cache(maxsize=1)
def _nltk_resources():
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import RegexpTokenizer

    download_dir = Path(os.getenv("NEWSLENS_NLTK_DATA", Path(tempfile.gettempdir()) / "newslens_nltk_data"))
    nltk.data.path.insert(0, str(download_dir))
    lemmatizer = WordNetLemmatizer()
    try:
        words = stopwords.words("english")
    except LookupError:
        download_dir.mkdir(parents=True, exist_ok=True)
        if not nltk.download("stopwords", download_dir=str(download_dir), quiet=True):
            raise RuntimeError("NLTK stopwords resource unavailable")
        words = stopwords.words("english")
    try:
        lemmatizer.lemmatize("articles")
    except LookupError:
        download_dir.mkdir(parents=True, exist_ok=True)
        if not nltk.download("wordnet", download_dir=str(download_dir), quiet=True):
            raise RuntimeError("NLTK WordNet resource unavailable")
        lemmatizer.lemmatize("articles")
    ignored = set(words) - {"no", "nor", "not"}
    return RegexpTokenizer(r"[a-z]+"), ignored, lemmatizer


@lru_cache(maxsize=60000)
def normalize_nltk(text: str) -> str:
    """Tokenize, remove stopwords and lemmatize after shared cleanup."""
    tokenizer, ignored, lemmatizer = _nltk_resources()
    tokens = tokenizer.tokenize(normalize_basic(text))
    return " ".join(lemmatizer.lemmatize(token) for token in tokens if token not in ignored)
