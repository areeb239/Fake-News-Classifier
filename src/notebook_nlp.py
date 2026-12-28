"""Optional NLTK preprocessing used for teaching and exploratory analysis.

The deployed model uses src.preprocessing.normalize_text instead. Keeping this
function separate preserves the already evaluated production model and avoids
requiring NLTK corpora at API startup.
"""
from functools import lru_cache
import html
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer


@lru_cache(maxsize=1)
def _resources():
    words = set(stopwords.words("english"))
    words -= {"no", "nor", "not"}
    return RegexpTokenizer(r"[a-z]+"), words, WordNetLemmatizer()


def preprocess_nltk(text: str) -> str:
    """Normalize, tokenize, remove stopwords, and lemmatize English text."""
    value = html.unescape(str(text)).lower()
    value = re.sub(r"<[^>]*>", " ", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"n['’]t\b", " not", value)
    value = re.sub(r"[^a-z\s]", " ", value)
    tokenizer, ignored, lemmatizer = _resources()
    return " ".join(
        lemmatizer.lemmatize(token)
        for token in tokenizer.tokenize(value)
        if token not in ignored
    )
