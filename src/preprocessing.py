"""Text preprocessing pipeline (Malak).

Steps: lowercase -> remove URLs, emails and XXXX masks -> regex tokenization
-> remove stop-words -> lemmatization (optional, only if nltk + wordnet are available).

The same function is used at training time and at inference time so they never differ.
"""
import re
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_MASK_RE = re.compile(r"\bx{2,}\b", flags=re.IGNORECASE)  # XXXX / XX/XX/XXXX
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_TOKEN_RE = re.compile(r"[a-z]+")

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)
MIN_TOKEN_LEN = 2


@lru_cache(maxsize=1)
def _get_lemmatizer():
    """Returns a WordNetLemmatizer if available, otherwise None (without stopping the code)."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")  # fails if wordnet is not downloaded
        return lemmatizer
    except Exception:
        return None


def tokenize(text: str) -> list:
    """lowercase + regex tokenization (English letters only)."""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _MASK_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    return _TOKEN_RE.findall(text)


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOP_WORDS and len(t) >= MIN_TOKEN_LEN]


def lemmatize(tokens: list) -> list:
    lemmatizer = _get_lemmatizer()
    if lemmatizer is None:
        return tokens
    return [lemmatizer.lemmatize(t) for t in tokens]


def clean_text(text, lemmatize_tokens: bool = True) -> str:
    """Main function: raw text -> clean text (tokens separated by a space)."""
    if text is None:
        return ""
    tokens = remove_stopwords(tokenize(text))
    if lemmatize_tokens:
        tokens = lemmatize(tokens)
    return " ".join(tokens)


if __name__ == "__main__":
    sample = "I was charged TWICE on 01/02/XXXX! Contact me at a@b.com or http://x.com"
    print(clean_text(sample))
