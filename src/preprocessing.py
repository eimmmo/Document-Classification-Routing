"""Text preprocessing pipeline (Malak).

الخطوات: lowercase -> إزالة الـ URLs والإيميلات والـ XXXX -> regex tokenization
-> إزالة الـ stop-words -> lemmatization (اختياري لو nltk + wordnet متاحين).

نفس الدالة بتتستخدم وقت التدريب ووقت الـ inference عشان مفيش اختلاف بينهم.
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
    """يرجّع WordNetLemmatizer لو متاح، وإلا None (من غير ما يوقّف الكود)."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")  # بيفشل لو wordnet مش منزّلة
        return lemmatizer
    except Exception:
        return None


def tokenize(text: str) -> list:
    """lowercase + regex tokenization (حروف إنجليزية بس)."""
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
    """الدالة الرئيسية: نص خام -> نص نضيف (tokens مفصولة بمسافة)."""
    if text is None:
        return ""
    tokens = remove_stopwords(tokenize(text))
    if lemmatize_tokens:
        tokens = lemmatize(tokens)
    return " ".join(tokens)


if __name__ == "__main__":
    sample = "I was charged TWICE on 01/02/XXXX! Contact me at a@b.com or http://x.com"
    print(clean_text(sample))
