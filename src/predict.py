"""Unified inference interface (Malak -> Eman's score.py).

    from src.predict import predict
    label, confidence = predict("I want a refund for this charge")

Default model path: models/baseline.joblib
Can be overridden with the environment variable: DOC_ROUTER_MODEL
"""
import os
from functools import lru_cache
from pathlib import Path

import joblib

from src.chunking import CHUNK_WORDS, aggregate, split_into_chunks
from src.routing import route

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "baseline.joblib"


def _model_path() -> Path:
    return Path(os.environ.get("DOC_ROUTER_MODEL", DEFAULT_MODEL))


@lru_cache(maxsize=2)
def _load(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Model not found at {p}. Run: python -m src.train_baseline")
    return joblib.load(p)["pipeline"]


def predict(text: str):
    """Returns (label, confidence)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The text is empty.")
    pipe = _load(str(_model_path()))
    proba = pipe.predict_proba([text])[0]
    i = int(proba.argmax())
    return str(pipe.classes_[i]), float(proba[i])


def predict_long(text: str, chunk_words: int = CHUNK_WORDS) -> dict:
    """Classify a text of any length by splitting it into chunks.

    Every chunk is classified, the label is decided by majority vote and the
    confidence is the mean probability of that label over the chunks.
    Returns label, confidence, agreement, votes, mean_probabilities and a
    `chunks` list with text, label and confidence of each chunk.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The text is empty.")
    pipe = _load(str(_model_path()))
    chunks = split_into_chunks(text, chunk_words)
    probas = pipe.predict_proba(chunks)
    result = aggregate(probas, pipe.classes_)
    result["chunks"] = [
        {"text": c, "label": lab, "confidence": float(max(p))}
        for c, lab, p in zip(chunks, result.pop("chunk_labels"), probas)
    ]
    return result


def predict_and_route(text: str) -> dict:
    """Same output shape as the project document: type + confidence + route_to + action."""
    label, conf = predict(text)
    return route(label, conf)


if __name__ == "__main__":
    import sys
    print(predict_and_route(" ".join(sys.argv[1:]) or "I was charged twice, please refund me"))