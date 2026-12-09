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
import numpy as np

from src.chunking import CHUNK_WORDS, aggregate, split_into_chunks
from src.routing import route

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "baseline.joblib"

# Available models. DistilBERT weights live on the Hugging Face Hub (see MODEL_LINK.md)
# and need torch + transformers (requirements-distilbert.txt).
BASELINE = "baseline"
DISTILBERT = "distilbert"
MODELS = {BASELINE: "TF-IDF + Logistic Regression", DISTILBERT: "DistilBERT"}
HF_MODEL_ID = os.environ.get("DOC_ROUTER_HF", "yasmynaltrby/distilbert-document-routing")
MAX_LEN = 128  # same as in training
BATCH_SIZE = 16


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


def distilbert_available() -> bool:
    """True if torch and transformers can be imported."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _load_distilbert(model_id: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    torch.set_grad_enabled(False)
    # class names ordered by their id, as the model was trained
    classes = [model.config.id2label[i] for i in sorted(model.config.id2label)]
    return tokenizer, model, classes


def _distilbert_proba(texts: list):
    """Returns (probabilities as array [n, classes], class names)."""
    import torch

    tokenizer, model, classes = _load_distilbert(HF_MODEL_ID)
    out = []
    for i in range(0, len(texts), BATCH_SIZE):
        enc = tokenizer(texts[i:i + BATCH_SIZE], truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt")
        with torch.no_grad():
            out.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    return np.vstack(out), classes


def _baseline_proba(texts: list):
    pipe = _load(str(_model_path()))
    return pipe.predict_proba(texts), list(pipe.classes_)


def predict_long(text: str, chunk_words: int = CHUNK_WORDS, model: str = BASELINE) -> dict:
    """Classify a text of any length by splitting it into chunks.

    Every chunk is classified, the label is decided by majority vote and the
    confidence is the mean probability of that label over the chunks.
    Returns label, confidence, agreement, votes, mean_probabilities and a
    `chunks` list with text, label and confidence of each chunk.
    `model` is "baseline" (default) or "distilbert".
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The text is empty.")
    if model not in MODELS:
        raise ValueError(f"Unknown model '{model}'. Choose one of: {', '.join(MODELS)}")
    chunks = split_into_chunks(text, chunk_words)
    probas, classes = (_distilbert_proba if model == DISTILBERT else _baseline_proba)(chunks)
    result = aggregate(probas, classes)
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