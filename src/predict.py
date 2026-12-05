"""Unified inference interface (Malak -> Eman's score.py).

    from src.predict import predict
    label, confidence = predict("I want a refund for this charge")

المسار الافتراضي للموديل: models/baseline.joblib
ممكن يتغيّر بالـ environment variable: DOC_ROUTER_MODEL
"""
import os
from functools import lru_cache
from pathlib import Path

import joblib

from src.routing import route

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "baseline.joblib"


def _model_path() -> Path:
    return Path(os.environ.get("DOC_ROUTER_MODEL", DEFAULT_MODEL))


@lru_cache(maxsize=2)
def _load(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"الموديل مش موجود في {p}. شغّلي: python -m src.train_baseline")
    return joblib.load(p)["pipeline"]


def predict(text: str):
    """بترجّع (label, confidence)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("النص فاضي.")
    pipe = _load(str(_model_path()))
    proba = pipe.predict_proba([text])[0]
    i = int(proba.argmax())
    return str(pipe.classes_[i]), float(proba[i])


def predict_and_route(text: str) -> dict:
    """نفس شكل الناتج في وثيقة المشروع: type + confidence + route_to + action."""
    label, conf = predict(text)
    return route(label, conf)


if __name__ == "__main__":
    import sys
    print(predict_and_route(" ".join(sys.argv[1:]) or "I was charged twice, please refund me"))
