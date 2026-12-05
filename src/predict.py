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
            f"Model not found at {p}. Run: python -m src.train_baseline")
    return joblib.load(p)["pipeline"]


def predict(text: str):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text is empty.")
    pipe = _load(str(_model_path()))
    proba = pipe.predict_proba([text])[0]
    i = int(proba.argmax())
    return str(pipe.classes_[i]), float(proba[i])


def predict_and_route(text: str) -> dict:
    label, conf = predict(text)
    return route(label, conf)


if __name__ == "__main__":
    import sys
    print(predict_and_route(" ".join(sys.argv[1:]) or "I was charged twice, please refund me"))
