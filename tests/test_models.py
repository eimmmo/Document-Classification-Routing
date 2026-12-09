import numpy as np
import pytest

import src.predict as P

CLASSES = ["Complaint", "Contract", "Service Request"]
TEXT = " ".join(["word"] * 200)


def fake_backend(texts):
    # every chunk votes Contract with 90%
    return np.tile([0.05, 0.90, 0.05], (len(texts), 1)), CLASSES


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        P.predict_long("some text", model="gpt")


def test_distilbert_path_uses_its_backend(monkeypatch):
    monkeypatch.setattr(P, "_distilbert_proba", fake_backend)
    r = P.predict_long(TEXT, model=P.DISTILBERT)
    assert r["label"] == "Contract"
    assert r["agreement"] == 1.0
    assert len(r["chunks"]) > 1
    assert abs(r["confidence"] - 0.90) < 1e-9


def test_models_listed():
    assert set(P.MODELS) == {P.BASELINE, P.DISTILBERT}
