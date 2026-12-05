import pytest

from src.train_baseline import build_pipeline, make_demo_data


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    import joblib
    train, _, _ = make_demo_data()
    pipe = build_pipeline("tfidf", "lr", ngram_max=1, min_df=1)
    pipe.fit(train["text"], train["label"])
    path = tmp_path_factory.mktemp("m") / "m.joblib"
    joblib.dump({"pipeline": pipe, "labels": list(pipe.classes_), "name": "t"}, path)
    return path


def test_predict_returns_label_and_confidence(model_file, monkeypatch):
    monkeypatch.setenv("DOC_ROUTER_MODEL", str(model_file))
    from src.predict import predict
    label, conf = predict("please reset my vpn password for the laptop")
    assert label == "Service Request"
    assert 0.0 <= conf <= 1.0


def test_predict_and_route_shape(model_file, monkeypatch):
    monkeypatch.setenv("DOC_ROUTER_MODEL", str(model_file))
    from src.predict import predict_and_route
    r = predict_and_route("the party shall indemnify under the governing law agreement")
    assert set(r) == {"document_type", "confidence", "route_to", "action"}
    assert r["document_type"] == "Contract"


def test_empty_text_raises(model_file, monkeypatch):
    monkeypatch.setenv("DOC_ROUTER_MODEL", str(model_file))
    from src.predict import predict
    with pytest.raises(ValueError):
        predict("   ")
