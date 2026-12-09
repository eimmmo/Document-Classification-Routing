import pytest

from src.chunking import aggregate, split_into_chunks
from src.pdf_utils import extract_pdf_text
from src.train_baseline import build_pipeline, make_demo_data


def words(n, w="word"):
    return " ".join(f"{w}{i}" for i in range(n))


def test_short_text_is_one_chunk():
    assert split_into_chunks(words(50)) == [words(50)]
    assert split_into_chunks(words(80)) == [words(80)]  # 60 + 20 tail still fits one chunk


def test_empty_text_has_no_chunks():
    assert split_into_chunks("   ") == []


def test_long_text_is_split_without_losing_words():
    text = words(300)
    chunks = split_into_chunks(text)
    assert len(chunks) == 5
    assert " ".join(chunks).split() == text.split()
    assert all(len(c.split()) == 60 for c in chunks)


def test_short_tail_is_merged_into_previous_chunk():
    chunks = split_into_chunks(words(130))  # 60 + 60 + 10 -> 60 + 70
    assert [len(c.split()) for c in chunks] == [60, 70]


def test_aggregate_majority_vote_and_mean_confidence():
    classes = ["A", "B", "C"]
    probas = [[0.9, 0.1, 0.0], [0.8, 0.1, 0.1], [0.2, 0.7, 0.1]]
    r = aggregate(probas, classes)
    assert r["label"] == "A"
    assert r["votes"] == {"A": 2, "B": 1, "C": 0}
    assert r["agreement"] == pytest.approx(2 / 3)
    assert r["confidence"] == pytest.approx((0.9 + 0.8 + 0.2) / 3)


def test_aggregate_tie_is_broken_by_mean_probability():
    r = aggregate([[0.6, 0.4], [0.1, 0.9]], ["A", "B"])
    assert r["label"] == "B"
    assert r["agreement"] == 0.5


def test_aggregate_agreeing_chunks_keep_high_confidence():
    r = aggregate([[0.95, 0.05], [0.9, 0.1]], ["A", "B"])
    assert r["agreement"] == 1.0 and r["confidence"] > 0.9


def test_aggregate_without_chunks_raises():
    with pytest.raises(ValueError):
        aggregate([], ["A"])


def make_pdf(text: str) -> bytes:
    """A minimal valid one-page PDF with the given text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Root 1 0 R /Size %d >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


def test_extract_pdf_text(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf("The tenant shall pay rent monthly"))
    text, pages = extract_pdf_text(str(path))
    assert pages == 1
    assert "tenant shall pay rent monthly" in text


def test_pdf_without_text_raises(tmp_path):
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    path = tmp_path / "blank.pdf"
    with open(path, "wb") as f:
        w.write(f)
    with pytest.raises(ValueError, match="No text"):
        extract_pdf_text(str(path))


def test_not_a_pdf_raises(tmp_path):
    path = tmp_path / "x.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(ValueError):
        extract_pdf_text(str(path))


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    import joblib
    train, _, _ = make_demo_data()
    pipe = build_pipeline("tfidf", "lr", ngram_max=1, min_df=1)
    pipe.fit(train["text"], train["label"])
    path = tmp_path_factory.mktemp("m") / "m.joblib"
    joblib.dump({"pipeline": pipe, "labels": list(pipe.classes_), "name": "t"}, path)
    return path


def test_predict_long_single_chunk_matches_predict(model_file, monkeypatch):
    monkeypatch.setenv("DOC_ROUTER_MODEL", str(model_file))
    from src.predict import predict, predict_long
    text = "please reset my vpn password for the laptop"
    label, conf = predict(text)
    r = predict_long(text)
    assert len(r["chunks"]) == 1
    assert r["label"] == label
    assert r["confidence"] == pytest.approx(conf)


def test_predict_long_mixed_document_lowers_agreement(model_file, monkeypatch):
    monkeypatch.setenv("DOC_ROUTER_MODEL", str(model_file))
    from src.predict import predict_long
    contract = "the party shall indemnify under the governing law agreement " * 12
    request = "please reset my vpn password for the laptop " * 14
    r = predict_long(contract + request)
    assert len(r["chunks"]) > 1
    assert r["agreement"] < 1
    assert sum(r["votes"].values()) == len(r["chunks"])


def test_predict_long_empty_raises(model_file, monkeypatch):
    monkeypatch.setenv("DOC_ROUTER_MODEL", str(model_file))
    from src.predict import predict_long
    with pytest.raises(ValueError):
        predict_long("  ")