from src.preprocessing import clean_text, tokenize


def test_lowercase_and_stopwords():
    assert clean_text("The Refund IS pending") == "refund pending"


def test_removes_xxxx_urls_emails_numbers():
    out = clean_text("On 01/02/XXXX contact a@b.com or http://x.com about XXXX 123")
    assert "xxxx" not in out and "http" not in out and "@" not in out
    assert not any(c.isdigit() for c in out)


def test_empty_and_none():
    assert clean_text("") == ""
    assert clean_text(None) == ""


def test_tokenize_only_letters():
    assert tokenize("Hello, World! 42") == ["hello", "world"]
