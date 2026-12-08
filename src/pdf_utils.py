"""Extract text from a PDF file."""
import re

from pypdf import PdfReader


def extract_pdf_text(file) -> tuple:
    """Return (text, number_of_pages) for a PDF given as a path or a file object.

    Raises ValueError if the file cannot be read or has no extractable text
    (for example a scanned PDF that only contains images).
    """
    try:
        reader = PdfReader(file)
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as e:
        raise ValueError(f"Could not read the PDF: {e}") from e
    text = re.sub(r"\s+", " ", " ".join(pages)).strip()
    if not text:
        raise ValueError(
            "No text found in the PDF. It may be a scanned document made of images.")
    return text, len(pages)