"""Conservative page checks for scanned PDFs. A warning is not a quality estimate."""
from collections import Counter
import unicodedata


class ScanReviewRequired(ValueError):
    """Stop before scoring when a page needs manual verification."""


class MixedPDFReviewRequired(ScanReviewRequired):
    """A PDF contains both native body text and likely untranscribed pages."""


def check_page(text: str, number: int) -> None:
    words = unicodedata.normalize("NFC", text).split()
    if not words:
        reason = "no readable text"
    elif any(n >= 5 for n in Counter(zip(*(words[i:] for i in range(10)))).values()):
        reason = "repeated text"
    else:
        return
    raise ScanReviewRequired(
        f"Inconclusive OCR on page {number} ({reason}). "
        "Verify the transcription or provide the original digital document."
    )


def scan_warning(engine: str) -> str:
    return (f"Scanned PDF processed with {engine}. Transcription errors can cause false positives. "
            "Verify the text against the original pages. Do not use this result to assess student work.")
