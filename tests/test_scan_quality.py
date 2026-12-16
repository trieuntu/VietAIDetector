"""OCR routing, page validation, mixed-PDF detection, paragraph reflow, and report safeguards."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from unittest.mock import MagicMock, patch

import fitz
import pytest

from preprocessing.normalizer import TextNormalizer
from preprocessing.scan_quality import ScanReviewRequired, check_page, scan_warning
from preprocessing.tesseract_ocr import TesseractOCR, join_lines, page_image
from reporting.pdf_report import PDFReportGenerator
from schemas.models import DetectionResult


def _png_bytes(width: int = 200, height: int = 280, value: int = 220) -> bytes:
    pix = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, width, height), False)
    pix.clear_with(value)
    return pix.tobytes("png")


def blank_pdf(n: int = 1) -> bytes:
    with fitz.open() as pdf:
        for _ in range(n):
            pdf.new_page(width=595, height=842)
        return pdf.tobytes()


def _add_native_page(doc, text: str = "This native digital page has sufficient readable body text for detection."):
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 200), text)
    return page


def _add_scanned_page(doc, coverage: float = 1.0, footer_text: str = "", body_text: str = "", strips: int = 1):
    page = doc.new_page(width=595, height=842)
    img = _png_bytes()
    h = 842 * coverage
    if strips == 1:
        page.insert_image(fitz.Rect(0, 0, 595, h), stream=img, keep_proportion=False)
    else:
        strip_h = h / strips
        for idx in range(strips):
            page.insert_image(
                fitz.Rect(0, idx * strip_h, 595, (idx + 1) * strip_h),
                stream=img,
                keep_proportion=False,
            )
    if footer_text:
        page.insert_text((290, 810), footer_text)
    if body_text:
        page.insert_text((72, 200), body_text)
    return page


def test_reflow_keeps_short_tail_and_separates_paragraphs():
    pages = ["Đây là một dòng đủ dài\nđể kiểm tra.\n\nĐoạn sau.", "Trang cuối."]
    assert join_lines(pages) == "Đây là một dòng đủ dài để kiểm tra.\nĐoạn sau.\nTrang cuối."


def test_invalid_backend():
    with pytest.raises(ValueError):
        TextNormalizer("typo")


def test_repetition_is_checked_per_page():
    chunk = "một hai ba bốn năm sáu bảy tám chín mười "
    check_page(chunk * 4, 3)
    with pytest.raises(ScanReviewRequired, match="page 3"):
        check_page(chunk * 5, 3)


def test_scan_uses_vietnamese_and_exposes_provenance(monkeypatch):
    monkeypatch.setenv("VIETAIDETECTOR_OCR", "tesseract")
    txt = "Một dòng có rất nhiều chữ\nvà dấu."
    with patch("preprocessing.tesseract_ocr.subprocess.run") as run:
        run.return_value.stdout = txt.encode()
        result = TextNormalizer().preprocess("scan.pdf", blank_pdf())
    assert result.cleaned_text == txt.replace("\n", " ")
    assert result.source_format == "pdf_scanned" and result.ocr_backend == "tesseract"
    assert "false positives" in json.dumps(asdict(result))
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-l") + 1] == "vie"
    assert cmd[cmd.index("--psm") + 1] == "6"
    assert run.call_args.kwargs["input"].startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "failure",
    [
        "",
        FileNotFoundError(),
        subprocess.TimeoutExpired("tesseract", 120),
        subprocess.CalledProcessError(1, "tesseract"),
    ],
)
def test_ocr_does_not_score_partial_documents(failure):
    with patch.object(TesseractOCR, "transcribe", side_effect=["Good first page with enough text.", failure]):
        result = TextNormalizer("tesseract").preprocess("example.pdf", blank_pdf(2))
    assert result.source_format == "pdf_scanned"
    assert result.extraction_status == "error" and not result.cleaned_text
    assert "page 2" in result.error_message


def test_native_pdf_not_sent_to_ocr():
    with fitz.open() as doc:
        _add_native_page(doc, "Native input with sufficient words here.")
        with patch.object(TesseractOCR, "transcribe") as ocr:
            result = TextNormalizer("tesseract").preprocess("example.pdf", doc.tobytes())
        ocr.assert_not_called()
    assert result.source_format == "pdf_native" and not result.ocr_warning


def test_overlay_forces_render_instead_of_reading_image_below():
    with fitz.open() as doc:
        page = doc.new_page(width=72, height=72)
        pix = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 150, 150), False)
        pix.clear_with(255)
        page.insert_image(page.rect, stream=pix.tobytes("png"))
        assert page_image(page)[1] == 150
        page.draw_rect(page.rect, fill=(0, 0, 0))
        assert page_image(page)[1] == 300


def test_report_warning_survives_pdf_and_json():
    font = Path(__file__).parent / "fixtures" / "DejaVuSans.ttf"
    assert font.is_file(), "Missing bundled PDF test fixture font tests/fixtures/DejaVuSans.ttf"
    result = DetectionResult(
        "id",
        "scanned.pdf",
        1,
        0,
        0,
        0.928,
        "Youden's J",
        "Human-written",
        ocr_backend="tesseract",
        ocr_warning=scan_warning("tesseract"),
    )
    assert "student work" in json.dumps(asdict(result))
    content = PDFReportGenerator(str(font)).generate_pdf(result)
    with fitz.open(stream=content, filetype="pdf") as report:
        text = " ".join(report[0].get_text().split())
        assert "false positives" in text and "student work" in text


def test_mixed_pdf_native_then_scanned_is_blocked():
    with fitz.open() as doc:
        _add_native_page(doc)
        _add_scanned_page(doc, coverage=1.0)
        pdf_bytes = doc.tobytes()

    with patch.object(TesseractOCR, "transcribe") as ocr:
        result = TextNormalizer("tesseract").preprocess("mixed.pdf", pdf_bytes)
    ocr.assert_not_called()
    assert result.extraction_status == "error"
    assert result.source_format == "pdf_mixed"
    assert "page(s) 2" in result.error_message


def test_mixed_pdf_scanned_then_native_is_blocked():
    with fitz.open() as doc:
        _add_scanned_page(doc, coverage=1.0)
        _add_native_page(doc)
        pdf_bytes = doc.tobytes()

    result = TextNormalizer("tesseract").preprocess("mixed_rev.pdf", pdf_bytes)
    assert result.extraction_status == "error"
    assert result.source_format == "pdf_mixed"
    assert "page(s) 1" in result.error_message


def test_mixed_pdf_scanned_page_with_page_number_is_blocked():
    with fitz.open() as doc:
        _add_native_page(doc)
        _add_scanned_page(doc, coverage=0.95, footer_text="2", body_text="2")
        pdf_bytes = doc.tobytes()

    result = TextNormalizer("tesseract").preprocess("mixed_pagenum.pdf", pdf_bytes)
    assert result.extraction_status == "error"
    assert "page(s) 2" in result.error_message


def test_mixed_pdf_full_bleed_scan_with_short_caption_is_blocked():
    with fitz.open() as doc:
        _add_native_page(doc)
        _add_scanned_page(doc, coverage=0.92, body_text="Scanned appendix page copy")
        pdf_bytes = doc.tobytes()

    result = TextNormalizer("tesseract").preprocess("mixed_stamp.pdf", pdf_bytes)
    assert result.extraction_status == "error"
    assert "page(s) 2" in result.error_message


def test_mixed_pdf_multi_strip_scan_is_blocked():
    with fitz.open() as doc:
        _add_native_page(doc)
        _add_scanned_page(doc, coverage=0.75, strips=3)
        pdf_bytes = doc.tobytes()

    result = TextNormalizer("tesseract").preprocess("mixed_strips.pdf", pdf_bytes)
    assert result.extraction_status == "error"
    assert "page(s) 2" in result.error_message


def test_native_pdf_with_blank_logo_and_captioned_diagram_passes():
    with fitz.open() as doc:
        _add_native_page(doc)
        # Blank separator page
        doc.new_page(width=595, height=842)
        # Small decorative logo page
        logo_page = doc.new_page(width=595, height=842)
        logo_page.insert_image(fitz.Rect(20, 20, 120, 120), stream=_png_bytes())
        # Landscape 65% diagram page with 5-word caption (mirrors real thesis figure pages)
        fig_page = doc.new_page(width=842, height=595)
        fig_page.insert_image(fitz.Rect(60, 70, 780, 505), stream=_png_bytes())
        fig_page.insert_text((300, 525), "Figure 4.5 QR attendance workflow")
        pdf_bytes = doc.tobytes()

    result = TextNormalizer("tesseract").preprocess("native_figures.pdf", pdf_bytes)
    assert result.extraction_status == "success"
    assert result.source_format == "pdf_native"
    assert not result.ocr_warning


def test_mixed_pdf_stops_before_scorer_in_gradio(tmp_path):
    from frontend import gradio_app as gui

    mixed_file = tmp_path / "mixed_upload.pdf"
    with fitz.open() as doc:
        _add_native_page(doc)
        _add_scanned_page(doc, coverage=1.0)
        mixed_file.write_bytes(doc.tobytes())

    with patch.object(gui, "_get_scorer") as scorer:
        html, chunks, report = gui._run_detection(
            "", str(mixed_file), "Youden's J", 650, 150, progress=MagicMock()
        )
    assert "page(s) 2" in html and chunks is None and report is None
    scorer.assert_not_called()


def test_repository_example_pdfs_classified_accurately():
    examples_dir = Path(__file__).parents[1] / "examples"
    native_pdf = examples_dir / "example_thesis_native_text.pdf"
    scanned_pdf = examples_dir / "example_scanned.pdf"
    assert native_pdf.is_file() and scanned_pdf.is_file()

    reader = TextNormalizer("tesseract").reader
    native_text, native_fmt = reader.extract_from_pdf(native_pdf.read_bytes())
    assert native_fmt == "pdf_native" and len(native_text) > 1000

    scanned_text, scanned_fmt = reader.extract_from_pdf(scanned_pdf.read_bytes())
    assert scanned_fmt == "pdf_scanned" and scanned_text == ""


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_scan_with_caption_preserves_mixed_pdf_guard(rotation):
    with fitz.open() as doc:
        _add_native_page(doc)
        page = _add_scanned_page(doc, body_text="Source: Appendix B", strips=3)
        page.set_rotation(rotation)
        result = TextNormalizer().preprocess("mixed.pdf", doc.tobytes())
    assert (result.source_format, result.extraction_status) == ("pdf_mixed", "error")
    assert "page(s) 2" in result.error_message
    assert not result.cleaned_text


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_native_page_preserves_lower_body_and_excludes_margins(rotation):
    with fitz.open() as doc:
        page = _add_native_page(doc)
        page.insert_text((50, 45), "Header content outside the main text region.")
        page.insert_text((50, 650), "Keep this paragraph in the lower body.")
        page.insert_text((50, 815), "Footer content outside the main text region.")
        page.set_rotation(rotation)
        result = TextNormalizer().preprocess("native.pdf", doc.tobytes())
    assert (result.source_format, result.extraction_status) == ("pdf_native", "success")
    assert "lower body" in result.cleaned_text
    assert "outside" not in result.cleaned_text
