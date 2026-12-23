"""Check launch settings without opening a public tunnel."""
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("override", [None, "share.example.org:7001"])
def test_public_link_uses_explicit_server_and_https(monkeypatch, override):
    if override:
        monkeypatch.setenv("GRADIO_SHARE_SERVER_ADDRESS", override)
    else:
        monkeypatch.delenv("GRADIO_SHARE_SERVER_ADDRESS", raising=False)

    with patch("frontend.gradio_app.create_app") as create_app:
        runpy.run_path(str(Path(__file__).parents[1] / "app.py"), run_name="__main__")

    settings = create_app.return_value.launch.call_args.kwargs
    assert settings["share"] is True
    assert settings["share_server_address"] == (override or "gradio-live.com:7000")
    assert settings["share_server_protocol"] == "https"


def test_ocr_selector_uses_the_configured_default():
    from frontend import gradio_app as gui

    app = gui.create_app()
    submit = app.fns[0]
    selector = submit.inputs[-1]
    assert selector.label == "OCR engine for scanned PDFs"
    assert selector.value == gui._normalizer.ocr_backend
    assert {value for _, value in selector.choices} == {"tesseract", "vintern"}


def test_scan_selection_is_per_request_and_preserves_safeguards(tmp_path):
    from unittest.mock import Mock

    import fitz

    from frontend import gradio_app as gui
    from preprocessing.scan_quality import ScanReviewRequired

    default = gui._normalizer.ocr_backend
    scan = tmp_path / "scan.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(scan)

    with patch.object(gui, "_get_scorer") as scorer:
        for backend in ("vintern", "tesseract", "vintern"):
            normalizer = gui._normalizers[backend]
            with patch.object(normalizer, "_get_ocr_engine") as engine:
                extract = engine.return_value.extract_from_pdf
                extract.side_effect = ScanReviewRequired("Inconclusive OCR on page 1")
                html, chunks, report = gui._run_detection(
                    "", str(scan), "Youden's J", 650, 150, backend, progress=Mock()
                )
                extract.assert_called_once()
                assert "Inconclusive OCR on page 1" in html
                assert chunks is None and report is None
                assert gui._normalizer.ocr_backend == default
        scorer.assert_not_called()
