"""CPU checks for release validation. No GPU, network, or model downloads."""
from unittest.mock import Mock

import pytest

from benchmarks import verify_release_e2e_l4 as verifier
from preprocessing.normalizer import TextNormalizer


def test_commit_and_clean_tree_must_match(monkeypatch):
    sha = "a" * 40
    commands = Mock(side_effect=[sha, sha, "?? stray.txt", sha, ""])
    monkeypatch.setattr(verifier.subprocess, "check_output", commands)
    with pytest.raises(RuntimeError, match="commit"):
        verifier._check_checkout("b" * 40)
    with pytest.raises(RuntimeError, match="clean checkout"):
        verifier._check_checkout(sha)
    assert verifier._check_checkout(sha) == sha


def test_single_l4_required():
    cuda = Mock()
    cuda.is_available.return_value = False
    with pytest.raises(RuntimeError):
        verifier._check_l4(cuda)
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 1
    cuda.get_device_name.return_value = "NVIDIA T4"
    with pytest.raises(RuntimeError):
        verifier._check_l4(cuda)
    cuda.get_device_name.return_value = "NVIDIA L4"
    verifier._check_l4(cuda)
    cuda.device_count.return_value = 2
    with pytest.raises(RuntimeError):
        verifier._check_l4(cuda)


def test_language_data_matches_running_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETAIDETECTOR_TESSDATA", str(tmp_path))
    normalizer = TextNormalizer("tesseract")
    model = tmp_path / "vie.traineddata"
    with pytest.raises(FileNotFoundError):
        verifier._check_language_data(normalizer)
    model.write_bytes(b"fixture")
    with pytest.raises(RuntimeError, match="SHA-256"):
        verifier._check_language_data(normalizer)
    monkeypatch.setattr(verifier, "EXPECTED_VIE_TRAINEDDATA_SHA256", verifier._sha256_file(model))
    assert verifier._check_language_data(normalizer)["sha256_match"]
    with pytest.raises(RuntimeError, match="Tesseract"):
        verifier._check_language_data(TextNormalizer("vintern"))


def test_repository_language_data_fallback(tmp_path, monkeypatch):
    from preprocessing import tesseract_ocr
    monkeypatch.delenv("VIETAIDETECTOR_TESSDATA", raising=False)
    monkeypatch.setattr(tesseract_ocr, "__file__", str(tmp_path / "preprocessing/tesseract_ocr.py"))
    model = tmp_path / ".local/tessdata/vie.traineddata"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"sample")
    monkeypatch.setattr(verifier, "EXPECTED_VIE_TRAINEDDATA_SHA256", verifier._sha256_file(model))
    assert verifier._check_language_data(TextNormalizer("tesseract"))["sha256_match"]


def test_block_requires_correct_reason_and_empty_outputs():
    reason = "Inconclusive OCR on page 1 (repeated text)."
    summary = "Processing Error: " + reason
    verifier._check_block(reason, summary, [["", None]], None)
    for html, rows, pdf in [
        ("Processing Error: upload failed", [], None),
        (summary.replace("page 1", "page 2"), [], None),
        (summary, [[0]], None),
        (summary, [], "report.pdf"),
    ]:
        with pytest.raises(RuntimeError):
            verifier._check_block(reason, html, rows, pdf)


def test_release_version_matches_application_and_package():
    from config.settings import APP_VERSION

    assert APP_VERSION == verifier.EXPECTED_VERSION
    metadata = (verifier.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{APP_VERSION}"' in metadata.splitlines()


def test_ocr_selector_requires_both_options_and_tesseract_default():
    selector = Mock(value="tesseract", choices=[("CPU", "tesseract"), ("GPU", "vintern")])
    app = Mock(fns=[Mock(inputs=[None] * 5)])
    with pytest.raises(RuntimeError, match="sixth"):
        verifier._check_ocr_selector(app)
    app.fns[0].inputs.append(selector)
    assert verifier._check_ocr_selector(app) == "tesseract"
    selector.value = "vintern"
    with pytest.raises(RuntimeError, match="default"):
        verifier._check_ocr_selector(app)
    selector.value = "tesseract"
    selector.choices.pop()
    with pytest.raises(RuntimeError, match="option"):
        verifier._check_ocr_selector(app)
