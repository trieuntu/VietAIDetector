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
