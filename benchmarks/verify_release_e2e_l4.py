#!/usr/bin/env python3
"""Standalone L4 end-to-end release verifier for VietAIDetector.

Tests the CURRENT repository checkout without checking out historical commits
and without re-scoring the 3,000-excerpt FAIDSet benchmark.

Verifies:
1. Dependency health (`python -m pip check`) and CPU unit tests (`python -m pytest -q`).
2. Tesseract CLI availability and `vie.traineddata` SHA-256 verification.
3. Live Gradio HTTP upload/queue/download workflow with default CPU Tesseract OCR
   and real PhoGPT-4B / PhoGPT-4B-Chat scoring on page 1 of `examples/example_scanned.pdf`,
   confirming OCR warning propagation in both the HTML summary and downloadable PDF report.
4. Pre-scoring safeguard enforcement on:
   - a mixed native-text + scanned-image PDF (`pdf_mixed`), and
   - a repetitive scanned PDF triggering `scan_quality.check_page()`.

Usage:
    python benchmarks/verify_release_e2e_l4.py --expected-commit "$RELEASE_SHA" --output-dir "$(mktemp -d)"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

EXPECTED_VERSION = "1.2.1"
EXPECTED_VIE_TRAINEDDATA_SHA256 = (
    "b6b49293d95d0b6dbd8780174627e82c75be957b6f4ed9862155540d6b00bb45"
)
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_cmd(cmd: list[str], cwd: Path) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stdout_tail": proc.stdout[-1500:],
        "stderr_tail": proc.stderr[-1500:],
    }


def _check_checkout(expected: str) -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()

    head = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", expected) or head != expected:
        raise RuntimeError(f"Expected full commit {expected}, found {head}")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Release verification requires a clean checkout")
    return head


def _check_l4(cuda):
    if not cuda.is_available() or cuda.device_count() != 1 or cuda.get_device_name(0) != "NVIDIA L4":
        raise RuntimeError("Expected exactly one visible NVIDIA L4")


def _check_language_data(normalizer) -> dict:
    from preprocessing.tesseract_ocr import TesseractOCR

    if normalizer.ocr_backend != "tesseract":
        raise RuntimeError("The release check requires Tesseract")
    engine = normalizer._get_ocr_engine()
    if not isinstance(engine, TesseractOCR) or not engine.tessdata_dir:
        raise RuntimeError("Use .local/tessdata or VIETAIDETECTOR_TESSDATA for this check")
    path = (Path(engine.tessdata_dir) / "vie.traineddata").resolve(strict=True)
    digest = _sha256_file(path)
    if digest != EXPECTED_VIE_TRAINEDDATA_SHA256:
        raise RuntimeError(f"vie.traineddata SHA-256 mismatch: {digest}")
    return {"sha256": digest, "sha256_match": True, "filename": path.name}


def _check_ocr_selector(app) -> str:
    """Check the actual Analyze inputs before submitting the six-field request."""
    inputs = app.fns[0].inputs
    if len(inputs) != 6:
        raise RuntimeError("Expected the OCR selector as the sixth Analyze input")
    selector = inputs[-1]
    choices = {value for _, value in selector.choices}
    if selector.value != "tesseract" or choices != {"tesseract", "vintern"}:
        raise RuntimeError("Expected Tesseract by default and Vintern as an option")
    return selector.value


def _check_block(reason, summary, rows, report):
    # Some Gradio versions serialize an empty dataframe as a row of blank cells.
    has_values = any(cell not in ("", None) for row in rows for cell in row)
    if "Processing Error" not in summary or reason not in summary or has_values or report:
        raise RuntimeError(f"Expected a page review for {reason!r}, got {summary[-700:]}")


def _extract_pdf_pages(src: Path, dst: Path, pages: list[int]) -> Path:
    import fitz

    with fitz.open(str(src)) as doc:
        out = fitz.open()
        for p in pages:
            out.insert_pdf(doc, from_page=p, to_page=p)
        out.save(str(dst))
        out.close()
    return dst


def _build_mixed_pdf(native_src: Path, scanned_src: Path, dst: Path) -> Path:
    import fitz

    with fitz.open(str(native_src)) as d_nat, fitz.open(str(scanned_src)) as d_scan:
        out = fitz.open()
        out.insert_pdf(d_nat, from_page=0, to_page=0)
        out.insert_pdf(d_scan, from_page=0, to_page=0)
        out.save(str(dst))
        out.close()
    return dst


def _build_repetitive_scanned_pdf(dst: Path) -> Path:
    """Create a 1-page rasterized PDF with a long repetition loop to trigger OCR safeguards."""
    import fitz

    font_path = REPO_ROOT / "tests" / "fixtures" / "DejaVuSans.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Missing test fixture font: {font_path}")

    repeated_line = "Nội dung lặp lại liên tục trong tài liệu kiểm thử chất lượng quét. "
    body = (repeated_line * 45).strip()

    tmp_doc = fitz.open()
    page = tmp_doc.new_page(width=595, height=842)
    page.insert_font(fontname="dejavu", fontfile=str(font_path))
    remaining = page.insert_textbox(
        fitz.Rect(40, 40, 555, 800),
        body,
        fontsize=11,
        fontname="dejavu",
    )
    if remaining < 0:
        raise RuntimeError("Repetition fixture does not fit on one page")
    pix = page.get_pixmap(dpi=200)
    png_bytes = pix.tobytes("png")
    tmp_doc.close()

    scan_doc = fitz.open()
    sp = scan_doc.new_page(width=595, height=842)
    sp.insert_image(sp.rect, stream=png_bytes)
    scan_doc.save(str(dst))
    scan_doc.close()
    return dst


def _submit_file_live_gradio(
    base_url: str,
    file_path: Path,
    mode: str,
    window: int,
    overlap: int,
    ocr_backend: str,
    expected_reason: str | None = None,
    save_pdf_to: Path | None = None,
) -> dict:
    import fitz
    import httpx

    t0 = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(600.0, connect=15.0)) as client:
        with file_path.open("rb") as f:
            up = client.post(
                f"{base_url}/upload",
                files={"files": (file_path.name, f, "application/pdf")},
            )
        up.raise_for_status()
        uploaded_paths = up.json()
        if not uploaded_paths:
            raise RuntimeError(f"Gradio /upload returned empty list: {up.text}")

        file_payload = {
            "path": uploaded_paths[0],
            "orig_name": file_path.name,
            "meta": {"_type": "gradio.FileData"},
        }
        session_hash = f"release_{time.time_ns()}"
        join = client.post(
            f"{base_url}/queue/join",
            json={
                "data": ["", file_payload, mode, window, overlap, ocr_backend],
                "event_data": None,
                "fn_index": 0,
                "trigger_id": None,
                "session_hash": session_hash,
            },
        )
        join.raise_for_status()

        final_output = None
        with client.stream(
            "GET", f"{base_url}/queue/data", params={"session_hash": session_hash}
        ) as stream:
            stream.raise_for_status()
            for raw_line in stream.iter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                payload = json.loads(raw_line[5:].strip())
                if payload.get("msg") == "process_completed":
                    if not payload.get("success", False):
                        raise RuntimeError(f"Gradio event failed: {payload}")
                    final_output = payload["output"]["data"]
                    break

        if final_output is None or len(final_output) != 3:
            raise RuntimeError(f"Unexpected Gradio output: {final_output}")

        summary_html, chunks_df_obj, pdf_file_obj = final_output
        summary_str = str(summary_html or "")
        chunk_rows = (
            chunks_df_obj.get("data", [])
            if isinstance(chunks_df_obj, dict)
            else (chunks_df_obj if isinstance(chunks_df_obj, list) else [])
        )

        if expected_reason:
            _check_block(expected_reason, summary_str, chunk_rows, pdf_file_obj)
            return {
                "file": file_path.name,
                "blocked": True,
                "reason": expected_reason,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        if not summary_str or "Processing Error" in summary_str:
            raise RuntimeError(f"Unexpected Gradio error: {summary_str[:400]}")
        if len(chunk_rows) < 1:
            raise RuntimeError(f"Expected >=1 chunks for {file_path.name}, got 0")

        pdf_server_path = (
            pdf_file_obj.get("path") if isinstance(pdf_file_obj, dict) else str(pdf_file_obj)
        )
        if not pdf_server_path:
            raise RuntimeError(f"No PDF report returned: {pdf_file_obj}")

        dl = client.get(f"{base_url}/file={pdf_server_path}")
        dl.raise_for_status()
        if save_pdf_to is None:
            raise ValueError("save_pdf_to must be provided for a successful upload")
        save_pdf_to.write_bytes(dl.content)

    with fitz.open(str(save_pdf_to)) as doc:
        pdf_pages = len(doc)
        pdf_text = "\n".join(page.get_text("text") for page in doc)

    html_has_ocr_warning = (
        "scanned pdf processed with tesseract" in summary_str.lower()
        and "transcription errors can cause false positives" in summary_str.lower()
    )
    pdf_text_norm = " ".join(pdf_text.split()).lower()
    pdf_has_ocr_warning = (
        "scanned pdf processed with tesseract" in pdf_text_norm
        and "transcription errors can cause false positives" in pdf_text_norm
    )
    if not (html_has_ocr_warning and pdf_has_ocr_warning):
        raise RuntimeError(
            f"OCR warning missing: html={html_has_ocr_warning}, pdf={pdf_has_ocr_warning}"
        )

    return {
        "file": file_path.name,
        "num_chunks": len(chunk_rows),
        "html_has_ocr_warning": html_has_ocr_warning,
        "pdf_has_ocr_warning": pdf_has_ocr_warning,
        "pdf_pages": pdf_pages,
        "pdf_size_bytes": save_pdf_to.stat().st_size,
        "pdf_sha256": _sha256_file(save_pdf_to),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Verify VietAIDetector v{EXPECTED_VERSION} E2E on L4.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(f"/tmp/v{EXPECTED_VERSION}_l4_e2e"),
        help="Directory for temporary inputs, reports, and release_e2e_summary.json",
    )
    parser.add_argument("--expected-commit", required=True, help="Full SHA from release review")
    args = parser.parse_args()
    out_dir: Path = args.output_dir.resolve()
    if out_dir == REPO_ROOT or REPO_ROOT in out_dir.parents:
        raise RuntimeError("Keep verification outputs outside the repository")
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise RuntimeError("Choose an empty output directory for this run")
    sys.path.insert(0, str(REPO_ROOT))
    t_start = time.perf_counter()
    git_sha = _check_checkout(args.expected_commit)

    import torch
    _check_l4(torch.cuda)
    from frontend import gradio_app as gui
    from config.settings import APP_VERSION, CHUNK_OVERLAP, CHUNK_WINDOW, DEFAULT_MODE

    if (APP_VERSION, CHUNK_WINDOW, CHUNK_OVERLAP, DEFAULT_MODE) != (EXPECTED_VERSION, 650, 150, "Youden's J"):
        raise RuntimeError("Unexpected release version or detection defaults")
    vie_info = _check_language_data(gui._normalizer)

    # 1. Dependency and unit-test checks
    pip_check = _run_cmd([sys.executable, "-m", "pip", "check"], REPO_ROOT)
    pytest_check = _run_cmd([sys.executable, "-m", "pytest", "-q"], REPO_ROOT)
    tess_ver = _run_cmd(["tesseract", "--version"], REPO_ROOT)

    if pip_check["returncode"] != 0:
        raise RuntimeError(f"pip check failed: {pip_check}")
    test_log = pytest_check["stdout_tail"]
    if (pytest_check["returncode"] != 0 or not re.search(r"\d+ passed", test_log)
            or re.search(r"\d+ (skipped|xfailed|xpassed|deselected)", test_log)):
        raise RuntimeError(f"pytest failed: {pytest_check}")
    if tess_ver["returncode"] != 0:
        raise RuntimeError(f"tesseract not available: {tess_ver}")

    # 2. Prepare synthetic & sliced PDF inputs in out_dir
    scanned_1p = _extract_pdf_pages(
        REPO_ROOT / "examples" / "example_scanned.pdf",
        out_dir / "scanned_page1.pdf",
        [0],
    )
    mixed_2p = _build_mixed_pdf(
        REPO_ROOT / "examples" / "example_thesis_native_text.pdf",
        REPO_ROOT / "examples" / "example_scanned.pdf",
        out_dir / "mixed_native_plus_scanned.pdf",
    )
    repetitive_scan = _build_repetitive_scanned_pdf(out_dir / "repetitive_scanned.pdf")

    # 3. Launch live Gradio server against current checkout
    import gradio as gr
    import transformers
    torch.cuda.reset_peak_memory_stats()
    app = gui.create_app()
    ocr_backend = _check_ocr_selector(app)
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        prevent_thread_lock=True,
        quiet=True,
        show_error=True,
    )
    try:
        import httpx

        with httpx.Client(timeout=15.0) as client:
            for _ in range(60):
                try:
                    if client.get(f"{base_url}/config").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("Local Gradio server did not start")

        scanned_res = _submit_file_live_gradio(
            base_url=base_url,
            file_path=scanned_1p,
            mode=DEFAULT_MODE,
            window=CHUNK_WINDOW,
            overlap=CHUNK_OVERLAP,
            ocr_backend=ocr_backend,
            save_pdf_to=out_dir / "report_scanned_tesseract_1p.pdf",
        )
        if gui._scorer is None:
            raise RuntimeError("The positive control did not load the scorer")

        def verify_rejection(file, reason):
            with patch.object(gui, "_get_scorer", wraps=gui._get_scorer) as lookup, \
                    patch.object(gui._scorer, "score_chunks", wraps=gui._scorer.score_chunks) as scoring:
                result = _submit_file_live_gradio(
                    base_url, file, DEFAULT_MODE, CHUNK_WINDOW, CHUNK_OVERLAP,
                    ocr_backend=ocr_backend, expected_reason=reason,
                )
                lookup.assert_not_called()
                scoring.assert_not_called()
            return {**result, "scorer_calls": 0}

        mixed_res = verify_rejection(
            mixed_2p, "Mixed native and scanned/image-only content detected on page(s) 2."
        )
        repetitive_res = verify_rejection(
            repetitive_scan, "Inconclusive OCR on page 1 (repeated text)."
        )
    finally:
        try:
            app.close()
        except Exception:
            pass

    if gui._normalizers["vintern"]._ocr_engine is not None:
        raise RuntimeError("Vintern was initialized during the Tesseract-only run")
    _check_checkout(git_sha)
    if _check_language_data(gui._normalizer) != vie_info:
        raise RuntimeError("OCR language data changed during the run")
    gpu_info = {
        "device_name": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
    }
    if gpu_info["peak_allocated_gib"] <= 0:
        raise RuntimeError("No GPU memory was allocated")

    summary = {
        "app_version": APP_VERSION,
        "git_commit": git_sha,
        "ocr_backend": ocr_backend,
        "model_revisions": {
            role: getattr(getattr(gui._scorer, role).config, "_commit_hash", None)
            for role in ("observer", "performer")
        },
        "default_mode": DEFAULT_MODE,
        "chunk_window": CHUNK_WINDOW,
        "chunk_overlap": CHUNK_OVERLAP,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gradio": gr.__version__,
            "tesseract_first_line": tess_ver["stdout_tail"].splitlines()[0]
            if tess_ver["stdout_tail"]
            else "",
        },
        "vie_traineddata": vie_info,
        "gpu": gpu_info,
        "checks": {
            "ocr_selector": {"default": ocr_backend, "vintern_initialized": False},
            "pip_check": pip_check,
            "pytest": pytest_check,
            "live_gradio_scanned_tesseract": scanned_res,
            "live_gradio_mixed_pdf_safeguard": mixed_res,
            "live_gradio_repetitive_scan_safeguard": repetitive_res,
        },
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    summary_path = out_dir / "release_e2e_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Release E2E verification PASSED. Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
