"""Unified NVIDIA L4 reproducibility & FAIDSet Vietnamese academic evaluation runner.

Designed to run on Google Colab NVIDIA L4 (24 GB VRAM) in the unified manuscript L4 stack:
- PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, Transformers 4.39.3, CUDA 12.8, bfloat16.

Verification and reproducibility controls:
1. Pinned repository commit (c2eb48b) + verified SHA-256 hashes of core code files.
2. Explicit frozen evaluation constants: (window, overlap) = (650, 150) and the 3 fixed
   calibration thresholds (Youden, Closest Point, Low FPR), asserted against config/settings.py.
3. Exact published installation command:
      pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
      pip install -r requirements.txt -c constraints_l4_cu128.txt
   followed by `pip check` and `pytest -q`, recording all commands and outputs.
4. Full E2E software verification:
   - Live Gradio server (`create_app().launch()`): uploads a real 1-page scanned PDF through the
     live Gradio HTTP upload & submit endpoint (`fn_index=0`, OCR -> PhoGPT scoring -> PDF report),
     verifying non-empty chunks and opening the downloaded PDF report with PyMuPDF (`fitz.open`).
   - Fail-loud OCR assertion: never silently skips scanned PDF if OCR fails or yields empty chunks.
   - Programmatic pipeline verification across TXT, DOCX, and native PDF (first 2 pages) producing
     validated PDF reports and JSON outputs.
5. Exact 3-step VietAIDetector preprocessing (`DEHYPHEN_RE -> filter_paragraphs -> normalize`)
   matching `TextNormalizer.preprocess()` and `benchmarks/human_news_60/common.py`.
6. Integrity-checked checkpointing (`checkpoint_meta.json`): binds cached predictions to exact
   manifest SHA-256, dataset SHA-256, repo commit, code hashes, config, thresholds, and mode
   (`pilot` vs `full`); refuses mismatched resume; only sets `complete=True` when unique scored IDs
   match the exact frozen 30 pilot IDs or 3,000 full IDs; exits with code 75 on early watchdog stop.
7. Statistical reporting:
   - Explicitly names `mean_score_auroc` (negated mean chunk score, distinct from majority-vote AUROC).
   - Pooled 1:1 binary table (1,000 human vs 1,000 AI) with shared Human FPR [95% CI], FP/N, FN/N.
   - Length-balanced sensitivity groups (equal counts per 25-token bin across [100, 399], defined before scoring
     in `length_balanced_ids.json`; explicitly noted as two length-balanced groups, not paired sources).
   - Per-generator table (250 AI per family vs shared 1,000 human): reports `mean_score_auroc`,
     `ai_recall [95% CI]`, `fn / 250` (omitting 4:1 Macro-F1 and non-independent repeated FPR rows),
     distinguishing seen provider families (`gpt`, `gemini`) from unseen families (`deepseek`, `llama`).
   - Explicit note that CIs use row-level bootstrap (source-document IDs unavailable in public FAIDSet).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Frozen evaluation constants (asserted against repo config/settings.py)
DEFAULT_PINNED_COMMIT = "c2eb48b3e76aa51618252fc46b817527ec405ec8"
DEFAULT_PINNED_SHORT = "c2eb48b"
FIXED_WINDOW = 650
FIXED_OVERLAP = 150
FIXED_THRESHOLDS = {
    "youden": 0.9279661178588868,
    "closest_point": 0.925110161304474,
    "low_fpr": 0.8992537260055542,
}
CORE_CODE_FILES = (
    "preprocessing/normalizer.py",
    "preprocessing/text_utils.py",
    "processing/chunker.py",
    "processing/aggregator.py",
    "core/scorer.py",
    "core/metrics.py",
)
GENERATOR_FAMILIES = {
    "deepseek": "unseen_generator_family",
    "llama": "unseen_generator_family",
    "gpt": "seen_provider_family_different_version",
    "gemini": "seen_provider_family_different_version",
}
EXIT_INCOMPLETE_WATCHDOG = 75


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log("RUN: " + " ".join(cmd))
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, check=check)


def _git_toplevel(path: Path) -> Path | None:
    """Return the resolved Git working-tree top-level directory containing `path`, or None if outside Git."""
    probe = path
    try:
        if probe.exists():
            probe = probe.resolve()
            if probe.is_file():
                probe = probe.parent
        else:
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            if not probe.exists():
                return None
            probe = probe.resolve()
    except OSError:
        return None

    res = subprocess.run(
        ["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip()).resolve()
    for cand in (probe, *probe.parents):
        if (cand / ".git").exists():
            return cand.resolve()
    return None


def ensure_pinned_repo(repo_dir: Path, pinned_commit: str, repo_url: str = "https://github.com/trieuntu/VietAIDetector.git") -> str:
    """Clone (if absent) and checkout the exact pinned commit SHA or tag in an isolated app directory."""
    script_git_root = _git_toplevel(Path(__file__))
    target_git_root = _git_toplevel(repo_dir)
    if pinned_commit and script_git_root is not None:
        if repo_dir.exists():
            repo_abs = repo_dir.resolve()
        elif repo_dir.parent.exists():
            repo_abs = repo_dir.parent.resolve() / repo_dir.name
        else:
            repo_abs = repo_dir
        if (
            (target_git_root is not None and target_git_root == script_git_root)
            or repo_abs == script_git_root
            or script_git_root in repo_abs.parents
        ):
            raise ValueError(
                f"--repo ({repo_dir}) resolves inside the benchmark Git working tree ({script_git_root}); "
                "use a separate external directory (e.g., --repo /tmp/VietAIDetector_app_c2eb48b) when checking out --repo-commit."
            )
    if not repo_dir.exists():
        run_cmd(["git", "clone", repo_url, str(repo_dir)])
    expected_sha = ""
    if pinned_commit:
        expected_sha = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", f"{pinned_commit}^{{commit}}"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        run_cmd(["git", "-C", str(repo_dir), "checkout", "--detach", expected_sha])
    head = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if expected_sha and head != expected_sha:
        raise RuntimeError(f"Repository HEAD {head} does not match resolved commit {expected_sha} ({pinned_commit})")
    log(f"Verified repository commit: {head}")
    return head


def validate_frozen_dataset(dataset_dir: Path, mode: str) -> dict:
    """Verify frozen dataset checksums against protocol.json, exact 3,000 ID match with manifest.csv,
    and exact target ID set (30 pilot or 3,000 full) BEFORE allocating GPU or running inference.
    """
    dataset_jsonl = dataset_dir / "faidset_vi_3000.jsonl"
    manifest_csv = dataset_dir / "manifest.csv"
    protocol_json = dataset_dir / "protocol.json"
    pilot_ids_json = dataset_dir / "pilot_30_ids.json"
    lb_ids_json = dataset_dir / "length_balanced_ids.json"

    for p in (dataset_jsonl, manifest_csv, protocol_json, pilot_ids_json, lb_ids_json):
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen dataset file: {p}")

    protocol = json.loads(protocol_json.read_text(encoding="utf-8"))
    if protocol.get("total_selected") != 3000 or protocol.get("pilot_count") != 30:
        raise ValueError(
            f"Unexpected protocol counts: total_selected={protocol.get('total_selected')}, "
            f"pilot_count={protocol.get('pilot_count')}"
        )

    expected_hashes = protocol.get("outputs", {})
    file_hash_map = {
        "faidset_vi_3000_sha256": dataset_jsonl,
        "manifest_sha256": manifest_csv,
        "pilot_30_ids_sha256": pilot_ids_json,
        "length_balanced_ids_sha256": lb_ids_json,
    }
    actual_hashes = {}
    for key, fpath in file_hash_map.items():
        actual = sha256_file(fpath)
        actual_hashes[key] = actual
        if expected_hashes.get(key) != actual:
            raise ValueError(
                f"Checksum mismatch for {fpath.name}: protocol={expected_hashes.get(key)} vs actual={actual}"
            )

    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    manifest_ids = [r["id"] for r in manifest_rows]
    if len(manifest_ids) != 3000 or len(set(manifest_ids)) != 3000:
        raise ValueError(f"manifest.csv must contain 3,000 unique IDs, found {len(manifest_ids)} ({len(set(manifest_ids))} unique)")
    manifest_by_id = {r["id"]: r for r in manifest_rows}

    all_docs = [json.loads(line) for line in dataset_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    doc_ids = [d["id"] for d in all_docs]
    if len(doc_ids) != 3000 or len(set(doc_ids)) != 3000:
        raise ValueError(f"faidset_vi_3000.jsonl must contain 3,000 unique IDs, found {len(doc_ids)} ({len(set(doc_ids))} unique)")
    if set(doc_ids) != set(manifest_ids):
        raise ValueError("ID set mismatch between faidset_vi_3000.jsonl and manifest.csv")
    for d in all_docs:
        mrow = manifest_by_id[d["id"]]
        if d.get("preprocessed_sha256") != mrow.get("preprocessed_sha256"):
            raise ValueError(f"preprocessed_sha256 mismatch between JSONL and manifest for id={d['id']}")

    pilot_spec = json.loads(pilot_ids_json.read_text(encoding="utf-8"))
    pilot_ids = list(pilot_spec.get("ids", []))
    if len(pilot_ids) != 30 or len(set(pilot_ids)) != 30 or not set(pilot_ids).issubset(manifest_by_id):
        raise ValueError("pilot_30_ids.json must contain 30 unique IDs from manifest.csv")

    lb_spec = json.loads(lb_ids_json.read_text(encoding="utf-8"))
    lb_h = list(lb_spec.get("human_ids", []))
    lb_a = list(lb_spec.get("ai_ids", []))
    if len(lb_h) != len(lb_a) or len(lb_h) == 0 or len(set(lb_h)) != len(lb_h) or len(set(lb_a)) != len(lb_a):
        raise ValueError("length_balanced_ids.json must contain equal non-empty unique human_ids and ai_ids")
    if not (set(lb_h) | set(lb_a)).issubset(manifest_by_id):
        raise ValueError("length_balanced_ids.json contains IDs outside manifest.csv")

    doc_by_id = {d["id"]: d for d in all_docs}
    if mode == "pilot":
        target_ids = pilot_ids
        docs = [doc_by_id[i] for i in target_ids]
        target_ids_sha = actual_hashes["pilot_30_ids_sha256"]
    elif mode == "full":
        target_ids = manifest_ids
        docs = [doc_by_id[i] for i in target_ids]
        target_ids_sha = sha256_text("\n".join(target_ids))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "protocol": protocol,
        "protocol_sha256": sha256_file(protocol_json),
        "hashes": actual_hashes,
        "target_ids": target_ids,
        "target_ids_sha256": target_ids_sha,
        "docs": docs,
        "doc_by_id": doc_by_id,
        "lb_id_set": set(lb_h) | set(lb_a),
    }


def install_and_verify_env(repo_dir: Path, constraints_file: Path, out_dir: Path) -> dict:
    """Execute the exact published installation commands inside the active Python interpreter (venv),
    always write install_verification.json (even on failure), and require BOTH pip check == 0 and pytest == 0.
    """
    req_file = repo_dir / "requirements.txt"
    if not req_file.exists():
        raise FileNotFoundError(f"Missing {req_file}")
    if not constraints_file.exists():
        raise FileNotFoundError(f"Missing {constraints_file}")

    commands = [
        [
            sys.executable, "-m", "pip", "install", "--no-cache-dir",
            "torch==2.8.0", "torchvision==0.23.0",
            "--index-url", "https://download.pytorch.org/whl/cu128",
        ],
        [
            sys.executable, "-m", "pip", "install", "--no-cache-dir",
            "-r", str(req_file), "-c", str(constraints_file),
        ],
        [
            sys.executable, "-m", "pip", "install", "--no-cache-dir",
            "pytest", "httpx",
        ],
    ]
    step_logs = []
    pip_check_rec = None
    pytest_rec = None
    record = {
        "python_executable": sys.executable,
        "in_venv": sys.prefix != sys.base_prefix,
        "constraints_sha256": sha256_file(constraints_file),
        "requirements_sha256": sha256_file(req_file),
        "install_steps": step_logs,
        "pip_check": None,
        "pytest": None,
        "verified": False,
    }

    try:
        for cmd in commands:
            t0 = time.perf_counter()
            res = run_cmd(cmd, check=True)
            step_logs.append({"command": cmd, "returncode": res.returncode, "elapsed_s": round(time.perf_counter() - t0, 2)})

        # Run pip check and require returncode == 0
        t0 = time.perf_counter()
        pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
        pip_check_rec = {
            "command": [sys.executable, "-m", "pip", "check"],
            "returncode": pip_check.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout": pip_check.stdout.strip(),
            "stderr": pip_check.stderr.strip(),
        }
        record["pip_check"] = pip_check_rec
        log(f"pip check rc={pip_check.returncode}: {pip_check_rec['stdout'][:250]}")

        # Run pytest on the pinned checkout and require returncode == 0
        t0 = time.perf_counter()
        pt = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(repo_dir), capture_output=True, text=True)
        pytest_rec = {
            "command": [sys.executable, "-m", "pytest", "-q"],
            "returncode": pt.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout": pt.stdout.strip(),
            "stderr": pt.stderr.strip(),
        }
        record["pytest"] = pytest_rec
        log(f"pytest rc={pt.returncode} ({pytest_rec['elapsed_s']}s)")

        if pip_check.returncode != 0:
            raise RuntimeError(
                f"pip check failed (rc={pip_check.returncode}); refusing to certify environment:\n"
                f"{pip_check.stdout}\n{pip_check.stderr}"
            )
        if pt.returncode != 0:
            raise RuntimeError(f"pytest failed after clean install:\n{pt.stdout}\n{pt.stderr}")

        record["verified"] = True
        return record
    finally:
        (out_dir / "install_verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def collect_environment(repo_dir: Path, out_dir: Path) -> dict:
    import torch

    pkgs = {}
    for name in (
        "torch", "torchvision", "transformers", "tokenizers", "accelerate",
        "numpy", "Pillow", "scikit-learn", "gradio", "PyMuPDF", "python-docx", "fpdf2",
    ):
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = None

    git_commit = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    code_hashes = {rel: sha256_file(repo_dir / rel) for rel in CORE_CODE_FILES}

    env_info = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "in_venv": sys.prefix != sys.base_prefix,
        "platform": platform.platform(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "devices": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_mib": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 2), 1),
            }
            for i in range(torch.cuda.device_count())
        ],
        "repository_commit": git_commit,
        "code_hashes": code_hashes,
        "packages": pkgs,
    }
    (out_dir / "environment.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    (out_dir / "requirements-lock.txt").write_text(freeze, encoding="utf-8")
    log(
        f"Environment: Python {env_info['python']} | PyTorch {pkgs['torch']} | "
        f"Transformers {pkgs['transformers']} | CUDA {env_info['cuda']} | "
        f"GPU {[d['name'] for d in env_info['devices']]}"
    )
    return env_info


def assert_repo_constants(repo_dir: Path) -> None:
    """Assert repository settings match the frozen evaluation protocol."""
    sys.path.insert(0, str(repo_dir))
    from config import settings

    checks = [
        ("CHUNK_WINDOW", settings.CHUNK_WINDOW, FIXED_WINDOW),
        ("CHUNK_OVERLAP", settings.CHUNK_OVERLAP, FIXED_OVERLAP),
        ("YOUDEN_THRESHOLD", settings.YOUDEN_THRESHOLD, FIXED_THRESHOLDS["youden"]),
        ("CLOSEST_POINT_THRESHOLD", settings.CLOSEST_POINT_THRESHOLD, FIXED_THRESHOLDS["closest_point"]),
        ("FPR_THRESHOLD", settings.FPR_THRESHOLD, FIXED_THRESHOLDS["low_fpr"]),
    ]
    for name, actual, expected in checks:
        if actual != expected:
            raise ValueError(f"Repository constant {name}={actual} differs from frozen protocol {expected}")


def exact_app_preprocess(raw_text: str, normalizer, dehyphen_re) -> str:
    """Exact 3-step preprocessing matching TextNormalizer.preprocess() and human_news_60/common.py."""
    dehyphened = dehyphen_re.sub(r"\1\2", raw_text)
    paragraphs = normalizer.filter_paragraphs(dehyphened)
    paragraphs = [normalizer.normalize(p) for p in paragraphs]
    return "\n".join(paragraphs)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def verify_pdf_readable(pdf_path: Path) -> dict:
    """Verify PDF header, non-empty size, and readability via PyMuPDF."""
    import fitz

    raw = pdf_path.read_bytes()
    if raw[:4] != b"%PDF":
        raise RuntimeError(f"Invalid PDF header in {pdf_path}")
    with fitz.open(str(pdf_path)) as doc:
        page_count = len(doc)
        extracted = "\n".join(page.get_text() for page in doc)
    if page_count < 1 or "VietAIDetector" not in extracted or "Decision:" not in extracted:
        raise RuntimeError(f"PDF content validation failed for {pdf_path}: pages={page_count}")
    return {
        "path": str(pdf_path),
        "size_bytes": len(raw),
        "page_count": page_count,
        "contains_decision": "Decision:" in extracted,
        "sha256": sha256_file(pdf_path),
    }


def submit_file_via_live_gradio(app, file_path: Path, mode: str, window: int, overlap: int, save_pdf_to: Path) -> dict:
    """Launch a live Gradio server, upload a real file via /upload, invoke submit_btn via /queue/join + /queue/data,
    and download & validate the generated PDF report through Gradio's /file= endpoint.
    """
    import httpx

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    t0 = time.perf_counter()
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        prevent_thread_lock=True,
        quiet=True,
        show_error=True,
    )
    try:
        # Wait until Gradio HTTP server responds
        with httpx.Client(timeout=httpx.Timeout(600.0, connect=15.0)) as client:
            ready = False
            for _ in range(60):
                try:
                    resp = client.get(f"{base_url}/config")
                    if resp.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.25)
            if not ready:
                raise RuntimeError("Live Gradio server failed to start within 15s")

            # 1. Upload file via Gradio's real /upload endpoint
            with file_path.open("rb") as f:
                up = client.post(
                    f"{base_url}/upload",
                    files={"files": (file_path.name, f, "application/pdf")},
                )
            up.raise_for_status()
            uploaded_paths = up.json()
            if not uploaded_paths:
                raise RuntimeError(f"Gradio /upload returned empty path list: {up.text}")
            remote_file_path = uploaded_paths[0]
            file_payload = {
                "path": remote_file_path,
                "orig_name": file_path.name,
                "meta": {"_type": "gradio.FileData"},
            }

            # 2. Submit through Gradio's queue event (fn_index=0 is submit_btn.click in create_app)
            inputs = ["", file_payload, mode, window, overlap]
            # The pinned c2eb48b app predates the OCR selector.
            if len(app.fns[0].inputs) == 6:
                inputs.append(app.fns[0].inputs[-1].value)
            session_hash = f"e2e{int(time.time())}"
            join = client.post(
                f"{base_url}/queue/join",
                json={
                    "data": inputs,
                    "event_data": None,
                    "fn_index": 0,
                    "trigger_id": None,
                    "session_hash": session_hash,
                },
            )
            join.raise_for_status()

            final_output = None
            with client.stream("GET", f"{base_url}/queue/data", params={"session_hash": session_hash}) as stream:
                stream.raise_for_status()
                for raw_line in stream.iter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    payload = json.loads(raw_line[5:].strip())
                    msg_type = payload.get("msg")
                    if msg_type == "process_completed":
                        if not payload.get("success", False):
                            raise RuntimeError(f"Gradio event failed: {payload}")
                        final_output = payload["output"]["data"]
                        break

            if final_output is None or len(final_output) != 3:
                raise RuntimeError(f"Unexpected Gradio output: {final_output}")

            summary_html, chunks_df_obj, pdf_file_obj = final_output
            if not summary_html or "Processing Error" in str(summary_html):
                raise RuntimeError(f"Gradio UI returned an error summary: {str(summary_html)[:400]}")

            # Extract chunk row count from Gradio dataframe response
            chunk_rows = []
            if isinstance(chunks_df_obj, dict):
                chunk_rows = chunks_df_obj.get("data", [])
            elif isinstance(chunks_df_obj, list):
                chunk_rows = chunks_df_obj
            if len(chunk_rows) < 1:
                raise RuntimeError(f"Gradio UI returned 0 chunks for {file_path.name}")

            # 3. Download PDF report through Gradio's /file= serving route
            pdf_server_path = pdf_file_obj.get("path") if isinstance(pdf_file_obj, dict) else str(pdf_file_obj)
            if not pdf_server_path:
                raise RuntimeError(f"Gradio UI returned no PDF report path: {pdf_file_obj}")
            dl = client.get(f"{base_url}/file={pdf_server_path}")
            dl.raise_for_status()
            save_pdf_to.write_bytes(dl.content)

        pdf_check = verify_pdf_readable(save_pdf_to)
        return {
            "scope": "live_gradio_http_upload_and_submit",
            "uploaded_file": file_path.name,
            "num_chunks_returned": len(chunk_rows),
            "summary_html_chars": len(str(summary_html)),
            "pdf_report": pdf_check,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        try:
            app.close()
        except Exception:
            pass


def run_e2e_workflow_verification(repo_dir: Path, out_dir: Path, skip_ocr: bool = False) -> tuple[dict, object]:
    """Run full E2E software verification:
    - Live Gradio HTTP upload & submit of a 1-page scanned PDF (OCR -> PhoGPT scoring -> PDF download).
    - Fail-loud OCR verification (never silently skips scanned PDF unless --skip-ocr is explicitly set).
    - Programmatic pipeline verification for TXT, DOCX, and native PDF (first 2 pages) producing
      validated PDF reports and JSON outputs.
    """
    import fitz
    import torch

    sys.path.insert(0, str(repo_dir))
    import frontend.gradio_app as gradio_app
    from config.settings import OBSERVER_MODEL, PERFORMER_MODEL
    from preprocessing.normalizer import TextNormalizer
    from processing.aggregator import ScoreAggregator
    from processing.chunker import TextChunker
    from reporting.pdf_report import PDFReportGenerator
    from schemas.models import DetectionResult

    e2e_dir = out_dir / "e2e_artifacts"
    e2e_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"stages": {}}

    # Prepare 1-page scanned PDF excerpt from official examples/example_scanned.pdf
    scanned_src = repo_dir / "examples/example_scanned.pdf"
    if not skip_ocr:
        if not scanned_src.exists():
            raise FileNotFoundError(f"Required scanned PDF example missing: {scanned_src}")
        one_page_scan = e2e_dir / "example_scanned_page1.pdf"
        with fitz.open(str(scanned_src)) as src_doc:
            dst_doc = fitz.open()
            dst_doc.insert_pdf(src_doc, from_page=0, to_page=0)
            dst_doc.save(str(one_page_scan))
            dst_doc.close()

        # Live Gradio HTTP upload -> OCR (Vintern-1B-v2) -> PhoGPT scoring -> PDF download
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        app = gradio_app.create_app()
        gradio_pdf_out = e2e_dir / "gradio_live_report_scanned_page1.pdf"
        gradio_res = submit_file_via_live_gradio(
            app=app,
            file_path=one_page_scan,
            mode="Youden's J",
            window=FIXED_WINDOW,
            overlap=FIXED_OVERLAP,
            save_pdf_to=gradio_pdf_out,
        )
        if torch.cuda.is_available():
            gradio_res["peak_gpu_gib_ocr_plus_scorer"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        summary["stages"]["gradio_live_scanned_pdf"] = gradio_res
        log(
            f"E2E [Gradio LIVE scanned PDF]: chunks={gradio_res['num_chunks_returned']}, "
            f"pdf={gradio_res['pdf_report']['size_bytes']}B, "
            f"peak_vram={gradio_res.get('peak_gpu_gib_ocr_plus_scorer')} GiB ({gradio_res['elapsed_s']}s)"
        )

        # Free lazy-loaded OCR engine from Gradio's normalizer before bulk FAIDSet scoring
        if getattr(gradio_app._normalizer, "_ocr_engine", None) is not None:
            gradio_app._normalizer._ocr_engine = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Reuse the already-loaded PhoGPT scorer from Gradio (or load once if skip_ocr=True)
    scorer = gradio_app._get_scorer()
    normalizer = TextNormalizer()
    chunker = TextChunker(scorer.tokenizer)
    aggregator = ScoreAggregator()
    pdf_gen = PDFReportGenerator()

    summary["model_revisions"] = {
        "observer": getattr(scorer.observer.config, "_commit_hash", None),
        "performer": getattr(scorer.performer.config, "_commit_hash", None),
    }

    # Programmatic pipeline verification across TXT, DOCX, and native PDF (first 2 pages)
    sample_txt_path = e2e_dir / "sample_academic.txt"
    sample_txt_path.write_text(
        "Nghiên cứu này trình bày một hệ thống mã nguồn mở hỗ trợ phát hiện văn bản tiếng Việt "
        "do mô hình ngôn ngữ lớn sinh ra dựa trên phương pháp VietBinoculars không cần huấn luyện lại. "
        "Hệ thống hỗ trợ đọc văn bản thô, tệp DOCX, PDF gốc và PDF dạng ảnh quét thông qua mô hình OCR, "
        "đồng thời áp dụng cơ chế chia đoạn cửa sổ trượt và tổng hợp theo biểu quyết đa số để xuất báo cáo PDF. "
        "Kết quả phân tích cấp đoạn và báo cáo PDF giúp giảng viên xem xét minh bạch khi đánh giá học thuật.",
        encoding="utf-8",
    )
    native_pdf_src = repo_dir / "examples/example_thesis_native_text.pdf"
    native_pdf_2p = e2e_dir / "example_thesis_native_pages1_2.pdf"
    with fitz.open(str(native_pdf_src)) as src_doc:
        dst_doc = fitz.open()
        dst_doc.insert_pdf(src_doc, from_page=0, to_page=min(1, len(src_doc) - 1))
        dst_doc.save(str(native_pdf_2p))
        dst_doc.close()

    prog_inputs = [
        ("txt", sample_txt_path, "plain"),
        ("docx", repo_dir / "examples/example_native_text.docx", "docx"),
        ("pdf_native_2pages", native_pdf_2p, "pdf_native"),
    ]
    for label, fpath, expected_fmt in prog_inputs:
        t0 = time.perf_counter()
        prep = normalizer.preprocess(fpath.name, fpath.read_bytes())
        if prep.extraction_status != "success" or prep.source_format != expected_fmt:
            raise RuntimeError(
                f"Programmatic extraction failed for {label}: status={prep.extraction_status}, fmt={prep.source_format}"
            )
        chunk_out = chunker.chunk(
            prep.cleaned_text, document_id=f"e2e_{label}", window=FIXED_WINDOW, overlap=FIXED_OVERLAP
        )
        if chunk_out.total_chunks < 1:
            raise RuntimeError(f"Zero chunks after preprocessing for {label}")
        scored_chunks = scorer.score_chunks(chunk_out.chunks)
        agg = aggregator.aggregate(scored_chunks, threshold=FIXED_THRESHOLDS["youden"])
        elapsed = round(time.perf_counter() - t0, 2)

        det_result = DetectionResult(
            document_id=f"e2e_{label}",
            document_name=fpath.name,
            total_chunks=agg.total_chunks,
            ai_chunk_count=agg.ai_chunk_count,
            ai_percentage=agg.ai_percentage,
            applied_threshold=agg.applied_threshold,
            applied_mode="Youden's J",
            final_decision=agg.final_decision,
            chunk_window=FIXED_WINDOW,
            chunk_overlap=FIXED_OVERLAP,
            chunk_details=agg.chunk_details,
            processing_time_seconds=elapsed,
        )
        pdf_out = e2e_dir / f"report_{label}.pdf"
        pdf_out.write_bytes(pdf_gen.generate_pdf(det_result))
        pdf_check = verify_pdf_readable(pdf_out)

        json_out = e2e_dir / f"result_{label}.json"
        json_out.write_text(
            json.dumps(dataclasses.asdict(det_result), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["stages"][f"programmatic_{label}"] = {
            "scope": "programmatic_pipeline_preprocess_score_pdf_json",
            "file": fpath.name,
            "source_format": prep.source_format,
            "cleaned_chars": len(prep.cleaned_text),
            "total_chunks": det_result.total_chunks,
            "ai_percentage": det_result.ai_percentage,
            "final_decision": det_result.final_decision,
            "pdf_report": pdf_check,
            "json_size_bytes": json_out.stat().st_size,
            "elapsed_s": elapsed,
        }
        log(
            f"E2E [Programmatic {label}]: fmt={prep.source_format}, chunks={det_result.total_chunks}, "
            f"decision='{det_result.final_decision}', pdf={pdf_check['size_bytes']}B ({elapsed}s)"
        )

    if torch.cuda.is_available():
        summary["peak_scorer_gpu_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    (out_dir / "e2e_workflow_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary, scorer


def _bootstrap_ci(values) -> list[float] | None:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    s = np.sort(arr)
    return [
        round(float(s[int(0.025 * s.size)]), 4),
        round(float(s[min(s.size - 1, int(0.975 * s.size))]), 4),
    ]


def compute_mean_score_auroc(rows: list[dict], n_boot: int = 2000, seed: int = 20261209) -> dict:
    """Compute threshold-invariant Mean-score AUROC (-mean_score as AI score) with fast exact tie-aware bootstrap 95% CI."""
    import numpy as np

    if not rows:
        return {"mean_score_auroc": None, "mean_score_auroc_ci95": None}
    y_true = np.fromiter((1 if r["label"] == "LLM-generated" else 0 for r in rows), dtype=np.int64, count=len(rows))
    y_score = np.fromiter((-float(r["mean_score"]) for r in rows), dtype=np.float64, count=len(rows))
    n_pos_all = int(y_true.sum())
    n_neg_all = len(rows) - n_pos_all
    if n_pos_all == 0 or n_neg_all == 0:
        return {"mean_score_auroc": None, "mean_score_auroc_ci95": None}

    # Exact Mann-Whitney U over sorted unique score bins (mathematically identical to sklearn.metrics.roc_auc_score, including ties)
    _, inv = np.unique(y_score, return_inverse=True)
    n_bins = int(inv.max()) + 1
    code = inv + y_true * n_bins

    cnt_all = np.bincount(code, minlength=2 * n_bins)
    neg_all = cnt_all[:n_bins].astype(np.float64)
    pos_all = cnt_all[n_bins:].astype(np.float64)
    cum_neg_lt = np.cumsum(neg_all) - neg_all
    val = float(np.dot(pos_all, cum_neg_lt + 0.5 * neg_all) / (n_pos_all * n_neg_all))

    boots: list[float] = []
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        n = len(rows)
        two_bins = 2 * n_bins
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            cnt = np.bincount(code[idx], minlength=two_bins)
            neg_b = cnt[:n_bins]
            pos_b = cnt[n_bins:]
            n_pos_b = int(pos_b.sum())
            n_neg_b = n - n_pos_b
            if n_pos_b == 0 or n_neg_b == 0:
                continue
            cum_lt_b = np.cumsum(neg_b) - neg_b
            boots.append(float(np.dot(pos_b, cum_lt_b + 0.5 * neg_b) / (n_pos_b * n_neg_b)))

    return {"mean_score_auroc": round(val, 4), "mean_score_auroc_ci95": _bootstrap_ci(boots)}


def compute_threshold_metrics(
    rows: list[dict], threshold: float, include_macro_f1: bool = True, n_boot: int = 2000, seed: int = 20261209
) -> dict:
    """Compute majority-voting (> 0.5) classification metrics at a fixed threshold with exact vectorized Multinomial bootstrap 95% CI."""
    import numpy as np

    tkey = str(threshold)
    tp = fp = fn = tn = 0
    for r in rows:
        yt = 1 if r["label"] == "LLM-generated" else 0
        yp = 1 if r["vote_fraction_at"][tkey] > 0.5 else 0
        if yt == 1:
            if yp == 1:
                tp += 1
            else:
                fn += 1
        else:
            if yp == 1:
                fp += 1
            else:
                tn += 1

    n_human = tn + fp
    n_ai = tp + fn
    n = n_human + n_ai

    ai_recall = tp / n_ai if n_ai else None
    human_fpr = fp / n_human if n_human else None
    macro_f1 = None
    if include_macro_f1 and n_human > 0 and n_ai > 0:
        f1_pos = (2.0 * tp) / (2.0 * tp + fp + fn)
        f1_neg = (2.0 * tn) / (2.0 * tn + fp + fn)
        macro_f1 = 0.5 * (f1_pos + f1_neg)

    b_fpr = np.empty(0, dtype=np.float64)
    b_rec = np.empty(0, dtype=np.float64)
    b_f1 = np.empty(0, dtype=np.float64)
    if n_boot > 0 and n > 0:
        rng = np.random.default_rng(seed)
        probs = np.array([tn, fp, fn, tp], dtype=np.float64) / n
        draws = rng.multinomial(n, probs, size=n_boot).astype(np.float64)
        btn, bfp, bfn, btp = draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3]
        bh = btn + bfp
        ba = btp + bfn
        m_h = bh > 0
        m_a = ba > 0
        if np.any(m_h):
            b_fpr = bfp[m_h] / bh[m_h]
        if np.any(m_a):
            b_rec = btp[m_a] / ba[m_a]
        if include_macro_f1:
            both = m_h & m_a
            if np.any(both):
                tp_b, fp_b, fn_b, tn_b = btp[both], bfp[both], bfn[both], btn[both]
                f1_p = (2.0 * tp_b) / (2.0 * tp_b + fp_b + fn_b)
                f1_n = (2.0 * tn_b) / (2.0 * tn_b + fp_b + fn_b)
                b_f1 = 0.5 * (f1_p + f1_n)

    out = {
        "n_human": n_human,
        "n_ai": n_ai,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": tn,
        "human_fpr": round(human_fpr, 4) if human_fpr is not None else None,
        "human_fpr_ci95": _bootstrap_ci(b_fpr),
        "ai_recall": round(ai_recall, 4) if ai_recall is not None else None,
        "ai_recall_ci95": _bootstrap_ci(b_rec),
    }
    if include_macro_f1:
        out["macro_f1"] = round(macro_f1, 4) if macro_f1 is not None else None
        out["macro_f1_ci95"] = _bootstrap_ci(b_f1)
    return out


def compute_score_distribution(rows: list[dict]) -> dict:
    if not rows:
        return {}
    s = sorted(r["mean_score"] for r in rows)
    n = len(s)
    return {
        "n": n,
        "mean": round(statistics.mean(s), 4),
        "median": round(statistics.median(s), 4),
        "q1": round(s[n // 4], 4),
        "q3": round(s[(3 * n) // 4], 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def sync_output_to_drive(out_dir: Path, drive_dir: Path | None) -> bool:
    """Atomically mirror output artifacts & checkpoints to mounted Google Drive (best-effort, never crashes run)."""
    if drive_dir is None:
        return False
    drive_str = str(drive_dir)
    if drive_str.startswith("/content/drive/MyDrive") and not Path("/content/drive/MyDrive").is_dir():
        return False
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(out_dir.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(out_dir)
            dst = drive_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_st = src.stat()
            if dst.exists():
                dst_st = dst.stat()
                if dst_st.st_size == src_st.st_size and int(dst_st.st_mtime) >= int(src_st.st_mtime):
                    continue
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        return True
    except Exception as exc:
        log(f"[DRIVE-SYNC] Warning: non-fatal sync error to {drive_dir}: {exc}")
        return False


def evaluate_faidset(
    repo_dir: Path,
    dataset_dir: Path,
    out_dir: Path,
    scorer,
    mode: str,
    repo_commit: str,
    code_hashes: dict[str, str],
    precision: str,
    max_wall_seconds: int,
    start_ts: float,
    resume: bool = False,
    n_boot: int = 2000,
    drive_sync_dir: Path | None = None,
) -> tuple[dict, bool]:
    """Run integrity-verified, resumable FAIDSet evaluation with exact 3-step preprocessing."""
    import torch

    sys.path.insert(0, str(repo_dir))
    from preprocessing.normalizer import TextNormalizer
    from preprocessing.text_utils import DEHYPHEN_RE
    from processing.chunker import TextChunker

    validated = validate_frozen_dataset(dataset_dir, mode)
    docs = validated["docs"]
    doc_by_id = validated["doc_by_id"]
    target_ids = validated["target_ids"]
    expected_id_set = set(target_ids)
    lb_id_set = validated["lb_id_set"]

    checkpoint_meta = {
        "mode": mode,
        "expected_count": len(expected_id_set),
        "dataset_sha256": validated["hashes"]["faidset_vi_3000_sha256"],
        "manifest_sha256": validated["hashes"]["manifest_sha256"],
        "protocol_sha256": validated["protocol_sha256"],
        "target_ids_sha256": validated["target_ids_sha256"],
        "length_balanced_ids_sha256": validated["hashes"]["length_balanced_ids_sha256"],
        "repository_commit": repo_commit,
        "code_hashes": code_hashes,
        "window": FIXED_WINDOW,
        "overlap": FIXED_OVERLAP,
        "thresholds": FIXED_THRESHOLDS,
        "precision": precision,
    }

    meta_path = out_dir / "checkpoint_meta.json"
    pred_path = out_dir / "faidset_predictions.jsonl"
    status_path = out_dir / "run_status.json"

    records: list[dict] = []
    completed_ids: set[str] = set()

    if pred_path.exists() or meta_path.exists():
        if not resume:
            raise FileExistsError(
                f"Existing checkpoint found in {out_dir}. Pass --resume to continue or use a clean output directory."
            )
        if not meta_path.exists():
            raise ValueError("Cannot resume: checkpoint_meta.json is missing.")
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved_meta != checkpoint_meta:
            diffs = {
                k: {"saved": saved_meta.get(k), "current": checkpoint_meta.get(k)}
                for k in sorted(set(saved_meta) | set(checkpoint_meta))
                if saved_meta.get(k) != checkpoint_meta.get(k)
            }
            raise ValueError(f"Checkpoint metadata mismatch — refusing to mix runs: {json.dumps(diffs, indent=2)}")
        if pred_path.exists():
            for line_no, line in enumerate(pred_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = rec["id"]
                if rid not in expected_id_set:
                    raise ValueError(f"Checkpoint line {line_no}: unexpected ID '{rid}' outside target set")
                if rid in completed_ids:
                    raise ValueError(f"Checkpoint line {line_no}: duplicate ID '{rid}'")
                if rec.get("preprocessed_sha256") != doc_by_id[rid]["preprocessed_sha256"]:
                    raise ValueError(f"Checkpoint line {line_no}: preprocessed_sha256 mismatch for ID '{rid}'")
                completed_ids.add(rid)
                records.append(rec)
        log(f"Verified & resumed {len(records)}/{len(expected_id_set)} predictions from matching checkpoint.")
    else:
        meta_path.write_text(json.dumps(checkpoint_meta, indent=2) + "\n", encoding="utf-8")

    normalizer = TextNormalizer()
    chunker = TextChunker(scorer.tokenizer)
    t_eval = time.perf_counter()
    processed_now = 0
    stopped_by_watchdog = False

    with pred_path.open("a", encoding="utf-8") as out_f:
        for idx, doc in enumerate(docs, 1):
            if doc["id"] in completed_ids:
                continue

            elapsed_total = time.perf_counter() - start_ts
            if elapsed_total > max_wall_seconds:
                stopped_by_watchdog = True
                log(
                    f"WATCHDOG: Reached internal max_wall_seconds={max_wall_seconds}s at "
                    f"{len(records)}/{len(docs)} docs. Flushing checkpoint and exiting incomplete."
                )
                break

            cleaned = exact_app_preprocess(doc["text"], normalizer, DEHYPHEN_RE)
            actual_hash = sha256_text(cleaned)
            if actual_hash != doc["preprocessed_sha256"]:
                raise ValueError(
                    f"Preprocessing drift detected on id={doc['id']}: "
                    f"expected {doc['preprocessed_sha256']}, got {actual_hash}"
                )

            chunk_out = chunker.chunk(
                cleaned, document_id=doc["id"], window=FIXED_WINDOW, overlap=FIXED_OVERLAP
            )
            scored = scorer.score_chunks(chunk_out.chunks)
            scores = [float(c.score) for c in scored]
            if not scores or any(not math.isfinite(s) for s in scores):
                raise RuntimeError(f"Non-finite score encountered on id={doc['id']}: {scores}")

            mean_score = sum(scores) / len(scores)
            vote_fracs = {
                str(tval): sum(1 for s in scores if s < tval) / len(scores)
                for tval in FIXED_THRESHOLDS.values()
            }
            rec = {
                "eval_index": doc["eval_index"],
                "id": doc["id"],
                "label": doc["label"],
                "model": doc["model"],
                "num_tokens": doc["num_tokens"],
                "length_bin": doc["length_bin"],
                "preprocessed_sha256": actual_hash,
                "num_chunks": len(scores),
                "chunk_scores": [round(s, 6) for s in scores],
                "mean_score": round(mean_score, 6),
                "vote_fraction_at": {k: round(v, 6) for k, v in vote_fracs.items()},
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            records.append(rec)
            completed_ids.add(doc["id"])
            processed_now += 1

            sync_every = 10 if mode == "pilot" else 25
            if processed_now % sync_every == 0 or len(records) == len(docs):
                dt = time.perf_counter() - t_eval
                rate = processed_now / dt if dt > 0 else 0.0
                rem = (len(docs) - len(records)) / rate if rate > 0 else 0.0
                vram = (torch.cuda.memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
                log(
                    f"FAIDSet ({mode}) progress: {len(records)}/{len(docs)} docs | "
                    f"{rate:.2f} docs/s | ETA {rem / 60:.1f} min | VRAM {vram:.2f} GiB"
                )
                status_path.write_text(
                    json.dumps(
                        {
                            "mode": mode,
                            "status": "running",
                            "complete": False,
                            "scored_count": len(records),
                            "expected_count": len(docs),
                            "docs_per_sec": round(rate, 3),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if sync_output_to_drive(out_dir, drive_sync_dir):
                    log(f"[DRIVE-SYNC] Mirrored {len(records)}/{len(docs)} checkpoints to {drive_sync_dir}")

    unique_ids = {r["id"] for r in records}
    is_complete = (
        not stopped_by_watchdog
        and len(records) == len(expected_id_set)
        and unique_ids == expected_id_set
    )

    run_status = {
        "mode": mode,
        "status": "complete" if is_complete else ("incomplete_watchdog" if stopped_by_watchdog else "incomplete"),
        "complete": is_complete,
        "scored_count": len(records),
        "unique_id_count": len(unique_ids),
        "expected_count": len(expected_id_set),
        "missing_count": len(expected_id_set - unique_ids),
        "elapsed_s": round(time.perf_counter() - start_ts, 2),
    }
    status_path.write_text(json.dumps(run_status, indent=2) + "\n", encoding="utf-8")

    # Compute comprehensive statistical report
    human_rows = [r for r in records if r["label"] == "human-written"]
    ai_rows = [r for r in records if r["label"] == "LLM-generated"]
    collab_rows = [r for r in records if r["label"] == "human–LLM collaborative"]
    binary_rows = human_rows + ai_rows
    lb_rows = [r for r in binary_rows if r["id"] in lb_id_set]

    metrics_out: dict = {
        "mode": mode,
        "status": run_status["status"],
        "complete": is_complete,
        "scored_count": len(records),
        "expected_count": len(expected_id_set),
        "config": {"window": FIXED_WINDOW, "overlap": FIXED_OVERLAP},
        "thresholds": FIXED_THRESHOLDS,
        "auroc_definition": "Mean-score AUROC using negated mean chunk VietBinoculars score (-r_mean); distinct from majority-vote AUROC (r_vote) in Table 5.",
        "ci_note": (
            f"Row-level bootstrap ({n_boot} resamples). Public FAIDSet test records do not include source-document IDs, "
            "so excerpts from the same thesis/article may be dependent and row-level CIs may understate uncertainty."
        ),
        "score_distributions_by_class": {
            "human-written": compute_score_distribution(human_rows),
            "human–LLM collaborative": compute_score_distribution(collab_rows),
            "LLM-generated": compute_score_distribution(ai_rows),
        },
        "binary_pooled_1to1": {
            "n_human": len(human_rows),
            "n_ai": len(ai_rows),
            **compute_mean_score_auroc(binary_rows, n_boot=n_boot),
            "by_threshold": {
                tname: compute_threshold_metrics(binary_rows, tval, include_macro_f1=True, n_boot=n_boot)
                for tname, tval in FIXED_THRESHOLDS.items()
            },
        },
        "binary_length_balanced_25tok_groups": {
            "note": "Two length-balanced groups with equal counts per 25-token bin across [100, 399]; unpaired excerpts, not paired source documents.",
            "n_human": sum(1 for r in lb_rows if r["label"] == "human-written"),
            "n_ai": sum(1 for r in lb_rows if r["label"] == "LLM-generated"),
            **compute_mean_score_auroc(lb_rows, n_boot=n_boot),
            "by_threshold": {
                tname: compute_threshold_metrics(lb_rows, tval, include_macro_f1=True, n_boot=n_boot)
                for tname, tval in FIXED_THRESHOLDS.items()
            },
        },
        "by_generator_ai_only_and_shared_human_auroc": {
            "note": (
                "Each generator row evaluates AI recall and FN on that generator's AI samples alone, and Mean-score AUROC "
                "against the shared human-written pool. Human FPR is identical across generators at each threshold and is "
                "reported once in binary_pooled_1to1 (4:1 Macro-F1 is intentionally omitted)."
            ),
            "generators": {},
        },
        "collaborative_analysis": {
            "note": "FAIDSet human–LLM collaborative combines LLM-polished, LLM-continued, and LLM-paraphrased human inputs; flag rate is not misconduct accuracy.",
            "by_threshold": {},
        },
    }

    import numpy as np

    for gen, novelty_tag in GENERATOR_FAMILIES.items():
        gen_ai = [r for r in ai_rows if r["model"] == gen]
        gen_vs_human = human_rows + gen_ai
        gen_entry = {
            "calibration_status": novelty_tag,
            "n_ai": len(gen_ai),
            "shared_n_human_for_auroc": len(human_rows),
            **compute_mean_score_auroc(gen_vs_human, n_boot=n_boot),
            "by_threshold": {},
        }
        for tname, tval in FIXED_THRESHOLDS.items():
            # Recall & FN on the generator's AI documents only (no repeated FPR, no 4:1 Macro-F1)
            tp = sum(1 for r in gen_ai if r["vote_fraction_at"][str(tval)] > 0.5)
            fn = len(gen_ai) - tp
            rec_val = tp / len(gen_ai) if gen_ai else None
            b_rec = np.empty(0, dtype=np.float64)
            if gen_ai and n_boot > 0:
                rng = np.random.default_rng(20261209)
                b_rec = rng.binomial(len(gen_ai), tp / len(gen_ai), size=n_boot) / len(gen_ai)
            gen_entry["by_threshold"][tname] = {
                "tp": tp,
                "fn": fn,
                "n_ai": len(gen_ai),
                "ai_recall": round(rec_val, 4) if rec_val is not None else None,
                "ai_recall_ci95": _bootstrap_ci(b_rec),
            }
        metrics_out["by_generator_ai_only_and_shared_human_auroc"]["generators"][gen] = gen_entry

    for tname, tval in FIXED_THRESHOLDS.items():
        if collab_rows:
            flagged_ai = sum(1 for r in collab_rows if r["vote_fraction_at"][str(tval)] > 0.5)
            partial_any = sum(1 for r in collab_rows if 0.0 < r["vote_fraction_at"][str(tval)] <= 0.5)
            by_gen = {}
            for gen in GENERATOR_FAMILIES:
                gsub = [r for r in collab_rows if r["model"] == gen]
                if gsub:
                    c_flag = sum(1 for r in gsub if r["vote_fraction_at"][str(tval)] > 0.5)
                    by_gen[gen] = {"flagged_ai": c_flag, "n": len(gsub), "rate": round(c_flag / len(gsub), 4)}
            metrics_out["collaborative_analysis"]["by_threshold"][tname] = {
                "n_collab": len(collab_rows),
                "flagged_ai_count": flagged_ai,
                "flagged_ai_rate": round(flagged_ai / len(collab_rows), 4),
                "partially_ai_count": partial_any,
                "by_generator": by_gen,
            }

    (out_dir / "faidset_metrics.json").write_text(
        json.dumps(metrics_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if sync_output_to_drive(out_dir, drive_sync_dir):
        log(f"[DRIVE-SYNC] Mirrored final metrics & status ({run_status['status']}) to {drive_sync_dir}")
    log(f"Saved faidset_metrics.json (status={run_status['status']}, complete={is_complete})")
    return metrics_out, is_complete


def main() -> None:
    start_ts = time.perf_counter()
    script_dir = Path(__file__).resolve().parent
    local_pkg = (script_dir / "dataset").is_dir()
    default_repo = Path("/tmp/VietAIDetector_app_c2eb48b") if local_pkg else Path("/content/VietAIDetector")
    default_constraints = (
        script_dir / "constraints_l4_cu128.txt"
        if (script_dir / "constraints_l4_cu128.txt").is_file()
        else Path("/content/constraints_l4_cu128.txt")
    )
    default_dataset = script_dir / "dataset" if local_pkg else Path("/content/dataset")
    default_output = script_dir / "l4_eval_output" if local_pkg else Path("/content/l4_eval_output")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=default_repo)
    parser.add_argument("--repo-url", type=str, default="https://github.com/trieuntu/VietAIDetector.git")
    parser.add_argument("--repo-commit", type=str, default=DEFAULT_PINNED_SHORT)
    parser.add_argument("--constraints", type=Path, default=default_constraints)
    parser.add_argument("--dataset-dir", type=Path, default=default_dataset)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--validate-dataset-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--max-wall-seconds", type=int, default=1500)
    args = parser.parse_args()

    # Always validate frozen dataset FIRST (before install, E2E, or GPU work)
    validated = validate_frozen_dataset(args.dataset_dir, args.mode)
    log(
        f"Validated frozen dataset ({args.mode}): {len(validated['target_ids'])} target IDs, "
        f"4 protocol checksums verified, manifest 3,000 IDs exact match."
    )
    if args.validate_dataset_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    repo_commit = ensure_pinned_repo(args.repo, args.repo_commit, repo_url=args.repo_url)

    if not args.skip_install:
        try:
            install_and_verify_env(args.repo, args.constraints, args.output)
        finally:
            sync_output_to_drive(args.output, args.drive_sync_dir)

    env_info = collect_environment(args.repo, args.output)
    assert_repo_constants(args.repo)
    sync_output_to_drive(args.output, args.drive_sync_dir)

    if not args.skip_e2e:
        try:
            _, scorer = run_e2e_workflow_verification(args.repo, args.output, skip_ocr=args.skip_ocr)
        finally:
            if sync_output_to_drive(args.output, args.drive_sync_dir):
                log(f"[DRIVE-SYNC] Mirrored E2E artifacts to {args.drive_sync_dir}")
    else:
        sys.path.insert(0, str(args.repo))
        from config.settings import OBSERVER_MODEL, PERFORMER_MODEL
        from core.scorer import VietBinocularsScorer
        scorer = VietBinocularsScorer(
            OBSERVER_MODEL, PERFORMER_MODEL, device1="cuda:0", device2="cuda:0", use_bf16=True
        )

    metrics, is_complete = evaluate_faidset(
        repo_dir=args.repo,
        dataset_dir=args.dataset_dir,
        out_dir=args.output,
        scorer=scorer,
        mode=args.mode,
        repo_commit=repo_commit,
        code_hashes=env_info["code_hashes"],
        precision="bfloat16",
        max_wall_seconds=args.max_wall_seconds,
        start_ts=start_ts,
        resume=args.resume,
        drive_sync_dir=args.drive_sync_dir,
    )
    log("=== POOLED BINARY SUMMARY ===")
    log(json.dumps(metrics["binary_pooled_1to1"], indent=2))
    log(f"Total elapsed: {round(time.perf_counter() - start_ts, 1)}s | complete={is_complete}")
    if not is_complete:
        sys.exit(EXIT_INCOMPLETE_WATCHDOG)


if __name__ == "__main__":
    main()
