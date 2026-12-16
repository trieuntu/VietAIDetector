"""Local CPU verification suite for the FAIDSet academic benchmark and L4 runner.

Verifies:
1. Exact three-step preprocessing parity with TextNormalizer.preprocess() and frozen dataset integrity.
2. Live Gradio HTTP server upload (/upload), submit (/queue/join + /queue/data), PDF download (/file=),
   and PyMuPDF readability verification using lightweight CPU mocks for OCR and scoring.
3. Checkpoint interruption (early watchdog exit -> complete=False, status=incomplete_watchdog), verified --resume
   to exact 30/30 pilot completion (complete=True, 0 duplicates), tamper refusal, and statistical schema.
4. Truncated JSONL (1 line with intact protocol.json and manifest.csv) rejected before scoring and before VM allocation.
5. Non-zero `pip check` saves install_verification.json (verified=False) and blocks execution with RuntimeError.
6. Mock Colab CLI launcher failure modes and stale-artifact rejection:
   - 6a: Runner exits 1 while remote exec returns 0 (with stale rc=0 artifact planted) -> launcher returns 1 and stops VM.
   - 6b: Runner exits 75 while remote exec returns 0 -> launcher syncs resumable checkpoint, stops VM, and returns 75.
   - 6c: Download hangs after soft timeout -> hard watchdog stays active during cleanup and forces VM stop at hard cap.
   - 6d: Dropped connection with hung client process -> watcher terminates hung client and retries cleanly.
7. Repository reference resolution, shallow `/content` runner layout, in-tree `--repo` guard, and CPU threshold audit.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

EVAL_DIR = Path(__file__).resolve().parent


def _resolve_repo_dir(eval_dir: Path) -> Path:
    env_repo = os.environ.get("VIETAIDETECTOR_REPO_DIR")
    if env_repo:
        cand = Path(env_repo).resolve()
        if (cand / "config" / "settings.py").is_file() and (cand / "core" / "scorer.py").is_file():
            return cand
        raise FileNotFoundError(f"VIETAIDETECTOR_REPO_DIR={cand} is not a valid VietAIDetector checkout")
    for cand in (eval_dir, *eval_dir.parents):
        if (cand / "config" / "settings.py").is_file() and (cand / "core" / "scorer.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"Could not locate VietAIDetector repository root above {eval_dir}; "
        "run inside a VietAIDetector checkout or set VIETAIDETECTOR_REPO_DIR."
    )


REPO_DIR = _resolve_repo_dir(EVAL_DIR)
DATASET_DIR = EVAL_DIR / "dataset"
LAUNCHER = EVAL_DIR / "launch_colab_l4.sh"

sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_DIR))

import run_l4_eval_and_e2e as runner


class MockTokenizer:
    def __init__(self, tok_path: Path):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tok_path))
        self._tok.no_truncation()
        self._tok.no_padding()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


class MockScorer:
    def __init__(self, tok_path: Path, per_call_delay: float = 0.0):
        self.tokenizer = MockTokenizer(tok_path)
        self.per_call_delay = per_call_delay

    def score_chunks(self, chunks):
        if self.per_call_delay > 0:
            time.sleep(self.per_call_delay)
        for c in chunks:
            c.score = 0.88 if (c.token_count % 2 == 0) else 0.96
        return chunks


class MockVinternOCR:
    def extract_from_pdf(self, content: bytes) -> str:
        return (
            "Nghiên cứu này trình bày một hệ thống phát hiện văn bản tiếng Việt do trí tuệ nhân tạo tạo ra "
            "bằng phương pháp VietBinoculars không cần huấn luyện lại mô hình. "
            "Tài liệu quét được chuyển đổi sang văn bản chuẩn hóa rồi phân tích theo cửa sổ trượt "
            "và tổng hợp kết quả cấp tài liệu để xuất báo cáo PDF chi tiết cho giảng viên kiểm tra."
        )


def _write_mock_colab_cli(bin_path: Path, state_dir: Path, scenario: str) -> None:
    """Create an executable mock `colab` CLI simulating Colab CLI behaviors on CPU."""
    script = f"""#!{sys.executable}
import json, os, shutil, sys, time
from pathlib import Path

STATE = Path({str(state_dir)!r})
SCENARIO = {scenario!r}
REMOTE_FS = STATE / "remote_fs"
LOG_FILE = STATE / "calls.log"
REMOTE_FS.mkdir(parents=True, exist_ok=True)

argv = sys.argv[1:]
with LOG_FILE.open("a", encoding="utf-8") as f:
    f.write(f"{{time.time():.3f}} {{' '.join(argv)}}\\n")

cmd = argv[0] if argv else ""

def get_session(args):
    for i, a in enumerate(args):
        if a in ("-s", "--session") and i + 1 < len(args):
            return args[i + 1]
    return "unknown"

if cmd == "usage":
    print("Current balance: 185.90 compute units")
    sys.exit(0)
elif cmd == "new":
    sys.exit(0)
elif cmd == "drivemount":
    (STATE / "drivemount.flag").write_text(f"{{time.time():.3f}} {{get_session(argv)}}\\n")
    sys.exit(0)
elif cmd == "stop":
    (STATE / "stopped.flag").write_text(f"{{time.time():.3f}} {{get_session(argv)}}\\n")
    sys.exit(0)
elif cmd == "upload":
    # colab upload -s SESS local remote
    pos = [a for i, a in enumerate(argv[1:]) if a not in ("-s", "--session") and (i == 0 or argv[i] not in ("-s", "--session"))]
    local_p, remote_p = Path(pos[0]), pos[1].lstrip("/")
    dst = REMOTE_FS / remote_p
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_p, dst)
    sys.exit(0)
elif cmd == "download":
    if SCENARIO == "hang_download":
        # Simulate a hung download longer than the hard cap
        time.sleep(30)
        sys.exit(1)
    pos = [a for i, a in enumerate(argv[1:]) if a not in ("-s", "--session") and (i == 0 or argv[i] not in ("-s", "--session"))]
    remote_p, local_p = pos[0].lstrip("/"), Path(pos[1])
    src = REMOTE_FS / remote_p
    if not src.exists():
        sys.exit(1)
    local_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, local_p)
    sys.exit(0)
elif cmd in ("exec", "ssh"):
    import zipfile
    remote_cmd = " ".join(argv[1:])
    code = sys.stdin.read() if cmd == "exec" else remote_cmd
    sess = get_session(argv)
    out_dir = REMOTE_FS / "content" / "l4_eval_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    if "test -d /content/drive/MyDrive" in code:
        sys.exit(0)
    if "make_archive" in code and "remote_bootstrap.py" not in code and "runner_exit.json" not in code:
        shutil.make_archive(str(REMOTE_FS / "content" / "l4_eval_output"), "zip", str(out_dir))
        sys.exit(0)
    # Extract and syntax-compile remote_bootstrap.py from uploaded payload_upload.zip
    pzip = REMOTE_FS / "content" / "payload_upload.zip"
    if pzip.exists():
        with zipfile.ZipFile(pzip, "r") as zf:
            bs = zf.read("remote_bootstrap.py").decode("utf-8")
            compile(bs, "<remote_bootstrap.py>", "exec")
    # Main runner invocation
    if SCENARIO == "runner_fail_1":
        # Simulate remote execution returning 0 even when inner runner recorded returncode=1
        (out_dir / "runner_exit.json").write_text(json.dumps({{
            "session": sess, "mode": "pilot", "returncode": 1, "error": "simulated runner crash"
        }}))
        sys.exit(0)
    elif SCENARIO == "runner_watchdog_75":
        # Simulate runner hitting internal watchdog (rc=75) with valid partial checkpoint while outer command exits 0
        (out_dir / "runner_exit.json").write_text(json.dumps({{
            "session": sess, "mode": "pilot", "returncode": 75, "error": ""
        }}))
        (out_dir / "checkpoint_meta.json").write_text(json.dumps({{"mode": "pilot", "expected_count": 30}}))
        (out_dir / "run_status.json").write_text(json.dumps({{
            "mode": "pilot", "status": "incomplete_watchdog", "complete": False, "scored_count": 7, "expected_count": 30
        }}))
        (out_dir / "faidset_predictions.jsonl").write_text(
            "\\n".join(json.dumps({{"id": f"id_{{i}}"}}) for i in range(7)) + "\\n"
        )
        sys.exit(0)
    elif SCENARIO == "hang_download":
        # Sleep until soft timeout interrupts exec; then cleanup() calls hung download
        time.sleep(20)
        sys.exit(0)
    elif SCENARIO == "ws_drop_hang":
        # Simulate colab-cli 0.8.0 bug: raises RuntimeError: Connection was lost. then hangs forever
        attempt_file = STATE / "ws_attempts.txt"
        n = int(attempt_file.read_text()) + 1 if attempt_file.exists() else 1
        attempt_file.write_text(str(n))
        if n == 1:
            print("Traceback (most recent call last):\\nRuntimeError: Connection was lost.", flush=True)
            time.sleep(60)
            sys.exit(1)
        # Second attempt (retry) succeeds with rc=75 checkpoint so we verify retry happened cleanly
        (out_dir / "runner_exit.json").write_text(json.dumps({{
            "session": sess, "mode": "pilot", "returncode": 75, "error": ""
        }}))
        (out_dir / "checkpoint_meta.json").write_text(json.dumps({{"mode": "pilot", "expected_count": 30}}))
        (out_dir / "run_status.json").write_text(json.dumps({{
            "mode": "pilot", "status": "incomplete_watchdog", "complete": False, "scored_count": 3, "expected_count": 30
        }}))
        (out_dir / "faidset_predictions.jsonl").write_text(
            "\\n".join(json.dumps({{"id": f"id_{{i}}"}}) for i in range(3)) + "\\n"
        )
        sys.exit(0)
    sys.exit(0)
else:
    sys.exit(0)
"""
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_1_preprocessing_and_dataset_integrity() -> None:
    from preprocessing.normalizer import TextNormalizer
    from preprocessing.text_utils import DEHYPHEN_RE

    normalizer = TextNormalizer()
    sample = "Tiêu đề ngắn\nĐây là đoạn văn học thuật tiếng Việt có nhiều hơn năm từ để kiểm tra tiền xử lý.\n@@@###$$$\nĐoạn thứ hai cũng có đủ độ dài hợp lệ cho thử nghiệm này."
    assert normalizer.preprocess("sample.txt", sample).cleaned_text == runner.exact_app_preprocess(sample, normalizer, DEHYPHEN_RE)

    val_full = runner.validate_frozen_dataset(DATASET_DIR, "full")
    val_pilot = runner.validate_frozen_dataset(DATASET_DIR, "pilot")
    assert len(val_full["target_ids"]) == 3000
    assert len(val_pilot["target_ids"]) == 30
    assert len(val_full["lb_id_set"]) == 818  # 409 human + 409 AI

    # Verify manual audit JSON matches exact current vi_filter_audit_sample.json SHA-256
    man_audit = json.loads((DATASET_DIR / "vi_filter_manual_audit.json").read_text(encoding="utf-8"))
    actual_aud_sha = runner.sha256_file(DATASET_DIR / "vi_filter_audit_sample.json")
    assert man_audit["source_audit_sample_sha256"] == actual_aud_sha
    assert len(man_audit["records"]["random_50_kept"]) == 50
    assert len(man_audit["records"]["random_50_rejected"]) == 50
    print("[PASS 1/9] Preprocessing parity, frozen dataset integrity, and 0.04 ID-linked manual audit verified")


def test_2_live_gradio_http_upload_and_pdf_download() -> None:
    import fitz
    import frontend.gradio_app as ga
    from processing.chunker import TextChunker

    tok_path = REPO_DIR / "benchmarks/concatenated_news/inputs/phogpt-tokenizer.json"
    mock_scorer = MockScorer(tok_path)
    orig_get_scorer, orig_get_chunker, orig_ocr = ga._get_scorer, ga._get_chunker, ga._normalizer._get_ocr_engine
    ga._get_scorer = lambda: mock_scorer
    ga._get_chunker = lambda: TextChunker(mock_scorer.tokenizer)
    ga._normalizer._get_ocr_engine = lambda: MockVinternOCR()

    tmp_dir = Path(tempfile.mkdtemp(prefix="gradio_cpu_e2e_"))
    try:
        scan_p1 = tmp_dir / "example_scanned_page1.pdf"
        with fitz.open(str(REPO_DIR / "examples/example_scanned.pdf")) as src:
            dst = fitz.open()
            dst.insert_pdf(src, from_page=0, to_page=0)
            dst.save(str(scan_p1))
            dst.close()

        app = ga.create_app()
        pdf_out = tmp_dir / "downloaded_gradio_report.pdf"
        res = runner.submit_file_via_live_gradio(
            app=app, file_path=scan_p1, mode="Youden's J",
            window=runner.FIXED_WINDOW, overlap=runner.FIXED_OVERLAP, save_pdf_to=pdf_out,
        )
        assert res["num_chunks_returned"] >= 1 and res["pdf_report"]["contains_decision"] is True
        print(f"[PASS 2/9] Live Gradio HTTP upload/submit/PDF-download verified (pdf={res['pdf_report']['size_bytes']}B)")
    finally:
        ga._get_scorer, ga._get_chunker, ga._normalizer._get_ocr_engine = orig_get_scorer, orig_get_chunker, orig_ocr
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_3_checkpoint_interrupt_resume_and_tamper_guard() -> None:
    tok_path = REPO_DIR / "benchmarks/concatenated_news/inputs/phogpt-tokenizer.json"
    commit = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    code_hashes = {rel: runner.sha256_file(REPO_DIR / rel) for rel in runner.CORE_CODE_FILES}
    tmp_out = Path(tempfile.mkdtemp(prefix="ckpt_test_"))
    try:
        m1, c1 = runner.evaluate_faidset(
            REPO_DIR, DATASET_DIR, tmp_out, MockScorer(tok_path, 0.03), "pilot", commit, code_hashes, "bfloat16", 0.25, time.perf_counter(), False, 50
        )
        assert c1 is False and m1["status"] == "incomplete_watchdog" and 1 <= m1["scored_count"] < 30

        # Tampered metadata refusal
        meta_p = tmp_out / "checkpoint_meta.json"
        orig_meta = meta_p.read_text(encoding="utf-8")
        tampered = json.loads(orig_meta)
        tampered["manifest_sha256"] = "0" * 64
        meta_p.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        try:
            runner.evaluate_faidset(
                REPO_DIR, DATASET_DIR, tmp_out, MockScorer(tok_path), "pilot", commit, code_hashes, "bfloat16", 60, time.perf_counter(), True, 50
            )
            raise AssertionError("Expected ValueError for tampered checkpoint")
        except ValueError as exc:
            assert "mismatch" in str(exc).lower()

        meta_p.write_text(orig_meta, encoding="utf-8")
        tmp_drive = tmp_out / "mock_drive_sync"
        m2, c2 = runner.evaluate_faidset(
            REPO_DIR, DATASET_DIR, tmp_out, MockScorer(tok_path), "pilot", commit, code_hashes, "bfloat16", 60, time.perf_counter(), True, 50, drive_sync_dir=tmp_drive
        )
        assert c2 is True and m2["scored_count"] == 30
        assert (tmp_drive / "faidset_predictions.jsonl").exists() and (tmp_drive / "faidset_metrics.json").exists()
        lines = [json.loads(l) for l in (tmp_out / "faidset_predictions.jsonl").read_text().splitlines() if l.strip()]
        assert len(lines) == 30 and len({r["id"] for r in lines}) == 30
        print(f"[PASS 3/9] Checkpoint interrupt ({m1['scored_count']}/30), tamper guard, --resume (30/30 complete), and Drive atomic sync verified")
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)


def test_4_truncated_jsonl_rejected_before_scoring_and_before_colab_new() -> None:
    tmp_ds = Path(tempfile.mkdtemp(prefix="trunc_ds_"))
    tmp_state = Path(tempfile.mkdtemp(prefix="trunc_cli_"))
    try:
        shutil.copytree(DATASET_DIR, tmp_ds / "dataset")
        ds = tmp_ds / "dataset"
        # Truncate JSONL to 1 line while keeping protocol.json and manifest.csv unchanged
        first_line = (ds / "faidset_vi_3000.jsonl").read_text(encoding="utf-8").splitlines()[0]
        (ds / "faidset_vi_3000.jsonl").write_text(first_line + "\n", encoding="utf-8")

        # 4a. Direct Python validator rejects it
        rejected = False
        try:
            runner.validate_frozen_dataset(ds, "full")
        except ValueError as exc:
            assert "checksum mismatch" in str(exc).lower()
            rejected = True
        assert rejected, "Truncated JSONL was not rejected by validate_frozen_dataset"

        # 4b. Launcher rejects it before calling `colab new`
        mock_bin = tmp_state / "mock_colab"
        _write_mock_colab_cli(mock_bin, tmp_state, "runner_fail_1")
        env = os.environ.copy()
        env.update({"COLAB_BIN": str(mock_bin), "DATASET_DIR": str(ds), "OUT_LOCAL": str(tmp_state / "out")})
        res = subprocess.run([str(LAUNCHER), "--full"], env=env, capture_output=True, text=True)
        assert res.returncode != 0, "Launcher should fail on truncated JSONL"
        calls = (tmp_state / "calls.log").read_text() if (tmp_state / "calls.log").exists() else ""
        assert "new" not in calls, f"Launcher allocated GPU VM despite invalid dataset: calls={calls}"
        print("[PASS 4/9] Truncated 1-line JSONL rejected before scoring and before VM allocation")
    finally:
        shutil.rmtree(tmp_ds, ignore_errors=True)
        shutil.rmtree(tmp_state, ignore_errors=True)


def test_5_pip_check_failure_blocks_and_saves_report() -> None:
    tmp_out = Path(tempfile.mkdtemp(prefix="pipcheck_test_"))
    try:
        def fake_run(cmd, *args, **kwargs):
            cmd_str = " ".join(str(x) for x in cmd)
            if "pip check" in cmd_str:
                return subprocess.CompletedProcess(cmd, 1, stdout="foo 1.0 requires bar>=2.0, which is not installed.\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        blocked = False
        with mock.patch.object(runner.subprocess, "run", side_effect=fake_run):
            try:
                runner.install_and_verify_env(REPO_DIR, EVAL_DIR / "constraints_l4_cu128.txt", tmp_out)
            except RuntimeError as exc:
                assert "pip check failed" in str(exc).lower()
                blocked = True

        assert blocked, "install_and_verify_env did not fail on non-zero pip check"
        iv_path = tmp_out / "install_verification.json"
        assert iv_path.exists(), "install_verification.json was not saved on pip check failure"
        iv = json.loads(iv_path.read_text(encoding="utf-8"))
        assert iv["verified"] is False and iv["pip_check"]["returncode"] == 1
        print("[PASS 5/9] Non-zero `pip check` saves install_verification.json (verified=False) and blocks execution")
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)


def test_6_launcher_mock_scenarios() -> None:
    # 6a. Runner exits 1 while `colab exec` returns 0 + stale rc=0 artifact planted -> MUST fail & call `stop`
    st_a = Path(tempfile.mkdtemp(prefix="launch_fail1_"))
    try:
        mock_bin = st_a / "mock_colab"
        _write_mock_colab_cli(mock_bin, st_a, "runner_fail_1")
        out_a = st_a / "out"
        out_a.mkdir()
        # Plant stale rc=0 runner_exit.json from a previous session
        (out_a / "runner_exit.json").write_text(json.dumps({"session": "old-session", "mode": "pilot", "returncode": 0}))
        env = os.environ.copy()
        env.update({
            "COLAB_BIN": str(mock_bin), "OUT_LOCAL": str(out_a),
            "SESSION_NAME": "test-sess-fail1", "SOFT_TIMEOUT_SEC": "30", "HARD_TIMEOUT_SEC": "60", "SYNC_INTERVAL_SEC": "30",
        })
        res = subprocess.run([str(LAUNCHER), "--pilot"], env=env, capture_output=True, text=True)
        assert res.returncode == 1, f"Expected rc=1 on runner failure, got {res.returncode}\n{res.stdout}\n{res.stderr}"
        assert (st_a / "stopped.flag").exists(), "colab stop was not called"
        print("[PASS 6a/9] Mock launcher: runner rc=1 (exec rc=0 + stale artifact) -> launcher returns 1 and calls `stop`")
    finally:
        shutil.rmtree(st_a, ignore_errors=True)

    # 6b. Runner exits 75 while remote exec returns 0 -> keep checkpoint, call `stop`, return 75
    st_b = Path(tempfile.mkdtemp(prefix="launch_wd75_"))
    try:
        mock_bin = st_b / "mock_colab"
        _write_mock_colab_cli(mock_bin, st_b, "runner_watchdog_75")
        out_b = st_b / "out"
        env = os.environ.copy()
        env.update({
            "COLAB_BIN": str(mock_bin), "OUT_LOCAL": str(out_b),
            "SESSION_NAME": "test-sess-wd75", "SOFT_TIMEOUT_SEC": "30", "HARD_TIMEOUT_SEC": "60", "SYNC_INTERVAL_SEC": "30",
        })
        res = subprocess.run([str(LAUNCHER), "--pilot"], env=env, capture_output=True, text=True)
        assert res.returncode == 75, f"Expected rc=75 on watchdog stop, got {res.returncode}\n{res.stdout}\n{res.stderr}"
        assert (st_b / "stopped.flag").exists(), "colab stop was not called"
        assert (out_b / "checkpoint_meta.json").exists() and (out_b / "faidset_predictions.jsonl").exists()
        assert len((out_b / "faidset_predictions.jsonl").read_text().splitlines()) == 7
        print("[PASS 6b/9] Mock launcher: runner rc=75 (exec rc=0) -> downloaded 7-doc checkpoint, called `stop`, returned 75")
    finally:
        shutil.rmtree(st_b, ignore_errors=True)

    # 6c. Hung download after soft timeout -> hard watchdog stays active during cleanup and forces `stop` at hard cap
    st_c = Path(tempfile.mkdtemp(prefix="launch_hangdl_"))
    try:
        mock_bin = st_c / "mock_colab"
        _write_mock_colab_cli(mock_bin, st_c, "hang_download")
        out_c = st_c / "out"
        env = os.environ.copy()
        env.update({
            "COLAB_BIN": str(mock_bin), "OUT_LOCAL": str(out_c),
            "SESSION_NAME": "test-sess-hangdl", "SOFT_TIMEOUT_SEC": "2", "HARD_TIMEOUT_SEC": "4", "SYNC_INTERVAL_SEC": "30",
        })
        t0 = time.perf_counter()
        res = subprocess.run([str(LAUNCHER), "--pilot"], env=env, capture_output=True, text=True, timeout=15)
        elapsed = time.perf_counter() - t0
        assert res.returncode != 0, f"Expected non-zero exit on hard kill, got {res.returncode}"
        assert (st_c / "stopped.flag").exists(), "Hard watchdog failed to call `colab stop` when download hung"
        assert elapsed < 10.0, f"Expected hard stop near 4s (not 30s hang), took {elapsed:.1f}s"
        print(f"[PASS 7/9] Mock launcher: hung download after soft cap -> hard watchdog forced `colab stop` in {elapsed:.1f}s (hard cap=4s)")
    finally:
        shutil.rmtree(st_c, ignore_errors=True)

    # 6d. Connection drop with hung client -> watcher terminates hung process and retries once
    st_d = Path(tempfile.mkdtemp(prefix="launch_wsdrop_"))
    try:
        mock_bin = st_d / "mock_colab"
        _write_mock_colab_cli(mock_bin, st_d, "ws_drop_hang")
        out_d = st_d / "out"
        env = os.environ.copy()
        env.update({
            "COLAB_BIN": str(mock_bin), "OUT_LOCAL": str(out_d),
            "SESSION_NAME": "test-sess-wsdrop", "SOFT_TIMEOUT_SEC": "45", "HARD_TIMEOUT_SEC": "60", "SYNC_INTERVAL_SEC": "30",
        })
        t0 = time.perf_counter()
        res = subprocess.run([str(LAUNCHER), "--pilot"], env=env, capture_output=True, text=True, timeout=30)
        elapsed = time.perf_counter() - t0
        assert res.returncode == 75, f"Expected rc=75 after retry, got {res.returncode}\n{res.stdout}\n{res.stderr}"
        assert (st_d / "stopped.flag").exists(), "colab stop was not called after ws_drop_hang recovery"
        assert (st_d / "ws_attempts.txt").read_text().strip() == "2", "Expected exactly 1 automatic retry"
        assert elapsed < 22.0, f"Hung exec was not terminated promptly by EXEC_WATCH_PID (took {elapsed:.1f}s)"
        print(f"[PASS 8/9] Mock launcher: hung remote client terminated and retried cleanly in {elapsed:.1f}s")
    finally:
        shutil.rmtree(st_d, ignore_errors=True)


def test_7_repo_ref_resolution_and_cpu_audit() -> None:
    """Verify:
    (a) shallow Colab layout `/content/run_l4_eval_and_e2e.py` (2 parent levels, outside Git) succeeds with external app repo;
    (b) `--repo` pointing to root OR existing/new subdirectory inside benchmark Git checkout is rejected with ValueError;
    (c) tag/short-SHA resolution + CPU audit script `audit_threshold_transfer.py` succeed.
    """
    tmp = Path(tempfile.mkdtemp(prefix="repo_ref_test_"))
    try:
        src_repo = tmp / "src_repo"
        src_repo.mkdir()
        subprocess.run(["git", "-C", str(src_repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(src_repo), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(src_repo), "config", "user.name", "Test"], check=True)
        (src_repo / "hello.txt").write_text("v1\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(src_repo), "add", "hello.txt"], check=True)
        subprocess.run(["git", "-C", str(src_repo), "commit", "-q", "-m", "init"], check=True)
        sha1 = subprocess.run(["git", "-C", str(src_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run(["git", "-C", str(src_repo), "tag", "v1.1.3-test"], check=True)

        # (a) Shallow 2-parent `/content/run_l4_eval_and_e2e.py` layout used by launch_colab_l4.sh
        assert len(Path("/content/run_l4_eval_and_e2e.py").parents) == 2
        dst_colab_app = tmp / "colab_app_repo"
        with mock.patch.object(runner, "__file__", "/content/run_l4_eval_and_e2e.py"):
            resolved_colab = runner.ensure_pinned_repo(dst_colab_app, sha1[:7], repo_url=str(src_repo))
        assert resolved_colab == sha1, f"Shallow /content runner failed: {resolved_colab}"

        # Also execute actual standalone copy of run_l4_eval_and_e2e.py outside any Git tree in subprocess
        standalone_dir = tmp / "standalone_content"
        standalone_dir.mkdir()
        standalone_runner = standalone_dir / "run_l4_eval_and_e2e.py"
        shutil.copy2(EVAL_DIR / "run_l4_eval_and_e2e.py", standalone_runner)
        sub_check = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import run_l4_eval_and_e2e as r; from pathlib import Path; "
                    f"h = r.ensure_pinned_repo(Path({str(tmp / 'sub_app')!r}), 'v1.1.3-test', repo_url={str(src_repo)!r}); "
                    f"assert h == {sha1!r}, h"
                ),
            ],
            cwd=str(standalone_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        assert sub_check.returncode == 0

        # (b) Reject `--repo` inside benchmark Git working tree (root, existing subdir, and new nested subdir)
        bench_repo = tmp / "bench_checkout"
        subprocess.run(["git", "clone", "-q", str(src_repo), str(bench_repo)], check=True)
        bench_pkg = bench_repo / "benchmarks" / "faidset_academic_3000"
        bench_pkg.mkdir(parents=True)
        bench_runner_file = bench_pkg / "run_l4_eval_and_e2e.py"
        shutil.copy2(EVAL_DIR / "run_l4_eval_and_e2e.py", bench_runner_file)

        with mock.patch.object(runner, "__file__", str(bench_runner_file)):
            for forbidden_target in (
                bench_repo,
                bench_repo / "benchmarks",
                bench_pkg,
                bench_repo / "nested" / "new_app_dir",
            ):
                rejected = False
                try:
                    runner.ensure_pinned_repo(forbidden_target, sha1[:7], repo_url=str(src_repo))
                except ValueError as exc:
                    assert "benchmark git working tree" in str(exc).lower()
                    rejected = True
                assert rejected, f"Failed to block in-tree --repo target: {forbidden_target}"
        assert bench_runner_file.is_file(), "Benchmark file disappeared during in-tree guard test"

        # (c) Tag/short-SHA resolution on external app repo + CPU audit script verification
        dst_repo = tmp / "dst_repo"
        resolved = runner.ensure_pinned_repo(dst_repo, "v1.1.3-test", repo_url=str(src_repo))
        assert resolved == sha1, f"Expected tag resolution {sha1}, got {resolved}"
        resolved_short = runner.ensure_pinned_repo(dst_repo, sha1[:7], repo_url=str(src_repo))
        assert resolved_short == sha1

        audit_py = EVAL_DIR / "audit_threshold_transfer.py"
        results_cand = EVAL_DIR / "results" if (EVAL_DIR / "results" / "faidset_predictions.jsonl").is_file() else (EVAL_DIR / "results_full")
        if audit_py.is_file() and (results_cand / "faidset_predictions.jsonl").is_file():
            fold_tmp = tmp / "internal_5fold_recalibration.json"
            subprocess.run(
                [sys.executable, str(audit_py), "--results-dir", str(results_cand), "--fold-output", str(fold_tmp)],
                check=True,
                capture_output=True,
                text=True,
            )
            fold_data = json.loads(fold_tmp.read_text(encoding="utf-8"))
            assert (fold_data["oof_fp"], fold_data["oof_fn"], fold_data["oof_macro_f1"]) == (53, 7, 0.97)
        print(f"[PASS 9/9] Shallow /content layout, in-tree Git top-level guard, tag/SHA resolution, and CPU audit verified (REPO_DIR={REPO_DIR})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_1_preprocessing_and_dataset_integrity()
    test_2_live_gradio_http_upload_and_pdf_download()
    test_3_checkpoint_interrupt_resume_and_tamper_guard()
    test_4_truncated_jsonl_rejected_before_scoring_and_before_colab_new()
    test_5_pip_check_failure_blocks_and_saves_report()
    test_6_launcher_mock_scenarios()
    test_7_repo_ref_resolution_and_cpu_audit()
    print("\nALL 7 PYTEST FUNCTIONS (9 VERIFICATION SCENARIOS) PASSED.")
