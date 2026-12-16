#!/usr/bin/env bash
# Safe Colab CLI launcher for NVIDIA L4 with:
# - Pre-GPU dataset integrity validation (before allocating any billable VM)
# - Isolated venv interpreter (/content/vietaidetector_venv) used for install, pip check,
#   pytest, live Gradio upload E2E, and FAIDSet scoring
# - Periodic atomic out-of-VM checkpoint sync
# - 2-stage CU watchdog: soft download-before-stop + hard watchdog kept ALIVE during cleanup
#   until `colab stop` succeeds
# - Session-scoped runner_exit.json & artifact verification (strict separation of exit 0 vs 75 vs error)
#
# Usage:
#   ./launch_colab_l4.sh --pilot [--resume]
#   ./launch_colab_l4.sh --full  [--resume]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB_BIN="${COLAB_BIN:-$(command -v colab 2>/dev/null || echo "${HOME}/.local/bin/colab")}"
SSH_KEY="${SSH_KEY:-${HOME}/.ssh/colab_ed25519}"
PINNED_COMMIT="${PINNED_COMMIT:-c2eb48b}"
SYNC_DRIVE="${SYNC_DRIVE:-1}"
DRIVE_BASE_DIR="${DRIVE_BASE_DIR:-/content/drive/MyDrive/VietAIDetector_FAIDSet_Eval}"

MODE=""
RESUME_FLAG=""
for arg in "$@"; do
  case "${arg}" in
    --pilot) MODE="pilot" ;;
    --full)  MODE="full" ;;
    --resume) RESUME_FLAG="--resume" ;;
    *)
      echo "Usage: $0 [--pilot | --full] [--resume]" >&2
      exit 2
      ;;
  esac
done
if [[ -z "${MODE}" ]]; then
  MODE="pilot"
fi

SESSION_NAME="${REUSE_SESSION:-${SESSION_NAME:-vietaidetector-l4-${MODE}-$(date +%H%M%S)-$$}}"
DRIVE_SYNC_DIR="${DRIVE_BASE_DIR}/${MODE}/${SESSION_NAME}"
DATASET_DIR="${DATASET_DIR:-${SCRIPT_DIR}/dataset}"
REMOTE_SCRIPT="${SCRIPT_DIR}/run_l4_eval_and_e2e.py"
CONSTRAINTS_FILE="${SCRIPT_DIR}/constraints_l4_cu128.txt"

if [[ "${MODE}" == "pilot" ]]; then
  MAX_WALL_SEC="${MAX_WALL_SEC:-720}"
  SOFT_TIMEOUT_SEC="${SOFT_TIMEOUT_SEC:-780}"
  HARD_TIMEOUT_SEC="${HARD_TIMEOUT_SEC:-900}"
  SYNC_INTERVAL_SEC="${SYNC_INTERVAL_SEC:-45}"
  OUT_LOCAL="${OUT_LOCAL:-${SCRIPT_DIR}/results_pilot}"
else
  MAX_WALL_SEC="${MAX_WALL_SEC:-1560}"
  SOFT_TIMEOUT_SEC="${SOFT_TIMEOUT_SEC:-1680}"
  HARD_TIMEOUT_SEC="${HARD_TIMEOUT_SEC:-1860}"
  SYNC_INTERVAL_SEC="${SYNC_INTERVAL_SEC:-90}"
  OUT_LOCAL="${OUT_LOCAL:-${SCRIPT_DIR}/results_full}"
fi

# ── Step 0: Validate frozen dataset on CPU before allocating any GPU VM ──
echo "=== Pre-GPU dataset validation (CPU) ==="
python3 "${REMOTE_SCRIPT}" --validate-dataset-only --dataset-dir "${DATASET_DIR}" --mode "${MODE}"

if [[ ! -f "${CONSTRAINTS_FILE}" ]]; then
  echo "ERROR: Missing constraints file: ${CONSTRAINTS_FILE}" >&2
  exit 1
fi

mkdir -p "${OUT_LOCAL}"

# Clear stale session files so previous runs can NEVER masquerade as evidence for this session
rm -f "${OUT_LOCAL}/runner_exit.json" "${OUT_LOCAL}/run_status.json" "${OUT_LOCAL}/l4_eval_output.zip"
if [[ -z "${RESUME_FLAG}" ]]; then
  rm -f "${OUT_LOCAL}/checkpoint_meta.json" \
        "${OUT_LOCAL}/faidset_predictions.jsonl" \
        "${OUT_LOCAL}/faidset_metrics.json" \
        "${OUT_LOCAL}/install_verification.json" \
        "${OUT_LOCAL}/environment.json" \
        "${OUT_LOCAL}/e2e_workflow_summary.json"
  rm -rf "${OUT_LOCAL}/e2e_artifacts"
fi

SYNC_PID=""
SOFT_WD_PID=""
HARD_WD_PID=""
EXEC_WATCH_PID=""
VM_ALLOCATED=0
EXEC_PID=""
CLEANUP_DONE=0
SOFT_TIMED_OUT=0

sync_checkpoints_once() {
  for fname in runner_exit.json checkpoint_meta.json run_status.json faidset_predictions.jsonl install_verification.json environment.json e2e_workflow_summary.json faidset_metrics.json runner_live.log; do
    if "${COLAB_BIN}" download -s "${SESSION_NAME}" "/content/l4_eval_output/${fname}" "${OUT_LOCAL}/${fname}.part" >/dev/null 2>&1; then
      mv -f "${OUT_LOCAL}/${fname}.part" "${OUT_LOCAL}/${fname}"
    else
      rm -f "${OUT_LOCAL}/${fname}.part"
    fi
  done
}

download_full_archive_best_effort() {
  echo "[SYNC] Downloading /content/l4_eval_output archive before releasing VM..."
  # First try direct download of archive created inside main cell's finally block (avoids extra WebSocket exec)
  if "${COLAB_BIN}" download -s "${SESSION_NAME}" /content/l4_eval_output.zip "${OUT_LOCAL}/l4_eval_output.zip.part" >/dev/null 2>&1; then
    mv -f "${OUT_LOCAL}/l4_eval_output.zip.part" "${OUT_LOCAL}/l4_eval_output.zip"
    unzip -o -q "${OUT_LOCAL}/l4_eval_output.zip" -d "${OUT_LOCAL}" || true
    echo "[SYNC] Downloaded full output archive to ${OUT_LOCAL}"
    return
  fi
  rm -f "${OUT_LOCAL}/l4_eval_output.zip.part"
  # Fallback (e.g., if soft timeout interrupted main runner before finally block): package via ssh
  "${COLAB_BIN}" ssh -i "${SSH_KEY}" -s "${SESSION_NAME}" -- "python3 -c 'import os, shutil; os.path.isdir(\"/content/l4_eval_output\") and shutil.make_archive(\"/content/l4_eval_output\", \"zip\", \"/content/l4_eval_output\")'" || true
  if "${COLAB_BIN}" download -s "${SESSION_NAME}" /content/l4_eval_output.zip "${OUT_LOCAL}/l4_eval_output.zip.part" >/dev/null 2>&1; then
    mv -f "${OUT_LOCAL}/l4_eval_output.zip.part" "${OUT_LOCAL}/l4_eval_output.zip"
    unzip -o -q "${OUT_LOCAL}/l4_eval_output.zip" -d "${OUT_LOCAL}" || true
    echo "[SYNC] Downloaded full output archive to ${OUT_LOCAL}"
  else
    rm -f "${OUT_LOCAL}/l4_eval_output.zip.part"
    sync_checkpoints_once
  fi
}

stop_bg_tree() {
  local p="${1:-}"
  if [[ -n "${p}" ]]; then
    pkill -TERM -P "${p}" 2>/dev/null || true
    kill -TERM "${p}" 2>/dev/null || true
  fi
}

release_vm_and_download() {
  if [[ "${CLEANUP_DONE}" -eq 1 ]]; then
    return
  fi
  CLEANUP_DONE=1
  set +e
  # Stop periodic sync, exec watcher, and soft watchdog only; keep HARD_WD_PID active throughout download and colab stop
  stop_bg_tree "${SYNC_PID}"
  stop_bg_tree "${EXEC_WATCH_PID}"
  stop_bg_tree "${SOFT_WD_PID}"
  SYNC_PID=""
  EXEC_WATCH_PID=""
  SOFT_WD_PID=""

  if [[ "${VM_ALLOCATED}" -eq 1 ]]; then
    sync_checkpoints_once
    download_full_archive_best_effort
    echo "[WATCHDOG] Releasing Colab L4 session '${SESSION_NAME}' to stop CU billing..."
    if "${COLAB_BIN}" stop -s "${SESSION_NAME}"; then
      VM_ALLOCATED=0
      # ONLY now that colab stop succeeded is it safe to cancel the hard watchdog
      stop_bg_tree "${HARD_WD_PID}"
      HARD_WD_PID=""
    else
      echo "[WATCHDOG] WARNING: colab stop returned non-zero; keeping HARD_WD_PID active." >&2
    fi
    echo "[WATCHDOG] Compute unit balance AFTER run:"
    "${COLAB_BIN}" usage || true
  else
    stop_bg_tree "${HARD_WD_PID}"
    HARD_WD_PID=""
  fi
}

on_soft_timeout() {
  SOFT_TIMED_OUT=1
  echo ""
  echo "[WATCHDOG-SOFT] Soft cap (${SOFT_TIMEOUT_SEC}s) reached. Interrupting exec to save checkpoints BEFORE stopping VM..." >&2
  if [[ -n "${EXEC_PID}" ]]; then
    kill -TERM "${EXEC_PID}" 2>/dev/null || true
  fi
}
trap on_soft_timeout USR1

cleanup_trap() {
  local rc=$?
  trap - EXIT INT TERM USR1
  release_vm_and_download
  exit "${rc}"
}
trap cleanup_trap EXIT INT TERM

echo "=== Compute unit balance BEFORE run ==="
"${COLAB_BIN}" usage || true

if [[ -n "${REUSE_SESSION:-}" ]]; then
  echo "=== Reusing live NVIDIA L4 session: ${SESSION_NAME} (soft=${SOFT_TIMEOUT_SEC}s, hard=${HARD_TIMEOUT_SEC}s) ==="
  "${COLAB_BIN}" restart-kernel -s "${SESSION_NAME}" || true
else
  echo "=== Allocating NVIDIA L4 session: ${SESSION_NAME} (soft=${SOFT_TIMEOUT_SEC}s, hard=${HARD_TIMEOUT_SEC}s) ==="
  "${COLAB_BIN}" new --gpu L4 -s "${SESSION_NAME}"
fi
VM_ALLOCATED=1

# Stage 1 (Soft): interrupt remote exec so cleanup can download checkpoints while VM is still alive
(
  sleep "${SOFT_TIMEOUT_SEC}" </dev/null >/dev/null 2>&1
  kill -USR1 $$ 2>/dev/null || true
) </dev/null >/dev/null 2>&1 &
SOFT_WD_PID=$!

# Stage 2 (Hard): remains active during cleanup/download until `colab stop` succeeds
(
  sleep "${HARD_TIMEOUT_SEC}" </dev/null >/dev/null 2>&1
  echo "[WATCHDOG-HARD] HARD CAP (${HARD_TIMEOUT_SEC}s) EXCEEDED! Force-stopping '${SESSION_NAME}'." >&2
  "${COLAB_BIN}" stop -s "${SESSION_NAME}" </dev/null >/dev/null 2>&1 || true
  # Terminate any hung download/exec children of the launcher, then force-exit launcher
  for child in $(pgrep -P $$ 2>/dev/null || true); do
    if [[ "${child}" != "${BASHPID:-}" ]]; then
      pkill -KILL -P "${child}" 2>/dev/null || true
      kill -KILL "${child}" 2>/dev/null || true
    fi
  done
  kill -KILL $$ 2>/dev/null || true
) </dev/null &
HARD_WD_PID=$!

if [[ "${SYNC_DRIVE}" == "1" ]]; then
  echo "=== Mounting Google Drive at /content/drive (sync target: ${DRIVE_SYNC_DIR}) ==="
  "${COLAB_BIN}" drivemount -s "${SESSION_NAME}" /content/drive || true
  if "${COLAB_BIN}" ssh -i "${SSH_KEY}" -s "${SESSION_NAME}" -- "test -d /content/drive/MyDrive" >/dev/null 2>&1; then
    echo "[DRIVE] VERIFIED: /content/drive/MyDrive is mounted and ready for sync."
  else
    echo "[DRIVE] WARNING: /content/drive/MyDrive is NOT mounted; continuing with local periodic sync only." >&2
  fi
fi

echo "=== Packaging & uploading single payload.zip to /content ==="
PAYLOAD_ZIP="${OUT_LOCAL}/payload_upload.zip"
rm -f "${PAYLOAD_ZIP}"
python3 - "${DATASET_DIR}" "${CONSTRAINTS_FILE}" "${REMOTE_SCRIPT}" "${PAYLOAD_ZIP}" "${OUT_LOCAL}" "${RESUME_FLAG}" "${SESSION_NAME}" "${MODE}" "${PINNED_COMMIT}" "${MAX_WALL_SEC}" "${DRIVE_SYNC_DIR}" <<'PY'
import sys, zipfile
from pathlib import Path

(
    ds_dir, constraints, runner_py, out_zip, out_local, resume_flag,
    session_name, mode, pinned_commit, max_wall_sec, drive_sync_dir
) = (
    Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]),
    sys.argv[6], sys.argv[7], sys.argv[8], sys.argv[9], sys.argv[10], sys.argv[11]
)

bootstrap_code = f'''import json, os, queue, shlex, shutil, subprocess, sys, threading, time
from pathlib import Path

SESSION_NAME = {session_name!r}
MODE = {mode!r}
PINNED_COMMIT = {pinned_commit!r}
MAX_WALL_SEC = {max_wall_sec!r}
RESUME_FLAG = {resume_flag!r}
DRIVE_SYNC_DIR = {drive_sync_dir!r}

out_dir = Path("/content/l4_eval_output")
out_dir.mkdir(parents=True, exist_ok=True)
exit_file = out_dir / "runner_exit.json"
live_log = out_dir / "runner_live.log"
venv_dir = Path("/content/vietaidetector_venv")
venv_py = venv_dir / "bin" / "python"

def run_streaming(cmd, label):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    print(f"[REMOTE] Starting {{label}}: {{' '.join(cmd)}}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
    )
    q = queue.Queue()
    def _reader():
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                q.put(line)
        finally:
            q.put(None)
    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    with live_log.open("a", encoding="utf-8") as lf:
        lf.write(f"=== {{label}}: {{' '.join(cmd)}} ===\\n")
        lf.flush()
        while True:
            try:
                item = q.get(timeout=25.0)
            except queue.Empty:
                elapsed = int(time.monotonic() - t0)
                hb = f"[HEARTBEAT] {{label}} running ({{elapsed}}s elapsed)...\\n"
                print(hb, end="", flush=True)
                lf.write(hb)
                lf.flush()
                if proc.poll() is not None and not t.is_alive():
                    break
                continue
            if item is None:
                break
            print(item, end="", flush=True)
            lf.write(item)
            lf.flush()
    t.join(timeout=5.0)
    return int(proc.wait())

rc = 1
err_msg = ""
try:
    if not venv_py.exists():
        created = False
        # Prefer Python 3.12 isolated venv (matches manuscript Python 3.12.11 + prebuilt wheels for numpy 1.26.4 & tokenizers 0.15.2)
        creators = [
            ["uv", "venv", "--seed", "--python", "3.12", str(venv_dir)],
            ["/usr/bin/python3.12", "-m", "venv", str(venv_dir)],
            ["python3.12", "-m", "venv", str(venv_dir)],
            [sys.executable, "-m", "venv", str(venv_dir)],
        ]
        for creator in creators:
            exe = creator[0]
            if exe != sys.executable and not Path(exe).exists() and shutil.which(exe) is None:
                continue
            r_rc = run_streaming(creator, "create_venv_py312")
            if r_rc == 0 and venv_py.exists():
                created = True
                break
        if not created:
            raise RuntimeError("Failed to create isolated Python 3.12 virtual environment at /content/vietaidetector_venv")

    run_streaming([str(venv_py), "--version"], "check_venv_python")
    cmd = [
        str(venv_py), "-u", "/content/run_l4_eval_and_e2e.py",
        "--repo-commit", PINNED_COMMIT,
        "--constraints", "/content/constraints_l4_cu128.txt",
        "--dataset-dir", "/content/dataset",
        "--output", "/content/l4_eval_output",
        "--drive-sync-dir", DRIVE_SYNC_DIR,
        "--mode", MODE,
        "--max-wall-seconds", str(MAX_WALL_SEC),
    ] + shlex.split(RESUME_FLAG)
    rc = run_streaming(cmd, "run_l4_eval_and_e2e")
except Exception as exc:
    err_msg = str(exc)
    rc = 1
    raise
finally:
    exit_file.write_text(
        json.dumps(
            {{
                "session": SESSION_NAME,
                "mode": MODE,
                "returncode": rc,
                "python_executable": str(venv_py),
                "error": err_msg,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }},
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )
    try:
        shutil.make_archive("/content/l4_eval_output", "zip", "/content/l4_eval_output")
        print("[REMOTE] Archived /content/l4_eval_output.zip", flush=True)
    except Exception as zip_exc:
        print(f"[REMOTE] Warning: failed to archive output: {{zip_exc}}", flush=True)
    if Path("/content/drive/MyDrive").is_dir():
        try:
            d_dir = Path(DRIVE_SYNC_DIR)
            d_dir.mkdir(parents=True, exist_ok=True)
            for src in sorted(out_dir.rglob("*")):
                if src.is_file():
                    dst = d_dir / src.relative_to(out_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".tmp")
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
            zip_src = Path("/content/l4_eval_output.zip")
            if zip_src.exists():
                for z_dst in (d_dir / "l4_eval_output.zip", d_dir.parent / "latest_l4_eval_output.zip"):
                    tmp = z_dst.with_name(z_dst.name + ".tmp")
                    shutil.copy2(zip_src, tmp)
                    os.replace(tmp, z_dst)
            (d_dir.parent / "latest_session.txt").write_text(SESSION_NAME + "\\n", encoding="utf-8")
            print(f"[REMOTE] Synced final outputs & archive to Google Drive: {{d_dir}}", flush=True)
        except Exception as drv_exc:
            print(f"[REMOTE] Warning: final Google Drive sync error: {{drv_exc}}", flush=True)
sys.exit(rc)
'''

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in ("faidset_vi_3000.jsonl", "manifest.csv", "protocol.json", "pilot_30_ids.json", "length_balanced_ids.json"):
        zf.write(ds_dir / fn, f"dataset/{fn}")
    zf.write(constraints, "constraints_l4_cu128.txt")
    zf.write(runner_py, "run_l4_eval_and_e2e.py")
    zf.writestr("remote_bootstrap.py", bootstrap_code)
    if resume_flag and (out_local / "checkpoint_meta.json").exists() and (out_local / "faidset_predictions.jsonl").exists():
        zf.write(out_local / "checkpoint_meta.json", "l4_eval_output/checkpoint_meta.json")
        zf.write(out_local / "faidset_predictions.jsonl", "l4_eval_output/faidset_predictions.jsonl")
PY
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${PAYLOAD_ZIP}" /content/payload_upload.zip
rm -f "${PAYLOAD_ZIP}"

# Periodic background checkpoint sync out of VM while run executes
(
  while true; do
    sleep "${SYNC_INTERVAL_SEC}" </dev/null >/dev/null 2>&1
    sync_checkpoints_once
  done
) </dev/null >/dev/null 2>&1 &
SYNC_PID=$!

echo "=== Executing via colab ssh inside isolated Python 3.12 venv [mode=${MODE}, commit=${PINNED_COMMIT}] ==="
EXEC_LOG="${OUT_LOCAL}/exec.log"
SILENCE_CAP_SEC="${SILENCE_CAP_SEC:-240}"

run_remote_exec_once() {
  : > "${EXEC_LOG}"
  set +e
  "${COLAB_BIN}" ssh -i "${SSH_KEY}" -s "${SESSION_NAME}" -- "python3 -u -c 'import zipfile; zipfile.ZipFile(\"/content/payload_upload.zip\").extractall(\"/content\")' && python3 -u /content/remote_bootstrap.py" >"${EXEC_LOG}" 2>&1 &
  EXEC_PID=$!

  # Local exec-health watcher: detects hung SSH/CLI after connection drop or >SILENCE_CAP_SEC silence
  (
    last_size=-1
    last_change=$(date +%s)
    while kill -0 "${EXEC_PID}" 2>/dev/null; do
      sleep 5 </dev/null >/dev/null 2>&1
      cur_size=$(wc -c < "${EXEC_LOG}" 2>/dev/null || echo 0)
      now=$(date +%s)
      if [[ "${cur_size}" -ne "${last_size}" ]]; then
        last_size="${cur_size}"
        last_change="${now}"
      fi
      idle=$((now - last_change))
      if grep -qE "RuntimeError: Connection was lost\.|RuntimeError: Kernel .* before the code finished\." "${EXEC_LOG}" 2>/dev/null && [[ "${idle}" -ge 5 ]]; then
        echo "[WATCHDOG-EXEC] Detected hung colab-cli after connection error; killing EXEC_PID=${EXEC_PID}." >&2
        pkill -KILL -P "${EXEC_PID}" 2>/dev/null || true
        kill -KILL "${EXEC_PID}" 2>/dev/null || true
        break
      fi
      if [[ "${idle}" -ge "${SILENCE_CAP_SEC}" ]]; then
        echo "[WATCHDOG-EXEC] No output from remote ssh for ${idle}s (>= ${SILENCE_CAP_SEC}s); killing EXEC_PID=${EXEC_PID}." >&2
        pkill -KILL -P "${EXEC_PID}" 2>/dev/null || true
        kill -KILL "${EXEC_PID}" 2>/dev/null || true
        break
      fi
    done
  ) </dev/null &
  EXEC_WATCH_PID=$!

  wait "${EXEC_PID}"
  local rc=$?
  stop_bg_tree "${EXEC_WATCH_PID}"
  EXEC_WATCH_PID=""
  EXEC_PID=""
  cat "${EXEC_LOG}" || true
  return "${rc}"
}

set +e
run_remote_exec_once
if [[ "${SOFT_TIMED_OUT}" -eq 0 ]] && grep -q "RuntimeError: Connection was lost\." "${EXEC_LOG}" 2>/dev/null && ! grep -q "Validated frozen dataset" "${EXEC_LOG}" 2>/dev/null; then
  echo "[RETRY] Transient WebSocket drop on initial kernel connect; retrying once after 3s..." >&2
  sleep 3
  run_remote_exec_once
fi
set -e

# Download final outputs and release VM cleanly (keeping HARD_WD_PID alive until colab stop finishes)
release_vm_and_download
trap - EXIT INT TERM USR1

# ── Final strict verification from downloaded session-scoped files ──
set +e
python3 - "${OUT_LOCAL}" "${SESSION_NAME}" "${MODE}" "${SOFT_TIMED_OUT}" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
expected_session = sys.argv[2]
mode = sys.argv[3]
soft_timed_out = sys.argv[4] == "1"
expected_n = 30 if mode == "pilot" else 3000

def check_resumable_checkpoint() -> bool:
    meta_p = out_dir / "checkpoint_meta.json"
    pred_p = out_dir / "faidset_predictions.jsonl"
    status_p = out_dir / "run_status.json"
    if not (meta_p.exists() and pred_p.exists() and status_p.exists()):
        return False
    status = json.loads(status_p.read_text(encoding="utf-8"))
    lines = [l for l in pred_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return (status.get("complete") is False) and (len(lines) >= 1)

exit_p = out_dir / "runner_exit.json"
if not exit_p.exists():
    if soft_timed_out and check_resumable_checkpoint():
        print("[VERIFY] Soft timeout interrupted exec before runner_exit.json, but verified resumable checkpoint exists (exit 75).", flush=True)
        sys.exit(75)
    print("FAIL: Missing session runner_exit.json — remote runner did not report exit status.", file=sys.stderr)
    sys.exit(1)

exit_info = json.loads(exit_p.read_text(encoding="utf-8"))
if exit_info.get("session") != expected_session or exit_info.get("mode") != mode:
    print(
        f"FAIL: Stale or mismatched runner_exit.json (expected session={expected_session}, mode={mode}; "
        f"got session={exit_info.get('session')}, mode={exit_info.get('mode')}).",
        file=sys.stderr,
    )
    sys.exit(1)

rc = int(exit_info.get("returncode", 1))
if rc == 75:
    if check_resumable_checkpoint():
        print("[VERIFY] Runner stopped cleanly by watchdog (rc=75) with verified resumable checkpoint.", flush=True)
        sys.exit(75)
    print("FAIL: Runner reported rc=75 but resumable checkpoint files are missing or empty.", file=sys.stderr)
    sys.exit(1)

if rc != 0:
    print(f"FAIL: Remote runner exited with non-zero code {rc}: {exit_info.get('error', '')}", file=sys.stderr)
    sys.exit(rc)

# rc == 0: verify complete status & all required artifacts for this session
req_files = [
    out_dir / "run_status.json",
    out_dir / "install_verification.json",
    out_dir / "environment.json",
    out_dir / "e2e_workflow_summary.json",
    out_dir / "faidset_metrics.json",
    out_dir / "checkpoint_meta.json",
    out_dir / "faidset_predictions.jsonl",
    out_dir / "e2e_artifacts" / "gradio_live_report_scanned_page1.pdf",
]
missing = [str(p.relative_to(out_dir)) for p in req_files if not p.exists() or p.stat().st_size == 0]
if missing:
    print(f"FAIL: Runner returned 0 but required artifacts are missing/empty: {missing}", file=sys.stderr)
    sys.exit(1)

status = json.loads((out_dir / "run_status.json").read_text(encoding="utf-8"))
inst = json.loads((out_dir / "install_verification.json").read_text(encoding="utf-8"))
metrics = json.loads((out_dir / "faidset_metrics.json").read_text(encoding="utf-8"))
pdf_head = (out_dir / "e2e_artifacts" / "gradio_live_report_scanned_page1.pdf").read_bytes()[:4]
pred_lines = [l for l in (out_dir / "faidset_predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

problems = []
if status.get("complete") is not True or status.get("scored_count") != expected_n:
    problems.append(f"run_status incomplete: {status}")
if metrics.get("complete") is not True or metrics.get("scored_count") != expected_n:
    problems.append(f"faidset_metrics incomplete: complete={metrics.get('complete')}, scored={metrics.get('scored_count')}")
if len(pred_lines) != expected_n:
    problems.append(f"predictions line count {len(pred_lines)} != {expected_n}")
if inst.get("verified") is not True or inst.get("pip_check", {}).get("returncode") != 0 or inst.get("pytest", {}).get("returncode") != 0:
    problems.append(f"install_verification not certified: {inst.get('verified')}")
if pdf_head != b"%PDF":
    problems.append("gradio_live_report_scanned_page1.pdf does not have valid %PDF header")

if problems:
    print("FAIL: Post-run verification failed:\n  - " + "\n  - ".join(problems), file=sys.stderr)
    sys.exit(1)

print(f"[VERIFY] PASS: Session {expected_session} ({mode}) completed with {expected_n}/{expected_n} scored docs and all required artifacts verified.", flush=True)
sys.exit(0)
PY
FINAL_RC=$?
set -e
exit "${FINAL_RC}"
