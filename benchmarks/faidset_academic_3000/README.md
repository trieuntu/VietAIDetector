# FAIDSet Vietnamese Academic Cross-Domain & Single-L4 E2E Benchmark

This benchmark package reproduces Section 3.7 and Appendix E of the revised *SoftwareX* manuscript:
1. Clean-room installation in an isolated Python 3.12 virtual environment (`pip check` and `pytest`) on a single 24 GB NVIDIA L4 GPU (`PyTorch 2.8.0+cu128`, `Transformers 4.39.3`, `CUDA 12.8`, `bfloat16`) using the application revision evaluated on L4 (`c2eb48b`).
2. Live Gradio HTTP file-upload verification on a scanned Vietnamese PDF (`example_scanned_page1.pdf`) through `Vintern-1B-v2` OCR, `PhoGPT-4B` / `PhoGPT-4B-Chat` scoring, and downloadable PDF report export, plus programmatic extraction and reporting on TXT, DOCX, and two-page native PDF inputs.
3. Cross-domain evaluation and fixed-threshold transferability analysis on 3,000 stratified Vietnamese academic excerpts from the public MIT-licensed test split of `ngocminhta/FAIDSet` (Ta et al., EACL 2026, `doi:10.18653/v1/2026.eacl-long.151`).

## Contents

- `constraints_l4_cu128.txt`: Pinned package constraints tested on a single NVIDIA L4 GPU.
- `build_faidset_vi_3000.py`: Deterministic builder applying NFC case-folded Vietnamese diacritic filtering (`ratio > 0.04`), exact three-step `TextNormalizer.preprocess()` parity, deduplication, `>= 64` PhoGPT BPE token filtering, and seed-`20261209` stratified sampling (`1,000` human-written, `1,000` AI-generated, `1,000` human-LLM collaborative).
- `run_l4_eval_and_e2e.py`: End-to-end installer, live Gradio + multi-format E2E verifier, resumable hash-bound scorer, and vectorized 2,000-resample row-level bootstrap analyzer. Defaults to reading `./dataset` and checking out the pinned L4 application commit (`c2eb48b`) into an isolated `--repo` directory (`/tmp/VietAIDetector_app_c2eb48b`).
- `audit_threshold_transfer.py`: CPU-only audit script (`Python`, `NumPy`, `scikit-learn`; zero GPU required) verifying all five dataset SHA-256 checksums, recomputing point estimates for pooled and length-balanced binary metrics, generator-stratified AUROCs, collaborative majority-vote flag counts, and historical VietBinoculars 2025 threshold comparisons, and writing the deterministic five-fold stratified row-level internal recalibration artifact (`results/internal_5fold_recalibration.json`). The 2,000-resample bootstrap confidence intervals and Table 12(b) score quantiles from the full run are archived in `results/faidset_metrics.json`.
- `launch_colab_l4.sh`: Guarded headless Colab L4 SSH launcher with pre-GPU dataset checksum verification, periodic checkpoint sync, and two-stage compute-unit watchdogs.
- `test_local_cpu_suite.py`: Seven-test local CPU verification suite covering nine verification scenarios (`0` GPU required).
- `dataset/`: Frozen 3,000-excerpt JSONL, `manifest.csv`, `protocol.json`, `pilot_30_ids.json`, `length_balanced_ids.json` (`409` human-written and `409` AI-generated defined before scoring with equal counts across twelve 25-token bins from `100` to `399` tokens), and manual Vietnamese-filter audit records (`0/50` false keeps). To preserve the pre-scoring SHA-256 checksum recorded in `protocol.json` and `checkpoint_meta.json`, `length_balanced_ids.json` is kept unmodified; the phrase `"independent samples"` in its frozen description string denotes separate unpaired sampling of the two classes within each length bin rather than source-document independence, as public FAIDSet files omit `source_document_id`.
- `results/`: Archived artifacts from the unified single-L4 full run (`checkpoint_meta.json` binding predictions to commit `c2eb48b`, core code hashes, dataset checksums, and thresholds; `run_status.json` recording `3,000/3,000` unique IDs with `0` missing; `install_verification.json`, `environment.json`, `requirements-lock.txt`, `e2e_workflow_summary.json`, `e2e_artifacts/` containing generated PDF/JSON verification reports and `sample_academic.txt`—the two sliced input PDFs `example_scanned_page1.pdf` and `example_thesis_native_pages1_2.pdf` are regenerated dynamically from `examples/` by `run_l4_eval_and_e2e.py`, `faidset_predictions.jsonl`, `faidset_metrics.json`, and `internal_5fold_recalibration.json`). Checksums for the archived dataset and result files are listed in `SHA256SUMS`.

## Quick CPU Verification (No GPU Required)

```bash
python benchmarks/faidset_academic_3000/run_l4_eval_and_e2e.py --validate-dataset-only
python benchmarks/faidset_academic_3000/audit_threshold_transfer.py
```

## Full Single-L4 GPU Reproduction

```bash
python benchmarks/faidset_academic_3000/run_l4_eval_and_e2e.py \
  --mode full --repo /tmp/VietAIDetector_app_c2eb48b --repo-commit c2eb48b
```
