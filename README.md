# VietAIDetector

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2608.25478-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.25478)
[![Platform](https://img.shields.io/badge/Platform-Kaggle%20T4%C3%972-f9ab00?logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![Version](https://img.shields.io/badge/Version-1.2.1-6366f1)](docs/DEVELOPER_MANUAL.md)

**Vietnamese AI-generated text detection software** — a zero-shot, end-to-end system based on the *VietBinoculars* algorithm with the PhoGPT-4B model pair.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Detection Algorithm](#detection-algorithm)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Web UI](#web-ui)
  - [Programmatic API](#programmatic-api)
- [Deployment on Kaggle T4×2](#deployment-on-kaggle-t42)
- [Verification on one NVIDIA L4](#verification-on-one-nvidia-l4)
- [Model Architecture](#model-architecture)
- [Detection Thresholds](#detection-thresholds)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Testing](#testing)
- [Citation](#citation)
- [Authors & Contact](#authors--contact)
- [License](#license)

---

## Overview

VietAIDetector is an open-source tool for detecting AI-generated Vietnamese text using a **zero-shot** scoring approach — no labeled training data or model fine-tuning is required. The system implements the *VietBinoculars* algorithm, which computes the ratio of log perplexity to log cross-perplexity between two PhoGPT-4B language models: a base model (observer) and a chat-tuned model (performer). A lower score favors an AI-generated prediction.

The software accepts direct text input and file uploads (DOCX, native PDF, TXT). Scanned (image-based) PDFs are automatically detected and processed via Tesseract Vietnamese OCR on CPU by default, or the optional Vintern-1B-v2 Vision-Language Model on GPU (`VIETAIDETECTOR_OCR=vintern`). Long documents are split into overlapping chunks using a configurable sliding-window algorithm, and chunk-level scores are aggregated using a majority voting strategy to produce a document-level verdict. A downloadable PDF report with color-coded AI/Human highlights is generated upon completion. The system is optimized for dual-GPU deployment (Kaggle T4×2, 32 GB VRAM total).

---

## Key Features

**Input**
- Direct text input or file upload (`.docx`, `.pdf`, `.txt`)
- Automatic scanned PDF detection with OCR fallback (default CPU Tesseract Vietnamese; optional GPU Vintern-1B-v2)
- Conservative page-level OCR safeguards (empty page, ten-token repetition) and mixed native/scanned PDF completeness checks

**Detection**
- Zero-shot VietBinoculars scoring — no training data required
- Three detection modes: Youden's J, Closest Point, Low FPR
- Configurable sliding-window chunking (window size and overlap adjustable from the UI)
- Chunk-level scores and AI/Human labels for full transparency

**Output**
- Summary verdict: *AI-generated* / *Human-written* / *Human-written but contains AI-generated parts*
- AI ratio progress bar with chunk statistics
- Downloadable PDF report with color-coded highlights (red = AI, green = Human)

**Deployment**
- Gradio web interface — no frontend coding required
- Optimized for Kaggle T4×2 (dual-GPU, 32 GB VRAM)
- Single-GPU fallback supported ($\ge 24$ GB VRAM)

---

## Detection Algorithm

VietAIDetector implements the **VietBinoculars** scoring algorithm ([Nguyen & Akilesh, 2025](https://arxiv.org/abs/2509.26189); [Nguyen & Hoang, 2026](https://arxiv.org/abs/2608.25478)), adapted from the Binoculars method ([Hans et al., 2024](https://arxiv.org/abs/2401.12070)):

**Step 1 — Per-chunk scoring:**

$$\text{score}(C_k) = \frac{\log \text{PPL}(\text{performer}, C_k)}{\log \text{X-PPL}(\text{observer} \to \text{performer}, C_k)}$$

Where:
- $\log \text{PPL}$ = cross-entropy loss of PhoGPT-4B-Chat on chunk $C_k$
- $\log \text{X-PPL}$ = cross-entropy from PhoGPT-4B probability distribution to PhoGPT-4B-Chat logits

A **low score** $\to$ AI-generated text | A **high score** $\to$ human-written text

**Step 2 — Majority Voting aggregation:**

$$P_{\text{AI}} = \frac{\text{number of chunks with } \text{score} < \text{threshold}}{\text{total chunks}} \times 100\%$$

**Step 3 — Document-level decision:**

| Condition | Verdict |
|---|---|
| $P_{\text{AI}} > 50\%$ | AI-generated |
| $0\% < P_{\text{AI}} \le 50\%$ | Human-written but contains AI-generated parts |
| $P_{\text{AI}} = 0\%$ | Human-written |

Documents in the intermediate category ($0\% < P_{\text{AI}} \le 50\%$) are referred to as **partially AI-generated documents**, displayed in the UI and PDF reports as *Human-written but contains AI-generated parts*.

For the full mathematical derivation, see [DEVELOPER_MANUAL.md § 4 — Mathematical Foundations](docs/DEVELOPER_MANUAL.md#4-mathematical-foundations).

---

## System Requirements

| Requirement | Specification |
|-------------|--------------|
| Python | $\ge 3.10$ |
| CUDA | $\ge 11.8$ |
| GPU VRAM (recommended) | $2 \times$ NVIDIA T4 — 32 GB total |
| GPU VRAM (minimum) | $\ge 24$ GB (single GPU) |
| Disk space | $\approx 20$ GB (model weights) |
| Internet | Required on first run (HuggingFace model download) |

---

## Installation

For Colab, start with the [single-L4 instructions](#verification-on-one-nvidia-l4).

```bash
# 1. Clone the repository
git clone https://github.com/trieuntu/VietAIDetector.git
cd VietAIDetector

# 2. Create and activate a virtual environment
python3.10 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Load HF_TOKEN from your secret manager before the first download.
export FONT_PATH="/tmp/NotoSans-Regular.ttf"  # Auto-downloaded if not set
```

> **First run:** Access to gated repositories [PhoGPT-4B](https://huggingface.co/vinai/PhoGPT-4B) (~9 GB) and [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat) (~9 GB) requires accepting their license terms on Hugging Face and authenticating (`HF_TOKEN`).
>
> ### Scanned PDFs (Default CPU Tesseract OCR)
>
> For single-column printed Vietnamese scanned PDFs, VietAIDetector uses Tesseract 5 on CPU with Vietnamese [`tessdata_best`](https://github.com/tesseract-ocr/tessdata_best/blob/main/vie.traineddata) (`-l vie --oem 1 --psm 6`) by default:
>
> ```bash
> sudo apt-get install -y tesseract-ocr  # Debian or Ubuntu
> mkdir -p .local/tessdata
> curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/vie.traineddata -o .local/tessdata/vie.traineddata
> tesseract --tessdata-dir .local/tessdata --list-langs
> ```
>
> Set `VIETAIDETECTOR_TESSDATA` to use a different `tessdata` directory. In **Advanced Settings → OCR engine for scanned PDFs**, choose Tesseract (CPU, recommended) or Vintern-1B-v2 (GPU). Vintern loads on the first scan and stays in GPU memory until the app stops. Set `VIETAIDETECTOR_OCR=vintern` to change the initial selection, or use `TextNormalizer(ocr_backend="vintern")` in Python.
>
> Both OCR backends withhold document predictions when any page yields no readable text or repeats a ten-token sequence at least five times; mixed native/scanned PDFs with image-dominated pages lacking sufficient body text are also paused for completeness review. Always verify OCR transcriptions against the source pages and do not use OCR-derived predictions to assess student work.

---

## Quick Start

### Web UI

```bash
python app.py
```

Open `http://localhost:7860` in a browser. The launcher also creates a public link. Keep it private. Paste Vietnamese text (or upload a file), select a detection mode, and click **Analyze**.

### Programmatic API

```python
from preprocessing.normalizer import TextNormalizer
from processing.chunker import TextChunker
from processing.aggregator import ScoreAggregator
from core.scorer import VietBinocularsScorer
from config.settings import OBSERVER_MODEL, PERFORMER_MODEL, YOUDEN_THRESHOLD
import uuid

# Initialize once at startup (model loading happens here)
scorer     = VietBinocularsScorer(OBSERVER_MODEL, PERFORMER_MODEL)
normalizer = TextNormalizer()
chunker    = TextChunker(tokenizer_name_or_obj=scorer.tokenizer)  # reuse tokenizer (can set window=600, overlap=200 globally here)
aggregator = ScoreAggregator()

# Run the detection pipeline
text = "Trí tuệ nhân tạo đang ngày càng phát triển mạnh mẽ và được ứng dụng rộng rãi..."
prep   = normalizer.preprocess("input.txt", text)
# You can override chunking parameters per document here:
chunks = chunker.chunk(prep.cleaned_text, document_id=str(uuid.uuid4())[:8], window=600, overlap=200)
scored = scorer.score_chunks(chunks.chunks)
result = aggregator.aggregate(scored, threshold=YOUDEN_THRESHOLD)

print(f"Decision  : {result.final_decision}")
print(f"AI ratio  : {result.ai_percentage:.1f}%")
print(f"Chunks    : {result.total_chunks} total / {result.ai_chunk_count} AI")
```

For the full API reference, see [DEVELOPER_MANUAL.md § 6 — Usage Guide](docs/DEVELOPER_MANUAL.md#6-usage-guide).

---

## Deployment on Kaggle T4×2

1. Enable **Internet** and select **GPU T4 x2** in the notebook settings.
2. Obtain access to [PhoGPT-4B](https://huggingface.co/vinai/PhoGPT-4B) and [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat). In **Add-ons → Secrets**, save a [Hugging Face read token](https://huggingface.co/settings/tokens) as `HF_TOKEN` and enable it for this notebook.
3. Clone the repository once, or upload it to `/kaggle/working/VietAIDetector`. To test a candidate, check out its full commit SHA before launching the app.

```python
!git clone https://github.com/trieuntu/VietAIDetector.git /kaggle/working/VietAIDetector
```

4. Run this cell at the start of each session. Keep the token out of notebook code and output.

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN").strip()
!bash /kaggle/working/VietAIDetector/run_kaggle.sh
```

Open the public HTTPS link printed by Gradio. Anyone with the link can use the app. The first analysis downloads the models. If it returns 401, check both model permissions and restart the app after loading the secret.

---

## Verification on one NVIDIA L4

The commands below default to the exact commit tested for v1.2.1. To verify a different checkout, set `RELEASE_REF` to its full commit SHA before running the commands. The script measures only the default Tesseract workflow. It checks that Vintern-1B-v2 is available in the selector without loading its weights.

Start in an empty directory on a Debian or Ubuntu system with Git, curl, Python 3.12 and a compatible NVIDIA driver. Run the following blocks in one Bash shell. On Colab, combine them in one `%%bash` cell. Obtain access to [PhoGPT-4B](https://huggingface.co/vinai/PhoGPT-4B) and [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat) and provide a read token as the environment variable `HF_TOKEN` through a secret manager.

**1. Install the application and Vietnamese OCR data.** Use a fresh checkout and one visible NVIDIA L4. The verifier checks the SHA-256 digest of `vie.traineddata`.

```bash
set -e
git clone --no-checkout https://github.com/trieuntu/VietAIDetector.git
cd VietAIDetector
RELEASE_SHA=$(git rev-parse --verify "${RELEASE_REF:-1919737170cdc8d2008617eb810a583e7ab7d8f2}^{commit}")
git checkout --detach "$RELEASE_SHA"
echo "Verifying $RELEASE_SHA"
sudo apt-get update
sudo apt-get install -y python3.12-venv tesseract-ocr
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt \
  -c benchmarks/faidset_academic_3000/constraints_l4_cu128.txt \
  huggingface_hub==0.36.2 gradio==4.44.1 fastapi==0.115.2 PyMuPDF==2.2
mkdir -p .local/tessdata
export FONT_PATH="$PWD/.local/NotoSans-Regular.ttf"
curl -fsSL https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-Regular.ttf -o "$FONT_PATH"
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/vie.traineddata \
  -o .local/tessdata/vie.traineddata
tesseract --version
```

**2. Prepare the two model snapshots.** A fresh cache keeps the pinned revisions separate from existing downloads. Each local `main` reference points to the snapshot that the application will load offline.

```bash
export HF_HOME=$(mktemp -d)
unset HF_HUB_CACHE TRANSFORMERS_CACHE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
cache_model() {
  hf download "vinai/$1" --revision "$2" \
    --include '*.json' '*.py' 'pytorch_model.bin'
  refs="$HF_HOME/hub/models--vinai--$1/refs"
  mkdir -p "$refs"
  printf '%s' "$2" > "$refs/main"
}
cache_model PhoGPT-4B e5dd0ad1a5eed58e077c1b799f1d54790b40a507
cache_model PhoGPT-4B-Chat 3b11fad96d853b78f2fecc76f13aedb381b02d5a
```

**3. Run the [verifier](benchmarks/verify_release_e2e_l4.py).** Keep the checkout clean and write results to a new directory outside it. `MPLBACKEND=Agg` avoids the dependency on Colab's inline plotting backend in the isolated environment.

```bash
unset HF_TOKEN VIETAIDETECTOR_OCR VIETAIDETECTOR_TESSDATA
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export GRADIO_ANALYTICS_ENABLED=False TOKENIZERS_PARALLELISM=false
out=$(mktemp -d)
echo "Verification output: $out"
python benchmarks/verify_release_e2e_l4.py \
  --expected-commit "$RELEASE_SHA" --output-dir "$out"
python -m pip list --format=freeze > "$out/requirements-lock.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpu.csv"
cat "$out/release_e2e_summary.json"
```

### Acceptance checks

The verifier checks dependencies and runs the application tests. It then uploads page 1 of `examples/example_scanned.pdf` to a local Gradio server using Youden's J, a 650-token window and a 150-token overlap. It checks the OCR warning in both the HTML summary and the downloaded `report_scanned_tesseract_1p.pdf`. The mixed PDF and repetitive scan must both stop before scoring. The FAIDSet benchmark runs separately.

Keep the summary, environment records and downloaded PDF with the tested SHA outside the repository. Compare functional outcomes across runs. Timings, GPU memory use and PDF hashes can vary.

### Recorded verification for v1.2.1

We tested [commit `1919737`](https://github.com/trieuntu/VietAIDetector/tree/1919737170cdc8d2008617eb810a583e7ab7d8f2) on one NVIDIA L4 in Colab with Python 3.12.3, PyTorch 2.8.0+cu128, Gradio 4.44.1 and Tesseract 5.3.4. The OCR selector defaulted to Tesseract. Vintern-1B-v2 remained unloaded.

| Check at `1919737` | Recorded result |
|---|---|
| Dependency and application checks | No broken dependencies, 114 tests passed, 7 warnings |
| Scan upload through PDF download, including initial model loading | 12.52 s, one chunk, OCR warning in HTML and the two-page PDF |
| Mixed PDF and repetitive scan | Both blocked, zero scorer calls for each |
| Full verification after setup | 36.33 s, 13.877 GiB peak GPU memory allocated by PyTorch |

- [Verification summary](benchmarks/release_verification/1919737/release_e2e_summary.json)
- [Installed Python package versions](benchmarks/release_verification/1919737/requirements-lock.txt)
- [Git revision, GPU, model snapshots and weight hashes](benchmarks/release_verification/1919737/provenance.json)

### Historical verification for v1.2.0

The following measurements apply only to [commit `1f861ed`](https://github.com/trieuntu/VietAIDetector/tree/1f861ed5ef741694aa559260c932b3fdcd7b2f39). That run used one 24 GB NVIDIA L4 in Colab, Python 3.12.3, PyTorch 2.8.0+cu128, Gradio 4.44.1 and Tesseract 5.3.4.

| Check at `1f861ed` | Recorded result |
|---|---|
| Dependency and application checks | No broken dependencies, 108 tests passed, one deprecation warning |
| Scan upload through PDF download, including initial model loading | 11.91 s, one chunk, OCR warning in HTML and the two-page PDF |
| Mixed PDF and repetitive scan | Both blocked, zero scorer calls for each |
| Full verification after setup | 33.20 s, 13.877 GiB peak GPU memory allocated by PyTorch |

- [Verification summary](benchmarks/release_verification/1f861ed/release_e2e_summary.json)
- [Installed Python package versions](benchmarks/release_verification/1f861ed/requirements-lock.txt)
- [Git revision, GPU, model snapshots and weight hashes](benchmarks/release_verification/1f861ed/provenance.json)

---

## Model Architecture

| Role | Model | Device | VRAM (bf16) |
|------|-------|--------|-------------|
| Observer (base) | `vinai/PhoGPT-4B` | `cuda:0` | ~9 GB |
| Performer (chat-tuned) | `vinai/PhoGPT-4B-Chat` | `cuda:1` | ~9 GB |
| Default OCR | Tesseract with Vietnamese tessdata_best | CPU | — |
| Optional OCR | 5CD-AI/Vintern-1B-v2 | cuda:1 (lazy) | ~2.5 GB |

The optional Vintern model loads on the first scan when selected. Both PhoGPT models still require GPU memory.

For a full architecture diagram and data-flow description, see [ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Detection Thresholds

Detection thresholds and mode mappings are defined in [`config/settings.py`](config/settings.py), recalibrated in August 2026 on `VietAIDetector-Calibration-News-2026-08`:

- **Classification rule**:
  - $\text{Score} < \text{threshold} \implies \textbf{AI-generated}$
  - $\text{Score} \ge \text{threshold} \implies \textbf{Human-written}$

| Mode (`THRESHOLD_MODES`) | Constant | Value | Description |
|---|---|---|---|
| **Youden's J** *(Default)* | `YOUDEN_THRESHOLD` | $\approx 0.9280$ | Maximizes Youden's J statistic on the calibration set |
| **Closest Point** | `CLOSEST_POINT_THRESHOLD` | $\approx 0.9251$ | Closest-to-$(0,1)$ point on ROC curve |
| **Low FPR (Fewer False Alarms)** | `FPR_THRESHOLD` | $\approx 0.8993$ | Low False Positive Rate mode ($\text{TPR@0.05FPR}$, minimizes false alarms) |

---

## Project Structure

VietAIDetector follows a modular architecture organized by separation of concerns:

- **`config/`** — Centralized settings, model identifiers, threshold parameters, and device configurations.
- **`schemas/`** — Core data models (`ChunkDetail`, `DetectionResult`, `PreprocessResult`).
- **`core/`** — Dual-model inference scoring (`VietBinocularsScorer`) and metric calculations.
- **`preprocessing/`** — Text normalization, document extraction (DOCX, native/scanned/mixed PDF checks), page safeguards (`scan_quality.py`), and OCR engines (`TesseractOCR`, `VinternOCR`).
- **`processing/`** — Sliding-window token chunking (`TextChunker`) and score aggregation (`ScoreAggregator`).
- **`reporting/`** — Color-coded PDF report generation (`PDFReportGenerator`).
- **`frontend/`** — Interactive web interface (`gradio_app.py`).
- **`benchmarks/`** — Evaluation scripts and benchmark corpora, including the [concatenated news benchmark](benchmarks/concatenated_news/README.md), the [FAIDSet Vietnamese academic cross-domain audit](benchmarks/faidset_academic_3000/README.md), the [454-document OCR audit](benchmarks/ocr_454_audit/README.md), and the standalone L4 release verifier (`benchmarks/verify_release_e2e_l4.py`).
- **`tests/`** — Comprehensive pytest test suite.

For the full directory tree, module descriptions, and data-flow pipeline, see [STRUCTURE.md](docs/STRUCTURE.md).

---

## Documentation

📖 **Full documentation site:** [https://trieuntu.github.io/VietAIDetector/](https://trieuntu.github.io/VietAIDetector/)

| Document | Description |
|----------|-------------|
| [DEVELOPER_MANUAL.md](docs/DEVELOPER_MANUAL.md) | Full developer reference: API docs, mathematical foundations, programmatic usage, extensibility guide |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Five-layer architecture overview with Mermaid data-flow diagram |
| [STRUCTURE.md](docs/STRUCTURE.md) | Detailed directory structure and end-to-end data-flow pipeline |

---

## Testing

The CPU suite covers preprocessing, chunking, aggregation, PDF generation, Gradio launch settings and OCR selection. It uses the bundled test font and requires no model downloads.

```bash
python -m pip check
python -m pytest -q
python benchmarks/results/GPTZero/verify.py
python benchmarks/human_news_60/verify_results.py
```

For the [FAIDSet audit](benchmarks/faidset_academic_3000/README.md) and [OCR audit](benchmarks/ocr_454_audit/README.md), use writable copies outside the checkout. Both regenerate numerical summaries. To repeat [Human-News-60 scoring](benchmarks/human_news_60/README.md#reproduce-scoring), use its original scoring commit.

Test configuration is defined in `pyproject.toml`. See [DEVELOPER_MANUAL.md § 7 — Testing](docs/DEVELOPER_MANUAL.md#7-testing) for details on test design and coverage.

---

## Citation

If you use VietAIDetector in your research, please cite:

**Software paper (VietAIDetector):**

```bibtex
@misc{nguyen2026vietaidetector,
  title     = {VietAIDetector: An Open-Source Zero-Shot Detector for Vietnamese AI-Generated Text},
  author    = {Trieu Hai Nguyen and Van-Dung Hoang},
  year      = {2026},
  eprint    = {2608.25478},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url       = {https://arxiv.org/abs/2608.25478}
}
```

## License

This software is released under the [MIT License](LICENSE).

> **Note on model licenses:** The pre-trained models used by this software are subject to their own licenses:
> - `vinai/PhoGPT-4B` and `vinai/PhoGPT-4B-Chat`: see [VinAI Research terms](https://huggingface.co/vinai/PhoGPT-4B)
> - `5CD-AI/Vintern-1B-v2`: see [5CD-AI model card](https://huggingface.co/5CD-AI/Vintern-1B-v2)
>
> Users are responsible for complying with the applicable model license terms.


## Supplementary long-document evaluation

The [GPTZero archive](benchmarks/results/GPTZero/README.md) provides document-level predictions and an offline recall check for 60 AI-generated Vietnamese news articles scanned in August 2026.

The [Human-News-60 benchmark](benchmarks/human_news_60/README.md) evaluates 60 naturally authored human-written Vietnamese news articles and 60 AI-generated documents under fixed chunking configurations and the Youden threshold. Source manifests, reproduction scripts, archived predictions and results are included. This small news evaluation does not establish generalization across domains or corpus-level independence.
