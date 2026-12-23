#!/bin/bash
# VietAIDetector — Kaggle T4x2 Deployment Script
# Usage: !bash /kaggle/working/VietAIDetector/run_kaggle.sh

set -e  # Exit on error
cd "$(dirname "$0")"

echo "============================================="
echo "  VietAIDetector — Kaggle Setup Script"
echo "============================================="

# Step 1: Environment Variables
echo "[1/6] Configuring environment variables..."
export TORCHDYNAMO_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
export GRADIO_ANALYTICS_ENABLED="${GRADIO_ANALYTICS_ENABLED:-False}"
if [ -z "${HF_TOKEN:-}" ]; then
    echo "HF_TOKEN is unset. For a first download, enable HF_TOKEN in Kaggle Secrets"
    echo "and load it before launching this script (see README)."
fi

# Step 2: Install Dependencies
echo "[2/6] Installing Python dependencies..."
pip install -q -r requirements.txt

# Step 3: Verify/Install Tesseract OCR & Vietnamese tessdata_best
echo "[3/6] Checking Tesseract OCR and Vietnamese language data..."
TESSDATA_DIR="$PWD/.local/tessdata"
TESSDATA_FILE="$TESSDATA_DIR/vie.traineddata"
EXPECTED_SHA256="b6b49293d95d0b6dbd8780174627e82c75be957b6f4ed9862155540d6b00bb45"
if ! command -v tesseract >/dev/null 2>&1; then
    echo "  Installing tesseract-ocr via apt-get..."
    apt-get update -qq && apt-get install -y -qq tesseract-ocr >/dev/null
fi
mkdir -p "$TESSDATA_DIR"
if [ ! -f "$TESSDATA_FILE" ]; then
    curl -fsSL "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/vie.traineddata" -o "$TESSDATA_FILE"
fi
ACTUAL_SHA256=$(sha256sum "$TESSDATA_FILE" | awk '{print $1}')
if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
    echo "vie.traineddata SHA-256 mismatch ($ACTUAL_SHA256 != $EXPECTED_SHA256)." >&2
    exit 1
fi
export VIETAIDETECTOR_TESSDATA="$TESSDATA_DIR"

# Step 4: Download Vietnamese Font
echo "[4/6] Downloading NotoSans font for PDF reports..."
FONT_PATH="/tmp/NotoSans-Regular.ttf"
# If font does not exist or is smaller than 50KB (e.g. corrupt HTML), download it
if [ ! -f "$FONT_PATH" ] || [ $(wc -c < "$FONT_PATH" 2>/dev/null || echo 0) -lt 50000 ]; then
    rm -f "$FONT_PATH"
    wget -q -O "$FONT_PATH" \
        "https://github.com/notofonts/noto-fonts/raw/main/hinted/ttf/NotoSans/NotoSans-Regular.ttf" \
        || wget -q -O "$FONT_PATH" \
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-Regular.ttf" \
        || echo "WARNING: Could not download font. PDF reports will attempt auto-download in Python."
fi
export FONT_PATH="$FONT_PATH"

# Step 5: Verify GPU
echo "[5/6] Verifying GPU..."
python3 -c "
import torch
n = torch.cuda.device_count()
print(f'  GPU count: {n}')
for i in range(n):
    name = torch.cuda.get_device_name(i)
    mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
    print(f'  GPU {i}: {name} ({mem:.1f} GB)')
if n < 2:
    print('  WARNING: Only 1 GPU detected. Both models will share the same GPU.')
"

# Step 6: Launch Application
echo "[6/6] Launching VietAIDetector..."
echo "============================================="
echo "  PhoGPT models load on first analysis. Keep the public link private."
echo "============================================="

exec python3 -u app.py
