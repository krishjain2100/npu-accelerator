#!/usr/bin/env bash
# ==============================================================================
# train_tinystories.sh
#
# Trains TinyStories GPT Decoder Model in PyTorch & Exports RTL Weights
#
# Usage:
#   ./scripts/train_tinystories.sh [EPOCHS] [MAX_STEPS] [LEARNING_RATE]
# Example:
#   ./scripts/train_tinystories.sh 3 600 3e-3
# ==============================================================================

set -e
cd "$(dirname "$0")/.."

EPOCHS="${1:-5}"
MAX_STEPS="${2:-2500}"
LR="${3:-2e-3}"
GEN_TOKENS="${4:-5}"

DATA_DIR="data/tinystories"
DATA_FILE="$DATA_DIR/TinyStories-subset.txt"
MEM_DIR="mem/gpt"
VOCAB_FILE="$DATA_DIR/vocab.json"

mkdir -p "$DATA_DIR"
mkdir -p "$MEM_DIR"

PYTHON_BIN="${PYTHON:-python3}"

echo "================================================================================"
echo "  TinyStories GPT Decoder: PyTorch Model Training & Weight Export"
echo "================================================================================"
echo "Python binary: $PYTHON_BIN"
echo "Epochs:        $EPOCHS"
echo "Max Steps:     $MAX_STEPS"
echo "Learning Rate: $LR"
echo "Gen Tokens:    $GEN_TOKENS"

# Download dataset if needed
if [ ! -f "$DATA_FILE" ]; then
    echo "==> Downloading TinyStories dataset subset (~2MB)..."
    curl -s -L -r 0-2000000 \
        https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt \
        -o "$DATA_FILE"
fi

echo "==> Starting PyTorch Training & Weight Export..."
$PYTHON_BIN python/weight_gen/train_tinystories.py \
    --data-file "$DATA_FILE" \
    --vocab-file "$VOCAB_FILE" \
    --outdir "$MEM_DIR" \
    --epochs "$EPOCHS" \
    --max-steps "$MAX_STEPS" \
    --lr "$LR" \
    --gen-tokens "$GEN_TOKENS"

echo "================================================================================"
echo ">>> SUCCESS: Model trained and all weights exported to $MEM_DIR! <<<"
echo "You can now run inference and verification using:"
echo "    ./scripts/verify_tinystories.sh \"once upon a time there was\""
echo "================================================================================"
