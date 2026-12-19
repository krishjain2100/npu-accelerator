#!/usr/bin/env bash
# ==============================================================================
# verify_tinystories.sh
#
# Runs Inference and Bit-Exact Verification on TinyStories GPT Decoder
#
# Usage:
#   ./scripts/verify_tinystories.sh [PROMPT] [NUM_GEN_TOKENS]
# Example:
#   ./scripts/verify_tinystories.sh "once upon a time there was" 2
# ==============================================================================

set -e
cd "$(dirname "$0")/.."

PROMPT="${1:-once upon a time there was}"
GEN_TOKENS="${2:-5}"

MEM_DIR="mem/gpt"
VOCAB_FILE="../submission/05_GPT_TinyStories/Miscellaneous/vocab.json"

if [ ! -f "$MEM_DIR/w_lm.mem" ] || [ ! -f "$VOCAB_FILE" ]; then
    echo "[ERROR] Model weights or vocabulary not found in $MEM_DIR."
    echo "Export the trained weights first:"
    echo "    python3 python/weight_gen/install_weights.py --models gpt"
    exit 1
fi

PYTHON_BIN="${PYTHON:-python3}"

echo "================================================================================"
echo "==> 1. Computing Python Golden Reference for Input Prompt"
echo "================================================================================"
$PYTHON_BIN python/verify_tinystories.py \
    --prompt "$PROMPT" \
    --vocab-file "$VOCAB_FILE" \
    --mem-dir "$MEM_DIR" \
    --gen-tokens "$GEN_TOKENS"

TOTAL_MAX_GEN=$((6 + GEN_TOKENS))

echo "================================================================================"
echo "==> 2. Compiling SystemVerilog RTL with Icarus Verilog (GPT_MAX_GEN=$TOTAL_MAX_GEN)"
echo "================================================================================"
iverilog -g2012 -I include -DGPT_MAX_GEN=$TOTAL_MAX_GEN -s tb_gpt_decoder_top \
    -o /tmp/tb_gpt_decoder_top.vvp \
    tb/tb_gpt_decoder_top.sv \
    rtl/*.sv

echo "================================================================================"
echo "==> 3. Running Fast Hardware Simulation (kv_cache_en=1 KV-Cache Decode)"
echo "================================================================================"
vvp /tmp/tb_gpt_decoder_top.vvp
