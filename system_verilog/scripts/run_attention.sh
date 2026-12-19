#!/usr/bin/env bash
# run_attention.sh
# Usage (from repo root):
#   ./system_verilog/scripts/run_attention.sh [SEQ_LEN] [D_MODEL] [D_K] [P] [PROJ_SHIFT] [SCALE_SHIFT]
# Defaults:  16  16  16  16  1  7

set -e
cd "$(dirname "$0")/.."

SEQ=${1:-16}
DM=${2:-16}
DK=${3:-16}
P=${4:-16}
SHIFT=${5:-1}
SCALE_SHIFT=${6:-7}
OUTDIR=mem/blocks/attention

echo "==> Generating weights: SEQ_LEN=$SEQ D_MODEL=$DM D_K=$DK P=$P PROJ_SHIFT=$SHIFT SCALE_SHIFT=$SCALE_SHIFT"
python3 python/weight_gen/gen_attention_weights.py \
    --seq-len "$SEQ" --d-model "$DM" --d-k "$DK" --p "$P" \
    --proj-shift "$SHIFT" --scale-shift "$SCALE_SHIFT" --outdir "$OUTDIR"

echo "==> Compiling RTL"
iverilog -g2012 -s tb_attention \
    -Ptb_attention.SEQ_LEN="$SEQ"   \
    -Ptb_attention.D_MODEL="$DM"    \
    -Ptb_attention.D_K="$DK"        \
    -Ptb_attention.P="$P"           \
    -Ptb_attention.PROJ_SHIFT="$SHIFT" \
    -Ptb_attention.SCALE_SHIFT="$SCALE_SHIFT" \
    "-Ptb_attention.WQ_FILE=\"$OUTDIR/attention_wq.hex\""  \
    "-Ptb_attention.WK_FILE=\"$OUTDIR/attention_wk.hex\""  \
    "-Ptb_attention.WV_FILE=\"$OUTDIR/attention_wv.hex\""  \
    "-Ptb_attention.X_FILE=\"$OUTDIR/attention_x.hex\""    \
    "-Ptb_attention.SCORES_FILE=\"$OUTDIR/attention_scores_golden.hex\"" \
    "-Ptb_attention.GOLDEN_FILE=\"$OUTDIR/attention_out_golden.hex\"" \
    -I include \
    -o /tmp/tb_attention.vvp \
    tb/tb_attention.sv \
    rtl/*.sv

echo "==> Running simulation"
vvp /tmp/tb_attention.vvp
