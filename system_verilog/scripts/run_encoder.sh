#!/usr/bin/env bash
# run_encoder.sh
# Usage (from repo root):
#   ./system_verilog/scripts/run_encoder.sh [SEQ_LEN] [D_MODEL] [NUM_HEADS] [D_FF] [P]
# Defaults: 16 16 2 64 16

set -e
cd "$(dirname "$0")/.."

SEQ=${1:-16}
DM=${2:-16}
HEADS=${3:-2}
DFF=${4:-64}
P=${5:-16}
PROJ_SHIFT=${6:-1}
SCALE_SHIFT=${7:-7}
WO_SHIFT=${8:-3}
FC1_SHIFT=${9:-3}
FC2_SHIFT=${10:-3}
OUTDIR=mem/blocks/encoder

echo "==> 1. Generating Encoder weights, biases, and golden reference outputs"
python3 python/weight_gen/gen_encoder_weights.py \
    --seq-len "$SEQ" --d-model "$DM" --num-heads "$HEADS" --d-ff "$DFF" --p "$P" \
    --proj-shift "$PROJ_SHIFT" --scale-shift "$SCALE_SHIFT" --wo-shift "$WO_SHIFT" \
    --fc1-shift "$FC1_SHIFT" --fc2-shift "$FC2_SHIFT" \
    --outdir "$OUTDIR"

echo "==> 2. Compiling Complete Transformer Encoder RTL & Testbench"
iverilog -g2012 -I include -s tb_encoder_block \
    -Ptb_encoder_block.SEQ_LEN="$SEQ" \
    -Ptb_encoder_block.D_MODEL="$DM" \
    -Ptb_encoder_block.NUM_HEADS="$HEADS" \
    -Ptb_encoder_block.D_FF="$DFF" \
    -Ptb_encoder_block.P="$P" \
    -Ptb_encoder_block.PROJ_SHIFT="$PROJ_SHIFT" \
    -Ptb_encoder_block.SCALE_SHIFT="$SCALE_SHIFT" \
    -Ptb_encoder_block.WO_SHIFT="$WO_SHIFT" \
    -Ptb_encoder_block.FC1_SHIFT="$FC1_SHIFT" \
    -Ptb_encoder_block.FC2_SHIFT="$FC2_SHIFT" \
    "-Ptb_encoder_block.X_FILE=\"$OUTDIR/encoder_x.hex\"" \
    "-Ptb_encoder_block.WQ_FILE=\"$OUTDIR/encoder_wq.hex\"" \
    "-Ptb_encoder_block.WK_FILE=\"$OUTDIR/encoder_wk.hex\"" \
    "-Ptb_encoder_block.WV_FILE=\"$OUTDIR/encoder_wv.hex\"" \
    "-Ptb_encoder_block.WO_FILE=\"$OUTDIR/encoder_wo.hex\"" \
    "-Ptb_encoder_block.LN1_GAMMA_FILE=\"$OUTDIR/encoder_ln1_gamma.hex\"" \
    "-Ptb_encoder_block.LN1_BETA_FILE=\"$OUTDIR/encoder_ln1_beta.hex\"" \
    "-Ptb_encoder_block.W1_FILE=\"$OUTDIR/encoder_w1.hex\"" \
    "-Ptb_encoder_block.B1_FILE=\"$OUTDIR/encoder_b1.hex\"" \
    "-Ptb_encoder_block.W2_FILE=\"$OUTDIR/encoder_w2.hex\"" \
    "-Ptb_encoder_block.B2_FILE=\"$OUTDIR/encoder_b2.hex\"" \
    "-Ptb_encoder_block.LN2_GAMMA_FILE=\"$OUTDIR/encoder_ln2_gamma.hex\"" \
    "-Ptb_encoder_block.LN2_BETA_FILE=\"$OUTDIR/encoder_ln2_beta.hex\"" \
    "-Ptb_encoder_block.GOLDEN_FILE=\"$OUTDIR/encoder_y_golden.hex\"" \
    -o /tmp/tb_encoder_sim.vvp \
    tb/tb_encoder_block.sv \
    rtl/*.sv

echo "==> 3. Running Self-Checking Transformer Encoder Simulation"
vvp /tmp/tb_encoder_sim.vvp
