#!/usr/bin/env bash
# run_mhsa.sh
# Usage (from repo root):
#   ./system_verilog/scripts/run_mhsa.sh [SEQ_LEN] [D_MODEL] [NUM_HEADS] [P]
# Defaults: 16 16 2 16

set -e
cd "$(dirname "$0")/.."

SEQ=${1:-16}
DM=${2:-16}
HEADS=${3:-2}
P=${4:-16}
PROJ_SHIFT=${5:-1}
SCALE_SHIFT=${6:-7}
WO_SHIFT=${7:-3}
OUTDIR=mem/blocks/mhsa

echo "==> 1. Generating MHSA weights and golden outputs: SEQ_LEN=$SEQ D_MODEL=$DM NUM_HEADS=$HEADS P=$P PROJ_SHIFT=$PROJ_SHIFT SCALE_SHIFT=$SCALE_SHIFT WO_SHIFT=$WO_SHIFT"
python3 python/weight_gen/gen_mhsa_weights.py \
    --seq-len "$SEQ" --d-model "$DM" --num-heads "$HEADS" --p "$P" \
    --proj-shift "$PROJ_SHIFT" --scale-shift "$SCALE_SHIFT" --wo-shift "$WO_SHIFT" \
    --outdir "$OUTDIR"

echo "==> 2. Compiling MHSA RTL & Testbench"
iverilog -g2012 -I include -s tb_mhsa \
    -Ptb_mhsa.SEQ_LEN="$SEQ" \
    -Ptb_mhsa.D_MODEL="$DM" \
    -Ptb_mhsa.NUM_HEADS="$HEADS" \
    -Ptb_mhsa.P="$P" \
    -Ptb_mhsa.PROJ_SHIFT="$PROJ_SHIFT" \
    -Ptb_mhsa.SCALE_SHIFT="$SCALE_SHIFT" \
    -Ptb_mhsa.WO_SHIFT="$WO_SHIFT" \
    "-Ptb_mhsa.X_FILE=\"$OUTDIR/mhsa_x.hex\"" \
    "-Ptb_mhsa.WQ_FILE=\"$OUTDIR/mhsa_wq.hex\"" \
    "-Ptb_mhsa.WK_FILE=\"$OUTDIR/mhsa_wk.hex\"" \
    "-Ptb_mhsa.WV_FILE=\"$OUTDIR/mhsa_wv.hex\"" \
    "-Ptb_mhsa.WO_FILE=\"$OUTDIR/mhsa_wo.hex\"" \
    "-Ptb_mhsa.GOLDEN_FILE=\"$OUTDIR/mhsa_y_golden.hex\"" \
    -o /tmp/tb_mhsa_sim.vvp \
    tb/tb_mhsa.sv \
    rtl/*.sv

echo "==> 3. Running Self-Checking MHSA Simulation"
vvp /tmp/tb_mhsa_sim.vvp
