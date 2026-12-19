#!/usr/bin/env bash
# run_embedding.sh
# Runs embedding generation, compilation, and simulation.

set -e
cd "$(dirname "$0")/.."

VOCAB=${1:-2048}
SEQ=${2:-16}
DM=${3:-16}
P=${4:-16}
OUTDIR=mem/blocks/embedding

echo "==> 1. Generating Embedding ROMs and golden output"
python3 python/weight_gen/gen_embedding_weights.py \
    --vocab-size "$VOCAB" --seq-len "$SEQ" --d-model "$DM" --p "$P" \
    --outdir "$OUTDIR"

echo "==> 2. Compiling embedding RTL & Testbench"
iverilog -g2012 -I include -s tb_embedding \
    -Ptb_embedding.VOCAB_SIZE="$VOCAB" \
    -Ptb_embedding.SEQ_LEN="$SEQ" \
    -Ptb_embedding.D_MODEL="$DM" \
    -Ptb_embedding.P="$P" \
    "-Ptb_embedding.TOKEN_ROM_FILE=\"$OUTDIR/token_rom.hex\"" \
    "-Ptb_embedding.POS_ROM_FILE=\"$OUTDIR/pos_rom.hex\"" \
    "-Ptb_embedding.LN_GAMMA_FILE=\"$OUTDIR/emb_gamma.hex\"" \
    "-Ptb_embedding.LN_BETA_FILE=\"$OUTDIR/emb_beta.hex\"" \
    "-Ptb_embedding.TOKEN_IDS_FILE=\"$OUTDIR/token_ids.hex\"" \
    "-Ptb_embedding.GOLDEN_FILE=\"$OUTDIR/emb_x_golden.hex\"" \
    -o /tmp/tb_embedding_sim.vvp \
    tb/tb_embedding.sv \
    rtl/embedding_layer.sv rtl/ln_row_stage.sv rtl/sat_add_i8.sv rtl/layernorm.sv rtl/tree_sum.sv rtl/rsqrt_rom.sv rtl/post_proc.sv rtl/packed_row_rom.sv rtl/bram.sv

echo "==> 3. Running Self-Checking Embedding Simulation"
vvp /tmp/tb_embedding_sim.vvp
