#!/bin/sh
# Usage: ./scripts/run_mlp.sh [P]
set -eu
cd "$(dirname "$0")/.."
P=${1:-4}
mkdir -p out

iverilog -g2012 -Wall -Wno-timescale -I include -s tb_mlp -o out/mlp.vvp \
    -P tb_mlp.P="$P" \
    rtl/bram.sv rtl/packed_row_ram.sv rtl/packed_row_rom.sv rtl/mac_array.sv \
    rtl/reluElement.sv rtl/packedRelu.sv rtl/addBias.sv rtl/post_proc.sv rtl/matmul_v2.sv \
    rtl/mlp_core.sv tb/tb_mlp.sv
vvp -n out/mlp.vvp
