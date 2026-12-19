#!/bin/sh
# Usage: ./scripts/run_matmul.sh [P]
set -eu
cd "$(dirname "$0")/.."
P=${1:-4}
mkdir -p out

iverilog -g2012 -Wall -Wno-timescale -I include -s tb_matmul -o out/matmul.vvp \
    -P tb_matmul.P="$P" \
    rtl/mac_array.sv rtl/matmul_v2.sv tb/tb_matmul.sv
vvp -n out/matmul.vvp
