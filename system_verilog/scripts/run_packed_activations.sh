#!/bin/sh
# Usage: ./scripts/run_packed_activations.sh [P] [DATA_WIDTH]
set -eu
cd "$(dirname "$0")/.."
P=${1:-6}
DATA_WIDTH=${2:-8}
mkdir -p out

iverilog -g2012 -Wall -Wno-timescale -s tb_packed_activations \
    -P tb_packed_activations.P="$P" \
    -P tb_packed_activations.DATA_WIDTH="$DATA_WIDTH" \
    -o out/packed_activations.vvp \
    rtl/reluElement.sv rtl/packedRelu.sv \
    tb/tb_packed_activations.sv
vvp -n out/packed_activations.vvp
