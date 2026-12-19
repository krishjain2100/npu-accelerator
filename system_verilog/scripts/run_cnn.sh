#!/bin/sh
# LeNet CNN (rtl/lenet.sv) checked bit-exact against the Python golden model.
# Usage: sh run_cnn.sh [P]   (regenerates mem/lenet/tb_* for that P)
set -eu
cd "$(dirname "$0")/../.."
P=${1:-16}
python3 system_verilog/python/weight_gen/gen_lenet_golden.py --p "$P"
mkdir -p system_verilog/out
iverilog -g2012 -Wall -Wno-timescale -I system_verilog/include -s tb_lenet \
 -P tb_lenet.P="$P" -o system_verilog/out/cnn.vvp \
 system_verilog/rtl/*.sv system_verilog/tb/tb_lenet.sv
vvp -n system_verilog/out/cnn.vvp
