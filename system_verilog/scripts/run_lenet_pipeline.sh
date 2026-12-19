#!/usr/bin/env bash
set -euo pipefail
P=${1:-8}
K_PAR=${2:-5}
C1_K_PAR=${3:-$K_PAR}
C2_K_PAR=${4:-$K_PAR}
C3_K_PAR=${5:-$K_PAR}
LOG="/tmp/tb_lenet_pipeline_p${P}_k${C1_K_PAR}_${C2_K_PAR}_${C3_K_PAR}.log"
VVP="/tmp/tb_lenet_pipeline_p${P}_k${C1_K_PAR}_${C2_K_PAR}_${C3_K_PAR}.vvp"
python3 system_verilog/python/weight_gen/gen_lenet_pipeline_vectors.py --p "$P" --kpar "$K_PAR" \
  --c1-kpar "$C1_K_PAR" --c2-kpar "$C2_K_PAR" --c3-kpar "$C3_K_PAR"
iverilog -g2012 -s tb_lenet_pipeline -Ptb_lenet_pipeline.P="$P" \
  -Ptb_lenet_pipeline.K_PAR="$K_PAR" \
  -Ptb_lenet_pipeline.C1_K_PAR="$C1_K_PAR" \
  -Ptb_lenet_pipeline.C2_K_PAR="$C2_K_PAR" \
  -Ptb_lenet_pipeline.C3_K_PAR="$C3_K_PAR" -I system_verilog/include \
  -o "$VVP" system_verilog/tb/tb_lenet_pipeline.sv system_verilog/rtl/*.sv
vvp "$VVP" > "$LOG"
python3 system_verilog/python/validate_lenet_pipeline.py "$LOG" --p "$P"
printf 'RTL transcript: %s\n' "$LOG"
