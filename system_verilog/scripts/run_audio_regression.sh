#!/usr/bin/env bash
# Deterministic DS-CNN-S arithmetic, packing, and backpressure regression.
set -euo pipefail
cd "$(dirname "$0")/../.."
p=${P:-8}
kpar=${AUDIO_K_PAR:-16}
out=${RESULT_DIR:-system_verilog/out/audio_regression}
while (($#)); do
  case "$1" in
    -p|--p) p=${2:?missing P}; shift 2 ;;
    --kpar) kpar=${2:?missing K_PAR}; shift 2 ;;
    -h|--help) echo 'Usage: bash system_verilog/scripts/run_audio_regression.sh [-p P] [--kpar K] [sample.wav ...]'; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
mkdir -p "$out"
py=.venv/bin/python
if [[ ! -x "$py" ]]; then py=python3; fi
"$py" system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$p" --outdir "$out/vectors" "$@" > "$out/reference.log"
images=$#
if ((images==0)); then images=1; fi
iverilog -g2012 -I system_verilog/include -s tb_audio_stream -Ptb_audio_stream.P="$p" \
  -Ptb_audio_stream.K_PAR="$kpar" \
  -Ptb_audio_stream.IMAGE_SLOTS="${AUDIO_SLOTS:-3}" \
  -Ptb_audio_stream.IMAGES="$images" -Ptb_audio_stream.STALL="${STALL:-0}" \
  -Ptb_audio_stream.RESET_MID="${RESET_MID:-0}" \
  -Ptb_audio_stream.ROM_DIR="\"$out/vectors\"" -o "$out/simulation.vvp" \
  system_verilog/rtl/argmax_tree.sv \
  system_verilog/rtl/rect_conv_terms.sv system_verilog/rtl/depthwise_conv_terms.sv \
  system_verilog/rtl/pointwise_conv_terms.sv \
  system_verilog/rtl/mac_tree_array.sv system_verilog/rtl/global_avg_pool.sv \
  system_verilog/rtl/audioCNN.sv \
  system_verilog/tb/tb_audio_stream.sv > "$out/compile.log" 2>&1
vvp "$out/simulation.vvp" > "$out/simulation.log"
"$py" system_verilog/python/validate_audio_cnn.py --result-dir "$out" > "$out/validation.log"
grep '^PASS audio stream' "$out/simulation.log"
