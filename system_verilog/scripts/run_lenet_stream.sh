#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=${1:-8}; k=${2:-8}; slots=${3:-2}; images=${4:-12}; memory=${5:-2}; stalls=${6:-0}; reset_test=${7:-0}
c1=${C1_K_PAR:-$k}; c2=${C2_K_PAR:-$k}; c3=${C3_K_PAR:-$k}
pack=${PACK_ACTIVATIONS:-1}
bits=${WEIGHT_BITS:-small}
name="p${p}_k${c1}_${c2}_${c3}_s${slots}_m${memory}_n${images}_stall${stalls}_reset${reset_test}_pack${pack}_w${bits}"
out=${RESULT_DIR:-/tmp/lenet_stream_results}/$name
mkdir -p "$out"
# TRAINED=1: trained weights and the first MNIST test images. Otherwise: random test vectors.
shift_flags=()
if [[ ${TRAINED:-0} == 1 ]]; then
  if [[ -n ${WEIGHT_BITS:-} ]]; then echo 'WEIGHT_BITS applies only to random weights' >&2; exit 2; fi
  name=${name/_wsmall/_wtrained}
  out=${RESULT_DIR:-/tmp/lenet_stream_results}/$name
  mkdir -p "$out"
  python3 system_verilog/python/weight_gen/gen_lenet_trained_vectors.py --stream --images "$images" --p "$p" \
    --kpar "$c1" "$c2" "$c3" > "$out/generate.log"
  read -r s1 s2 s3 s4 < <(sed -n 's/^shifts: //p' "$out/generate.log")
  shift_flags=(-Ptb_lenet_stream.C1_SHIFT="$s1" -Ptb_lenet_stream.C2_SHIFT="$s2" \
    -Ptb_lenet_stream.C3_SHIFT="$s3" -Ptb_lenet_stream.FC1_SHIFT="$s4")
elif [[ ${SKIP_GENERATE:-0} != 1 ]]; then
  precision=()
  if [[ -n ${WEIGHT_BITS:-} ]]; then precision=(--weight-bits "$WEIGHT_BITS"); fi
  python3 system_verilog/python/weight_gen/gen_lenet_pipeline_vectors.py --p "$p" --kpar "$k" \
    --c1-kpar "$c1" --c2-kpar "$c2" --c3-kpar "$c3" --images "$images" ${precision[@]+"${precision[@]}"} > "$out/generate.log"
fi
sha256sum system_verilog/mem/lenet/tb_c{1,2,3}_{weights,bias}.hex system_verilog/mem/lenet/tb_fc{1,2}_{weights,bias}.hex > "$out/rom_sha256.txt"
iverilog -g2012 -s tb_lenet_stream -I system_verilog/include \
  -Ptb_lenet_stream.P="$p" -Ptb_lenet_stream.K_PAR="$k" \
  -Ptb_lenet_stream.C1_K_PAR="$c1" -Ptb_lenet_stream.C2_K_PAR="$c2" -Ptb_lenet_stream.C3_K_PAR="$c3" \
  -Ptb_lenet_stream.PACK_ACTIVATIONS="$pack" -Ptb_lenet_stream.IMAGE_SLOTS="$slots" -Ptb_lenet_stream.IMAGES="$images" \
  -Ptb_lenet_stream.MEMORY_OPT="$memory" -Ptb_lenet_stream.STALLS="$stalls" -Ptb_lenet_stream.RESET_TEST="$reset_test" \
  ${shift_flags[@]+"${shift_flags[@]}"} \
  -o "$out/test.vvp" system_verilog/tb/tb_lenet_stream.sv system_verilog/rtl/*.sv > "$out/compile.log" 2>&1
if [[ ${WAVE:-0} == 1 ]]; then
  vvp -n "$out/test.vvp" -fst "+wave=$out/stream.fst" > "$out/simulation.log"
else
  vvp -n "$out/test.vvp" > "$out/simulation.log"
fi
grep -E '^FIRST|^PASS' "$out/simulation.log"
printf 'Artifacts: %s\n' "$out"
