#!/usr/bin/env bash
# DS-CNN-S trained WAV inference with integer reference and RTL checks.
set -euo pipefail
cd "$(dirname "$0")/../.."
p=${P:-8}
kpar=${AUDIO_K_PAR:-16}
slots=${AUDIO_SLOTS:-3}
weights=${AUDIO_WEIGHTS:-system_verilog/mem/audio/dscnn_s/weights.npz}
out=${RESULT_DIR:-system_verilog/out/audio_stream}
if [[ $# == 0 ]]; then
  echo 'Usage: bash system_verilog/scripts/run_audio_stream.sh sample1.wav [sample2.wav ...]' >&2; exit 2
fi
[[ -f "$weights" ]] || { echo "Missing DS-CNN-S weights: $weights. Train on full Speech Commands V1 first." >&2; exit 1; }
for wav in "$@"; do [[ -f "$wav" ]] || { echo "WAV not found: $wav" >&2; exit 2; }; done
mkdir -p "$out"
py=.venv/bin/python
if [[ ! -x "$py" ]]; then py=python3; fi
"$py" system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$p" --weights "$weights" \
  --outdir "$out/vectors" "$@" > "$out/reference.log"
shifts=(); while IFS= read -r line; do shifts+=("$line"); done < <("$py" - "$out/vectors/vectors.json" <<'PY'
import json,sys
print(*json.load(open(sys.argv[1]))['shifts'],sep='\n')
PY
)
shift_flags=()
for i in "${!shifts[@]}"; do shift_flags+=("-Ptb_audio_stream.S$i=${shifts[i]}"); done
iverilog -g2012 -I system_verilog/include -s tb_audio_stream \
  -Ptb_audio_stream.P="$p" -Ptb_audio_stream.K_PAR="$kpar" \
  -Ptb_audio_stream.IMAGE_SLOTS="$slots" \
  -Ptb_audio_stream.IMAGES="$#" -Ptb_audio_stream.STALL="${STALL:-0}" \
  -Ptb_audio_stream.RESET_MID="${RESET_MID:-0}" ${shift_flags[@]+"${shift_flags[@]}"} \
  -Ptb_audio_stream.ROM_DIR="\"$out/vectors\"" -o "$out/simulation.vvp" \
  system_verilog/rtl/argmax_tree.sv \
  system_verilog/rtl/rect_conv_terms.sv system_verilog/rtl/depthwise_conv_terms.sv \
  system_verilog/rtl/pointwise_conv_terms.sv \
  system_verilog/rtl/mac_tree_array.sv system_verilog/rtl/global_avg_pool.sv \
  system_verilog/rtl/audioCNN.sv \
  system_verilog/tb/tb_audio_stream.sv > "$out/compile.log" 2>&1
vvp "$out/simulation.vvp" > "$out/simulation.log"
"$py" system_verilog/python/validate_audio_cnn.py --result-dir "$out" > "$out/validation.log"
"$py" - "$out/simulation.log" "$@" <<'PY'
import re,sys
labels=['yes','no','up','down','left','right','on','off','stop','go','unknown','silence']
s=open(sys.argv[1]).read()
if 'PASS audio stream' not in s or re.search(r'ERROR:|FATAL:',s):
    raise SystemExit('RTL validation failed; see '+sys.argv[1])
for line in re.findall(r'^RESULT .*$',s,re.M):
    fields=dict(re.findall(r'(\w+)=(\d+)',line));i=int(fields['sample']);c=int(fields['class'])
    print(f'{sys.argv[2+i]} -> {labels[c]} (class {c}); latency {fields["latency"]} cycles, completion gap {fields["interval"]}')
print(re.search(r'^PASS .*$',s,re.M)[0])
PY
