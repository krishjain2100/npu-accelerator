#!/usr/bin/env bash
# Public-wrapper stream regression for LeNet and DS-CNN-S.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${RESULT_DIR:-system_verilog/out/unified_cnn_stream}
p=${P:-8}
weights=${AUDIO_WEIGHTS:-system_verilog/mem/audio/dscnn_s/weights.npz}
rom=system_verilog/mem/audio/dscnn_s_unified
[[ -f "$weights" ]] || { echo "Missing trained DS-CNN-S export: $weights" >&2; exit 1; }
mkdir -p "$out"
py=.venv/bin/python
if [[ ! -x "$py" ]]; then py=python3; fi
audio_wav=()
test_list=system_verilog/preProcess/speech_commands_v0.01/testing_list.txt
if [[ -f "$test_list" ]]; then
  audio_wav=(); while IFS= read -r line; do audio_wav+=("$line"); done < <("$py" - "$test_list" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);print(p.parent/next(x for x in p.read_text().splitlines() if x.startswith('yes/')))
PY
)
fi
"$py" system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$p" \
  --weights "$weights" --outdir "$rom" ${audio_wav[@]+"${audio_wav[@]}"} > "$out/reference.log"
"$py" system_verilog/python/weight_gen/gen_lenet_trained_vectors.py --p "$p" \
  --outdir system_verilog/mem/lenet_unified >> "$out/reference.log"
shifts=(); while IFS= read -r line; do shifts+=("$line"); done < <("$py" - "$rom/vectors.json" <<'PY'
import json,sys
print(*json.load(open(sys.argv[1]))['shifts'],sep='\n')
PY
)
flags=("-Ptb_unified_cnn_stream.P=$p"
       "-Ptb_unified_cnn_stream.AUDIO_K_PAR=${AUDIO_K_PAR:-16}"
       "-Ptb_unified_cnn_stream.LENET_IMAGE_SLOTS=${LENET_IMAGE_SLOTS:-2}"
       "-Ptb_unified_cnn_stream.AUDIO_IMAGE_SLOTS=${AUDIO_IMAGE_SLOTS:-3}")
for i in "${!shifts[@]}"; do flags+=("-Ptb_unified_cnn_stream.AUDIO_S$i=${shifts[i]}"); done
# The three other model tops are omitted from this focused regression.
rtl_files=()
for f in system_verilog/rtl/*.sv; do
  case "$f" in
    */bert_encoder_top.sv|*/gpt_decoder_top.sv|*/mlp_net.sv) ;;
    *) rtl_files+=("$f");;
  esac
done
iverilog -i -g2012 -Wno-timescale -I system_verilog/include \
  -s tb_unified_cnn_stream "${flags[@]}" -o "$out/simulation.vvp" \
  "${rtl_files[@]}" system_verilog/tb/tb_unified_cnn_stream.sv > "$out/compile.log" 2>&1
vvp "$out/simulation.vvp" > "$out/simulation.log" 2>&1
if grep -Eq '^(FATAL|ERROR):' "$out/simulation.log"; then
  tail -30 "$out/simulation.log" >&2; exit 1
fi
grep -E '^(STREAM_PASS|PASS unified CNN streams)' "$out/simulation.log"
