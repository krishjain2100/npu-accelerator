#!/usr/bin/env bash
# Compare DS-CNN-S stream completion intervals at the selected bus width.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${RESULT_DIR:-system_verilog/out/audio_throughput_sweep}
p=${P:-8}
weights=${AUDIO_WEIGHTS:-system_verilog/mem/audio/dscnn_s/weights.npz}
slots=${AUDIO_SLOTS:-3}
k_values=${AUDIO_K_VALUES:-4 16}
py=.venv/bin/python
if [[ ! -x "$py" ]]; then py=python3; fi
[[ -f "$weights" ]] || { echo "Missing trained weights: $weights" >&2; exit 1; }
if (($#)); then
  wavs=("$@")
else
  test_list=system_verilog/preProcess/speech_commands_v0.01/testing_list.txt
  [[ -f "$test_list" ]] || { echo "Provide at least four WAV files or fetch Speech Commands V1" >&2; exit 1; }
  wavs=(); while IFS= read -r line; do wavs+=("$line"); done < <("$py" - "$test_list" <<'PY'
from pathlib import Path
import sys
listing=Path(sys.argv[1]); names=listing.read_text().splitlines()
for label in ('yes','no','on','off'):
    print(listing.parent/next(name for name in names if name.startswith(label+'/')))
PY
)
fi
((${#wavs[@]}>=4)) || { echo "Provide at least four WAV files" >&2; exit 1; }
for wav in "${wavs[@]}"; do [[ -f "$wav" ]] || { echo "Missing WAV: $wav" >&2; exit 1; }; done
mkdir -p "$out"
"$py" system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$p" \
  --weights "$weights" --outdir "$out/vectors" ${wavs[@]+"${wavs[@]}"} > "$out/reference.log"
shifts=(); while IFS= read -r line; do shifts+=("$line"); done < <("$py" - "$out/vectors/vectors.json" <<'PY'
import json,sys
print(*json.load(open(sys.argv[1]))['shifts'],sep='\n')
PY
)
shift_flags=()
for i in "${!shifts[@]}"; do shift_flags+=("-Ptb_audio_stream.S$i=${shifts[i]}"); done
for k in $k_values; do
  run="$out/p${p}_k${k}_slots${slots}"
  mkdir -p "$run"
  ln -sfn ../vectors "$run/vectors"
  iverilog -g2012 -I system_verilog/include -s tb_audio_stream \
    -Ptb_audio_stream.P="$p" -Ptb_audio_stream.K_PAR="$k" \
    -Ptb_audio_stream.IMAGE_SLOTS="$slots" \
    -Ptb_audio_stream.IMAGES="${#wavs[@]}" ${shift_flags[@]+"${shift_flags[@]}"} \
    -Ptb_audio_stream.ROM_DIR="\"$out/vectors\"" -o "$run/simulation.vvp" \
    system_verilog/rtl/argmax_tree.sv \
    system_verilog/rtl/rect_conv_terms.sv system_verilog/rtl/depthwise_conv_terms.sv \
    system_verilog/rtl/pointwise_conv_terms.sv \
    system_verilog/rtl/mac_tree_array.sv system_verilog/rtl/global_avg_pool.sv \
    system_verilog/rtl/audioCNN.sv \
    system_verilog/tb/tb_audio_stream.sv > "$run/compile.log" 2>&1
  if [[ ${WAVE:-0} == 1 ]]; then
    vvp "$run/simulation.vvp" -fst "+wave=$run/stream.fst" > "$run/simulation.log"
  else
    vvp "$run/simulation.vvp" > "$run/simulation.log"
  fi
  "$py" system_verilog/python/validate_audio_cnn.py \
    --result-dir "$run" > "$run/validation.log"
  grep -E '^(RESULT|PIPELINE|PASS audio stream)' "$run/simulation.log"
done
"$py" - "$out" "$slots" "$p" $k_values <<'PY'
import csv,re,sys
from pathlib import Path
out=Path(sys.argv[1]); slots=int(sys.argv[2]); p=int(sys.argv[3]); ks=map(int,sys.argv[4:])
with (out/'summary.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(('p','k_par','image_slots','first_latency_cycles',
                     'completion_gaps_cycles','last_gap_cycles','overlap_cycles'))
    for k in ks:
        s=(out/f'p{p}_k{k}_slots{slots}'/'simulation.log').read_text()
        results=[dict(re.findall(r'(\w+)=(\d+)',x)) for x in re.findall(r'^RESULT .*$',s,re.M)]
        assert len(results)>=4 and 'PASS audio stream' in s
        gaps=[int(x['interval']) for x in results[1:]]
        overlap=int(re.search(r'^PIPELINE overlap_cycles=(\d+)',s,re.M).group(1))
        writer.writerow((p,k,slots,results[0]['latency'],' '.join(map(str,gaps)),gaps[-1],overlap))
print((out/'summary.csv').read_text(),end='')
PY
