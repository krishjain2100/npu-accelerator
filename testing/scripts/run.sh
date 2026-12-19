#!/usr/bin/env bash
# Local simulation: bash testing/scripts/run.sh demo|correctness [1..7|all]
set -euo pipefail
runner_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
artifact_root=${OUTPUT_DIR:-"$runner_dir/../results"}
cd "${SUBMISSION_ROOT:-$(dirname "$0")/../../submission}"
mode=${1:-correctness}
scenario=${2:-all}
[[ "$mode" == demo || "$mode" == correctness ]] || { echo 'Mode must be demo or correctness' >&2; exit 2; }
command -v iverilog >/dev/null
command -v vvp >/dev/null
folders=(unused 01_MLP_FashionMNIST 02_LeNet_MNIST 03_DSCNN_SpeechCommands 04_BERT_SST2 05_GPT_TinyStories 06_LeNet_PK_Sweep 07_Unified_Accelerator)
tops=(unused tb_demo_mlp_net tb_demo_lenet tb_audio_stream tb_bert_encoder_top tb_gpt_decoder_top tb_lenet_stream tb_unified_accelerator)
banners=(unused 'PASS mlp net' 'PASS lenet' 'PASS audio stream' 'PASS: FULL BERT' 'TEST PASSED' 'PASS stream' 'ALL ACCELERATOR WORKLOADS PASSED')
input_models=(unused mlp lenet audio bert gpt sweep)
[[ ${INPUT_CASE:-0} =~ ^[0-3]$ ]] || { echo 'INPUT_CASE must be 0 (original), 1, 2 or 3' >&2; exit 2; }
sources=(common/HDL/rtl/*.sv [0-9][0-9]_*/HDL/rtl/*.sv)
run_one() {
 local i=$1 label=${2:-default}
 shift 2
 local folder=${folders[$i]} top=${tops[$i]}
 if [[ $mode == correctness ]]; then top=tb_correctness_$i; fi
 local input_file=""
 if [[ $i != 7 && ${INPUT_CASE:-0} != 0 ]]; then
   input_file="./inputs/${input_models[$i]}/case_${INPUT_CASE}"
   if [[ $i == 6 ]]; then input_file+="_${label%%_*}"; fi
   input_file+=".hex"
   label+="/case_${INPUT_CASE}"
 elif [[ $i == 7 && ${PREPARED:-0} == 1 ]]; then
   case ${MODEL:-} in mlp|lenet|audio|bert|gpt) ;; *) echo 'PREPARED=1 needs MODEL=mlp|lenet|audio|bert|gpt' >&2; return 2;; esac
   input_file="./inputs/unified/${MODEL}.hex"
   label+="/prepared"
 fi
 if [[ $i == 7 && -n ${MODEL:-} ]]; then label="$label/$MODEL"; fi
 local out="$artifact_root/$folder/$mode/$label"
 mkdir -p "$out"
 local flags=("-P$top.ROOT=\".\"") arg
 if [[ -n $input_file ]]; then flags+=("-P$top.INPUT_FILE=\"$input_file\""); fi
 if [[ $mode == correctness && -n ${REFERENCES:-} ]]; then flags+=("-P$top.REFERENCE_ROOT=\"$REFERENCES\""); fi
 for arg in "$@"; do flags+=("-P$top.$arg"); done
 iverilog -g2012 -I common/HDL/include -s "$top" "${flags[@]}" \
   -o "$out/simulation.vvp" "$folder/HDL/tb/$mode/$top.sv" "${sources[@]}" > "$out/compile.log" 2>&1 || { cat "$out/compile.log" >&2; return 1; }
 local wave=(+nodump)
 if [[ $mode == demo ]]; then wave=(-fst "+wave=$out/wave.fst" "+vcd=$out/wave.fst"); fi
 if [[ -n ${VIEW:-} ]]; then wave+=("+view=$VIEW"); fi
 if [[ $i == 7 && -n ${MODEL:-} ]]; then wave+=("+MODEL=$MODEL"); fi
 local limit=()
 if command -v timeout >/dev/null; then limit=(timeout "${SIM_TIMEOUT:-1800}"); fi  # absent on stock macOS
 if ! ${limit[@]+"${limit[@]}"} vvp -n -i "$out/simulation.vvp" "${wave[@]}" > "$out/simulation.log" 2>&1; then
   cat "$out/simulation.log" >&2; return 1
 fi
 # Demo benches only drive waveforms; correctness benches must print their results.
 if { [[ $mode == correctness ]] && ! grep -Fq 'HDL_OUTPUT_READY' "$out/simulation.log"; } || grep -Eq 'ERROR:|FATAL:|\[FAIL|^FAIL|WARNING:.*(readmem|hex digits)' "$out/simulation.log"; then
   cat "$out/simulation.log" >&2; return 1
 fi
 grep -E 'HDL_OUTPUT_READY|PASS|PASSED|^RESULT|^PIPELINE|^FIRST|LOGIT|logits:|Output Logits:|Logit Neg:|Logit Neg \(|Logit Pos \(|Full token sequence:|Generated Tokens:' "$out/simulation.log" || true
 echo "Artifacts: $out"
}
run_scenario() {
 local i=$1
 if [[ $i == 6 ]]; then
   local p a b c
   while read -r p a b c; do
     run_one 6 "p${p}_k${a}_${b}_${c}" "P=$p" "C1_K_PAR=$a" "C2_K_PAR=$b" "C3_K_PAR=$c" \
       "ROM_DIR=\"06_LeNet_PK_Sweep/HDL/mem/p${p}_k${a}_${b}_${c}\""
   done <<'CONFIGS'
4 8 8 8
8 8 8 8
16 8 8 8
8 5 8 3
8 5 8 2
CONFIGS
 elif [[ $i == 7 ]]; then
   if [[ -n ${MODEL:-} ]]; then
     PREPARED=1 run_one 7 "$MODEL"
   else
     local model
     for model in mlp lenet audio bert gpt; do
       MODEL=$model PREPARED=1 run_one 7 "$model"
     done
   fi
 else
   run_one "$i" default
 fi
}
if [[ $scenario == all ]]; then
 for i in 1 2 3 4 5 6 7; do run_scenario "$i"; done
elif [[ $scenario =~ ^[1-7]$ ]]; then
 run_scenario "$scenario"
else
 echo 'Scenario must be 1..7 or all' >&2; exit 2
fi
