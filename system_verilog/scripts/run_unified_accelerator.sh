#!/usr/bin/env bash
# ==============================================================================
# run_unified_accelerator.sh
#
# Master Runner & Workload Verification Script for COL-8085 Inference Hardware.
# Supports 5 Machine Learning Models & Workloads:
#   - mlp   : FashionMNIST 3-layer neural network
#   - lenet : LeNet-5 Convolutional Neural Network
#   - audio : DS-CNN-S MFCC keyword spotter
#   - bert  : SST-2 Sentiment Classification Transformer
#   - gpt   : TinyStories Generative Autoregressive LM
#   - all   : Sequential workload checks across all 5 models
#
# Usage:
#   ./scripts/run_unified_accelerator.sh [MODEL_NAME]
# Examples:
#   ./scripts/run_unified_accelerator.sh mlp
#   ./scripts/run_unified_accelerator.sh gpt
#   ./scripts/run_unified_accelerator.sh all
#   WAVE=1 ./scripts/run_unified_accelerator.sh all  # focused FST in demo/waves/
#
# Environment: P sets MLP/LeNet/audio lanes (default 8); TRANSFORMER_P sets BERT/GPT
# lanes (default 16, the better point in docs/benchmarks/transformers.md).
# ==============================================================================

set -e
cd "$(dirname "$0")/../.."

MODEL="${1:-all}"
WRAPPER_P=${P:-8}
TRANSFORMER_P=${TRANSFORMER_P:-16}
OUT_VVP="/tmp/tb_unified_accelerator_${MODEL}_p${WRAPPER_P}_tp${TRANSFORMER_P}.vvp"
SIM_LOG="/tmp/tb_unified_accelerator_${MODEL}_p${WRAPPER_P}_tp${TRANSFORMER_P}.log"

MODEL_UPPER=$(echo "$MODEL" | tr '[:lower:]' '[:upper:]')
echo "================================================================================"
echo "  COL-8085 AI INFERENCE HARDWARE ACCELERATOR"
echo "  Target Workload: [${MODEL_UPPER}]"
echo "================================================================================"

audio_shift_flags=()
audio_shift_flags+=("-Ptb_unified_accelerator.P=$WRAPPER_P")
audio_shift_flags+=("-Ptb_unified_accelerator.TRANSFORMER_P=$TRANSFORMER_P")
audio_shift_flags+=("-Ptb_unified_accelerator.AUDIO_K_PAR=${AUDIO_K_PAR:-16}")
if [ "$MODEL" = "audio" ] || [ "$MODEL" = "all" ]; then
    PY=.venv/bin/python
    if [ ! -x "$PY" ]; then PY=python3; fi
    audio_dir=system_verilog/mem/audio/dscnn_s_unified
    if [ "${AUDIO_SYNTHETIC:-0}" = 1 ]; then
        "$PY" system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$WRAPPER_P" \
          --outdir "$audio_dir" >/dev/null
    else
        audio_weights=${AUDIO_WEIGHTS:-system_verilog/mem/audio/dscnn_s/weights.npz}
        if [ ! -f "$audio_weights" ]; then
            echo "Missing trained DS-CNN-S export: $audio_weights. Run install_weights.py --models audio." >&2
            exit 1
        fi
        test_list=system_verilog/preProcess/speech_commands_v0.01/testing_list.txt
        audio_wav=()
        if [ -f "$test_list" ]; then
            audio_wav=("$("$PY" - "$test_list" <<'PYS'
from pathlib import Path
import sys
p=Path(sys.argv[1]); root=p.parent
print(root/next(line for line in p.read_text().splitlines() if line.startswith('yes/')))
PYS
)")
        fi
        "$PY" system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$WRAPPER_P" \
          --weights "$audio_weights" --outdir "$audio_dir" ${audio_wav[@]+"${audio_wav[@]}"} >/dev/null
    fi
    i=0
    while read -r shift_value; do
        audio_shift_flags+=("-Ptb_unified_accelerator.AUDIO_S$i=$shift_value")
        i=$((i + 1))
    done < <("$PY" - "$audio_dir/vectors.json" <<'PYS'
import json,sys
print(*json.load(open(sys.argv[1]))['shifts'],sep='\n')
PYS
)
fi
if [ "$MODEL" = "lenet" ] || [ "$MODEL" = "all" ]; then
    PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
    "$PY" system_verilog/python/weight_gen/gen_lenet_trained_vectors.py --p "$WRAPPER_P" \
      --outdir system_verilog/mem/lenet_unified >/dev/null
fi
if [ "$MODEL" = "mlp" ] || [ "$MODEL" = "all" ]; then
    if [ ! -f system_verilog/mem/mlp/l0_weights.hex ]; then
        PY=.venv/bin/python
        if [ ! -x "$PY" ]; then PY=python3; fi
        "$PY" system_verilog/python/weight_gen/export_mlp_tables.py
    fi
    python3 system_verilog/python/weight_gen/repack_mlp_tables.py --p "$WRAPPER_P" \
      --source system_verilog/mem/mlp --outdir system_verilog/mem/mlp_unified
fi
for transformer in bert gpt; do
    if [ "$MODEL" = "$transformer" ] || [ "$MODEL" = "all" ]; then
        if [ ! -f "system_verilog/mem/$transformer/top_wq.mem" ]; then
            echo "Missing $transformer tables in system_verilog/mem/$transformer." >&2
            exit 1
        fi
        python3 system_verilog/python/weight_gen/repack_transformer_tables.py --p "$TRANSFORMER_P" \
          --source "system_verilog/mem/$transformer" --outdir "system_verilog/mem/${transformer}_unified"
    fi
done
echo "==> 1. Compiling Master Synthesizable SystemVerilog RTL..."
iverilog -g2012 -Wall -Wno-timescale \
    -I system_verilog/include \
    -s tb_unified_accelerator \
    ${audio_shift_flags[@]+"${audio_shift_flags[@]}"} \
    -o "$OUT_VVP" \
    system_verilog/rtl/*.sv \
    system_verilog/tb/tb_unified_accelerator.sv

INPUT_FILE="$2"
PARAM_0="$3"
PARAM_1="$4"

EXTRA_ARGS=""
if [ -n "$INPUT_FILE" ]; then
    EXTRA_ARGS="$EXTRA_ARGS +INPUT_FILE=$INPUT_FILE"
fi
if [ -n "$PARAM_0" ]; then
    EXTRA_ARGS="$EXTRA_ARGS +PARAM_0=$PARAM_0"
fi
if [ -n "$PARAM_1" ]; then
    EXTRA_ARGS="$EXTRA_ARGS +PARAM_1=$PARAM_1"
fi

echo "==> 2. Launching Hardware Simulation..."
wave_args=()
if [ "${WAVE:-0}" = 1 ]; then
    mkdir -p demo/waves
    wave_args=(-fst +wave=demo/waves/unified_${MODEL}_p${WRAPPER_P}.fst)
fi
if [ "$MODEL" = "all" ]; then
    vvp "$OUT_VVP" ${wave_args[@]+"${wave_args[@]}"} | tee "$SIM_LOG"
else
    vvp "$OUT_VVP" ${wave_args[@]+"${wave_args[@]}"} +MODEL="$MODEL" $EXTRA_ARGS | tee "$SIM_LOG"
fi

# vvp exits 0 even when the testbench reports errors, so check its pass banner.
if ! grep -q "ALL ACCELERATOR WORKLOADS PASSED" "$SIM_LOG"; then
    echo "================================================================================"
    echo "  [FAILED] Testbench did not pass (P=$WRAPPER_P, TRANSFORMER_P=$TRANSFORMER_P). See $SIM_LOG."
    echo "================================================================================"
    exit 1
fi

echo "================================================================================"
echo "  [SUCCESS] All requested accelerator workloads completed verification."
echo "================================================================================"
