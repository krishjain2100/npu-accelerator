# Local Python golden outputs for the demos

Run these commands from the **repository root**, the directory containing `submission/`. They compute reference outputs from the bundled HDL weights and input memories; no training, dataset download, or VM connection is needed.

Use the existing `.venv/bin/python`. The reference scripts need NumPy; AudioCNN also needs PyTorch. If you use another environment with those dependencies installed, replace `.venv/bin/python` with its Python executable.

## Case 1: one command per standalone model

```bash
# MLP / FashionMNIST: ten logits and predicted class per image.
.venv/bin/python submission/01_MLP_FashionMNIST/Python/inference.py --case 1

# Trained LeNet / MNIST: ten logits per image, P8 and K=5/8/3.
.venv/bin/python submission/02_LeNet_MNIST/Python/inference.py --case 1

# AudioCNN / Speech Commands: twelve logits per clip.
.venv/bin/python submission/03_DSCNN_SpeechCommands/Python/inference.py --case 1

# BERT / SST-2: [negative, positive] logits and predicted class.
.venv/bin/python submission/04_BERT_SST2/Python/inference.py --case 1

# GPT / TinyStories: prompt plus generated token IDs, not a printed logit vector.
.venv/bin/python submission/05_GPT_TinyStories/Python/inference.py --case 1

# LeNet sweep: trained weights in all five P/K configurations.
.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --case 1 --config all
```

For **case 2 or case 3**, replace `--case 1` with `--case 2` or `--case 3` in any standalone command. Cases identify input sets, not individual images within a set. LeNet, AudioCNN, and the sweep process the four bundled inputs for the selected case.

## Sweep: match the exact hardware configuration

Use the same input case throughout a P/K comparison. These commands correspond to demo runs A–E:

```bash
# A: P4, K=8/8/8
.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --case 1 --config p4_k8_8_8

# B: P8, K=8/8/8
.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --case 1 --config p8_k8_8_8

# C: P16, K=8/8/8
.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --case 1 --config p16_k8_8_8

# D: P8, K=5/8/3
.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --case 1 --config p8_k5_8_3

# E: P8, K=5/8/2
.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --case 1 --config p8_k5_8_2
```

The script selects the matching ROM folder and `case_<case>_p<P>.hex` input packing automatically. The sweep uses the trained LeNet weights and the same MNIST digits as the trained LeNet demo, so every configuration gives the same logits.

## Unified accelerator

The unified accelerator has one bundled input option per model, selected with `--model`, rather than three cases per model. Its LeNet uses the standalone trained weights, packed for K=5/5/5.

```bash
# All five models with their unified memories and inputs.
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model all

# Or one model at a time.
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model mlp
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model lenet
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model audio
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model bert
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model gpt
```

## Use the exact HEX file supplied to RTL

`--input` overrides the bundled case selection. Supply a local copy of the same file used by the HDL testbench, with matching lane packing. Examples:

```bash
.venv/bin/python submission/02_LeNet_MNIST/Python/inference.py --input submission/inputs/lenet/case_2.hex

.venv/bin/python submission/03_DSCNN_SpeechCommands/Python/inference.py --input submission/inputs/audio/case_3.hex

.venv/bin/python submission/06_LeNet_PK_Sweep/Python/inference.py --config p4_k8_8_8 --input submission/inputs/sweep/case_2_p4.hex

.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --model lenet --input submission/inputs/unified/lenet.hex
```

For sweep custom inputs, specify a single `--config`; for unified custom inputs, specify a single `--model`. These commands use the repository's bundled ROMs; if the VM uses changed weights, bring those exact weights into the matching local ROM folder before comparing.

## Save all reference outputs for the presentation

This Bash loop generates cases 1–3 for every standalone model and all five sweep configurations, plus the unified model outputs. Files with the same names are replaced on rerun.

```bash
mkdir -p golden_outputs
set -o pipefail
for case_id in 1 2 3; do
    for model_dir in 01_MLP_FashionMNIST 02_LeNet_MNIST 03_DSCNN_SpeechCommands 04_BERT_SST2 05_GPT_TinyStories 06_LeNet_PK_Sweep; do
        .venv/bin/python "submission/$model_dir/Python/inference.py" --case "$case_id" \
            | tee "golden_outputs/${model_dir}_case_${case_id}.txt" || break 2
    done
done
.venv/bin/python submission/07_Unified_Accelerator/Python/inference.py --case 1 --model all \
    | tee golden_outputs/07_Unified_Accelerator.txt
```

For just one model, append `| tee golden_outputs/lenet_case_1.txt` (or another filename) to its command after creating `golden_outputs`.

## What to compare during the demo

1. Match the model, input case/file, weights, and P/K configuration between Python and RTL.
2. For each completed image/clip, match Python's zero-based `image=N` with the RTL result ID. Read hardware logits when its result-valid signal is asserted.
3. Display logits as **signed decimal** and compare every class score, in class-index order. Matching only `prediction` is weaker evidence than matching the entire vector.
4. For BERT, compare both `logit_neg` and `logit_pos`, then `prediction`.
5. For GPT, this CLI prints `tokens` and `new_tokens`. Compare the five `new_tokens` against the RTL generation sequence; it does not print the full vocabulary logits.

The Python commands generate reference values; they do not automatically read your WDB or declare an RTL pass. Show the reference output alongside the matching valid RTL result. The current sweep waveform selection includes `best_class` but not all ten logits, so that view alone supports a prediction comparison; expose all ten RTL logits to demonstrate full numerical agreement.
