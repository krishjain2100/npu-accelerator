# Choosing inputs and running the testbenches

The supplied examples are already converted to HEX in `submission/inputs/`. **No Python, image conversion, downloads or Tcl script are needed on the Vivado VM.** PNGs, WAV clips and text/token prompts are retained under `Miscellaneous/` for reference. Editing a source PNG/WAV/TXT does not change its precomputed HEX. **Saved model outputs are not bundled.** Run Python locally to compute the logits/token IDs and compare them with the VM simulation console.

The paths below assume the complete package is at **`/path/to/submission`**. If you copy it elsewhere, change `ROOT` to that actual location. Keep `ROOT` without a trailing slash.

> **Demo benches are for the Vivado waveform window only.** In the submitted version they print nothing and write no waveform file, so `run.sh demo` only confirms that they compile and finish. For output values, use the correctness benches.

## In Vivado: uncomment one input path

At the top of **every demo and correctness testbench**, there is a `ROOT` parameter and a group of commented `INPUT_FILE` choices.

1. Change `parameter ROOT = "."` to the absolute path of your copy, for example `parameter ROOT = "/path/to/submission"`.
2. Case 1 is active by default. To select case 2 or 3 (or another unified model), comment out the active `INPUT_FILE` line and uncomment **exactly one** other choice. Keep its punctuation: some benches use `;`, others use `,` inside their parameter list.
3. Leave the weight directory parameters at their supplied defaults: they follow `ROOT` automatically. Demo testbenches drive the waveform view and print little or nothing; use the correctness testbenches to see output values.
4. Set the intended bench as the simulation top. **Relaunch Simulation**, then **Run All** after changing a path or configuration.

For example, in `02_LeNet_MNIST/HDL/tb/demo/tb_demo_lenet.sv`, choosing digit 2 looks like:

```systemverilog
parameter ROOT = "/path/to/submission";
// parameter INPUT_FILE = {ROOT, "/inputs/lenet/case_1.hex"};
parameter INPUT_FILE = {ROOT, "/inputs/lenet/case_2.hex"};
// parameter INPUT_FILE = {ROOT, "/inputs/lenet/case_3.hex"};
```

`{ROOT, "/inputs/lenet/case_2.hex"}` forms the exact filename **`/path/to/submission/inputs/lenet/case_2.hex`**. Use the provided choice lines. For MLP/LeNet, the bench also selects the corresponding dataset label for display; labels describe the input, not a precomputed model prediction.

Leave `NUM_IMG=4`: trained LeNet sends four different digits through its pipeline. Choices 1–3 run `[7,2,1,0]`, `[2,1,0,7]`, and `[1,0,7,2]` respectively; all four predictions differ in every run. They use `IMAGE_SLOTS=3`. Audio sends four different clips in each run: choice 1 is `[yes, no, on, off]`, choice 2 is `[off, on, no, yes]`, and choice 3 is `[no, right, stop, go]`. The LeNet sweep runs the same four digits as trained LeNet. MLP repeats its selected image four times.

In Vivado, use **Run All** to reach the testbench's `$finish`. If using **Run For** instead, enter **250 µs** from time zero for LeNet. A completed local P=8 run produced its first image result near 93 µs and its fourth near 218 µs; the exact time can shift slightly with simulator scheduling. Advancing by 10 µs at a time stops long before all four results.

The actual trained weights are already included as HDL memories. A PNG is an input image, not a weight file. Vivado reads the HEX/MEM weights through the DUT's file parameters; it does not load a `.pt`/`.pth` checkpoint.

## Which testbench to open

All paths in this table are relative to `/path/to/submission/`. For example, the first demo's full path is `/path/to/submission/01_MLP_FashionMNIST/HDL/tb/demo/tb_demo_mlp_net.sv`.

| Workload | Demo testbench | Correctness testbench |
|---|---|---|
| MLP | `01_MLP_FashionMNIST/HDL/tb/demo/tb_demo_mlp_net.sv` | `01_MLP_FashionMNIST/HDL/tb/correctness/tb_correctness_1.sv` |
| Trained LeNet | `02_LeNet_MNIST/HDL/tb/demo/tb_demo_lenet.sv` | `02_LeNet_MNIST/HDL/tb/correctness/tb_correctness_2.sv` |
| Audio CNN | `03_DSCNN_SpeechCommands/HDL/tb/demo/tb_audio_stream.sv` | `03_DSCNN_SpeechCommands/HDL/tb/correctness/tb_correctness_3.sv` |
| BERT | `04_BERT_SST2/HDL/tb/demo/tb_bert_encoder_top.sv` | `04_BERT_SST2/HDL/tb/correctness/tb_correctness_4.sv` |
| GPT | `05_GPT_TinyStories/HDL/tb/demo/tb_gpt_decoder_top.sv` | `05_GPT_TinyStories/HDL/tb/correctness/tb_correctness_5.sv` |
| LeNet P/K sweep | `06_LeNet_PK_Sweep/HDL/tb/demo/tb_lenet_stream.sv` | `06_LeNet_PK_Sweep/HDL/tb/correctness/tb_correctness_6.sv` |
| Unified | `07_Unified_Accelerator/HDL/tb/demo/tb_unified_accelerator.sv` | `07_Unified_Accelerator/HDL/tb/correctness/tb_correctness_7.sv` |

The simulation top module has the same name as its `.sv` file without the extension. Use only one testbench as the active simulation top. Both versions accept the same input choices; the correctness version prints the hardware outputs. The demo version exposes presentation signals; correctness benches retain runtime checks such as ordered results, streaming stalls/reset and completion where implemented. Numerical checking against a Python model is performed locally, or enabled with separately generated references as described below.

For a fresh Vivado project, add `common/HDL/rtl/*.sv` and all seven workload folders' `HDL/rtl/*.sv` as design sources. Add `common/HDL/include` to the Verilog include search path. Add the selected top testbench as a simulation source. These are SystemVerilog sources. Use **Run Simulation → Run Behavioral Simulation**. Absolute `ROOT` paths allow memory loading even though XSim runs in its own project directory. No Tcl file is required.

## Exact input paths: three choices per standalone workload

Each filename below is an `INPUT_FILE` choice in both corresponding testbenches.

| Model | Choice | Reference input | Exact HEX path on the VM |
|---|---|---|---|
| MLP | 1 | Ankle boot, label 9 | `/path/to/submission/inputs/mlp/case_1.hex` |
| MLP | 2 | Pullover, label 2 | `/path/to/submission/inputs/mlp/case_2.hex` |
| MLP | 3 | Trouser, label 1 | `/path/to/submission/inputs/mlp/case_3.hex` |
| LeNet | 1 | Digit 7 first | `/path/to/submission/inputs/lenet/case_1.hex` |
| LeNet | 2 | Digit 2 first | `/path/to/submission/inputs/lenet/case_2.hex` |
| LeNet | 3 | Digit 1 first | `/path/to/submission/inputs/lenet/case_3.hex` |
| Audio | 1 | “yes” first; then no, on, off | `/path/to/submission/inputs/audio/case_1.hex` |
| Audio | 2 | “off” first; then on, no, yes | `/path/to/submission/inputs/audio/case_2.hex` |
| Audio | 3 | “no” first; then right, stop, go | `/path/to/submission/inputs/audio/case_3.hex` |
| BERT | 1 | A great movie for the whole family. | `/path/to/submission/inputs/bert/case_1.hex` |
| BERT | 2 | This movie is terrible and boring. | `/path/to/submission/inputs/bert/case_2.hex` |
| BERT | 3 | The acting was good but the story was bad. | `/path/to/submission/inputs/bert/case_3.hex` |
| GPT | 1 | `45,50,9,39,37,10` | `/path/to/submission/inputs/gpt/case_1.hex` |
| GPT | 2 | `9,39,37,10,9,40` | `/path/to/submission/inputs/gpt/case_2.hex` |
| GPT | 3 | `37,10,9,40,53,66` | `/path/to/submission/inputs/gpt/case_3.hex` |

BERT files contain 32 token IDs including CLS/SEP/padding. GPT files contain six prompt IDs followed by padding to 32; the test generates five new tokens and checks the resulting eleven-token sequence. GPT IDs belong to this project's 512-token vocabulary; its matching word vocabulary is not bundled. The BERT vocabulary is retained under `04_BERT_SST2/Miscellaneous/vocab.json`.

### LeNet P/K sweep: input packing must match P

Each sweep bench has one active and two commented input-choice lines. Each line automatically chooses the P=4/8/16 file according to `P`; keep that expression intact. The exact possible paths are:

| P | Choice 1 | Choice 2 | Choice 3 |
|---|---|---|---|
| 4 | `/path/to/submission/inputs/sweep/case_1_p4.hex` | `/path/to/submission/inputs/sweep/case_2_p4.hex` | `/path/to/submission/inputs/sweep/case_3_p4.hex` |
| 8 | `/path/to/submission/inputs/sweep/case_1_p8.hex` | `/path/to/submission/inputs/sweep/case_2_p8.hex` | `/path/to/submission/inputs/sweep/case_3_p8.hex` |
| 16 | `/path/to/submission/inputs/sweep/case_1_p16.hex` | `/path/to/submission/inputs/sweep/case_2_p16.hex` | `/path/to/submission/inputs/sweep/case_3_p16.hex` |

These are the same four MNIST digits as the trained LeNet inputs, packed for each `P`, and the weights are the same trained weights, packed for each `P`/`K_PAR`. The four predictions are `[7,2,1,0]`, `[2,1,0,7]` and `[1,0,7,2]` for choices 1–3 in every configuration. Keep `IMAGES=4`, `IMAGE_SLOTS=3`, `PACK_ACTIVATIONS=1`, and change **P, all three K parameters and ROM_DIR together**:

| P | C1_K_PAR | C2_K_PAR | C3_K_PAR | Exact ROM_DIR |
|---|---|---|---|---|
| 4 | 8 | 8 | 8 | `/path/to/submission/06_LeNet_PK_Sweep/HDL/mem/p4_k8_8_8` |
| 8 | 8 | 8 | 8 | `/path/to/submission/06_LeNet_PK_Sweep/HDL/mem/p8_k8_8_8` |
| 16 | 8 | 8 | 8 | `/path/to/submission/06_LeNet_PK_Sweep/HDL/mem/p16_k8_8_8` |
| 8 | 5 | 8 | 3 | `/path/to/submission/06_LeNet_PK_Sweep/HDL/mem/p8_k5_8_3` |
| 8 | 5 | 8 | 2 | `/path/to/submission/06_LeNet_PK_Sweep/HDL/mem/p8_k5_8_2` |

For example, P=8 and K=5/8/3 uses:

```systemverilog
parameter int P=8, K_PAR=8, C1_K_PAR=5, C2_K_PAR=8, C3_K_PAR=3,
parameter ROM_DIR = {ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p8_k5_8_3"},
```

The three P=8 configurations share the input files, but each uses its own correctly packed weight directory and configuration-specific local Python inference.

## Unified accelerator: five input options

Open either unified bench in the table above and set `ROOT`. The MLP choice is active by default; to select another model, comment it out and uncomment one of these existing choices:

```systemverilog
parameter INPUT_FILE = {ROOT, "/inputs/unified/mlp.hex"};
// parameter INPUT_FILE = {ROOT, "/inputs/unified/lenet.hex"};
// parameter INPUT_FILE = {ROOT, "/inputs/unified/audio.hex"};
// parameter INPUT_FILE = {ROOT, "/inputs/unified/bert.hex"};
// parameter INPUT_FILE = {ROOT, "/inputs/unified/gpt.hex"};
```

**Keep exactly one line active.** The filename selects the model automatically; do not manually change `model_sel`. No plusarg is needed in Vivado.

| Option | Model selector | Reference input | Exact INPUT_FILE |
|---|---|---|---|
| MLP | `000` | Ankle-boot PNG | `/path/to/submission/inputs/unified/mlp.hex` |
| LeNet | `001` | Digit-7 PNG | `/path/to/submission/inputs/unified/lenet.hex` |
| Audio | `010` | “yes” WAV | `/path/to/submission/inputs/unified/audio.hex` |
| BERT | `011` | A great movie for the whole family. | `/path/to/submission/inputs/unified/bert.hex` |
| GPT | `100` | `45,50,9,39,37,10` | `/path/to/submission/inputs/unified/gpt.hex` |

Keep `P=8`, `TRANSFORMER_P=16`, and `AUDIO_K_PAR=16`. Unified MLP uses P=8 packing; its input file differs from the standalone MLP file. Unified LeNet uses the same trained weights and shifts as standalone LeNet, packed for the wrapper's K=5/5/5, so it predicts the supplied digit 7 with the same ten logits. The testbench prints all ten MLP/LeNet logits, twelve audio logits, two BERT logits or eleven GPT tokens. Compare these with local Python for that same unified model/input.

An ordinary run ends with `HDL_OUTPUT_READY`; this means outputs are available, not that a numerical comparison has been performed. Run each of the five options to exercise all five engines.

## Exact weight paths

After setting `ROOT`, the model weights follow it automatically. **Do not change them when choosing a supplied input.** No weights are copied per example. `REFERENCE_ROOT`/`REFERENCE_DIR` appear only in correctness benches for optional numerical checks; leave them at their defaults for the normal workflow.

| Bench | Weight parameter(s) | Resolved directory on this VM |
|---|---|---|
| MLP | `L0_W/L0_B`, `L1_W/L1_B`, `L2_W/L2_B` | `/path/to/submission/01_MLP_FashionMNIST/HDL/mem/p16` |
| Trained LeNet | `ROM` | `/path/to/submission/02_LeNet_MNIST/HDL/mem/p8_k5_8_3` |
| Audio | `ROM_DIR` | `/path/to/submission/03_DSCNN_SpeechCommands/HDL/mem/p8` |
| BERT | `MEM_DIR` | `/path/to/submission/04_BERT_SST2/HDL/mem/p16` |
| GPT | `MEM_DIR` | `/path/to/submission/05_GPT_TinyStories/HDL/mem/p16` |
| Sweep | `ROM_DIR` | Choose the matching row in the P/K table above |
| Unified MLP | Wrapper weight paths follow `ROOT`; `MLP_INPUT_DIR` selects the default input directory | `/path/to/submission/07_Unified_Accelerator/HDL/mem/mlp_p8` |
| Unified LeNet | Wrapper weight paths follow `ROOT`; `LENET_INPUT_DIR` selects the default input directory | `/path/to/submission/07_Unified_Accelerator/HDL/mem/lenet_p8_k5` |
| Unified audio | Wrapper weight paths follow `ROOT`; `AUDIO_INPUT_DIR` selects the default input directory | `/path/to/submission/07_Unified_Accelerator/HDL/mem/audio_p8` |
| Unified BERT | Wrapper weight paths follow `ROOT`; `BERT_INPUT_DIR` selects the default input directory | `/path/to/submission/04_BERT_SST2/HDL/mem/p16` |
| Unified GPT | Wrapper weight paths follow `ROOT`; `GPT_INPUT_DIR` selects the default input directory | `/path/to/submission/05_GPT_TinyStories/HDL/mem/p16` |

MLP's files are `l0_w_p16.hex`, `l0_b_p16.hex`, `l1_w_p16.hex`, `l1_b_p16.hex`, `l2_w_p16.hex`, `l2_b_p16.hex`. Trained LeNet uses the ten `tb_c1_*`, `tb_c2_*`, `tb_c3_*`, `tb_fc1_*`, `tb_fc2_*` weight/bias files. Leave the supplied quantization parameters unchanged: LeNet P=8, K=5/8/3, shifts 6/9/9/9; audio P=8, K=16 and its supplied calibrated shifts.

No golden logits, predicted classes, intermediate activations or generated-token reference files are included. Dataset-label memories remain because they describe the input images. All input HEX files and model weight/bias memories are retained.

## Reference images, audio and text

These paths are relative to `/path/to/submission/`. They are retained for viewing/listening, not loaded directly by HDL.

| Workload | Reference files, in choice order |
|---|---|
| MLP | `01_MLP_FashionMNIST/Miscellaneous/inputs/test_0_label_9.png`, `test_1_label_2.png`, `test_2_label_1.png` |
| LeNet | `02_LeNet_MNIST/Miscellaneous/inputs/test_0_label_7.png`, `test_1_label_2.png`, `test_2_label_1.png` |
| Audio | First clip of each choice: `03_DSCNN_SpeechCommands/Miscellaneous/clips/yes/022cd682_nohash_0.wav`, `off/096456f9_nohash_0.wav`, `no/096456f9_nohash_0.wav` |
| BERT | `04_BERT_SST2/Miscellaneous/inputs/case_1.txt`, `case_2.txt`, `case_3.txt` |
| GPT | `05_GPT_TinyStories/Miscellaneous/inputs/case_1_tokens.txt`, `case_2_tokens.txt`, `case_3_tokens.txt` |

Unified uses the first reference from each model above. Audio choice 1 contains “yes”, “no”, “on”, and “off”; its integer-model predictions are classes `0`, `1`, `6`, and `7` respectively. The audio demo prints both the class number and word for each result. Dataset labels describe the input. A model can misclassify an input while its hardware still matches the integer Python model; compare the full numerical outputs, not only the displayed class.

## Optional local shell execution

Leave the testbench `ROOT="."` and case 1 `INPUT_FILE` defaults when using these shell examples; the runner supplies any other selected path. Shell runners live under **`testing/scripts/` in the local repository**, outside `submission/`. Commands below run from the repository root and require Icarus Verilog/vvp, Bash and GNU `timeout`. The professor can use Vivado GUI without these scripts:

```bash
INPUT_CASE=2 bash testing/scripts/run.sh correctness 2    # LeNet: digits 2,1,0,7
INPUT_CASE=3 bash testing/scripts/run.sh demo 3           # audio: no, right, stop, go
INPUT_CASE=1 bash testing/scripts/run.sh correctness 6    # all five sweep configurations
PREPARED=1 MODEL=bert bash testing/scripts/run.sh demo 7  # unified BERT example

for model in mlp lenet audio bert gpt; do
  PREPARED=1 MODEL="$model" bash testing/scripts/run.sh correctness 7
done
```

Workload numbers are 1=MLP, 2=LeNet, 3=audio, 4=BERT, 5=GPT, 6=sweep, 7=unified. `INPUT_CASE=1`, `2`, or `3` selects an example for workloads 1–6; unset/0 selects case 1. Workload 7 uses `MODEL=...` to select one of the five bundled inputs; without `MODEL`, the local runner executes all five in separate simulations.

Generated logs and compiled simulations go into `testing/results/`; use `OUTPUT_DIR=/tmp/hdl-results` to put them outside the submission. `SIM_TIMEOUT=3600` raises the per-run timeout from 1800 seconds. Do not include generated results in the final ZIP. Python `testing/scripts/run_python.sh` prints local model outputs for the case 1 inputs. For the other choices, use the commands below. Python is not required on the VM.

## Run Python locally and compare the outputs

Run these commands on **your local machine**, from the repository root, with NumPy installed; audio also needs CPU PyTorch. Python reads the same supplied input HEX and weight memories and computes the outputs from scratch. It does not need saved expected-output files and does not create any in the submission.

Choose the same case number as the uncommented testbench path:

| HDL input choice | Local Python command (replace 2 with 1 or 3 as needed) |
|---|---|
| MLP `case_2.hex` | `python3 submission/01_MLP_FashionMNIST/Python/inference.py --case 2` |
| Trained LeNet `case_2.hex` | `python3 submission/02_LeNet_MNIST/Python/inference.py --case 2` |
| Audio `case_2.hex` | `python3 submission/03_DSCNN_SpeechCommands/Python/inference.py --case 2` |
| BERT `case_2.hex` | `python3 submission/04_BERT_SST2/Python/inference.py --case 2` |
| GPT `case_2.hex` | `python3 submission/05_GPT_TinyStories/Python/inference.py --case 2` |
| Sweep `case_2_p8.hex`, K=5/8/3 | `python3 submission/06_LeNet_PK_Sweep/Python/inference.py --case 2 --config p8_k5_8_3` |

For the sweep, set `--config` to the same P/K row used by the testbench: `p4_k8_8_8`, `p8_k8_8_8`, `p16_k8_8_8`, `p8_k5_8_3` or `p8_k5_8_2`. Omitting `--config` runs all five. Omitting `--case`, or using `--case 0`, selects case 1.

For the five unified choices:

```bash
python3 submission/07_Unified_Accelerator/Python/inference.py --model mlp   --case 1
python3 submission/07_Unified_Accelerator/Python/inference.py --model lenet --case 1
python3 submission/07_Unified_Accelerator/Python/inference.py --model audio --case 1
python3 submission/07_Unified_Accelerator/Python/inference.py --model bert  --case 1
python3 submission/07_Unified_Accelerator/Python/inference.py --model gpt   --case 1
```

These use the unified wrapper's weight and input packing. MLP and LeNet use the standalone weights repacked, so their logits equal the standalone ones for the same image. Unified has one supplied input per engine, so use `--case 1`; the five options are selected by `--model`, not case numbers 1 through 5.

You may alternatively specify an exact local input HEX path:

```bash
python3 submission/02_LeNet_MNIST/Python/inference.py \
  --input submission/inputs/lenet/case_2.hex
```

Compare **every signed decimal logit in class order**, image by image. For example, LeNet case 2's first result is:

```text
logits=[-3129, 2340, 13928, -1854, -2557, -9455, -4126, -5039, 1783, -8707] prediction=2
```

Its four rows correspond to digits `[2,1,0,7]`. The Vivado console prints the same ten values per image under `logits:`. Audio/sweep print one `LOGIT sample=... class=... value=...` line per class; compare those in class order. BERT prints negative-class then positive-class logits. GPT prints the full eleven-token sequence: compare the six prompt IDs and all five generated IDs. Matching only the predicted class is not enough to establish a numerical match.

### Optional automatic correctness checking with external references

Correctness runs with `REFERENCE_ROOT=""` print `HDL_OUTPUT_READY`. They perform their runtime/protocol checks, but do **not** claim a Python numerical match. For automatic bit-exact checking, generate references locally into a temporary copy outside the submission:

```bash
python3 testing/prepare_inputs.py --model lenet --case 2 --output /tmp/check-lenet-2
bash /tmp/check-lenet-2/run_custom.sh
```

The generated `run_custom.sh` supplies `REFERENCES="$PWD"` to the **correctness** bench, enabling numerical checks against that temporary copy's reference tensors. Its `demo` mode still displays the hardware results and pipeline without loading reference arrays. Python is needed only during local preparation; `submission/` stays free of saved outputs.

If you deliberately want those optional automatic checks in Vivado too, copy the prepared package outside your submission folder, use its **correctness testbench** with the default input, and set both `ROOT` and `REFERENCE_ROOT` to that prepared package's absolute location. For example, a prepared copy at `/path/to/check-lenet-2` uses that value for both parameters. Do not ship this generated reference copy as part of the submission.

To check the bundled input against a separately generated reference package using the shell:

```bash
INPUT_CASE=2 REFERENCES=/tmp/check-lenet-2 \
  bash testing/scripts/run.sh correctness 2
```

References must be generated for the same model, input batch, weights and P/K configuration. For unified, generate with `--model NAME --unified`, then run that engine only. The normal workflow requested here is simpler: Vivado prints HDL results, local Python prints its independently computed results, and you compare them.

## Keep the Vivado waveform small

Vivado adds every top-level testbench object to its Wave window by default, so it can show many more signals than you need.

To show only the signals you need, delete all entries from the Wave window's signal-name pane, select the demo testbench in **Scopes**, and add the individual signals from **Objects**. Do not add the whole scope. After selecting them, use **File → Simulation Waveform → Save Configuration As** to keep this selection in the Vivado project, then Restart and Run All to capture their history from time zero.

For the compact result view, add these 20 objects from `tb_demo_lenet`: `clk`, `tail_state`, `fc2_we`, `fc2_addr`, `logit[0].value` through `logit[9].value`, `best_class`, `result_valid`, `result_id`, `pred`, `true_label`, and `correct`. Select the larger pipeline view only when showing pipeline overlap.

The demo benches no longer declare expected-output arrays or `golden_pred`. If Vivado still shows old red/X signals, **Relaunch Simulation** to recompile the changed testbench, then remove the old entries from Wave. The separate correctness benches retain optional checker arrays; with `REFERENCE_ROOT=""`, they are unloaded and should not be added to Wave. Neither set feeds the accelerator.

For a compact LeNet view, add `clk`, `start`, `result_valid`, `result_id`, `pred`, `true_label`, and `correct`. Add `c1_busy`, `c2_busy`, `c3_busy`, `fc1_busy`, `fc2_busy` for pipeline activity. Add each `logit[n].value` only if showing logits, displayed as signed decimal.

## Optional: prepare a genuinely new input locally

This is only for an image/WAV/text/prompt **beyond the supplied choices**. Use your local machine with Python; `testing/prepare_inputs.py` remains in the repository, outside the submission. It creates a new package copy containing the new input and all matching reference results, using the existing model weights. It does not train or derive weights from the input.

From the repository root, use an environment with NumPy and Pillow; audio additionally needs CPU PyTorch. For example:

```bash
python3 -m venv /tmp/accelerator-test-env
source /tmp/accelerator-test-env/bin/activate
python -m pip install numpy pillow
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export PYTHON="$(command -v python)"

"$PYTHON" testing/prepare_inputs.py --model lenet --image /path/to/digit.png \
  --label 7 --output /tmp/custom-lenet
bash /tmp/custom-lenet/run_custom.sh

"$PYTHON" testing/prepare_inputs.py --model audio --wav /path/to/clip.wav \
  --output /tmp/custom-audio
"$PYTHON" testing/prepare_inputs.py --model bert --text-file /path/to/review.txt \
  --output /tmp/custom-bert
"$PYTHON" testing/prepare_inputs.py --model gpt --tokens 45,50,9,39,37,10 \
  --output /tmp/custom-gpt
```

Use the submitted case 1 testbench choices before preparing a custom copy. Each `--output` must be a new directory outside the repository. For Vivado on the VM, copy the complete prepared directory there, set its testbench `ROOT` to the destination, and keep its generated `INPUT_FILE` line: the helper redirects that temporary copy to its generated input memories and references. Keep `REFERENCE_ROOT=""` for printed-output comparison, or set it to the prepared copy's destination for automatic numerical checks. For unified custom preparation add `--unified`; the helper selects the generated input inside its temporary copy, and `run_custom.sh` supplies the matching model filter.

Input images become grayscale 28×28; add `--invert` for a dark digit on white. MLP uses 0…127 quantized pixels; trained LeNet uses 0…15 with padding to 32×32. `--label` is optional truth for reporting, not a forced prediction. LeNet adds three bundled images whose predictions differ from the selected image. Audio takes mono 16-bit PCM WAV and produces the model's 49×10 MFCC tensor. A supplied audio `--case` selects one of the four-clip orders listed above; a custom `--wav` adds three bundled clips with different predictions. BERT uses the supplied vocabulary with CLS/SEP/padding and up to 30 text tokens. GPT needs exactly six decimal token IDs from 0 to 511; do not use an unrelated tokenizer.

To download the original MNIST/FashionMNIST test splits and extract the same six PNGs locally:

```bash
"$PYTHON" testing/prepare_inputs.py --download
```

The helper verifies archive checksums and saves images under `/tmp/accelerator-inputs/`. Downloads use the [FashionMNIST repository](https://github.com/zalandoresearch/fashion-mnist) and [CVDF MNIST mirror](https://github.com/cvdfoundation/mnist). For more audio clips, the optional [Speech Commands V1 archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz) contains compatible source WAVs. Bundled examples require neither download.

## Score the committed weights

`score_accuracy.py` scores each model twice on the same data: the INT8 weights in `submission/`, through the integer reference models the RTL matches, and the FP32 checkpoint in `checkpoints/` they were converted from. It downloads the data on the first run, including the 1.5 GB Speech Commands archive for audio, and needs NumPy and PyTorch:

```bash
"$PYTHON" testing/score_accuracy.py                               # all five models
"$PYTHON" testing/score_accuracy.py --models mlp lenet bert gpt   # without the audio download
```

| Model | Evaluation set | FP32 | INT8 | Changed |
|---|---|---:|---:|---:|
| MLP | FashionMNIST test | 8,969 / 10,000 = 89.69% | 8,975 / 10,000 = 89.75% | 44 |
| LeNet-5 | MNIST test | 9,877 / 10,000 = 98.77% | 9,879 / 10,000 = 98.79% | 4 |
| DS-CNN-S | Speech Commands V1 test, 12 classes | 2,931 / 3,209 = 91.34% | 2,923 / 3,209 = 91.09% | 62 |
| BERT | SST-2 dev | 663 / 872 = 76.03% | 671 / 872 = 76.95% | 20 |

- **All four** are trained in FP32 and converted to INT8 afterwards. DS-CNN-S receives the same INT8 MFCC inputs in both versions.
- **BERT:** of the 20 changed predictions, 14 became right and 6 became wrong. That is too few to show that INT8 helps.

GPT has no accuracy figure, because many next words are reasonable. It is scored on 10,000 windows of TinyStories text that follow the training subset:

| GPT | FP32 | INT8 |
|---|---:|---:|
| Perplexity (lower is better) | 14.71 | 15.28 |
| Same most likely next word | 240,833 / 276,141 = 87.2% of positions | |

The hardware never outputs `<pad>`, `<unk>` or `<bos>`, so both models are scored with these three blocked, on the 276,141 of 320,000 positions whose next word is in the 512-word vocabulary.

The saved results are in [`accuracy.json`](accuracy.json) (`--json` writes a new file). `--confusion` writes the confusion matrices, and [`plot_confusion.py`](plot_confusion.py) draws the slide figures from them.

### Retraining

[`checkpoints/training.json`](../checkpoints/training.json) records the seed, settings, library versions and SHA-256 hashes for every model. Each was trained once on the CPU with that one seed. BERT's epoch was chosen on 688 sentences held out of the SST-2 training file, not on the dev set. After retraining, copy the new checkpoints into `checkpoints/` and run [`install_weights.py`](../system_verilog/python/weight_gen/install_weights.py) to replace every weight file, scaling constant and shift.

## Optional transformer comparisons on your local machine

Use the **same case number** on both sides. The default is the current optimized RTL. These examples use BERT case 1 and GPT case 1; cases 2 and 3 work with the same flags.

```bash
# 4a / 4b / 4c: current BERT, CLS-only enabled, shared packed activation RAM.
"$PYTHON" testing/prepare_inputs.py --model bert --case 1 --output /tmp/bert-current
bash /tmp/bert-current/run_custom.sh

# 4b: disable the final-layer CLS-only optimization in the temporary RTL copy.
"$PYTHON" testing/prepare_inputs.py --model bert --case 1 --variant bert-no-cls \
  --output /tmp/bert-full-last-layer
bash /tmp/bert-full-last-layer/run_custom.sh

# 4c: historical RTL from demo/rtl_before (d1d1bbe).
"$PYTHON" testing/prepare_inputs.py --model bert --case 1 --variant bert-before \
  --output /tmp/bert-before-packed-ram
bash /tmp/bert-before-packed-ram/run_custom.sh

# 5a / 5b: GPT with KV cache enabled.
"$PYTHON" testing/prepare_inputs.py --model gpt --case 1 --output /tmp/gpt-cache-on
bash /tmp/gpt-cache-on/run_custom.sh

# 5b: same prompt with runtime KV caching disabled.
"$PYTHON" testing/prepare_inputs.py --model gpt --case 1 --variant gpt-no-kv \
  --output /tmp/gpt-cache-off
bash /tmp/gpt-cache-off/run_custom.sh
```

The historical BERT copy uses its matching historical testbench with added CLS/logit/prediction checks. The other variants retain their normal correctness benches. Compare cycles in the logs and confirm identical reference outputs. Cycle comparisons are simulation results, not new FPGA resource/timing measurements.


Keep this testing guide, `testing/scripts/`, and the local preparation helper outside the submission ZIP. Keep the precomputed `submission/inputs/` HEX files inside it.
