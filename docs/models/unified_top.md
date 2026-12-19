# COL-8085 Unified AI Inference Hardware Accelerator Wrapper

This directory contains the synthesizable SystemVerilog implementation of the **Unified AI Inference Hardware Accelerator Wrapper** ([unified_accelerator_top.sv](../../system_verilog/rtl/unified_accelerator_top.sv)). The wrapper integrates all five neural network benchmarks specified in the COL-8085 curriculum into a single accelerator IP.

---

## 1. Supported Neural Network Workloads

| `model_sel` | Workload | Dataset / Domain | Architecture Highlights | Primary Output |
| :---: | :--- | :--- | :--- | :--- |
| `3'b000` | **MLP** | FashionMNIST | $784 \to 256 \to 128 \to 10$, ReLU activations, `P` lanes | 10 Logits & Argmax Class (`pred_class`) |
| `3'b001` | **CNN (Image)** | LeNet-5 (Images) | Conv2D $\to$ MaxPool $\to$ Conv2D $\to$ MaxPool $\to$ Dense layers | 10 Logits & Argmax Class (`pred_class`) |
| `3'b010` | **CNN (Audio)** | DS-CNN-S | $49 \times 10$ MFCC $\to$ Conv $\to$ 4 depthwise separable blocks $\to$ global average pool | 12 Logits & Argmax Class (`pred_class`) |
| `3'b011` | **BERT** | SST-2 Sentiment | Bidirectional Transformer Encoder ($N=32, d=64, 4$ heads), QKV MatMul, Softmax, FFN | Binary Sentiment Logits & Class ($0=\text{Neg}, 1=\text{Pos}$) |
| `3'b100` | **GPT** | TinyStories Language Model | Autoregressive Decoder ($N=32, d=64, V=512$, Causal Mask, KV-Cache) | Generated Next-Token Stream (`gen_token_ids`) |

---

## 2. Top-Level Port Architecture

The accelerator exposes a standard memory-mapped host interface with a configurable packed input bus. The default has 8 lanes of signed INT8 data (64 bits, `P=8`).

Two parameters set the lanes. `P` sets the input bus plus MLP, LeNet and AudioCNN (default 8). `TRANSFORMER_P` sets the lanes inside BERT and GPT (default 16, the better point in [the transformer benchmark](../benchmarks/transformers.md)). BERT and GPT inputs still arrive over the `P`-lane bus. The runner reads both from the environment and repacks each model's tables into `mem/{mlp,lenet,bert,gpt}_unified`:

```bash
P=16 TRANSFORMER_P=8 ./system_verilog/scripts/run_unified_accelerator.sh bert
```

```
                         +-----------------------------------------------+
                         |          unified_accelerator_top              |
                         |                                               |
  clk, reset ------------>                                               |
  start ----------------->                                    done ----->
  result_ready ---------->                         result_valid ----->
                                                    input_ready ----->
                                                      result_id ----->
  model_sel [2:0] ------->                                    busy ----->
  param_0, param_1 ------>                                               |
                         |   Demux               Submodules       Mux    |
  in_addr [15:0] -------->    |----> MLP Net        --------|      |----> out_logits [P-1:0][31:0]
  in_data [P-1:0][7:0] -->    |----> LeNet CNN      --------|      |----> pred_class [15:0]
  in_mask [P-1:0] ------->    |----> Audio CNN      --------|      |----> gen_token_ids [31:0][15:0]
  in_we ----------------->    |----> BERT SST-2     --------|      |----> gen_tokens_count [15:0]
                         |    |----> GPT Decoder    --------|      |----> total_cycles [63:0]
                         +-----------------------------------------------+
```

### Signal Definitions

| Signal | Direction | Width | Description |
| :--- | :---: | :---: | :--- |
| `clk` | Input | 1 | Master positive-edge system clock |
| `reset` | Input | 1 | Synchronous active-high reset |
| `start` | Input | 1 | Pulsed with `input_ready` high to admit one CNN sample, or to launch another model |
| `model_sel` | Input | 3 | Selects target workload (`000`: MLP, `001`: LeNet, `010`: AudioCNN, `011`: BERT, `100`: GPT) |
| `param_0` | Input | 16 | Optional workload parameter (e.g. GPT prompt length $T_{\text{prompt}}$) |
| `param_1` | Input | 16 | Optional workload parameter (e.g. GPT total generation sequence limit $T_{\text{max}}$) |
| `in_addr` | Input | 16 | Input row/token index buffer address |
| `in_data` | Input | 64 (8$\times$8) by default | `P` packed signed INT8 input bytes per cycle |
| `in_mask` | Input | `P` | Byte-write enable strobe (1 bit per byte) |
| `in_we` | Input | 1 | Host input write enable |
| `input_ready` | Output | 1 | Selected CNN has a free input slot; the host may fill it and pulse `start` |
| `result_valid` | Output | 1 | Selected CNN has an ordered result available; remains high until accepted |
| `result_ready` | Input | 1 | Accept the CNN result on a rising clock edge while `result_valid` is high |
| `result_id` | Output | 32 | Selected CNN's monotonically increasing sample ID, reset to zero |
| `done` | Output | 1 | For CNNs, high on `result_valid && result_ready`; other models retain their completion pulse |
| `busy` | Output | 1 | High while any CNN slot is occupied or another model is running; `input_ready` may also be high |
| `pred_class` | Output | 16 | Hardware-calculated Argmax predicted class label |
| `out_logits` | Output | P$\times$32 | Packed signed INT32 logits; use `out_logits_mask` and `out_group_addr` |
| `gen_token_ids`| Output | 32$\times$16 | Autoregressively generated token IDs (GPT workload) |
| `gen_tokens_count` | Output | 16 | Total tokens present in generated buffer |
| `total_cycles` | Output | 64 | For CNNs, elapsed cycles since this result's accepted `start`; for other models, the legacy execution count |

---

## 3. Workload Data Ingestion Protocols

### 3.1 FashionMNIST MLP (`model_sel = 3'b000`)
- **Input Dimensions:** 784 pixels ($28 \times 28$).
- **Bus Transfers:** `ceil(784/P)` rows of `P` bytes; 98 rows at the default `P=8`.
- **Write Sequence:** Host drives `in_addr = 0..rows-1`, `in_data = img[r]`, `in_we = 1`.
- **Trigger:** Host pulses `start = 1`.

### 3.2 LeNet-5 Image CNN (`model_sel = 3'b001`)
- **Input Dimensions:** 1024 pixels ($32 \times 32 \times 1$).
- **Bus Transfers:** `ceil(1024/P)` rows of `P` bytes; 128 rows at the default `P=8`.
- **Write Sequence:** Host drives `in_addr = 0..rows-1`, `in_data = img[r]`, `in_we = 1`.
- **Trigger:** Host pulses `start = 1` with `input_ready = 1`. LeNet can accept another image while earlier images compute, up to its reusable slot limit.

### 3.3 Audio DS-CNN-S (`model_sel = 3'b010`)
- **Paper and dataset:** [Hello Edge DS-CNN-S](https://arxiv.org/abs/1711.07128), Speech Commands V1, 12 classes.
- **Software preprocessing:** 16 kHz mono WAV to 49×10 MFCC, signed INT8, via [preprocess_audio.py](../../system_verilog/preProcess/preprocess_audio.py).
- **Bus transfers:** `ceil(490/P)` packed rows; at the default `P=8`, 62 rows.
- **Write sequence:** Host writes each row at `in_addr=0..61`, with a valid-byte mask on the final row, then pulses `start` while `input_ready=1`. AudioCNN can accept a later clip while earlier clips compute.
- **Output:** 12 signed INT32 logits and argmax class. The unified runner packs the trained DS-CNN-S checkpoint; `AUDIO_SYNTHETIC=1` selects an explicit deterministic fixture.

Both CNNs use bounded slot rings (`LENET_IMAGE_SLOTS=2` and `AUDIO_IMAGE_SLOTS=3` by default). Audio uses `AUDIO_K_PAR=16` at the wrapper's `P=8` default; the [audio throughput sweep](audio.md#throughput-sweep) explains this selection. Keep `model_sel` on the active CNN until its stream drains. A full ring lowers `input_ready`; it does not cap the total number of samples. Results remain ordered. Read the logits, class, and `result_id` while `result_valid=1`, then assert `result_ready` to release that slot. The wrapper holds the result under backpressure. It does not mix the two CNN workloads concurrently.

The focused wrapper regression at `P=8` sent three inputs through each CNN with the default slot counts and held each result for 20 cycles before acceptance. It checked IDs, every logit, argmax, per-result cycle tags, and output stability. LeNet's observed first latency and first completion gap were **10,343 and 6,112 cycles**. The LeNet stream was compared with a single-image P=8 wrapper reference; the audio stream was compared with the exported integer reference. These are functional Icarus cycle measurements, not FPGA timing. Standalone, without output stalls, audio gives its first result after 50,161 cycles and later results every 22,161. This focused regression covers the two CNN modes; the other three modes were not rerun at P=8.

### 3.4 BERT SST-2 Sentiment (`model_sel = 3'b011`)
- **Input Dimensions:** 32 sequence token IDs.
- **Bus Transfers:** 64 bytes, two per token, so `ceil(64/P)` rows; 8 rows at the default `P=8`.
- **Write Sequence:** Byte `in_addr*P + lane` goes to token `byte/2`: even bytes hold `tok[7:0]`, odd bytes hold `tok[10:8]`. Drive `in_we = 1` with `in_mask` set for the bytes to write.
- **Trigger:** Host pulses `start = 1`.

### 3.5 TinyStories GPT Generative Decoder (`model_sel = 3'b100`)
- **Input Dimensions:** Variable prompt length $T_{\text{prompt}} \le 32$.
- **Parameters:** `param_0 = prompt_len`, `param_1 = max_tokens`.
- **Write Sequence:** Same byte layout as BERT, with `tok[8:0]`, for tokens `0..prompt_len-1`.
- **Trigger:** Host pulses `start = 1`. The hardware iteratively runs autoregressive decode steps with KV-caching until `max_tokens` is reached or an `<eos>` token is sampled.

---

## 4. Verification and Benchmark Results

Measured on 2026-12-19 with the weights in `submission/`, at the defaults (`P=8`, `TRANSFORMER_P=16`). LeNet-5 here uses the wrapper's defaults, two slots and `K_PAR=5`; the report's 9,148 cycles are for the standalone three-slot 5/8/3 configuration.

| Model | Target Dataset | Status | Latency (Clock Cycles) | Golden Hardware Output |
| :--- | :--- | :---: | :---: | :--- |
| **MLP** | FashionMNIST | **PASS** | 29,481 cycles | Class `9` (Ankle boot), Logit: `+9681` |
| **LeNet-5** | MNIST | **PASS** | 10,324 cycles | Class `7` (digit 7), Logit: `+12715` |
| **Audio DS-CNN-S** | Speech Commands V1 | **PASS** | 50,162 cycles | Class `0` (yes) |
| **BERT** | SST-2 Sentiment | **PASS** | 58,149 cycles | Class `1` (Positive), Logits: `[-26498, 26037]` |
| **GPT** | TinyStories LM | **PASS** | 44,887 cycles | Generated 5 tokens: `[9, 40, 53, 66, 26]` ("a little girl named lily") |

---

## 5. Execution Guide

To simulate the unified accelerator wrapper on any workload:

```bash
# 1. Simulate an individual workload:
./system_verilog/scripts/run_unified_accelerator.sh mlp
./system_verilog/scripts/run_unified_accelerator.sh lenet
./system_verilog/scripts/run_unified_accelerator.sh audio
./system_verilog/scripts/run_unified_accelerator.sh bert
./system_verilog/scripts/run_unified_accelerator.sh gpt

# Exercise both CNNs through the wrapper with three samples each:
./system_verilog/scripts/run_unified_cnn_stream.sh

# 2. Run the complete sequential regression across all 5 models:
./system_verilog/scripts/run_unified_accelerator.sh all
```

---

## 6. How to Provide Custom Inputs

Custom inputs can be supplied either **directly from the CLI** or **via the hardware bus protocol in RTL / testbenches**:

### 6.1 CLI / Script Invocation with Custom Inputs

The runner script [`run_unified_accelerator.sh`](../../system_verilog/scripts/run_unified_accelerator.sh) supports passing custom hex files and runtime parameters:

```bash
# FashionMNIST MLP with a custom image:
./system_verilog/scripts/run_unified_accelerator.sh mlp path/to/my_image.hex

# LeNet-5 CNN with a custom 32x32 image:
./system_verilog/scripts/run_unified_accelerator.sh lenet path/to/my_lenet_input.hex

# Audio DS-CNN-S with a custom packed 49×10 MFCC input:
./system_verilog/scripts/run_unified_accelerator.sh audio path/to/my_mfcc.hex

# BERT with custom token sequence:
./system_verilog/scripts/run_unified_accelerator.sh bert path/to/my_tokens.mem

# GPT with custom prompt and sequence length (prompt_len=8, total_tokens=16):
./system_verilog/scripts/run_unified_accelerator.sh gpt path/to/prompt.mem 8 16
```

### 6.2 Preprocessing Raw Inputs into Hardware Formats

| Workload | Raw Input Type | Preprocessor Command | Generated Output |
| :--- | :--- | :--- | :--- |
| **Audio CNN** | 16 kHz Mono WAV | `python3 system_verilog/preProcess/preprocess_audio.py <audio.wav> --output <out.hex>` | 62 rows at P=8 for a 49×10 signed INT8 MFCC input |
| **GPT LM** | Text Prompt String | `python3 system_verilog/python/verify_tinystories.py --prompt "your text here" --gen-tokens 5` | Tokenized prompt IDs (`mem/gpt/prompt_tokens.mem`) |
| **BERT** | Sentence String | `python3 system_verilog/preProcess/preprocess_text.py --text "your text here" --out-dir system_verilog/mem/bert` | 32 token IDs (`mem/bert/input_tokens.mem`) |
| **MLP / LeNet** | Image / NumPy | `python3 system_verilog/python/weight_gen/export_mlp_tables.py` | Packed hex words, repacked for `P` by the runner |

### 6.3 Hardware Bus Protocol (RTL / Testbench Integration)

For either CNN, keep `model_sel` fixed for the stream and use this handshake:

```systemverilog
model_sel = 3'b010; // 1=LeNet, 2=AudioCNN
result_ready = 0;
while (!input_ready) @(negedge clk);
for (int r = 0; r < NUM_ROWS; r++) begin
    @(negedge clk);
    in_we   = 1'b1;
    in_addr = r;
    in_mask = row_mask[r]; // mask the unused bytes in the last audio row
    in_data = my_data_row[r];
end
@(negedge clk);
in_we = 1'b0;
start = 1'b1;
@(negedge clk);
start = 1'b0;

// Another sample may be loaded as soon as input_ready rises, even with busy=1.
while (!result_valid) @(negedge clk);
// Read result_id, pred_class, and all out_logits groups while valid is held.
result_ready = 1'b1; // done is high during this handshake
@(negedge clk);
result_ready = 1'b0;
```

For MLP, BERT, and GPT, `start` and `done` retain their original single-request behavior; `result_ready` does not hold their outputs. The focused [`run_unified_cnn_stream.sh`](../../system_verilog/scripts/run_unified_cnn_stream.sh) regression checks three ordered results per CNN, output stalls, IDs, logits, and overlap through these public ports.
