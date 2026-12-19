# SystemVerilog Deep Learning Accelerators

## Unified AI Inference Hardware Accelerator Wrapper (COL-8085)

See [`docs/models/unified_top.md`](../docs/models/unified_top.md) for full architectural specifications, memory-mapped host I/O protocols, port definitions, and hardware cycle count benchmarks.

If full-design Vivado synthesis is too slow, follow [`docs/benchmarks/synthesis_estimation.md`](../docs/benchmarks/synthesis_estimation.md) to synthesize smaller physical modules and extrapolate LUT, FF, BRAM, and DSP totals without double-counting folded transformer layers.

The synthesizable top-level wrapper [`rtl/unified_accelerator_top.sv`](rtl/unified_accelerator_top.sv) integrates all **5 course workloads** into a single master SoC accelerator:
1. **FashionMNIST 3-Layer MLP** (`model_sel = 3'b000`)
2. **Image Dataset LeNet-5 CNN** (`model_sel = 3'b001`)
3. **Audio DS-CNN-S keyword spotter** (`model_sel = 3'b010`)
4. **SST-2 Sentiment BERT Transformer** (`model_sel = 3'b011`)
5. **TinyStories GPT Autoregressive Decoder** (`model_sel = 3'b100`)

### Quickstart Simulation:
```sh
# Run any single model:
./scripts/run_unified_accelerator.sh mlp
./scripts/run_unified_accelerator.sh lenet
./scripts/run_unified_accelerator.sh audio
./scripts/run_unified_accelerator.sh bert
./scripts/run_unified_accelerator.sh gpt

# Check ordered multi-sample streams through the public wrapper CNN ports:
./scripts/run_unified_cnn_stream.sh

# Or run complete regression across all 5 models sequentially:
./scripts/run_unified_accelerator.sh all
```

---

## INT8 TinyStories GPT Autoregressive Decoder (with KV-Cache)

See [`docs/models/gpt.md`](../docs/models/gpt.md) for full architectural specifications, causal attention mathematics, hardware KV-Cache microarchitecture, cycle benchmarks, and bit-exact PyTorch verification.

`rtl/gpt_decoder_top.sv` implements an end-to-end INT8 GPT Autoregressive Decoder:

```text
Prompt Token IDs -> embedding_layer (single_token_en / full seq) -> LayerNorm -> X RAM
 -> transformer_block, CAUSAL=1 (Layer 0, layer-folded + KV-cache append) -> X RAM
 -> transformer_block, CAUSAL=1 (Layer 1, layer-folded + KV-cache append)
 -> lm_head (1x64 . 64x512 projection + streaming argmax) -> next_token_id
 -> append to token_id_mem[cur_pos + 1], loop until MAX_GEN_LEN or EOS
```

Run hardware inference & bit-exact verification on any prompt (~4s):

```sh
# Generate 5 next tokens (fluent English: "a little girl named lily")
./scripts/verify_tinystories.sh "once upon a time there was" 5
```

## INT8 BERT Transformer Encoder (SST-2 Sentiment Classification)

See [`docs/models/bert.md`](../docs/models/bert.md) for full architectural specifications, mathematical formulations, `[CLS]` last-layer optimization benchmarks, and RTL datapath details.

`rtl/bert_encoder_top.sv` implements an end-to-end INT8 BERT Transformer classifier:

```text
32 Token IDs -> embedding_layer (Token+Pos ROM) -> LayerNorm -> X RAM
 -> transformer_block, CAUSAL=0 (Layer 0, full 32 tokens) -> X RAM
 -> transformer_block, CAUSAL=0 (Layer 1, [CLS] row 0 optimization: 88.8% cycle reduction) -> cls_vec
 -> classifier_head (dual INT32 dot products) -> {logit_neg, logit_pos, prediction}
```

Run the end-to-end simulation with:

```sh
sh system_verilog/scripts/run_bert_top.sh
```

## Audio DS-CNN-S keyword spotter

See [`docs/models/audio.md`](../docs/models/audio.md) for the dataset, preprocessing,
masking, generated-memory and Python-versus-RTL validation details.

`rtl/audioCNN.sv` implements DS-CNN-S: 49×10 MFCC input, an initial 64-channel convolution, four depthwise separable blocks, global average pooling, and 12 Speech Commands logits. The top owns the layer ROMs and clip schedule; reusable rectangular, depthwise, and pointwise term modules prepare inputs for the three compute engines. Each engine reuses LeNet's `mac_tree_array` per output lane, sharing its MACs across its layers. The engines overlap different clips through bounded, reusable feature-map slots. Batch normalization is folded into exported INT8 weights. The default wrapper command packs the trained DS-CNN-S checkpoint; `AUDIO_SYNTHETIC=1` selects synthetic verification weights explicitly.

At the wrapper's 64-bit `P=8` input width, the default audio configuration is `K_PAR=16` with three clip slots. A trained four-clip Icarus sweep measured 50,161 cycles to the first result and 22,161 cycles between completed clips. See the [audio guide](../docs/models/audio.md#measured-results) for the results and [docs/benchmarks/audio_synthesis.md](../docs/benchmarks/audio_synthesis.md) for synthesis.

```sh
bash system_verilog/scripts/run_audio_cnn.sh --synthetic
python3 system_verilog/preProcess/fetch_speech_commands.py
python3 system_verilog/python/weight_gen/install_weights.py --models audio
bash system_verilog/scripts/run_audio_cnn.sh path/to/sample.wav
bash system_verilog/scripts/run_audio_throughput_sweep.sh  # trained four-clip comparison
```

## Current repository state

The optimization ideas and their origins are collected in [docs/optimizations/ideas.md](../docs/optimizations/ideas.md).
The current checkout supports per-layer `K_PAR`. LeNet and DS-CNN-S process
every weight and activation, including zeros.
The `C2_GROUP_PAR` and `FF_ACTIVATION_RAM` experiments recorded in
[the historical benchmark](../docs/benchmarks/lenet.md) are not exposed by this
checkout's LeNet RTL, so those reports must not be treated as measurements
of the current source.

The complete `rtl/lenet.sv` path is connected and its ten final logits are
validated against `python/weight_gen/gen_lenet_golden.py`.

### LeNet waveforms

The [demo guide](../demo/README.md#4-lenet-5-full-lenet) explains screenshots of a
trained LeNet run and lists the commands that write new waveforms.

Working components:

- `convLayer.sv`: parameterized convolution with internal weight/bias ROMs.
- `mlp_core.sv`: reusable single fully-connected layer.
- `post_proc.sv`: aligned int32 result, scaling, rounding and int8 saturation.
- `packedRelu.sv`: combinational `P`-lane signed ReLU.
- `pool_stream.sv`: streaming 2x2 max-pool controller used by LeNet.
- Maximum-sized ping/pong activation RAMs shared by convolution and pooling.
- Grouped final-logit storage, including configurations where `P < 10`.
- Deterministic weight generation and Python end-to-end validation.
- Optional MNIST input loading, quantization and Python-side 28x28 to 32x32
  padding.

Current limitations:

- `run_cnn.sh` uses deterministic validation weights; its logits verify RTL/Python
  equivalence, not MNIST accuracy. The separate trained demo uses MNIST weights.
- `pred_group_addr` and `pred_group_lane` encode the class with the largest
  final logit; the ten logits are also available through grouped reads.
- The deterministic `run_cnn.sh` fixture uses identity requantization;
  the trained demo passes its layer-specific shifts.
- Audio reduction is parameterized; the selected wrapper setting is `K_PAR=16` at `P=8`.
- `run_cnn.sh [P]` regenerates the LeNet golden vectors for `P` (default 16)
  and runs `tb_lenet`.

## File-by-file reference

The files below are the active LeNet path. Unless noted otherwise, interfaces
use a synchronous `clk`/`reset` and a `start`/`busy`/`done` transaction.

### Parameters and memories

| File | Inputs | Outputs / function |
|---|---|---|
| `include/lenet_params.svh` | None | Compile-time dimensions, channel counts, kernel sizes, strides and quantization constants for LeNet. |
| `rtl/packed_row_ram.sv` | Clock, write enable, row address and one `P`-lane row | Synchronous read/write activation RAM row. |
| `rtl/packed_row_rom.sv` | Clock and row address | Synchronous read-only `P`-lane weight ROM; contents are loaded from a hex file. |
| `rtl/bram.sv` | Clock, address, write controls and data | Generic synchronous block-RAM-style primitive used by older examples; it is not required by the current top-level path. |

### Active layer datapath

| File | Inputs | Outputs / function |
|---|---|---|
| `rtl/convLayer.sv` | `start`, packed input-row data/address, dimensions and weight/bias file parameters | Produces one `P`-lane group of convolution accumulations per output address, with write-enable, address, lane mask, `busy` and `done`. It owns convolution weight/bias ROM access. |
| `rtl/addBias.sv` | Convolution results and bias values | Adds the per-output-channel bias; reusable bias stage for convolution datapaths. |
| `rtl/post_proc.sv` | Signed int32 lane results, valid and scaling parameters | Applies multiplier/shift/rounding and saturates each lane to the activation width. It does not perform ReLU. |
| `rtl/packedRelu.sv` | One packed signed activation row and lane mask | Combinational elementwise ReLU across `P` lanes, preserving the mask. |
| `rtl/pool_stream.sv` | Convolution output groups and valid strobe | Streams 2x2 max-pool results into the next layer's buffer. |
| `rtl/lenet.sv` | Blocked input writes, `start`, grouped output read address | Complete FSM: input RAM, Conv1/Pool1, Conv2/Pool2, Conv3, FC1 and FC2, with ping/pong activation buffers. Returns grouped ten-logit output and `done`. |
| `rtl/mlp_core.sv` | `P`-lane grouped input, `start`, weight/bias ROM files | One reusable fully-connected layer; emits grouped output rows with `busy`/`done`. |

### Datapath building blocks and compatibility modules

| File | Role |
|---|---|
| `rtl/matmul_v2.sv` | Matrix-multiply engine: the packed/batched dense implementation. |
| `rtl/mac_array.sv` | Multiply-accumulate array building block. |
| `rtl/reluElement.sv` | Scalar ReLU helper; the active LeNet path uses `packedRelu.sv`. |
| `rtl/addBias.sv` | Bias-only helper kept separate so post-processing remains conversion/scaling only. |

### Python, scripts and verification

Weight and golden-vector generators live in `python/weight_gen/`; input
preparation and validation scripts stay in `python/`. Generated ROMs go to one
folder per model under `mem/` (ignored by Git): `mem/mlp/`, `mem/lenet/`
(trained ROMs in `mem/lenet/trained/`), `mem/audio/`, `mem/bert/`, `mem/gpt/`,
`mem/blocks/<block>/` for the transformer unit tests, and `mem/demo/` for the
demo testbenches.

| File | Purpose |
|---|---|
| `python/weight_gen/gen_lenet_golden.py` | Generates deterministic layer weights, packed ROM hex files, a prepared input image and golden final logits; supports `--p` and optional MNIST loading. |
| `python/weight_gen/gen_conv1_golden.py` | Generates the standalone Conv1 reference vectors. |
| `tb/tb_lenet.sv` | Authoritative end-to-end testbench; loads generated files and compares every final logit. |
| `tb/tb_lenet_stages.sv` | Stage-level LeNet/ping-pong diagnostic testbench. |
| `tb/tb_lenet_conv1.sv` | Conv1-only integration testbench. |
| `tb/tb_conv_layer.sv`, `tb/tb_mlp.sv`, `tb/tb_matmul.sv`, `tb/tb_packed_activations.sv` | Unit tests for individual layers and datapath helpers. |
| `scripts/` | Convenience compile/run scripts for the corresponding legacy or unit test. |

## Data layout and memories

Activations use HWC order with channels grouped into `P` lanes:

```text
groups  = ceil(channels / P)
address = ((y * width + x) * groups) + channel_group
```

Unused lanes in a final partial group are disabled by its mask. RAM and ROM
reads are synchronous with one clock of latency.

Weights are ordinary tensors conceptually. The Python converter creates wide
hardware ROM rows containing `P` adjacent output-channel weights:

```text
normal weights/checkpoint -> Python converter -> generated packed .hex ROMs
```

Packing is an internal memory implementation detail; users should not manually
pack model weights.

## End-to-end test commands

### Conv1/Conv2 streaming overlap regression

```bash
bash system_verilog/scripts/run_lenet_pipeline.sh 8 5
bash system_verilog/scripts/run_lenet_pipeline.sh 8 5 5 8 5
bash system_verilog/scripts/run_lenet_pipeline.sh 8 8 8 8 8
```

This generates two different image fixtures with one set of weights, puts both
images in the pipeline, checks both pooled maps and logits in RTL, checks the
transcript with Python, and prints first-image latency and A→B completion
spacing. Run from the repository root. The strategy and buffer-bank schedule
are documented in [the pipeline benchmark](../docs/benchmarks/lenet.md#pipeline-overlap-conv1-and-conv2).
Arguments 3–5 select the Conv1/Conv2/Conv3 reduction factors separately.
For the continuous image queue, packed activation memories, sustained-stream
regression, and current synthesis comparisons, see
[docs/models/lenet.md](../docs/models/lenet.md). This
sweep uses separate random-weight Python goldens for each reduction layout.

### Trained MNIST weights and a custom image

`python/weight_gen/train_lenet.py` trains the RTL's 6→16→120→84→10 LeNet shape on MNIST in
plain FP32. `quantize_cnn.py` converts the checkpoint to INT8 with power-of-two scales, and
`install_weights.py` writes the packed INT8/INT32 ROM files. The trained checkpoint is in
`checkpoints/`, so only the export is needed. It requires PyTorch and NumPy; the image demo
also requires Pillow. From the repository root:

```bash
python3 system_verilog/python/weight_gen/install_weights.py --models lenet
bash system_verilog/scripts/run_lenet_image.sh path/to/your-digit.png
bash system_verilog/scripts/run_lenet_image.sh path/to/digit-A.png path/to/digit-B.png
```

On the MNIST test set the FP32 model scores 98.77% and the INT8 model
**98.79%** (9,879/10,000). The demo runs the exported ROMs in Icarus and prints all ten RTL logits and the
predicted digit, after checking them against an independent integer Python
model. It accepts any number of images and also reports the first-image latency
and the spacing between results: **9,148 cycles**, then one result every
**4,176 cycles**, at `P=8`, `K_PAR=5/8/3` and three image slots. The ROMs
are written to `system_verilog/mem/lenet/trained/p8_k5_8_3/` (ignored
by Git). `LENET_ROM_DIR` selects another compatible ROM directory.

The trained model uses post-processing shifts C1=6, C2=9, C3=9, FC1=9. They
are explicit `lenet` parameters; the random-vector regressions use shift 0.

Run these commands from the repository root. Always use the same `P` for the
Python generator and testbench compilation.

### `P=16`

```bash
python3 system_verilog/python/weight_gen/gen_lenet_golden.py --p 16

iverilog -g2012 -s tb_lenet -Ptb_lenet.P=16 \
  -I system_verilog/include \
  -o /tmp/tb_lenet_p16.vvp \
  system_verilog/tb/tb_lenet.sv \
  system_verilog/rtl/*.sv

vvp /tmp/tb_lenet_p16.vvp
```

Expected:

```text
PASS LeNet final logits (6054 cycles)
```

### `P=1`

```bash
python3 system_verilog/python/weight_gen/gen_lenet_golden.py --p 1

iverilog -g2012 -s tb_lenet -Ptb_lenet.P=1 \
  -I system_verilog/include \
  -o /tmp/tb_lenet_p1.vvp \
  system_verilog/tb/tb_lenet.sv \
  system_verilog/rtl/*.sv

vvp /tmp/tb_lenet_p1.vvp
```

`P=1` requires far more cycles and much longer Icarus wall-clock time. The
testbench prints FSM transitions so it does not look stalled. `-s tb_lenet` is
important; otherwise unrelated testbench modules can become additional tops.

### MNIST input

Padding and quantization are performed in Python. The RTL receives an already
prepared 32x32 signed-int8 tensor.

```bash
python3 system_verilog/python/weight_gen/gen_lenet_golden.py \
  --p 16 --mnist-root ./data --index 0 --download
```

This requires `torchvision`. Omit `--download` if MNIST already exists, then
compile and run using the matching `P` command above.

## Other tests

The **systolic Conv2 experiment was rejected and its code reverted** because it
lowered projected whole-chip LeNet throughput. Fresh matched full-top Vivado
synthesis and 12-image RTL simulation gave:

| Metric | Original vector Conv2 | Rejected 4×16 systolic Conv2 |
|---|---:|---:|
| First-image cycles | 9,148 | 12,238 |
| Sustained cycles/image | 4,176 | 4,655 |
| Post-synthesis estimated Fmax | 168.55 MHz | 168.55 MHz |
| Resource-feasible chip copies | 98 | 99 |
| Projected whole-chip images/s at estimated Fmax | 3,955,408 | 3,584,604 |

The extra copy did not offset the slower interval: **chip throughput fell 9.37%**.
These are resource-based projections using single-copy synthesis timing, not routed
multicopy measurements. The original vector implementation is restored. Measurements,
resource reports, research readings and archived experimental source are retained in
[docs/optimizations/systolic_experiment.md](../docs/optimizations/systolic_experiment.md).

```bash
cd system_verilog
./scripts/run_matmul.sh 16
./scripts/run_mlp.sh 16
./scripts/run_conv_layer.sh
./scripts/run_packed_activations.sh
```

Other testbenches are under `tb/`. Some older layer tests predate the current
self-contained weight-ROM interfaces; `tb_lenet.sv` is the authoritative
integration test.
