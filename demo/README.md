# Module demo testbenches (matmul, MLP, LeNet)

Each module has its own testbench, run on trained weights:

- matmul and the MLP use the **trained FashionMNIST MLP** (784 → 256 → 128 → 10,
  int8 weights and activations, int32 accumulators, 89.75% int8 test accuracy).
- LeNet uses the **trained MNIST LeNet-5** (`train_lenet.py`, 98.79% int8 test
  accuracy on all 10,000 test images).

Every hardware output is compared with a python integer model that does exactly the
same arithmetic as the hardware, so the results must match bit for bit. Simulation
uses Icarus Verilog and the waveforms are viewed in GTKWave.

## Summary

| testbench | module | data | result |
|---|---|---|---|
| `tb/tb_demo_matmul.sv` | `matmul_v2`, P=4 | A = FC2 outputs of 4 test images (4×128), B = trained FC3 weights (128×10) | 40/40 values of C match python; argmax(C + bias) = true label for 4/4 rows. 1545 cycles |
| `tb/tb_demo_mlp_layer.sv` | `mlp_core`, P=16 | trained FC2 layer: 256 → 128, bias, requant (M=26331, S=24), ReLU. Input = real FC1 outputs of 4 images | 512/512 neurons match (int32 before requant and int8 after), 2059 cycles per image |
| `tb/tb_demo_mlp_net.sv` | `mlp_net`, P=16 | full trained network, 4 test images | h1 (256), h2 (128) and the 10 logits match python for every image; 4/4 classified correctly; 14759 cycles per image |
| `tb/tb_demo_lenet.sv` | `lenet`, P=8, conv K_PAR 5/8/3 | trained LeNet-5, 4 MNIST test digits streamed back to back | all Pool1 words (784), Pool2 words (200), Conv3 (480), FC1 (336) values and logits match Python; 4/4 digits correct; first digit 9,149 cycles, then one every 4,176 cycles |

The same testbenches also pass at other P values: matmul P=16, mlp_layer P=8,
mlp_net P=4, 8 and 16.

The 4 MLP test images are the first images of four different classes in the
FashionMNIST test set:

| image | test index | label | python prediction | python logits (int32) |
|---|---|---|---|---|
| 0 | 0 | 9 Ankle boot | 9 | −9701 −6876 −13155 −11400 −13398 −2509 −10668 3031 −11350 **9681** |
| 1 | 1 | 2 Pullover | 2 | −990 −19036 **9456** −10520 2783 −14940 561 −17754 −13969 −13087 |
| 2 | 2 | 1 Trouser | 1 | −1458 **19348** −10754 −2897 −6750 −28840 −7789 −33853 −14957 −20493 |
| 3 | 4 | 6 Shirt | 6 | 2863 −13625 −2228 −5723 −2478 −10476 **5557** −18647 −10224 −11103 |

The 4 LeNet digits are the first four MNIST test images (test index 0–3), which
happen to be four different digits:

| image | label | python prediction | python logits (int32) |
|---|---|---|---|
| 0 | 7 | 7 | −7157 −4168 334 −2449 −4648 −6299 −19370 **12715** −2584 420 |
| 1 | 2 | 2 | −3129 2340 **13928** −1854 −2557 −9455 −4126 −5039 1783 −8707 |
| 2 | 1 | 1 | −3571 **8837** −1156 −2934 −1007 −5337 −4181 −656 −1903 −3078 |
| 3 | 0 | 0 | **11176** −12489 371 −7824 −6183 −2861 1265 −5555 −2551 −386 |

### What to look for

1. In the screenshots, the mismatch counters stay at 0 and the "correct" signal is high
   after every result.
2. The values in the zoomed screenshots match the python numbers given in the
   sections below.
3. The cycle counts match the formula in [Cycle counts](#cycle-counts).

## Models and accuracy

### MLP: fully connected network on FashionMNIST

- **Task.** FashionMNIST: 28×28 grayscale images of clothing in 10 classes (T-shirt/top,
  Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). It has
  60,000 training and 10,000 test images.
- **Network.** A 3-layer multilayer perceptron (fully connected), 784 → 256 → 128 → 10:

  | layer | shape | activation | parameters |
  |---|---|---|---|
  | FC1 | 784 → 256 | ReLU | 200,960 |
  | FC2 | 256 → 128 | ReLU | 32,896 |
  | FC3 | 128 → 10 | none (logits) | 1,290 |
  | total | | | 235,146 |

  The input is the 28×28 image flattened to 784 values. The predicted class is the
  argmax of the 10 logits.
- **Training.** In float32 (`export_mlp_tables.py`, same as the original `train.py`):
  Adam, learning rate 1e-3 with cosine decay, batch 128, 20 epochs, seed 0. The inputs
  are the quantized pixels / 127, so training sees exactly the values the hardware gets.
- **Quantization.** Post-training quantization of the trained float model:
  - inputs: pixels → 0..127;
  - weights: int8, one symmetric scale per layer;
  - biases: int32;
  - hidden activations: int8, with scales calibrated on 10,000 training images
    (99.99th percentile);
  - requant after FC1/FC2: y = (acc × M + 2^(S−1)) >> S, clamped to 0..127 (this
    includes the ReLU), with M=24639, S=25 for FC1 and M=26331, S=24 for FC2;
  - FC3 outputs the raw int32 accumulators as logits.

### LeNet-5 on MNIST

- **Task.** MNIST handwritten digits 0–9, 28×28 grayscale (60,000 train / 10,000 test).
  The pixels are scaled to 0..15 and padded to 32×32.
- **Network.** Conv1 5×5×6 → pool → Conv2 5×5×16 → pool → Conv3 5×5×120 → FC1 84 →
  FC2 10, with ReLU after every layer except FC2. It has 61,706 parameters. See section
  4 for the layer table.
- **Training.** `train_lenet.py` trains it in plain float32, with no rounding, shifts or
  clamping: Adam, learning rate 0.001, batch 128, 5 epochs, seed 2026.
- **Quantization.** `quantize_cnn.py` converts the trained model. Every scale is a power of
  two, so the hardware only shifts:
  - weights are rounded to int8, and each layer uses the scale with the smallest squared error;
  - activation scales are chosen the same way, on 5,000 training images;
  - the resulting Conv1/Conv2/Conv3/FC1 shifts are 6/9/9/9, with rounding and a clamp to 0..127.

### Test accuracy (all 10,000 test images)

| model | float32 | int8 (the hardware) | 4 demo images |
|---|---|---|---|
| MLP, FashionMNIST | 89.69% (the model it is quantized from) | **89.75%** (post-training quantized; predictions differ from float on 44 images) | 4/4 correct, float and int8 |
| LeNet-5, MNIST | 98.77% (the model it is quantized from) | **98.79%** (post-training quantized; predictions differ from float on 4 images) | 4/4 correct, float and int8 |

These are the weights in `submission/`, and the demos and screenshots use them too.

- **MLP:** quantization changes 44 of 10,000 predictions and leaves accuracy about the same.
- **LeNet:** quantization changes 4 of 10,000 predictions and leaves accuracy about the same.
- **What the testbenches show:** the hardware computes exactly the int8 models, bit for
  bit. So the int8 column is also the hardware's accuracy.

## Running

```sh
sh demo/run_demo.sh all   # or: matmul [P] | mlp_layer [P] | mlp_net [P] | lenet | lenet_pipeline
```

- Export the weights first with
  [`install_weights.py`](../system_verilog/python/weight_gen/install_weights.py). The first
  run creates the test vectors in `system_verilog/mem/demo/` with `gen_demo_vectors.py` (MLP
  and matmul) and `gen_cnn_demo_vectors.py` (LeNet).
- Each run writes `demo/waves/*.fst` and `demo/logs/*.log`. A log that ends in `PASS`
  had no mismatches.
- `lenet` uses two image slots, as in the screenshots; `lenet_pipeline` uses three.
- To open a trace with a saved layout, run this from `system_verilog/`:
  `gtkwave ../demo/waves/mlp_net_p16.fst ../demo/gtkw/mlp_net_layers.gtkw`

### Waveforms of the full models

With `WAVE=1`, these scripts also write a waveform. They need the exported weights
([`install_weights.py`](../system_verilog/python/weight_gen/install_weights.py)). Run them
from the repository root:

| model | command | layout |
|---|---|---|
| LeNet | `WAVE=1 TRAINED=1 C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 RESULT_DIR=system_verilog/out/lenet_stream bash system_verilog/scripts/run_lenet_stream.sh 8 8 3 4` | `gtkw/lenet_sweep.gtkw` |
| DS-CNN-S | `WAVE=1 bash system_verilog/scripts/run_audio_throughput_sweep.sh submission/03_DSCNN_SpeechCommands/Miscellaneous/clips/{yes,no,on,off}/*.wav` | `gtkw/audio_stream.gtkw` |
| All five, unified top | `WAVE=1 bash system_verilog/scripts/run_unified_accelerator.sh all` | `gtkw/unified_all.gtkw` |

The first two write `stream.fst` in a folder per configuration under `system_verilog/out/`; the
unified run writes `demo/waves/unified_all_p8.fst`. Open a trace with
`gtkwave <trace.fst> demo/gtkw/<layout>.gtkw`.

| path | content |
|---|---|
| `screenshots/` | the screenshots explained below |
| `run_demo.sh`, `tb/` | the four module testbenches and their run script |
| `gtkw/` | GTKWave layouts and state names |
| `rtl_before/`, `tb/tb_demo_bert_before.sv` | earlier BERT RTL and its testbench, used by the [before/after comparison](../testing/README.md#optional-transformer-comparisons-on-your-local-machine) |
| `DEMO_SCENARIOS_SHEET.md` | list of demo scenarios |

Reading the waveforms:

- One clock cycle is 10 ns.
- Signed values are shown in decimal.
- `XXX` (red) means the value has not been written yet. It appears before the first
  result.
- Signal names in plain words, such as "k step" or "acc lane 0", are testbench probes of
  internal signals of the module.

---

## 1. matmul

C = A × B with A = 4×128 (FC2 outputs h2 of the 4 images) and B = 128×10 (trained FC3
weights). With P=4, each row of C is computed in 3 column groups: columns 0–3, 4–7 and
8–9. The last group has only 2 valid columns, so its mask is `0011`.

For every A value, the engine reads one packed word of 4 weights and does 4 MACs in
parallel.

A useful cross-check: C + FC3 bias equals the logits. For example,
C[0][9] = 9934 and bias[9] = −253, so logit 9 = 9681, the same value `mlp_net` produces.

### 01_overview_dense.png: whole dense run

![](screenshots/matmul/01_overview_dense.png)

- `a_row` goes 0 → 3. Each row takes the same time (~385 cycles = 3 groups × 128 + overhead).
- "column group" cycles 0 → 4 → 8 in every row.
- `c_group_valid` pulses 12 times (4 rows × 3 groups).
- `c_group_mask` is `1111`, `1111`, `0011` in every row.
- After each row, the checker shows predicted class = true label: 9, 2, 1, 6.
- "outputs checked" climbs to 40. "mismatches" stays 0.
- `done` rises at 15.5 µs, after 1545 cycles.

### 02_datapath_dense.png: first cycles, dense

![](screenshots/matmul/02_datapath_dense.png)

- `start` pulses. The FSM goes IDLE → ROW → ISSUE.
- In ISSUE, "k step", `a_addr` and `b_addr` count 0, 1, 2, … together.
- "A value" includes zeros (k = 2 to 6, …). These still occupy a MAC cycle.
- W lanes 0–3 are the 4 trained FC3 weights of row k.
- `mac_en` rises two cycles after the first request, because of the memory read and the
  pipeline register. `mac_first` marks the first term, where the accumulator is loaded
  instead of added.
- The accumulator checks by hand:
  - 11 × 21 = **231**
  - 231 + 5 × (−6) = **201**
  - k = 2 to 6 have A = 0, so acc stays 201
  - 201 + 10 × 21 = **411**

### 03_group_output.png: end of the first column group

![](screenshots/matmul/03_group_output.png)

- "k step" reaches 127, the last value of row 0. It then restarts at 0, and
  "column group" changes 0 → 4.
- The final accumulator values of group 0 come out on `c_group_valid` with row 0, base
  column 0 and mask `1111`.
- C lanes = **−9592, −6699, −13293, −11559**, the same as python's C[0][0..3].
- `mac_first` restarts the accumulators for columns 4–7.

### 04_row_result.png: last group of row 0 and the checker

![](screenshots/matmul/04_row_result.png)

- The group with base column 8 has mask `0011`. Only lanes 0 and 1 are valid:
  C[0][8] = **−11354** and C[0][9] = **9934**. Lanes 2 and 3 are padding.
- The FSM then goes through ROW, and `a_row` becomes 1.
- The checker adds the FC3 bias and takes the argmax: predicted class **9** = true label
  **9**, so "prediction correct" goes high.

---

## 2. MLP layer: `mlp_core` as the trained FC2 layer

What the layer computes:

- raw = h1 · W2 + b2 (int32)
- h2 = ReLU(clamp((raw × 26331 + 2²³) >> 24)) (int8)

How the hardware does it:

1. The 256 inputs are written into the layer's input RAM as 16 words of 16 values each.
2. The internal matmul computes the 128 outputs in 8 groups of 16 neurons. Each group
   takes 256 cycles.
3. Each finished group goes through the bias add, requant and ReLU pipeline and is
   written out.

### 01_overview.png: 4 images

![](screenshots/mlp_layer/01_overview.png)

- For each image there are 16 `in_group_we` writes (the h1 load), then `start`.
- "neuron group base" steps 0, 16, …, 112: 8 groups of 16 neurons.
- There are 8 `out_group_we` pulses (`out_group_addr` 0–7), then `done`.
- Each image takes 2059 cycles (~20.6 µs).
- "neurons checked" climbs to 512 (4 × 128). "mismatches" stays 0.
- "group matches python" is high after every output write.

### 02_load_and_mac.png: input load and the MAC array

![](screenshots/mlp_layer/02_load_and_mac.png)

- `in_group_we` is high for 16 cycles, while `in_group_addr` goes 0 → 15.
- h1 lanes 0–3 show the first 4 of the 16 values in each word.
- After `start`, the FSM goes ROW → ISSUE.
- "x = h1[k]" walks through the h1 values in order: 33, 15, 33, 0, …
- W2 lanes 0–3 are the trained weights of neurons 0–3.
- The accumulator checks by hand: acc lane 0 = 33 × 38 = **1254**, then
  1254 + 15 × 5 = **1329**.

### 03_bias_requant_relu.png: first output group

![](screenshots/mlp_layer/03_bias_requant_relu.png)

- "k step" ends at 255, so all 256 inputs are used. "matmul group done" pulses, and
  the next group (base 16) starts with `mac_first`.
- 5 cycles later, `out_group_we` writes group 0. The pipeline is: bias read → bias add →
  multiply → round and shift → output register.
- The table below checks each lane: raw = acc + bias, then h2 = round(raw × 26331 / 2²⁴),
  clamped to 0..127.

| lane | raw | raw × 26331 / 2²⁴ | h2 | python |
|---|---|---|---|---|
| 0 | 7083 | 11.1 | 11 | 11 |
| 1 | 3355 | 5.3 | 5 | 5 |
| 2 | −6691 | −10.5 | **0** (ReLU) | 0 |
| 3 | 254 | 0.4 | 0 | 0 |

- "h2 written" and "expected" are latched at the write, so they show the same group.
  They are equal, and "group matches python" goes high.

---

## 3. MLP net: full `mlp_net`

The network is three `mlp_core` layers in a chain, controlled by a small FSM:

- FC1: 784 → 256, with ReLU
- FC2: 256 → 128, with ReLU
- FC3: 128 → 10 logits

The FSM goes IDLE → L0_START → L0_RUN → L1_START → L1_RUN → L2_START → L2_RUN → DONE.

Each layer writes its outputs straight into the input RAM of the next layer. FC3's
logits are stored in `mlp_net`, and the argmax over the 10 logits gives `pred_class`.

### 01_overview_4_images.png: 4 images back to back

![](screenshots/mlp_net/01_overview_4_images.png)

- For each image, "net state" goes L0_RUN → L1_RUN → L2_RUN, and "image" counts 0 → 3.
- The layer `busy` signals show where the time goes: FC1 is the long phase, FC2 is
  shorter, and FC3 is very short.
- Output writes per image: `l0_out_we` pulses 16 times (256 / 16), `l1_out_we` 8 times
  (128 / 16), and `l2_out_we` once (10 logits fit in one group of 16).
- pred_class (hardware) = true label: **9, 2, 1, 6**.
- "correct" stays high after every image.
- The h1, h2 and logit mismatch counters all stay 0. The testbench checks every hidden
  value as it is written, not only the final answer.

### 02_one_image_layers.png: one image, layer by layer

![](screenshots/mlp_net/02_one_image_layers.png)

- FC1 runs from 0 to ~126 µs. "L0 neuron group" steps 0, 16, …, 240, and `l0_out_addr`
  goes 0 → 15. This is 85% of the time, because FC1 has 784 inputs × 16 groups.
- FC2 runs ~126–147 µs: 8 groups, and `l1_out_addr` goes 0 → 7.
- FC3 runs ~147–148 µs: 1 group of 128 inputs.
- `pred_class` becomes 9 at the end. Then the next image starts loading (`in_group_we`).

### 03_fc1_to_fc2_handoff.png: FC1 hands h1 to FC2

![](screenshots/mlp_net/03_fc1_to_fc2_handoff.png)

- FC1 finishes its last group: "L0 k step" reaches 783, with neuron group 240.
- `l0_out_we` writes group 15 of h1 into FC2's input RAM.
- `l0_done` pulses. The state goes L1_START → L1_RUN, `l1_start` pulses, and FC2 begins
  reading h1 ("L1 k step" 0, 1, 2, …).
- h1 mismatches = 0.
- `l0_busy` dips low for one cycle just before `l0_done`. `mlp_core`'s `busy` covers
  the matmul and the requant pipeline, but not the bias-read cycle between them. The
  layers are sequenced by `done`, so no output or cycle count depends on it.

### 04_logits_and_argmax.png: final logits and class

![](screenshots/mlp_net/04_logits_and_argmax.png)

- FC3 ends at "L2 k step" 127, then `l2_out_we` writes the 10 logits.
- logit 0–9 = −9701 −6876 −13155 −11400 −13398 −2509 −10668 3031 −11350 **9681**, exactly
  python's logits for image 0.
- `pred_class` = **9**, the index of the largest logit (9681).
- Then `l2_done` → `done`, and the state goes DONE → IDLE.
- The checker shows true label 9, and "correct" high.

---

## 4. LeNet-5: full `lenet`

The network on a 32×32 input (the 28×28 MNIST digit, pixels scaled to 0..15, padded
by 2):

| layer | operation | output | lanes at P=8 |
|---|---|---|---|
| Conv1 | 5×5 conv, shift 6, ReLU, 2×2 max pool | 14×14×6 (Pool1) | 6 |
| Conv2 | 5×5 conv, shift 9, ReLU, 2×2 max pool | 5×5×16 (Pool2) | 2 groups of 8 |
| Conv3 | 5×5 conv, shift 9, ReLU | 120 | 15 groups of 8 |
| FC1 | 120 → 84, shift 9, ReLU | 84 | 11 groups of 8 |
| FC2 | 84 → 10 | 10 logits | 2 groups of 5 |

Each layer uses only as many lanes as it needs (lanes = ceil(C / ceil(C/P))).
For example, Conv1 has 6 channels, so it runs 6 lanes even at P=8.

How the hardware streams images:

- **Line buffers.** Each conv reads its input once through line buffers and a sliding
  window. K_PAR terms of one kernel row are multiplied per cycle: 5 for Conv1, 8 for
  Conv2, 3 for Conv3.
- **Fused pooling.** Conv outputs go straight through requant, ReLU and the 2×2 max
  pool into the next buffer. There is no full conv map and no separate pooling pass.
- **Overlapping images.** The accelerator runs with 3 slots; the
  screenshots below use 2. Conv1 can work on one image while
  Conv2 and the tail (Conv3 → FC1 → FC2) work on the previous one.
- **Conv2 does not wait for the whole Pool1 map.** It reads a Pool1 row as soon as
  Conv1 has committed it.

The testbench checks every Pool1 row, Pool2 row, Conv3 value, FC1 value and logit
of every image as it is written, and the logits and class read back by the host.

The screenshots show a two-slot run. Result spacing is different with three slots (see
[Cycle counts](#cycle-counts)).

### 01_overview_4_images.png: 4 digits through the pipeline

![](screenshots/lenet/01_overview_4_images.png)

- The host loads an image (128 writes of 8 pixels) and pulses `start` whenever
  `input_ready` is high, which means a slot is free. "slots in use" is the bitmask of
  occupied slots.
- **Images overlap.** Conv1 starts image 1 at ~43 µs, while Conv2 is still finishing
  image 0. In the same way, the tail (RUN_C3 → RUN_FC1 → RUN_FC2) of image *n* runs
  while Conv1/Conv2 work on image *n+1*.
- A slot is freed when its result is read (`result_valid`, then `result_ready`). So the
  third image is accepted only after the first result, at ~93 µs.
- `result_id` counts 0 → 3. Predicted digit = true label: **7, 2, 1, 0**.
  "correct" stays high after every result.
- All mismatch counters (Pool1 rows, Pool2 rows, Conv3, FC1, logits) stay 0.

### 02_conv1_window_mac.png: Conv1 sliding window and MAC lanes

![](screenshots/lenet/02_conv1_window_mac.png)

- This is output row 10, columns 19–24, in the middle of the digit "7".
- For each output position, "kernel row" steps 0 → 4: one kernel row per cycle,
  25 terms in 5 cycles.
- "pixel 0–4" are the 5 input pixels of that kernel row (values 0..15). Each cycle,
  the window moves down one row of the 5×5 patch.
- `mac_first` marks the first row of a new position, where the 6 accumulators (one per
  output channel) restart.
- Every 5 cycles "conv1 out valid" pulses, with the 6 channel values (acc + bias) of
  that position.

### 03_conv1_relu_pool1.png: Conv1 → requant + ReLU → 2×2 max pool → Pool1

![](screenshots/lenet/03_conv1_relu_pool1.png)

- This is output row 11, an odd row, so each pair of columns completes a 2×2 pooling
  window.
- "relu ch" follows "conv ch" one step later: shifted right by 6 with rounding, and
  negatives clamped to 0. For example, conv ch 0 = −831, −888, −573 become 0, while 668
  and 1488 become 10 and 23.
- "pool1 write" pulses once per 2 columns. Pool1 addresses 77, 78, 79, 80 are pooled
  row 5, columns 7–10. "pool ch" is the maximum of the 4 ReLU values of that window.
- "pool1 rows checked" counts with the writes, and "pool1 mismatches" stays 0. Every
  pooled row equals python.

### 04_conv2_follows_conv1.png: Conv2 streams behind Conv1

![](screenshots/lenet/04_conv2_follows_conv1.png)

- "Pool1 rows committed" (analog trace) rises as Conv1 produces each pooled row. It
  reaches 196 (14×14) at ~43 µs.
- "Conv2 read row" (analog trace) follows just below it. Conv2 reads a Pool1 row only
  after it has been committed, so it starts right after Conv1 instead of waiting for
  the full map.
- Conv2 writes Pool2 in bursts: 10 pooled values per pair of Conv2 output rows, at
  addresses 0 → 49 (5×5 positions × 2 channel groups).
- At ~43 µs Conv1 moves on to image 1 and the committed count restarts. Conv2 finishes
  image 0 at ~57 µs and Conv3 starts.
- Pool1 and Pool2 mismatches stay 0.

### 05_tail_conv3_fc1_fc2.png: Conv3 → FC1 → FC2 for image 0

![](screenshots/lenet/05_tail_conv3_fc1_fc2.png)

- The tail FSM goes RUN_C3 → RUN_FC1 → RUN_FC2 → IDLE.
- Conv3 writes 15 groups of 8 channels: 120 values. These go straight into FC1's input
  RAM.
- FC1 writes 11 groups of 8 neurons (84 values, ReLU).
- FC2 writes the logits in 2 groups of 5, then `result_valid` rises and the predicted
  digit becomes 7.
- Conv3 and FC1 mismatches stay 0.

### 06_logits_and_argmax.png: logits and argmax

![](screenshots/lenet/06_logits_and_argmax.png)

- FC2's first write fills logits 0–4: −7157, −4168, 334, −2449, −4648. "running argmax" = 2,
  because 334 is the largest so far.
- The second write fills logits 5–9: −6299, −19370, **12715**, −2584, 420. The running argmax
  moves to **7**. These are exactly python's logits for image 0.
- `result_valid` rises with `result_id` 0. Predicted digit 7 = label 7, and
  "correct" goes high.

---

## Cycle counts

The matmul engine does one input element per cycle for P outputs at once. So one
layer takes about ceil(N / P) × K cycles, where N = outputs and K = inputs, plus a small
pipeline overhead.

| design | formula | cycles |
|---|---|---|
| matmul, 4 × 128 × 10, P=4 | 4 rows × 3 groups × 128 = 1536 | 1545 |
| mlp_layer FC2, P=16 | 8 × 256 = 2048 | 2059 |
| mlp_net, P=16 | 16 × 784 + 8 × 256 + 1 × 128 = 14720 | 14759 |
| mlp_net, P=8 / P=4 | 2× and 4× the work per layer | 29479 / 58791 |

Doubling P halves the cycle count, as expected.

LeNet (P=8, K_PAR 5/8/3) per image, measured from the waveforms:

| stage | formula | cycles |
|---|---|---|
| Conv1 | 28×28 positions × 5 kernel rows = 3920, plus line-buffer fill | ~4180 |
| Conv2 | 10×10 × 2 groups × 5 rows × ceil(30/8) = 4000; it streams behind Conv1 and ends ~1400 cycles after it | — |
| Conv3 | 15 groups × 5 rows × ceil(80/3) = 2025 | 2089 |
| FC1 | 11 groups × 120 = 1320 | 1327 |
| FC2 | 2 groups × 84 = 168 | 175 |
| first digit (latency) | Conv1/Conv2 ~5600 + tail ~3600 | 9149 |
| next digits, current three-slot run | results at cycles 9279, 13455, 17631, 21807 | 4176 each |

After the first digit, a new result comes every 4,176 cycles instead of every ~9.1k,
because the tail of one image runs at the same time as the convolutions of the next.
