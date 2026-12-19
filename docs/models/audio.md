# Audio keyword spotting: paper-defined DS-CNN-S

The active audio model is **DS-CNN-S** from Yundong Zhang, Naveen Suda, Liangzhen Lai, and Vikas Chandra, [*Hello Edge: Keyword Spotting on Microcontrollers*](https://arxiv.org/abs/1711.07128), 2017 preprint, Section 3.5 and Appendix A, Table 7. The authors' [DS-CNN model code](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/models.py) confirms `SAME` padding, batch normalization, and global average pooling. The paper uses **Google Speech Commands V1**, described by Pete Warden in [*Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*](https://arxiv.org/abs/1804.03209), 2018. The full V1 archive is the training target; the earlier eight-word `mini_speech_commands.zip` is no longer the training dataset. A peer-reviewed follow-up using DS-CNN for this task is Sørensen, Epp, and May, [*A depthwise separable convolutional neural network for keyword spotting on an embedded system*](https://doi.org/10.1186/s13636-020-00176-2), EURASIP Journal on Audio, Speech, and Music Processing, 2020.

## Paper model and task

| Block | DS-CNN-S specification used here |
|---|---|
| Input | One second, 16 kHz mono audio; 10 MFCC coefficients from 40 ms frames every 20 ms, giving 49×10 coefficients |
| Initial convolution | 64 output channels, 10×4 kernel, stride 2×2, `SAME` padding; output 25×5×64 |
| DS blocks ×4 | Each block has 3×3 depthwise convolution and 1×1 pointwise convolution, 64 channels, stride 1, `SAME` padding; output remains 25×5×64 |
| Activation | Batch normalization and ReLU after each convolution; batch normalization is folded into the exported integer weights and biases |
| Head | Global average pooling over 25×5 positions, then a 64→12 fully connected classifier |
| Labels | `yes, no, up, down, left, right, on, off, stop, go, unknown, silence` |

The paper reports **94.4% test accuracy, 38.6 KB model-plus-activation memory, and 5.4 million arithmetic operations per inference** for DS-CNN-S on its Speech Commands task (Tables 5 and 7). These are **paper results**, not results for this RTL or this training script. Memory and operations in that paper use its microcontroller accounting; FPGA LUT/BRAM/DSP use must be measured separately. The paper's small model has 22,016 convolution and classifier weights by direct count from its architecture.

## Repository implementation

- [`preProcess/preprocess_audio.py`](../../system_verilog/preProcess/preprocess_audio.py) produces signed INT8 49×10 MFCC features. The paper fixes MFCC count and frame geometry; this repository's 1024-point FFT, 40-band mel bank, DCT, and fixed ×4 input quantizer are explicit local choices. They affect reproducibility and accuracy.
- [`preProcess/fetch_speech_commands.py`](../../system_verilog/preProcess/fetch_speech_commands.py) fetches the full V1 archive. The training loader uses the release's validation and test file lists. It samples `unknown` and `silence` to about 10% each; silence examples come from disjoint time segments of the release background-noise files (or zeros if those files are absent). The paper also augments spoken words with time shifts and background noise; that training augmentation is not yet reproduced here. Therefore any accuracy measured by this training script is a local result, not a reproduction of the paper's 94.4%.
- [`python/weight_gen/train_audio_weights.py`](../../system_verilog/python/weight_gen/train_audio_weights.py) trains the DS-CNN-S topology in plain FP32 with batch normalization and ReLU; only its input MFCCs are INT8. It writes a checkpoint, history and `metrics.json`.
- [`python/weight_gen/quantize_cnn.py`](../../system_verilog/python/weight_gen/quantize_cnn.py) folds batch normalization into the trained weights and converts them to INT8 weights and INT32 biases. Every scale is a power of two, chosen per layer for the smallest squared error; activation scales use 2,000 training clips.
- [`python/weight_gen/gen_audio_cnn_vectors.py`](../../system_verilog/python/weight_gen/gen_audio_cnn_vectors.py) packs ROMs and computes an independent integer reference. The RTL test compares the final feature map, pooled vector, every logit, and argmax.
- [`rtl/audioCNN.sv`](../../system_verilog/rtl/audioCNN.sv) has three independently scheduled engines: initial convolution; the first two depthwise-separable blocks; and the final two blocks plus pooling/classifier. Each engine has `P` output lanes and `K_PAR` convolution reduction terms per cycle; pooling uses at most eight terms per cycle to bound feature-memory read ports. Slot-indexed 25×5×64 feature maps after the initial convolution and second block let different clips occupy different engines concurrently. Each feature map is a flat array of `P`-channel packed words, indexed by pixel and channel group; the middle and tail engines reuse separate ping-pong maps. A `WRITE` cycle stores one group word through one explicit write port. Depthwise and pooling reads fetch only the active output group; pointwise reads fetch adjacent input groups. Input slots are bounded (`IMAGE_SLOTS=3` by default) and recycled after result acceptance, so an arbitrarily long ordered stream is possible with backpressure. The boundary handoff waits for a whole feature map; LeNet can hand off committed rows earlier. The previous line-buffer block handles only stride-one, unpadded standard convolutions and is not used here. A balanced argmax tree selects the final class.
- The top owns each layer's weight and bias ROM, clip-slot schedule, feature memories, and three shared MAC banks. [`rect_conv_terms.sv`](../../system_verilog/rtl/rect_conv_terms.sv) maps the initial rectangular kernel to padded input positions; [`depthwise_conv_terms.sv`](../../system_verilog/rtl/depthwise_conv_terms.sv) selects the matching input channel at each padded position; [`pointwise_conv_terms.sv`](../../system_verilog/rtl/pointwise_conv_terms.sv) selects channels from packed feature words. These modules prepare terms for the MAC and can be parameterized for other CNNs; they do not instantiate separate MACs or own the feature memories. Each audio engine reuses LeNet's [`mac_tree_array.sv`](../../system_verilog/rtl/mac_tree_array.sv) with `P=1` per output lane. The MAC registers a partial sum before accumulation, so AudioCNN waits one cycle after the last term before writing the group. Bias is added to the completed accumulator at the write boundary. [`global_avg_pool.sv`](../../system_verilog/rtl/global_avg_pool.sv) owns the final 125-position channel sums and rounded average.

```text
host -> input slots -> Conv0 -> per-slot feature maps -> DS blocks 1–2
     -> per-slot feature maps -> DS blocks 3–4 + GAP + FC -> host
```

The integer contract is signed INT8 features and weights, signed INT32 bias/accumulation, a per-layer rounded right shift, INT8 saturation, and ReLU. The final classifier produces 12 signed INT32 logits. Global average pooling rounds the 125-position channel sum to the nearest nonnegative integer. The output class is the maximum logit, with lower class index winning ties.

## Measured results

The four-clip trained sweep at `P=8, K_PAR=16, IMAGE_SLOTS=3` passed with the reused `mac_tree_array`: every final feature value, pooled value, logit, and class matched the Python integer reference. First-result latency was **50,161 cycles** and all three completion gaps were **22,161 cycles**.

A 25-epoch run (seed 2026) on the full Speech Commands V1 archive selected its checkpoint, epoch 24, by validation accuracy. The sampled 12-class splits contained 23,172 training, 3,221 validation, and 3,209 test examples. The validation result was **2,920/3,221 = 90.66%**. On the held-out test set, the FP32 model reached **2,931/3,209 = 91.34%** and the INT8 network converted from it **2,923/3,209 = 91.09%**, with 62 predictions changed. These are repository-specific results with the feature and augmentation choices above. They are not a reproduction of the paper's 94.4%. The weights in `submission/` are this export, and `testing/score_accuracy.py` gives the same two scores. Training and scoring choose the "unknown" clips by hashing paths relative to the dataset, so every machine uses the same clips.

The exported checkpoint uses per-layer right shifts `8, 5, 7, 6, 7, 5, 7, 6, 7`. The checkpoint is [`checkpoints/dscnn_s.pt`](../../checkpoints/dscnn_s.pt).

## Run

```bash
python3 system_verilog/preProcess/fetch_speech_commands.py
python3 system_verilog/python/weight_gen/install_weights.py --models audio
bash system_verilog/scripts/run_audio_cnn.sh path/to/yes.wav path/to/no.wav
```

The archive is roughly 1.5 GB and is **not** included in this repository; only training and scoring need all of it. `install_weights.py` writes the INT8 weights to `system_verilog/mem/audio/dscnn_s/weights.npz` and needs PyTorch and NumPy. To retrain, run `python/weight_gen/train_audio_weights.py`, copy its checkpoint to `checkpoints/dscnn_s.pt`, and run `quantize_cnn.py` before `install_weights.py`. The trained runner refuses to use synthetic weights when that export is missing.

`AUDIO_SLOTS` sets the number of resident clip slots; it does not cap the total stream length. A `P=8, K_PAR=4` regression with mid-stream reset and output stalls also passed.

### Throughput sweep

The default is **`P=8, K_PAR=16, IMAGE_SLOTS=3`**. The paper specifies the model; these three settings are this repository's hardware choices. `K_PAR=16` was chosen from a sweep on an earlier version of the MAC, where it completed 2.55× as many clips per cycle as `K_PAR=4`.

Run the sweep with the trained checkpoint and local V1 test clips:

```bash
bash system_verilog/scripts/run_audio_throughput_sweep.sh
# Use AUDIO_K_VALUES='1 4 8 16' to include the slower K=1 baseline.
# Use AUDIO_SLOTS=2 or AUDIO_SLOTS=4 for the slot comparison.
```

The script writes per-run logs and `summary.csv` under `system_verilog/out/audio_throughput_sweep/`. `AUDIO_K_PAR` and `AUDIO_SLOTS` override the default in the individual runners; `AUDIO_K_PAR` and `AUDIO_IMAGE_SLOTS` override it in the unified-wrapper stream runner.

### Synthesis

At `P=8, K_PAR=16` with three slots, standalone synthesis in Vivado 2022.1 on `xcu250-figd2104-2L-e` with a 10 ns clock used **394,486 LUTs, 14,637 FFs, 0 BRAM tiles and 8 DSPs**. Post-synthesis WNS is **−1.900 ns**, an estimated **84 MHz**, so the engine does not yet meet 100 MHz. Memory and read selection account for most of the LUTs. See [the synthesis analysis](../benchmarks/audio_synthesis.md) for the cause and possible fixes.

### Wrapper and regression commands

The unified wrapper now forwards `input_ready`, `result_valid`, `result_ready`, and `result_id` for both audio and LeNet. Run `bash system_verilog/scripts/run_unified_cnn_stream.sh` to check three ordered clips/images through the public wrapper ports. The host can submit later clips while `busy=1` when `input_ready=1`; results remain valid until `result_ready=1`.

Run the deterministic integer and RTL check without downloading the dataset:

```bash
bash system_verilog/scripts/run_audio_cnn.sh --synthetic
STALL=1 P=8 bash system_verilog/scripts/run_audio_cnn.sh --synthetic
AUDIO_K_PAR=4 bash system_verilog/scripts/run_audio_cnn.sh --synthetic  # comparison setting
P=8 AUDIO_SLOTS=3 AUDIO_K_PAR=16 bash system_verilog/scripts/run_audio_cnn.sh sample1.wav sample2.wav sample3.wav sample4.wav
```

`run_unified_cnn_stream.sh` is the focused, passing wrapper regression at the default P=8. `run_unified_accelerator.sh audio` also packs the trained checkpoint and a held-out `yes` WAV when the full dataset is present, but its all-model elaboration expects the unrelated BERT/GPT ROMs. Set `AUDIO_SYNTHETIC=1` to select a deterministic untrained fixture explicitly. For a different checkpoint, pass its exported right shifts as the `AUDIO_S0`…`AUDIO_S8` wrapper parameters; the runner reads them from `vectors.json` automatically. Direct Vivado module synthesis accepts `AUDIO_ROM_DIR`, `AUDIO_K_PAR`, `AUDIO_IMAGE_SLOTS`, and `AUDIO_S0`…`AUDIO_S8` environment variables. `K_PAR=16` and three slots are the defaults. The old AudioCNN results in [`docs/benchmarks/baseline.md`](../benchmarks/baseline.md) belong to the retired two-convolution model and cannot be transferred to DS-CNN-S.

The paper's 94.4% is a reference result, not a claim about our checkpoint.
