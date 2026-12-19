# INT8 BERT Transformer Accelerator (SST-2 Sentiment Classification)

This directory contains the complete, pure synthesizable SystemVerilog RTL implementation of an **INT8 BERT Transformer Encoder Accelerator** configured for the **SST-2 (Stanford Sentiment Treebank) binary sentiment classification task** (Negative = 0, Positive = 1).

The model architecture is a 2-layer bidirectional **BERT Encoder** with a terminal `[CLS]` classification head. SST-2 is the evaluation dataset. The design is 100% vendor-independent RTL with zero black-box IP blocks, enabling bit-level verification and cycle-accurate simulation locally on macOS using Icarus Verilog (`iverilog`) or Verilator.

---

## 1. Quick Start & Simulation Command

To run the complete end-to-end simulation (weight/embedding generation, RTL compilation, execution of all 6 phases, and benchmark report):

### From repository root:
```bash
sh system_verilog/scripts/run_bert_top.sh
```

### Or inside `system_verilog/`:
```bash
cd system_verilog
./scripts/run_bert_top.sh
```

The script accepts optional command-line overrides for parameters:
```bash
./scripts/run_bert_top.sh [VOCAB_SIZE] [SEQ_LEN] [D_MODEL] [NUM_HEADS] [D_FF] [P]
# Default: ./scripts/run_bert_top.sh 2048 32 64 4 256 16
# Any P other than 16 needs repacked tables, which run_unified_accelerator.sh builds via TRANSFORMER_P.
```

---

## 2. Global Model & Hardware Architecture

All model and hardware dimensions are power-of-two values chosen so that every layer division, mean calculation, and attention scaling factor ($1/\sqrt{d_k}$) reduces to **exact arithmetic right shifts (`>>>`)**:

| Parameter | Symbol | Value | Hardware / Arithmetic Rationale |
|:---|:---:|:---:|:---|
| **Vocabulary Size** | $V$ | `2048` | Compact 11-bit token address space (`logic [10:0]`), fits on-chip. |
| **Sequence Length** | $N$ | `32` | Index 0 is reserved for the `[CLS]` token; indices 1..31 for words. |
| **Hidden Dimension** | $d$ | `64` | $\log_2(d) = 6$ for LayerNorm mean and variance shift (`>>> 6`). |
| **Number of Heads** | $H$ | `4` | Parallel multi-head attention processing. |
| **Head Dimension** | $d_k, d_v$ | `16` | $\sqrt{d_k} = \sqrt{16} = 4 \implies$ exact `>>> 2` arithmetic right shift. |
| **FFN Expansion** | $d_{ff}$ | `256` | $4 \times d$ expansion with saturating ReLU activation. |
| **Encoder Layers** | $L$ | `2` | 2 logical layers folded onto **1 physical `transformer_block`** (`CAUSAL=0`). |
| **Number of Classes**| $C$ | `2` | Binary sentiment: 0 = Negative, 1 = Positive. |
| **SIMD Parallelism** | $P$ | `16` | Hardware lanes. Default for `TRANSFORMER_P`; tested at 4, 8 and 16 in the full model. |
| **FFN Reduction** | `K_PAR` | `2` | The FFN consumes two activations per cycle using both BRAM read ports. |

### Data Representation
* **Activations & Weights:** Signed 8-bit integers (`logic signed [7:0]`, range $[-128, 127]$).
* **Biases & Accumulators:** Signed 32-bit integers (`logic signed [31:0]`).
* **Requantization:** Handled by [`post_proc.sv`](../../system_verilog/rtl/post_proc.sv) via fixed-point multiplier, rounding bias, and shift with clamping:
  $$\text{INT8} = \text{clamp}\left(\frac{\text{acc} \times \text{mult} + 2^{\text{shift}-1}}{2^{\text{shift}}}\right)$$

---

## 3. Top-Level Datapath & Memory Architecture

The top-level wrapper ([`bert_encoder_top.sv`](../../system_verilog/rtl/bert_encoder_top.sv)) folds 2 logical encoder layers onto a single physical [`transformer_block.sv`](../../system_verilog/rtl/transformer_block.sv). The block's packed X RAM holds the current layer's input, and each layer's output is written straight back into it:

```
[Token IDs] -> embedding_layer -> shared LayerNorm -> X RAM (32x64)
                                                        |
            +-------------------------------------------+
            |
            v
     transformer_block (Layer 0, full 32 tokens) -> X RAM (32x64)
                                                 |
            +------------------------------------+
            |
            v
     transformer_block (Layer 1, [CLS] row 0 only) -> cls_vec (1x64)
                                                  |
            +-------------------------------------+
            |
            v
     classifier_head -> {logit_neg, logit_pos, prediction}
```

### FSM State Machine:
1. **`S_IDLE`**: Awaits `ap_start`.
2. **`S_EMBED`**: Reads [`embedding_layer.sv`](../../system_verilog/rtl/embedding_layer.sv) through the block's shared LayerNorm, writing the initial $32 \times 64$ activations into the X RAM.
3. **`S_ENC_L0`**: Runs `transformer_block` with `layer_id = 0` and `is_last_layer = 0`. Computes all 32 tokens and writes the results into the X RAM.
4. **`S_ENC_L1`**: Runs `transformer_block` with `layer_id = 1` and `is_last_layer = 1`. Computes keys/values for all 32 tokens, but only computes Queries, Softmax, FFN, and LayerNorms for **Row 0 (`[CLS]`)**, which is captured into `cls_vec`.
5. **`S_CLASSIFY`**: Passes `cls_vec` into [`classifier_head.sv`](../../system_verilog/rtl/classifier_head.sv).
6. **`S_DONE`**: Asserts `ap_done`, holding `prediction`, `logit_pos`, and `logit_neg`.

---

## 4. Module Details

### 4.1 On-Chip Embedding Layer ([`embedding_layer.sv`](../../system_verilog/rtl/embedding_layer.sv))
* **ROM Lookups:**
  * `TOKEN_EMBED_ROM`: $2048 \times 64$ INT8 table initialized with `$readmemh("token_embed.mem", ...)`.
  * `POS_EMBED_ROM`: $32 \times 64$ INT8 table initialized with `$readmemh("pos_embed.mem", ...)`.
* **Processing:** Read like a packed row RAM. For a position and group it returns the saturating sum `token_vec[j] + pos_vec[j]`. `transformer_block` reads it row by row through its shared LayerNorm ($D=64$) to produce the normalized $32 \times 64$ matrix $X$.

### 4.2 Reusable Physical Transformer Block ([`transformer_block.sv`](../../system_verilog/rtl/transformer_block.sv), `CAUSAL=0`)
Contains the full BERT-style encoder datapath:
* **Multi-Head Self-Attention ([`mhsa_core.sv`](../../system_verilog/rtl/mhsa_core.sv)):** 4 parallel [`attention_core.sv`](../../system_verilog/rtl/attention_core.sv) heads computing $Q, K, V$, scaled dot-product attention scores ($S = Q K^T \ggg 2$), [`softmax.sv`](../../system_verilog/rtl/softmax.sv) with an exponential LUT and an 8-cycle exact divider (`DIV_CYCLES = 8`), and value projection ($O = A V$), followed by output projection $W_O$.
* **Residual Connection 1 & LayerNorm 1 ([`ln_row_stage.sv`](../../system_verilog/rtl/ln_row_stage.sv)):** Element-wise addition $X + \text{Attn}(X)$ saturated to INT8 and normalized by the shared [`layernorm.sv`](../../system_verilog/rtl/layernorm.sv).
* **Feed-Forward Network ([`ffn_core.sv`](../../system_verilog/rtl/ffn_core.sv)):** Two-stage MLP with intermediate dimension $d_{ff} = 256$, utilizing [`packedRelu.sv`](../../system_verilog/rtl/packedRelu.sv), with `K_PAR = 2`.
* **Residual Connection 2 & LayerNorm 2 ([`ln_row_stage.sv`](../../system_verilog/rtl/ln_row_stage.sv)):** Final addition $X_{\text{mid}} + \text{FFN}(X_{\text{mid}})$ and normalization by the same shared LayerNorm.

### 4.3 Classification Head ([`classifier_head.sv`](../../system_verilog/rtl/classifier_head.sv))
* **Input:** Final $1 \times 64$ INT8 vector for `[CLS]` token (Row 0 of Layer 1).
* **Weights:** $W_{\text{cls}}$ ($64 \times 2$, INT8) and $B_{\text{cls}}$ ($1 \times 2$, INT32).
* **Computation:**
  $$\text{logit\_neg} = \sum_{j=0}^{63} \left(X_{\text{CLS}}[j] \times W_{\text{cls}}[j, 0]\right) + B_{\text{cls}}[0]$$
  $$\text{logit\_pos} = \sum_{j=0}^{63} \left(X_{\text{CLS}}[j] \times W_{\text{cls}}[j, 1]\right) + B_{\text{cls}}[1]$$
* **Decision:** Comparator on the registered logits:
  ```systemverilog
  assign prediction = (logit_pos > logit_neg) ? 1'b1 : 1'b0;
  ```

---

## 5. `[CLS]` Last-Layer Optimization & Performance Benchmark

Because sentiment classification only depends on the final representation of the `[CLS]` token (Row 0), computing Rows 1..31 in the final encoder layer is redundant.

* **During Layer 0 (`is_last_layer = 0`):** Full $32 \times 32$ attention, Softmax, FFN, and LayerNorms are evaluated for all 32 tokens.
* **During Layer 1 (`is_last_layer = 1`):** Keys ($K$) and Values ($V$) are evaluated for all 32 tokens (allowing `[CLS]` to attend across the entire sequence), but Query projection ($Q$), Attention scores ($1 \times 32$), Softmax ($1 \times 32$), Value multiplication ($1 \times 64$), FFN ($1 \times 64 \to 256 \to 64$), and LayerNorms are **only calculated for Row 0**. Rows 1..31 are skipped.

### Measured Simulation Latency:
```text
================================================================================
   SST-2 INFERENCE SUMMARY & BENCHMARK REPORT
================================================================================
Phase 1: Embedding Layer Execution:            899 cycles
Phase 2: Layer 0 Encoder Block (Full 32):    51499 cycles
Phase 3: Layer 1 Encoder Block ([CLS] Opt):   5743 cycles
Phase 4: Classifier Head Execution:              6 cycles
--------------------------------------------------------------------------------
TOTAL INFERENCE LATENCY:                     58154 cycles
================================================================================
>>> [CLS] OPTIMIZATION BENCHMARK VERIFICATION <<<
  Layer 0 Compute (32 tokens): 51499 cycles
  Layer 1 Compute ([CLS] only): 5743 cycles
  Cycles Saved on Layer 1:      45756 cycles (88.8% reduction!)
  [VERIFIED] Layer 1 executed significantly faster than Layer 0 due to [CLS] skip!
--------------------------------------------------------------------------------
FINAL SENTIMENT PREDICTION:
  Logit Neg (Class 0): -26498
  Logit Pos (Class 1): 26037
  Predicted Class:     1 -> POSITIVE SENTIMENT (1)
================================================================================
```
The `[CLS]` optimization achieves an **88.8% cycle reduction** on Layer 1, cutting total inference time by nearly half. This output uses the stored tokens for `"a great movie for the whole family ."`. The testbench total includes the 5 cycles before the design starts; the design's own `total_cycles` is 58,149, the figure used below.

### Final Results

| Resource | Used | % of `xcu250` |
|---|---:|---:|
| LUT | 71,584 | 4.14% |
| FF | 32,659 | 0.94% |
| BRAM tiles | 116 | 4.32% |
| DSP | 512 | 4.17% |

| Metric | At 100 MHz | At routed Fmax (133.6 MHz) |
|---|---:|---:|
| Cycles per inference | 58,149 | 58,149 |
| Latency | 0.581 ms | 0.435 ms |
| Throughput, one copy | 1,720 inferences/s | 2,298 inferences/s |
| Throughput, 23 copies | 39,554 inferences/s | 52,851 inferences/s |

Routed power estimate: 4.144 W for one copy, with default switching activity. Multi-copy figures are resource-limit projections, not routed multi-copy measurements.

Placed and routed out of context on `xcu250-figd2104-2L-e`, Vivado 2022.1, 10 ns clock, `P = 16`, with 0 routing errors. Timing is met with WNS +2.516 ns and hold +0.009 ns, a routed Fmax of **133.6 MHz**, limited by the shared LayerNorm's `rsqrt_addr_reg` → `pp_in_data_reg` DSP path. Post-synthesis, before routing, the estimate was 181.2 MHz with 73,334 LUTs. Details are in [`docs/benchmarks/transformers.md`](../benchmarks/transformers.md), and step-by-step history is in [`docs/optimizations/transformers.md`](../optimizations/transformers.md).

---

## 6. PyTorch Model Training & Hardware-Aligned Weight Export

The repository contains an in-tree PyTorch training pipeline directly aligned with our synthesizable hardware RTL:
* **Script:** [`python/weight_gen/train_bert.py`](../../system_verilog/python/weight_gen/train_bert.py)

### 6.1 Running Model Training
To train the model on the official GLUE SST-2 dataset (downloads automatically to `data/SST-2`):
```bash
cd system_verilog
python3 python/weight_gen/train_bert.py --epochs 3 --outdir /tmp/sst2_top
```
Optional flags:
* `--epochs N`: Number of training epochs (default: 3).
* `--batch-size B`: Batch size (default: 64 or 128).
* `--max-train-samples K`: Limit training samples for rapid testing (e.g., `--max-train-samples 10000`).
* `--export-only`: Skip retraining and re-export weights from an existing checkpoint (`best_sst2_model.pt`).

### 6.2 Hardware Weight Quantization & Packaging
Upon training completion, `train_bert.py` automatically:
1. Quantizes all float weights to signed INT8 $[-127, 127]$ and biases to INT32.
2. Packages weights into row-packed format (`token_embed.mem`, `pos_embed.mem`) and group-major format (`top_wq.mem`, `top_wk.mem`, `top_wv.mem`, `top_wo.mem`, `top_w1.mem`, `top_w2.mem`).
3. Computes bit-exact integer golden reference outputs (`expected_cls_vec.mem`, `expected_logits.mem`) for the active test sentence.

### 6.3 Simulating Trained Weights in RTL
To simulate the trained weights in SystemVerilog:
```bash
./scripts/run_bert_top.sh --trained
```
Example simulation output using trained weights on `"a great movie for the whole family ."`:
```text
FINAL SENTIMENT PREDICTION:
  Logit Neg (Class 0): -26498
  Logit Pos (Class 1): 26037
  Predicted Class:     1 -> POSITIVE SENTIMENT (1)
--------------------------------------------------------------------------------
  [VERIFIED] All 64 [CLS] features and both final logits bit-exact with Python golden model!
================================================================================
>>> PASS: FULL BERT TRANSFORMER TOP SIMULATION SUCCESSFUL! <<<
```

