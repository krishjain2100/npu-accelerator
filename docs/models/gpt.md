# INT8 TinyStories GPT Autoregressive Decoder Accelerator with KV-Cache

This directory contains the complete, pure synthesizable SystemVerilog RTL implementation of an **INT8 GPT Autoregressive Decoder Accelerator** designed for the **TinyStories language generation task** (`VOCAB_SIZE = 512`, `SEQ_LEN = 32`, `D_MODEL = 64`, `NUM_HEADS = 4`, `D_FF = 256`, `NUM_LAYERS = 2`, `P = 16` by default).

The architecture implements **causal self-attention masking** ($i \le \text{cur\_pos}$) and a **hardware KV-Cache** (`kv_cache_en`) that computes only the newest token on each step. The entire design is 100% vendor-independent SystemVerilog RTL with zero proprietary IP blocks, verifiable locally using Icarus Verilog (`iverilog`) and PyTorch.

---

## 1. Quick Start Commands

### A. Run Hardware Inference & Verification (Fast, ~4 seconds)
Runs the trained model on any custom English prompt, calculates the PyTorch golden tokens, executes the SystemVerilog hardware simulation with `kv_cache_en = 1`, and verifies bit-exactness:
```bash
# Default prompt: "once upon a time there was" generating 5 new tokens:
./scripts/verify_tinystories.sh

# Or provide your own prompt and number of generated tokens:
./scripts/verify_tinystories.sh "one day a little boy was" 5
./scripts/verify_tinystories.sh "there was a little girl named" 5
```

### B. Train PyTorch Model & Export Calibrated RTL Weights
Downloads a ~2MB slice of Microsoft Research's TinyStories dataset, trains the 168K-parameter PyTorch model with Cosine Annealing and gradient clipping, calibrates fixed-point INT8 scales, and exports all `.mem` files:
```bash
./scripts/train_tinystories.sh [EPOCHS] [MAX_STEPS] [LEARNING_RATE] [GEN_TOKENS]
# Example:
./scripts/train_tinystories.sh 5 2500 2e-3 5
```

---

## 2. Model & Hardware Architecture Specifications

All model and hardware dimensions are power-of-two values chosen so that layer normalization division, variance shifts, attention head slicing, and attention scale factor ($1/\sqrt{d_k}$) map directly to **arithmetic right shifts (`>>>`)**:

| Parameter | Symbol | Value | Hardware / Arithmetic Rationale |
| :--- | :---: | :---: | :--- |
| **Vocabulary Size** | $V$ | `512` | 9-bit address space (`logic [8:0]`), covering 86% of the words in the held-out TinyStories text. |
| **Sequence Length** | $N$ | `32` | Maximum autoregressive context window. |
| **Model Dimension** | $d$ | `64` | $\log_2(d) = 6$ for LayerNorm mean and variance shift (`>>> 6`). |
| **Attention Heads** | $H$ | `4` | Parallel multi-head self-attention processing ($d_k = 16, d_v = 16$). |
| **Head Dimension** | $d_k, d_v$ | `16` | $\sqrt{d_k} = \sqrt{16} = 4 \implies$ exact `>>> 2` arithmetic right shift. |
| **FFN Expansion** | $d_{ff}$ | `256` | $4 \times d$ hidden expansion with saturating ReLU activation. |
| **Decoder Layers** | $L$ | `2` | 2 logical layers folded onto **1 physical `transformer_block`** (`CAUSAL=1`). |
| **Vector Parallelism** | $P$ | `16` | SIMD lanes. Default for `TRANSFORMER_P`; tested at 4, 8 and 16 in the full model. |
| **FFN Reduction** | `K_PAR` | `2` | The FFN consumes two activations per cycle using both BRAM read ports. |
| **Special Tokens** | — | `0..3` | `0`: `<pad>`, `1`: `<unk>`, `2`: `<bos>`, `3`: `<eos>` |

### Data Representation & Precision
* **Activations & Weights:** Signed 8-bit integers (`logic signed [7:0]`, range $[-128, 127]$).
* **Accumulators & Biases:** Signed 32-bit integers (`logic signed [31:0]`).
* **Fixed-Point Requantization:** Handled by [`post_proc.sv`](../../system_verilog/rtl/post_proc.sv) with rounding bias and saturation clamping:
  $$\text{INT8} = \text{clamp}\left(\frac{\text{acc} \times \text{mult} + 2^{\text{shift}-1}}{2^{\text{shift}}}\right)$$

---

## 3. Mathematical Formulation

### 3.1 Causal Multi-Head Attention with KV-Cache
For a new token $x_{\text{new}}$ generated at position $t = \text{cur\_pos}$:
1. **Query Projection ($1 \times 64 \cdot 64 \times 64$):**
   $$q_t = x_{\text{new}} W_Q + b_Q$$
2. **Key & Value Incremental Projections ($1 \times 64 \cdot 64 \times 64$):**
   $$k_t = x_{\text{new}} W_K + b_K, \quad v_t = x_{\text{new}} W_V + b_V$$
3. **KV-Cache Update (Zero-recompute append):**
   $$K_{0:t} = \begin{bmatrix} K_{0:t-1} \\ k_t \end{bmatrix}, \quad V_{0:t} = \begin{bmatrix} V_{0:t-1} \\ v_t \end{bmatrix}$$
4. **Scaled Dot-Product Attention with Causal Mask:**
   $$\text{Attn}(q_t, K_{0:t}, V_{0:t}) = \text{Softmax}\left(\frac{q_t K_{0:t}^T}{\sqrt{d_k}} + M_{\le t}\right) V_{0:t}$$
   Where $M_{\le t}[j] = 0$ for $j \le t$ and $-\infty$ (masked out) for $j > t$.

### 3.2 Transformer Decoder Block
$$\tilde{x}_1 = \text{LayerNorm}_1(x_{\text{new}} + \text{MHSA}(x_{\text{new}}))$$
$$\tilde{x}_2 = \text{LayerNorm}_2(\tilde{x}_1 + \text{FFN}(\tilde{x}_1))$$
Where $\text{FFN}(u) = \text{ReLU}(u W_1 + b_1) W_2 + b_2$.

### 3.3 Language Model Head & Greedy Argmax
$$z_t = \tilde{x}_{2, L-1} W_{\text{LM}} + b_{\text{LM}} \quad (1 \times 512)$$
$$\hat{y}_{t+1} = \arg\max_{c \in \{0, \dots, V-1\}} z_t[c]$$

---

## 4. Top-Level Datapath & System Architecture

```mermaid
graph TD
    Prompt[Prompt Token IDs] -->|cur_pos = 0..P_LEN-1| EMB[embedding_layer: Token + Pos]

    subgraph Folded Decoder Core [transformer_block.sv - CAUSAL=1, Layer Folded]
        EMB -->|Single token or full seq, through the shared LayerNorm| X_RAM[(Packed X RAM)]
        X_RAM -->|layer_id = 0| DEC_L0[MHSA + LN1 + FFN + LN2]
        DEC_L0 -->|Write output| X_RAM
        X_RAM -->|layer_id = 1| DEC_L1[MHSA + LN1 + FFN + LN2]
    end

    subgraph KV Cache [attention_core.sv]
        V_RAM[(V RAM: Layer 0 & 1)]
        KT_RAM[(K^T RAM: Layer 0 & 1)]
    end

    DEC_L0 <-->|Read / Append K, V| KV_Cache
    DEC_L1 <-->|Read / Append K, V| KV_Cache

    DEC_L1 -->|cur_pos vector| LM[lm_head: 1x64 . 64x512 Projection]
    LM --> ArgMax[Registered Tree Argmax]
    ArgMax -->|next_token_id| Append[Append to token_id_mem at cur_pos + 1]
    Append -->|Increment cur_pos| EMB
```

### Top-Level FSM States:
1. **`S_IDLE`**: Latches prompt tokens, resets cycle counter, and initializes `cur_pos` (starts at `0` for KV-cache prefill).
2. **`S_INIT_POS` / `S_EMBED`**: Reads [`embedding_layer.sv`](../../system_verilog/rtl/embedding_layer.sv) through the block's shared LayerNorm into the X RAM. In KV-cache mode, only the single row `cur_pos` is processed and written at row 0.
3. **`S_DEC_L0`**: Executes Layer 0 in [`transformer_block.sv`](../../system_verilog/rtl/transformer_block.sv) with `layer_id = 0`; its output overwrites the X RAM.
4. **`S_DEC_L1`**: Executes Layer 1 with `layer_id = 1`, and the current token's output row is captured by [`lm_head.sv`](../../system_verilog/rtl/lm_head.sv). During prompt prefill, skips the LM Head and advances `cur_pos`.
5. **`S_LM_HEAD`**: Computes vocabulary logits in [`lm_head.sv`](../../system_verilog/rtl/lm_head.sv) and extracts `argmax`.
6. **`S_STEP_TOKEN` $\to$ `S_ADVANCE_POS`**: Appends predicted `next_token_id` into `token_id_mem[cur_pos + 1]`, increments `cur_pos`, and launches the next single-token decode step.
7. **`S_DONE`**: Generation complete; asserts `ap_done` and outputs complete token sequence.

---

## 5. Hardware KV-Cache Implementation (`kv_cache_en = 1`)

### 5.1 Layer-Folded Cache Memories
In [`attention_core.sv`](../../system_verilog/rtl/attention_core.sv), the Key and Value RAMs are sized to hold keys and values for all `NUM_LAYERS = 2` without collision:
* `u_kt` and `u_v` address depths are multiplied by `NUM_LAYERS = 2`.
* Addressed via `layer_offset_kt` and `layer_offset_v` (`layer_id * DEPTH`).

### 5.2 Zero-Touch Single-Row Appends
When `kv_cache_en = 1`:
* **Projection Dimensions**: Matrix multiplication operates with $m\_dim = 1$ for `PROJ_Q`, `PROJ_K`, and `PROJ_V`.
* **Value ($V$) Cache Write**: The new token's $V$ vector is written directly into slot `cur_pos`:
  ```verilog
  pp_in_base = AW'(layer_offset_v + (mm_c_base >> LP) * SEQ_LEN + (kv_cache_en ? cur_pos : mm_c_row));
  ```
* **Key ($K$) Cache Write**: Written straight into its transpose $K^T$, in the lane of token `cur_pos`. Tokens $0 \dots \text{cur\_pos}-1$ remain cached in BRAM.

### 5.3 Direct $K^T$ Writes
$K^T$ is column-packed in 16-token groups ($P = 16$), so the new key touches one lane of `D_K` words. [`packed_row_ram_bwe.sv`](../../system_verilog/rtl/packed_row_ram_bwe.sv) gives each lane its own write enable, and each key byte is written in the idle cycles of `PROJ_K`:
```verilog
.we      (kt_busy ? P'(1) << kt_row[LP-1:0] : P'(0)),  // only this token's lane
.row_addr(kt_busy ? kt_waddr : AW'(layer_offset_kt + mm_b_addr)),
```
There is no separate transpose step, so no transpose cycles.

### 5.4 Causal Masking in Hardware Softmax
The attention scores evaluate up to all 32 columns, but future tokens are masked out before the exponential LUT:
```verilog
sm_in_mask[i] <= (i < SEQ_LEN) && (!is_causal || (i <= (single_row ? cur_pos : mm_c_row)));
```

### 5.5 Single-Row Execution Across Core Modules
When `kv_cache_en = 1`, all subsequent modules operate on $m\_dim = 1$:
* `u_matmul_wo` in [`mhsa_core.sv`](../../system_verilog/rtl/mhsa_core.sv): $1 \times 64 \cdot 64 \times 64$
* LN1 through the shared LayerNorm in [`ln_row_stage.sv`](../../system_verilog/rtl/ln_row_stage.sv): 1 row ($D=64$)
* `u_ffn` in [`ffn_core.sv`](../../system_verilog/rtl/ffn_core.sv): $1 \times 64 \cdot 64 \times 256 \to 1 \times 256 \cdot 256 \times 64$
* LN2 through the same shared LayerNorm: 1 row ($D=64$)

---

## 6. Detailed SystemVerilog Module Breakdown

| Module | File | Function & Microarchitectural Details |
| :--- | :--- | :--- |
| **`gpt_decoder_top`** | [`rtl/gpt_decoder_top.sv`](../../system_verilog/rtl/gpt_decoder_top.sv) | Top-level controller managing prompt prefill, autoregressive loop, token ID memory, and simulation cycle counting. |
| **`transformer_block`** | [`rtl/transformer_block.sv`](../../system_verilog/rtl/transformer_block.sv) | Transformer block (shared with BERT; `CAUSAL=1` here) folding Layer 0 & 1 onto one physical instance. Instantiates MHSA, FFN, the packed X RAM, one shared LayerNorm stage and two residual adders. |
| **`mhsa_core`** | [`rtl/mhsa_core.sv`](../../system_verilog/rtl/mhsa_core.sv) | Multi-Head Self-Attention wrapper that dispatches 4 heads through `attention_core`, followed by $W_O$ output projection. |
| **`attention_core`** | [`rtl/attention_core.sv`](../../system_verilog/rtl/attention_core.sv) | Scaled dot-product attention engine with folded KV-cache BRAMs, causal softmax masking, direct $K^T$ writes, and attention-value multiplication. |
| **`ffn_core`** | [`rtl/ffn_core.sv`](../../system_verilog/rtl/ffn_core.sv) | Two-layer feed-forward network ($64 \to 256 \to 64$) with signed saturating ReLU activation, `K_PAR = 2` and biases in LUT memory. |
| **`embedding_layer`** | [`rtl/embedding_layer.sv`](../../system_verilog/rtl/embedding_layer.sv) | Dual ROM lookup (Token + Positional embeddings) and saturating addition, read like a packed row RAM. Features `single_token_en` for single-token decode. |
| **`lm_head`** | [`rtl/lm_head.sv`](../../system_verilog/rtl/lm_head.sv) | Vocabulary projection ($1 \times 64 \cdot 64 \times 512$) via `matmul_v2.sv`, a group-indexed bias read, and a registered tree argmax across all 512 classes. |
| **`layernorm`** | [`rtl/layernorm.sv`](../../system_verilog/rtl/layernorm.sv), [`rtl/ln_row_stage.sv`](../../system_verilog/rtl/ln_row_stage.sv) | Fixed-point integer LayerNorm computing mean, variance, reciprocal square root via `rsqrt_rom`, and affine scale/shift. One instance serves the embedding, LN1 and LN2. |
| **`softmax`** | [`rtl/softmax.sv`](../../system_verilog/rtl/softmax.sv) | 32-element fixed-point softmax with max-subtraction, negative exponential ROM lookup (`exp_rom`), causal masking, an exact 8-cycle restoring divider (`DIV_CYCLES = 8`), and fixed-point normalization. |
| **`matmul_v2`** | [`rtl/matmul_v2.sv`](../../system_verilog/rtl/matmul_v2.sv) | Parameterized $P$-lane matrix multiplication engine with `K_PAR`, packed RAM/ROM interfaces and accumulator register stages. |
| **`post_proc`** | [`rtl/post_proc.sv`](../../system_verilog/rtl/post_proc.sv) | Requantization unit applying signed multiplier, rounding bias, arithmetic right shift, and $[-128, 127]$ saturation clamping. |

---

## 7. Performance Benchmark

Measured with `kv_cache_en = 1`, 6 prompt tokens + 5 generated tokens.

| Resource | Used | % of `xcu250` |
|---|---:|---:|
| LUT | 68,640 | 3.97% |
| FF | 34,745 | 1.01% |
| BRAM tiles | 102.5 | 3.81% |
| DSP | 320 | 2.6% |

| Metric | At 100 MHz | At routed Fmax (133.4 MHz) |
|---|---:|---:|
| Cycles, whole run | 44,887 | 44,887 |
| Cycles per generated token | 5,519 | 5,519 |
| First-token latency (22,807 cycles) | 0.228 ms | 0.171 ms |
| Whole-run latency | 0.449 ms | 0.336 ms |
| Throughput, one copy, steady decode | 18,119 tokens/s | 24,172 tokens/s |
| Throughput, one copy, whole run including prompt | 11,139 new tokens/s | 14,860 new tokens/s |
| Throughput, 25 copies, steady decode | 452,981 tokens/s | 604,296 tokens/s |

Routed power estimate: 3.940 W for one copy, with default switching activity. Multi-copy figures are resource-limit projections, not routed multi-copy measurements.

Placed and routed out of context on `xcu250-figd2104-2L-e`, Vivado 2022.1, 10 ns clock, `P = 16`. Timing is met with WNS +2.504 ns and hold +0.005 ns, a routed Fmax of **133.4 MHz**, limited by the shared LayerNorm's mean-to-variance path. Post-synthesis, before routing, the estimate was 194.4 MHz with 70,126 LUTs. Full report: [`docs/benchmarks/gpt_place_and_route.md`](../benchmarks/gpt_place_and_route.md). Step-by-step history is in [`docs/optimizations/transformers.md`](../optimizations/transformers.md).

**10 ns and 6 ns runs:** the clock period given to Vivado is a target, and Vivado stops optimizing timing once the target is met. The same synthesized design was placed and routed with both targets:

| Clock target | Setup WNS | Critical path | Equivalent Fmax | Timing | Power estimate |
|---|---:|---:|---:|---|---:|
| 10 ns (100 MHz) | +2.504 ns | 7.496 ns | 133.4 MHz | Met | 3.940 W |
| 6 ns (166.7 MHz) | -0.052 ns | 6.052 ns | 165.2 MHz | Missed on 2 of 82,903 endpoints | 4.608 W |

* The 10 ns run is safe at 100 MHz and, from its positive slack, at up to 133.4 MHz. That figure shows how little work a 10 ns target needed, not the fastest the design can go.
* The 6 ns run shows that the design can get much closer to its post-synthesis speed under a harder target, about 165 MHz. It is not a usable result at 166.7 MHz because it missed timing by 52 ps. Claiming about 165 MHz needs a run that passes, for example at 6.1–6.2 ns.
* The power estimates differ mainly because each assumes its own target clock, so they do not show the cost of the harder target at the same speed.

The throughput table above uses 133.4 MHz because that run met timing.

---

## 8. PyTorch Training & Bit-Exact Verification

### 8.1 Training on Microsoft TinyStories
* **Dataset**: Real children's story corpus (`system_verilog/data/tinystories/TinyStories-subset.txt`, not included in the repository).
* **Training Script**: [`python/weight_gen/train_tinystories.py`](../../system_verilog/python/weight_gen/train_tinystories.py) trains with AdamW, Cosine Annealing learning rate schedule, and gradient clipping.
* **Calibrated INT8 Quantization**:
  * **Dynamic Range Preservation**: `GPT_LN_SHIFT = 8` cancels the Q8.8 reciprocal square root and gamma is Q3.4, scaling normalized activations to $S_x = 16.0$ ($\sigma \approx 16.0$, dynamic range $[-48, +48]$). This prevents the activation collapse to $[-2, +2]$ that occurs with uncalibrated post-processing.
  * **Smooth Softmax Exponentials**: [`rtl/exp_rom.sv`](../../system_verilog/rtl/exp_rom.sv) uses a fractional step size `STEP_SIZE = 0.125` ($1/8$), ensuring attention score differences $\Delta \ge 6$ do not prematurely collapse to zero.
  * **Scale Matching**: Weights are scaled by $S_w = 32.0$ (cancelled by projection shifts `>>> 5`), and biases are strictly scaled by $S_b = S_x \times S_w = 512.0$.
  * **Special Token Suppression**: Special tokens (`<pad>`, `<unk>`, `<bos>`) are masked out in `b_lm.mem` ($b_{\text{LM}} = -200000$).
* **Quality of the Submitted INT8 Model**: perplexity 15.28, against 14.71 for the FP32 model it was exported from, and the same most likely next word at 87.2% of 276,141 positions. Both were measured on held-out TinyStories text with [`testing/score_accuracy.py`](../../testing/score_accuracy.py). Next-token accuracy is not reported, because it counts other reasonable next words as errors.

### 8.2 Bit-Exact Comparison on 5 Generated Tokens
Using prompt: `"once upon a time there was"` $\to$ Tokens `[45, 50, 9, 39, 37, 10]`:
* **Generated Tokens**: `[9, 40, 53, 66, 26]` (`"a little girl named lily"`)
* **Complete Sentence**: `"once upon a time there was a little girl named lily"`

```text
==================================================================
  VERIFICATION & BIT-EXACT COMPARISON
==================================================================
Pos    | Expected (PyTorch) | Hardware (KV-Cache) | Decoded Word | Status  
-------------------------------------------------------------------------
0      | 45                 | 45                  | "once"       | PASS    
1      | 50                 | 50                  | "upon"       | PASS    
2      | 9                  | 9                   | "a"          | PASS    
3      | 39                 | 39                  | "time"       | PASS    
4      | 37                 | 37                  | "there"      | PASS    
5      | 10                 | 10                  | "was"        | PASS    
6      | 9                  | 9                   | "a"          | PASS    
7      | 40                 | 40                  | "little"     | PASS    
8      | 53                 | 53                  | "girl"       | PASS    
9      | 66                 | 66                  | "named"      | PASS    
10     | 26                 | 26                  | "lily"       | PASS    
==================================================================
Logits checked: 2560, mismatches: 0
[SUCCESS] TEST PASSED: All 2560 logits and all generated token IDs match the Python reference.
Total Hardware Cycles: 44,887 cycles (100 MHz ~ 0.45 ms)
```

### 8.3 Additional Verified English Continuations

| Input Prompt | Hardware Generated Tokens | Decoded Sentence Continuation | Status |
| :--- | :--- | :--- | :---: |
| `"one day a little boy was"` | `[43, 102, 4, 11, 10]` | `"one day a little boy was very sad. he was"` | **PASS** |
| `"there was a little girl named"` | `[26, 4, 13, 68, 8]` | `"there was a little girl named lily. she loved to"` | **PASS** |
| `"the little dog liked to play"` | `[25, 19, 69, 4, 11]` | `"the little dog liked to play with his friends. he"` | **PASS** |

---

## 9. File Structure

```text
system_verilog/
├── include/
│   └── gpt_params.svh             # Global dimensions, special tokens, fixed shifts/mults
├── rtl/
│   ├── gpt_decoder_top.sv         # Top-level autoregressive wrapper & generation FSM
│   ├── transformer_block.sv       # Layer-folded block shared with BERT (CAUSAL=1 here)
│   ├── mhsa_core.sv               # Multi-head attention orchestrator & W_O projection
│   ├── attention_core.sv          # Attention core with KV-cache BRAMs and causal softmax
│   ├── ffn_core.sv                # Feed-forward network (W1 -> ReLU -> W2)
│   ├── embedding_layer.sv         # Token & positional embedding ROMs and saturating addition
│   ├── lm_head.sv                 # LM head projection & registered tree argmax
│   ├── ln_row_stage.sv            # The one LayerNorm, its gamma/beta tables and row sequencer
│   ├── layernorm.sv               # Integer LayerNorm datapath with Q8.8 rsqrt LUT
│   ├── softmax.sv                 # Fixed-point causal softmax with exp_rom LUT
│   ├── matmul_v2.sv               # P-lane matrix multiplier with packed ROM/RAM interfaces
│   ├── packed_row_ram_bwe.sv      # Packed RAM with per-lane write enables, used for K^T
│   └── post_proc.sv               # Rounding, scaling, and INT8 clamping
├── tb/
│   └── tb_gpt_decoder_top.sv      # SystemVerilog verification testbench
├── python/
│   ├── weight_gen/
│   │   └── train_tinystories.py   # PyTorch training, tokenizer, quantization, & emulator
│   └── verify_tinystories.py      # Golden reference generator for any input prompt
├── data/tinystories/
│   ├── TinyStories-subset.txt     # Downloaded TinyStories text corpus
│   └── vocab.json                 # 512-word vocabulary mapping
├── mem/gpt/               # Generated INT8 & INT32 hex memory tables
└── scripts/
    ├── train_tinystories.sh       # Standalone training script
    └── verify_tinystories.sh      # Fast hardware inference & verification script (~4s)
```
