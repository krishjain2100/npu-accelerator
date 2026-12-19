# Transformer (BERT / GPT) Benchmark

> **Current design: T13–T20 on top of T12b.** See [Current design](#current-design-t13t20). Sections T0–T12b and the routed results are measured history of earlier RTL, and they mention modules that no longer exist.

This records every quick win from `docs/optimizations/transformers.md` applied to the
complete BERT and GPT tops. Every row is a direct synthesis of the full
`bert_encoder_top` or `gpt_decoder_top`; no module-level extrapolation is used.
Steps are cumulative. The kept design is the chain
T1 → T2 → T3 → T8 → T5 + T10 → T2ff → T9 → Refactor → T12 → T12b. T9 changes only the BERT
classifier, so GPT goes straight from T2ff to the refactor. The refactor changes no
behaviour and is measured to confirm it. T4 was measured on top of T2ff and then
reverted; it has its own section at the end.

## Baseline configuration

- Source revision: `54a578a` (`File structure and local bit match`). T1–T8 were committed as `5758b98`. T5 + T10, T2ff and T9 were measured from the working tree, and T4 was measured and reverted. The refactor and T12 were measured from the `refactor-transformer` worktree (`tx-refactor`, `tx-T6div` on the server), which was based on the tree before `35eca97`. They are committed on top of `35eca97` (Harit Mangal's LeNet/AudioCNN work). That commit changes no transformer RTL; its `MEMORY_STYLE` parameter on `bram`/`packed_row_*` defaults to the previous forced `"block"`.
- FPGA: `xcu250-figd2104-2L-e` (1,728,000 LUT, 3,456,000 FF, 2,688 BRAM tiles, 12,288 DSP)
- Tool: Vivado 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)
- Synthesis tops: `bert_encoder_top` and `gpt_decoder_top` at canonical `P=16`
- Model shape: `SEQ_LEN=32`, `D_MODEL=64`, 4 heads, `D_K=D_V=16`, `D_FF=256`, 2 logical layers folded onto one physical block
- Weights: the trained/quantized tables in `system_verilog/mem/bert/` and `system_verilog/mem/gpt/`
- Flow: `system_verilog/vivado/benchmark_module_synth.tcl`. Its BERT/GPT branch passes all 18 ROM files explicitly; without it the standalone tops synthesize empty ROMs and the datapath is optimized away.
- Remote result directories: `~/Hardware-Project-tx-<step>/benchmark_results/tx_<step>_*_xcu250_2L_100mhz/{bert_encoder_top,gpt_decoder_top}/`. Local copies without checkpoints are in `benchmark_results/tx_*` (gitignored).

## Results at a glance

Post-synthesis results for every step. Rows are cumulative; T4 was measured and then reverted. The series ends at the **current design** for both models. Routed results are in the place-and-route section (T12b) and the current-design section; this table is post-synthesis. The per-step sections below give the design, verification, per-module attribution, timing and capacity for each change.

### BERT

| Step | LUT | FF | BRAM | DSP | WNS (ns) | Est. Fmax (MHz) | 100 MHz | Cycles | Est. latency (ms) | Power (W) | Max copies | Limiting |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| T0 | 187,618 | 52,395 | 178 | 2,176 | -24.640 | 28.87 | Missed | 97,622 | 3.38163 | 6.929 | 5 | DSP |
| T1 | 130,484 | 51,607 | 178 | 2,176 | -25.124 | 28.47 | Missed | 97,622 | 3.42888 | 6.054 | 5 | DSP |
| T2 | 129,533 | 60,581 | 178 | 1,792 | -24.906 | 28.65 | Missed | 97,622 | 3.40759 | 6.112 | 6 | DSP |
| T3 | 136,527 | 55,397 | 178 | 707 | -24.683 | 28.83 | Missed | 97,622 | 3.38582 | 5.613 | 12 | LUT |
| T8 | 136,590 | 55,383 | 178 | 705 | -24.657 | 28.85 | Missed | 97,622 | 3.38329 | 5.593 | 12 | LUT |
| T5 + T10 | 134,112 | 52,222 | 166 | 640 | -12.906 | 43.66 | Missed | 97,753 | 2.23913 | 5.395 | 12 | LUT |
| T2ff | 134,072 | 43,021 | 166 | 640 | -12.906 | 43.66 | Missed | 97,753 | 2.23913 | 5.317 | 12 | LUT |
| T9 | 132,595 | 43,338 | 166 | 640 | -6.047 | 62.32 | Missed | 97,754 | 1.56866 | 5.294 | 13 | LUT |
| Refactor | 132,591 | 43,468 | 166 | 640 | -6.074 | 62.21 | Missed | 97,754 | 1.57130 | 5.251 | 13 | LUT |
| T12 | 116,619 | 46,231 | 166 | 640 | +0.227 | 102.32 | **Met** | 97,820 | 0.95599 | 4.921 | 14 | LUT |
| T12b | 111,495 | 46,354 | 166 | 640 | +2.463 | 132.68 | **Met** | 97,853 | 0.73752 | 4.815 | 15 | LUT |
| **T13–T20 (current)** | 73,334 | 32,658 | 116 | 512 | +4.482 | 181.23 | **Met** | 58,149 | 0.32086 | 4.325 | 23 | LUT/BRAM |
| T4 (reverted; on T2ff) | 138,370 | 47,040 | 93 | 640 | -12.906 | 43.66 | Missed | 97,753 | 2.23913 | 5.171 | 12 | LUT |

### GPT

| Step | LUT | FF | BRAM | DSP | WNS (ns) | Est. Fmax (MHz) | 100 MHz | Cycles | Est. latency (ms) | Power (W) | Max copies | Limiting |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| T0 | 284,092 | 51,828 | 164.5 | 2,176 | -24.148 | 29.28 | Missed | 72,390 | 2.47197 | 7.206 | 5 | DSP |
| T1 | 225,221 | 51,096 | 164.5 | 2,176 | -24.258 | 29.19 | Missed | 72,390 | 2.47994 | 6.193 | 5 | DSP |
| T2 | 224,105 | 65,554 | 164.5 | 1,600 | -24.262 | 29.19 | Missed | 72,390 | 2.48023 | 6.105 | 7 | LUT/DSP |
| T3 | 227,109 | 59,950 | 164.5 | 565 | -24.769 | 28.76 | Missed | 72,390 | 2.51693 | 5.651 | 7 | LUT |
| T8 | 128,129 | 60,398 | 164.5 | 572 | -24.852 | 28.69 | Missed | 72,395 | 2.52311 | 5.660 | 13 | LUT |
| T5 + T10 | 129,314 | 58,492 | 152.5 | 448 | -6.097 | 62.12 | Missed | 72,465 | 1.16647 | 5.370 | 13 | LUT |
| T2ff | 129,405 | 44,477 | 152.5 | 448 | -6.046 | 62.32 | Missed | 72,465 | 1.16277 | 5.323 | 13 | LUT |
| Refactor | 130,271 | 44,610 | 152.5 | 448 | -6.074 | 62.21 | Missed | 72,465 | 1.16480 | 5.246 | 13 | LUT |
| T12 | 113,978 | 47,365 | 152.5 | 448 | +0.227 | 102.32 | **Met** | 72,505 | 0.70859 | 4.927 | 15 | LUT |
| T12b | 108,901 | 47,493 | 152.5 | 448 | +2.463 | 132.68 | **Met** | 72,525 | 0.54662 | 4.819 | 15 | LUT |
| **T13–T20 (current)** | 70,126 | 34,745 | 102.5 | 320 | +4.855 | 194.36 | **Met** | 44,887 | 0.23095 | 4.202 | 24 | LUT |
| T4 (reverted; on T2ff) | 133,896 | 48,944 | 79.5 | 448 | -6.046 | 62.32 | Missed | 72,465 | 1.16277 | 5.158 | 12 | LUT |

### Cumulative change from T0

| Model (final step) | LUT | FF | BRAM | DSP | Est. Fmax | Est. latency | Cycles | Power | Max throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT (T12b) | -40.57% | -11.53% | 178 → 166 (-6.74%) | -70.59% | 28.9 → 132.7 MHz (+359.60%) | **-78.19%** | +0.24% | -2.114 W | 1,479 → **20,338** inf/s (13.76×) |
| GPT (T12b) | -61.67% | -8.36% | 164.5 → 152.5 (-7.29%) | -79.41% | 29.3 → 132.7 MHz (+353.07%) | **-77.89%** | +0.19% | -2.387 W | 17,635 → **239,291** tok/s (13.57×) |
| BERT (current) | -60.91% | -37.67% | 178 → 116 (-34.83%) | -76.47% | 28.9 → 181.2 MHz (+527.7%) | **-90.51%** | -40.43% | -2.604 W | 1,479 → **71,681** inf/s (48.47×) |
| GPT (current) | -75.32% | -32.96% | 164.5 → 102.5 (-37.69%) | -85.29% | 29.3 → 194.4 MHz (+563.8%) | **-90.66%** | -37.99% | -3.004 W | 17,635 → **845,197** tok/s (47.93×) |

**On a routed basis (T12b).** The T12b rows above use the post-synthesis Fmax estimate (132.7 MHz). With the
routed results from the place-and-route section instead (BERT 110.9 MHz, 109,273 LUT; GPT 120.9 MHz,
106,965 LUT):

| Model | Routed Fmax | Latency | Max copies | Max throughput vs T0 |
|---|---:|---:|---:|---:|
| BERT | 110.9 MHz (vs 28.9 MHz at T0) | 3.382 → 0.882 ms (**−73.9%**) | 15 | 1,479 → **16,998** inf/s (**11.5×**) |
| GPT | 120.9 MHz (vs 29.3 MHz at T0) | 2.472 → 0.600 ms (**−75.7%**) | 16 | 17,635 → **232,506** tok/s (**13.2×**) |

T0 itself was never routed; its column uses the T0 post-synthesis estimate.

### Timing bottleneck progression

| Steps | BERT worst path | GPT worst path |
|---|---|---|
| T0 – T8 | Softmax 32-lane serial max (130–144 levels, ~34.5 ns) | Same (156–157 levels) |
| T5+T10, T2ff (and T4) | Classifier 130-term sum (134 levels, 22.8 ns) | Softmax divider (65 levels, 15.9 ns) |
| T9, Refactor | Softmax divider (65 levels, 15.9 ns) | Softmax divider (unchanged by the refactor) |
| T12 | One 8-step divider stage (26 levels, 9.6 ns), **met** | Same, **met** |
| T12b | One 6-step divider stage (20 levels, 7.4 ns), **met with +2.46 ns** | Same |
| T12b routed | `layer_id` fan-out to LayerNorm (1 level, 97% routing), **+0.98 ns** | Divider stage, **+1.73 ns** |
| T13–T17 | Divider stage, **+3.03 ns**, then **+2.84 ns** from T14 | Same |
| T13–T20 (current) | Softmax max tree (`sm_in_scores` → `max_reg`, 5.36 ns), **+4.48 ns** | Same path (4.99 ns), **+4.86 ns** |
| T13–T20 routed | LayerNorm reciprocal-root ROM to DSP (16 levels, 59% routing), **+2.52 ns** | LayerNorm mean-to-variance (21 levels, 67% routing), **+2.50 ns** |

## Functional baseline

| Model | Result | Cycles | Latency at 100 MHz (ms) | Golden output |
|---|---|---:|---:|---|
| BERT | PASS | 97,622 | 0.97622 | 64 `[CLS]` features; logits `[-41670, 31127]` → class 1 |
| GPT | PASS | 72,390 | 0.72390 | tokens `[45, 50, 9, 39, 37, 10, 9, 40, 53, 66, 26]` |

The BERT logits `[-41670, 31127]` in this log come from the weights used for these runs; the weights now in
`submission/` give `[-26498, 26037]` for the same sentence, and the same class. The `[-3124, 4795]` in
`docs/benchmarks/baseline.md` comes from an earlier export.

### Stage cycle breakdown

BERT, from the `tb_bert_encoder_top` trace:

| Step | Embedding | Layer 0 load | Layer 0 encoder (32 tokens) | Layer 1 load | Layer 1 encoder (`[CLS]` only) | Classifier + control | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0 – T8 | 867 | 2,176 | 85,085 | 2,176 | 7,306 | 12 | 97,622 |
| T5+T10, T2ff (and the reverted T4) | 899 | 2,176 | 85,181 | 2,176 | 7,309 | 12 | 97,753 |
| T9, Refactor | 899 | 2,176 | 85,181 | 2,176 | 7,309 | 13 | 97,754 |
| T12 | 899 | 2,176 | 85,245 | 2,176 | 7,311 | 13 | 97,820 |
| T12b | 899 | 2,176 | 85,277 | 2,176 | 7,312 | 13 | 97,853 |
| T13–T20 (current) | 899 | 0 | 51,499 | 0 | 5,743 | 8 | 58,149 |

T5 + T10's +131 cycles are +32 in the embedding (one LayerNorm cycle per token), +96
in layer 0 and +3 in layer 1. T9 adds one classifier cycle. T12 adds two cycles per
softmax row: +64 in layer 0 (32 rows) and +2 in layer 1.

GPT steady-state generated token (`cur_pos=6`), from the `tb_gpt_decoder_top` FSM trace:

| Step | Embed | L0 load | Decoder L0 | L1 load | Decoder L1 | LM-head load | LM head + argmax | Step/advance | Token spacing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0–T3 | 30 | 68 | 3,004 | 68 | 3,004 | 68 | 2,059 | 2 | 8,303 |
| T8 | 30 | 68 | 3,004 | 68 | 3,004 | 68 | 2,060 | 2 | 8,304 |
| T5+T10 – Refactor | 31 | 68 | 3,007 | 68 | 3,007 | 68 | 2,060 | 2 | 8,311 |
| T12 | 31 | 68 | 3,009 | 68 | 3,009 | 68 | 2,060 | 2 | 8,315 |
| T12b | 31 | 68 | 3,010 | 68 | 3,010 | 68 | 2,060 | 2 | 8,317 |

Each prompt token costs 6,175 cycles at T0 (no LM head). In the current design the spacing is **5,519 cycles**, with no load stages.

## Baseline post-synthesis results (T0)

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 187,618 (10.86%) | 52,395 (1.52%) | 178 (6.62%) | 2,176 (17.71%) | -24.640 | 34.640 | 28.87 | Missed | 6.929 | 3.38163 |
| GPT | 284,092 (16.44%) | 51,828 (1.50%) | 164.5 (6.12%) | 2,176 (17.71%) | -24.148 | 34.148 | 29.28 | Missed | 7.206 | 2.47197 |

`Critical path = 10.000 - WNS`. `Estimated Fmax = 1000 / critical path`. These are
post-synthesis, pre-place-and-route estimates. Vectorless power is a low-confidence
Vivado estimate, not measured board power.

### Baseline observations

- Both tops miss 100 MHz by about 24 ns. The worst path in both is the softmax `STEP1_MAX_SUB` 32-lane serial max search (130 levels BERT, 157 GPT).
- DSP limits replication for both (2,176 each, about 5 copies on the device).
- GPT is 51% larger than BERT in LUTs. `u_lm_head` alone uses 102,686 LUTs (36% of GPT).
- The 4 softmaxes use 29k LUTs each in BERT. The 3 LayerNorms use 576 DSPs each.

## Reproduction

```bash
# local: bit-exact checks
./system_verilog/scripts/run_transformer_blocks.sh
./system_verilog/scripts/run_attention.sh
./system_verilog/scripts/run_classifier.sh
./system_verilog/scripts/run_bert_top.sh
./system_verilog/scripts/verify_tinystories.sh

# Vivado host, inside an isolated copy of the working tree
source /tools/Xilinx/Vivado/2022.1/settings64.sh
for top in bert_encoder_top gpt_decoder_top; do
  out=benchmark_results/tx_<step>_xcu250_2L_100mhz/$top; mkdir -p $out
  vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e $top 16 10.0 $out
done
```

Each output directory keeps the checkpoint, flat and hierarchical utilization,
timing summary, high-fanout, clock-utilization and vectorless-power reports, plus
`summary.csv`, the log and the journal. Steps ran as separate snapshots, several
concurrently. Resource and timing results do not depend on server load.

## Optimization comparison rules

A result is comparable only when it uses the same part, clock, Vivado version,
memory files and flow, and only after the matching RTL simulations pass bit-exact.
Each section below reports absolute values, then changes against the **previous
step** (the cumulative design just before it). Every run finished with 0 errors
and 0 critical warnings.

## T1: narrow the softmax divider (48÷32 → 23÷13 bits)

Previous step: **T0**. Files: `softmax.sv`.

### Design

- `STEP3_DIVIDE` computed `(e[j] << 15) / exp_sum` with a 48-bit numerator and a 32-bit denominator, fully combinational, for each of the 32 softmax lanes. With 4 heads × 2 models that is 256 wide array dividers.
- The real ranges: `e[j]` ≤ 127 (8-bit exponent ROM), `exp_sum` ≤ 32 × 127 = 4,064 (12 bits), numerator ≤ 127 · 2¹⁵ (22 bits), and the quotient ≤ 2¹⁵ because `exp_sum ≥ e[j]`.
- The widths are now `SUM_W = clog2(P·255+1)`, `NUM_W = 8 + DIV_SCALE_BITS` and `QUO_W = DIV_SCALE_BITS + 1`: 23÷13 for `P=32`, sized for any 8-bit exponent. Integer division ignores leading zeros, so every quotient is identical.

### Functional verification

`tb_softmax` 80/80, `tb_layernorm` 80/80, `tb_attention` 512/512, BERT top and GPT top bit-exact.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,622 | 0.97622 | 97,622 | +0 (+0.00%) |
| GPT | PASS | 72,390 | 0.72390 | 72,390 | +0 (+0.00%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 130,484 (7.55%) | 51,607 (1.49%) | 178 (6.62%) | 2,176 (17.71%) | -25.124 | 35.124 | 28.47 | Missed | 6.054 | 3.42888 |
| GPT | 225,221 (13.03%) | 51,096 (1.48%) | 164.5 (6.12%) | 2,176 (17.71%) | -24.258 | 34.258 | 29.19 | Missed | 6.193 | 2.47994 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -57,134 (-30.45%) | -788 (-1.50%) | +0 (+0.00%) | +0 (+0.00%) | -0.484 | -1.38% | +0 | **+1.40%** | -0.875 |
| GPT | -58,871 (-20.72%) | -732 (-1.41%) | +0 (+0.00%) | +0 (+0.00%) | -0.110 | -0.32% | +0 | **+0.32%** | -1.013 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_softmax` (each of 4 heads) | LUT | 29,211 → **14,849** | 28,539 → **13,859** |
| `gen_heads[0].u_head` (whole head) | LUT | 33,935 → **19,588** | 33,168 → **18,548** |

- Four softmaxes account for most of each model's LUT saving. Vectorless power falls by about 0.9–1.0 W.
- Timing does not improve, because the divider was never on the worst path. The serial max search in the same module is longer.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 133 | 34.969 | 73.5% | same |
| GPT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 157 | 34.103 | 69.6% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 13 | 66 | 15 | 5 | 5 → **5** | DSP | 292 inf/s | 1,479 → **1,458** inf/s |
| GPT | 7 | 67 | 16 | 5 | 5 → **5** | DSP | 3,516 tok/s | 17,635 → **17,578** tok/s |

### Conclusions

- Largest LUT step for BERT (−30%). No cycle cost.
- The critical path is unchanged, so estimated Fmax stays at about 28.5–29 MHz.

## T2: skip the `post_proc` multiplier when `MULT == 1`

Previous step: **T1**. Files: `post_proc.sv`; all callers (`layernorm`, `softmax`, `attention_core`, `mhsa_core`, `ffn_core`, and the shared `lenet`/`audioCNN`/`mlp_core` instances).

### Design

- `post_proc` computed `s1_data × mult` (32×17 bits, about 2 DSPs per lane) even when `mult` was tied to 1. `mult` is a port, so Vivado never folded the constant. LeNet's reports already showed every one of its DSPs to be such an `×1` multiplier.
- A compile-time `MULT_IS_ONE` parameter, set by each caller only when every selectable `mult` is 1, replaces the product with a sign extension. A sim-only assertion fires if a flagged instance ever sees `mult != 1`.
- BERT uses `mult=1` only in its 3 LayerNorms. GPT uses `mult=1` in every `post_proc` except softmax (`mult=127`).
- The first version zero-extended negative values: an element of a `signed` packed array is unsigned in SystemVerilog. The measured version uses `48'($signed(...))`.

### Functional verification

Full transformer set (`tb_layernorm`, `tb_softmax`, `tb_attention`, `tb_mhsa`, `tb_encoder_block`, BERT, GPT) plus LeNet `tb_lenet` (`P=8`) and AudioCNN, all bit-exact.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,622 | 0.97622 | 97,622 | +0 (+0.00%) |
| GPT | PASS | 72,390 | 0.72390 | 72,390 | +0 (+0.00%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 129,533 (7.50%) | 60,581 (1.75%) | 178 (6.62%) | 1,792 (14.58%) | -24.906 | 34.906 | 28.65 | Missed | 6.112 | 3.40759 |
| GPT | 224,105 (12.97%) | 65,554 (1.90%) | 164.5 (6.12%) | 1,600 (13.02%) | -24.262 | 34.262 | 29.19 | Missed | 6.105 | 2.48023 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -951 (-0.73%) | +8,974 (+17.39%) | +0 (+0.00%) | -384 (-17.65%) | +0.218 | +0.62% | +0 | **-0.62%** | +0.058 |
| GPT | -1,116 (-0.50%) | +14,458 (+28.30%) | +0 (+0.00%) | -576 (-26.47%) | -0.004 | -0.01% | +0 | **+0.01%** | -0.088 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| LayerNorm `u_post_proc` (each of 3) | DSP | 128 → **0** | 128 → **0** |
| LayerNorm `u_post_proc` (each of 3) | FF | 1,603 → **4,611** | 1,603 → **4,611** |
| `gen_heads[0].u_head` | DSP | 96 → 96 | 96 → **64** |
| `u_post_wo` (W_O) | DSP | 32 → 32 | 32 → **0** |
| `u_ffn` | DSP | 32 → 32 | 32 → **0** |

- **FFs rise** (+9k BERT, +14.5k GPT). A DSP has built-in input and pipeline registers, and Vivado had folded the `s1_data`/`s2_data` stages into them. Without the DSP those stages become 64 lanes × (32+32+8) fabric FFs per LayerNorm `post_proc`. T2ff fixes this.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 144 | 34.751 | 71.3% | same |
| GPT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 157 | 34.107 | 69.6% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 13 | 57 | 15 | 6 | 5 → **6** | DSP | 293 inf/s | 1,458 → **1,761** inf/s |
| GPT | 7 | 52 | 16 | 7 | 5 → **7** | LUT/DSP | 3,515 tok/s | 17,578 → **24,607** tok/s |

### Conclusions

- −384 DSPs (BERT) and −576 DSPs (GPT) at zero cycle cost.
- The FF increase is fixed later by T2ff.

## T3: narrow the LayerNorm datapath

Previous step: **T2**. Files: `layernorm.sv`.

### Design

- Each LayerNorm runs 64 lanes, and there are 3 per model. Its arithmetic was 32×32 (`d·d`), 32×17 (`d·rsqrt`) and 48×8 (`·gamma`) per lane.
- The real ranges: `x`, mean ∈ [−128, 127] → `d = x − mean` fits **9 bits**; `d²` ≤ 65,025 (18 bits signed); the 64-term sum fits 22 bits; `rsqrt` ≤ 256 (9 bits, guaranteed by `EPSILON ≥ 1`, which is now checked at elaboration); `norm = d·rsqrt` fits **19 bits**.
- Only `scaled[31:0]` was ever kept, so `norm·gamma + beta` is computed with 32-bit wrap-around and gives identical low 32 bits.
- A width trap was caught before testing: a size cast makes its contents self-determined, so `d*d` gets its own 18-bit variable.

### Functional verification

`tb_layernorm` 80/80 (including the large-variance case), `tb_encoder_block`, `tb_embedding`, BERT, GPT bit-exact.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,622 | 0.97622 | 97,622 | +0 (+0.00%) |
| GPT | PASS | 72,390 | 0.72390 | 72,390 | +0 (+0.00%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 136,527 (7.90%) | 55,397 (1.60%) | 178 (6.62%) | 707 (5.75%) | -24.683 | 34.683 | 28.83 | Missed | 5.613 | 3.38582 |
| GPT | 227,109 (13.14%) | 59,950 (1.73%) | 164.5 (6.12%) | 565 (4.60%) | -24.769 | 34.769 | 28.76 | Missed | 5.651 | 2.51693 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | +6,994 (+5.40%) | -5,184 (-8.56%) | +0 (+0.00%) | -1,085 (-60.55%) | +0.223 | +0.64% | +0 | **-0.64%** | -0.499 |
| GPT | +3,004 (+1.34%) | -5,604 (-8.55%) | +0 (+0.00%) | -1,035 (-64.69%) | -0.507 | -1.46% | +0 | **+1.48%** | -0.454 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| Embedding LayerNorm own logic | DSP | 448 → **64** | 448 → **64** |
| LN1 own logic | DSP | 448 → **68** | 448 → **126** |
| LN2 own logic | DSP | 448 → **127** | 448 → **119** |
| `u_ln1` (whole) | LUT | 10,294 → **12,044** | 10,387 → **6,481** |
| `u_ln1` (whole) | FF | 7,772 → **6,208** | 7,778 → **5,682** |

- The largest DSP step. Some of the 9×9 multipliers now map to LUTs (+3k to +7k LUTs).
- FFs fall by about 5k, because `diff_reg` shrinks from 64 × 32 to 64 × 9 bits.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 130 | 34.528 | 73.9% | same |
| GPT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 156 | 34.614 | 69.4% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 12 | 62 | 15 | 17 | 6 → **12** | LUT | 295 inf/s | 1,761 → **3,544** inf/s |
| GPT | 7 | 57 | 16 | 21 | 7 → **7** | LUT | 3,464 tok/s | 24,607 → **24,248** tok/s |

### Conclusions

- BERT −1,085 DSPs and GPT −1,035 DSPs. DSP stops being the replication limit for both models; LUT takes over.

## T8: LM-head bias read and registered argmax tree (GPT)

Previous step: **T3**. Files: `lm_head.sv`; `post_proc.sv` (product-register trim).

### Design

- `lm_head` read `b_mem[mm_c_base + l]` for 16 lanes in one cycle. `mm_c_base` is a runtime 16-bit value, so each lane became a full 512-way × 32-bit mux. The same cycle then ran a 16-step serial compare chain.
- `mm_c_base` is always a group start, so the bias is now indexed `b_mem[(mm_c_base >> LP) * P + l]`: a 32-entry function of the group for each lane. The bias add is registered.
- The argmax is a registered pairwise tree. The higher-index side wins only when strictly greater, which keeps the serial scan's lowest-index-wins tie rule. The FSM waits for both new stages to drain (+1 cycle per LM-head call).
- Also in this step: the 48-bit `post_proc` product register is no longer used when `MULT_IS_ONE`.

### Functional verification

Full transformer set, LeNet and AudioCNN, all bit-exact. GPT tokens match at +1 cycle per LM-head call (2,059 → 2,060).

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,622 | 0.97622 | 97,622 | +0 (+0.00%) |
| GPT | PASS | 72,395 | 0.72395 | 72,390 | +5 (+0.01%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 136,590 (7.90%) | 55,383 (1.60%) | 178 (6.62%) | 705 (5.74%) | -24.657 | 34.657 | 28.85 | Missed | 5.593 | 3.38329 |
| GPT | 128,129 (7.41%) | 60,398 (1.75%) | 164.5 (6.12%) | 572 (4.65%) | -24.852 | 34.852 | 28.69 | Missed | 5.660 | 2.52311 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | +63 (+0.05%) | -14 (-0.03%) | +0 (+0.00%) | -2 (-0.28%) | +0.026 | +0.08% | +0 | **-0.07%** | -0.020 |
| GPT | -98,980 (-43.58%) | +448 (+0.75%) | +0 (+0.00%) | +7 (+1.24%) | -0.083 | -0.24% | +5 | **+0.25%** | +0.009 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_lm_head` (whole) | LUT | n/a | 102,686 → **3,613** |
| `u_lm_head` own logic | LUT | n/a | 82,591 → **1,751** |
| `u_lm_head/u_matmul_lm` | LUT | n/a | 19,647 → **1,432** |
| `u_lm_head` (whole) | FF | n/a | 1,830 → **2,355** |
| LayerNorm `u_post_proc` (each of 3) | FF | 4,612 → 4,612 | 4,610 → **4,611** |

- The registered tree also stops Vivado from duplicating the matmul output logic that fed the old cone (19,647 → 1,432 LUTs).
- **The product-register trim had no effect** (LayerNorm `post_proc` FFs stay at about 4,610). The extra FFs from T2 are the `s1`/`s2` data stages, not the product register. That is fixed by T2ff.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 130 | 34.502 | 73.9% | same |
| GPT | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` | 156 | 34.697 | 69.3% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 12 | 62 | 15 | 17 | 12 → **12** | LUT | 296 inf/s | 3,544 → **3,547** inf/s |
| GPT | 13 | 57 | 16 | 21 | 7 → **13** | LUT | 3,455 tok/s | 24,248 → **44,919** tok/s |

### Conclusions

- GPT −98,980 LUTs (−43.6%). GPT copies on the device go from 7 to 13. BERT is unaffected.

## T5 + T10: narrow the score path and register the reductions

Previous step: **T8**. Files: `attention_core.sv`, `softmax.sv`, `layernorm.sv`, `tb_attention.sv` (score-RAM stride).

### Design

- **T5.** |q·k| ≤ D_K · 128 · 128 = 262,144, so raw scores are stored at their exact **20 bits** (score-RAM row 512 → 320 bits). After `>>> SCALE_SHIFT` (7) they fit **13 bits**, and softmax runs at `SCORE_WIDTH = 13` instead of 32. Raw scores are stored, not pre-shifted, so `tb_attention`'s raw-score check stays meaningful. Its read stride now comes from the same width formula.
- **T10, softmax.** The 32-lane serial `first_active` max chain becomes a pairwise tree with its own registered state (`STEP1_MAX`), and the exponent sum becomes a pairwise tree. Masked lanes never win, so the max value is unchanged.
- **T10, LayerNorm.** The mean and the sum of squares become pairwise trees. The variance is registered before the divide and the `rsqrt` range compare (new `CALC_ADDR` state).
- Each softmax and LayerNorm call takes one extra cycle (9 → 10 in the unit tests).

### Functional verification

Full transformer set bit-exact (`tb_attention` 512/512 at 1,906 cycles vs 1,890).

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,753 | 0.97753 | 97,622 | +131 (+0.13%) |
| GPT | PASS | 72,465 | 0.72465 | 72,395 | +70 (+0.10%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 134,112 (7.76%) | 52,222 (1.51%) | 166 (6.18%) | 640 (5.21%) | -12.906 | 22.906 | 43.66 | Missed | 5.395 | 2.23913 |
| GPT | 129,314 (7.48%) | 58,492 (1.69%) | 152.5 (5.67%) | 448 (3.65%) | -6.097 | 16.097 | 62.12 | Missed | 5.370 | 1.16647 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -2,478 (-1.81%) | -3,161 (-5.71%) | -12 (-6.74%) | -65 (-9.22%) | +11.751 | +51.30% | +131 | **-33.82%** | -0.198 |
| GPT | +1,185 (+0.92%) | -1,906 (-3.16%) | -12 (-7.29%) | -124 (-21.68%) | +18.755 | +116.51% | +70 | **-53.77%** | -0.290 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_score_ram` (each of 4) | BRAM | 7.5 → **4.5** | 7.5 → **4.5** |
| `u_softmax` (each of 4) | LUT | 14,153 → **12,387** | 13,859 → **12,772** |
| `u_softmax` (each of 4) | FF | 3,203 → **2,828** | 3,212 → **2,826** |
| `gen_heads[0].u_head` | LUT | 19,318 → **17,338** | 18,487 → **16,754** |
| `u_ln1` (whole) | LUT | 11,963 → **11,727** | 6,481 → **11,728** |

- This step moves timing for the first time: the softmax max search leaves the worst path.
- BERT's next worst path is the classifier's 130-term single-cycle sum (fixed by T9). GPT's is the softmax divider.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_cls_head`: `prod_neg` → `acc_neg` (130-term sum in one cycle) | 134 | 22.751 | 62.2% | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` |
| GPT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) | 65 | 15.942 | 59.0% | `u_softmax` `STEP1_MAX_SUB`: 32-lane serial max → `exp_rom_addr` |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 12 | 66 | 16 | 19 | 12 → **12** | LUT | 447 inf/s | 3,547 → **5,359** inf/s |
| GPT | 13 | 59 | 17 | 27 | 13 → **13** | LUT | 7,475 tok/s | 44,919 → **97,173** tok/s |

### Conclusions

- Estimated Fmax: BERT 28.9 → 43.7 MHz (+51%), GPT 28.7 → 62.1 MHz (+117%), for +0.13% / +0.10% cycles.
- −12 BRAM per model from the narrower score RAM.

## T2ff: pipeline only the 8-bit `q` in `post_proc` (`MULT_IS_ONE`)

Previous step: **T5 + T10**. Files: `post_proc.sv`.

### Design

- With `MULT_IS_ONE`, the round-and-saturate (`requant`) is applied at the input, and only the 8-bit `q` travels the three pipeline stages: 24 FFs per lane instead of 72. Latency is unchanged, so no caller is affected.
- The 32-bit `s1_data`/`s2_data` stages remain only where `out_group_raw` is used. Vivado trims them elsewhere, as in LayerNorm.
- Dropping a pipeline stage instead was rejected, because several callers time off `post_proc`.

### Functional verification

Full transformer set plus LeNet, AudioCNN and MLP, all bit-exact, with unchanged cycles.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,753 | 0.97753 | 97,753 | +0 (+0.00%) |
| GPT | PASS | 72,465 | 0.72465 | 72,465 | +0 (+0.00%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 134,072 (7.76%) | 43,021 (1.24%) | 166 (6.18%) | 640 (5.21%) | -12.906 | 22.906 | 43.66 | Missed | 5.317 | 2.23913 |
| GPT | 129,405 (7.49%) | 44,477 (1.29%) | 152.5 (5.67%) | 448 (3.65%) | -6.046 | 16.046 | 62.32 | Missed | 5.323 | 1.16277 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -40 (-0.03%) | -9,201 (-17.62%) | +0 (+0.00%) | +0 (+0.00%) | +0.000 | +0.00% | +0 | **+0.00%** | -0.078 |
| GPT | +91 (+0.07%) | -14,015 (-23.96%) | +0 (+0.00%) | +0 (+0.00%) | +0.051 | +0.32% | +0 | **-0.32%** | -0.047 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| LayerNorm `u_post_proc` (each of 3) | FF | 4,612 → **1,540** | 4,610 → **1,538** |
| LayerNorm `u_post_proc` (each of 3) | LUT | 3,012 → 3,012 | 3,012 → 3,012 |
| `u_post_wo` (W_O) | FF | 422 → 422 | 1,174 → **150** |
| `u_ffn` | FF | 2,180 → 2,180 | 3,442 → **2,674** |

- Each LayerNorm `post_proc` goes from 4,610 to 1,538 FFs, back near its T0 level of 1,603.
- GPT saves more because its attention, W_O and FFN `post_proc`s are also `MULT_IS_ONE`.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_cls_head`: `prod_neg` → `acc_neg` (130-term sum in one cycle) | 134 | 22.751 | 62.2% | same |
| GPT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) | 65 | 15.891 | 58.9% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 12 | 80 | 16 | 19 | 12 → **12** | LUT | 447 inf/s | 5,359 → **5,359** inf/s |
| GPT | 13 | 77 | 17 | 27 | 13 → **13** | LUT | 7,499 tok/s | 97,173 → **97,482** tok/s |

### Conclusions

- BERT −9,201 FFs (−17.6%), GPT −14,015 FFs (−24.0%). LUT, BRAM, DSP, timing and cycles are unchanged.

## T9: classifier dot product as a two-stage tree (BERT)

Previous step: **T2ff**. Files: `classifier_head.sv`.

### Design

- `ACCUM_STAGE` summed 2 × 64 INT8 products plus bias in one cycle: a 130-term carry chain, BERT's worst path after T5 + T10.
- It now sums groups of 8 as trees (registered), then the 8 group sums plus bias as a tree (new `ACCUM2_STAGE`). Integer addition is associative, so the logits are identical. The classifier takes 6 cycles instead of 5.
- GPT has no classifier and is unaffected; its final configuration is T2ff.
- These numbers are from the final tree (T2ff + T9, no T4). T9 was first measured on top of T4 and gave the same deltas (−1,477 LUT, +317 FF, +6.859 ns WNS), so the effect does not depend on T4.

### Functional verification

`tb_classifier_head` and BERT top bit-exact (logits `[-41670, 31127]`).

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,754 | 0.97754 | 97,753 | +1 (+0.00%) |
| GPT | n/a (not affected) | | | | |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 132,595 (7.67%) | 43,338 (1.25%) | 166 (6.18%) | 640 (5.21%) | -6.047 | 16.047 | 62.32 | Missed | 5.294 | 1.56866 |
| GPT | unchanged from the previous step (no `classifier_head`) | | | | | | | | | |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -1,477 (-1.10%) | +317 (+0.74%) | +0 (+0.00%) | +0 (+0.00%) | +6.859 | +42.74% | +1 | **-29.94%** | -0.023 |
| GPT | — | — | — | — | — | — | — | — | — |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_cls_head` | LUT | 6,151 → **4,436** | n/a |
| `u_cls_head` | FF | 2,327 → **2,644** | n/a |

- BERT's worst path becomes the softmax divider, the same wall GPT hit after T5 + T10.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) | 65 | 15.892 | 58.9% | `u_cls_head`: `prod_neg` → `acc_neg` (130-term sum in one cycle) |
| GPT | unchanged | | | | |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 13 | 79 | 16 | 19 | 12 → **13** | LUT | 637 inf/s | 5,359 → **8,287** inf/s |
| GPT | | | | | unchanged | | | |

### Conclusions

- BERT estimated Fmax 43.7 → 62.3 MHz (+43%) for +1 cycle. Both models now run at about 62 MHz, limited by the softmax divider.

## Refactor: modular, readable transformer RTL (no functional change)

Previous step: **T9**. Files: new `transformer_block.sv`, `ln_row_stage.sv`, `sat_add_i8.sv`, `tree_sum.sv`, `tree_argmax.sv`; removed `encoder_block.sv`, `decoder_block.sv`, `embedding.sv`, `matmul_v1.sv`, `mlp_v1.sv`, `mlp_v2.sv`; edits to `attention_core`, `softmax`, `layernorm`, `classifier_head`, `lm_head`, `embedding_layer`, `mhsa_core`, `ffn_core`, the tops, five testbenches, four run scripts and four docs.

### Design

- **One transformer block.** `encoder_block` and `decoder_block` were about 95% identical; they are merged into `transformer_block` with a `CAUSAL` parameter (BERT 0, GPT 1). The decoder-only ports (`kv_cache_en`, `cur_pos`) default to 0.
- **`ln_row_stage`.** The gather → LayerNorm → scatter sequencer was written out four times (LN1 and LN2 in both blocks). It is now one module. It advances only while the parent is in its stage (`en`), resets on the same edge the parent enters it (`clear`), and signals completion combinationally (`finish`) in the same cycle the old code changed state, so no cycle is added.
- **Shared helpers.** The 5 saturating INT8 adds became `sat_add_i8`. The 7 hand-written pairwise trees (softmax max and sum, LayerNorm mean and variance sums, classifier sums, LM-head argmax) became `tree_sum` and `tree_argmax`. `tree_argmax` keeps the lowest-index-wins tie rule. The trees use constant-step loops, which removed all 48 Icarus loop warnings.
- **`attention_core` FSM.** The matmul launch / done-latch code repeated in 5 states is one shared block; each state keeps only its transition.
- **Real-model defaults.** `attention_core`, `mhsa_core`, `ffn_core` and `layernorm` defaulted to a 16/16/2/64 toy shape; they now default to the shipped model (SEQ 32, D_MODEL 64, 4 heads, D_FF 256, 2 layers). The four users that relied on the old single-layer or single-head defaults now pass them explicitly.
- **Dead code.** `matmul_v1`, `mlp_v1` and `mlp_v2` were instantiated nowhere. `embedding.sv` duplicated `embedding_layer.sv`; `tb_embedding` now tests the production `embedding_layer`.
- **Testbench probes.** Debug-only prints that reach into internals are behind `` `ifdef MHSA_DEBUG `` / `` `ifdef BERT_DEBUG ``. One of them had used a 32-bit score stride since T5 (scores are 20 bits) and printed garbage; it is fixed. Probes that are real checks are unchanged.

### Functional verification

Full regression bit-exact. A cycle fingerprint (every cycle count and FSM transition time the tests print: 20 values for BERT, 83 for GPT) is identical to the pre-refactor tree for every test except `tb_embedding`. That one now tests `embedding_layer` instead of the deleted `embedding.sv` (242 → 258 cycles), and it also passes at the full model shape (2,048/2,048 elements).

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,754 | 0.97754 | 97,754 | +0 (+0.00%) |
| GPT | PASS | 72,465 | 0.72465 | 72,465 | +0 (+0.00%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 132,591 (7.67%) | 43,468 (1.26%) | 166 (6.18%) | 640 (5.21%) | -6.074 | 16.074 | 62.21 | Missed | 5.251 | 1.57130 |
| GPT | 130,271 (7.54%) | 44,610 (1.29%) | 152.5 (5.67%) | 448 (3.65%) | -6.074 | 16.074 | 62.21 | Missed | 5.246 | 1.16480 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -4 (-0.00%) | +130 (+0.30%) | +0 (+0.00%) | +0 (+0.00%) | -0.027 | -0.17% | +0 | **+0.17%** | -0.043 |
| GPT | +866 (+0.67%) | +133 (+0.30%) | +0 (+0.00%) | +0 (+0.00%) | -0.028 | -0.17% | +0 | **+0.17%** | -0.077 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_ln1` (now `ln_row_stage`) | LUT | 11,727 → **14,385** | 11,728 → **14,383** |
| `u_ln1` (now `ln_row_stage`) | FF | 3,186 → **4,830** | 3,186 → **4,830** |
| Block's own logic `(u_encoder)` / `(u_decoder)` | FF | 3,593 → **401** | 3,593 → **401** |
| Top-level row `(…_top)` | LUT | 14,534 → **9,976** | 13,841 → **10,367** |
| `u_softmax` (each of 4) | LUT | 12,394 → **12,362** | 12,838 → **12,703** |

- The LayerNorm gather/scatter buffers moved from the block's own logic (3,593 → 401 FFs) into the `ln_row_stage` instances (3,186 → 4,830 FFs each). That is a relocation; net FFs change by +130 (BERT) and +133 (GPT).
- Vivado also credits about 2.7k more LUTs to each `ln_row_stage` and about 3.5k fewer to the top-level row: the same hierarchy re-attribution noted in the earlier steps. Net LUTs: −4 (BERT), +866 (GPT, +0.67%).

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) | 65 | 15.919 | 59.0% | same |
| GPT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) | 65 | 15.919 | 59.0% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 13 | 79 | 16 | 19 | 13 → **13** | LUT | 636 inf/s | 8,287 → **8,273** inf/s |
| GPT | 13 | 77 | 17 | 27 | 13 → **13** | LUT | 7,486 tok/s | 97,482 → **97,312** tok/s |

### Conclusions

- Resource-neutral within 0.7% LUT, with the same worst path and WNS within 0.03 ns, at zero cycle cost.
- About 1,300 fewer lines (39 files changed: +201 / −1,960 in edited files, plus 653 lines in the five new modules).

## T12: multi-cycle softmax divider (3 cycles, 8 quotient bits per cycle)

Previous step: **Refactor**. Files: `softmax.sv`.

### Design

- After T9 the worst path in both models was the single-cycle 23÷13-bit divide in `STEP3_DIVIDE` (65 levels, 15.9 ns).
- It is now an iterative restoring divider. `STEP3_SUM` loads each lane's numerator `e_j << 15` (padded to 24 bits) and clears the remainder and quotient. `STEP3_DIVIDE` then runs 8 long-division steps per cycle for `DIV_CYCLES = 3` cycles and passes the quotients to `post_proc`. The `exp_sum > 0` guard is kept.
- **Not a 3-stage pipeline.** Softmax processes one row per call, so a pipeline would never fill. Reusing one 8-step stage for 3 cycles has the same latency (+2 cycles per call) and the same per-cycle path, with about a third of the divider logic.
- **Exactness.** Restoring long division gives `floor(num / den)` exactly. A bit-accurate model of the RTL loop, at the RTL widths, matches floor division for all 3,068,670 reachable (exponent, sum) pairs at `P = 16` and `P = 32`.
- **Naming.** This is not the plan's T6, which shares one divider across the 32 lanes (+31 cycles per row) and is still open. The server directory for this run is `tx-T6div`.

### Functional verification

`tb_softmax` 80/80 (12 cycles, was 10), `tb_attention` 512/512 (1,938 cycles, was 1,906), `tb_mhsa`, `tb_encoder_block`, BERT and GPT bit-exact. Every test that does not use softmax is cycle-identical.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,820 | 0.97820 | 97,754 | +66 (+0.07%) |
| GPT | PASS | 72,505 | 0.72505 | 72,465 | +40 (+0.06%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 116,619 (6.75%) | 46,231 (1.34%) | 166 (6.18%) | 640 (5.21%) | +0.227 | 9.773 | 102.32 | Met | 4.921 | 0.95599 |
| GPT | 113,978 (6.60%) | 47,365 (1.37%) | 152.5 (5.67%) | 448 (3.65%) | +0.227 | 9.773 | 102.32 | Met | 4.927 | 0.70859 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -15,972 (-12.05%) | +2,763 (+6.36%) | +0 (+0.00%) | +0 (+0.00%) | +6.301 | +64.47% | +66 | **-39.16%** | -0.330 |
| GPT | -16,293 (-12.51%) | +2,755 (+6.18%) | +0 (+0.00%) | +0 (+0.00%) | +6.301 | +64.47% | +40 | **-39.17%** | -0.319 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_softmax` (each of 4) | LUT | 12,362 → **8,335** | 12,703 → **8,643** |
| `u_softmax` (each of 4) | FF | 2,826 → **3,514** | 2,845 → **3,534** |
| `gen_heads[0].u_head` | LUT | 17,424 → **13,804** | 16,921 → **13,272** |
| `u_mhsa` (whole) | LUT | 71,583 → **57,106** | 69,706 → **55,122** |

- Each softmax drops 4.06k LUTs (−32%) and gains about 690 FFs for the divider state (remainder, numerator and quotient per lane).
- The worst path is still in the softmax, but it is now one 8-step divider stage: 26 levels, 9.6 ns.

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` (one 8-step divider stage) | 26 | 9.618 | 60.0% | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) |
| GPT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` (one 8-step divider stage) | 26 | 9.618 | 60.0% | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 14 | 74 | 16 | 19 | 13 → **14** | LUT | 1,046 inf/s | 8,273 → **14,644** inf/s |
| GPT | 15 | 72 | 17 | 27 | 13 → **15** | LUT | 12,306 tok/s | 97,312 → **184,587** tok/s |

### Conclusions

- **Both models meet 100 MHz post-synthesis** (WNS +0.227 ns, 102.3 MHz), at a cost of +66 BERT cycles (+0.07%) and +4 cycles per GPT token.
- LUTs −12% for both models; FFs +6%. FFs are not the replication limit.
- The +0.227 ns margin is pre-route and thin. Place and route should confirm it before relying on 100 MHz. If routed timing misses, `DIV_CYCLES = 4` (6 steps per cycle) adds one more cycle per call for more margin.

## T12b: `DIV_CYCLES = 4` (6 quotient bits per cycle)

Previous step: **T12**. Files: `softmax.sv` (one parameter default: `DIV_CYCLES` 3 → 4).

### Design

- T12 met 100 MHz post-synthesis with only +0.227 ns, and every one of the ~2,500 worst paths was its 8-step divider stage. The rest of the softmax had +4.18 ns of slack and everything outside it +4.84 ns, so the divider stage alone set the margin.
- `DIV_CYCLES = 4` gives `DIV_STEPS = ceil(23 / 4) = 6` long-division steps per cycle. The numerator padding is still 24 bits (6 × 4), so no other RTL changes.
- It is the same algorithm, so it is still exact: the bit-accurate model matches floor division for all 3,068,670 reachable (exponent, sum) pairs at `P = 16` and `P = 32`, with 4 cycles × 6 steps.

### Functional verification

Full regression bit-exact: `tb_softmax` 80/80 (13 cycles, was 12), `tb_attention` 512/512 (1,954 cycles, was 1,938), `tb_mhsa`, `tb_encoder_block`, BERT and GPT. The unified top (`run_unified_accelerator.sh`) passes all five models bit-exactly, now with a real BERT golden-logit check.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,853 | 0.97853 | 97,820 | +33 (+0.03%) |
| GPT | PASS | 72,525 | 0.72525 | 72,505 | +20 (+0.03%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 111,495 (6.45%) | 46,354 (1.34%) | 166 (6.18%) | 640 (5.21%) | +2.463 | 7.537 | 132.68 | Met | 4.815 | 0.73752 |
| GPT | 108,901 (6.30%) | 47,493 (1.37%) | 152.5 (5.67%) | 448 (3.65%) | +2.463 | 7.537 | 132.68 | Met | 4.819 | 0.54662 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -5,124 (-4.39%) | +123 (+0.27%) | +0 (+0.00%) | +0 (+0.00%) | +2.236 | +29.67% | +33 | **-22.85%** | -0.106 |
| GPT | -5,077 (-4.45%) | +128 (+0.27%) | +0 (+0.00%) | +0 (+0.00%) | +2.236 | +29.67% | +20 | **-22.86%** | -0.108 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_softmax` (each of 4) | LUT | 8,335 → **6,925** | 8,643 → **7,227** |
| `u_softmax` (each of 4) | FF | 3,514 → **3,544** | 3,534 → **3,566** |
| `gen_heads[0].u_head` | LUT | 13,804 → **12,548** | 13,272 → **12,004** |
| `u_mhsa` (whole) | LUT | 57,106 → **52,075** | 55,122 → **50,041** |

- A 6-step stage needs less logic than an 8-step one, so the design also gets smaller: about −1.3k LUTs per softmax, −5.1k per model.
- The worst path is still a divider stage, now 20 logic levels and 7.4 ns (it was 26 levels and 9.6 ns).

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` (one 6-step divider stage) | 20 | 7.382 | 60.2% | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` (one 8-step divider stage) |
| GPT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` (one 6-step divider stage) | 20 | 7.382 | 60.2% | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` (one 8-step divider stage) |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 15 | 74 | 16 | 19 | 14 → **15** | LUT | 1,356 inf/s | 14,644 → **20,338** inf/s |
| GPT | 15 | 72 | 17 | 27 | 15 → **15** | LUT | 15,953 tok/s | 184,587 → **239,291** tok/s |

### Conclusions

- Post-synthesis WNS goes from +0.227 to **+2.463 ns** (102.3 → 132.7 MHz estimated), for +33 BERT cycles (+0.03%) and +2 per GPT token.
- LUTs −4.4% (BERT) and −4.5% (GPT). FFs are unchanged within 0.3%.
- Place and route confirms 100 MHz with margin; see the next section.

## Place and route (T12b)

The first full implementation of the transformer tops. `system_verilog/vivado/benchmark_module_impl.tcl`
synthesizes the top **out of context**, then runs `opt_design`, `place_design`, `phys_opt_design` and
`route_design`. Out of context is needed because `gpt_decoder_top` has 757 ports and the package has
676 pins. The clock port is declared as driven by a global clock buffer (`HD.CLK_SRC`), so clock routing
and skew are modelled. The ports are unconstrained, so only register-to-register paths are timed: the
internal timing that sets the clock rate. Same part, Vivado 2022.1, 10 ns clock, `P = 16`.

| Model | Routed WNS (ns) | Routed Fmax (MHz) | 100 MHz | Hold WHS (ns) | Routing | LUT | FF | BRAM | DSP | Power (W) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| BERT | **+0.982** | **110.9** | **Met** | +0.010 | 194,392 / 194,392 nets, 0 errors | 109,273 | 46,352 | 166 | 640 | 4.675 |
| GPT | **+1.726** | **120.9** | **Met** | +0.010 | 183,247 / 183,247 nets, 0 errors | 106,965 | 47,493 | 152.5 | 448 | 4.533 |

Both runs finished with 0 errors and 0 critical warnings. Routed Fmax = `1000 / (10 - WNS)`. Power is
Vivado's routed estimate, not a board measurement.

### Change from post-synthesis to routed

| Model | Post-synthesis WNS | Post-placement WNS | Routed WNS | Routed worst path |
|---|---:|---:|---:|---|
| BERT | +2.463 ns | +2.141 ns | **+0.982 ns** | `enc_layer_id_reg` → LN2 `post_proc` DSP input: 1 logic level, 8.47 ns, **97% routing** |
| GPT | +2.463 ns | +2.331 ns | **+1.726 ns** | softmax divider stage `exp_sum` → `div_rem`: 25 levels, 8.28 ns, 59% routing |

- **Routing costs 0.7–1.5 ns** of the post-synthesis margin. T12's +0.227 ns post-synthesis margin
  would very likely not have survived routing. T12b's extra margin is what lets routed timing close.
- **BERT's routed worst path is wiring, not logic.** The `layer_id` register drives the gamma/beta
  selection of every LayerNorm (64 lanes × 3 instances) across the die, so one flip-flop's fan-out
  spans long routes. Duplicating that register near each LayerNorm, or registering the selected
  gamma/beta once per layer, is a cheap fix.
- **GPT's routed worst path is still the divider stage**, with 1.7 ns to spare.
- **Hold is met.** +0.010 ns is a normal post-route value: the router adds just enough delay.

LUTs are about 2% lower after implementation than the post-synthesis count, because `opt_design`
removes more logic. The step tables use post-synthesis numbers only; routed numbers are not mixed in.

## Reverted experiment — T4: put shallow memories in LUTRAM

Previous step: **T2ff**. Files: `bram.sv`, `packed_row_ram.sv`, `packed_row_rom.sv`.

### Design

- `bram.sv` forced `ram_style = "block"` on every memory. A BRAM36 is at most 72 bits wide, so a 128- to 512-bit row costs 2–8 tiles whatever its depth.
- `bram` now takes a `RAM_STYLE` parameter. `packed_row_ram`/`packed_row_rom` default it to `"distributed"` for ≤ 64 rows and `"block"` otherwise. A one-module Vivado test confirmed that 2022.1 honours a parameter-valued `ram_style` (64 × 512: block = 7.5 BRAM, distributed = 0 BRAM + 512 LUTRAM).
- The read stays registered, so latency is unchanged. The array name `memory` is unchanged too, so testbench probes still work.
- Affected per model: 4 score RAMs, 20 Q/K/K^T/V/A RAMs, and the 2 FFN bias ROMs.

### Functional verification

Full transformer set, LeNet, AudioCNN, MLP, plus `tb_conv_layer` and `tb_packed_activations` (which write/read `packed_row_*` memories hierarchically), all bit-exact.

| Model | Result | Cycles | 100 MHz latency (ms) | Previous cycles | Change |
|---|---|---:|---:|---:|---:|
| BERT | PASS | 97,753 | 0.97753 | 97,753 | +0 (+0.00%) |
| GPT | PASS | 72,465 | 0.72465 | 72,465 | +0 (+0.00%) |

### Direct post-synthesis results

| Model | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 138,370 (8.01%) | 47,040 (1.36%) | 93 (3.46%) | 640 (5.21%) | -12.906 | 22.906 | 43.66 | Missed | 5.171 | 2.23913 |
| GPT | 133,896 (7.75%) | 48,944 (1.42%) | 79.5 (2.96%) | 448 (3.65%) | -6.046 | 16.046 | 62.32 | Missed | 5.158 | 1.16277 |

### Change against the previous step

| Model | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | +4,298 (+3.21%) | +4,019 (+9.34%) | -73 (-43.98%) | +0 (+0.00%) | +0.000 | +0.00% | +0 | **+0.00%** | -0.146 |
| GPT | +4,491 (+3.47%) | +4,467 (+10.04%) | -73 (-47.87%) | +0 (+0.00%) | +0.000 | +0.00% | +0 | **+0.00%** | -0.165 |

### Where the changes come from

From the hierarchical utilization reports, previous → this step, per instance.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_score_ram` (each of 4) | BRAM | 4.5 → **0** | 4.5 → **0** |
| `u_score_ram` (each of 4) | LUTRAM | 0 → **208** | 0 → **208** |
| `u_q` (same for `u_k/kt/v/a`; each of 4) | BRAM | 2 → **0** | 2 → **0** |
| `u_q` (each of 4) | LUTRAM | 0 → **128** | 0 → **128** |
| `ffn_core.u_b1` | BRAM | 7.5 → **0** | 7.5 → **0** |
| `ffn_core.u_b1` | LUTRAM | 0 → **512** | 0 → **512** |
| `ffn_core.u_b2` | BRAM | 7.5 → **0** | 7.5 → **0** |

- −73 BRAM per model, exactly the 73 nearly-empty tiles counted in the BRAM-efficiency analysis below.
- Cost: about +4.3–4.5k LUTs (LUTRAM) and +4.0–4.5k FFs (one output register per bit).

### Timing bottleneck

| Model | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share | Previous worst path |
|---|---|---:|---:|---:|---|
| BERT | `u_cls_head`: `prod_neg` → `acc_neg` (130-term sum in one cycle) | 134 | 22.751 | 62.2% | same |
| GPT | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `pp_in_data` (23÷13 divide in one cycle) | 65 | 15.891 | 58.9% | same |

### Capacity for parallel copies

| Model | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (previous → this) | Limiting resource | Per-copy throughput | Max throughput at estimated Fmax (previous → this) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 12 | 73 | 28 | 19 | 12 → **12** | LUT | 447 inf/s | 5,359 → **5,359** inf/s |
| GPT | 12 | 70 | 33 | 27 | 13 → **12** | LUT | 7,499 tok/s | 97,482 → **89,983** tok/s |

### Conclusions

- BRAM halves for both models (BERT 166 → 93, GPT 152.5 → 79.5).
- **It is a trade-off for a transformer on its own.** Both models are LUT-limited, so the extra LUTs cost GPT one copy (13 → 12). It pays off where BRAM is scarce, e.g. the unified top, where LeNet and AudioCNN are BRAM-limited.
- **Reverted.** The final design keeps forced BRAM (`bram.sv`, `packed_row_ram.sv`, `packed_row_rom.sv` are back at `5758b98`). The section is kept as a measured record. T4 should be reapplied, restricted to the lowest-efficiency memories, if the unified top becomes the target.

## BRAM efficiency analysis (why T4 works and T7 does not)

A BRAM36 is at most 512 rows × 72 bits, so a memory costs about
⌈width / 72⌉ × ⌈depth / 512⌉ tiles. At `P=16`, every packed row is at least 128 bits
wide (2 tiles side by side). BERT, before T4:

| Memory | Count | Rows × bits | BRAM each | Data stored | Efficiency |
|---|---:|---|---:|---:|---:|
| `u_token_rom` | 1 | 8,192 × 128 | 28.5 | 1.05 Mb | ~100% |
| `u_w1`, `u_w2` | 2 | 2,048 × 128 | 7.5 | 256 Kb | 95% |
| `u_wq`, `u_wk`, `u_wv` | 12 | 512 × 128 | 2 | 64 Kb | 89% |
| `u_q`, `u_k`, `u_kt`, `u_v`, `u_a` | 20 | 64 × 128 | 2 | 8 Kb | 11% |
| `u_score_ram` (after T5) | 4 | 64 × 320 | 4.5 | 20 Kb | 12% |
| `u_b1` | 1 | 32 × 512 | 7.5 | 16 Kb | 6% |
| `u_b2` | 1 | 8 × 512 | 7.5 | 4 Kb | 1.5% |

- **The 26 shallow memories hold 73 tiles at 1.5–12% efficiency.** T4 removes exactly those 73 tiles.
- **T7 (per-head weight-ROM trimming) is skipped.** The W_Q/W_K/W_V ROMs are width-bound: 128 bits needs 2 BRAM36 whether the ROM holds 512 rows or the head's own 128. Trimming would save 0 BRAM.
- **89% is the ceiling for INT8.** Each 72-bit BRAM row is 64 data bits plus 8 parity bits, and INT8 data never uses the parity bits.
- **Larger P costs BRAM for small memories.** It makes rows wider and shallower: a 1 KB per-head RAM is 2 tiles at `P=16`, 1 at `P=8` and 0.5 at `P=4`. The big ROMs are unaffected.

## P = 8 vs P = 16

Previous step: this is a side-by-side comparison on one RTL snapshot, not a cumulative step. Files: `mhsa_core.sv` (bug fix), `unified_accelerator_top.sv`, `run_unified_accelerator.sh`, `repack_transformer_tables.py` (new), `benchmark_module_synth.tcl`.

### Design

- `P` was already passed through the transformer RTL. Two things blocked other values: the tables exist only in `P = 16` layout, and `mhsa_core` assumed `D_V <= P`.
- **The `mhsa_core` bug.** The concat logic read lanes `0..D_V-1` of each head's output in one cycle. With `D_V = 16` and `P = 8` the head emits two groups per row and lanes 8–15 do not exist, so `W_O` received `x`. It now collects a row across `head_out_base_col` and writes it on the last group. With one group per row (`P = 16`), behaviour is unchanged.
- **Tables.** `repack_transformer_tables.py` rearranges the `P = 16` tables for any `P >= 2` without changing a value. `run_unified_accelerator.sh` writes them to `mem/bert_unified/` and `mem/gpt_unified/`, which the unified top reads. Run at `P = 16`, the repack reproduces every source table byte for byte.
- **Synthesis tables.** `benchmark_module_synth.tcl` reads `mem/<model>/` (`P = 16`) unless `TRANSFORMER_ROM_DIR` is set. Any other `P` must set it, or the ROMs are wrong without any error.

### Functional verification

Through `run_unified_accelerator.sh`, using the trained tables. Both models produce the same outputs at both `P` values: BERT logits `[-41670, 31127]`, GPT tokens `9 40 53 66 26`.

| Model | P | Result | Cycles | Cycles vs P = 16 |
|---|---:|---|---:|---:|
| BERT | 16 | PASS | 97,848 | 1.00× |
| BERT | 8 | PASS | 188,456 | 1.93× |
| GPT | 16 | PASS | 72,527 | 1.00× |
| GPT | 8 | PASS | 132,547 | 1.83× |

`tb_mhsa` and `tb_encoder_block` at the real dimensions (`SEQ_LEN = 32`, `D_MODEL = 64`, 4 heads, `D_FF = 256`) are bit-exact at `P = 8`; `tb_mhsa` is also bit-exact at `P = 16`.

### Direct post-synthesis results

Vivado 2022.1, same part and 10 ns clock. Both points are from the same RTL, so `P = 16` here differs slightly from T12b (108,727 vs 111,495 BERT LUTs, WNS +3.030 vs +2.463), and only these two rows should be compared with each other. Server directory: `~/Hardware-Project-tx-P8P16`. Local reports: `benchmark_results/tx_p{8,16}_xcu250_2L_100mhz/`. All four runs finished with 0 errors and 0 critical warnings.

| Model | P | LUT (% of device) | FF (% of device) | BRAM tiles (% of device) | DSP (% of device) | WNS (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 16 | 108,727 (6.29%) | 41,896 (1.21%) | 164 (6.10%) | 640 (5.21%) | +3.030 | 143.47 | Met | 4.875 | 0.68200 |
| BERT | 8 | 98,127 (5.68%) | 36,907 (1.07%) | 121 (4.50%) | 544 (4.43%) | +3.030 | 143.47 | Met | 4.515 | 1.31354 |
| GPT | 16 | 106,376 (6.16%) | 43,100 (1.25%) | 150.5 (5.60%) | 448 (3.65%) | +3.030 | 143.47 | Met | 4.889 | 0.50551 |
| GPT | 8 | 95,542 (5.53%) | 36,908 (1.07%) | 107.5 (4.00%) | 448 (3.65%) | +3.030 | 143.47 | Met | 4.579 | 0.92385 |

### Change at P = 8 against P = 16

| Model | LUT | FF | BRAM | DSP | Fmax | Cycles | Estimated latency | Power (W) | Energy per run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | -10,600 (-9.75%) | -4,989 (-11.91%) | -43 (-26.22%) | -96 (-15.00%) | +0.00% | +92.60% | **+92.60%** | -0.360 | +78.38% |
| GPT | -10,834 (-10.18%) | -6,192 (-14.37%) | -43 (-28.57%) | +0 (+0.00%) | +0.00% | +82.76% | **+82.76%** | -0.310 | +71.17% |

### Where the changes come from

From the hierarchical utilization reports, `P = 16` → `P = 8`.

| Instance | Metric | BERT | GPT |
|---|---|---:|---:|
| `u_ln1` + `u_ln2` | LUT | 25,225 → 25,215 | 24,979 → 24,985 |
| `u_embed` | LUT | 12,665 → 12,635 | 12,644 → 12,641 |
| `u_softmax` (each of 4) | LUT | 7,055 → 6,990 | 7,401 → 7,339 |
| `u_mhsa` (whole) | LUT | 51,960 → 44,285 | 50,015 → 43,591 |
| `u_ffn` | LUT | 3,447 → 1,850 | 3,448 → 1,845 |
| `u_mhsa` | RAMB36 | 84 → 55 | 84 → 55 |
| `u_ffn` | RAMB36 | 32 → 25 | 32 → 25 |

- **Most of the area does not scale with `P`.** The LayerNorms and the embedding's LayerNorm always process all 64 lanes, and the softmax always processes 32. Together they are about 66k of BERT's 109k LUTs and stay the same, so halving the MAC lanes saves only about 10%.
- **DSPs barely depend on `P`.** The `matmul_v2` MACs use no DSPs at either size. BERT's drop comes from `post_proc`, which has `P` requantization multipliers. GPT's `post_proc` has `MULT = 1`, so it has none, and its 448 DSPs do not change.
- **BRAM gains the most**, as expected from the BRAM efficiency analysis below: narrower rows use the shallow per-head memories better.

### Timing bottleneck

| Model | P | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share |
|---|---:|---|---:|---:|---:|
| BERT | 16 and 8 | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_rem` | 18 | 6.815 | 60.5% |
| GPT | 16 and 8 | `u_softmax` `STEP3_DIVIDE`: `exp_sum` → `div_q` | 18 | 6.815 | 60.5% |

The worst path is the softmax divider, which does not depend on `P`, so `P = 8` gains no clock speed.

### Capacity for parallel copies

Throughput is complete runs per second, `Fmax / cycles`: one classification for BERT, and the 11-token test sequence for GPT. GPT is therefore not comparable with the tok/s figures in earlier sections.

| Model | P | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies | Limiting resource | Per-copy runs/s | Max runs/s at estimated Fmax |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| BERT | 16 | 15 | 82 | 16 | 19 | 15 | LUT | 1,466 | 21,994 |
| BERT | 8 | 17 | 93 | 22 | 22 | 17 | LUT | 761 | 12,942 |
| GPT | 16 | 16 | 80 | 17 | 27 | 16 | LUT | 1,978 | 31,651 |
| GPT | 8 | 18 | 93 | 25 | 27 | 18 | LUT | 1,082 | 19,484 |

### Conclusions

- **`P = 16` is the better point.** Both sizes reach the same estimated Fmax (143.5 MHz), so `P = 8` is simply slower: latency +92.60% for BERT and +82.76% for GPT.
- The area saved is about 10% of LUTs, far less than the extra cycles. Even after fitting more copies on the device, `P = 16` gives 1.70× (BERT) and 1.62× (GPT) the maximum throughput.
- **`P = 8` costs more energy per run** (+78.38% BERT, +71.17% GPT): power falls about 7% but each run takes nearly twice as long. This is from vectorless power estimates.
- `P = 8` makes sense only where BRAM or absolute area is the constraint (BRAM -26.22% BERT, -28.57% GPT).
- These are post-synthesis numbers. Place and route was not run at `P = 8`.

## Current design (T13–T20)

Post-synthesis, snapshot `tx_T21final_xcu250_2L_100mhz`, `P = 16`, `DIV_CYCLES = 8`. Per-step results and designs are in [`docs/optimizations/transformers.md`](../optimizations/transformers.md).

| Model | LUT | FF | BRAM | DSP | Est. Fmax (MHz) | Cycles | Est. latency (ms) | Power (W) | Max copies | Max runs/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | 73,334 (4.24%) | 32,658 (0.94%) | 116 (4.32%) | 512 (4.17%) | 181.2 | 58,149 | 0.321 | 4.325 | 23 | 71,681 |
| GPT | 70,126 (4.06%) | 34,745 (1.01%) | 102.5 (3.81%) | 320 (2.60%) | 194.4 | 44,887 | 0.231 | 4.202 | 24 | 103,921 |

GPT's token spacing is 5,519 cycles and its first token arrives at cycle 22,807. Copy limits: BERT LUT 23, BRAM 23, DSP 24, FF 105; GPT LUT 24, BRAM 26, DSP 38, FF 99. Multi-copy figures are resource-limit projections.

The `P = 8` comparison above was measured before T13. Current cycles at other lane counts are BERT 114,199 and GPT 86,767 at `TRANSFORMER_P = 8`, and BERT 226,671 and GPT 170,527 at `TRANSFORMER_P = 4`. These were not re-synthesized.

**GPT place and route:** it meets 100 MHz with WNS +2.504 ns and hold +0.005 ns, for a **routed Fmax of 133.4 MHz**, with 68,640 LUT, 34,745 FF, 102.5 BRAM, 320 DSP and 3.940 W. That is 25 copies and 604,296 tokens/s projected, 2.60× routed T12b. All 10 worst paths are in the shared LayerNorm. Details are in [`docs/benchmarks/gpt_place_and_route.md`](gpt_place_and_route.md).

The table above is post-synthesis, from a separate in-context run. Against the routed runs' own out-of-context synthesis, GPT lost 2.488 ns to placement and routing (+4.992 ns to +2.504 ns) and BERT lost 2.103 ns (+4.619 ns to +2.516 ns), so 194.4 MHz and 845,197 tokens/s are not routed results. Part of that loss comes from the 10 ns target: a 6 ns GPT run reached a 6.052 ns critical path (165.2 MHz) but missed timing by 0.052 ns.

**BERT place and route:** it meets 100 MHz with WNS +2.516 ns and hold +0.009 ns, for a **routed Fmax of 133.6 MHz**, with 71,584 LUT, 32,659 FF, 116 BRAM, 512 DSP, 0 routing errors and 4.144 W. Its copy limits are BRAM 23, LUT 24, DSP 24 and FF 105, so 23 copies give 52,851 inferences/s projected, 3.11× routed T12b. The worst path is `rsqrt_addr_reg` → `pp_in_data_reg[38]` in the shared LayerNorm, 7.066 ns with 59.3% routing and -0.398 ns skew. Reports are in `benchmark_results/tx_T21final_impl_xcu250_2L_100mhz/bert_encoder_top/`.

GPT's non-cached mode also passes, in 529,795 cycles against 44,885 with the cache (demo counters). **Not verified on this RTL:** full-model `TRANSFORMER_P = 2` (block tests at `P = 2` pass).

## Next steps

1. **Register the LayerNorm's mean-to-variance path.** It limits routed GPT, and the reciprocal-root-to-DSP path limits routed BERT and is only 0.30 ns behind in GPT, so the two need fixing together.
2. **`K_PAR = 2` on the LM head:** −1,024 cycles per GPT token (estimate).
3. **`K_PAR = 2` on `W_O`:** BERT −4,224 cycles, GPT −256 per token (estimate).

Further options and their tradeoffs are in [`docs/optimizations/ideas.md`](../optimizations/ideas.md).
