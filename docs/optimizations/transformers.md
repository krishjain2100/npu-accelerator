# Transformer (BERT / GPT) RTL Optimization Plan: Quick Wins

## Scope

This plan covers the two transformer tops and everything below them:

```text
bert_encoder_top / gpt_decoder_top
  -> embedding_layer (token + position ROMs)
  -> transformer_block                  (one physical block, 2 logical layers)
       -> ln_row_stage (the one LayerNorm: embedding rows, LN1, LN2)
       -> packed X RAM (written by the embedding pass and LN2)
       -> mhsa_core -> 4 x attention_core (Q/K/V proj, QK^T, softmax, AV) -> W_O
       -> residual + LN1
       -> ffn_core (W1 + b1 -> ReLU -> W2 + b2)
       -> residual + LN2
  -> classifier_head (BERT) / lm_head + argmax (GPT)
```

Both models use `SEQ_LEN=32`, `D_MODEL=64`, `NUM_HEADS=4`, `D_K=D_V=16`,
`D_FF=256`, `P=16` ([bert_params.svh](../../system_verilog/include/bert_params.svh),
[gpt_params.svh](../../system_verilog/include/gpt_params.svh)).

This document is limited to **obvious, low-risk changes**. Each one is bit-exact
or adds only a few cycles, and each can be tested on its own. Architectural work
(merging heads, `K_PAR` for the other matmuls, streaming) is listed at the end and
is out of scope for now. T13–T17 went further than quick wins, but each is bit-exact
and was tested on its own.

## What the baseline says

| Metric | BERT | GPT | Source |
|---|---:|---:|---|
| Cycles (Icarus, `P=16`) | 97,622 | 72,390 (8,303 per generated token) | `docs/benchmarks/baseline.md` |
| Bit-exact golden | logits `[-3124, 4795]` | tokens `[9, 40, 53, 66, 26]` | `docs/benchmarks/baseline.md` |
| Standalone Vivado synthesis | **none yet** | **none yet** | see T0 |

The only synthesis number that includes the transformers is the full unified top
at `P=16`: **423,405 LUT, 124,161 FF, 525.5 BRAM, 4,630 DSP, WNS -24.699 ns
(28.8 MHz estimated)**. LeNet + AudioCNN account for only about 45k LUT, 127.5 BRAM
and 210 DSP of that, so the **two transformers use roughly 90% of the LUTs and
95% of the DSPs**. The items below explain where most of that comes from.

## Quick-win summary

> [!IMPORTANT]
> These are the trivial optimizations. Do them in this order, one per commit.
> After each one, run the simulation regression and one Vivado synthesis.

| ID | Change | Files | Bit-exact? | Cycle cost | Expected effect (estimate, to be measured) | Status |
|---|---|---|---|---|---|---|
| **T0** | Standalone BERT/GPT synthesis with real weights | `benchmark_module_synth.tcl` | n/a | 0 | Makes every later comparison possible | ☑ done |
| **T1** | Narrow softmax divider from 48÷32 bits to 23÷13 bits | `softmax.sv` | Yes | 0 | Largest LUT cut and critical-path cut (256 dividers in total) | ☑ measured |
| **T2** | Bypass the multiplier in `post_proc` when `MULT==1` | `post_proc.sv` + instances | Yes | 0 | DSPs: LeNet shows about 32 DSPs per instance wasted on `x*1` | ☑ measured |
| **T3** | Narrow LayerNorm arithmetic (32×32 → 9×9 squares, etc.) | `layernorm.sv` | Yes | 0 | Large DSP cut: 6 LN instances × 64 lanes | ☑ measured |
| **T4** | Put small memories in LUTRAM instead of forcing BRAM | `bram.sv`, `packed_row_*.sv` | Yes | 0 | Possibly about 100 BRAM36 per model. Shallow, wide RAMs waste whole tiles | ↩ measured, then reverted: −73 BRAM/model, but both models are LUT-limited, and it cost GPT one copy |
| **T5** | Narrow the attention score path from 32 to 20/13 bits | `attention_core.sv`, `softmax.sv` | Yes | 0 | Score RAM 512 → 320 bits per row; smaller softmax max tree | ☑ measured |
| **T6** | Share one pipelined divider per softmax instead of 32 lane dividers | `softmax.sv` | Yes | about +31 per softmax row (on top of T12) | Estimate after T12: about −6.8k LUT per model (~6%), one more copy on the device | ☐ |
| **T7** | Each head stores only its own W_Q/W_K/W_V slices | `attention_core.sv` | Yes | 0 | W_Q/K/V ROM storage drops 4× | ✗ skip: width-bound, 0 BRAM saved |
| **T8** | LM-head bias in a packed ROM and a pipelined argmax | `lm_head.sv` | Yes | about +2–4 per token | Removes 16 random-read ports on a 512×32 array, plus a long compare chain | ☑ measured |
| **T9** | Serialize the classifier dot product | `classifier_head.sv` | Yes | about +8, once | Removes up to 128 multipliers used once per inference | ☑ measured (BERT) |
| **T10** | Register the LayerNorm / softmax reductions (adder trees) | `layernorm.sv`, `softmax.sv` | Yes | +1–2 per call | Fmax: removes 64-input and 32-input single-cycle reductions | ☑ measured |
| **T11** | Share one X input RAM across the 4 heads | `mhsa_core.sv`, `attention_core.sv` | Yes | 0 | −1.5 BRAM per model (<1%); BRAM is not the limit, so no throughput change | ☑ done as part of T17 |
| **T12** | Multi-cycle softmax divider (3 cycles, 8 quotient bits per cycle) | `softmax.sv` | Yes | +2 per softmax call | Measured: both models meet 100 MHz post-synthesis (102.3 MHz), LUT −12% | ☑ measured |
| **T13** | FFN reduces two activations per cycle (`K_PAR = 2`) | `ffn_core.sv`, `packed_row_ram_2r.sv` | Yes | BERT −33,788, GPT −20,440 | Measured: BERT 1.53× and GPT 1.39× fewer cycles for +1.5% LUT, same clock and BRAM | ☑ measured |
| **T14** | Remove unused signals, tied-off ports, dead branches and duplicate input registers | `attention_core`, `mhsa_core`, `transformer_block`, `layernorm`, `softmax`, `classifier_head`, `lm_head`, both tops | Yes | 0 | Measured: BERT −451 LUT, −3,690 FF; GPT −812 LUT, −3,813 FF | ☑ measured |
| **T15** | One LayerNorm shared by the embedding, LN1 and LN2 | `ln_row_stage`, `layernorm`, `transformer_block`, `embedding_layer`, both tops | Yes | 0 | Measured: BERT LUT −28.0%, GPT −29.0%; −128 DSP; about −6.5k FF | ☑ measured |
| **T16** | Write K straight into KT; delete `u_k` and `TRANSP_K` | `attention_core`, new `packed_row_ram_bwe` | Yes | BERT −1,088, GPT −5,440 | Measured: BERT −8 BRAM, −171 LUT; GPT −8 BRAM, +87 LUT; largest simple GPT cycle gain | ☑ measured |
| **T17** | One packed X RAM; delete the byte reload, `BUF_A`/`BUF_B` and 4 × `u_x` (includes T11) | tops, `transformer_block`, `mhsa_core`, `attention_core`, `lm_head` | Yes | BERT −4,352, GPT −1,700 | Measured: BERT −6 BRAM, GPT −6 BRAM; removes most top−level FSM code | ☑ measured |
| **T18** | `DIV_CYCLES = 8`: 3 quotient bits per cycle | `softmax.sv` | Yes | +4 per softmax call against `DIV_CYCLES = 4` | Measured: BERT 139.7 → 181.2 MHz, GPT 139.7 → 194.4 MHz, LUT about −8–9% | ☑ measured |
| **T19** | Feed each score row straight into softmax; delete `u_score_ram` | `attention_core.sv`, `matmul_v2.sv` | Yes | BERT −603, GPT −140 | Measured: BERT BRAM 149 → 131, GPT 135.5 → 117.5 | ☑ measured |
| **T20** | FFN biases in LUT memory | `ffn_core.sv` | Yes | 0 | Measured: BERT BRAM 131 → 116, GPT 117.5 → 102.5 | ☑ measured |
| **T12b** | `DIV_CYCLES = 4`: 6 quotient bits per cycle instead of 8 | `softmax.sv` | Yes | +1 per softmax call | Measured: post-synthesis WNS +2.46 ns, LUT −4.4%; **routed: BERT 110.9 MHz, GPT 120.9 MHz** | ☑ measured (replaced by T18) |

"Bit-exact" means the RTL must still produce the same BERT logits and GPT tokens
as the integer golden, and the LayerNorm/Softmax unit tests must still pass 80/80.

## Measurement workflow

### Per change (local)

```bash
./system_verilog/scripts/run_transformer_blocks.sh   # LayerNorm + Softmax, 80/80 each
./system_verilog/scripts/run_attention.sh            # touches attention_core / softmax
./system_verilog/scripts/run_bert_top.sh             # logits [-3124, 4795] with the weights of that date, 97,622 cycles
./system_verilog/scripts/verify_tinystories.sh       # tokens [9,40,53,66,26], 72,390 cycles
```

Reject a change that alters a logit or a token. Record any change in cycle count.

### Per change (Vivado)

Run from the repository root with Vivado 2022.1, using a separate copy of the working
tree for each experiment:

```bash
for top in bert_encoder_top gpt_decoder_top; do
  out=benchmark_results/tx_<ID>_$(git rev-parse --short HEAD 2>/dev/null || echo wt)_xcu250_2L_100mhz/$top
  mkdir -p $out
  vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e $top 16 10.0 $out
done
```

Keep `summary.csv`, `utilization*.rpt` and `timing_summary.rpt`. Use the same
part (`xcu250-figd2104-2L-e`), 10 ns clock, `P=16` and weight files for every row.

### Results table (fill one row per model per change)

| Step | Model | LUT | FF | BRAM | DSP | WNS (ns) | Crit. path (ns) | Est. Fmax (MHz) | Cycles | Est. latency (ms) | Δ LUT | Δ BRAM | Δ DSP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 baseline | BERT | 187,618 | 52,395 | 178 | 2,176 | −24.640 | 34.640 | 28.87 | 97,622 | 3.382 | — | — | — |
| T1 softmax div | BERT | 130,484 | 51,607 | 178 | 2,176 | −25.124 | 35.124 | 28.47 | 97,622 | 3.429 | **−30.5%** | 0 | 0 |
| T1+T2 mult=1 | BERT | 129,533 | 60,581 | 178 | 1,792 | −24.906 | 34.906 | 28.65 | 97,622 | 3.408 | −31.0% | 0 | **−17.6%** |
| T1+T2+T3 LN width | BERT | 136,527 | 55,397 | 178 | 707 | −24.683 | 34.683 | 28.83 | 97,622 | 3.386 | −27.2% | 0 | **−67.5%** |
| T1–T3+T8 LM head | BERT | 136,590 | 55,383 | 178 | 705 | −24.657 | 34.657 | 28.85 | 97,622 | 3.383 | −27.2% | 0 | −67.6% |
| T1–T3+T8+T5+T10 scores/trees | BERT | 134,112 | 52,222 | 166 | 640 | −12.906 | 22.906 | 43.66 | 97,753 | 2.239 | −28.5% | −12 | −70.6% |
| +T2ff q pipeline | BERT | 134,072 | 43,021 | 166 | 640 | −12.906 | 22.906 | 43.66 | 97,753 | 2.239 | −28.5% | −12 | −70.6% |
| +T9 classifier tree | BERT | 132,595 | 43,338 | 166 | 640 | −6.047 | 16.047 | 62.32 | 97,754 | 1.569 | −29.3% | −12 | −70.6% |
| +Refactor (no functional change) | BERT | 132,591 | 43,468 | 166 | 640 | −6.074 | 16.074 | 62.21 | 97,754 | 1.571 | −29.3% | −12 | −70.6% |
| +T12 divider | BERT | 116,619 | 46,231 | 166 | 640 | +0.227 | 9.773 | 102.32 | 97,820 | 0.956 | −37.8% | −12 | −70.6% |
| +T12b DIV_CYCLES=4 | BERT | 111,495 | 46,354 | 166 | 640 | +2.463 | 7.537 | 132.68 | 97,853 | 0.738 | **−40.6%** | −12 | **−70.6%** |
| +Snapshot: `mhsa_core` fix, `matmul.sv` and zero skip removed | BERT | 108,727 | 41,896 | 164 | 640 | +3.030 | 6.970 | 143.47 | 97,848 | 0.682 | −42.0% | −14 | −70.6% |
| Same snapshot at `TRANSFORMER_P=8` (compared, not kept) | BERT | 98,127 | 36,907 | 121 | 544 | +3.030 | 6.970 | 143.47 | 188,456 | 1.314 | −47.7% | −57 | −75.0% |
| T13 attempt: FFN `K_PAR=2`, weights mapped to LUTs (replaced) | BERT | 127,570 | 42,687 | 149 | 640 | +3.030 | 6.970 | 143.47 | 64,060 | 0.446 | −32.0% | −29 | −70.6% |
| +T13 FFN `K_PAR=2`, weights in BRAM | BERT | 110,373 | 42,164 | 164 | 640 | +3.030 | 6.970 | 143.47 | 64,060 | 0.446 | −41.2% | −14 | −70.6% |
| +T14 dead code and duplicate registers removed | BERT | 109,922 | 38,474 | 164 | 640 | +2.810 | 7.190 | 139.08 | 64,060 | 0.461 | −41.4% | −14 | −70.6% |
| +T15 one shared LayerNorm | BERT | 79,191 | 31,959 | 163 | 512 | +2.842 | 7.158 | 139.70 | 64,060 | 0.459 | −57.8% | −15 | −76.5% |
| +T16 K written straight into KT | BERT | 79,020 | 31,900 | 155 | 512 | +2.842 | 7.158 | 139.70 | 62,972 | 0.451 | −57.9% | −23 | −76.5% |
| +T17 one packed X RAM | BERT | 79,201 | 31,727 | 149 | 512 | +2.842 | 7.158 | 139.70 | 58,620 | 0.420 | −57.8% | −29 | −76.5% |
| T18 sweep: `DIV_CYCLES=6` | BERT | 76,144 | 31,953 | 149 | 512 | +4.194 | 5.806 | 172.24 | 58,686 | 0.341 | −59.4% | −29 | −76.5% |
| +T18 `DIV_CYCLES=8` (kept) | BERT | 73,178 | 32,054 | 149 | 512 | +4.482 | 5.518 | 181.23 | 58,752 | 0.324 | −61.0% | −29 | −76.5% |
| T19 score RAM removed (on `DIV_CYCLES=6`) | BERT | 75,268 | 31,491 | 131 | 512 | +4.194 | 5.806 | 172.24 | 58,083 | 0.337 | −59.9% | −47 | −76.5% |
| T20 FFN biases in LUTs (on `DIV_CYCLES=6`) | BERT | 76,299 | 32,557 | 116 | 512 | +4.194 | 5.806 | 172.24 | 58,083 | 0.337 | −59.3% | −62 | −76.5% |
| **+T19 and T20 on `DIV_CYCLES=8` (current)** | BERT | 73,334 | 32,658 | 116 | 512 | +4.482 | 5.518 | 181.23 | 58,149 | 0.321 | −60.9% | −62 | −76.5% |
| T4 LUTRAM (reverted; on T2ff) | BERT | 138,370 | 47,040 | 93 | 640 | −12.906 | 22.906 | 43.66 | 97,753 | 2.239 | −26.2% | −85 | −70.6% |
| T0 baseline | GPT | 284,092 | 51,828 | 164.5 | 2,176 | −24.148 | 34.148 | 29.28 | 72,390 | 2.472 | — | — | — |
| T1 softmax div | GPT | 225,221 | 51,096 | 164.5 | 2,176 | −24.258 | 34.258 | 29.19 | 72,390 | 2.480 | −20.7% | 0 | 0 |
| T1+T2 mult=1 | GPT | 224,105 | 65,554 | 164.5 | 1,600 | −24.262 | 34.262 | 29.19 | 72,390 | 2.480 | −21.1% | 0 | −26.5% |
| T1+T2+T3 LN width | GPT | 227,109 | 59,950 | 164.5 | 565 | −24.769 | 34.769 | 28.76 | 72,390 | 2.517 | −20.1% | 0 | −74.0% |
| T1–T3+T8 LM head | GPT | **128,129** | 60,398 | 164.5 | 572 | −24.852 | 34.852 | 28.69 | 72,395 | 2.523 | **−54.9%** | 0 | **−73.7%** |
| T1–T3+T8+T5+T10 scores/trees | GPT | 129,314 | 58,492 | 152.5 | 448 | −6.097 | 16.097 | 62.12 | 72,465 | 1.166 | −54.5% | −12 | −79.4% |
| +T2ff q pipeline | GPT | 129,405 | 44,477 | 152.5 | 448 | −6.046 | 16.046 | 62.32 | 72,465 | 1.163 | −54.4% | −12 | −79.4% |
| +Refactor (no functional change) | GPT | 130,271 | 44,610 | 152.5 | 448 | −6.074 | 16.074 | 62.21 | 72,465 | 1.165 | −54.1% | −12 | −79.4% |
| +T12 divider | GPT | 113,978 | 47,365 | 152.5 | 448 | +0.227 | 9.773 | 102.32 | 72,505 | 0.709 | −59.9% | −12 | −79.4% |
| +T12b DIV_CYCLES=4 | GPT | 108,901 | 47,493 | 152.5 | 448 | +2.463 | 7.537 | 132.68 | 72,525 | 0.547 | **−61.7%** | −12 | **−79.4%** |
| +Snapshot: `mhsa_core` fix, `matmul.sv` and zero skip removed | GPT | 106,376 | 43,100 | 150.5 | 448 | +3.030 | 6.970 | 143.47 | 72,527 | 0.506 | −62.6% | −14 | −79.4% |
| Same snapshot at `TRANSFORMER_P=8` (compared, not kept) | GPT | 95,542 | 36,908 | 107.5 | 448 | +3.030 | 6.970 | 143.47 | 132,547 | 0.924 | −66.4% | −57 | −79.4% |
| T13 attempt: FFN `K_PAR=2`, weights mapped to LUTs (replaced) | GPT | 118,398 | 43,688 | 135.5 | 448 | +3.030 | 6.970 | 143.47 | 52,087 | 0.363 | −58.3% | −29 | −79.4% |
| +T13 FFN `K_PAR=2`, weights in BRAM | GPT | 108,017 | 43,365 | 150.5 | 448 | +3.030 | 6.970 | 143.47 | 52,087 | 0.363 | −62.0% | −14 | −79.4% |
| +T14 dead code and duplicate registers removed | GPT | 107,205 | 39,552 | 150.5 | 448 | +2.842 | 7.158 | 139.70 | 52,087 | 0.373 | −62.3% | −14 | −79.4% |
| +T15 one shared LayerNorm | GPT | 76,135 | 33,068 | 149.5 | 320 | +2.842 | 7.158 | 139.70 | 52,087 | 0.373 | −73.2% | −15 | −85.3% |
| +T16 K written straight into KT | GPT | 76,222 | 32,988 | 141.5 | 320 | +2.842 | 7.158 | 139.70 | 46,647 | 0.334 | −73.2% | −23 | −85.3% |
| +T17 one packed X RAM | GPT | 76,900 | 33,318 | 135.5 | 320 | +2.842 | 7.158 | 139.70 | 44,947 | 0.322 | −72.9% | −29 | −85.3% |
| T18 sweep: `DIV_CYCLES=6` | GPT | 72,759 | 33,517 | 135.5 | 320 | +4.854 | 5.146 | 194.33 | 44,987 | 0.232 | −74.4% | −29 | −85.3% |
| +T18 `DIV_CYCLES=8` (kept) | GPT | 69,853 | 33,646 | 135.5 | 320 | +4.855 | 5.145 | 194.36 | 45,027 | 0.232 | −75.4% | −29 | −85.3% |
| T19 score RAM removed (on `DIV_CYCLES=6`) | GPT | 72,009 | 33,558 | 117.5 | 320 | +4.854 | 5.146 | 194.33 | 44,847 | 0.231 | −74.7% | −47 | −85.3% |
| T20 FFN biases in LUTs (on `DIV_CYCLES=6`) | GPT | 73,042 | 34,625 | 102.5 | 320 | +4.854 | 5.146 | 194.33 | 44,847 | 0.231 | −74.3% | −62 | −85.3% |
| **+T19 and T20 on `DIV_CYCLES=8` (current)** | GPT | 70,126 | 34,745 | 102.5 | 320 | +4.855 | 5.145 | 194.36 | 44,887 | 0.231 | −75.3% | −62 | −85.3% |
| T4 LUTRAM (reverted; on T2ff) | GPT | 133,896 | 48,944 | 79.5 | 448 | −6.046 | 16.046 | 62.32 | 72,465 | 1.163 | −52.9% | −85 | −79.4% |

Measured with Vivado 2022.1, `xcu250-figd2104-2L-e`, 10 ns,
`P=16`, source `54a578a` plus the listed changes. Rows are cumulative; the T4 rows were measured on T2ff and then reverted. The full LeNet-style observation tables for every step (T0–T12b, plus routed results) are in
`docs/benchmarks/transformers.md`. The
BERT weights used for these runs give logits `[-41670, 31127]`; the weights now in `submission/` give
`[-26498, 26037]` for the same sentence. The `[-3124, 4795]` in `docs/benchmarks/baseline.md`
comes from an earlier export.

**What the hierarchy shows (BERT):**

- **T1:** each head's softmax went from 29,211 to 14,849 LUTs (−49%).
- **T2:** each LayerNorm `post_proc` went from 128 DSPs to 0. In return, each gained
  about 3k FFs: the 48-bit product register had been absorbed into the DSPs. A
  follow-up stops registering the product when `MULT_IS_ONE`; it's measured with T3.
- **T3:** each LayerNorm's own logic went from 448 DSPs to 64–127, and its LUTs rose
  2–3k, because the narrow multipliers now map partly to LUTs. The T3 snapshot
  predates the T2 FF follow-up.
- **GPT T0:** `u_lm_head` uses **82,591 LUTs, 29% of GPT**. That's the 16-port
  combinational `b_mem` read plus the serial argmax. Its `matmul_v2` adds 19.6k more.
  T8 is GPT's biggest single item.
- **Critical path:** T0–T8 all stop at the softmax `STEP1_MAX_SUB` 32-lane serial
  max (130–157 logic levels, ~35 ns). T5 + T10 remove it. The next walls are BERT's
  classifier sum (fixed by T9) and the single-cycle softmax divide (fixed by T12).
  **After T12 both models meet 100 MHz post-synthesis** (WNS +0.227 ns, 102.3 MHz).
  T12b (`DIV_CYCLES = 4`) raises that to +2.463 ns, and **place and route confirms it:
  BERT +0.982 ns (110.9 MHz), GPT +1.726 ns (120.9 MHz)**, hold met, fully routed.
- **T2ff:** pipelining only the 8-bit `q` in `post_proc` recovers the FFs from T2
  (BERT −17.6%, GPT −24.0%).
- **Refactor:** resource-neutral (LUT −4 BERT, +866 GPT; WNS within 0.03 ns).
- **T12:** each softmax drops from about 12.7k to 8.6k LUTs (−32%), so both models
  lose about 12% of their LUTs.

Critical path = `10 - WNS`; estimated Fmax = `1000 / (10 - WNS)`; latency =
`cycles / Fmax`. All values are post-synthesis, not routed.

---

## T0: standalone synthesis with real weights

> [!TIP]
> **Prerequisite, not an optimization.** Do this first.

**Issue.** `benchmark_module_synth.tcl` passes ROM file generics only for `lenet`
and `audioCNN`. If you synthesize `bert_encoder_top` directly, the defaults are
`""` for every layer weight ([bert_encoder_top.sv:60-73](../../system_verilog/rtl/bert_encoder_top.sv#L60-L73)),
and the GPT defaults are bare filenames with no directory
([gpt_decoder_top.sv:48-65](../../system_verilog/rtl/gpt_decoder_top.sv#L48-L65)).
Either way the ROMs load as zeros. Vivado then deletes the multipliers and
memories, and the result is meaningless.

**Change.** Add `bert_encoder_top` and `gpt_decoder_top` branches that pass absolute
paths into `system_verilog/mem/bert/` and `system_verilog/mem/gpt/`, in the same way
as the `lenet` branch.

**Check.** The Vivado log lists every `.mem` file being read, and BRAM/DSP counts
are nonzero. Also record the hierarchical utilization. Every item below cites a
module, so attribute each saving to that module.

## T1: narrow the softmax divider

> [!TIP]
> **Quick win: probably the single biggest LUT and timing item.**

**Issue.** [softmax.sv:223](../../system_verilog/rtl/softmax.sv#L223) does
`scaled_num / exp_sum` with a **48-bit numerator and a 32-bit denominator**, fully
combinational, for every lane in one cycle. `attention_core` builds softmax with
`SM_LANES = 32`. That gives 32 dividers per head × 4 heads × 2 models = **256
wide array dividers**. A 48÷32 array divider costs on the order of 1–2k LUTs and
a very deep carry chain. This is the most likely source of the −24.7 ns WNS.

**The real value ranges** (all from the RTL):

- `exp_vals[j]` ≤ 127 (8-bit ROM output).
- `exp_sum` ≤ 32 × 127 = 4,064 → **12 bits** unsigned.
- `scaled_num = exp_vals << 15` ≤ 4,161,536 → **22 bits**.
- quotient ≤ 2^15 because `exp_sum ≥ exp_vals[j]` → **16 bits**.

**Change.** Declare the numerator as `[21:0]`, the sum as `[11:0]` (or a localparam
`$clog2(P*127+1)`), and the quotient as `[15:0]`. Then zero-extend into
`pp_in_data`. The integer result is identical.

**Expected.** The divider area drops roughly with (N×M): 1536 → 264 cells, about
5.8× smaller. Logic depth drops a similar amount. Measure LUT and WNS.

## T2: bypass the multiplier in `post_proc` when `MULT==1`

> [!TIP]
> **Quick win. It also applies to LeNet** (see `Lenet_Optimizations.md`, Q2).

**Issue.** [post_proc.sv:50](../../system_verilog/rtl/post_proc.sv#L50) always computes a
32×17 product. `mult` is a port, so it is not a parameter. The LeNet P=16
hierarchical report (`benchmark_results/lenet_priority3_lb_k5_71ab27d_.../p16/utilization_hierarchical.rpt`)
shows that **`c1/c2/c3_post_proc` and `fc1/u_post` each use 32 DSPs even though they
are instantiated with `mult=17'sd1`**. All 128 LeNet DSPs come from this, because the
MACs are LUT-mapped. Vivado does not fold the constant through the pipelined product.

Transformer instances with `MULT==1` at compile time:

| Instance | Lanes | BERT | GPT |
|---|---:|---|---|
| 3 × `layernorm` → `post_proc` (embedding LN, LN1, LN2) | 64 each | MULT=1 | MULT=1 |
| `attention_core` proj/AV `post_proc` (× 4 heads) | 16 | 35 / 1 (muxed) | 1 / 1 |
| `mhsa_core` W_O `post_proc` | 16 | 35 | 1 |
| `ffn_core` `post_proc` | 16 | 39 / 35 | 1 / 1 |
| `softmax` `post_proc` (× 4 heads) | 32 | 127 | 127 |

**Change.** Add `parameter bit MULT_IS_ONE = 1'b0` to `post_proc`. When it is set, use
`s2_prod <= 48'(s1_data)` (sign-extended) instead of the multiply. Set it wherever
every selectable `mult` is 1. A cleaner alternative is to make `MULT`/`SHIFT`
parameters and use `if (MULT == 1)` in a generate block. That needs the
state-muxed callers (`attention_core`, `ffn_core`) to pass both constants as parameters.

Softmax uses `MULT=127`. You can compute `x*127` as `(x<<7) - x`, which is also
bit-exact and needs no DSP.

**Expected.** Up to ~2 DSP per lane on every listed instance. The LN instances alone
are 3 × 64 lanes per model. Measure it: the per-instance count is what matters.

## T3: narrow the LayerNorm datapath

> [!TIP]
> **Quick win: a large DSP cut, bit-exact by range analysis.**

**Issue.** Every LayerNorm runs at `P = D = 64` lanes. The encoder and decoder each
instantiate it with `.P(D_MODEL)`, plus one in `embedding_layer`, so there are 3 per
model. All of its arithmetic is 32- or 48-bit:

- [layernorm.sv:213-215](../../system_verilog/rtl/layernorm.sv#L213-L215): `d` is 32-bit,
  so `d*d` is a **32×32 multiply × 64 lanes**.
- [layernorm.sv:253-254](../../system_verilog/rtl/layernorm.sv#L253-L254): 32×17 → 48-bit,
  then 48×8, × 64 lanes.

**The real value ranges.**

- `x` ∈ [−128, 127] and the mean ∈ [−128, 127], so `d` ∈ [−255, 255] → **9 bits**.
- `d²` ≤ 65,025 → 17 bits. The sum of 64 terms is ≤ 4.2M → **23 bits**.
- `rsqrt_val` ≤ 256 (ROM entry 0 = 256/√1) → 9 bits unsigned.
- `norm_step = d × rsqrt` → **19 bits** signed. It needs the exact value because it
  is right-shifted next.
- `scaled_step` only keeps `[31:0]`, so `norm × gamma + beta` can be computed
  modulo 2^32 (32 bits) and give the same low 32 bits.

**Change.** Use `logic signed [8:0] d`, `[22:0]` for the variance sum,
`[18:0] norm_step`, and 32-bit wrap-around for the scale + bias. Keep `diff_reg`
at 9 bits.

**Expected.** Each lane goes from about 6–8 DSPs to about 1–2 (or a few LUTs) across
3 LN instances × 64 lanes × 2 models. This is probably the second-largest DSP item
after T2.

## T4: put small memories in LUTRAM instead of forcing BRAM

> [!TIP]
> **Quick win: a one-line attribute plus a parameter. It also applies to LeNet**
> (see `Lenet_Optimizations.md`, Q1).

**Issue.** [bram.sv:14](../../system_verilog/rtl/bram.sv#L14) forces
`(* ram_style = "block" *)` on **every** memory. A BRAM36 is at most 72 bits wide,
so a 512-bit row costs about 8 tiles whether it is 8 entries deep or 512. Many
transformer memories are shallow and wide:

| Memory | Rows × bits | Count per model | BRAM36 (est.) each | LUTRAM candidate |
|---|---|---:|---:|---|
| `ffn_core.u_b1` (bias) | 32 × 512 | 1 | ~8 | yes |
| `ffn_core.u_b2` (bias) | 8 × 512 | 1 | ~8 | yes, or registers |
| `attention_core.u_score_ram` | 64 × 512 | 4 | ~8 | yes (or T5 first) |
| `attention_core.u_q / u_k / u_kt / u_v / u_a` | 64 × 128 | 5 × 4 | ~2 | yes |
| `encoder/decoder res1_x, res1_sum, res2_x, res2_sum` | 128 × 128 | 4 | ~2 | maybe |
| `mhsa_core.u_concat_ram` | 128 × 128 | 1 | ~2 | maybe |

If those numbers hold, the 64-row memories alone are ~72 BRAM36 per model.
LeNet shows the same pattern: `conv3.u_biases` uses 7.5 BRAM and `fc1.u_bias` uses
6.5 BRAM for fewer than 200 bias values.

**Change.** Add `parameter string RAM_STYLE = "block"` to `bram` and pass it through
`packed_row_ram` / `packed_row_rom`. Use `"distributed"` when `NUM_ROWS <= 64`.
Keep the registered read, so latency and the cycle count do not change.

**Expected.** BRAM falls sharply and LUTRAM rises (~1 LUT per bit-column per 64 rows).
Make sure that LUTRAM growth does not cancel the gain.

## T5: narrow the attention score path

**Issue.** `attention_core` stores scores as 32-bit
([attention_core.sv:324](../../system_verilog/rtl/attention_core.sv#L324)) and instantiates
softmax with `SCORE_WIDTH(32)` ([attention_core.sv:367](../../system_verilog/rtl/attention_core.sv#L367)).
The 32-lane max search, the subtract, and the clamp in `STEP1_MAX_SUB` are therefore
32-bit, and the search is a serial `first_active` chain.

**The real value ranges.** |q·k| ≤ 16 × 128 × 128 = 262,144 → **20 bits** signed.
After `>>> SCALE_SHIFT(7)` the range is ≤ 2,048 → **13 bits** signed.

**Change.** Either store 20-bit scores, or apply the shift before the write and
store 13 bits. Then use `SCORE_WIDTH=13`. The score RAM row goes from 512 to 320
(or 208) bits, and the max/subtract logic shrinks by about 2.5×.

## T6: time-multiplex the softmax divider

**Status after T12.** T12 kept one divider per lane (32 per softmax) and spread each
division over 3 cycles. T6 is the next step on the same speed-for-area trade: one
shared divider per softmax.

**Status now.** Not done. The estimates below predate T18: each softmax's own logic is now 1,898 LUTs including the max tree, which caps the saving. Remeasure before trying it.

**Issue.** The 32 lane dividers are used only during the 3 `STEP3_DIVIDE` cycles of
each row and sit idle otherwise. They are about 2k of each softmax's 8.6k LUTs
(estimated from the measured T12 change).

**Change.** Keep one divider per softmax, pipelined as three 8-step stages, and issue
one lane per cycle, collecting the quotients into `pp_in_data`. A row then takes 32
issue cycles plus 2 to drain the pipeline: 34 cycles instead of 3, so **+31 per row**.
It is the same algorithm as T12, so the result stays bit-exact.

**Expected (estimate).** About −1.7k LUT per softmax, so about −6.8k per model (~6%).
Both models are LUT-limited, so that is one more copy on the device (BERT 14 → 15,
GPT 15 → 16), about +6% throughput at the same Fmax. Cycle cost: about +1,023 for
BERT (+1%; layer 0 has 32 rows) and +62 per GPT token (+0.75%). The per-cycle path
is the same as T12's, but the new 32:1 lane-select mux and the quotient write-back
need checking in the timing report.

## T7: each head stores only its own W_Q/W_K/W_V slices

**Issue.** Every `attention_core` instantiates W_Q/W_K/W_V ROMs of depth
`TOTAL_SLOTS * slice` = 8 slices
([attention_core.sv:192-204](../../system_verilog/rtl/attention_core.sv#L192-L204)). Each
head ever reads only its own 2 slices (layer 0 and layer 1). Because the address
is `b_base + counter` through an adder, Vivado probably cannot trim the unused 75%.

**Change.** Size each ROM to `NUM_LAYERS * slice`. In the `initial` block, read the
full file into a temporary array and copy this head's slices, or pre-split the
`.mem` files per head. The address becomes `layer_id * slice + counter`.

**Check.** The hierarchical report should show the head ROM BRAM dropping by about 4×.
If Vivado had already trimmed it, this change does nothing. Record either outcome.

## T8: LM-head bias in a packed ROM, plus a pipelined argmax (GPT)

**Issue.** [lm_head.sv:124-138](../../system_verilog/rtl/lm_head.sv#L124-L138) reads
`b_mem[mm_c_base + l]` for 16 lanes **in the same cycle, combinationally**, from a
512×32 array. That is 16 read ports, so the array becomes distributed ROM with
large muxes. The same cycle then runs a 16-step serial compare chain on 32-bit
values. This is the same pattern as LeNet's `best_class` loop, which is LeNet's
critical path (75 logic levels).

**Change.**
1. Store the bias as `VOCAB_GROUPS × P` packed rows in a `packed_row_rom`, indexed
   by `mm_c_base >> LP`. Delay `mm_c_*` by one cycle to match, in the same way
   `ffn_core` does for `b1/b2`.
2. Register `logit = acc + bias`, then reduce 16 → 1 with a registered tree. On ties
   the left (lower-index) input must win, to preserve the `>` tie-breaking.

**Cost.** About +2–4 cycles per generated token, out of 8,303.

## T9: serialize the classifier dot product (BERT)

**Issue.** [classifier_head.sv:136-156](../../system_verilog/rtl/classifier_head.sv#L136-L156)
computes 2 × 64 INT8 products in parallel (**128 multipliers**) and a 130-input sum
in one cycle. It runs once per inference and currently takes 5 cycles out of 97,622.

**Change.** Accumulate P=16 products per cycle over 4 cycles (or 1 per cycle over
64 cycles). The result is bit-exact and costs up to about +60 cycles in total.

## T10: register the LayerNorm / softmax reductions

**Issue.** These reductions all finish in a single cycle:

- `CALC_MEAN`: a 64-input sum, then a divide.
- `CALC_VAR`: 64 squares, a 64-input sum, a divide, then the ROM-range compare.
- softmax `STEP1_MAX_SUB`: a 32-lane max.
- softmax `STEP3_SUM`: a 32-input sum.

**Change.** Split each one into a registered adder or max tree with 1–2 extra FSM
states. Each LN or softmax call gets +1–2 cycles. A BERT layer makes about 32 LN
calls, so the total cost is a few hundred cycles. This change only affects Fmax.
Do it after T1/T3/T5, because those shrink the trees first.

## T11: share one X input RAM across the 4 heads

**Status.** Done as part of T17. `u_x` now lives in `transformer_block`; the text below describes the earlier RTL.

**Issue.** `mhsa_core` broadcasts the same `x_we/x_waddr/x_wdata` to every head, and
each head holds its own `u_x` copy
([attention_core.sv:181](../../system_verilog/rtl/attention_core.sv#L181)). All heads start
on the same cycle with the same dimensions, so their `mm_a_addr` streams are
identical.

**Change.** Move one X RAM into `mhsa_core` and feed `x_rdata` to all heads. First
add a simulation assertion that all four `mm_a_addr` values are equal every cycle.

**Expected.** −1.5 BRAM per model: four half-tile copies (32 × 64 bytes = 16 Kb each)
become one, so BERT goes from 166 to 164.5 and GPT from 152.5 to 151. BRAM is not the
replication limit, so throughput does not change. The gain is mostly structural (one
input buffer instead of four identical ones). Do it last.

## T12: multi-cycle softmax divider (done)

> [!TIP]
> **Measured: both models meet 100 MHz post-synthesis.** This item was added after
> the original list, once T5 + T10 and T9 had removed the earlier worst paths.

**Issue.** After T9, the worst path in both models was the softmax's single-cycle
divide in `STEP3_DIVIDE` ([softmax.sv](../../system_verilog/rtl/softmax.sv)). It computes
`(e_j << 15) / exp_sum` for all 32 lanes in one cycle: 23÷13 bits after T1, 65 logic
levels, 15.9 ns (about 62 MHz).

**Change.** An iterative restoring divider in each lane:

- `STEP3_SUM` loads each lane's numerator (padded to 24 bits) and clears the
  remainder and quotient.
- `STEP3_DIVIDE` runs 8 long-division steps per cycle for `DIV_CYCLES = 3` cycles,
  then hands the quotients to `post_proc`. Each step brings down one numerator bit,
  subtracts `exp_sum` if it fits, and shifts the quotient bit in.
- It is not a 3-stage pipeline. Softmax divides one row per call, so a pipeline would
  never fill. Reusing one 8-step stage for 3 cycles gives the same latency and the
  same per-cycle path, with about a third of the divider logic.

**Why it's exact.** Restoring long division computes `floor(num / den)` exactly, the
same as `/`. The quotient never exceeds 2^15, so it fits the same 16 bits, and the
`exp_sum > 0` guard is kept for the divide-by-zero case. A bit-accurate model of the
RTL loop matches floor division for all 3,068,670 reachable (exponent, sum) pairs at
`P = 16` and `P = 32`, and the full regression is bit-exact.

**Cost.** +2 cycles per softmax call: BERT +66 (+0.07%), GPT +4 per token. About +690
FFs per softmax for the divider registers (+6% FFs overall). FFs are not the
replication limit.

**Measured** (full tables in `docs/benchmarks/transformers.md`, section T12):

| Model | LUT | WNS (ns) | Est. Fmax (MHz) | Worst path after T12 |
|---|---:|---:|---:|---|
| BERT | 132,591 → 116,619 (−12.0%) | −6.074 → **+0.227** | 62.2 → **102.3** | one 8-step divider stage: 26 levels, 9.6 ns |
| GPT | 130,271 → 113,978 (−12.5%) | −6.074 → **+0.227** | 62.2 → **102.3** | same |

The +0.227 ns margin was a pre-route estimate. Routing costs 0.7–1.5 ns on these designs, so it
would very likely not have held. **The default then became `DIV_CYCLES = 4` (T12b), until T18 raised it to 8:** 6 steps per cycle
and one more cycle per softmax call (BERT +33, GPT +2 per token). It also uses about 4.4% fewer
LUTs. Post-synthesis WNS is +2.463 ns, and **after place and route (out of context) both models
meet 100 MHz**: BERT +0.982 ns (110.9 MHz) and GPT +1.726 ns (120.9 MHz), with hold met and 0
routing errors. BERT's routed worst path is the `layer_id` fan-out to the LayerNorms (97%
routing); GPT's is still a divider stage.

## T13: two-way FFN reduction (`K_PAR = 2`)

> [!TIP]
> **Measured: BERT 1.53× and GPT 1.39× fewer cycles for +1.5% LUTs.** Clock, BRAM and DSP
> are unchanged, and every logit and token is still bit-exact.

**Issue.** The FFN took 69% of BERT's cycles and 57% of GPT's, but only about 3% of the LUTs.

**Change.** `ffn_core` now reduces two adjacent activations per cycle through `mac_tree_array`:

- **Activations:** both sit in the same packed row, so one read supplies them.
- **Weights:** W1 and W2 use both read ports of a block RAM, fetching rows `k` and `k+1` in one
  cycle. The weight tables do not change, so exporters, the repack script and the standalone
  flows are unaffected.
- **Engine:** `matmul_v2` counts pairs, so `k_dim` and the layer base address are halved.

**Why it's exact.** Each output lane still sums the same products into the same 32-bit
accumulator, only two at a time. Bias and requantization are untouched.

**Measured** (`benchmark_results/tx_T13ffnk2b_xcu250_2L_100mhz/`):

| Model | LUT | BRAM | DSP | WNS (ns) | Cycles | Max copies | Max runs/s at Fmax |
|---|---:|---:|---:|---:|---:|---:|---:|
| BERT | 108,727 → 110,373 (+1.5%) | 164 | 640 | +3.030 | 97,848 → **64,060 (−34.5%)** | 15 → 15 | 21,994 → **33,595 (+52.7%)** |
| GPT | 106,376 → 108,017 (+1.5%) | 150.5 | 448 | +3.030 | 72,527 → **52,087 (−28.2%)** | 16 → 15 | 31,651 → **41,317 (+30.5%)** |

GPT's run is 6 prompt tokens plus 5 generated, so its runs/s are not the tok/s used in earlier
sections. GPT loses one copy because 108,017 LUTs fits 15.997 times on the device.

**Lesson: a two-address ROM does not map to block RAM.** The first version used a plain ROM with
two read addresses and `rom_style = "block"`. Vivado ignored the attribute and built both weight
tables from logic (`dual_read_rom | mem | 2048x128 | LUT`), costing +18,843 LUTs in BERT and
+12,022 in GPT while saving 15 BRAM tiles. `packed_row_ram_2r` keeps a tied-off write port, which
maps to block RAM as intended. Check the mapping report when adding a memory.

## T14: remove dead code and duplicate registers

**Change.**

- **Unused signals:** `sm_busy`, `sm_out_valid`, `sm_out_mask`, `head_busy`, `head_out_mask`,
  the block-level `*_out_mask` wires and GPT's `best_logit` wire.
- **Tied-off ports:** `lm_head`'s `in_valid` and `in_data`.
- **Dead code:** LayerNorm's `P != D` branches, since `P` always equalled `D`, and the unused
  `post_proc` base address in LayerNorm and softmax.
- **Duplicate registers:** the input copies `x_reg` (LayerNorm), `s_reg` and `mask_reg` (softmax)
  and `x_cls_reg` (classifier). Their inputs now must stay stable from `start` until `done`, which
  every caller already guarantees.

**Verified.** Cycle-identical: BERT 64,060, GPT 52,087. All unit and block tests, both standalone
tops and the unified flow pass bit-exact.

**Measured** (`benchmark_results/tx_S0clean_xcu250_2L_100mhz/`), against T13:

| Model | LUT | FF | BRAM | DSP | WNS (ns) |
|---|---:|---:|---:|---:|---:|
| BERT | 110,373 → 109,922 (−451) | 42,164 → 38,474 (−3,690) | 164 | 640 | +2.810 |
| GPT | 108,017 → 107,205 (−812) | 43,365 → 39,552 (−3,813) | 150.5 | 448 | +2.842 |

The FF saving is as expected. **Estimated Fmax fell about 3%** (143.5 → 139.1 MHz BERT, 139.7 MHz
GPT), which this cleanup was not expected to do. The worst path is still the softmax divider with the same 18
logic levels: its logic delay grew about 0.2 ns because Vivado mapped it slightly differently
(6.815 → 7.035 ns in BERT). Routing was not run, so this is a post-synthesis estimate only.

## T15: one shared LayerNorm

**Issue.** The hierarchy report hides LayerNorm's real cost. BERT's "top-level" 12,475 LUTs are
mostly LayerNorm variance logic that Vivado attributes to the top: the netlist's signal names show
4,455 LUTs per instance, on top of the 12,333 reported under `u_ln`. So each instance is about 17k
LUTs, and **three instances are about 47% of the design**, active for about 3% of the cycles. They
never run at the same time, and all three use `MULT = 1`, `SHIFT = 8` in both models.

**Change.** `transformer_block` holds one `ln_row_stage`, which selects the gamma/beta table and
source for each pass. The embedding's row loop had the same timing as `ln_row_stage`, so
`embedding_layer` shrinks from 236 lines to its two ROMs and a saturating add, read like a packed
row RAM. `layernorm` becomes a pure datapath, and `LN1_*`/`LN2_*` requant parameters merge into
`LN_MULT`/`LN_SHIFT`.

**Verified.** Cycle-identical: BERT 64,060, GPT 52,087. All tests pass bit-exact, including the
embedding golden through the shared stage.

**Measured** (`benchmark_results/tx_S1shareln_xcu250_2L_100mhz/`), against T14:

| Model | LUT | FF | BRAM | DSP | WNS (ns) | Max copies | Max runs/s at Fmax |
|---|---:|---:|---:|---:|---:|---:|---:|
| BERT | 109,922 → **79,191 (−28.0%)** | 38,474 → 31,959 | 164 → 163 | 640 → 512 | +2.810 → +2.842 | 15 → 16 (BRAM) | 32,567 → 34,893 (+7.1%) |
| GPT | 107,205 → **76,135 (−29.0%)** | 39,552 → 33,068 | 150.5 → 149.5 | 448 → 320 | +2.842 → +2.842 | 16 → 17 (BRAM) | 42,914 → 45,596 (+6.2%) |

Vectorless power falls from 4.892 to 4.506 W (BERT) and from 4.909 to 4.469 W (GPT).

**BRAM now limits copies** instead of LUTs, as predicted: LUTs alone would allow 21 BERT and
22 GPT copies. So this step adds only 1–2 copies by itself. T16 and T17 lower BRAM, and the
score RAM (−18) and the FFN biases (−7 to −15) are the next candidates.

## T16: write K straight into KT

**Issue.** K was written to one RAM, then copied byte by byte into its transpose KT during
`TRANSP_K`, at 17 cycles per word. That cost BERT 544 cycles per layer. GPT paid 272 cycles per
layer on every token, rewriting a whole 16-token group to change one position.

**Change.** Each K output group is now written directly into KT as `PROJ_K` produces it, one byte
per cycle, in the idle cycles between groups. `packed_row_ram_bwe` gives KT one write enable per
lane, so a write touches only that token's lane. `u_k` and the `TRANSP_K` state are gone.

**Why it's exact.** KT ends up holding the same values. Lanes a KV-cache step does not write keep
their earlier contents, and any position after the current one is masked by causal attention.

**Verified.** All tests pass bit-exact, and the cycle savings match the estimate exactly:

| Model | Cycles before | Cycles after | Change |
|---|---:|---:|---:|
| BERT | 64,060 | **62,972** | −1,088 (−1.7%) |
| GPT | 52,087 | **46,647** | −5,440 (−10.4%) |

**Measured** (`benchmark_results/tx_S2ktdirect_xcu250_2L_100mhz/`), against T15:

| Model | LUT | FF | BRAM | WNS (ns) | Max copies | Max runs/s at Fmax |
|---|---:|---:|---:|---:|---:|---:|
| BERT | 79,191 → 79,020 (−0.2%) | 31,900 | 163 → 155 | +2.842 → +2.842 | 16 → 17 (BRAM) | 34,893 → 37,715 (+8.1%) |
| GPT | 76,135 → 76,222 (+0.1%) | 32,988 | 149.5 → 141.5 | +2.842 → +2.842 | 17 → 18 (BRAM) | 45,596 → 53,908 (+18.2%) |

## T17: one packed X RAM

**Issue.** Activations went from packed rows to single bytes and back to packed rows on every
layer: the top read `BUF_A`/`BUF_B` and sent bytes one at a time to the block, which fed four
per-head byte RAMs and re-gathered a packed copy for the residual. X existed 7 times (`BUF_A`,
`BUF_B`, 4 × `u_x`, `u_res1_x_buf`), and each reload cost BERT 2,176 cycles.

**Change.** `transformer_block` holds one packed X RAM (`u_x`):

- **Writes:** the embedding pass and LN2 write it directly, so each layer's output is already the
  next layer's input. `tb_encoder_block` can still load it through `x_we`/`x_waddr`/`x_wdata`.
- **Reads:** all four heads share head 0's read address, then Residual 1 reads it through the
  output address. A simulation-only assertion in `mhsa_core` checks the heads stay in lockstep.
- **Heads:** the three identical lane registers for Q, A and X become one `a_lane_r`.
- **Tops:** `BUF_A`, `BUF_B`, `ld_cnt`, `ld_row_ready` and every `*_LD` state are gone. `lm_head`
  captures its input from the last layer's output, the way BERT already captured `cls_vec`.

**Verified.** All tests pass bit-exact, the assertion never fired, and the savings match the
estimate exactly:

| Model | Cycles before | Cycles after | Change |
|---|---:|---:|---:|
| BERT | 62,972 | **58,620** | −4,352 (−6.9%) |
| GPT | 46,647 | **44,947** | −1,700 (−3.6%) |

Extra checks on this version, all correct: a second BERT inference and a second GPT generation
without a reset, GPT in non-cached mode (`kv_cache_en = 0`, 534,475 cycles, every token matches the
golden), and both models at other lane counts through `TRANSFORMER_P`:

| `TRANSFORMER_P` | BERT cycles | GPT cycles |
|---:|---:|---:|
| 16 | 58,620 | 44,947 |
| 8 | 115,116 | 86,947 |
| 4 | 228,108 | 170,947 |

GPT's steady token spacing is now **5,525 cycles**, down from 8,317 at T12b. 
**Measured** (`benchmark_results/tx_S4xram_xcu250_2L_100mhz/`), against T16:

| Model | LUT | FF | BRAM | WNS (ns) | Max copies | Max runs/s at Fmax |
|---|---:|---:|---:|---:|---:|---:|
| BERT | 79,020 → 79,201 (+0.2%) | 31,900 → 31,727 | 155 → 149 | +2.842 → +2.842 | 17 → 18 (BRAM) | 37,715 → 42,898 (+13.7%) |
| GPT | 76,222 → 76,900 (+0.9%) | 32,988 → 33,318 | 141.5 → 135.5 | +2.842 → +2.842 | 18 → 19 (BRAM) | 53,908 → 59,056 (+9.5%) |

## T18: more divider cycles

**Issue.** After T17 the softmax divider alone limited the clock, with 2 ns more delay than any other block.

**Change.** A larger `DIV_CYCLES`, so each cycle does fewer long-division steps. The result is unchanged: this is the same exact restoring division.

**Measured** on T17, post-synthesis:

| `DIV_CYCLES` | Steps per cycle | BERT LUT | BERT Fmax (MHz) | GPT LUT | GPT Fmax (MHz) | BERT cycles | GPT cycles |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 6 | 79,201 | 139.7 | 76,900 | 139.7 | 58,620 | 44,947 |
| 6 | 4 | 76,144 | 172.2 | 72,759 | 194.3 | 58,686 | 44,987 |
| **8** | **3** | **73,178** | **181.2** | **69,853** | **194.4** | 58,752 | 45,027 |

The cycle counts at 6 are from simulation; those at 8 are projected from the same +2 per softmax call. Both models stay bit-exact at 6.

**8 is kept:** it matches or beats 6 on the clock and uses about 3k fewer LUTs, because each lane has fewer divide steps to build. **The worst path has moved out of the divider** to the softmax max tree (`sm_in_scores` → `max_reg`, 5.0–5.4 ns). All of these are post-synthesis estimates; routing has not been run.

## T19: feed scores straight into softmax

**Issue.** `SCORES` wrote every row to a 4.5-tile score RAM per head, then a separate stage read each row back into the softmax. Nothing needed the stored rows afterwards.

**Change.** Each score group goes directly into the softmax input as `matmul_v2` produces it, and the softmax starts on the row's last group. The next row can start meanwhile; only its last group waits (through `a_ready`) if the softmax is still busy. `u_score_ram` and the separate stage are gone, and `tb_attention` now checks raw scores at the matmul output.

**Measured** on `DIV_CYCLES = 6`, against the T18 sweep at the same setting:

| Model | BRAM | LUT | FF | WNS (ns) | Cycles |
|---|---:|---:|---:|---:|---:|
| BERT | 149 → **131** | 76,144 → 75,268 | 31,953 → 31,491 | +4.194 → +4.194 | 58,686 → 58,083 |
| GPT | 135.5 → **117.5** | 72,759 → 72,009 | 33,517 → 33,558 | +4.854 → +4.854 | 44,987 → 44,847 |

## T20: FFN biases in LUT memory

**Issue.** The FFN biases are 512 bits wide and at most 32 rows deep, which used 15 BRAM tiles for values that fit 12 bits (BERT) and 9 bits (GPT).

**Change.** `MEMORY_STYLE("distributed")` on `u_b1` and `u_b2`. The tables do not change. This is the narrow part of the reverted T4, kept now because BRAM limits copies.

**Measured** on `DIV_CYCLES = 6`, against T19. Cycle-identical and bit-exact:

| Model | BRAM | LUT | FF | WNS (ns) |
|---|---:|---:|---:|---:|
| BERT | 131 → **116** | 75,268 → 76,299 (+1,031) | 31,491 → 32,557 (+1,066) | +4.194 → +4.194 |
| GPT | 117.5 → **102.5** | 72,009 → 73,042 (+1,033) | 33,558 → 34,625 (+1,067) | +4.854 → +4.854 |

## Where T13–T20 leave the design

**Current design:** every T13–T20 change, with `DIV_CYCLES = 8`. Against the snapshot before T13, on the same part, clock and flow (post-synthesis, not routed):

| Model | LUT | FF | BRAM | DSP | Est. Fmax (MHz) | Cycles | Est. latency (ms) | Power (W) | Max copies | Max runs/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | 108,727 → **73,334** (−32.6%) | 41,896 → 32,658 | 164 → **116** | 640 → 512 | 143.5 → **181.2** | 97,848 → **58,149** (−40.6%) | 0.682 → **0.321** | 4.875 → 4.325 | 15 → 23 | 21,994 → **71,681** (3.26×) |
| GPT | 106,376 → **70,126** (−34.1%) | 43,100 → 34,745 | 150.5 → **102.5** | 448 → 320 | 143.5 → **194.4** | 72,527 → **44,887** (−38.1%) | 0.506 → **0.231** | 4.889 → 4.202 | 16 → 24 | 31,651 → **103,921** (3.28×) |

GPT's steady token spacing is **5,519 cycles** (8,317 at T12b), or 35,217 tokens/s for one copy at estimated Fmax.

**Verified on this exact RTL.** All unit, block and top-level tests pass bit-exact, plus MLP and LeNet. A second inference without a reset gives identical results in both models. Other lane counts pass through `TRANSFORMER_P`:

| `TRANSFORMER_P` | BERT cycles | GPT cycles |
|---:|---:|---:|
| 16 | 58,149 | 44,887 |
| 8 | 114,199 | 86,767 |
| 4 | 226,671 | 170,527 |

**Through `run_unified_accelerator.sh` at the defaults (2026-10-31):** BERT passes in 58,149 cycles with logits `[-41670, 31127]`, and GPT passes in 44,887 cycles with tokens `9 40 53 66 26`.

**GPT place and route (2026-10-31, `tx_T21final_impl_xcu250_2L_100mhz`):** WNS +2.504 ns, hold +0.005 ns, 0 routing errors, **routed Fmax 133.4 MHz**, 68,640 LUT, 34,745 FF, 102.5 BRAM, 320 DSP, 3.940 W. This run's own out-of-context synthesis gave 199.7 MHz (+4.992 ns), a loss of 2.488 ns; the 194.4 MHz above is the separate in-context synthesis run. All 10 worst paths are in the shared LayerNorm: `mean_val_reg` → `vsum_reg` (21 levels, 66.6% routing), then `rsqrt_addr_reg` → `pp_in_data_reg`. Routed copies are 25 (LUT), for 604,296 tokens/s projected, 2.60× routed T12b. 

**BERT place and route (same folder):** WNS +2.516 ns, hold +0.009 ns, 0 routing errors, **routed Fmax 133.6 MHz**, 71,584 LUT, 32,659 FF, 116 BRAM, 512 DSP, 4.144 W. This run's own out-of-context synthesis gave 185.8 MHz (+4.619 ns), a loss of 2.103 ns; the 181.2 MHz above is the separate in-context synthesis run. The worst path is also in the shared LayerNorm: `rsqrt_addr_reg` → `pp_in_data_reg[38]` (59.3% routing, -0.398 ns skew). Routed copies are 23 (BRAM), for 52,851 inferences/s projected, 3.11× routed T12b.

**GPT place and route at a 6 ns target (`tx_T21final_impl6ns_xcu250_2L_167mhz`):** WNS -0.052 ns (2 failing endpoints, TNS -0.069 ns), hold +0.009 ns, 0 routing errors, 6.052 ns critical path (**165.2 MHz, not closed at 166.7 MHz**), 68,945 LUT, 34,754 FF, 102.5 BRAM, 320 DSP, 4.608 W. Synthesis is identical to the 10 ns run because the clock is created after `synth_design`. The worst path is still `mean_val_reg` → `vsum_reg`. Against that run's own out-of-context post-synthesis path of 5.008 ns, the 10 ns run lost 2.488 ns and this run lost 1.044 ns, so the 133.4 MHz above reflects a relaxed target and is not the design's limit.

**Not verified on this RTL:** full-model `TRANSFORMER_P = 2`, stopped early to save time. The attention and encoder block tests do pass at `P = 2`.

**Before/after sweep (2026-11-02, script since removed; rerun with the [transformer comparisons](../../testing/README.md#optional-transformer-comparisons-on-your-local-machine)):** every run's outputs equalled the integer Python model's. BERT cycles in this sweep count from `ap_start`, 2 fewer than the figures below (58,147, 103,903, 97,846).

- **GPT without the KV cache now passes on this RTL:** 529,795 cycles against 44,885 with it (11.80×), same tokens. Causal masking over many rows works after T19. The unified top still always uses the cache.
- **BERT with the `[CLS]` skip off:** 103,905 cycles, with layer 1 taking the full 51,499 cycles instead of 5,743. Against 58,149, that is 1.79×.
- **Before T13–T20 (`d1d1bbe`):** BERT 97,848 → 58,149 (1.68×), GPT 72,525 → 44,885 (1.62×).

`tb_gpt_decoder_top` reports 2 fewer GPT cycles than `run_unified_accelerator.sh`, on both commits.

### Remaining bottlenecks

**Clock.** Worst post-synthesis path ending in each block:

| Block | BERT delay (ns) | GPT delay (ns) |
|---|---:|---:|
| Softmax max tree (`sm_in_scores` → `max_reg`) | 5.363 | 4.990 |
| LayerNorm | 4.788 | 4.788 |
| LM head | n/a | 4.696 |
| Attention `matmul` | 3.877 | 3.877 |
| FFN | 3.625 | 3.625 |
| `W_O` `matmul` | 3.380 | 3.380 |

Paths are now close together, so further clock gains need several fixes at once. Routing does set a different limit: see GPT's routed result above.

**Cycles.** Worked out from the block and FSM logs:

| Stage | BERT (58,149) | GPT per token (5,519) |
|---|---:|---:|
| FFN | about 33,800 (58%) | 2,048 (37%) |
| Q/K/V projections | about 10,300 (18%) | 384 (7%) |
| `W_O` | about 8,400 (14%) | 512 (9%) |
| LM head | n/a | 2,060 (37%) |
| Everything else | about 5,600 (10%) | about 515 (9%) |

**Copies.** Limits are now close together, so no single resource dominates: BERT LUT 23, BRAM 23, DSP 24, FF 105; GPT LUT 24, BRAM 26, DSP 38, FF 99.

---

## Checked and not worth doing

- **Unused `out_raw` / `out_group_raw` outputs**: Vivado trims unloaded registers.
  Confirm this in the hierarchical report rather than editing the RTL.
- **LayerNorm `in_mask`**: the callers tie it to all ones, so it folds away as a
  constant.

## Later (not trivial, out of scope here)

- Merge the 4 heads' Q/K/V projections into one `P=64` matmul pass, since they share
  the same A stream.
- Reciprocal-multiply softmax (one `1/sum` per row). This is not bit-exact and needs
  a golden update.
- `K_PAR` for the other matmuls, now that T13 has done the FFN. `W_O` is the easiest next one:
  the same two-read trick, about −4,200 BERT and −2,500 GPT cycles (estimate).
- Overlap LN1/LN2 row processing with the producer (streaming) instead of running
  them as separate passes.
