# Module-Level Synthesis and Full-Design Resource Estimation

Use this workflow when synthesizing the complete accelerator takes too long. It produces a defensible estimate of LUTs, flip-flops, BRAMs, and DSPs by synthesizing smaller physical RTL blocks and extrapolating their results.

This is a resource-estimation method, not a substitute for full-design timing closure. The report must label extrapolated values as estimates.

## 1. Fix one synthesis configuration

Every measurement used in one estimate must use the same:

- RTL revision and memory images
- Vivado version and synthesis strategy
- FPGA part: `xcu250-figd2104-2L-e`
- clock constraint: 10 ns (100 MHz)
- parallelism `P` and all architectural parameters

Changing any of these creates a different experiment. Record them in the final report.

## 2. Count physical RTL instances, not neural-network operations

Resource usage depends on hardware that exists simultaneously. A block invoked repeatedly by an FSM is counted once; two separately instantiated blocks are counted twice.

Important examples in this repository:

- `unified_accelerator_top` physically contains one each of `mlp_net`, `lenet`, `audioCNN`, `bert_encoder_top`, and `gpt_decoder_top`.
- BERT has multiple **logical** encoder layers folded onto one physical `transformer_block` (`CAUSAL=0`); count that block once.
- GPT has two **logical** decoder layers folded onto one physical `transformer_block` (`CAUSAL=1`); count that block once.
- A `transformer_block` contains one `mhsa_core`, one shared `ln_row_stage` (wrapping one `layernorm`), one packed X RAM, one `ffn_core`, two `residual_add` instances, and control logic.

Confirm the current hierarchy in RTL before using these counts. Do not infer instance counts only from model dimensions such as `NUM_LAYERS`.

## 3. Select a non-overlapping synthesis cut

Choose the largest submodules that finish synthesis in reasonable time. Each physical resource must occur in exactly one selected cut.

The preferred first cut for the unified accelerator is the five model tops:

| Selected block | Physical multiplicity |
|---|---:|
| `mlp_net` | 1 |
| `lenet` | 1 |
| `audioCNN` | 1 |
| `bert_encoder_top` | 1 |
| `gpt_decoder_top` | 1 |

If a model top is still too large, replace only that row with a disjoint decomposition. For example, replace `gpt_decoder_top` with its embedding, one physical decoder block, LM head, and a separately estimated allowance for top-level buffers/control. Never add both a parent result and its child results.

Prefer synthesizing a complete physical block such as `transformer_block` over summing every primitive. Vivado can share, trim, pack, or change memory inference across boundaries, so finer cuts usually increase estimation error.

## 4. Synthesize each selected block

The batch script accepts an RTL top, `P`, part, clock, and output directory:

```bash
vivado -mode batch \
  -log benchmark_results/module_estimate/gpt_decoder_top/vivado.log \
  -journal benchmark_results/module_estimate/gpt_decoder_top/vivado.jou \
  -source system_verilog/vivado/benchmark_module_synth.tcl \
  -tclargs xcu250-figd2104-2L-e gpt_decoder_top 16 10.0 \
  benchmark_results/module_estimate/gpt_decoder_top
```

Repeat for every selected top. The script writes `summary.csv`, flat and hierarchical utilization reports, a timing summary, and a post-synthesis checkpoint.

Before accepting a result, verify:

1. synthesis completed with no fatal error or invalidating critical warning;
2. the elaborated parameter values match the full design;
3. weight/ROM files exist and representative memories were not optimized away;
4. unexpected LUT-RAM/BRAM inference warnings are recorded;
5. `summary.csv` contains numeric LUT, register, BRAM, and DSP values.

### Parameter warning

`benchmark_module_synth.tcl` overrides only `P` (and, for the model tops, the ROM files). This is exact only when the selected top's other defaults match its full-design instantiation. The transformer submodules (`attention_core`, `mhsa_core`, `ffn_core`, `layernorm`, `transformer_block`) now default to the shipped model shape (`SEQ_LEN=32`, `D_MODEL=64`, 4 heads, `D_FF=256`, 2 layers), but their weight-file parameters still default to empty, so a standalone run synthesizes empty ROMs. For a non-default configuration, or to include weights, create a small synthesis-only wrapper that instantiates the module with the exact production parameters and synthesize that wrapper. Do not scale a default-sized result merely by parameter ratios unless it is explicitly presented as a rough estimate and validated.

## 5. Extrapolate resources

For resource type \(r\), compute:

\[
R_{estimate,r} = \sum_i n_i R_{i,r} + R_{glue,r}
\]

where \(R_{i,r}\) is the standalone result for selected block \(i\), \(n_i\) is its physical instance count, and \(R_{glue,r}\) covers logic outside the selected blocks.

For the preferred five-model cut, `R_glue` is the unified wrapper's command FSM, input/output muxing, and profiler. If it cannot be synthesized independently, report the raw model sum and a justified wrapper allowance or state that wrapper logic is omitted. Do not silently call the raw sum an exact total.

Apply the formula separately to:

- CLB LUTs
- CLB registers (flip-flops)
- block RAM tiles
- DSPs

Keep fractional BRAM values such as `0.5`, because Vivado reports half-tile use. Do not estimate BRAM or DSP from memory bytes or MAC counts when direct module synthesis is available.

Use a calculation table in the report:

| Block | Count | LUT | FF | BRAM | DSP | Count × LUT | Count × FF | Count × BRAM | Count × DSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| Glue/allowance | 1 | ... | ... | ... | ... | ... | ... | ... | ... |
| **Estimated total** | | | | | | **...** | **...** | **...** | **...** |

## 6. Quantify extrapolation error

Standalone synthesis is not perfectly additive because hierarchy changes optimization, RAM packing, constant propagation, and shared control logic. Validate the method with the largest aggregate that still finishes:

1. synthesize two or more adjacent blocks together in a small wrapper;
2. compare its result with the sum of their standalone results;
3. for each resource, calculate

\[
error_r(\%) = 100\frac{R_{aggregate,r}-\sum_i R_{i,r}}{R_{aggregate,r}}
\]

4. use the observed discrepancy as an uncertainty band for the full estimate, or explain why it is not representative.

If no aggregate validation finishes, explicitly state that the estimate has unmeasured hierarchy error. Avoid invented percentage margins.

## 7. Treat timing separately

LUTs, FFs, BRAMs, and DSPs can be approximately added; timing cannot. Never add WNS, delays, or Fmax values across modules.

Report each module's post-synthesis WNS and estimated critical delay:

\[
T_{crit,i} = T_{clock} - WNS_i
\]

The slowest standalone module can be reported as a module-level timing indicator, but not as guaranteed full-design timing. Top-level routing, fanout, and muxing are absent. Full-design synthesis or implementation is required for authoritative system WNS/Fmax.

## 8. What to submit

The resource-estimation section should include:

- part, clock, Vivado version, RTL revision, `P`, and relevant dimensions;
- the physical hierarchy and why the chosen cut has no overlap;
- per-module LUT, FF, BRAM, and DSP results;
- multiplicities and the complete extrapolation calculation;
- glue-logic treatment;
- aggregate-validation error or a clear limitation statement;
- estimated full-design totals, visibly labelled **estimated**;
- raw report paths so results are reproducible;
- warnings that affect memory inference or resource validity.

Use behavioral simulation for the demo and correctness comparison. Post-synthesis simulation is not required by the supplied course instructions, and resource extrapolation must not be presented as functional validation.

