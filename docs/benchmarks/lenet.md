> **Trained-checkpoint result (2026-10-29):** P8, 5/8/3, three slots sustains 4,176 cycles/image with 18,436 LUTs, 13,581 FFs, 18.5 BRAM tiles and zero DSPs. Resource bound: 93 copies, **2,227,011 images/s at 100 MHz**; WNS +4.067 ns, critical period 5.933 ns. See [trained LeNet synthesis](../models/lenet.md#trained-lenet-synthesis). Earlier rows retain their original fixture/provenance. Logits in this log come from those earlier weights, not from the ones now in `submission/`.

# LeNet Baseline Benchmark

This is the optimization baseline for the complete `lenet` RTL top. Every row is synthesized directly; no layer/module extrapolation is used.

## Baseline configuration

- Source revision: `a3781c0cc372f8ba23e17436d4e3cc14fde4c5ee` (`baseline`)
- FPGA: `xcu250-figd2104-2L-e`
- Tool: Vivado 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)
- Synthesis top: `lenet`
- Sweep: `P = 1, 2, 4, 8, 16, 32`
- Inputs and weights: deterministic offline LeNet fixture generated independently for each `P`
- Functional testbench: `system_verilog/tb/tb_lenet.sv`
- Remote result directory: `~/Hardware-Project-lenet-baseline/benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/`

The generator repacks all ten ROM images for each lane count. The synthesis script passes every ROM filename explicitly, preventing empty default memories from being optimized away.

## Functional baseline

All configurations produced the same expected logits:

```text
[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]
```

| P | Result | Cycles | Latency at 100 MHz (ms) | Speedup vs P=1 |
|---:|---|---:|---:|---:|
| 1 | PASS | 426,922 | 4.26922 | 1.000x |
| 2 | PASS | 213,934 | 2.13934 | 1.996x |
| 4 | PASS | 117,870 | 1.17870 | 3.622x |
| 8 | PASS | 59,510 | 0.59510 | 7.174x |
| 16 | PASS | 40,876 | 0.40876 | 10.444x |
| 32 | PASS | 38,916 | 0.38916 | 10.970x |

Cycles cover accelerator execution and exclude host-side input loading.

### Layer/stage cycle breakdown

Stage boundaries come from the `tb_lenet.sv` state-transition trace. Convolution values include their two-cycle post-processing drain. The five control cycles are the initial/start transitions not assigned to a compute stage.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |
| 32 | 20,394 | 1,177 | 15,110 | 151 | 1,611 | 372 | 96 | 5 | 38,916 |

Conv1 stops scaling beyond `P=8` because it has six output channels. Conv2 stops beyond `P=16` because it has sixteen, and FC2 is capped by its ten outputs. Only Conv3 and FC1 materially improve at `P=32`, so total speedup is nearly saturated.

## Direct post-synthesis results

| P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Provenance |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 2,449 | 2,101 | 23.5 | 7 | +2.187 | 7.813 | 127.99 | Met | 3.008 | Fresh run |
| 2 | 3,415 | 2,683 | 27 | 17 | +2.125 | 7.875 | 126.98 | Met | 3.045 | Fresh run |
| 4 | 5,280 | 4,056 | 33 | 33 | +1.899 | 8.101 | 123.44 | Met | 3.113 | Fresh run |
| 8 | 9,151 | 6,825 | 40.5 | 64 | -0.656 | 10.656 | 93.84 | Missed | 3.235 | Fresh run |
| 16 | 16,163 | 11,813 | 50.5 | 128 | -9.152 | 19.152 | 52.21 | Missed | Not measured | Existing direct run |
| 32 | 29,912 | 22,239 | 70 | 256 | -26.380 | 36.380 | 27.49 | Missed | Not measured | Existing direct run |

`Critical path = 10.000 - WNS`. `Estimated Fmax = 1000 / critical path`. These are post-synthesis, pre-place-and-route estimates. Vectorless power is a low-confidence Vivado estimate, not measured board power. The `P=16` and `P=32` resource/timing rows are reused from the direct full-top measurements in `docs/benchmarks/baseline.md`; they have the same revision, lane-packed memories, part, clock, Vivado version, and synthesis flow. They are measurements, not extrapolations. The newly started `P=16` rerun was cancelled at the user's request before power reporting, and `P=32` was not rerun.

### Baseline observations

- The 100 MHz constraint is met through `P=4`; `P=8` is the first failing point.
- `P=8` gives the lowest cycle/Fmax-combined latency among these direct measurements. Wider configurations save relatively few cycles while their critical paths grow sharply.
- From `P=16` to `P=32`, cycles improve only 4.8%, while LUTs rise 85.1%, FFs 88.3%, BRAM 38.6%, and DSPs 100%.

## Reproduction

Prepare and functionally verify all memory packings from the repository root:

```bash
system_verilog/scripts/prepare_sweep.sh
```

Then run each complete top on the Vivado host:

```bash
for p in 1 2 4 8 16 32; do
  out="benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/p${p}"
  mkdir -p "$out"
  vivado -mode batch \
    -log "$out/vivado.log" \
    -journal "$out/vivado.jou" \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e lenet "$p" 10.0 "$out"
done
```

Each point retains the checkpoint, utilization, hierarchical utilization, timing, high-fanout, clock-utilization, vectorless-power, summary CSV, log, and journal artifacts.

## Optimization comparison rules

An optimization result is comparable only when it uses the same part, clock constraint, Vivado version, lane-specific memories, and synthesis flow. It must pass the matching self-checking RTL simulation before its synthesis numbers are accepted. Report both absolute values and percentage changes against the corresponding baseline `P` row.

## Priority 1: counter-based convolution addresses

Working-tree RTL based on `1d4b21970398934b457601618c30a0eb6368becc` replaces the divisions and remainders in the `convLayer` im2col decoder with bounded counters for output position, kernel position, and input channel. Registered row/window bases and a kernel offset advance the HWC image address. The `matmul_v2` engine exports issue and row-advance strobes to keep the counters aligned with its existing reduction schedule. A registered padding flag aligns zero padding with the synchronous input RAM response. For power-of-two `P`, scalar row/lane extraction and result-group indexing in `lenet`, `mlp_core`, and `convLayer` use constant shifts and masks; other `P` values retain their existing quotient/remainder mapping. The final address is formed from registered counter state and presented to the synchronous RAM in the same cycle, preserving the original pipeline latency.

The independent `tb_conv_address_counter.sv` compares every issued address and RAM-response padding value with the original mathematical HWC mapping. It passes for a padded, strided `7x8x3` case at `P=4` and `P=6`, plus the Conv2 `14x14x6` (`30,000` requests at `P=8`) and Conv3 `5x5x16` (`3,200` requests at `P=16`) shapes. The full `tb_lenet.sv` sweep uses regenerated, lane-packed ROMs at `P=1, 2, 4, 8, 16`; `P=32` is excluded by request.

| P | Functional result | Cycles | 100 MHz latency (ms) | Cycle change vs baseline |
|---:|---|---:|---:|---:|
| 1 | PASS | 426,922 | 4.26922 | 0.0% |
| 2 | PASS | 213,934 | 2.13934 | 0.0% |
| 4 | PASS | 117,870 | 1.17870 | 0.0% |
| 8 | PASS | 59,510 | 0.59510 | 0.0% |
| 16 | PASS | 40,876 | 0.40876 | 0.0% |

Stage cycles come from the `tb_lenet.sv` state-transition trace. The five control cycles and convolution drain cycles use the same accounting as the baseline; every row sums to its total.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |

### Direct post-synthesis optimization results

Vivado 2022.1 synthesized the complete `lenet` top sequentially at the same XCU250 part and 10.000 ns constraint as the baseline. The ten ROM files for every `P` are byte-identical to the retained baseline snapshot (`diff -qr` returned no differences). Every run completed with no errors or critical warnings. The source snapshot contains the working-tree RTL based on `1d4b219`, not an unmodified Git commit; its archive SHA-256 is `c160dfbefbacd0bc7519d9e8959df4e51314fea76a6720f740e94ee3bdd9b976`.

| P | LUT | LUT use, baseline → new (% of FPGA) | FF | FF use, baseline → new (% of FPGA) | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 2,065 | 0.142 → 0.120 | 2,198 | 0.061 → 0.064 | 23.5 | 7 | +4.504 | 5.496 | 181.95 | Met | 3.000 | 2.34636 |
| 2 | 3,039 | 0.198 → 0.176 | 2,780 | 0.078 → 0.080 | 27 | 17 | +5.171 | 4.829 | 207.08 | Met | 3.036 | 1.03309 |
| 4 | 4,892 | 0.306 → 0.283 | 4,153 | 0.117 → 0.120 | 33 | 33 | +4.888 | 5.112 | 195.62 | Met | 3.100 | 0.60255 |
| 8 | 8,761 | 0.530 → 0.507 | 6,922 | 0.197 → 0.200 | 40.5 | 64 | -0.656 | 10.656 | 93.84 | Missed | 3.219 | 0.63414 |
| 16 | 15,772 | 0.935 → 0.913 | 11,910 | 0.342 → 0.345 | 50.5 | 128 | -9.152 | 19.152 | 52.21 | Missed | 3.429 | 0.78286 |

LUT and FF use are percentages of the XCU250's 1,728,000 available CLB LUTs and 3,456,000 available CLB registers, respectively, calculated from the baseline and new counts. They measure device capacity consumed; WNS and the path reports identify the timing bottleneck. `Critical path = 10.000 - WNS`; estimated Fmax is `1000 / critical path`. Estimated latency at Fmax combines that post-synthesis clock estimate with the measured cycles above. It is not routed or board-measured latency. Power is Vivado's vectorless estimate, not a board measurement.

### Capacity for parallel LeNet copies

The table below divides the XCU250's total LUT, FF, BRAM, and DSP capacities by one LeNet instance's measured usage, then takes the smallest whole-number result. These are resource-arithmetic upper bounds; placement, routing, interfaces, memory bandwidth, and power can lower the achievable count. In particular, `P=8` and `P=16` still miss the 100 MHz constraint.

| P | LUT-limited copies, baseline → new | FF-limited copies, baseline → new | BRAM-limited copies | DSP-limited copies | Ideal overall copies, baseline → new | Limiting resource | BRAM per copy (% of device) | Estimated Fmax (MHz), baseline → new | Max inferences/s at estimated Fmax, baseline → new | Max inferences/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 705 → 836 | 1,644 → 1,572 | 114 | 1,755 | 114 → 114 | BRAM | 0.87% | 127.99 → 181.95 | 34,177 → **48,586** (+42.2%) | 26,703 |
| 2 | 506 → 568 | 1,288 → 1,243 | 99 | 722 | 99 → 99 | BRAM | 1.00% | 126.98 → 207.08 | 58,763 → **95,829** (+63.1%) | 46,276 |
| 4 | 327 → 353 | 852 → 832 | 81 | 372 | 81 → 81 | BRAM | 1.23% | 123.44 → 195.62 | 84,829 → **134,428** (+58.5%) | 68,720 |
| 8 | 188 → 197 | 506 → 499 | 66 | 192 | 66 → 66 | BRAM | 1.51% | 93.84 → 93.84 | 104,078 → **104,078** (+0.0%) | n/a (misses 100 MHz) |
| 16 | 106 → 109 | 292 → 290 | 53 | 96 | 53 → 53 | BRAM | 1.88% | 52.21 → 52.21 | 67,701 → **67,701** (+0.0%) | n/a (misses 100 MHz) |

`Max inferences/s = ideal overall copies × estimated Fmax / cycles per image`. The cycle counts are identical in the baseline and Priority 1. Every copy runs its own image (batch 1 per copy) with no host or memory-bandwidth limit, so this is an upper bound for a chip filled with LeNets. The 100 MHz column applies only where 100 MHz is met. The XCU250 provides 1,728,000 CLB LUTs, 3,456,000 CLB registers, 2,688 BRAM tiles and 12,288 DSPs.

The extra 97 FFs per instance reduce FF-only replication capacity slightly, but FFs remain far from the limiting resource. LUT savings increase LUT-only capacity. Since BRAM use did not change, the ideal overall copy count does not increase at any measured P. The throughput gain therefore comes entirely from the higher estimated Fmax at `P<=4`, and `P=4` is the best Priority 1 chip-filling point (134,428 inferences/s).

| P | LUT change vs baseline | FF change vs baseline | BRAM / DSP change | WNS change (ns) | Estimated Fmax change | Estimated latency change |
|---:|---:|---:|---|---:|---:|---:|
| 1 | -384 (-15.68%) | +97 (+4.62%) | 0 / 0 | +2.317 | +42.16% | -29.66% |
| 2 | -376 (-11.01%) | +97 (+3.62%) | 0 / 0 | +3.046 | +63.08% | -38.68% |
| 4 | -388 (-7.35%) | +97 (+2.39%) | 0 / 0 | +2.989 | +58.47% | -36.90% |
| 8 | -390 (-4.26%) | +97 (+1.42%) | 0 / 0 | 0.000 | 0.00% | 0.00% |
| 16 | -391 (-2.42%) | +97 (+0.82%) | 0 / 0 | 0.000 | 0.00% | 0.00% |

The removed decoder was the baseline critical path at `P=1` and `P=2`, from the Conv1 reduction counter to the input RAM address. Their new worst paths run from the Conv3 weight ROM to a MAC accumulator. At `P=4`, the new worst path is already in the final class-selection logic.

At `P=8`, the critical path did not improve because the address decoder is absent from the worst path. Both baseline and optimized timing reports identify the **same** path from `fc2/u_post/out_group_raw_reg[0][1]` to `best_class_reg[0]/CE`: 39 logic levels, 10.415 ns data-path delay, and −0.656 ns WNS. Of that delay, 7.939 ns is estimated routing (76.2%). The `lenet.sv` class-selection loop compares the P final logits and updates `next_best`/`next_class` through a priority chain in one clock cycle; this optimization leaves that logic intact. `P=16` has the same class-selection bottleneck and unchanged −9.152 ns WNS. The routing component in these post-synthesis reports is Vivado's estimate for unplaced nets.

Under the post-synthesis Fmax estimate, `P=4` now has the lowest single-image latency (0.60255 ms), narrowly ahead of `P=8` (0.63414 ms). Routing may change that ranking.

Raw artifacts are retained locally under `benchmark_results/lenet_priority1_1d4b219_xcu250_2L_100mhz/` and on the Vivado host under `~/Hardware-Project-lenet-priority1/benchmark_results/lenet_priority1_1d4b219_xcu250_2L_100mhz/`. Each `P` directory contains the checkpoint, utilization and timing reports, vectorless power report, CSV summary, log, and journal. The transferred artifact archive SHA-256 is `794e266629ebd9f031c48d870925eb2bc4ceca45e0c09ef94af5f11959648bc5`.

Reproduce the functional sweep with `system_verilog/scripts/prepare_sweep.sh 1 2 4 8 16`. On the Vivado host, source `/tools/Xilinx/Vivado/2022.1/settings64.sh` and run `benchmark_module_synth.tcl` as shown in the baseline reproduction section for those five P values, using the optimization result directory above. The `P=32` optimization point was intentionally omitted.

## Priority 2: reduction parallelism (`K_PAR`)

Working-tree RTL based on `b966d7948b93fb292f6373ddb0fc8c944dca4697` (Priority 1 RTL; the intervening commit changes only analysis scripts and results) adds a second parallelism dimension to the three convolution engines. `P` still selects simultaneous output channels; `K_PAR` selects how many reduction terms each output lane consumes per cycle. The FC layers are unchanged (`K_PAR=1`).

### Design

- **Reduction order.** Within one kernel row, the `KERNEL*IN_C` HWC terms are contiguous in the activation buffer (5, 30 and 80 terms for Conv1/2/3). `convLayer` walks each kernel row in chunks of `K_PAR` contiguous terms using bounded `kernel_y` and `chunk` counters. A chunk never crosses a kernel row. The matrix engine's reduction length becomes `KERNEL*ceil(KERNEL*IN_C/K_PAR)`. When `K_PAR` does not divide the row, the last chunk's unused lanes are zeroed by a registered chunk mask aligned with the synchronous RAM response. `K_PAR=5` divides all three row lengths, so it has no masked lanes.
- **Activation fetch.** The input image RAM and the pong buffer, which feed Conv1 and Conv2/Conv3, gain a second read port (`packed_row_ram_2r`) that reads the packed row after the addressed one. `lenet` selects `K_PAR` adjacent lanes from the two rows, starting at the scalar address's lane. This is why the top caps the value at `KP = min(K_PAR, P+1)`: `P=1` runs `K_PAR=2`, `P=2` runs `K_PAR=3`, and `P>=4` runs the requested 5. Scalar address mapping is unchanged.
- **Weights.** Conv weight ROM rows are widened to `K_PAR*P` bytes, ordered as output group → kernel row → chunk. Term `i` of the chunk occupies lanes `i*P .. i*P+P-1`. Masked terms are stored as zero. `gen_lenet_golden.py --kpar K` produces this layout; `--kpar 1` reproduces the previous ROMs byte for byte.
- **Arithmetic.** `mac_tree_array` forms `P*K_PAR` INT8×INT8 products, sums each lane's `K_PAR` products into a registered `2*8+clog2(K_PAR)+1`-bit tree result, and then adds that result to the unchanged INT32 accumulator. The 5-term tree magnitude is at most 81,920, which fits its 20-bit width. The worst-case Conv3 reduction is 400×16,384 plus bias, far below 2³¹, so the INT32 accumulator is unchanged. The tree register adds one pipeline stage, which `matmul_v2` absorbs with one extra result-alignment stage when `K_PAR>1`. Rounding, saturation and post-processing are unchanged. `matmul_v2` defaults to `K_PAR=1`, which keeps the existing `mac_array` path, so the MLP, attention and FFN users are not affected.
- **Restriction.** `K_PAR>1` requires `PADDING=0`, which all LeNet convolutions satisfy. This is checked at elaboration.

### Functional verification

1. **Default fixture, K_PAR=5.** `tb_lenet.sv` passes at `P=1, 2, 4, 8, 16` with the same expected logits as the baseline, `[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]`.
2. **K_PAR=1 regression.** At `P=8` and `P=16`, `K_PAR=1` reproduces the Priority 1 cycle counts exactly (59,510 and 40,876).
3. **Differential test with a random fixture.** The default fixture's weights do not depend on the reduction index (`(k*3+...)%3` cancels `k`), so it cannot detect a mis-ordered reduction. A new `--seed` generator option produces random k-dependent weights, biases and inputs, and a new `+dump=<file>` testbench option records every raw INT32 output group of Conv1, Conv2, Conv3, FC1 and FC2. With seed 7, the `K_PAR=5` dumps are **identical** to the `K_PAR=1` dumps at every P: 6,518 / 3,259 / 2,022 / 1,012 / 899 groups at `P=1/2/4/8/16`.
4. **Pool → Conv layout defect, found and fixed.** Before the fix, on the random fixture the Python golden matched the RTL at `P=1` and `P=2` but **not** at `P=4, 8, 16`, for both `K_PAR=1` and `K_PAR=5`. Pool1 wrote one row per `(position, channel group)`, while Conv2 reads compact scalar HWC rows (`row = addr/P`). The two layouts agree only when `P` divides 6. Conv3 was unaffected because `P` divides 16. The deterministic fixture hid the defect because its weights ignore the reduction index and the activations saturate. **Fix:** `poolWrapper` has a new `COMPACT_OUT` parameter, which `lenet` sets for both pools. When the channel count is not a multiple of `P`, each pooled group's valid lanes are appended to a `P`-lane packing buffer, and a compact row is written whenever `P` values are ready. When it is a multiple (Pool2 at every swept P, and Pool1 at `P=1, 2`), the layouts already agree and the original path is used unchanged. A final flush cycle is generated only if the last group would straddle a row boundary, which never happens for LeNet, so **all cycle counts are unchanged**. `audioCNN` translates the grouped layout itself and keeps the default (`COMPACT_OUT=0`). **After the fix**, random fixture seed 7 matches the Python golden at every `P = 1, 2, 4, 8, 16`, for both `K_PAR=1` and `K_PAR=5`. Seeds 11 (`P=4, 16`) and 23 (`P=8, 16`) also pass, the `K_PAR=1`/`K_PAR=5` raw dumps remain identical, and the default-fixture sweep still passes with unchanged cycle counts.

### Cycles (`K_PAR=5`)

| P | Effective K_PAR | Result | Cycles | 100 MHz latency (ms) | Priority 1 cycles | Cycle change | Speedup |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 2 | PASS | 235,885 | 2.35885 | 426,922 | -44.75% | 1.810x |
| 2 | 3 | PASS | 82,757 | 0.82757 | 213,934 | -61.32% | 2.585x |
| 4 | 5 | PASS | 28,913 | 0.28913 | 117,870 | -75.47% | 4.077x |
| 8 | 5 | PASS | 15,033 | 0.15033 | 59,510 | -74.74% | 3.959x |
| 16 | 5 | PASS | 10,639 | 0.10639 | 40,876 | -73.97% | 3.842x |

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71,355 | 7,057 | 120,111 | 2,401 | 24,012 | 10,092 | 852 | 5 | 235,885 |
| 2 | 24,315 | 3,529 | 40,111 | 1,201 | 8,112 | 5,052 | 432 | 5 | 82,757 |
| 4 | 8,635 | 2,353 | 12,111 | 601 | 2,412 | 2,532 | 264 | 5 | 28,913 |
| 8 | 4,715 | 1,177 | 6,111 | 301 | 1,212 | 1,332 | 180 | 5 | 15,033 |
| 16 | 4,715 | 1,177 | 3,111 | 151 | 652 | 732 | 96 | 5 | 10,639 |

Stage cycles use the same `tb_lenet.sv` trace accounting as the baseline; every row sums to its total. Convolution stages now cost one extra drain cycle (tree register).

### K_PAR sweep at P=8 and P=16 (cycles)

Every point passes the default-fixture `tb_lenet.sv` with ROMs regenerated for that `K_PAR`. These are simulation results only; only `K_PAR=5` was synthesized.

**P=8**

| K_PAR | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total | Speedup vs K_PAR=1 | Conv share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 | 1.000x | 95.0% |
| 2 | 12,555 | 1,177 | 15,111 | 301 | 3,012 | 1,332 | 180 | 5 | 33,673 | 1.767x | 91.1% |
| 3 | 8,635 | 1,177 | 10,111 | 301 | 2,037 | 1,332 | 180 | 5 | 23,778 | 2.503x | 87.4% |
| 4 | 8,635 | 1,177 | 8,111 | 301 | 1,512 | 1,332 | 180 | 5 | 21,253 | 2.800x | 85.9% |
| 5 | 4,715 | 1,177 | 6,111 | 301 | 1,212 | 1,332 | 180 | 5 | 15,033 | 3.959x | 80.1% |
| 6 | 4,715 | 1,177 | 5,111 | 301 | 1,062 | 1,332 | 180 | 5 | 13,883 | 4.287x | 78.4% |
| 8 | 4,715 | 1,177 | 4,111 | 301 | 762 | 1,332 | 180 | 5 | 12,583 | 4.729x | 76.2% |
| 10 (runs as 9) | 4,715 | 1,177 | 4,111 | 301 | 687 | 1,332 | 180 | 5 | 12,508 | 4.758x | 76.1% |

**P=16**

| K_PAR | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total | Speedup vs K_PAR=1 | Conv share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 | 1.000x | 94.7% |
| 2 | 12,555 | 1,177 | 7,611 | 151 | 1,612 | 732 | 96 | 5 | 23,939 | 1.708x | 91.0% |
| 3 | 8,635 | 1,177 | 5,111 | 151 | 1,092 | 732 | 96 | 5 | 16,999 | 2.405x | 87.3% |
| 4 | 8,635 | 1,177 | 4,111 | 151 | 812 | 732 | 96 | 5 | 15,719 | 2.600x | 86.3% |
| 5 | 4,715 | 1,177 | 3,111 | 151 | 652 | 732 | 96 | 5 | 10,639 | 3.842x | 79.7% |
| 6 | 4,715 | 1,177 | 2,611 | 151 | 572 | 732 | 96 | 5 | 10,059 | 4.064x | 78.5% |
| 8 | 4,715 | 1,177 | 2,111 | 151 | 412 | 732 | 96 | 5 | 9,399 | 4.349x | 77.0% |
| 10 | 4,715 | 1,177 | 1,611 | 151 | 332 | 732 | 96 | 5 | 8,819 | 4.635x | 75.5% |

Observations:

- **Conv1 saturates at K_PAR=5.** Each 5-term kernel row needs at least one cycle, so Conv1 costs 784 positions × (5 chunks + 1 row-setup cycle) ≈ 4,715 cycles for any `K_PAR >= 5`. `K_PAR=4` is no better than 3 for Conv1 (two chunks per 5-term row). Beyond 5, the per-output `ROW` state of `matmul_v2` (one idle cycle per output position, about 1/6 of Conv1) and Pool1 (1,177) are the next fixed costs. Removing them belongs to Priority 3 (sliding window) and Priority 4 (fused pooling).
- **Conv2 and Conv3 keep scaling** with factors that divide 30 and 80. Above `K_PAR=5`, gains come only from them: at P=16, K_PAR=10 saves 1,820 more cycles (17%) but doubles the multiplier count again.
- **K_PAR=5 is the knee.** It is the smallest value that collapses Conv1, and it divides all three kernel-row lengths, so no product lane is wasted.

### Direct post-synthesis results (`K_PAR=5`)

Same part (`xcu250-figd2104-2L-e`), Vivado 2022.1, 10.000 ns constraint and `benchmark_module_synth.tcl` flow as the baseline. The script's new optional sixth argument passes `K_PAR=5` and selects the `benchmark_mem_sweeps/lenet/p<P>_k5/` ROMs. ROMs are regenerated from the same deterministic matrices in the K_PAR=5 layout, so their files differ from the Priority 1 snapshot by construction. Points ran sequentially. All five runs completed with no errors or critical warnings, and each log records all ten ROM initialization files.

| P | Effective K_PAR | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 2 | 2,383 | 2,172 | 25 | 7 | +5.442 | 4.558 | 219.39 | Met | 3.007 | 1.07516 |
| 2 | 3 | 4,062 | 2,846 | 28 | 17 | +4.599 | 5.401 | 185.15 | Met | 3.061 | 0.44697 |
| 4 | 5 | 8,841 | 4,389 | 39.5 | 33 | +4.666 | 5.334 | 187.48 | Met | 3.183 | 0.15422 |
| 8 | 5 | 16,557 | 7,389 | 56 | 64 | +0.103 | 9.897 | 101.04 | Met | 3.389 | 0.14878 |
| 16 | 5 | 31,471 | 13,030 | 71 | 128 | -10.335 | 20.335 | 49.18 | Missed | 3.757 | 0.21634 |

Change against the matching Priority 1 row:

| P | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | +318 (+15.40%) | -26 (-1.18%) | +1.5 (+6.38%) | +0 (+0.00%) | +0.938 | +20.58% | -44.75% | -54.18% |
| 2 | +1,023 (+33.66%) | +66 (+2.37%) | +1 (+3.70%) | +0 (+0.00%) | -0.572 | -10.59% | -61.32% | -56.73% |
| 4 | +3,949 (+80.72%) | +236 (+5.68%) | +6.5 (+19.70%) | +0 (+0.00%) | -0.222 | -4.16% | -75.47% | -74.41% |
| 8 | +7,796 (+88.99%) | +467 (+6.75%) | +15.5 (+38.27%) | +0 (+0.00%) | +0.759 | +7.67% | -74.74% | -76.54% |
| 16 | +15,699 (+99.54%) | +1,120 (+9.40%) | +20.5 (+40.59%) | +0 (+0.00%) | -1.183 | -5.82% | -73.97% | -72.36% |

`Critical path = 10.000 - WNS`; estimated Fmax is `1000 / critical path`. Estimated latency at Fmax combines that post-synthesis estimate with the measured cycles. It is not a routed or board-measured latency.

Vivado maps the INT8 MACs and adder trees to LUT/CARRY8 logic, not DSPs, as it did for the baseline MACs. The reported DSPs belong to the `post_proc` requantization multipliers, so DSP count stays flat while LUTs absorb the extra products. At `P=2`, the new worst path runs from the Conv3 weight ROM through a lane's adder tree to its `sum_q` register (20 logic levels, 5.246 ns). At `P=4`, the worst path is again the unchanged final class-selection logic (`fc2/u_post/out_group_raw_reg` → `best_class_reg[0]/CE`, 19 logic levels, 5.093 ns, 73.7% estimated routing), not the new reduction datapath. The extra LUTs at `P=4` (+3,949) come from two places in the hierarchical report. Each conv `mac_tree_array` uses 1,084 LUTs, against 268 for a P=4 `mac_array` (about +2.4k for three engines). Each 160-bit-wide conv weight ROM also carries 700 LUTs of read logic, which accounts for most of the remainder. No Priority 1 hierarchical report is available on this account for a per-ROM before/after comparison. BRAM rises by 6.5 tiles, mostly in the wider weight ROMs and the second read port on the image and pong buffers.

At `P=8` the 100 MHz constraint is nominally met (+0.103 ns), but **not because of this optimization**. The worst path is the same unchanged class-selection path that failed in Priority 1 (`fc2/u_post/out_group_raw_reg[0][1]` → `best_class_reg[0]/CE`). This run reports 37 logic levels and 9.656 ns (75.1% estimated routing), against 39 levels and 10.415 ns before. The difference is Vivado optimizing and estimating that untouched logic differently in a larger netlist. The margin is too small to expect it to survive place-and-route. Pipelining the class-selection loop remains the fix for `P>=8`. At `P=16` the same path fails as in Priority 1, now with 79 logic levels, 20.180 ns of data-path delay and 75.7% estimated routing (WNS -10.335 ns, against -9.152 ns before). The reduction datapath is not the limiter: each Conv `mac_tree_array` uses 2,136 LUTs and each 320-bit conv weight ROM 1,400 LUTs of read logic, which together account for most of the +7,796 LUTs.

**Synthesis provenance after the layout fix.** At the user's request, the synthesis results above were **not rerun** after the Pool → Conv layout fix. At `P=1` and `P=2`, `COMPACT_OUT` elaborates to the original pool logic, so those netlists are logically unchanged. At `P=4, 8, 16`, Pool1 gains the packing buffer: a `P`-lane register, a fill counter, a row counter and a `2P`-lane append shifter. These rows therefore slightly understate LUT/FF for the fixed design. The extra logic is unmeasured. It adds registers and LUT logic but no memory arrays or multipliers, so the BRAM-limited copy counts should not change. The timing rows are likewise pre-fix, and the packer's own paths are unmeasured.

### Capacity for parallel LeNet copies (`K_PAR=5`)

This uses the same method as the Priority 1 table. Max copies is the smallest of the per-resource limits. `Max inferences/s = max copies × estimated Fmax / cycles per image`, an upper bound with batch 1 per copy and no host, I/O, routing or power limit. `P=16` misses 100 MHz, and `P=8` meets it only by 0.103 ns before routing.

| P | LUT-limited copies | FF-limited copies | BRAM-limited copies | DSP-limited copies | Max copies | Limiting resource | BRAM per copy (% of device) | Estimated Fmax (MHz) | Cycles | Per-copy inferences/s | Max inferences/s at estimated Fmax | Max inferences/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 725 | 1,591 | 107 | 1,755 | **107** | BRAM | 0.93% | 219.39 | 235,885 | 930 | **99,520** | 45,361 |
| 2 | 425 | 1,214 | 96 | 722 | **96** | BRAM | 1.04% | 185.15 | 82,757 | 2,237 | **214,779** | 116,002 |
| 4 | 195 | 787 | 68 | 372 | **68** | BRAM | 1.47% | 187.48 | 28,913 | 6,484 | **440,923** | 235,188 |
| 8 | 104 | 467 | 48 | 192 | **48** | BRAM | 2.08% | 101.04 | 15,033 | 6,721 | **322,621** | 319,298 |
| 16 | 54 | 265 | 37 | 96 | **37** | BRAM | 2.64% | 49.18 | 10,639 | 4,622 | **171,024** | n/a (misses 100 MHz) |

### Trade-off: Priority 1 → Priority 2

| P | Max copies | Per-copy inferences/s | Max inferences/s at estimated Fmax | Single-image latency at estimated Fmax (ms) |
|---:|---:|---:|---:|---:|
| 1 | 114 → 107 (-6.1%) | 426 → 930 (2.18x) | 48,586 → 99,520 (**2.05x**) | 2.34636 → 1.07516 |
| 2 | 99 → 96 (-3.0%) | 968 → 2,237 (2.31x) | 95,829 → 214,779 (**2.24x**) | 1.03309 → 0.44697 |
| 4 | 81 → 68 (-16.0%) | 1,660 → 6,484 (3.91x) | 134,428 → 440,923 (**3.28x**) | 0.60255 → 0.15422 |
| 8 | 66 → 48 (-27.3%) | 1,577 → 6,721 (4.26x) | 104,078 → 322,621 (**3.10x**) | 0.63414 → 0.14878 |
| 16 | 53 → 37 (-30.2%) | 1,277 → 4,622 (3.62x) | 67,701 → 171,024 (**2.53x**) | 0.78286 → 0.21634 |

K_PAR costs 3–30% of the copies that fit on the chip, because the wider weight ROMs and second read ports add BRAM. Each copy, however, gets 2.2–4.3x faster, so the filled chip does 2.0–3.3x more inferences per second. `P=4, K_PAR=5` is the best chip-filling point (440,923 inferences/s, timing met with +4.666 ns of slack). `P=8` has the lowest single-image latency, but its timing margin is marginal.

### Bottleneck analysis (`K_PAR=5`)

| P | Replication bottleneck | Timing bottleneck (worst path) | Logic levels | Data-path delay (ns) | Estimated routing share | Largest cycle stage |
|---:|---|---|---:|---:|---:|---|
| 1 | BRAM (25 tiles) | Conv3 weight ROM → adder-tree `sum_q` | 16 | 4.403 | 32.8% | Conv2, 120,111 (50.9%) |
| 2 | BRAM (28 tiles) | Conv3 weight ROM → adder-tree `sum_q` | 20 | 5.246 | 32.4% | Conv2, 40,111 (48.5%) |
| 4 | BRAM (39.5 tiles) | `fc2` logits → `best_class` (class selection) | 19 | 5.093 | 73.7% | Conv2, 12,111 (41.9%) |
| 8 | BRAM (56 tiles) | `fc2` logits → `best_class` (class selection) | 37 | 9.656 | 75.1% | Conv2, 6,111 (40.7%) |
| 16 | BRAM (71 tiles) | `fc2` logits → `best_class` (class selection) | 79 | 20.180 | 75.7% | Conv1, 4,715 (44.3%) |

BRAM limits replication at every P, in both priorities. Timing is limited by the new reduction datapath only at `P<=2`; from `P=4` up, the unchanged class-selection loop is the limiter. Cycle time is still dominated by Conv2, and by Conv1 at `P=16`.

### Priority 2 conclusions

- `K_PAR=5` cuts cycles by 74–75% for `P>=4` and is bit-exact with the Priority 1 datapath (differential raw-output test).
- **Single-image latency:** the best estimated points are now `P=8` (0.14878 ms; its timing is marginal) and `P=4` (0.15422 ms, +4.666 ns slack). That is 3.9–4.0x faster than the previous best, Priority 1 `P=4` at 0.60255 ms. `P=16` is slower than both because the class-selection path limits it to 49 MHz.
- **Cost:** LUTs rise 15–100% and BRAM 4–41%, while DSPs are unchanged because the MACs are LUT-mapped. BRAM, the limiting resource for replication, admits fewer copies, but each copy is about 4x faster, so ideal whole-device throughput still rises 2.0–3.3x (+105% to +228%). `P=4, K_PAR=5` is the best throughput point.
- **Next bottlenecks:** (1) the unpipelined final class-selection loop limits Fmax from `P=8` up. (2) Conv1 is now 44% of `P=16` cycles and cannot shrink further with `K_PAR`. Its per-output `ROW` cycle and the separate Pool1 pass (Priorities 3/4) are the next targets. (3) BRAM is the replication limit at every point, so trimming BRAM (narrower conv weight rows, layout-aware buffers; Priority 5) directly raises chip-level inferences/s.

Raw artifacts are on the Vivado host under `~/Hardware-Project-lenet-priority2/benchmark_results/lenet_priority2_k5_b966d79_xcu250_2L_100mhz/` and locally under `benchmark_results/lenet_priority2_k5_b966d79_xcu250_2L_100mhz/`. Each `P` directory contains the checkpoint, utilization (flat and hierarchical), timing, high-fanout, clock-utilization and vectorless-power reports, the CSV summary, the log and the journal. The transferred source archive SHA-256 is `ba732adb94000647fc4b6febaa85f2482cf31fd508195d1dc42faea98ff7d4b2`; the returned artifact archive SHA-256 is `11a19f24fa3345b8c29f6216e5c04a5da4f694eac4f5ccfc64f82f73b6ad98e7`.

Reproduce with `K_PAR=5 system_verilog/scripts/prepare_sweep.sh 1 2 4 8 16`. Then, on the Vivado host, run the baseline command with `K_PAR` appended to the Tcl arguments: `-tclargs xcu250-figd2104-2L-e lenet <P> 10.0 <out> 5`.

## Priority 3: line buffers and a sliding 5x5 window (`LINE_BUF`)

RTL commit `b0177887fd331ba947b5e36bb81d4577d7531021` ("optim 3", on top of the Priority 2 RTL in `71ab27d`). The synthesized source archive was checked to be byte-identical to that commit's `rtl/`, `vivado/` and sweep script. The new `lenet` parameter `LINE_BUF` (default `1`) selects the new conv front end. `LINE_BUF=0` restores the Priority 2 datapath exactly, so both can be compared from one tree. `K_PAR=5` throughout.

### What changed and why

Priority 2 fed each conv engine with random im2col reads. Every issue read two adjacent packed rows (a second BRAM read port) and selected `K_PAR` lanes. That has three costs:

1. **Overlapping windows are re-read.** Adjacent stride-1 5x5 windows share 20 of 25 pixels, and every output-channel group re-reads the whole window. Conv inputs were read 53x to 165x more often than they are big.
2. **`K_PAR` was capped at `P+1`**, because two packed rows hold only `P+1` values starting from an arbitrary lane. `P=1` ran `K_PAR=2` and `P=2` ran `K_PAR=3`.
3. **`matmul_v2` spent one idle `ROW` cycle per output position**, about 1/6 of Conv1 at `P>=8`.

Priority 3 replaces the random reads with a streaming front end, `rtl/conv_line_buffer.sv`:

```text
packed-row RAM (1 read port, sequential addresses)
  -> 3-row prefetch FIFO -> pixel assembler (IN_C bytes per pixel)
  -> 4 line buffers (IN_W-5 pixels each, SRL16 shift registers)
  -> 5x5xIN_C window registers
  -> chunk mux (kernel row, chunk) -> registered K_PAR-term a_data -> mac_tree_array
```

- **Read once, in raster order.** Each conv layer reads every input row exactly once. A row counter replaces the per-term address arithmetic. For a new output column one pixel enters the window; for a new output row, five do.
- **Pixel assembly.** When `P % IN_C == 0` (Conv1 with `IN_C=1`, and Conv3 at `P=16`), the layer reads compact HWC rows holding `P/IN_C` pixels each. Otherwise it reads one pixel per `ceil(IN_C/P)` rows. Every channel then sits at a fixed lane, so the assembler needs no barrel shifter. This is why `lenet` now sets Pool1 `COMPACT_OUT = (P % 6 == 0)`. In line-buffer mode Pool1 therefore writes the original per-(position, channel-group) layout and needs no repacker. Pool2 still writes compact rows, which for 16 channels is the same layout at every `P<=16`.
- **Window → MAC.** Each window row's `5*IN_C` HWC terms are zero-padded to whole `K_PAR` chunks, so partial chunks need no mask. A `(kernel row, chunk)` mux selects one chunk per issue and registers it. That gives the same one-cycle latency as the RAM it replaces, so the reduction order and the ROM layout are unchanged. The window holds every term, so **`K_PAR` is no longer capped at `P+1`**: `P=1` and `P=2` now run `K_PAR=5`.
- **Stall and no `ROW` bubble.** `matmul_v2` gains an `a_ready` input (ISSUE waits while it is low) and a `STREAM_ROWS` parameter. In dense mode `STREAM_ROWS` moves straight from the last term of one output position to the first term of the next, skipping the `ROW` state. The window shifts on the same edge that samples its final chunk, so a non-wrapping step costs no cycle when the next pixel is already buffered. Other `matmul_v2` users (MLP, attention, FFN, LM head) tie `a_ready` high and keep `STREAM_ROWS=0`; their behaviour is unchanged.
- **Single-port activation RAMs.** The input image RAM and the pong buffer return to `packed_row_ram` (one read port).
- **Restrictions.** Line-buffer mode needs `STRIDE=1` and `PADDING=0`, which every LeNet conv satisfies; both are checked at elaboration. `audioCNN` and the existing conv testbenches keep `convLayer`'s default `LINE_BUF=0`. In simulation `convLayer` checks every cycle that the line buffer's window moves agree with `matmul_v2`'s `a_advance_row`.

### Cycle model

Measured conv-stage cycles match these closed forms exactly at every swept `P`, where `M` = output positions, `G = ceil(OUT_C/P)`, `RC = ceil(5*IN_C/K_PAR)`, and `CG` = RAM reads per pixel:

```text
Priority 2 : M * (G*5*RC + 1) + 11
Priority 3 : M * G*5*RC  +  CG*((KERNEL-1)*IN_W + KERNEL)  +  CG*(OUT_H-1)*(KERNEL-1)  +  13
             ^ MAC work     ^ window fill (exposed)           ^ 4 stall pixels per row wrap
```

The `+1` per position (the `ROW` bubble) is gone, but the line buffer adds an exposed **fill**: the first window needs 4 rows plus 5 pixels before any MAC work starts. It also adds a **wrap stall** at each new output row, because there is no shadow window. Whether a layer gets faster depends on which term is larger:

| Layer, P | Removed `ROW` cycles | Added fill + wrap cycles | Net |
|---|---:|---:|---:|
| Conv1, P>=8 (`M=784`, `CG=1`) | 784 | 133 + 108 | **-541** |
| Conv2, P=16 (`M=100`, `CG=1`) | 100 | 61 + 36 | -1 |
| Conv2, P=4 (`CG=2`) | 100 | 122 + 72 | +96 |
| Conv3, P=4 (`M=1`, `CG=4`) | 1 | 100 + 0 | +101 |

The large gains at `P=1` and `P=2` do not come from this table. They come from removing the `K_PAR` cap.

### Functional verification

1. **Default fixture.** `tb_lenet.sv` passes at `P=1, 2, 4, 8, 16` with the baseline logits `[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]`.
2. **`LINE_BUF=0` regression.** All five P values reproduce the Priority 2 totals exactly (235,885 / 82,757 / 28,913 / 15,033 / 10,639) and the Priority 2 stage tables.
3. **Random-fixture golden and differential test.** With random k-dependent weights (`--seed 7`), the RTL matches the Python golden at every `P`. The `+dump` raw INT32 output groups of Conv1, Conv2, Conv3, FC1 and FC2 are **identical** between `LINE_BUF=1` and `LINE_BUF=0` (6,518 / 3,259 / 2,022 / 1,012 / 899 groups at `P=1/2/4/8/16`). At `P=1, 2` this also compares `K_PAR=5` against the capped `K_PAR=2/3`. Seeds 11 (`P=4, 16`) and 23 (`P=1, 8, 16`) also pass.
4. **Other `K_PAR` values with the line buffer**, all passing the seed-7 golden, including cases with partial chunks: `P=8`, `K_PAR=1, 2, 3, 4, 6` (59,019 / 33,182 / 23,287 / 20,762 / 13,392 cycles); `P=4, K_PAR=8` (23,669); `P=16, K_PAR=10` (8,303); `P=2, K_PAR=4` (72,510).
5. **Unchanged users still pass:** `tb_conv_address_counter` (`P=4`, 864 requests), `tb_matmul` and `tb_mlp`.

### Cycles (`K_PAR=5`, `LINE_BUF=1`)

| P | Effective K_PAR (P2 → P3) | Result | Cycles | 100 MHz latency (ms) | Priority 2 cycles | Cycle change |
|---:|---|---|---:|---:|---:|---:|
| 1 | 2 → 5 | PASS | 102,789 | 1.02789 | 235,885 | -56.42% |
| 2 | 3 → 5 | PASS | 51,550 | 0.51550 | 82,757 | -37.71% |
| 4 | 5 → 5 | PASS | 28,569 | 0.28569 | 28,913 | -1.19% |
| 8 | 5 → 5 | PASS | 14,542 | 0.14542 | 15,033 | -3.27% |
| 16 | 5 → 5 | PASS | 10,123 | 0.10123 | 10,639 | -4.85% |

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23,774 | 7,057 | 48,595 | 2,401 | 10,013 | 10,092 | 852 | 5 | 102,789 |
| 2 | 12,014 | 3,529 | 24,304 | 1,201 | 5,013 | 5,052 | 432 | 5 | 51,550 |
| 4 | 8,094 | 2,353 | 12,207 | 601 | 2,513 | 2,532 | 264 | 5 | 28,569 |
| 8 | 4,174 | 1,177 | 6,110 | 301 | 1,263 | 1,332 | 180 | 5 | 14,542 |
| 16 | 4,174 | 1,177 | 3,110 | 151 | 678 | 732 | 96 | 5 | 10,123 |

Stage cycles use the same `tb_lenet.sv` trace accounting as the earlier sections; every row sums to its total. Pool and FC stages are unchanged. With line buffers Pool1 writes the grouped layout at `P>=4` and still takes the same cycles.

### Activation-memory traffic

These are packed-row reads of the conv input RAMs per image, counting both ports in Priority 2:

| P | Priority 2 row reads | Priority 3 row reads | Reduction |
|---:|---:|---:|---:|
| 1 | 429,120 | 2,600 | 165x |
| 2 | 143,240 | 1,300 | 110x |
| 4 | 44,480 | 748 | 59x |
| 8 | 22,240 | 374 | 59x |
| 16 | 15,120 | 285 | 53x |

These counts are computed from the issue schedule and the layouts, not measured. They are an activity proxy for BRAM read energy; no measured power claim is made.

### Direct post-synthesis results (`K_PAR=5`, `LINE_BUF=1`)

Same part (`xcu250-figd2104-2L-e`), Vivado 2022.1, 10.000 ns constraint and `benchmark_module_synth.tcl` flow as the earlier sections. The Tcl now takes a seventh argument, `LINE_BUF` (default 1), and reads ROMs from `benchmark_mem_sweeps/lenet/p<P>_k5_lb/`. At `P>=4` these ROMs are byte-identical in layout to Priority 2's `K_PAR=5` ROMs. At `P=1, 2` they use `K_PAR=5` instead of the capped 2 or 3. Points ran sequentially. All five runs completed with no errors or critical warnings, and each log records all ten ROM initialization files.

| P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 4,782 | 7,266 | 24 | 7 | +4.655 | 5.345 | 187.09 | Met | 3.045 | 0.54941 |
| 2 | 6,648 | 7,951 | 28.5 | 17 | +4.600 | 5.400 | 185.19 | Met | 3.102 | 0.27837 |
| 4 | 10,471 | 9,572 | 37.5 | 33 | +4.882 | 5.118 | 195.39 | Met | 3.207 | 0.14622 |
| 8 | 18,041 | 12,731 | 54 | 64 | +0.662 | 9.338 | 107.09 | Met | 3.431 | 0.13579 |
| 16 | 32,724 | 18,666 | 69 | 128 | -9.705 | 19.705 | 50.75 | Missed | 3.785 | 0.19947 |

Change against the matching Priority 2 row:

| P | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | +2,399 (+100.67%) | +5,094 (+234.53%) | -1 (-4.00%) | 0 | -0.787 | -14.72% | -56.42% | **-48.90%** |
| 2 | +2,586 (+63.66%) | +5,105 (+179.37%) | +0.5 (+1.79%) | 0 | +0.001 | +0.02% | -37.71% | **-37.72%** |
| 4 | +1,630 (+18.44%) | +5,183 (+118.09%) | -2 (-5.06%) | 0 | +0.216 | +4.22% | -1.19% | **-5.19%** |
| 8 | +1,484 (+8.96%) | +5,342 (+72.30%) | -2 (-3.57%) | 0 | +0.559 | +5.99% | -3.27% | **-8.73%** |
| 16 | +1,253 (+3.98%) | +5,636 (+43.25%) | -2 (-2.82%) | 0 | +0.630 | +3.20% | -4.85% | **-7.80%** |

`Critical path = 10.000 - WNS`; estimated Fmax is `1000 / critical path`. Latency combines that post-synthesis estimate with the measured cycles. It is not routed or board-measured.

**Where the resources went** (hierarchical report, `conv_line_buffer` instances as LUT/FF):

| P | Conv1 line buffer | Conv2 line buffer | Conv3 line buffer | Total line buffers | SRL16 (whole design) |
|---:|---:|---:|---:|---:|---:|
| 1 | 187 / 317 | 658 / 1,364 | 977 / 3,453 | 1,822 / 5,134 | 326 |
| 4 | 220 / 385 | 674 / 1,420 | 980 / 3,493 | 1,874 / 5,298 | 407 |
| 16 | 357 / 670 | 678 / 1,431 | 1,063 / 3,675 | 2,098 / 5,776 | 781 |

- **FFs (+5.1k to +5.6k at every P)** are almost entirely the window registers: 25 pixels × `IN_C` bytes. Vivado maps the line-buffer delay lines to SRL16 shift registers (Conv1 and Conv2), so they cost almost no FFs. Conv3 dominates, because its 5x5x16 input *is* the window: 3,200 window bits with no delay line, and only one output position to reuse them. FFs remain far from limiting (≥185 FF-limited copies at every P).
- **LUTs.** The chunk mux grows with the number of chunks per window: 5 for Conv1, 30 for Conv2, 80 for Conv3. The additions are partly offset by deleting the two-row lane-select muxes. At `P=1, 2` most of the LUT increase is the wider `K_PAR=5` adder trees and ROM rows that the cap had prevented.
- **BRAM falls by 1–2 tiles at `P!=2`.** The input image RAM and the pong buffer go back to single read ports. The saving is small because a BRAM's second port was cheap; most of Priority 2's BRAM increase came from the wider weight ROMs, which stay. At `P=2` the wider `K_PAR=5` ROM rows add 0.5 tile and net out the saving.

**Timing.** At `P=1, 2` the worst path is still the Conv3 weight ROM → adder tree → `sum_q` (18 logic levels). At `P=1` it is 0.787 ns longer than in Priority 2 because the tree now sums 5 products instead of 2. From `P=4` up, the worst path is still the unchanged `fc2` logits → `best_class` class-selection loop: 18, 35 and 75 logic levels with 73–75% estimated routing. The line buffer is not on any reported worst path. The small WNS gains at `P>=4` are Vivado estimating that untouched path differently in a different netlist, not an improvement attributable to this change. `P=8` now meets 100 MHz with +0.662 ns before routing, which is still too thin to rely on. `P=16` still misses.

**Provenance.** In both the Priority 2 synthesized rows and these rows, Pool1 has no repacker at `P>=4`. The Priority 2 rows predate the layout fix; here line-buffer mode uses the grouped layout. The Pool1 logic is therefore comparable.

### Capacity for parallel LeNet copies (`K_PAR=5`, `LINE_BUF=1`)

The method is the same as in the earlier sections: max copies is the smallest per-resource limit (1,728,000 LUTs, 3,456,000 FFs, 2,688 BRAM tiles, 12,288 DSPs). `Max inferences/s = max copies × estimated Fmax / cycles` is an upper bound with batch 1 per copy and no host, I/O, routing or power limit.

| P | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies (P2 → P3) | Limiting resource | Per-copy inferences/s | Max inferences/s at estimated Fmax (P2 → P3) | Max inferences/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 361 | 475 | 112 | 1,755 | 107 → **112** | BRAM | 1,820 | 99,520 → **203,856** (2.05x) | 108,961 |
| 2 | 259 | 434 | 94 | 722 | 96 → 94 | BRAM | 3,592 | 214,779 → **337,680** (1.57x) | 182,347 |
| 4 | 165 | 361 | 71 | 372 | 68 → **71** | BRAM | 6,839 | 440,923 → **485,583** (1.10x) | 248,521 |
| 8 | 95 | 271 | 49 | 192 | 48 → 49 | BRAM | 7,364 | 322,621 → **360,843** (1.12x) | 336,955 |
| 16 | 52 | 185 | 38 | 96 | 37 → 38 | BRAM | 5,013 | 171,024 → **190,501** (1.11x) | n/a (misses 100 MHz) |

BRAM is still the replication limit at every P. Because line-buffer mode uses slightly less BRAM, more copies fit at most P, even though every copy uses more LUTs and FFs. `P=4` remains the best chip-filling point (485,583 inferences/s, +4.882 ns slack).

### Priority 3 conclusions

- **Bit-exact** with the Priority 2 datapath on raw outputs of every layer, across random fixtures and nine `K_PAR` values.
- **Biggest win at small P:** removing the `P+1` cap gives `P=1` 2.29x and `P=2` 1.61x fewer cycles, which is 49% and 38% lower estimated latency.
- **Modest win at `P>=4`:** 1.2–4.9% fewer cycles (removed `ROW` bubble in Conv1, partly eaten by window fill), and 5–9% lower estimated latency. **Best single-image latency is now `P=8` at 0.13579 ms (timing thin), then `P=4` at 0.14622 ms (comfortable slack).**
- **Data movement:** conv input reads fall 53–165x, and address generation is a row counter.
- **Cost:** about +5k FFs per instance, mostly Conv3's window, plus +4–100% LUTs. Neither resource limits replication.
- **What is left:**
  1. The exposed window fill (133 Conv1 + 61×`CG` Conv2 + 25×`CG` Conv3 cycles) and the separate pool passes (1,177 + 151 at `P=16`). Fusing the pool into the conv output and starting the next layer's line buffer while the previous layer drains is Priority 4.
  2. A shadow window would hide the 4-pixel wrap stalls (108 Conv1 cycles), at a cost of 25×`IN_C` bytes of FFs.
  3. Conv3 gains nothing from a line buffer (one output position). Reading it directly from RAM, as before, would save about 3.5k FFs.
  4. The class-selection loop still limits Fmax from `P=4` up.

Raw artifacts are on the Vivado host under `~/Hardware-Project-lenet-priority3/benchmark_results/lenet_priority3_lb_k5_71ab27d_xcu250_2L_100mhz/`, including the `post_synth.dcp` checkpoints, and locally under `benchmark_results/lenet_priority3_lb_k5_71ab27d_xcu250_2L_100mhz/` without the checkpoints. Each `P` directory contains the utilization (flat and hierarchical), timing, high-fanout, clock-utilization and vectorless-power reports, the CSV summary, the log and the journal. The transferred source archive SHA-256 is `cb9e0ae9d03489044f9220d86b57472f1ae18d13aeba28bfec211ce40376abfc`; the returned artifact archive (checkpoints excluded) SHA-256 is `50738eb97e0b517b18455679fb60d5379be6f28fb8651c5006520350e53c1707`.

Reproduce with `K_PAR=5 system_verilog/scripts/prepare_sweep.sh 1 2 4 8 16` (`LINE_BUF` defaults to 1). Then, on the Vivado host, run the baseline command with `5 1` appended to the Tcl arguments: `-tclargs xcu250-figd2104-2L-e lenet <P> 10.0 <out> 5 1`. To rerun Priority 2 from this tree, use `LINE_BUF=0` for the sweep and `5 0` for the Tcl.

## Priorities 4 + 5: fused Conv → ReLU → pool, and layer-local lane widths

RTL commit `60612eb6b9d53df0b8110ee0aafa115cf4f5730c` (`optim 4,5`), on top of `b017788` (`optim 3`, the Priority 3 line-buffer RTL). Priorities 4 and 5 were implemented together and benchmarked once, as a single combined step. **The previous version for every comparison is Priority 3** (the section above): same part, Vivado version, clock, `K_PAR=5`, `LINE_BUF=1` and flow.

### Design

- **Fused pooling (Priority 4).** A new `pool_stream` module sits after each of Conv1 and Conv2's `post_proc → ReLU`. Conv groups arrive in `(row, column, channel group)` order. For each group, the even column is held in a register. On even rows, the horizontal max is written to a half-row buffer (`OUT_W/2 × groups` entries). On odd rows, the vertical max is formed with that buffer entry, and the pooled group is written one cycle later. Pooled rows leave in raster order, so the write address is a counter. The separate `S_POOL`/`S_POOL2` passes and the `poolWrapper` instances are removed from `lenet`. The full Conv1/Conv2 maps are never stored.
- **Buffers.** Pool1 writes `p1Buffer`, which Conv2's line buffer reads. Pool2 writes `p2Buffer`, which Conv3 reads. The old ping/pong buffers were both sized for the 28×28 Conv1 map (`784·⌈6/P⌉` P-lane rows each). The new buffers hold only the pooled maps: `196·G1` rows of Conv1's width and `25·G2` rows of Conv2's width. Activation storage falls from 75,264–200,704 bits to 12,608 bits at every P (-83% to -94%).
- **Layer-local widths (Priority 5, option A).** Each layer gets its own lane count, `lanes = ⌈C / ⌈C/P⌉⌉`: the fewest lanes that keep the group count of a `P`-lane layer. Cycles are therefore unchanged by construction, and dead lanes disappear wherever the lane count divides `C`. That covers every layer at `P=16`, and every layer except FC1 at `P=8` and FC2 at `P=4`. MAC arrays, weight/bias ROM rows, `post_proc`, ReLU, pooling and buffers are all built at the layer's width. `convLayer` gains `IN_P` (the producer's row width, read by its line buffer), and `mlp_core` gains `IN_P` (its input-group width). The host interfaces stay `P` lanes wide. Logits are stored per class and presented as `P`-lane groups, so `tb_lenet` and the external ports are unchanged.

| P | Conv1 | Conv2 | Conv3 | FC1 | FC2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | 1 | 1 |
| 2 | 2 | 2 | 2 | 2 | 2 |
| 4 | 3 (was 4) | 4 | 4 | 4 | 4 |
| 8 | 6 (was 8) | 8 | 8 | 8 | 5 (was 8) |
| 16 | 6 (was 16) | 16 | 15 (was 16) | 14 (was 16) | 10 (was 16) |

- **Non-power-of-two lanes.** Widths of 3, 5, 6, 10, 14 and 15 rule out shift/mask addressing. `convLayer` and `mlp_core` now take the output-group index (bias ROM address) and output address from counters. The engine emits groups in order, so no division by `P` is needed. Only `mlp_core`'s scalar input row/lane select still divides (by 14 or 15 at `P=16`), on a 7-bit address.
- **`post_proc` alignment fix.** `out_group_q` was computed combinationally from a pipeline stage that already held the *next* input. It was correct only because every caller held its input for at least two cycles. The counter-based bias address changes the bias one cycle sooner, which exposed this. `out_group_q` is now registered together with `out_group_raw`, with the same latency. The other `post_proc` users see identical values whenever their input was held (`tb_mlp` passes).
- **Scope.** `lenet` now builds only the line-buffer front end (`LINE_BUF=0` stops at elaboration). `convLayer`'s RAM-read path and `poolWrapper` are unchanged for other users. `gen_lenet_golden.py` writes ROMs in the per-layer widths, plus the expected pooled maps (`tb_lenet_pool1.hex`, `tb_lenet_pool2.hex`).

### Functional verification

1. **Default fixture, K_PAR=5.** `prepare_sweep.sh 1 2 4 8 16` passes at every P with the baseline logits `[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]`.
2. **Pooled maps.** `tb_lenet` now also compares the full contents of `p1Buffer` and `p2Buffer` after inference with the Python pooled maps in the RTL layout. This checks the fused pool, the group order and the per-layer packing directly, not only through the logits.
3. **Random fixtures.** Seeds 7, 11 and 23 (random weights that depend on the reduction index, random biases and inputs) pass the pooled-map and logit checks at all of `P = 1, 2, 4, 8, 16`, 15 runs in total.
4. **Other users.** `tb_conv_address_counter` and `tb_mlp` pass. (`tb_conv_layer` has not elaborated since Priority 3 added `convLayer.in_row_addr`; this change does not affect it.)

### Cycles

| P | Result | Cycles | 100 MHz latency (ms) | Priority 3 cycles | Change vs P3 | Speedup vs P3 | Priority 2 cycles | Change vs P2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | PASS | 93,333 | 0.93333 | 102,789 | -9.20% | 1.101x | 235,885 | -60.43% |
| 2 | PASS | 46,822 | 0.46822 | 51,550 | -9.17% | 1.101x | 82,757 | -43.42% |
| 4 | PASS | 25,617 | 0.25617 | 28,569 | -10.33% | 1.115x | 28,913 | -11.40% |
| 8 | PASS | 13,066 | 0.13066 | 14,542 | -10.15% | 1.113x | 15,033 | -13.08% |
| 16 | PASS | 8,797 | 0.08797 | 10,123 | -13.10% | 1.151x | 10,639 | -17.31% |

Stage cycles use the same `tb_lenet.sv` state-trace accounting as earlier sections; every row sums to its total. Pool1 and Pool2 are now 0 because they overlap their convolutions. Each fused convolution costs one extra drain cycle (the pooled-row register).

| P | Conv1 (+pool) | Pool1 | Conv2 (+pool) | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23,775 | 0 | 48,596 | 0 | 10,013 | 10,092 | 852 | 5 | 93,333 |
| 2 | 12,015 | 0 | 24,305 | 0 | 5,013 | 5,052 | 432 | 5 | 46,822 |
| 4 | 8,095 | 0 | 12,208 | 0 | 2,513 | 2,532 | 264 | 5 | 25,617 |
| 8 | 4,175 | 0 | 6,111 | 0 | 1,263 | 1,332 | 180 | 5 | 13,066 |
| 16 | 4,175 | 0 | 3,111 | 0 | 678 | 732 | 96 | 5 | 8,797 |

The Priority 3 stage table above, measured independently, matches this run's Priority 3 reference simulation exactly. The layer-width change adds no cycles: every layer keeps its group count. The whole cycle saving comes from fusing the pools, which removes `Pool1 + Pool2 - 2` cycles.

### Direct post-synthesis results

Same part (`xcu250-figd2104-2L-e`), Vivado 2022.1, 10.000 ns constraint and `benchmark_module_synth.tcl` flow (`-tclargs ... lenet <P> 10.0 <out> 5 1`), with the ROMs regenerated in the per-layer layout under `benchmark_mem_sweeps/lenet/p<P>_k5_lb/`. Points ran sequentially.

| P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 5,191 | 8,375 | 22.5 | 6 | +4.655 | 5.345 | 187.09 | Met | 3.045 | 0.49886 |
| 2 | 6,893 | 9,033 | 27 | 16 | +4.600 | 5.400 | 185.19 | Met | 3.100 | 0.25284 |
| 4 | 10,205 | 10,384 | 35 | 30 | +4.882 | 5.118 | 195.39 | Met | 3.197 | 0.13111 |
| 8 | 16,611 | 12,811 | 48.5 | 60 | +4.067 | 5.933 | 168.55 | Met | 3.396 | 0.07752 |
| 16 | 25,881 | 16,871 | 50 | 102 | -1.944 | 11.944 | 83.72 | Missed | 3.647 | 0.10507 |

All five runs completed with no errors or critical warnings, and each log binds all ten ROM files from `p<P>_k5_lb/`. `Critical path = 10.000 - WNS`; estimated Fmax is `1000 / critical path`. Estimated latency combines that post-synthesis estimate with the measured cycles. It is not a routed or board-measured latency, and power is Vivado's vectorless estimate.

Change against the matching **Priority 3** row:

| P | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | +409 (+8.55%) | +1,109 (+15.26%) | -1.5 (-6.25%) | -1 (-14.29%) | 0.000 | 0.00% | -9.20% | **-9.20%** | 0.000 |
| 2 | +245 (+3.69%) | +1,082 (+13.61%) | -1.5 (-5.26%) | -1 (-5.88%) | 0.000 | 0.00% | -9.17% | **-9.17%** | -0.002 |
| 4 | -266 (-2.54%) | +812 (+8.48%) | -2.5 (-6.67%) | -3 (-9.09%) | 0.000 | 0.00% | -10.33% | **-10.33%** | -0.010 |
| 8 | -1,430 (-7.93%) | +80 (+0.63%) | -5.5 (-10.19%) | -4 (-6.25%) | +3.405 | +57.39% | -10.15% | **-42.91%** | -0.035 |
| 16 | -6,843 (-20.91%) | -1,795 (-9.62%) | -19 (-27.54%) | -26 (-20.31%) | +7.761 | +64.98% | -13.10% | **-47.33%** | -0.138 |

**Where the changes come from** (from this run's hierarchical reports; the Priority 3 hierarchical reports are not on this account, so the P3 side uses the top-level rows and the line-buffer table in the Priority 3 section):

- **Fused pools (Priority 4): cost in FFs/LUTs, saving in BRAM and cycles.** Each `pool_stream` uses 280–484 LUTs and 666–802 FFs, because its half-row buffer and held column map to registers. With the registered `post_proc` `q` (`8 × lanes` FFs per layer), this accounts for the +1.1k FFs and +0.2–0.4k LUTs at `P=1` and `P=2`. At those widths Priority 5 changes no lane counts, so they show the pure Priority 4 cost. In exchange, the two activation buffers shrink from Conv1-map size to pooled-map size, using only 1–2 RAMB18/RAMB36 each (-1.5 BRAM tiles at `P=1, 2`), and 9–13% of the cycles disappear.
- **Layer-local widths (Priority 5): saving everywhere it applies.** From `P=4` up, the narrower layers outweigh the pool cost. At `P=16`, Conv1 falls from a 16×5 to a 6×5 MAC tree (ROM row 80 → 30 bytes), Conv3 from 16 to 15 lanes, FC1 from 16 to 14 and FC2 from 16 to 10. That removes 6,843 LUTs (-21%), 1,795 FFs (-10%; accumulators, `post_proc` stages) and 19 BRAM tiles (-28%; narrower ROMs plus the smaller buffers). At `P=8` (Conv1 8 → 6, FC2 8 → 5) the savings are -1,430 LUTs and -5.5 BRAM tiles, and FFs are flat.
- **DSP (-1 to -26).** DSPs are the `post_proc` requantization multipliers, whose count scales with each layer's lane count. At `P=16` the lanes summed over the five layers fall from 80 to 61, and DSPs from 128 to 102. The -1 at `P=1, 2`, where lane counts are unchanged, cannot be attributed without the Priority 3 hierarchical reports.
- **Timing at `P<=4` is unchanged** (identical WNS). The worst paths, Conv3 ROM → adder tree at `P=1, 2` and class selection at `P=4` with 4 FC2 lanes in both versions, are untouched by this change, so the gain there is purely cycles.

### Timing bottleneck

| P | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share |
|---:|---|---:|---:|---:|
| 1 | Conv3 weight ROM → adder-tree `sum_q` | 18 | 5.190 | 40.6% |
| 2 | Conv3 weight ROM → adder-tree `sum_q` | 18 | 5.245 | 37.5% |
| 4 | `fc2` logits → `best_class` (class selection) | 18 | 4.877 | 73.3% |
| 8 | `fc2` logits → `best_class` (class selection) | 21 | 5.692 | 73.1% |
| 16 | `fc2` mask → `best_logit` (class selection) | 46 | 11.789 | 75.5% |

`P=8` now meets 100 MHz with +4.067 ns of slack, against +0.662 ns in Priority 3. The class-selection loop is still the worst path, but FC2 has 5 lanes instead of 8, and the path falls from 35 to 21 logic levels. At `P=16` the same loop covers 10 lanes instead of 16 (46 levels, against 75). WNS improves from -9.705 to -1.944 ns and estimated Fmax from 50.75 to 83.72 MHz (+65%), but 100 MHz is still missed. Pipelining the class selection remains the fix. The new `pool_stream` and counter logic do not appear on any worst path.

### Capacity for parallel LeNet copies

Same method as the earlier capacity tables. Max copies is the smallest per-resource limit. `Max inferences/s = max copies × estimated Fmax / cycles`, an upper bound with batch 1 per copy and no host, I/O, routing or power limit.

| P | LUT-limited copies | FF-limited copies | BRAM-limited copies | DSP-limited copies | Max copies | Limiting resource | BRAM per copy (% of device) | Estimated Fmax (MHz) | Cycles | Per-copy inferences/s | Max inferences/s at estimated Fmax | Max inferences/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 332 | 412 | 119 | 2,048 | **119** | BRAM | 0.84% | 187.09 | 93,333 | 2,005 | **238,542** | 127,500 |
| 2 | 250 | 382 | 99 | 768 | **99** | BRAM | 1.00% | 185.19 | 46,822 | 3,955 | **391,554** | 211,439 |
| 4 | 169 | 332 | 76 | 409 | **76** | BRAM | 1.30% | 195.39 | 25,617 | 7,627 | **579,676** | 296,678 |
| 8 | 104 | 269 | 55 | 204 | **55** | BRAM | 1.80% | 168.55 | 13,066 | 12,900 | **709,489** | 420,940 |
| 16 | 66 | 204 | 53 | 120 | **53** | BRAM | 1.86% | 83.72 | 8,797 | 9,517 | **504,419** | n/a (misses 100 MHz) |

### Trade-off: Priority 3 → Priorities 4 + 5

| P | Max copies | Per-copy inferences/s | Max inferences/s at estimated Fmax | Single-image latency at estimated Fmax (ms) |
|---:|---:|---:|---:|---:|
| 1 | 112 → 119 (+6.2%) | 1,820 → 2,005 (1.10x) | 203,856 → 238,542 (**1.17x**) | 0.54941 → 0.49886 |
| 2 | 94 → 99 (+5.3%) | 3,592 → 3,955 (1.10x) | 337,680 → 391,554 (**1.16x**) | 0.27837 → 0.25284 |
| 4 | 71 → 76 (+7.0%) | 6,839 → 7,627 (1.12x) | 485,583 → 579,676 (**1.19x**) | 0.14622 → 0.13111 |
| 8 | 49 → 55 (+12.2%) | 7,364 → 12,900 (1.75x) | 360,843 → 709,489 (**1.97x**) | 0.13579 → 0.07752 |
| 16 | 38 → 53 (+39.5%) | 5,013 → 9,517 (1.90x) | 190,501 → 504,419 (**2.65x**) | 0.19947 → 0.10507 |

BRAM still limits replication at every P, but each copy uses less of it, so more copies fit (+5% to +40%), and each copy is also faster. The two effects multiply into 1.16–2.65x whole-device throughput.

### Priorities 4 + 5 conclusions

- **Cycles.** Fusing the pools removes the whole Pool1 + Pool2 pass: -9.2% to -13.1% cycles against Priority 3 (`P=16`: 10,123 → 8,797). The layer-local widths add no cycles.
- **Latency.** At `P<=4` timing is unchanged, so latency falls by exactly the cycle saving (9–10%). At `P=8` and `P=16`, FC2's narrower class-selection loop also raises estimated Fmax by 57–65%, so latency falls 43–47%.
- **Best points.** `P=8` is now the best point on both metrics. It has the lowest single-image latency (0.07752 ms, against Priority 3's best of 0.13579 ms, also at `P=8`) with a comfortable +4.067 ns margin instead of +0.662 ns. It also has the highest chip-filled throughput (709,489 inferences/s, 1.46x Priority 3's best of 485,583 at `P=4`). `P=16` has fewer cycles but is still held back by class selection at 83.7 MHz.
- **Cost.** BRAM falls 5–28% and DSPs 6–20% at every P. LUTs fall from `P=4` up (-21% at `P=16`). Only at `P=1, 2`, where no lanes can be trimmed, do the pool units cost +4–9% LUTs and +14–15% FFs. Neither resource limits replication there.
- **Next bottlenecks.** (1) Pipelining the class-selection loop would let `P=16` reach 100 MHz or better. (2) BRAM still limits replication. The conv weight ROMs, especially Conv3 (22 RAMB36 at `P=16`), are now the largest consumers. (3) Conv2 is the largest stage at `P<=8` and Conv1 at `P=16`. Overlapping Conv1/pool1 with Conv2 (stage 3 of the Priority 4 plan) is the next cycle target. Priority 3's suggestion to read Conv3 straight from RAM (about -3.5k FFs) still applies.

**Provenance.** Fresh direct runs of the complete `lenet` top. The synthesized sources match commit `60612eb` (`git diff 60612eb` shows no RTL, generator or testbench changes). The transferred source archive SHA-256 is `3c9254f1e18b72997d507580fdc0a4db133821183df6d99e3c3ea54020876e15`, and the returned artifact archive SHA-256 is `90e7868c4608ae677057888dd763c1fd357989fe89772fae80ec7bdc52607e74`. Raw artifacts are on the Vivado host under `~/Hardware-Project-lenet-priority45/benchmark_results/lenet_priority45_k5_xcu250_2L_100mhz/` and locally under `benchmark_results/lenet_priority45_k5_xcu250_2L_100mhz/`. Each `P` directory holds the checkpoint, flat and hierarchical utilization, timing, high-fanout, clock-utilization and vectorless-power reports, the CSV summary, the log and the journal. `P=32` was not run.

Reproduce with `K_PAR=5 system_verilog/scripts/prepare_sweep.sh 1 2 4 8 16`. Then, on the Vivado host, run `benchmark_module_synth.tcl` with `-tclargs xcu250-figd2104-2L-e lenet <P> 10.0 <out> 5 1`.

## Pipeline: overlap Conv1 and Conv2

### Strategy and reason

The earlier top finished all of Conv1/Pool1 before starting Conv2. The two
convolution engines are physically separate, so this made one sit idle while
the other worked. [DNNBuilder (ICCAD 2018)](https://d3ccyth396mz21.cloudfront.net/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas)
uses a fine-grained layer pipeline; [AoCStream (FPGA 2023)](https://arxiv.org/abs/2212.11438)
uses dedicated, pipelined layer blocks and line buffers. We adapt those ideas
to this RTL in two ways:

1. **Within one image:** Conv1 and Conv2 start together. Pool1 produces rows
   in raster order. Its RAM has a separate write port and Conv2 read port.
   Conv2's line-buffer prefetcher issues row `r` only when the exclusive
   committed-row count is greater than `r`. This makes an unwritten row
   unavailable even if the RAM output happens to contain an old image.
2. **Across two images:** input, Pool1, and Pool2 maps each have two banks.
   The host writes image B into the free input bank while image A runs.
   Once A's Conv1/Pool1 drains, Conv1 starts B. Conv2 can still be processing
   A; its read bank stays A while Pool1 writes B's bank. After A's Conv2/Pool2
   drains, Conv2 starts B while the Conv3→FC tail handles A. The tail handles
   B after A and returns results in input order. A separate bank prevents B
   overwriting any map still needed by A.

The host protocol for this two-image experiment is: load A, pulse `start`;
load B while `busy`, pulse `start` again; read A on the first `done` pulse and
B on the second. The top accepts at most one queued second image. It is not
a general unbounded stream. This version still stores full pooled maps;
AoCStream's smaller line-buffer-only interlayer storage and DNNBuilder's
column cache are not implemented here. Extra banks and read/write ports may
increase BRAM, which the next synthesis step must measure.

### Correctness checks and cycles

`bash system_verilog/scripts/run_lenet_pipeline.sh 8 5` makes two distinct images and
one shared set of random weights. The RTL bench puts both images in flight,
checks every row of both images' Pool1 and Pool2 banks and every final logit
against separate Python goldens, and checks actual cross-image stage overlap.
A second Python script parses the RTL log and repeats the logit and counter
checks. There is no DUT reset between the two images.

| P, K_PAR=5 | Previous single-image latency | New first-image latency | Saved | A→B completion spacing | B Conv1 during A Conv2 | Result |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 25,617 | 20,202 | 5,415 (21.1%) | 12,208 | 6,790 cycles | both PASS |
| 8 | 13,066 | 10,322 | 2,744 (21.0%) | 6,111 | 3,364 cycles | both PASS |
| 16 | 8,797 | 6,053 | 2,744 (31.2%) | 4,175 | 364 cycles | both PASS |

First-image latency is counted from its `start` deassertion to first `done`.
Completion spacing is the cycles between the two `done` pulses in this
two-image run; it is an observed two-image spacing, not a proven steady-state
initiation interval for an arbitrarily long stream. These are Icarus Verilog
simulation cycles. No synthesis, place-and-route, board throughput, or new
clock frequency is implied.

The trained-weight custom-image command also accepts two paths:
`bash system_verilog/scripts/run_lenet_image.sh image-A.png image-B.png`. At `P=8`,
the first two MNIST test images (labels 7 and 2) produced the correct RTL
predictions and matched an independent Python integer model for every logit.
The second result appeared 16,433 cycles after A's start. Two serial runs of
the current one-image path need 20,644 compute cycles; two old-design serial
runs need 26,132. The serial references omit host loading; B's load is included
in the measured 16,433-cycle interval because it overlaps A's inference.
Only two images can be in flight with the current two-bank, one-queued-start
controller.

### Per-layer reduction-factor experiment

The `P=8` pipeline was swept with independently parameterized convolution
reduction widths. All five points below pass two-image pooled-map and logit
checks against separate Python goldens. This follows the per-layer resource
balancing motivation of [DNNBuilder](https://d3ccyth396mz21.cloudfront.net/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas)
and [FINN-R](https://arxiv.org/abs/1809.04570), but the numbers are this
project's Icarus Verilog results.

| C1/C2/C3 K_PAR | First latency | Completion spacing | Both complete from A start | Nominal conv product lanes |
|---|---:|---:|---:|---:|
| 5/5/5 | 10,322 | 6,111 | 16,433 | 110 |
| 5/8/5 | 8,322 | 4,175 | 12,497 | 134 |
| 5/10/5 | 7,322 | 4,175 | 11,497 | 150 |
| 8/8/8 | 7,872 | 4,175 | 12,047 | 176 |
| 10/10/10 | 6,722 | 4,175 | 10,897 | 220 |

Nominal product lanes are instantiated parallel INT8 products across the three
convolution modules, not mapped DSP counts. The balanced 5/8/5 point cuts
completion spacing to the Conv1 limit of 4,175 cycles without widening C1 or
C3. The 5/10/5 point buys lower first-image latency only. The resource cost
and Fmax of 5/5/5, 5/10/5, and 10/10/10 have not been synthesized. The next
section reports direct full-top synthesis for 5/8/5 and 8/8/8. Reproduce
5/8/5 with `bash system_verilog/scripts/run_lenet_pipeline.sh 8 5 5 8 5`.

### Full-top `P=8` comparison (2026-10-29)

Fresh, sequential Vivado 2022.1 synthesis of the complete `lenet` top on
`xcu250-figd2104-2L-e`, constrained to 10.000 ns. Both points use the same
RTL snapshot, line buffers, pipeline controller, tool settings, and deterministic
offline weights and input. Only the per-layer convolution reduction factors
and their matching packed ROM images differ. Both passed the self-checking
one-image golden-logit test and the two-image random-input Python/RTL test;
each two-image test checked both sets of logits and observed 4,175 cycles
between completions. No critical warnings or errors occurred. The ordinary
synthesis warnings include unsupported 3D arrays implemented in registers
and removed unused registers; their resource cost is included in the reports.

| C1/C2/C3 `K_PAR` | First image (cycles) | A→B completion spacing (cycles) | LUTs | FFs | BRAM tiles | DSPs | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | Vectorless dynamic power (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5/8/5 | 8,322 | 4,175 | 18,654 | 12,888 | 54.5 | 60 | +3.380 | 6.620 | 151.06 | 0.488 |
| **8/8/8** | **7,872** | **4,175** | 20,870 | 12,929 | **51.5** | 60 | +3.380 | 6.620 | 151.06 | 0.529 |

Both meet the 100 MHz *post-synthesis* constraint. First-image latency at
100 MHz is 83.22 µs for 5/8/5 and 78.72 µs for 8/8/8; at estimated Fmax it
is 55.09 and 52.11 µs respectively. At 100 MHz, each copy completes two
images 41.75 µs apart. The two-image test establishes that spacing for one
pair; it is not a sustained many-image throughput measurement.

The stage trace below gives exclusive time in the controller for the first
image. Conv2 starts while Conv1 is running, so its row reports only the
residual time after Conv1 ends. The pool units run with their convolutions.
The four remaining controller/start cycles are listed separately; the older
serial controller had five.

| Stage | 5/8/5 cycles | 8/8/8 cycles |
|---|---:|---:|
| Conv1 + Pool1, concurrent with early Conv2 | 4,175 | 4,175 |
| Pool1 standalone | 0 | 0 |
| Conv2 residual after Conv1 | 1,368 | 1,368 |
| Pool2 standalone | 0 | 0 |
| Conv3 | 1,263 | 813 |
| FC1 | 1,332 | 1,332 |
| FC2 | 180 | 180 |
| Control | 4 | 4 |
| **Total** | **8,322** | **7,872** |

#### Capacity for parallel LeNet copies

The resource limits are `floor(device capacity / one-copy usage)`, using
1,728,000 LUTs, 3,456,000 FFs, 2,688 BRAM tiles, and 12,288 DSPs from the
utilization report. Max copies is the smallest of those four limits. The
inferences/s columns multiply that copy bound by clock frequency divided by
the **observed two-image completion spacing** of 4,175 cycles. They are
resource-only arithmetic bounds, not measured sustained throughput.

| C1/C2/C3 `K_PAR` | LUT-limited copies | FF-limited copies | BRAM-limited copies | DSP-limited copies | Max copies | Limiting resource | Per-copy inf/s at estimated Fmax | Max inf/s at estimated Fmax | Max inf/s at 100 MHz |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 5/8/5 | 92 | 268 | 49 | 204 | **49** | BRAM | 36,181 | **1,772,889** | 1,173,653 |
| **8/8/8** | 82 | 267 | 52 | 204 | **52** | BRAM | 36,181 | **1,881,434** | **1,245,509** |

#### Selection and limitations

**Selection: 8/8/8 for the chip-throughput objective.** It uses 2,216 more
LUTs (+11.9%) and 0.041 W more estimated dynamic power per copy, but saves
3 BRAM tiles (-5.5%) and 450 first-image cycles (-5.4%), with identical
measured two-image spacing and post-synthesis timing. Wider Conv3 weight
packing is responsible for most of the BRAM reduction: its weight ROM changes
from 18 RAMB36 tiles to 14 RAMB36 plus one RAMB18 tile. The per-copy total
power estimates are 3.442 and 3.483 W, respectively, but both include the
same 2.954 W device-static term; the report marks its confidence *Low*.

The capacity table gives 6.1% more resource-bound throughput for 8/8/8 at
either clock frequency. It does not represent a multi-copy synthesis, routed
timing result, sustained stream measurement, or board throughput. Routing and
memory placement may reduce the number of usable copies and the clock. The
older pre-pipeline `P=8` benchmark row above uses different RTL and is not a
matched synthesis baseline for this comparison.

#### Provenance and reproduction

Source-state Git HEAD:
`2905ef04f6384adb8a6ca0766bc8d5a59092ce48` with the working-tree
changes recorded in `git_status_at_launch.txt`. Exact transferred source
archive SHA-256:
`806e9422b9133cca378073b68f932fcf64fc8fb482d15f499568c28006114dfd`.
Returned artifact archive SHA-256:
`3d3a2f61692e61df2c476a52a45af331e5e1a31e43dd058a1600fe7c77c7d026`.
Raw reports, checkpoints, logs, simulation traces, ROM hashes, and manifests
are under `benchmark_results/lenet_pipeline_compare_p8_20261029/`.
Generate and simulate both points with:

```bash
K_PAR=5 C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=5 system_verilog/scripts/prepare_sweep.sh 8
K_PAR=8 C1_K_PAR=8 C2_K_PAR=8 C3_K_PAR=8 system_verilog/scripts/prepare_sweep.sh 8
```

On the Vivado host,
run `benchmark_module_synth.tcl` with
`-tclargs xcu250-figd2104-2L-e lenet 8 10.0 <out> 5 1 5 8 5` or
`... <out> 8 1 8 8 8`, using the matching ROM snapshot directories
`benchmark_mem_sweeps/lenet/p8_k5_8_5_lb/` and `p8_k8_lb/`.

## Conv2 output-channel group tiling

`C2_GROUP_PAR` allows simultaneous `P`-lane output-channel groups of Conv2.
The implementation shares Conv2's activation line buffer and window among
independent MAC engines. Each engine has its own weight read; completed groups
are held briefly and emitted in `(position, group)` order to the existing
requantization, ReLU, pool, and banked interlayer buffers. The parameter is
active when all Conv2 groups fit; otherwise the original serial engine is
used. This is channel tiling, not a register-only pipeline and not spatial
tiling. At `P=6`, Conv2 has three groups and `C2_GROUP_PAR=3` uses three
engines. At `P=8`, it has two groups and the same setting uses two engines.

All rows below use separate random image fixtures and one set of random,
reduction-dependent weights. The self-checking RTL test compares both Pool1
and Pool2 maps and both output vectors with Python goldens; the Python
validator independently checks every logit. The `P=6` serial Conv2 is slow
enough that Conv1 and Conv2 do not overlap within its second image, so that
one run disables only the *second-image Conv1/Conv2 overlap* assertion. The
cross-image overlap assertion and all correctness checks still run.

| P | Conv K_PAR | Conv2 group engines | First image (cycles) | A→B completion spacing (cycles) | Both results from A start (cycles) | Correctness |
|---:|---|---:|---:|---:|---:|---|
| 6 | 5/5/5 | 1 | 14,107 | 9,111 | 23,218 | Both images PASS |
| 6 | 5/5/5 | 3 | 8,110 | 4,175 | 12,285 | Both images PASS |
| 8 | 8/8/8 | 1 | 7,872 | 4,175 | 12,047 | Both images PASS |
| 8 | 8/8/8 | 2 (`C2_GROUP_PAR=3`) | 6,630 | 4,175 | 10,805 | Both images PASS |

At `P=8`, tiling saves 1,242 first-image cycles (15.8%) and 1,242 cycles
for the two-image batch (10.3%), but **does not reduce completion spacing**.
Conv1/Pool1 still takes 4,175 cycles and sets the observed two-image rate.
At `P=6`, three groups show the mechanism: first-image latency falls 42.5%
and completion spacing falls 54.2%; neither is a threefold end-to-end gain.
Sustained many-image throughput remains unmeasured.

Reproduce the simulation rows with:

```bash
bash system_verilog/scripts/run_lenet_pipeline.sh 6 5 5 5 5 1 0
bash system_verilog/scripts/run_lenet_pipeline.sh 6 5 5 5 5 3
bash system_verilog/scripts/run_lenet_pipeline.sh 8 8 8 8 8 1
bash system_verilog/scripts/run_lenet_pipeline.sh 8 8 8 8 8 3
```

### Full-top synthesis and capacity (2026-10-29)

Fresh, sequential Vivado 2022.1 synthesis of the complete `lenet` top on
`xcu250-figd2104-2L-e`, constrained to 10.000 ns. Both runs use one exact
RTL and ROM snapshot; only `C2_GROUP_PAR` changes. Both pass the deterministic
one-image golden test and the random two-image pooled-map/logit tests. The
untiled baseline reproduces the previous `8/8/8` synthesis counts exactly.
No synthesis errors or critical warnings appear in either log.

| `P=8`, K_PAR 8/8/8 | First image (cycles) | A→B spacing (cycles) | LUTs | FFs | BRAM tiles | DSPs | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | Vectorless dynamic power (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conv2 groups serial (`C2_GROUP_PAR=1`) | 7,872 | 4,175 | 20,870 | 12,929 | 51.5 | 60 | +3.380 | 6.620 | 151.06 | 0.529 |
| Conv2 groups parallel (`C2_GROUP_PAR=3`, 2 active) | **6,630** | 4,175 | 26,385 | 14,285 | 59 | 60 | +3.802 | 6.198 | **161.34** | 0.634 |

The first-image controller trace assigns concurrent Conv2 work to the
Conv1/Pool1 interval and counts only the Conv2 work left afterward:

| Exclusive first-image stage | Serial groups (cycles) | Parallel groups (cycles) |
|---|---:|---:|
| Conv1 + Pool1, concurrent with early Conv2 | 4,175 | 4,175 |
| Pool1 standalone | 0 | 0 |
| Conv2 residual after Conv1 | 1,368 | 126 |
| Pool2 standalone | 0 | 0 |
| Conv3 | 813 | 813 |
| FC1 | 1,332 | 1,332 |
| FC2 | 180 | 180 |
| Control | 4 | 4 |
| **Total** | **7,872** | **6,630** |

The tiled candidate saves 1,242 first-image cycles but adds 5,515 LUTs
(26.4%), 1,356 FFs (10.5%), and 7.5 BRAM tiles (14.6%). DSP use is
unchanged. The measured post-synthesis timing improvement is 0.422 ns WNS;
vectorless dynamic power is 0.105 W higher per copy. These are unrouted
timing and estimated power figures.

The table below uses device capacities of 1,728,000 LUTs, 3,456,000 FFs,
2,688 BRAM tiles, and 12,288 DSPs. Each resource limit is the floor of
capacity divided by one-copy use, and max copies is the minimum. Rate bounds
multiply max copies by clock frequency / **observed two-image spacing**. They
are arithmetic estimates, not measured many-copy or sustained throughput.

| Conv2 group engines | LUT-limited copies | FF-limited copies | BRAM-limited copies | DSP-limited copies | Max copies | Limiting resource | Per-copy inf/s at estimated Fmax | Max inf/s at estimated Fmax | Max inf/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **1** | 82 | 267 | 52 | 204 | **52** | BRAM | 36,181 | **1,881,434** | **1,245,509** |
| 2 (`C2_GROUP_PAR=3`) | 65 | 241 | 45 | 204 | **45** | BRAM | 38,645 | 1,739,020 | 1,077,844 |

**Decision: retain the untiled `8/8/8` design for the chip-throughput goal.**
The tiled design's estimated Fmax rises 6.8%, but its BRAM copy bound falls
13.5%; the resulting estimated chip-wide rate is 7.6% lower at each design's
own Fmax and 13.5% lower at 100 MHz. Group tiling remains an option when
first-image latency matters more than the number of copies. More useful for
throughput would be spatial work on the 4,175-cycle Conv1/Pool1 stage, with
the extra window/read bandwidth and ordered output merging measured explicitly.

Raw `summary.csv`, utilization, timing, vectorless power, hierarchy reports,
checkpoints, and logs for both runs are retained in
`benchmark_results/lenet_group_tiling_p8_20261029/`. The transferred source
archive has SHA-256
`48026844f788b1bc31a0bb9f1bb951ae0b6fe8f78b22c6b37675111173f86c1f`.
The launch Git HEAD was `7e3443e686e3dfe619979cdaaa8705444d5fc208`
with the working-tree RTL changes captured in that archive. Reproduce the
two full-top runs with `benchmark_module_synth.tcl` arguments:

```text
xcu250-figd2104-2L-e lenet 8 10.0 <out> 8 1 8 8 8 1
xcu250-figd2104-2L-e lenet 8 10.0 <out> 8 1 8 8 8 3
```

Both use `benchmark_mem_sweeps/lenet/p8_k8_lb/`. Routing, real multicopy
placement, sustained many-image traffic, and board power were not measured.

## Flip-flop activation storage experiment

The six writable input, Pool1, and Pool2 banks can be selected as register
arrays with `FF_ACTIVATION_RAM=1`. The default `0` keeps their block RAM
mapping. This changes storage implementation only: both settings retain the
same synchronous read and write behavior, Conv2 group tiling, weights,
controller, and 10 ns synthesis constraint. The goal is to spend some of the
abundant FF capacity to reduce BRAM use. Register-backed arrays also need
read-selection and write-enable logic, so LUT count and timing must be
measured. AMD's [`RAM_STYLE` reference](https://docs.amd.com/r/2024.1-English/ug912-vivado-properties/RAM_STYLE)
documents the `registers` setting for inferred RAM.

The random two-image RTL/Python regression passes with `P=8`, K_PAR
`8/8/8`, `C2_GROUP_PAR=3`, and `FF_ACTIVATION_RAM=1`: first-image latency
6,630 cycles, completion spacing 4,175 cycles, and both pooled maps and
logit vectors match their separate goldens. This experiment is compared
against a fresh `FF_ACTIVATION_RAM=0` synthesis from the same source archive;
the earlier serial-versus-tiled synthesis tables above are retained intact.

### Matched full-top synthesis (2026-10-29)

Fresh, sequential Vivado 2022.1 synthesis of the complete top on
`xcu250-figd2104-2L-e` with a 10.000 ns constraint. Both runs use the
same RTL source archive, ROM files, `P=8`, `K_PAR=8/8/8`, and
`C2_GROUP_PAR=3` (two active channel-group engines). Only
`FF_ACTIVATION_RAM` changes. Each setting passes the random two-image
Python/RTL pooled-map and logit checks at 6,630-cycle first latency and
4,175-cycle completion spacing; the register-backed setting also passes the
deterministic one-image test. No errors or critical warnings appear in the
Vivado logs. The register-backed run has expected `Synth 8-4767` warnings
confirming that the specified banks are mapped to registers.

| Activation banks | First image (cycles) | A→B spacing (cycles) | LUTs | FFs | BRAM tiles | DSPs | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | Vectorless dynamic power (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Block RAM (`FF_ACTIVATION_RAM=0`) | 6,630 | 4,175 | 26,385 | 14,285 | 59 | 60 | +3.802 | 6.198 | 161.34 | 0.634 |
| Registers (`FF_ACTIVATION_RAM=1`) | 6,630 | 4,175 | 37,024 | 52,812 | **53** | 60 | +4.067 | 5.933 | **168.55** | 0.738 |

Register storage saves six BRAM tiles while adding 38,527 FFs and 10,639
LUTs. The FFs hold the six activation banks; the extra LUTs implement read
selection and writes. Dynamic power rises 0.104 W per copy in the vectorless
estimate. The post-synthesis critical path improves by 0.265 ns, but this is
not a routed timing result.

| Activation banks | LUT-limited copies | FF-limited copies | BRAM-limited copies | DSP-limited copies | Max copies | Limiting resource | Per-copy inf/s at estimated Fmax | Max inf/s at estimated Fmax | Max inf/s at 100 MHz |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Block RAM | 65 | 241 | 45 | 204 | **45** | BRAM | 38,645 | 1,739,020 | 1,077,844 |
| Registers | 46 | 65 | 50 | 204 | **46** | LUT | 40,371 | **1,857,065** | **1,101,796** |

The capacity arithmetic uses the same device totals and observed two-image
spacing as the previous table; it does not measure a sustained many-image or
multicopy implementation. The FF-backed design improves the tiled candidate's
resource-bound rate by 6.8% at estimated Fmax. Compared with the **untiled**
`8/8/8` design retained above, it is still 1.3% lower at each design's
estimated Fmax and 11.5% lower at the fixed 100 MHz constraint. Thus the
untiled `8/8/8` remains the selected chip-throughput configuration, while
register-backed tiled Conv2 offers the shorter first-image latency.

Raw reports, checkpoints, logs, and both two-image transcripts are retained
in `benchmark_results/lenet_ff_activation_p8_20261029/`. Source archive
SHA-256:
`2693460ffb71bfeac87f2240b48ae7c433fae4317412577b9b7c72b8ea767d`.
The launch Git HEAD was `7e3443e686e3dfe619979cdaaa8705444d5fc208`;
the archive captures the working-tree RTL and memory snapshot used for both
runs.
Report archive SHA-256:
`edcbc6e248ea4c77ba4250bfa91f651eb451b1c73005ce7f1b41b37cbeccef40`.
Reproduce the matched synthesis with these Tcl arguments and the common
`benchmark_mem_sweeps/lenet/p8_k8_lb/` ROM snapshot:

```text
xcu250-figd2104-2L-e lenet 8 10.0 <out> 8 1 8 8 8 3 0
xcu250-figd2104-2L-e lenet 8 10.0 <out> 8 1 8 8 8 3 1
```

Reproduce the two-image checks with:

```bash
bash system_verilog/scripts/run_lenet_pipeline.sh 8 8 8 8 8 3 1 0
bash system_verilog/scripts/run_lenet_pipeline.sh 8 8 8 8 8 3 1 1
```

## Continuous-stream and memory-packing follow-up

The subsequent implementation, controlled full-top comparisons, sustained-stream
validation, resource-based replica bounds, and paper-backed design decisions are
recorded in [docs/models/lenet.md](../models/lenet.md). Historical
two-image completion spacing above remains distinct from sustained throughput.
