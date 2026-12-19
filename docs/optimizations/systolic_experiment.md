# Rejected experiment: systolic arrays for whole-chip LeNet throughput

Date: 2026-10-30. **Primary objective: maximize images/second by filling the XCU250
with resource-feasible LeNet replicas, using each design's own estimated Fmax.**
Rank designs by copies × Fmax / sustained completion interval. First-image
latency is a separate metric.
The earlier MLP and audio kernel experiments are retained below as supporting
experiments; their speedups are not LeNet whole-chip speedups.

**Decision: rejected; experimental code reverted.** The tested 4×16 systolic
Conv2 lowered projected whole-chip throughput by **9.37%**, from **3,955,408**
to **3,584,604 images/s**, at each design's post-synthesis estimated Fmax.
The active RTL uses the original vector Conv2. The experiment's RTL, testbenches,
repackers, benchmark scripts and supporting MLP parallelism changes were removed
from the active tree; pre-existing comments and convolution parallelism were preserved.
This rejects this measured implementation, not every possible systolic architecture.

All measurements, research readings and synthesis evidence below are retained.
Code parameters and commands in the historical sections describe the archived
experiment, not features available in the reverted checkout. The exact synthesis
snapshot, including trained ROMs, is in
`benchmark_results/lenet_systolic_20261030/source.tar.gz`.
The removed experimental code and runners are additionally preserved in
`benchmark_results/lenet_systolic_20261030/reverted_experiment_tools.tar.gz`,
with a per-file SHA-256 manifest alongside it. These local benchmark archives and
raw logs are git-ignored; this report preserves the findings.

After rollback, the original packed-FC test passed (33 cycles at P=4), and the
restored trained LeNet image runner matched both images' logits against the integer
reference: **9,148 first-image cycles and 4,176 completion-spacing cycles**.
The rollback smoke-test log is `out/lenet_systolic_reverted/simulation.log`.

## Integrated LeNet before/after: fresh simulation and synthesis

The experimental 4×16 systolic backend was integrated as `C2_SYSTOLIC=1`
in the archived `lenet`. Conv2 gained a four-bank input buffer, staggered mesh
operand feeds, and a collector that emits the existing eight-lane output groups.
Its 16-channel weight rows were repacked from the same trained values. Other layers,
quantization and three-slot scheduling were unchanged. That optional backend and
its selector have now been removed, restoring the original vector implementation.

Both configurations passed the same 12 trained-model image checks against the
independent integer reference. All 19,200 raw Conv2 values also match bit-for-bit.

| Metric | Before: vector Conv2 | After: 4×16 systolic Conv2 |
|---|---:|---:|
| First-image latency | 9,148 cycles | 12,238 cycles |
| Sustained completion interval, all 11 gaps | 4,176 cycles | 4,655 cycles |
| Change in sustained interval | Reference | **11.47% more cycles** |
| Per-copy throughput at an equal clock | Reference | **10.29% lower** |
| LUTs | 17,518 | 17,336 |
| FFs | 14,301 | 15,094 |
| BRAM tiles | 18.5 | 20.5 |
| DSPs | 0 | 0 |
| WNS at 10 ns | +4.067 ns | +4.067 ns |
| Critical period, 10 − WNS | 5.933 ns | 5.933 ns |
| Estimated Fmax | 168.55 MHz | 168.55 MHz |
| Resource-feasible copies / limit | 98 / LUT | 99 / LUT |
| Per-copy images/s at estimated Fmax | 40,361 | 36,208 |
| Projected chip images/s at estimated Fmax | **3,955,408** | **3,584,604** |
| Change in projected chip throughput | Reference | **9.37% lower** |

**Rejected: this implementation worsened cycles and projected chip throughput.** Its
input preload, synchronous operand reads and grouped output collection add costs
omitted from the earlier 4,225-cycle isolated-stage estimate. The 182-LUT saving
allows only one extra copy and cannot compensate for the measured 4,655-cycle interval.
Both designs retain the same critical path from FC2's raw-output register to the
class-selection register enable, so the estimated Fmax is unchanged.

Both were synthesized **fresh**, sequentially, with Vivado 2022.1 on
`xcu250-figd2104-2L-e`, a 10 ns constraint, and the same source snapshot and trained
weight values. Only `C2_SYSTOLIC` changes from 0 to 1; the extra systolic ROM is an
exact repacking. Both runs finished with zero errors and zero critical warnings.
The fresh baseline is 17,518 LUTs/98 copies; the older 18,436-LUT/93-copy reference
in the historical calculations below is not used to claim this comparison's delta.
Projected chip rates use each run's single-copy post-synthesis estimated Fmax and
all ten resource-capacity checks. They are not routed multicopy board measurements.

First-image critical-path accounting from the RTL stage trace:

| Contribution | Vector cycles | Systolic cycles |
|---|---:|---:|
| Conv1 + Pool1 prefix | 4,175 | 4,175 |
| Conv2 + Pool2 remaining after that prefix | 1,368 | 4,458 |
| Control to Conv3 | 2 | 2 |
| Conv3 including postprocessing | 2,089 | 2,089 |
| FC1 including handoff | 1,333 | 1,333 |
| FC2 including result capture | 181 | 181 |
| **Total** | **9,148** | **12,238** |

Conv1/Conv2 and pooling overlap, so their full busy durations cannot be added as
independent sequential stages. The table counts the non-overlapping latency
contributions; every entry derives from recorded stage events and the sum matches
the measured first-image latency. The complete steady-state gaps are independently
measured across all 12 images.

Fresh artifacts: `benchmark_results/lenet_systolic_20261030/`,
including source and ROM hashes, both simulation transcripts, raw Conv2 dumps,
reference checks, and full-top synthesis reports/checkpoints under `synthesis/`.
The machine-readable comparison (`benchmark_results/lenet_systolic_20261030/comparison.json`)
contains every resource limit and both Fmax-derived chip rates.
The archived `python/benchmark_lenet_systolic.py` reproduces the matched simulations.
The archived `python/report_lenet_systolic.py` recalculates the comparison from the
completed reports. The uploaded source archive SHA-256 is
`89b379dc9a712d873f1b14d3603c50541d9fb8ab912144a5f8a049e7fe2019d4`.

Diagnostic review: ordinary warnings include unused/trimmed signals, constant bias
ROM elimination, and inferred register storage for line-buffer/window arrays and
the systolic neighbor pipeline arrays. Those mesh arrays are intended registers.
The all-RTL read also reports forward declarations in the unused AudioCNN module.
No missing/open-failed ROM diagnostics or synthesis errors were found. The candidate
has a vectorless-power reset-activity warning; no power improvement is claimed.

The measured candidate has been rejected and reverted. The vector Conv2 configuration
is retained because it gives higher whole-chip throughput in this matched comparison.

## Historical retained-reference calculations (before the fresh comparison)

The reference is the **trained** P=8, C1/C2/C3 factors 5/8/3, three-slot LeNet,
documented in [docs/models/lenet.md](../models/lenet.md). These are
recalculated retained results, not a new synthesis of this working tree:

- Full-top synthesis (`benchmark_results/audio_stream_trained/lenet_synth/summary.csv`):
  XCU250 `xcu250-figd2104-2L-e`, Vivado 2022.1, 10 ns constraint.
- Resource report (`benchmark_results/audio_stream_trained/lenet_synth/utilization.rpt`)
  supplies both usage and device capacities, including carry and mux resources.
- Trained RTL stream (`benchmark_results/audio_stream_trained/local/lenet_images/simulation.log`):
  all 11 completion gaps between 12 images are **4,176 cycles**.
- First-image latency is **9,148 cycles**. It is not the sustained image interval.

```text
copies = min_r floor(available_resource[r] / per_copy_resource[r])
projected_chip_images_per_second = copies * estimated_Fmax_Hz / sustained_interval_cycles
```

Zero consumption imposes no bound. The calculation assumes one shared chip-level
interface/clock infrastructure, rather than replicating every top-level I/O pad.

| Resource | Per LeNet | XCU250 capacity | Copy limit |
|---|---:|---:|---:|
| LUT | 18,436 | 1,728,000 | **93** |
| FF | 13,581 | 3,456,000 | 254 |
| BRAM tiles | 18.5 | 2,688 | 145 |
| CARRY8 | 1,745 | 216,000 | 123 |
| LUT usable as memory | 2,686 | 791,040 | 294 |
| F7 mux | 599 | 864,000 | 1,442 |
| F8 mux | 192 | 432,000 | 2,250 |
| DSP / F9 / URAM | 0 / 0 / 0 | 12,288 / 216,000 / 1,280 | No limit from these resources |

The retained WNS is +4.067 ns: critical period `10−4.067 = 5.933 ns`, estimated
single-copy Fmax `1000/5.933 = 168.5488 MHz`. At that clock the **93-copy bound is
3,753,601 images/s**, the primary reference for this analysis.
It consumes 1,714,548 LUTs and
1,720.5 BRAM tiles, leaving only 13,452 LUTs for infrastructure under the zero-reserve
arithmetic. Merely reducing BRAM does not raise the current copy count.

At a fixed 100 MHz the corresponding bound is 2,227,011 images/s, retained only
as a secondary common-clock comparison. The primary calculation assumes the
single-copy estimated Fmax is maintained across the replicated design. Dedicating
the device to LeNet removes competition from other models; placement, routing and
shared distribution still determine the replicated design's achievable clock.
Neither figure is a placed/routed 93-copy result or a board measurement.

### Area targets at unchanged clock and sustained interval

These are **requirements for hypothetical designs**, not predicted synthesis results.
This sensitivity table assumes the candidate retains the reference 168.5488 MHz
and II=4,176. Actual candidate rankings must use their own measured timing estimate.

| Target copies | Maximum LUTs / copy | LUT reduction needed | Chip images/s at reference Fmax, II=4,176 | Other requirement |
|---:|---:|---:|---:|---|
| 94 | 18,382 | 54 / 0.29% | 3,793,962 | Other current resource limits allow it |
| 100 | 17,280 | 1,156 / 6.27% | 4,036,130 | Other current resource limits allow it |
| 110 | 15,709 | 2,727 / 14.79% | 4,439,743 | Other current resource limits allow it |
| 120 | 14,400 | 4,036 / 21.89% | 4,843,356 | Other current resource limits allow it |
| 123 | 14,048 | 4,388 / 23.80% | 4,964,440 | Last copy count possible with current CARRY8 use |
| 128 | 13,500 | 4,936 / 26.77% | 5,166,247 | CARRY8 must also fall to at most 1,687 / copy |
| 145 | 11,917 | 6,519 / 35.36% | 5,852,389 | CARRY8 ≤1,489 / copy; BRAM becomes a limit |

Reducing only LUTs eventually stops at **123 copies**, because CARRY8 becomes the
next limit before the 145-copy BRAM bound. For real implementation, reserve resources
for the shell and distribution network. A hypothetical uniform 10% reserve reduces
the current arithmetic to **84 copies / 3,390,349 images/s**; 20% gives **74 copies /
2,986,736 images/s**, assuming the reference Fmax. These fractions are sensitivity
examples, not measured overhead.

### How to rank a systolic or wider-MAC replacement

```text
new_chip_rate / reference_chip_rate
    = (new_copies / 93) * (new_Fmax / 168.5488 MHz) * (4176 / new_interval)
```

If both designs achieve the same Fmax, losing copies requires a shorter interval:

| Copies after the change | Largest integer interval that beats 93 copies at II=4,176 |
|---:|---:|
| 46 | 2,065 cycles |
| 64 | 2,873 cycles |
| 80 | 3,592 cycles |
| 93 | 4,175 cycles |
| 100 | 4,490 cycles |
| 120 | 5,388 cycles |

A core with half the interval but only 46 copies gives
`46*168.5488 MHz/2088 ≈ 3,713,240`
images/s, slightly **worse** than the reference. Conversely, 100 smaller cores can
be somewhat slower individually and still win. The new MLP K_PAR experiments do
not establish any of these whole-LeNet gains: LeNet's FC calls still use K_PAR=1,
and the selected streaming pipeline is already limited by Conv1's service rate.

### LeNet-specific systolic tile checks

These initial isolated-tile checks predate the integrated simulation and synthesis
above. Their optimistic frontend-free numbers are not the final implementation's
cycle counts. The measured full-top comparison supersedes these break-even estimates.

Additional RTL tests use the actual LeNet convolution matrix dimensions, with
physical MAC capacity matched to the existing corresponding convolution engine.
All four cases pass twice, including injected stalls and reuse. Inputs are
deterministic signed-int8 test values, not the trained LeNet tensors. These checks
validate matrix arithmetic; they do not include the convolution window generator.

| Kernel (M,K,N) | Systolic shape / MACs | Wavefront steps | Clear cycles | Optimistic stage cycles | Copies needed to beat reference chip rate if only this stage changes |
|---|---|---:|---:|---:|---|
| Conv1 (784,25,6) | 5×6 / 30 | 5,338 | 157 | 5,495 | At least 123; LUT ≤14,048/copy |
| Conv2 (100,150,16) | 8×8 / 64 | 4,264 | 26 | 4,290 | At least 96; LUT ≤18,000/copy |
| Conv2 (100,150,16) | 4×16 / 64 | 4,200 | 25 | 4,225 | At least 95; LUT ≤18,189/copy |
| Conv3 (1,400,120) | 1×24 / 24 | 2,115 | 5 | 2,120 | Must include the serial FC1/FC2 tail before calculating its interval |

For the first three rows, the optimistic new image interval is the maximum of
4,176 and the listed stage cycles, assuming the other stages are unchanged.
The copy requirement is `floor(93*new_interval/4176)+1` for a strict same-clock win.
Those copy thresholds assume the same Fmax as the reference. Keeping 93 copies
instead, the 4×16 Conv2 candidate needs Fmax **above 170.5265 MHz**, versus the
reference 168.5488 MHz, to compensate for its optimistic 4,225-cycle interval.
That is a 1.17% clock increase before frontend/output costs. The 8×8 Conv2 candidate
similarly needs above 173.1500 MHz; Conv1 needs above 221.7854 MHz. These are
break-even requirements, not achieved clocks.
Frontend bandwidth, output handling and physical timing can make the requirement
harder. Inter-tile testbench housekeeping and deliberately injected stalls are
excluded. Overlapping tiles or changing dataflow could improve the schedule, but
that is a separate implementation. A slower isolated stage is therefore not enough
to reject a candidate: the full-top area reduction could still make it worthwhile.

### Best next experiments for this objective

The retained hierarchy attributes **7,500 LUTs to Conv2**, including 3,504 in its
MAC array and 3,638 in its weight ROM. This makes Conv2 arithmetic/memory mapping a
more substantial area target than widening the already non-limiting FC stages.
These are contained hierarchy entries, not additive independent resource estimates.

The selected architecture has 30+64+24+8+5 = **131 physical multiplier lanes**.
Blindly moving every lane to one DSP would impose `floor(12288/131) = 93` copies,
even if it saved many LUTs. **Selective** mapping is more promising: mapping only
Conv2's 64 multipliers at one DSP each allows 192 copies by DSP arithmetic, leaving
room for LUT savings to improve the 93-copy limit. Actual mapping, residual adder
logic, carry use, timing and interval must be measured. No DSP packing or LUT
savings are assumed in these counts.

Priority is therefore: test selective DSP arithmetic and Conv2 ROM mapping at
unchanged II; compare a narrow systolic Conv2 candidate only after accounting for
its frontend and whole-top resources; increase Conv1's service rate only when the
gain survives the replica-count calculation. Faster FCs are useful if they enable
a smaller/slower tail or fewer resident slots, which also needs a full-top check.

A concrete first target is **100 copies at II≤4,176 while retaining at least the
reference estimated Fmax of 168.5488 MHz**: per copy, use
at most 17,280 LUTs, 26.5 BRAM tiles (rounding down to half-tile granularity),
122 DSPs and 2,160 CARRY8s, while checking all other resources. That permits up to
eight additional BRAM tiles over the current 18.5 if moving ROMs out of LUTs can
save the required 1,156 LUTs. These are budgets, not a forecast of that mapping.

### Feeding the replicated chip

The current interface receives 32×32 int8 images: **1,024 bytes/image**. Sustaining
the 3,753,601-image/s Fmax bound needs **3.844 GB/s** of input payload and **150.14 MB/s**
if all ten int32 logits are returned, excluding IDs and transport overhead.
A hypothetical single shared 64-bit ingress at the same 168.5488 MHz supplies
1.348 GB/s, capping independent-image throughput at **1,316,787 images/s** before overhead.
Multicopy throughput needs sufficient ingress/distribution/egress bandwidth; sending
the same image to every copy would not constitute this independent-image workload.

Historical commands for the calculations and tile checks (requires the archived
experimental checkout described under reproduction below):

```sh
python3 system_verilog/python/benchmark_systolic_tile.py \
  --suite lenet --output system_verilog/out/systolic_lenet
python3 system_verilog/python/calculate_lenet_chip_throughput.py \
  --systolic-results system_verilog/out/systolic_lenet/results.json
```

The calculator reparses retained reports and completion ticks, checks all ten
resource categories, and emits thresholds, bandwidth and reserve sensitivities.
It defaults to the reference's estimated Fmax; `--clock-mhz 100` requests the
secondary common-clock calculation. Same-clock sensitivities do not assert that
an unmeasured systolic candidate achieves that clock.
Its generated output is `out/lenet_chip_throughput.json`; the compact archived
results below also contain these historical whole-chip calculations. This calculator
uses the retained reference; the separate fresh comparison at the top uses the newly
completed baseline and systolic full-top syntheses. No routed replica array was run.

## Findings

Systolic arrays were functionally feasible here; the archived mesh was
`rtl/systolic_tile.sv`, with isolated tests under `experiments/systolic`. Activations move horizontally,
weights vertically, and each processing element keeps its output sum. Edge inputs
must be staggered so matching reduction terms meet at each MAC.

The conventional output-stationary mapping assigns output matrix rows and columns
to physical array rows and columns. For one MLP image, `M=1`: only one array row
does useful work. This is a limitation of this mapping, **not of every systolic
architecture**. Weight-stationary or input-stationary mappings can use the reduction
dimension spatially, but require their own preload, reduction, and buffering costs.
Batch-one inference does not categorically exclude systolic execution.

A supporting MLP experiment added independently configurable reduction parallelism.
Its `mlp_core` selected `K_PAR` consecutive bytes instead of one byte from each
`IN_P`-wide RAM word, using the existing `mac_tree_array` and repacking weights
into `P*K_PAR`-byte words. This was parallel vector arithmetic, not a systolic
dataflow. These supporting code changes were also reverted; the simulation results
below remain historical evidence, without a synthesis-based MLP throughput claim.

## Full MLP RTL results

Run with Icarus Verilog, four deterministic synthetic samples per configuration,
the same signed-int8 weights and int32 biases, and the existing layer requantization
constants. Timing starts when the start pulse deasserts and ends at observed `done`;
host input loading is excluded. These are full `mlp_net` results including all three
layers, bias addition, requantization, ReLU, handoff, and result capture.

| P | K_PAR | MAC capacity per layer | Peak weight bytes / compute cycle | RTL cycles | Baseline cycles / cycles |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 16 | 16 | 14,759 | 1.000× |
| 16 | 2 | 32 | 32 | 7,402 | 1.994× |
| 16 | 4 | 64 | 64 | 3,722 | 3.965× |
| 16 | 8 | 128 | 128 | 1,882 | 7.842× |
| 16 | 16 | 256 | 256 | 962 | 15.342× |
| 64 | 1 | 64 | 64 | 3,815 | 3.869× |
| 4 | 4 | 16 | 16 | 14,730 | 1.002× |

`mlp_net` instantiates three layer engines and executes them sequentially: total
instantiated MAC capacity is three times the per-layer column, excluding
requantization multipliers. These counts describe arithmetic structure, not measured
DSP consumption. FPGA synthesis can map arithmetic into LUTs, DSPs, or optimized
constant structures.

The 3.965× result uses four times as many MACs and four times the weight bandwidth.
The equal-MAC control `P=64,K_PAR=1` is only 2.50% longer in cycles than `P=16,K_PAR=4`.
The other equal-MAC comparison, `P=4,K_PAR=4` versus `P=16,K_PAR=1`, is essentially
equal overall. Reduction parallelism helps avoid unused output lanes in the final
10-output layer; it does not create a free fourfold speedup at equal compute cost.
P=64 also widens inputs and postprocessing, so equal MAC counts are not equal area.

For K_PAR=4 to improve wall-clock latency over the baseline, its achieved clock must
exceed `3722/14759 = 25.22%` of the baseline clock. This is only a break-even condition;
the reduction sum, wider ROM, muxing, and routing need synthesis and implementation.

## Systolic RTL experiment

The isolated mesh uses signed 8-bit operands and 32-bit accumulators. The testbench
streams real operands at its edges and checks every output against scalar dot
products. It includes irregular tiles, signed operands, global input stalls,
clearing/reuse, and a 1×1 corner case. Each of seven configurations runs twice.

With sequential tiles and a fixed full-array drain, the tested schedule uses
`ceil(M/R)*ceil(N/C)*(K+R+C-2)` advancing clock steps. Tile clears and injected stalls
are reported separately; testbench housekeeping gaps between tiles are excluded.
There is no BRAM front end, output serialization, bias or
requantization in these figures. They must not be presented as full-network latency.

| Workload (M,K,N) | Array | MACs | Wavefront steps | Useful MAC utilization | Weight bytes entering mesh |
|---|---:|---:|---:|---:|---:|
| MLP first layer (1,784,256) | 1×16 | 16 | 12,784 | 98.12% | 200,704 |
| MLP first layer (1,784,256) | 4×4 | 16 | 50,560 | 24.81% | 200,704 |
| MLP first layer (1,784,256) | 8×8 | 64 | 25,536 | 12.28% | 200,704 |
| Audio pointwise (125,64,64) | 4×4 | 16 | 35,840 | 89.29% | 131,072 |
| Audio pointwise (125,64,64) | 8×8 | 64 | 9,984 | 80.13% | 65,536 |

Utilization = useful MACs / (wavefront steps × physical MACs). The vector engine's
first-layer compute issue count is `ceil(256/16)*784 = 12,544` at P=16,K_PAR=1.
The 1×16 systolic chain adds fill/drain steps; the square mappings also leave rows idle.
This experiment cannot rule out a better clock frequency from local systolic links.

For one audio pointwise layer, a 64-MAC vector organization P=16,K_PAR=4 has an ideal
issue count of `125*ceil(64/16)*ceil(64/4) = 8,000`. The tested 8×8 mesh uses 9,984
wavefront steps plus 128 clear cycles. It therefore has no equal-clock compute win
under this schedule. However, vector execution requests `125*64*64 = 512,000` weight
operand bytes; the mesh requests `ceil(125/8)*64*64 = 65,536`, a 7.8125× reduction.
Mesh activation input traffic rises to 64,000 bytes versus 32,000 for this vector
mapping, and aggregate operand input traffic still falls from 544,000 to 129,536
bytes. These are logical operand delivery counts, not measured BRAM or DRAM traffic.
The mesh needs at most 8 activation and 8 weight bytes per advancing clock.

That tradeoff makes audio pointwise convolution the stronger systolic candidate.
The existing `audioCNN` has four 125×64 by 64×64 pointwise operations. Its depthwise
layers have independent channels and need a different mapping; replacing them with
a zero-filled dense GEMM would waste arithmetic. Audio production RTL was not changed.

## Literature checked

Searches covered FPGA matrix-vector folding, systolic shape/dataflow and memory
limits, and depthwise/pointwise CNN mappings, using primary paper/preprint sources
and project documentation. These sources motivate experiments; their numerical
performance results are not treated as comparable to our FPGA RTL cycle counts.

| Paper and verified status | Platform / arithmetic / evaluation | Engineering lesson and caveat | Access |
|---|---|---|---|
| [FINN: A Framework for Fast, Scalable Binarized Neural Network Inference](https://arxiv.org/abs/1612.07119), Umuroglu, Fraser, Gambardella, Blott, Leong, Jahre, Vissers; FPGA 2017 | ZC706 FPGA; binary networks; implemented FPGA evaluation | Independently fold neuron/output parallelism and SIMD/reduction parallelism. This motivates our P/K_PAR knobs. The binary datapath and its reported performance do not transfer to int8. | Full text inspected, particularly §4.4.1–2. |
| [SCALE-Sim: Systolic CNN Accelerator Simulator](https://arxiv.org/abs/1811.02883), Samajdar, Zhu, Whatmough, Mattina, Krishna; 2018 preprint | Configurable cycle model; OS/WS/IS dataflows; modeled runtime/bandwidth | Array aspect ratio and mapping matter at equal PE counts. WS maps reduction terms spatially, refuting a blanket batch-one objection. Its output-drain assumptions need implementation-specific validation. | Full text inspected, especially mapping and aspect-ratio sections. |
| [AutoSA: A Polyhedral Compiler for High-Performance Systolic Arrays on FPGA](https://doi.org/10.1145/3431920.3439292), Jie Wang, Licheng Guo, Jason Cong; FPGA 2021 | FPGA/HLS; abstract reports floating point, int16 and int8 on U250 | Generated PEs need tiling, latency hiding, SIMD and an I/O network. The [official worked example](https://autosa.readthedocs.io/en/latest/tutorials/matrix_multiplication.html) exposes these mechanisms. No AutoSA benchmark was reproduced here. | Paper abstract/metadata and full official tutorial inspected; paper PDF retrieval failed. |
| [Eyeriss v2: A Flexible Accelerator for Emerging Deep Neural Networks on Mobile Devices](https://arxiv.org/abs/1807.07928), Yu-Hsin Chen, Tien-Ju Yang, Joel Emer, Vivienne Sze; IEEE JETCAS 2019, [DOI](https://doi.org/10.1109/JETCAS.2019.2910232) | 65nm ASIC; 8-bit operands, 20-bit partial sums; post-layout gate-level simulation | Flexible communication and mapping across independent channel groups matter for depthwise layers. FC and depthwise layers require different reuse patterns. Its reported results are simulated after layout, not measurements on our FPGA. | Full text inspected, especially §§I, III and V. |
| [SCALE-Sim v3: A modular cycle-accurate systolic accelerator simulator for end-to-end system analysis](https://arxiv.org/abs/2504.15377), Ritik Raj, Sarbartha Banerjee, Nikhil Chandra, Zishen Wan, Jianming Tong, Ananda Samajdar, Tushar Krishna; 2025 preprint | Architecture simulation; DRAM/layout modeling with Ramulator, energy estimation with Accelergy | Compute-cycle rankings can reverse after memory stalls are included. This supports measuring the frontend and memory banks before selecting the systolic option. | v1 full-text sections and current abstract/status inspected. SCALE-Sim was not executed here. |

## Archived reproduction and integration

To revisit the experiment, create a separate checkout of baseline commit
`54b16fee18c6167f0366c606dee612dc63fa7b0e`, extract `source.tar.gz` into its root,
and then overlay `reverted_experiment_tools.tar.gz`. Both archives use paths relative
to the repository root. The first contains the synthesis RTL, trained ROMs and
synthesis launcher; the second also restores the removed local benchmark runners.
Use the retained report directories when recalculating synthesis comparisons.
Do not extract these over the active reverted checkout unless intentionally
restoring the rejected experiment.

The following commands and integration instructions apply only to that experimental
checkout, from its repository root:

```sh
python3 system_verilog/python/benchmark_mlp_parallel.py
python3 system_verilog/python/benchmark_systolic_tile.py
sh system_verilog/scripts/run_mlp.sh 4 2 8
```

The first command generates deterministic synthetic fixtures, repacks the same
canonical weights for every configuration, and checks all layer raw values,
quantized values, masks, output order/count, logits and argmax. It also checks
reset during inference, reload, repeated inference, host load gaps, poisoned input
padding, odd layer dimensions, and non-power-of-two P. There are 13 configurations
and 52 completed full-network inferences, plus aborted/restarted executions.
The single-layer runner supports `P K_PAR IN_P`, covering independently sized producers.

Generated logs, memory images, source/fixture hashes and full JSON results are under
`out/mlp_parallel/` and `out/systolic_tile/`.

To use existing trained tables without retraining:

```sh
python3 system_verilog/python/weight_gen/repack_mlp_tables.py \
  --source system_verilog/mem/mlp --output /tmp/mlp_p16_k4 \
  --source-p 16 --p 16 --k-par 4
```

Set `mlp_net.K_PAR=4` and point its six layer weight/bias file parameters to that
directory. The source must use K_PAR=1 format; inputs and biases keep their numeric
values. `K_PAR` must divide `P` for `mlp_net`, or `IN_P` for `mlp_core`. Input rows
stay IN_P-wide. A weight row packs consecutive terms with byte index `term*P+lane`;
missing output lanes and reduction terms are zero-padded. The repacker does not
repack external input vectors when P changes. Existing unified-wrapper runs retain
K_PAR=1; the optimized configuration was exposed on the experimental direct MLP top.

The Vivado module synthesis script accepts `MLP_ROM_DIR` and `MLP_K_PAR`:

```sh
MLP_ROM_DIR=/tmp/mlp_p16_k4 MLP_K_PAR=4 \
  vivado -mode batch -source system_verilog/vivado/benchmark_module_synth.tcl \
  -tclargs xcu250-figd2104-2L-e mlp_net 16 10 /tmp/mlp_synth_p16_k4
```

This part and 10 ns constraint match the repository's documented benchmark target;
they are not a claim about an attached board. Use the same nonzero weights, part,
tool version, clock constraint and synthesis settings for the baseline and candidate.

## Historical follow-up proposals (not implemented)

1. Synthesize direct MLP P=16,K_PAR=1/4 and P=64,K_PAR=1. Record LUT, FF, DSP,
   BRAM and timing, then run placement/routing for the candidates. Compare measured
   cycles at their achieved clocks. Inspect the reduction sum and ROM timing paths.
2. Add a banked synchronous frontend and output collector around the 8×8 audio
   pointwise tile. Compare with P=16,K_PAR=4 using the same int8 tensors. Count stalls,
   actual memory reads and total stage cycles; include bias/requantization and tails.
3. Test weight-stationary preloading across the 125 positions. Include partial-sum
   storage between K tiles and weight-load cycles; do not infer its performance from
   the output-stationary prototype. Keep depthwise processing mapped across channels.
4. For MLP throughput, separately evaluate sharing the three sequential engines
   for area or buffering multiple images for layer overlap. These change resource
   allocation or sample scheduling and should be measured independently.

Verification limits: no trained FashionMNIST checkpoint was present, so the MLP
experiment makes no dataset accuracy claim. MLP resources/timing and the MLP-specific
synthesis-script branch remain unverified. The LeNet baseline and integrated
systolic candidate were synthesized remotely with the results reported at the top;
neither was implemented as a routed multicopy array. Audio integration was not run.
