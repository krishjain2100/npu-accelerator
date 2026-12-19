# Continuous LeNet inference with efficient on-chip storage

This work optimizes **whole-device image throughput**, defined as the number
of resource-feasible LeNet replicas multiplied by the sustained throughput of
one replica. It preserves the existing INT8 operands, INT32 accumulation,
requantization, pooling, and class tie-breaking. The scheduling/memory changes introduce no pruning or arithmetic changes.
A later trained-model extension now supplies an actual MNIST checkpoint;
its accuracy and trained-ROM measurements are separated from the earlier
synthetic-fixture results below.

The starting revision was `27907eb703778ac27b19b96fe8b7447d537cda2e`.
During this work, the requested Git pull advanced `main` to `5758b98`; the
streaming changes are merged onto that revision, including its model-specific
memory paths and multiply-by-one post-processing specialization.
The old controller handled a pair of images; the new controller accepts an
arbitrarily long ordered stream through a bounded, reusable ring. The FPGA
benchmark target is XCU250 `xcu250-figd2104-2L-e`, Vivado 2022.1, 10 ns.
For one-line ideas with paper citations and ordinary engineering choices,
see [docs/optimizations/ideas.md](../optimizations/ideas.md#continuous-stream-implementation-one-line-ideas).

## Trained weights and the image pipeline runner

The default user-facing flow now selects **P=8, factors 5/8/3, three slots**, with trained ROMs under `system_verilog/mem/lenet/trained/p8_k5_8_3`. The model is trained in FP32 for five epochs on all 60,000 training images and converted to INT8 afterwards by `python/weight_gen/quantize_cnn.py`. On the standard MNIST test set, FP32 scores **98.77% (9,877/10,000)** and INT8 **98.79% (9,879/10,000)**, with 4 predictions changed. The INT8 weights are the ones in `submission/`, including its P/K sweep and unified accelerator. The 12-image RTL check matches the independent integer reference and retains the **9,148-cycle first latency / 4,176-cycle sustained interval**. See [trained LeNet synthesis](#trained-lenet-synthesis) for the new synthesis results. Older tables below are explicitly historical synthetic-fixture experiments.

```bash
# Export the trained ROMs from checkpoints/.
python3 system_verilog/python/weight_gen/install_weights.py --models lenet

# Supply as many PNGs as desired; the slots are reused continuously.
bash system_verilog/scripts/run_lenet_image.sh \
  system_verilog/data/mnist/test_00001_digit_2.png \
  system_verilog/data/mnist/test_00002_digit_1.png \
  system_verilog/data/mnist/test_00003_digit_0.png
```

The trained full-top synthesis uses **18,436 LUTs, 13,581 FFs, 18.5 BRAM tiles and zero DSPs**. The bound is **93 copies / 2,227,011 images/s at 100 MHz**, or **3,753,601 images/s using the estimated 168.55 MHz clock** (WNS +4.067 ns, critical period 5.933 ns). Both are resource bounds, not routed multi-copy board measurements. They supersede synthetic-fixture figures when discussing this trained checkpoint.

The command prints every image's ten logits and predicted digit, followed by latency/spacing. It saves the RTL log to `system_verilog/out/lenet_images/simulation.log`; use `RESULT_DIR` to change that directory. `LENET_ROM_DIR`, `C1_K_PAR`, `C2_K_PAR`, `C3_K_PAR` and `LENET_IMAGE_SLOTS` remain available for explicit overrides. The raw `lenet` module's compatibility defaults remain unchanged; the scripts choose the recommended pipeline.

Explained waveform screenshots are in the [demo guide](../../demo/README.md#4-lenet-5-full-lenet).
In `tb/tb_lenet_stream.sv`, `ticks`, `accepted`, `received`, `result_id` and
`result_valid` show the spacing between results; `c2_guard`, `c2_committed`,
`c2_waiting` and `c2_working` are extra testbench probes. `WAVE=1` with
`system_verilog/scripts/run_lenet_stream.sh` writes its waveform.

### Trained LeNet synthesis

| Configuration | LUT | FF | BRAM tiles | DSP | First / interval cycles | WNS / critical period | Est. Fmax | Copies / limit | Chip images/s at 100 MHz | Chip images/s at est. Fmax |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| P8, 5/8/3, three slots, trained MNIST | 18,436 | 13,581 | 18.5 | 0 | 9,148 / 4,176 | +4.067 ns / 5.933 ns | 168.55 MHz | 93 / LUT | **2,227,011** | **3,753,601** |

This is the actual trained checkpoint's result. The earlier **4.278M images/s** row used a different repeating verification fixture and estimated clock; it is not the trained LeNet result. Source archives, checkpoints and raw reports remain in `benchmark_results/audio_stream_trained/`.

## Historical full-range-weight configuration

Use **P=8, 5/8/3 reduction factors, three shared image slots, MEMORY_OPT=2**
and enable the result handshake. The merged full-range-weight benchmark uses
**18.5 BRAM tiles** and sustains **one image every 4,176 cycles**. Its resource
bound is **85 copies / 2.035 million images/s at 100 MHz**, a 69.96% increase
against the matched upstream pair-spacing proxy. The cost is higher first-image
latency and more FFs. These chip rates are arithmetic bounds, not a physically
routed replica array; see the detailed matched comparison below.

## Objective and interpretation

For a recalculation from the trained full-top reports, replica-count break-even
targets, ingress bandwidth, and LeNet-specific systolic tile checks, see
[docs/optimizations/systolic_experiment.md](../optimizations/systolic_experiment.md). **The tested systolic Conv2 was rejected
and its implementation reverted.** Fresh matched full-top synthesis and simulation
showed a sustained interval increase from **4,176 to 4,655 cycles**. At both designs'
post-synthesis estimated Fmax of **168.55 MHz**, the resource-feasible copy count
increased from 98 to 99, but projected chip throughput fell from **3,955,408 to
3,584,604 images/s (−9.37%)**. The active design retains vector Conv2. The report
preserves the experiment's data, research readings and source archives; these chip
rates are resource bounds, not routed multicopy measurements.

For each resource, compute the integer replica capacity, then take the minimum:

```
copies = min(floor(available_resource / per_copy_resource))
whole_chip_images_per_second = copies * clock_Hz / measured_image_interval
```

Count LUTs, FFs, BRAM tiles, DSPs, and the restricted LUT-memory capacity;
check carry and mux resources as well. Zero use does not impose a limit.
The device has 1,728,000 LUTs, 3,456,000 FFs, 2,688 BRAM tiles, 12,288 DSPs,
and 791,040 LUTs usable as memory. A RAMB18 is half a BRAM tile.

These are **resource-arithmetic replication bounds**, not results from a
routed array of that many accelerators. Shared clocks, input distribution,
output collection, routing congestion, and host bandwidth require additional
hardware. A sustained single-instance RTL stream establishes cycle throughput;
a post-synthesis timing estimate does not establish timing of the replicated
chip. First-image latency starts at accepted `start`, after input preload.
Sustained measurements include the stated host loading schedule and assume
prompt result acceptance; interface stalls are measured separately. Report fixed-100-MHz throughput separately from the estimate using
`Fmax = 1000 / (10 - WNS)` MHz. First-image latency is a separate metric.

## Architecture and interface

```
Host -> input slots -> Conv1/ReLU/Pool1 -> Pool1 slots
     -> Conv2/ReLU/Pool2 -> Pool2 slots -> Conv3 -> FC1 -> FC2 -> host
```

Conv1 and Conv2 have independent schedulers. Conv2 is launched as soon as its
image's Conv1 work starts; its existing prefetch guard waits for each committed
Pool1 RAM word. The watermark counts packed words, not spatial rows. Conv3,
FC1, and FC2 remain one serial tail. Images and results remain in order.

`IMAGE_SLOTS` is the bounded number of resident images, at least two. Each
accepted image gets a monotonically increasing 32-bit `result_id` (wrapping
modulo 2^32). Independent stage cursors advance around the ring, including
non-power-of-two depths. A slot remains owned until its result is consumed.
Reset cancels all pending work and restarts IDs at zero; RAM contents need
not be cleared because ownership and watermarks are reset.

This conservative lifetime deliberately avoids early-release races and does
not require a separate allocator at each boundary. The cost is that a slot's
input region remains reserved after Conv1 finishes. Long-latency configurations
can consequently need three slots even though two suffice for a faster tail.
Independent boundary allocators remain a future option if that extra storage
becomes a measured bottleneck.

Host contract:

1. Write a complete packed image using `in_group_we`, address, and data only
   while `input_ready` is high. As before, the supported full-frame interface
   writes complete packed words; `in_group_mask` does not implement partial
   byte writes. Tested P values divide the 1,024-pixel input.
2. Assert `start` for one cycle to submit the fully loaded image. Admission is
   `start && input_ready`; a request while not ready is not accepted. Do not
   interpret `busy` as an input admission signal: other images may be busy
   while a free input slot exists.
3. With `OUTPUT_BACKPRESSURE=1`, consume a result using
   `result_valid && result_ready`. Logits, class, and ID remain stable while
   stalled. Select output groups and read all required logits before asserting
   ready. `done` is a one-cycle notification when the result first becomes
   available; use `result_valid` if consumption may stall.
4. The default `OUTPUT_BACKPRESSURE=0` retains automatic result retirement for
   existing one/two-image clients. New streaming hosts should enable the
   handshake. The host must still obey `input_ready` for longer streams.

## Decisions, mechanisms, and trade-offs

### Why narrow/deep storage cannot provide a free 512-bit read

At P=8, Conv2 with K_PAR=8 consumes eight output lanes × eight reduction
terms × eight weight bits = **512 weight bits per issue cycle**. Contiguous
addresses are a software layout property; they do not create more physical
read wires. A RAMB36 supports at most a 72-bit simple-dual-port word. A wide
logical read therefore uses several physical blocks in parallel. A memory
configured for one 64-bit read per cycle needs eight cycles to collect 512
bits, unless it has additional banks/ports or a faster memory clock. An
asymmetric narrow-write/wide-read wrapper still maps to enough physical
blocks to provide that wide read. See [AMD UG573][ug573].

This gives three choices: spend BRAM width to keep the issue rate; lower the
compute/ROM parallelism where the pipeline has spare capacity; or introduce
faster memory clocks and assembly buffers as in FCMP [4]. This implementation
uses the second choice for Conv3 and moves selected small tables to LUT
memory. It retains wide access where needed to sustain Conv2.

The historical 40.5-tile design and the 51.5-tile 8/8/8 pair pipeline differ
in more than image count. Their retained hierarchy reports show weight tiles
increasing from 18.5 to 29, top-level activation banks from four to six,
and bias tiles decreasing from 16 to 14.5; the FC input memories remain two.
Thus the net increase is 11 tiles, of which only two come from the extra
top-level image banks.

[ug573]: https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary

### Decision record

| Decision | Why it was chosen | Cost or limitation | Basis |
|---|---|---|---|
| Keep separate Conv1/Conv2 engines and early row availability | They overlap work across images and within an image without changing arithmetic. | Their service rates must be balanced; the slower stage caps throughput. | DNNBuilder [1], AoCStream [2]; existing RTL mechanism retained. |
| Replace first/second flags with an ordered ring | Enables repeated bank reuse, queue wraparound, and configurable residency. | Slot metadata and conservative lifetime; long tails may require a third slot. | Our controller design applying bounded dataflow scheduling; not a reproduction of a paper's scheduler. |
| Pack image slots into depth regions of one RAM per boundary | One producer and one consumer need only one write and one read port. This uses otherwise empty BRAM depth. | Pad each slot stride to a power of two; deeper configurations can cross a physical BRAM depth boundary. | User's suggestion; physical mapping follows AMD UG573 [6] and the memory-shape problem in [3,4]. |
| Put shallow biases and tiny FC input buffers in distributed memory | Wide/shallow tables waste block RAM; these tables are small enough for LUT storage. Preserve synchronous read latency. | Adds LUT/FF use and potentially changes timing; must re-evaluate the limiting resource. | Our selective mapping policy, motivated by fragmentation analysis in [3,4]. |
| Also allow distributed Conv1/Conv2/FC2 weight ROMs | These small ROMs have inefficient wide BRAM layouts. Conv3 and FC1 weights stay in block RAM. | LUT ROM cost depends on weight contents; random full-width weight controls are essential. | Our policy informed by [3,4]; no genetic packing algorithm is implemented. |
| Reduce Conv3 parallelism while preserving the bottleneck interval | A tail faster than Conv1 has spare service capacity that can be exchanged for fewer products and narrower ROMs. | Higher first-image latency and longer slot lifetime; too little parallelism makes the tail the bottleneck. | FINN-R per-layer resource balancing [5]. |
| Keep one clock domain | Same-clock packing and selective memory mapping are simpler to verify first. | Does not exploit memory multipumping. | FCMP [4] motivates a future option but requires clock-domain/FIFO logic and demonstrated timing margin. |
| Preserve numerical format | Scheduling and placement changes can be checked bit-exactly without a new model-quality experiment. | Does not exploit INT4/pruning storage savings. | Scope decision; no accuracy improvement is claimed. |

### Packed activation storage and port safety

`PACK_ACTIVATIONS=1` concatenates the slot index with the local word address.
Each boundary uses `packed_row_ram_rw`: one synchronous read and one
independent write. At P=8, two-slot shapes are:

| Boundary | Useful data per image | Packed physical array requested | Original separate banks |
|---|---:|---|---|
| Input | 1,024 bytes | 256 words × 64 bits | two 128 × 64 arrays |
| Pool1 | 1,176 bytes | 512 words × 48 bits, including slot padding | two 196 × 48 arrays |
| Pool2 | 400 bytes | 128 words × 64 bits, including slot padding | two 50 × 64 arrays |

Three slots request depths of 384, 768, and 192 respectively, with the same
word widths. Pool1 then crosses a depth boundary at its requested width;
even when useful bits fit in one block, the supported width/depth modes can
require more than one. Consequently slot count is a synthesis parameter,
not a promise that every additional image is free.

A new image is written only into an unallocated slot. Pool1 may be written
while Conv2 reads the same image, but only previously committed words are
consumed. Pool2 is consumed only after Conv2 and its post-processing/pooling
have drained. The design does not rely on a same-address read/write collision
returning either the old or the new value.

We do not merge all layer buffers into one giant RAM: Conv1, Conv2, and Conv3
can require independent simultaneous reads, so that would exceed the available
ports. Sharing is between image regions **at the same pipeline boundary**.

### Memory policies

`MEMORY_OPT=0`: original block-memory policy.

`MEMORY_OPT=1`: distributed bias tables and FC input memories; weight memories
remain block-based.

`MEMORY_OPT=2`: additionally use distributed Conv1/Conv2/FC2 weight ROMs.
Conv3 and FC1 weight storage remains block-based. The shared RAM/ROM wrappers
and convolution/FC modules retain their original block-memory defaults, so
other networks are unaffected unless they explicitly opt in.

The old 8/8/8 design's 51.5 tiles comprise 29 weight tiles, 14.5 bias tiles,
and eight activation tiles. Its four BRAM-backed bias tables contain only
920 useful bytes. This motivates fixing mapping before compressing the model.

### Queue depth versus tail width

The 12-image simulation establishes these scheduling effects at P=8:

| C1/C2/C3 K_PAR | Slots | First image, cycles | Completion spacing, cycles | Interpretation |
|---|---:|---:|---|---|
| 8/8/8 | 2 | 7,873 | every interval 4,176 | Two slots sustain the Conv1 rate. |
| 5/8/3 | 2 | 9,148 | 4,176–5,230; mean 4,655.09 | Slot retention introduces bubbles. |
| 5/8/3 | 3 | 9,148 | every interval 4,176 | Third slot hides the longer tail. |
| 5/8/2 | 3 | 10,123 | every interval 4,581 | Tail becomes the throughput bottleneck; cycle check only, no area claim. |

The 5/8/3 three-slot configuration also passes **100 distinct images**, with
every interval exactly 4,176 cycles.

The mean above is for that finite 12-image run, not an asserted asymptotic
value. Input loading in this test is two cycles per packed word. Output
consumption is explicit and bounded. Stall tests intentionally reduce rate;
they verify correctness and recovery, not maximum throughput.

Conv1's kernel row contains only five input terms, so 5 and 8 both require
one reduction chunk there. Conv3 has 80 terms per kernel row: factors 8, 3,
and 2 require 10, 27, and 40 chunks. The serial tail includes FC1 and FC2,
so its budget must cover their service times too. The factor-2 experiment
confirms the resulting bottleneck. Its whole-chip rate cannot be ranked
without a matching resource measurement; the synthesis search here focuses
on the factor-3 candidate that preserves the original bottleneck interval.

## Measured results

### Merged revision and fair baseline

The final comparison uses upstream `5758b98` as the baseline and the streaming
changes merged onto that same revision, with matched full-range INT8 weights.
Both include upstream's `MULT_IS_ONE` specialization: a known multiply by one
becomes sign extension while keeping the same register latency and rounding.
That improvement belongs to upstream; it must not be attributed to our BRAM
mapping or queue changes. The old baseline's pair interval remains an optimistic
sustained-rate proxy; the merged design's interval is measured over a stream.

Post-pull functional checks pass for 100 images at 5/8/3 (all 99 gaps are
4,176 cycles), a full-range 12-image stream, and four PNGs using the shifted
integer reference. The new upstream baseline passes its one- and two-image
golden tests. The merged full-range stall/reset test also passes, including
stable held logits, class, and ID. The unified top elaborates after the merge.

<!-- MERGED_RESULTS_BEGIN -->
| Design | First / interval cycles | LUT | FF | BRAM | DSP | WNS ns | Critical ns | Est. MHz | Copies / limit | Chip images/s at 100 MHz | Chip images/s at est. Fmax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Upstream 5758b98 pair controller | 7872 / 4175 | 20,877 | 15,285 | 53.5 | 0 | +3.380 | 6.620 | 151.06 | 50 / BRAM | 1,197,605 | 1,809,071 |
| Merged 5/8/3, three shared slots | 9148 / 4176 | 20,148 | 17,073 | 18.5 | 0 | +4.067 | 5.933 | 168.55 | 85 / LUT | 2,035,441 | 3,430,711 |

**Selected configuration:** P=8, C1/C2/C3 K_PAR=5/8/3, IMAGE_SLOTS=3,
MEMORY_OPT=2, PACK_ACTIVATIONS=1, OUTPUT_BACKPRESSURE=1. This is the selected
candidate from the measured P=8 search, revalidated and synthesized after the
pull. Existing raw RTL P/K defaults retain ROM-layout compatibility; select
these parameters explicitly and supply correctly repacked model ROMs.

At fixed 100 MHz, one instance sustains 23,946 images/s. The 85-copy
resource bound gives **2.035 million images/s**, versus the baseline's
optimistic 50-copy pair-spacing proxy of 1.198 million: **69.96% higher**.
The final design saves **65.42% BRAM and 3.49% LUTs**, costs **11.70% more FFs**,
and preserves the upstream zero-DSP count. First-image latency rises 16.21%,
from 78.72 to 91.48 microseconds; sustained completion spacing is 41.76
microseconds. Increasing resident images is used to hide that longer latency.

The final 18.5 tiles contain 11 Conv3-weight tiles, four FC1-weight tiles,
and 3.5 activation tiles. They allow 145 copies by BRAM alone, but LUTs allow
only 85. This is why further BRAM savings alone would not improve the current
whole-device bound. See the baseline hierarchy (`benchmark_results/lenet_stream_5758b98/baseline/utilization_hierarchical.rpt`)
and merged hierarchy (`benchmark_results/lenet_stream_5758b98/stream/utilization_hierarchical.rpt`).

Both designs meet the 10 ns constraint in synthesis. The worst setup path is
FC2's raw output register to `best_class`'s clock enable: the class-selection
logic is now the timing path, not a justification for widening Conv3. The
critical-period estimates are 6.620 and 5.933 ns. These include setup/clock
terms and are calculated as `10 - WNS`; they are not just the report's
combinational data-path delay. The 151.06/168.55 MHz figures and their chip
rates are post-synthesis estimates, not routed multi-copy frequencies.

Vectorless power is 3.501 W total / 0.546 W dynamic for the baseline and
3.289 W total / 0.339 W dynamic for the merged design. Both have **low
confidence** without workload switching activity. These are single-instance
netlists on the same device; multiplying total power by the replica count
would incorrectly multiply device-static power. No board power or energy
claim is made.

The full-top synthesis search focused on P=8 memory policies and reduction
factors. Other P values have functional checks, not a comparable resource
sweep. Independent boundary allocators, DSP mapping, multipumping, and changed
numerical precision remain separate experiments. The replication bound also
excludes host/distribution hardware and routing headroom; an actual multi-copy
implementation must be placed, routed, and fed at its required input rate.
<!-- MERGED_RESULTS_END -->

The following ablations retain the earlier `27907eb` measurements for explaining
individual design choices; they are not substituted for the merged-source result.

The pre-pull baseline reproduces 20,870 LUTs, 12,929 FFs, 51.5 BRAM tiles,
60 DSPs, and +3.380 ns post-synthesis WNS. The scheduler-only ablation uses
20,911 LUTs, 13,062 FFs, the same 51.5 tiles and 60 DSPs, and +4.101 ns WNS.
Thus the queue adds 41 LUTs and 133 FFs without additional BRAM in the
separate two-bank configuration. Both are deterministic-fixture measurements.
The old pair's 4,175-cycle spacing is a proxy for a sustained interval; the
new controller's 4,176-cycle interval is measured over a continuous stream.
Timing changes are reported measurements of the complete netlist, not a claim
that a scheduler necessarily improves clock rate.

### Pre-pull historical-fixture ablations (direct full-top synthesis)

All rows use P=8, INT8 operands, INT32 biases/accumulation, the same ten
original deterministic weight/bias values, and the same 100 MHz constraint.
The first two rows use separate activation banks and block memories; the
third changes only biases and FC inputs; the fourth also changes the small
weight memories and packs image slots. The final row repacks the same model
values for 5/8/3 and uses three slots.
All new rows enable output backpressure in synthesis.

<!-- DETERMINISTIC_RESULTS_BEGIN -->
| Design | First / interval cycles | LUT | FF | BRAM | DSP | WNS ns | Critical ns | Est. MHz | Copies / limit | Chip images/s at 100 MHz | Chip images/s at est. Fmax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original pair controller | 7872 / 4175 | 20,870 | 12,929 | 51.5 | 60 | +3.380 | 6.620 | 151.06 | 52 / BRAM | 1,245,509 | 1,881,434 |
| Continuous scheduler, block memories | 7873 / 4176 | 20,911 | 13,062 | 51.5 | 60 | +4.101 | 5.899 | 169.52 | 52 / BRAM | 1,245,211 | 2,110,884 |
| Distributed biases and FC inputs | 7873 / 4176 | 21,532 | 13,829 | 35 | 60 | +4.101 | 5.899 | 169.52 | 76 / BRAM | 1,819,923 | 3,085,139 |
| Shared slots and selective LUT memories | 7873 / 4176 | 19,737 | 14,067 | 21.5 | 60 | +4.067 | 5.933 | 168.55 | 87 / LUT | 2,083,333 | 3,511,433 |
| Narrow tail, three shared slots | 9148 / 4176 | 16,300 | 14,023 | 18.5 | 60 | +4.067 | 5.933 | 168.55 | 106 / LUT | 2,538,314 | 4,278,298 |
<!-- DETERMINISTIC_RESULTS_END -->

The original row uses pair spacing as an **optimistic sustained-rate proxy**.
It cannot actually accept an unlimited stream without host restarts. Relative
to that proxy, the two-slot compact design saves 58.25% of BRAM and raises the
100 MHz resource-bound chip rate by 67.27%, from 1.246 to 2.083 million
images/s. Its LUT limit permits 87 copies, although BRAM alone would permit
125. Counting only BRAM would overstate the benefit. Relative to the new
scheduler with old memories, the rate improvement is 67.31%.

The compact design's 30-tile reduction decomposes exactly in the synthesized
hierarchy: 14.5 bias tiles + 2 FC-input tiles + 10.5 small-weight tiles +
3 activation-bank tiles. The three packed top-level memories each occupy one
RAMB36; Conv3 weights use 14.5 tiles and FC1 weights four. Bias/FC-input mapping
alone adds 621 LUTs and 767 FFs relative to the scheduler-only point. The
combined compact variant instead reduces LUTs by 1,174 and adds 1,005 FFs,
because replacing some block-ROM layouts also removes associated logic.
These are measured complete-design changes, not a general promise that LUT
memory always reduces LUT count.

The 5/8/3 three-slot candidate improves this further: **18.5 tiles = 11
Conv3-weight tiles + 4 FC1-weight tiles + 3.5 activation tiles**. Its third
image slot costs only half a tile: input and Pool2 still use one tile each,
while Pool1 uses one RAMB36 plus one RAMB18. Narrower Conv3 saves 3.5 tiles,
so the net saving relative to the compact two-slot design is three tiles.
The complete top also saves another 3,437 LUTs.

Against the original historical-fixture row, this is 64.08% fewer BRAM tiles,
21.90% fewer LUTs, 8.46% more FFs, and unchanged DSP count. Its resource-bound
100 MHz chip rate increases 103.80%, while first-image latency increases
16.21% (78.72 to 91.48 microseconds). The measured interval remains 41.76
microseconds. The respective limits are 106 copies from LUTs, 145 from BRAM,
246 from FFs, 204 from DSPs, 425 from LUT-memory capacity, and 138 from
CARRY8; the mux limits are higher. Thus LUTs remain the limiting resource.

The two-image compatibility regression passes at 8/8/8 with 4,176-cycle
completion spacing. Eight-image runs also pass at P=4 (15,303 first-image
cycles; 8,209-cycle intervals) and P=16 (5,570 first-image cycles; 4,176-cycle
intervals), using three slots and 8/8/8 factors. These P=4/P=16 points are
functional/scheduling checks, not resource or timing measurements.

### Pre-pull full-range INT8 controls

These use seed 104729 and weights in [-128,127], matched between original
and optimized RTL. They are synthetic robustness controls, not trained-model
accuracy or worst-case area bounds. Conv1's original weight ROM grows from
two to four BRAM tiles with these values, explaining the baseline's 53.5 tiles.

| Design | First / interval cycles | LUT | FF | BRAM | DSP | WNS ns | Critical ns | Est. MHz | Copies / limit | Chip images/s at 100 MHz | Chip images/s at est. Fmax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original pair, full-range weights | 7872 / 4175 | 20,900 | 12,929 | 53.5 | 60 | +3.380 | 6.620 | 151.06 | 50 / BRAM | 1,197,605 | 1,809,071 |
| Compact two-slot, full-range weights | 7873 / 4176 | 23,603 | 14,765 | 21.5 | 60 | +4.067 | 5.933 | 168.55 | 73 / LUT | 1,748,084 | 2,946,375 |
| Narrow tail, full-range weights | 9148 / 4176 | 20,169 | 14,721 | 18.5 | 60 | +4.067 | 5.933 | 168.55 | 85 / LUT | 2,035,441 | 3,430,711 |

Compared with this matched baseline, the three-slot candidate saves 65.42%
of BRAM and raises the 100 MHz resource-bound rate by 69.96% (1.198 to 2.035
million images/s). Its 85-copy limit comes from LUTs. The historical fixture
suggested 106 copies: using only that fixture would overstate replication
capacity for the full-range model. The same architectural choice wins in both
measured fixture sets, but its numerical benefit depends on model contents.
These rows precede upstream's multiply-by-one specialization; the merged
revision is benchmarked separately.

### First-image stage accounting

These exclusive cycle counts come from the one-image test's state/event trace
for K_PAR=5/8/3. Conv2 overlaps Conv1, so its column records only the residual
time after Conv1 drains. Pooling is fused and has no standalone pass. Conv3
includes post-processing drain; start/control overhead is separate. Each row
sums exactly to Total. Slot depth does not change an isolated first image.

| P | Conv1 + Pool1 | Pool1 standalone | Conv2 residual + Pool2 | Pool2 standalone | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8,095 | 0 | 2,794 | 0 | 4,163 | 2,532 | 264 | 5 | 17,853 |
| 8 | 4,175 | 0 | 1,368 | 0 | 2,088 | 1,332 | 180 | 5 | 9,148 |
| 16 | 4,175 | 0 | 124 | 0 | 1,118 | 732 | 96 | 5 | 6,250 |

At P=8 with 8/8/8, the corresponding Conv3 contribution is 813 cycles and
Total is 7,873; the other contributions are unchanged. At 100 MHz those two
first-image latencies are 91.48 and 78.73 microseconds, respectively, while
the measured sustained 4,176-cycle interval is 41.76 microseconds for both
when enough image slots are provided.

## Verification and reproduction

The independent Python model generates a distinct input and golden Pool1,
Pool2, and logit tensor for every image. The stream test checks every pooled
write, tensor length, all ten logits, predicted class, result ID/order,
complete drain, occupancy, and cross-image Conv1/Conv2 overlap. It exercises
non-power-of-two slot wraparound, input bubbles, long output stalls, and reset
while images are active. Hardware simulation assertions check slot ownership
and Pool1 watermark/address bounds.

| Check | Result | Retained evidence under `benchmark_results/lenet_stream_27907eb/local/` |
|---|---|---|
| 100 images, P=8, 5/8/3, three slots | Every tensor/logit passes; all 99 gaps exactly 4,176 cycles | `p8_k5_8_3_s3_m2_n100_stall0_reset0_pack1_wsmall/simulation.log` |
| Input stalls, long result stalls, mid-flight reset | Pass; IDs restart after reset and held outputs/class remain stable | `p8_k5_8_3_s3_m2_n12_stall1_reset1_pack1_wsmall/simulation.log` |
| Full-range weights, 12 images, 8/8/8 and 5/8/3 | Both pass at 4,176-cycle gaps | `random8_stream/simulation.log`, `p8_k5_8_3_s3_m2_n12_stall0_reset0_pack1_w8/simulation.log` |
| Old controller, full-range weights, two images | Pass; measured 4,175-cycle pair spacing | `lenet_random8_old_pair_check.log` |
| Memory policies 0/1, separate banks, eight images each | Both pass at 4,176-cycle gaps | `p8_k8_8_8_s2_m{0,1}_n8_stall0_reset0_pack0_wsmall/simulation.log` |
| Other lane counts | P=4/P=16 multi-image passes; P=1/P=2 single-image passes | `streams_snapshot/`, `lenet_small_p_regression.log` |
| Existing two-image interface | Pass with new controller | `lenet_legacy_pair_check.log` |
| PNG runner, four images and legacy pair | Independent ROM-decoding reference passes, including 5/8/3 | `lenet_custom_tail3_check.log`, `lenet_custom_pair_check.log` |
| Lossless ROM repacking | Target-ROM comparison and roundtrip pass for all ten files | `repack_validation.txt` |

The unified accelerator top also elaborates with the changed module interface.
No unified-top resource measurement is inferred from these direct LeNet runs.

The stream test was repeated with the trained weights on real MNIST test images, checking the
same pooled maps and logits. All five runs pass:

| P, K_PAR, slots | Images | First / interval cycles |
|---|---:|---:|
| 8, 5/8/3, three | 100 | 9,148 / 4,176 |
| 8, 5/8/3, three, with stalls and a mid-flight reset | 12 | 9,148 / varies with the stalls |
| 8, 8/8/8, two | 12 | 7,873 / 4,176 |
| 4, 8/8/8, three | 8 | 15,303 / 8,209 |
| 16, 8/8/8, three | 8 | 5,570 / 4,176 |

Examples from the repository root:

```bash
# Trained weights: 100 MNIST test images, then stalls and a reset.
TRAINED=1 C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 \
  bash system_verilog/scripts/run_lenet_stream.sh 8 8 3 100 2 0 0
TRAINED=1 C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 \
  bash system_verilog/scripts/run_lenet_stream.sh 8 8 3 12 2 1 1

# Saturated stream, three slots, narrow tail.
C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 \
  bash system_verilog/scripts/run_lenet_stream.sh 8 8 3 100 2 0 0

# Input bubbles, 12,000-cycle output stalls, and mid-flight reset.
C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 \
  bash system_verilog/scripts/run_lenet_stream.sh 8 8 3 12 2 1 1

# Full-width random INT8 weights, rather than the historical small fixture.
WEIGHT_BITS=8 bash system_verilog/scripts/run_lenet_stream.sh 8 8 2 12 2 0 0

# Existing deterministic full-top golden and explicit ROM snapshots.
K_PAR=8 system_verilog/scripts/prepare_sweep.sh 8
```

Runner arguments are P, common K_PAR, slots, number of images, memory policy,
stall enable, and reset-test enable. Per-layer factors are environment overrides.
`PACK_ACTIVATIONS=0` selects separate banks for controlled comparison.
Artifacts default to `/tmp/lenet_stream_results`; set `RESULT_DIR` to retain
runs elsewhere. `SKIP_GENERATE=1` requires compatible already-generated vectors.
Vector generation writes common `system_verilog/mem/lenet` files: do not run two
vector generators concurrently. By default this script generates
random weights and images. `TRAINED=1` uses the trained weights and the first MNIST test
images instead, for any number of images; more than four downloads the MNIST test files. The trained model's MNIST accuracy is
[at the top of this guide](#trained-weights-and-the-image-pipeline-runner).

Full-top synthesis keeps the existing CLI and adds optional environment
controls, all recorded in `generics.txt`:

```bash
export LENET_IMAGE_SLOTS=2 LENET_MEMORY_OPT=2 LENET_PACK_ACTIVATIONS=1
export LENET_OUTPUT_BACKPRESSURE=1
mkdir -p out
vivado -mode batch -log out/vivado.log -journal out/vivado.jou \
  -source system_verilog/vivado/benchmark_module_synth.tcl \
  -tclargs xcu250-figd2104-2L-e lenet 8 10.0 out 8 1
```

Run the preparation command first and create `out`. For 5/8/3, prepare with
matching C1/C2/C3 environment values, set three slots, and append `5 8 3` to
Tcl arguments. Every benchmark synthesizes the complete `lenet` top directly;
no module extrapolation is used. Keep actual source archives, ROMs, utilization
hierarchies, timing reports, checkpoints, logs, and test transcripts.

### Existing custom-image runner

`run_lenet_image.sh` now accepts any positive number of image paths, and its
RTL testbench uses `input_ready` plus the result handshake to recycle slots.
The Python validator checks every image against the exported integer ROMs.
It uses the trained model's P=8 packing and shifts 6/9/9/9:

```bash
bash system_verilog/scripts/run_lenet_image.sh digit-A.png digit-B.png digit-C.png
```

`LENET_ROM_DIR` can select compatible ROMs. A four-PNG regression with a
separately generated random ROM fixture passed the independent integer
validator at 10,323 first-image cycles and 6,112 cycles between every result.
That test validates the application path, not classification accuracy of the
random fixture. Existing single/two-image usage remains supported.

To use the 5/8/3 configuration with an existing trained P=8 model, **repack
the ROMs first**. Changing RTL factors alone makes the weight layout wrong.
The new repacker preserves every useful INT8 weight and copies all INT32
bias and FC files; it requires neither PyTorch nor retraining:

```bash
python3 system_verilog/python/weight_gen/repack_lenet_roms.py \
  --source system_verilog/mem/lenet/trained/p8_k5 \
  --out system_verilog/mem/lenet/trained/p8_k5_8_3 \
  --p 8 --source-kpar 5 --c1-kpar 5 --c2-kpar 8 --c3-kpar 3

LENET_ROM_DIR=system_verilog/mem/lenet/trained/p8_k5_8_3 \
LENET_IMAGE_SLOTS=3 C1_K_PAR=5 C2_K_PAR=8 C3_K_PAR=3 \
  bash system_verilog/scripts/run_lenet_image.sh digit-A.png digit-B.png digit-C.png
```

The source factors must describe the source files. Per-layer source-factor
overrides are available for already mixed layouts. P and quantization stay
unchanged. Repacking the full-range random 8/8/8 fixture to 5/8/3 reproduced
all ten independently generated target files byte-for-byte. The extended
PNG runner then checked four images against its independent ROM-decoding
integer reference: first latency 9,148 cycles, every interval 4,176 cycles.
These tests used the shifts 0/2/4/3 of an earlier trained model; the current model uses 6/9/9/9.

RTL P/K defaults remain compatible with existing ROM packing. Optimized
factors are explicit parameters; memory mapping and continuous scheduling
are enabled by the new implementation. The trained-model runner defaults
to P=8, factors 5/8/3, and three slots.

## Benchmark provenance

Fresh baseline source archive SHA-256:
`5366e793a3e3326565c102542a84c4d1d04c787f761c901d798c5ed6eccd5782`.

Pre-pull streaming RTL synthesis archive SHA-256:
`853649ac832c9d59fd38cea27a0ea613777dc4333a187feebfd6a5ba9a5ff265`.
The first sweep uses that archived RTL; the later post-pull runs use separate
archives incorporating upstream changes. No credentials are included in these artifacts.

The initial pre-pull sweep is isolated under
`~/Hardware-Project-lenet-stream-27907eb/`, and local artifacts are retained in
`../benchmark_results/lenet_stream_27907eb/` (ignored by Git). The baseline is a
fresh full-top run, not a reused historical row. Each point retains a checkpoint,
flat/hierarchical utilization, timing, clock/high-fanout reports, vectorless
power, generics where supported, and Vivado logs. Vectorless power is an
estimate, not measured board power.

The deterministic fixture matches the historical comparison. Because its
weights repeat along the reduction index, it is insufficient by itself to
judge LUT-ROM implementation cost. Additional matched old/new controls use
`gen_lenet_golden.py --p 8 --kpar 8 --seed 104729 --weight-bits 8`, with each
weight drawn from the full signed INT8 range. Their source topology and
numerical precision are unchanged, but the fixture is not a trained model.
Do not mix a random-fixture row with a deterministic-fixture baseline when
calculating percentage improvement.

The summary tool `python/summarize_lenet_stream.py` consumes a JSON list of
report directories, first-image cycles, completion intervals, and interval
provenance, then emits the resource limits and throughput arithmetic. This
makes the whole-chip objective reproducible instead of treating reduced BRAM
as sufficient evidence of a win.

The post-pull sweep uses `~/Hardware-Project-lenet-stream-5758b98/` on the VM
and `../benchmark_results/lenet_stream_5758b98/` locally. `comparison.json`
records interval provenance, `derived.json` records every resource limit,
and `source_archives.json` records exact source hashes. `baseline/` and
`stream/` hold the complete full-top reports and checkpoints; `local/` holds
the repeated merged-source regressions. The baseline is a clean archive of
`5758b98`, while the streaming archive includes the working-tree RTL changes.
The generator move to `python/weight_gen/` and memory move to `mem/lenet/`
are retained. Six textual conflicts were resolved by combining those paths
with the new streaming interfaces and checks. Work remains uncommitted, with
the pre-pull stash retained as a recovery copy.

## Literature and attribution

1. Xiaofan Zhang, Junsong Wang, Chao Zhu, Yonghua Lin, Jinjun Xiong, Wen-Mei Hwu,
   Deming Chen. **DNNBuilder: An Automated Tool for Building High-Performance
   DNN Hardware Accelerators for FPGAs**, ICCAD 2018.
   [Primary abstract and metadata](https://research.ibm.com/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas).
   Fine-grained pipelining and resource allocation motivate overlap. Only the
   primary abstract/metadata were reliably inspected here; its speedups are
   not used as numerical predictions.
2. Hyeong-Ju Kang. **AoCStream: All-on-Chip CNN Accelerator With Stream-Based
   Line-Buffer Architecture**, FPGA 2023 poster, 2022 preprint.
   [Full text](https://arxiv.org/abs/2212.11438). Architecture sections inspected.
   Dedicated streaming stages and bounded row storage support the approach.
   This implementation retains pooled frame regions and is not a reproduction
   of AoCStream's line-buffer-only interlayer architecture or pruning.
3. Mairin Kroes, Lucian Petrica, Sorin Cotofana, Michaela Blott.
   **Evolutionary Bin Packing for Memory-Efficient Dataflow Inference
   Acceleration on FPGA**, GECCO 2020.
   [Full text](https://arxiv.org/abs/2003.12449),
   [published record](https://doi.org/10.1145/3377930.3389808).
   Memory-shape and port-limit discussion inspected. The concrete sharing and
   LUT policy here are engineering adaptations, not its evolutionary mapper.
4. Lucian Petrica, Tobias Alonso, Mairin Kroes, Nicholas Fraser, Sorin Cotofana,
   Michaela Blott. **Memory-Efficient Dataflow Inference for Deep CNNs on FPGA**,
   FPT 2020. [Full text](https://arxiv.org/abs/2011.07317).
   FCMP architecture and implementation sections inspected. It packs parameter
   buffers and uses faster memory clocks plus FIFOs; some large implementations
   lose throughput to timing. This work adopts the memory-efficiency objective
   while deferring multipumping.
5. Michaela Blott, Thomas B. Preußer, Nicholas J. Fraser, Giulio Gambardella,
   Kenneth O'Brien, Yaman Umuroglu, Miriam Leeser, Kees Vissers.
   **FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of
   Quantized Neural Networks**, ACM TRETS 2018.
   [Preprint full text](https://arxiv.org/abs/1809.04570),
   [published DOI](https://doi.org/10.1145/3242897).
   Resource-model and per-layer balancing sections inspected. Motivates
   choosing tail width against the throughput bottleneck and accounting for
   BRAM fragmentation. No FINN-generated implementation is used.
6. AMD. **UltraScale Architecture Memory Resources User Guide, UG573**.
   [Block RAM configurations](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary).
   Primary specification for fixed BRAM width/depth and simple-dual-port access.

Paper platforms, precisions, model sizes, and evaluation stages differ from
this RTL. The architectural mechanisms are transferable; their headline
performance and power figures are not used to predict our results.
