# LeNet RTL Optimization Plan

The continuous-stream controller, packed image slots, measured memory-policy
comparisons, and current design decisions are documented in
[docs/models/lenet.md](../models/lenet.md).
The experiments below retain their historical configuration and measurements.

## Scope

This plan targets the repository's signed-INT8 LeNet inference path:

```text
32x32x1
  -> Conv1 5x5x1x6 -> ReLU -> 2x2 max-pool
  -> Conv2 5x5x6x16 -> ReLU -> 2x2 max-pool
  -> Conv3 5x5x16x120 -> ReLU
  -> FC 120x84 -> ReLU -> FC 84x10
```

The recommendations are based on the current RTL in `system_verilog/rtl/lenet.sv`,
`convLayer.sv`, `matmul_v2.sv`, `mac_array.sv`, `poolWrapper.sv`, and
`mlp_core.sv`, and on the measured results in `docs/benchmarks/baseline.md`.
The primary objectives are lower end-to-end latency, timing closure at 100 MHz,
and better performance per LUT/DSP/BRAM. A numerical change is not considered
correct merely because one deterministic test vector still passes; it must also
be evaluated for model accuracy.

## Quick wins (obvious, trivial, bit-exact)

> [!IMPORTANT]
> Priorities 1–5 and the Conv1/Conv2 pipelining are **already implemented and
> benchmarked** (see the status line in each section and
> `docs/benchmarks/lenet.md`). The items below are the cheap changes that
> are still open. Each one is bit-exact, costs 0–2 cycles, and can be measured
> with one synthesis run. The same issues appear in the transformers. See
> `Transformer_Optimizations.md` (T2, T4, T8).

Reference point: Priorities 4 + 5, `K_PAR=5`, `LINE_BUF=1`. At `P=8`: 16,611 LUT,
48.5 BRAM, **60 DSP**, WNS +4.067 ns. At `P=16`: 25,881 LUT, 50 BRAM, **102 DSP**,
WNS **−1.944 ns** (misses 100 MHz). **BRAM limits replication at every P.**

| ID | Change | Where | Evidence | Expected effect | Cycle cost | Status |
|---|---|---|---|---|---|---|
| **Q1** | Move tiny bias memories (and other shallow, wide RAMs) from forced BRAM to LUTRAM | [bram.sv:14](../../system_verilog/rtl/bram.sv#L14) (`ram_style="block"` on everything); `convLayer.u_biases`, `mlp_core.u_bias` | Priority 3, `P=16` hierarchical report: `conv3.u_biases` = **7.5 BRAM** and `fc1.u_bias` = **6.5 BRAM** for fewer than 200 biases | Roughly −10 to −14 BRAM at `P=16`. BRAM is the replication limit, so more copies fit | 0 | ☐ |
| **Q2** | Specialize `post_proc` for `mult==1` (and `shift==0`): skip the multiply and do saturation only | [post_proc.sv:50](../../system_verilog/rtl/post_proc.sv#L50); instances in [lenet.sv:218-289](../../system_verilog/rtl/lenet.sv#L218-L289) all pass `mult=17'sd1`, `shift=0` | `docs/benchmarks/lenet.md`: "DSPs are the `post_proc` requantization multipliers". `c1/c2/c3_post_proc` and `fc1.u_post` use 32 DSPs each at `P=16`, all doing `x*1` | DSP 60 → ~0 at `P=8`, 102 → ~0 at `P=16`, plus fewer LUTs/FFs from the rounding logic | 0 (or −1 if a stage is dropped) | ☐ |
| **Q3** | Pipeline the class-selection loop (`best_logit`/`best_class`): register the FC2 group, then a 2-level max tree; on ties the lower index wins | [lenet.sv:429-450](../../system_verilog/rtl/lenet.sv#L429-L450) | Worst path at every `P>=4`. At `P=16`: 46 logic levels, 11.8 ns, the only reason 100 MHz is missed | `P=16` should meet 100 MHz, and `P=8` gains slack | +1–2 cycles | ☐ |
| **Q4** | Feed Conv3 directly from RAM (no line buffer) via a per-layer `LINE_BUF` | `convLayer` Conv3 instance | Priority 3: the Conv3 window is 3,200 bits of registers with only one output position, so nothing is reused | About −3.5k FF and −1k LUT | ~0 | ☐ |

Do Q2 → Q1 → Q3 → Q4, one commit each. After each one, rerun `tb_lenet` (bit-exact
logits) and synthesize the same `P` points. Record the results in
`docs/benchmarks/lenet.md` with deltas against the previous row.

## What the baseline says

At `P=16`, LeNet takes 40,876 cycles. Conv1 and Conv2 dominate:

| Stage | Cycles | Share |
|---|---:|---:|
| Conv1 | 20,394 | 49.9% |
| Conv2 | 15,110 | 37.0% |
| Conv3 | 3,211 | 7.9% |
| Pool1 + Pool2 | 1,328 | 3.2% |
| FC1 + FC2 + control | 833 | 2.0% |

The existing sweep also shows that simply increasing `P` is no longer useful:

| P | Cycles | LUT | FF | BRAM tiles | DSP | Estimated Fmax |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 117,870 | 5,280 | 4,056 | 33.0 | 33 | 123.44 MHz |
| 8 | 59,510 | 9,151 | 6,825 | 40.5 | 64 | 93.84 MHz |
| 16 | 40,876 | 16,163 | 11,813 | 50.5 | 128 | 52.21 MHz |
| 32 | 38,916 | 29,912 | 22,239 | 70.0 | 256 | 27.49 MHz |

These are post-synthesis, pre-route estimates, not achieved board clocks. On
the current architecture, `P=8` has the lowest estimated latency after the
frequency penalty is included. `P=32` reduces the cycle count by only 4.8%
relative to `P=16`, while roughly doubling DSPs and badly degrading timing.

The cause is structural. `P` only parallelizes output channels; it does not
parallelize the reduction over kernel positions and input channels. Conv1 has
only six output channels and therefore cannot use more than six output lanes.
Conv2 has 16. Its reduction loops remain serial:

- Conv1: `K = 5*5*1 = 25` terms per output.
- Conv2: `K = 5*5*6 = 150` terms per output.
- Conv3: `K = 5*5*16 = 400` terms per output.

The current `matmul_v2` consumes one reduction term per cycle and broadcasts
one activation to `P` output-channel MACs. Optimizing that serial reduction is
more valuable than widening `P` again.

## Priority 0: establish a trustworthy baseline

Before changing the datapath:

1. Preserve the current bit-exact end-to-end test for every supported `P`.
2. Add several nontrivial random layer tests, not only the generated end-to-end
   vector. Check Conv1, pool/repacking, Conv2, Conv3, and both FC layers.
3. Assert every generated activation address, weight address, group address,
   and valid-lane count is in range.
4. Save the Vivado critical-path hierarchy for each baseline point. The current
   WNS proves a timing problem exists, but does not identify its path.
5. Record cycles, LUT, FF, BRAM, DSP, WNS, and post-route Fmax under the same
   part, constraint, Vivado version, weights, and test vectors.

There is a layout issue worth testing explicitly. Pooling stores one packed row
per spatial position and channel group, while convolution requests scalar HWC
addresses. For a tensor such as `14x14x6` at `P=16`, spatial-group packing and
compact scalar packing are not the same layout. Add an address-map test that
writes unique values to every `(y,x,c)` and proves that Conv2 reads the intended
value. Deterministic weights or zeros can hide a packing error.

## Priority 1: replace expensive address arithmetic with counters

**Status:** implemented and benchmarked. See `docs/benchmarks/lenet.md`,
"Priority 1".

### Current issue

`convLayer.sv` decodes every logical matrix address using several `/` and `%`
operations on `integer` temporaries. `lenet.sv` and `mlp_core.sv` also derive
row/lane addresses with `/P` and `%P`. Constant division can sometimes be
optimized well, but the wide arithmetic and resulting mux logic should not be
assumed cheap, especially because timing already fails from `P=8` upward.

### Change

Use nested, explicitly sized counters:

```text
out_y -> out_x -> output_group -> kernel_y -> kernel_x -> input_channel
```

Maintain addresses incrementally:

- Increment `input_channel` by one.
- At the end of a channel group, advance `kernel_x`.
- At the end of a kernel row, add the input-row stride.
- At the end of a window, advance the output column.
- Use bit slicing for row/lane selection only when the lane count is a power of
  two; otherwise use a small rollover counter.

Register the generated activation and weight addresses before the synchronous
RAMs. Use the minimum counter width derived from the actual bound instead of
16- or 32-bit general-purpose arithmetic.

### Expected effect

The main expected benefit is higher Fmax and lower LUT/mux cost, not fewer
algorithmic MAC cycles. It is also a prerequisite for a clean sliding-window
generator. Confirm the effect from the timing report; do not claim it from RTL
inspection alone.

## Priority 2: add reduction parallelism (`K_PAR`)

**Status:** implemented (`mac_tree_array.sv`, `K_PAR`, per-layer `C*_K_PAR`) and
benchmarked. See `docs/benchmarks/lenet.md`, "Priority 2".

### Why

Create a second parallelism dimension independent of output lanes:

```systemverilog
parameter int P_OUT = 8;  // simultaneous output channels
parameter int K_PAR = 5;  // simultaneous reduction terms
```

The idealized dense-convolution cycle count is

```text
M * ceil(N / P_OUT) * ceil(K / K_PAR)
```

where `M` is the number of output positions, `N` is the number of output
channels, and `K` is `kernel_h*kernel_w*input_channels`. This excludes pipeline
fill/drain, RAM latency, controller transitions, and stalls.

### RTL shape

- Read `K_PAR` activations and `P_OUT*K_PAR` weights per cycle.
- Form `P_OUT*K_PAR` INT8 products.
- Reduce each output lane's `K_PAR` products with a pipelined adder tree.
- Accumulate the tree result in one INT32 partial sum per output lane.
- Define exact product, tree, and accumulator widths from worst-case bounds.
- Preserve the current rounding and saturation behavior at layer boundaries.

For signed INT8 operands, one product can have magnitude up to 16,384. A safe
accumulator analysis must cover the largest reduction (`K=400`) plus bias;
do not narrow the existing 32-bit accumulator without proving the complete
range, including quantization scales.

### Starting sweep

Use small factors first:

| Layer | Useful `P_OUT` candidates | Useful `K_PAR` candidates | Reason |
|---|---|---|---|
| Conv1 | 6 | 1, 5 | Six outputs; 25-term reduction factors cleanly by five. |
| Conv2 | 8, 16 | 1, 2, 3, 5, 6 | Dominant 150-term reduction; watch memory ports and DSPs. |
| Conv3 | 8, 16 | 1, 2, 4, 5 | More reduction work but only one output position. |
| FC1 | 4, 8 | 1, 2, 4 | Small fraction of total latency. |
| FC2 | 5, 10 | 1, 2 | Optimize only after convolutions. |

`K_PAR=5` is a good architectural experiment, not a promised optimum. The
multiplier count grows approximately as `P_OUT*K_PAR`, and the weight memory
must actually deliver that many values per cycle. Replicating a ROM merely to
create ports can erase the benefit.

## Priority 3: line buffers and a sliding 5x5 window

The on-the-fly im2col logic avoids materializing a large im2col matrix, which is
good, but it repeatedly rereads overlapping input pixels. Adjacent stride-one
5x5 windows share 20 of 25 positions.

Use a row-stationary-inspired front end:

```text
activation stream
  -> four line buffers + current row
  -> 5x5 window registers
  -> K_PAR activation lanes
  -> MAC array
```

For a new output column, shift the window and read only the new rightmost
column. This reduces activation-buffer traffic and, more importantly, supplies
multiple activation values to `K_PAR` without demanding many random RAM ports.
Weights should be widened or banked in the same reduction order.

The line buffer alone may not reduce cycles in the current one-term-per-cycle
engine. Its performance value appears when paired with `K_PAR`, a streaming
pipeline, or both. Its independent value is simpler address generation and
less activation-memory traffic.

This is an adaptation of Eyeriss's reuse principle, not a claim that this small
RTL implements the complete Eyeriss row-stationary architecture.

**Status:** implemented as `conv_line_buffer.sv` (`lenet` parameter
`LINE_BUF=1`, the default), together with removal of the per-output `ROW`
bubble in `matmul_v2` (`STREAM_ROWS`). Measurements and trade-offs are in
`docs/benchmarks/lenet.md`, section "Priority 3".

## Priority 4: fuse Conv -> requantize -> ReLU -> pool

**Status:** implemented as `pool_stream.sv` (commit `60612eb`) and benchmarked
together with Priority 5. See `docs/benchmarks/lenet.md`, "Priorities 4 + 5".
The stage-3 overlap is covered in the PIPELINING section below.

The current controller completes an entire convolution, writes it to ping RAM,
then performs pooling as a separate pass into pong RAM. Instead, stream valid
convolution results through post-processing and ReLU into a two-row pooling
buffer. Once both source rows and columns are present, emit the pooled value.

```text
Conv output -> bias/requantize/ReLU -> 2-row pooling buffer -> next layer
```

Potential benefits:

- Hide most or all of the measured 1,328 pooling cycles at `P=16`.
- Eliminate one full intermediate activation write/read round trip.
- Reduce ping/pong storage or allow smaller tile buffers.
- Start the next stage earlier if it can accept tiles or rows.

This requires ready/valid back-pressure, explicit pipeline drain handling, and
enough buffering to prevent the convolution producer from overwriting data.
Implement fusion only after the standalone convolution address order is
well-defined and tested.

Full Conv1-to-Conv2 streaming is more complicated than fusing pooling because a
Conv2 window needs five pooled rows. A staged approach is safer:

1. Fuse ReLU and pool while retaining a complete pooled map.
2. Replace the complete map with five Conv2 input line buffers.
3. Overlap Conv1/pool1 production with Conv2 consumption.

Fused-layer accelerator research supports the data-movement idea, but reported
VGG results are not a predicted LeNet speedup.

## Priority 5: stop carrying invalid lanes

**Status:** option A (layer-local widths) is implemented. See
`docs/benchmarks/lenet.md`, "Priorities 4 + 5".

At `P=16`, Conv1 produces only six valid channels, yet activation rows and much
of the downstream wiring are 16 lanes wide. Masks preserve correctness at the
generic interfaces, but they do not recover the wasted BRAM bits, routing, or
MAC lanes.

There are two practical designs:

### A. Layer-local physical widths

Use `P_C1=6`, `P_C2=8 or 16`, and a separate internal width for later layers.
Keep `(spatial_position, channel_group)` as the explicit memory layout, and add
small, tested width converters only at boundaries. This is simple for pooling
because all channels of one spatial position remain together.

### B. Dense stream compaction

Remove invalid lanes at the producer and pack valid values consecutively into
the next buffer. This can reduce row count as well as row width, but pooling
then needs an address generator or repacker that reconstructs `(y,x,c)`.

For this LeNet, layer-local widths are the safer first experiment. Do not merely
delete masks from the external interface: the final class count is ten and
partial groups still require an unambiguous valid count. Keep validity at true
variable-width boundaries while removing dead internal lanes by construction.

## Priority 6: share or rebalance the MAC hardware

`lenet.sv` instantiates three convolution engines and two FC engines. Each owns
a separate `P`-wide MAC array, but the top-level FSM runs the five layers
sequentially. Consequently, most MAC hardware is idle at any instant.

Two alternatives should be compared:

### Area-first: one reusable engine

Use one configurable `(P_OUT,K_PAR)` MAC engine with per-layer descriptors and
separate or bank-selected weight ROMs. Pooling and post-processing can remain
small side units. This should reduce duplicated DSPs, accumulators, controllers,
and wide routing, at the cost of memory muxing and a more complex scheduler.

### Latency-first: heterogeneous dedicated engines

Keep layer-specific blocks but allocate resources according to measured work:
give Conv1 and Conv2 reduction parallelism, narrow their unused output lanes,
and keep Conv3/FC engines smaller. A fully streaming pipeline can then overlap
layers across an image or across successive images.

For single-image latency, a shared engine is often attractive because the
baseline is already sequential. For sustained multi-image throughput, dedicated
streaming stages may win. Report both latency and images/s; they answer different
questions.

## Priority 7: improve the fixed-point implementation

The design already uses INT8 operands and INT32 accumulation, so "quantize to
INT8" is not a new optimization. The current LeNet path uses identity
requantization (`MULT=1`, `SHIFT=0`) even though `post_proc` still contains a
17x32-bit product per lane.

> [!TIP]
> **Quick win Q2. Not yet done.** All LeNet DSPs are these identity multipliers.

First specialize compile-time identity cases:

- For `MULT=1, SHIFT=0`, bypass the multiplier and perform only saturation.
- For power-of-two scales, use a rounded arithmetic shift.
- For general scales, retain the pipelined integer multiplier.

Then, only with retraining or quantization-aware training, explore lower
precision:

- INT4 weights with INT8 activations.
- Per-output-channel weight scales.
- Narrower accumulators proven from per-layer ranges.
- Binary/ternary variants only as a separate model-quality experiment.

The deterministic RTL golden proves arithmetic equivalence for selected inputs;
it does not establish MNIST accuracy. For any precision change, measure full
test-set accuracy and compare logits around decision boundaries.

## Priority 8: sparsity only after measuring it

LeNet currently uses dense convolution scheduling. A tested bitmap scheduler
skipped only all-zero `K_PAR` chunks, not individual zero values or zero
weights. That experiment has been removed from the current RTL.

In the historical two-image random RTL fixture at `P=8, K_PAR=5/5/5`, both
modes matched Python pool maps and logits. Dense and experimental bitmap modes
both took 10,322 cycles for the first image and 6,111 cycles between
completions. These are historical simulation results, not measurements of an
available sparse mode or trained-model speedup. No sparse synthesis comparison
was made.

Recommended experiment:

1. Measure weight sparsity per layer and post-ReLU activation sparsity over the
   MNIST test set.
2. Prune and retrain to a target accuracy.
3. Prefer block- or channel-structured sparsity for simple FPGA addressing.
4. Compare index/storage overhead and load imbalance with dense execution.
5. Enable sparse scheduling only where net cycles, BRAM, or energy improve.

SCNN and EIE show that compressed sparsity can be valuable, but their results
come from much larger sparse networks and custom dataflows. They are evidence
for the mechanism, not a speedup prediction for this small LeNet.

**Early model baseline (29 October 2026, since replaced):** a script that has been removed
trained the RTL-shaped quantized network on 15,000 MNIST images and measured
93.71% accuracy on all 10,000 test images. After INT8 rounding, C1/C2/C3/FC1/FC2
weights are 49.3%/52.2%/52.4%/51.9%/51.4% zero. On the test set, output
activations after C1/C2/C3/FC1 are 63.6%/23.1%/44.2%/47.1% zero. These are
opportunities to investigate, not measured savings for the trained model.
The pre-existing standalone `matmul_v2.ZERO_SKIP` compressed-list mode remains
separate from LeNet's dense convolution path. The current model is trained in FP32 and converted to INT8
afterwards; see `system_verilog/README.md`.

## PIPELINING

**Status:** implemented (commit `7e3443e`, "pipelining into 3 stage"). See
`docs/benchmarks/lenet.md`, "Pipeline: overlap Conv1 and Conv2".

### Why this schedule

Conv1 and Conv2 already have separate physical engines. Waiting for Conv1 to
finish its entire image before starting Conv2 left one engine idle. The
fine-grained layer pipeline in [DNNBuilder (ICCAD 2018)](https://d3ccyth396mz21.cloudfront.net/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas)
and the dedicated streaming layer blocks in [AoCStream (FPGA 2023)](https://arxiv.org/abs/2212.11438)
motivate keeping both engines busy. These papers establish the architectural
idea; their reported speedups are not used as LeNet predictions.

### What the implemented RTL does

1. **Row-level overlap within an image.** `lenet` starts Conv2 when Conv1
   starts. Pool1 writes rows in raster order to a RAM with an independent
   Conv2 read port. A per-image committed-row watermark gates Conv2's
   line-buffer prefetcher: row `r` can be read only after its Pool1 write.
   This avoids reading stale values from the previous image.
2. **Two images in flight.** Input, Pool1, and Pool2 each have two banks.
   While Conv2 reads A's Pool1 bank, Conv1 writes B's Pool1 bank. When A's
   Conv2/Pool2 drains, Conv2 switches to B and the Conv3→FC tail processes
   A from its own Pool2 bank. The tail processes B after A. Banks are selected
   per stage, so B cannot overwrite A's data.
3. **Admission and output order.** Load A and pulse `start`; load B into the
   free input bank while A runs and pulse `start` again. The first `done`
   returns A's logits; the second returns B's. One second image may be
   queued. This is a two-image experiment, not an arbitrary-depth queue.

The current design retains complete Pool1/Pool2 maps. It does not implement
DNNBuilder's column cache or AoCStream's smallest line-buffer-only interlayer
storage. Buffer banks and separate ports can raise BRAM use; synthesis is the
next measurement, not assumed here.

### Measured simulation results

`bash system_verilog/scripts/run_lenet_pipeline.sh 8 5` checks two distinct images
against separate Python goldens, including every Pool1/Pool2 row and all ten
logits. It also asserts that Conv1 processes B while Conv2 processes A.

| P, K_PAR=5 | Old latency/image | First-image latency | A→B completion spacing | Cross-image Conv1/Conv2 overlap |
|---:|---:|---:|---:|---:|
| 4 | 25,617 | 20,202 | 12,208 | 6,790 cycles |
| 8 | 13,066 | 10,322 | 6,111 | 3,364 cycles |
| 16 | 8,797 | 6,053 | 4,175 | 364 cycles |

Both images pass at all three points. The A→B number is a measured two-image
completion spacing, not a proven steady-state initiation interval. Full
command, buffer details, and cycle definitions are in
[docs/benchmarks/lenet.md](../benchmarks/lenet.md#pipeline-overlap-conv1-and-conv2).

For `P=8`, two old-design serial inferences take `2 × 13,066 = 26,132`
compute cycles. Two images through the new pipeline finish `10,322 + 6,111 =
16,433` cycles after the first start: **9,699 fewer cycles (37.1%)**. Against
two serial runs of the new single-image path (`2 × 10,322 = 20,644`), the
two-image overlap saves **4,211 cycles (20.4%)**. The serial references omit
host input-loading time; the measured two-image interval includes loading the
second image while the first runs. The custom-image runner accepts one or two
paths; the current two-bank controller cannot admit a third simultaneous
image. More images require a larger input/intermediate-buffer ring and a
general queue with per-image bank ownership and completion IDs.

The **13,066 → 10,322** improvement happens even for one image. Before this
change, Conv1/Pool1 took 4,175 cycles, then Conv2/Pool2 took 6,111, then the
remaining tail and control took 2,780: `4,175 + 6,111 + 2,780 = 13,066`.
Now Conv2 starts with Conv1 and waits for each committed Pool1 row; their
combined wall time is 7,542 cycles, followed by the same 2,780-cycle tail:
`7,542 + 2,780 = 10,322`. The effective same-image overlap is therefore
`4,175 + 6,111 − 7,542 = 2,744` cycles. Although both engines report busy
for 4,171 cycles, Conv2 must wait for pooled rows, so busy overlap is larger
than cycles actually removed from latency. The additional 4,211-cycle saving
for two images comes from **cross-image** overlap.

### Balancing reduction lanes across the pipeline (simulation experiment)

The present `P=8` two-image spacing is limited by Conv2's 6,111 cycles.
Following [DNNBuilder's per-layer resource allocation](https://d3ccyth396mz21.cloudfront.net/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas)
and [FINN-R's hardware exploration](https://arxiv.org/abs/1809.04570),
`lenet` now allows separate `C1_K_PAR`, `C2_K_PAR`, and `C3_K_PAR` parameters.
The same two-image Python/RTL regression passes for each point below at
`P=8`. The last column counts instantiated convolution product lanes
(`C1_lanes×C1_K_PAR + C2_lanes×C2_K_PAR + C3_lanes×C3_K_PAR`); it is **not** a
DSP or area report.

| C1/C2/C3 K_PAR | First-image latency | A→B spacing | Both results from A start | Nominal conv product lanes |
|---|---:|---:|---:|---:|
| 5/5/5 | 10,322 | 6,111 | 16,433 | 110 |
| 5/8/5 | 8,322 | **4,175** | 12,497 | 134 |
| 5/10/5 | 7,322 | 4,175 | 11,497 | 150 |
| 8/8/8 | 7,872 | 4,175 | 12,047 | 176 |
| 10/10/10 | 6,722 | 4,175 | 10,897 | 220 |

The targeted 5/8/5 design reaches the same two-image spacing as 8/8/8 with
42 fewer nominal product lanes. Conv1 has only five terms per kernel row, so
widening it beyond five cannot reduce its row-chunk count; once Conv2 falls
below 4,175 cycles, Conv1 is the throughput limit. Conv3's existing 5-way
engine is already below that limit in the tail. Widening Conv2 to ten improves
first-image latency but does not improve the measured A→B spacing. Reproduce
the balanced point with
`bash system_verilog/scripts/run_lenet_pipeline.sh 8 5 5 8 5`.

### Full-top synthesis decision at `P=8`

Fresh Vivado 2022.1 synthesis of both complete LeNet tops on the
`xcu250-figd2104-2L-e` (10 ns clock) changes the choice for a chip-filling
throughput target. The raw reports and full stage accounting are in
[`docs/benchmarks/lenet.md`](../benchmarks/lenet.md#full-top-p8-comparison-2026-10-29).

| C1/C2/C3 `K_PAR` | First image | A→B spacing | LUTs | BRAM tiles | WNS | Limiting resource | Max copies | Max inf/s at estimated Fmax | Max inf/s at 100 MHz |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 5/8/5 | 8,322 cycles | 4,175 cycles | 18,654 | 54.5 | +3.380 ns | BRAM | 49 | 1,772,889 | 1,173,653 |
| **8/8/8** | **7,872 cycles** | **4,175 cycles** | 20,870 | **51.5** | +3.380 ns | BRAM | **52** | **1,881,434** | **1,245,509** |

**Use 8/8/8 for the next implementation experiment.** Although it has more
LUT logic, its Conv3 weight layout maps to fewer BRAM tiles, giving a higher
resource-only replication bound and lower first-image latency at the same
post-synthesis timing. The maximum-rate columns use the two-image completion
spacing and the resource-only copy count; they are not routed or measured chip
throughput. The next step is placement and routing or a physical multi-copy test.

## Recommended implementation sequence

| Phase | Change | Main metric | Correctness requirement |
|---:|---|---|---|
| 1 | Add layout/address assertions and randomized stage tests | Coverage | Exact tensor mapping and logits |
| 2 | Counter-based address generation and narrower control | WNS/Fmax, LUT | Bit-exact |
| 3 | Specialize identity requantization | DSP/LUT/WNS | Bit-exact saturation |
| 4 | Add `K_PAR=2`, then `K_PAR=5`, with banked weights | Conv1/Conv2 cycles and Fmax | Bit-exact |
| 5 | Add 5x5 sliding windows/line buffers | BRAM traffic, Fmax, stalls | Bit-exact windows |
| 6 | Fuse ReLU and 2x2 pool | Pool cycles, BRAM | Bit-exact pooled maps |
| 7 | Add layer-local widths and tested repackers | BRAM/LUT/routing | Bit-exact layout |
| 8 | Compare shared versus heterogeneous engines | Latency, throughput, area | Same model outputs |
| 9 | Explore lower precision or pruning | Accuracy plus hardware metrics | Full MNIST evaluation |

Change one mechanism at a time. Re-run the `P` sweep after the architecture
changes because the old conclusion that `P=8` is best may no longer hold.

## Suggested design-space sweep

For the dense architecture, sweep:

```text
P_OUT:  4, 6, 8, 16
K_PAR:  1, 2, 5
buffer: frame, line-buffer, fused-pool
engine: dedicated, shared
```

Reject a configuration if it fails any of these:

- Bit-exact layer and end-to-end regression for scheduling-only changes.
- No out-of-range or unknown (`X`) address/data assertions.
- Post-route timing at the target clock.
- Resource fit with enough margin for routing and the top-level wrapper.

For every accepted point, report:

```text
cycles / image
post-route Fmax
latency = cycles / Fmax
images / second at batch 1 and steady state
LUT, FF, BRAM, DSP
DSP utilization and useful lane utilization
estimated and, if possible, measured power
MNIST accuracy for every numerical/model change
```

An optimization is successful only if the relevant end metric improves. A
cycle reduction that causes a larger Fmax loss, as seen at high `P` in the
baseline, is not a latency improvement.

## Literature basis

| Work | Verified status | Transferable lesson | Important caveat |
|---|---|---|---|
| [Zhang et al., *Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks*, FPGA 2015](https://doi.org/10.1145/2684746.2689060) | Peer-reviewed; author full text inspected | Jointly choose loop parallelism, tiling, and memory bandwidth instead of maximizing MAC count alone. | FP32 CNN on a VC707; reported GFLOPS are not comparable with this INT8 LeNet. |
| [Chen, Emer, and Sze, *Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks*, ISCA 2016](https://dspace.mit.edu/handle/1721.1/102369) | Peer-reviewed; repository metadata, abstract, and author manuscript opening inspected | Reuse activations, weights, and partial sums close to compute; motivates line/window buffering. | ASIC/spatial-array and AlexNet evaluation, not an FPGA LeNet implementation. |
| [Alwani et al., *Fused-Layer CNN Accelerators*, MICRO 2016](https://doi.org/10.1109/MICRO.2016.7783725) | Peer-reviewed; author-copy introduction and reported setup inspected | Stream adjacent layers and retain intermediate regions on chip rather than materializing every full feature map. | VGG convolution layers and off-chip traffic dominate its case study; this LeNet is already all-on-chip. |
| [Umuroglu et al., *FINN: A Framework for Fast, Scalable Binarized Neural Network Inference*, FPGA 2017](https://doi.org/10.1145/3020078.3021744) | Peer-reviewed; preprint metadata and abstract inspected | Tailor per-layer compute resources to a throughput target and use streaming dataflow. | Binarized networks require a different trained model; headline results do not transfer to INT8. |
| [Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018](https://arxiv.org/abs/1712.05877) | Peer-reviewed CVPR paper; preprint metadata and abstract inspected | Use explicit integer scale, rounding, saturation, and quantization-aware training. | CPU/mobile evaluation; supports arithmetic design, not an FPGA speedup claim. |
| [Parashar et al., *SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks*, ISCA 2017](https://arxiv.org/abs/1708.04485) | Peer-reviewed; preprint metadata and abstract inspected | Compressed weights/activations and a matching dataflow can skip transfers and MACs. | Irregular sparse scheduling and accumulator routing have overhead; sparsity must be measured. |
| [Kang, *AoCStream: All-on-Chip CNN Accelerator With Stream-Based Line-Buffer Architecture*, FPGA 2023](https://arxiv.org/abs/2212.11438) | Peer-reviewed poster; preprint metadata and abstract inspected | Layer-dedicated streaming blocks and line buffers replace frame-sized intermediate storage. | Targets a pruned object-detection CNN; its accuracy/resource results are not directly comparable. |

## Bottom line

The best next optimization is not `P=32`. First make address generation
timing-friendly, then add a modest reduction dimension backed by line buffers
and banked weights. For latency, concentrate those resources on Conv1 and
Conv2. For area, share the otherwise sequential MAC engines and use layer-local
lane widths. Fuse pooling after the convolution datapath is stable. Treat lower
precision and sparsity as model/hardware co-design experiments requiring a real
MNIST accuracy measurement.

### Access and verification note

The cited paper metadata, abstracts, and the full-text portions identified in
the table were checked on 28 October 2026. Some recommendations therefore rely
on abstract-level evidence, as explicitly labelled. Paper-reported results use
different networks, devices, precisions, and evaluation stages, so none is used
as a numerical prediction for this RTL. Repository baseline numbers above come
from `docs/benchmarks/baseline.md` and were not independently re-synthesized
while writing this document.
