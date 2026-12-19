# Slide content, speaker notes and evidence

The talk has 31 numbered slides, plus two section dividers, and is planned for 22:30. Each section holds the slide text, its speaker notes and the evidence behind it. Visible slide content is edited separately in `slides.tex`. Evidence under `benchmark_results/` is not in the repository.

## 01 — NPU Hardware Accelerator
Duration: 15 seconds | Window: 00:00–00:15

### On slide
- COL861 : Hardware for AI
- NPU Hardware Accelerator
- Arjav Jain, Harit Mangal, Krish Jain

### Visual
Plain title slide: course line, title and team names.

### Speaker notes
Good morning. We are Arjav, Harit and Krish, and this is our NPU hardware accelerator for COL861: one INT8 FPGA design that runs five neural networks.

### Evidence
- Course and team details.

## 02 — From models to efficient RTL
Duration: 20 seconds | Window: 00:15–00:35

### On slide
| Model | Dataset | Task |
|---|---|---|
| MLP | FashionMNIST | Clothing classification |
| LeNet | MNIST | Handwritten digits |
| DS-CNN-S / AudioCNN | Speech Commands V1 | 10 commands + unknown + silence |
| BERT | SST-2 | Sentiment classification |
| GPT | TinyStories | Next-token prediction |
- SystemVerilog; INT8 inference; FPGA design.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We support five workloads: FashionMNIST MLP, MNIST LeNet, Speech Commands DS-CNN-S, SST-2 BERT, and TinyStories GPT. Together they span dense layers, two convolution styles, and attention. I will focus on how those model shapes guided our hardware design.

### Evidence
- `docs/models/unified_top.md`
- `docs/models/audio.md`
- `../submission/01_MLP_FashionMNIST/README.md`

## 03 — INT8 · Store in INT8, accumulate in INT32
Duration: 60 seconds | Window: 00:35–01:35

### On slide
- Datapath: INT8 x × INT8 w → Σ INT32 → + INT32 bias → post_proc → INT8 to the next layer; the last layer keeps INT32 logits for argmax.
| INT8 / stored, moved | INT32 / arithmetic |
|---|---|
| Weights | Accumulators |
| Activations between layers | Biases |
| Inputs, embeddings, softmax / LayerNorm outputs | Final logits |
- INT8: 4× less memory than FP32; small integer multipliers.
- post_proc: y = clamp((acc × M + 2^(s−1)) >> s, −128, 127). Integer M and shift s set offline, so no floating point in hardware; rounds instead of truncating, saturates instead of wrapping; pipelined over 16 lanes.

### Visual
Editable datapath strip across the top; two-width table on the left; post_proc formula and three bold-lead points on the right.

### Speaker notes
Our hardware works with two number sizes. Everything we store and pass between layers, the weights, the activations and the inputs, is 8-bit. That is four times smaller than floating point, so every model fits on chip, and 8-bit multipliers are tiny. Inside a layer, though, we add up hundreds of 8-bit products, and that sum quickly outgrows 8 and even 16 bits. So we accumulate in 32 bits and add the bias in 32 bits too. That leaves one problem: the next layer expects 8-bit inputs, so after every layer the 32-bit result must come back down to 8 bits. That is the job of post_proc. Think of it as rescaling. In the float model, the output would be multiplied by a small scale, for example about 0.0007 in the MLP's first layer. Hardware has no floating point, so offline we write that scale as an integer M divided by a power of two, 2 to the s; for that layer M is 24,639 and s is 25. In hardware this becomes one integer multiply by M, then a right shift by s, which is just a cheap division by 2 to the s. Before shifting we add half of 2 to the s, so the result rounds to the nearest integer instead of always rounding down; otherwise the error would build up layer after layer. Finally we clamp to the 8-bit range: anything above 127 becomes 127 instead of wrapping around to a negative number. When the layer has a ReLU, the clamp goes to zero to 127, so the ReLU comes for free. post_proc is pipelined over 16 lanes, so it converts 16 values every cycle and keeps up with the matmul engine. Only the last layer skips it: we keep its 32-bit logits, because we just need the largest one.

### Evidence
- `../submission/common/HDL/rtl/post_proc.sv` — requantization pipeline.

## 04 — INT8 · Does it work? FP32 vs INT8
Duration: 40 seconds | Window: 01:35–02:15

### On slide
| Model | FP32 | INT8 | Predictions that differ |
|---|---:|---:|---:|
| LeNet / MNIST | 98.77% | 98.79% | 4 / 10,000 |
| MLP / FashionMNIST | 89.69% | 89.75% | 44 / 10,000 |
| BERT / SST-2 | 76.03% | 76.95% | 20 / 872 |

All are trained in FP32, then converted to INT8. GPT, on held-out TinyStories text: perplexity 14.71 FP32, 15.28 INT8, same top word at 87.2% of positions.
- Three FP32 / INT8 / FP32-vs-INT8 confusion-matrix figures: MLP, LeNet, BERT.

### Visual
Table and figure legend on the left; three confusion-matrix figures stacked on the right.

### Speaker notes
To check accuracy, we first made sure our INT8 Python model is bit-exact with the hardware: same integer logic, identical outputs. Then we compared it with the float model on the full test sets. In each figure, blue is float and orange is INT8. Every model is trained in float and converted to INT8 afterwards, and little changes: 4 of ten thousand digits for LeNet, 44 of ten thousand images for the MLP, and 20 of 872 sentences for BERT, with accuracy within one point. BERT's INT8 score is slightly higher, but that is only a few sentences. GPT has no accuracy number. Its perplexity on unseen stories rises from 14.7 to 15.3, and both versions pick the same next word 87 percent of the time.

### Evidence
- `../testing/score_accuracy.py` → `../testing/accuracy.json` and `../testing/confusion_matrices.json`; figures from `../testing/plot_confusion.py`.

## 05 — Matmul · One input, 16 MACs, 16 accumulators
Duration: 80 seconds | Window: 02:15–03:35

### On slide
- Each cycle: one activation x = A[row][k] is broadcast to 16 lanes; one packed read gives w0..w15 = B[k][cb..cb+15]; each lane multiplies and adds into its own INT32 accumulator; after K cycles, 16 outputs of C leave together.
- Output stationary: each partial sum stays in its lane's accumulator for all K steps.
| P | Cycles | Speedup | DSPs |
|---:|---:|---:|---:|
| 1 | 426,922 | 1.0× | 7 |
| 4 | 117,870 | 3.6× | 33 |
| 8 | 59,510 | 7.2× | 64 |
| 16 | 40,876 | 10.4× | 128 |
| 32 | 38,916 | 11.0× | 256 |
- 16 → 32 lanes: 4.8% fewer cycles for 2× the DSPs; we chose P = 16.

### Visual
Editable broadcast diagram on the left (amber activation bus, teal packed-weight bus, lane boxes, output group); P-sweep table on the right.

### Speaker notes
Every layer in our accelerators is a matrix multiply, so we built one engine and reuse it everywhere: the MLP, LeNet and the transformers. Each cycle, it reads one activation from A and broadcasts it to 16 lanes. B is stored packed, so a single memory read gives the 16 weights of that row, one per lane. Each lane multiplies and adds into its own 32-bit accumulator. This is an output-stationary design: each lane owns one output, and its partial sum stays in that lane's accumulator for all K steps of the dot product, so partial sums never travel to memory and back. After K cycles, the 16 accumulators hold 16 finished outputs of C, which come out together. Then the engine moves to the next 16 columns, and then to the next row. The reads, the multiply and the accumulate are pipelined, so a new term enters every cycle. The cost is one multiplier per lane, so DSPs grow linearly with P. On the whole LeNet accelerator, the speedup is close to linear up to 8 lanes and flattens after 16, because small layers, with 6 to 10 outputs, cannot fill the lanes. Going from 16 to 32 gives under 5 percent for double the hardware, so P equals 16 is our sweet spot. Later, in the LeNet section, K_PAR adds a second kind of parallelism inside each lane.

### Evidence
- `../submission/common/HDL/rtl/matmul_v2.sv`, `../submission/common/HDL/rtl/mac_array.sv`.
- P sweep: whole LeNet accelerator, Vivado synthesis and RTL simulation.

## 06 — MLP · FashionMNIST, 784 → 256 → 128 → 10
Duration: 40 seconds | Window: 03:35–04:15

### On slide
- Image (784 INT8) → FC1 → h1 RAM → FC2 → h2 RAM → FC3 → streaming argmax → class; one mlp_core per layer: matmul_v2 (P MACs) → bias → requant → ReLU.
- 28×28 clothing image, 10 classes; 3 fully connected layers, 235k parameters; INT8 weights and activations, INT32 accumulators.
- 10,000 test images: 89.69% FP32, 89.75% INT8, 44 predictions changed; hardware matches the INT8 model bit for bit.
- Chained layers, hidden post-processing (5-stage pipeline), free ReLU (clamp 0..127), streaming argmax.

### Visual
Editable layer chain across the top; what-it-does and how-it-works columns below.

### Speaker notes
The MLP classifies FashionMNIST clothing images with three fully connected layers, all in INT8. Quantizing changes only 44 of ten thousand predictions, and the hardware matches the INT8 model exactly. Each layer is one mlp_core: the matmul engine we just saw, followed by a bias, requantization and ReLU pipeline that overlaps with the next group's MACs. ReLU costs nothing, because requantization already clamps to zero to 127. h1 and h2 are the hidden-layer activations, the 256 outputs of FC1 and the 128 outputs of FC2. Each layer writes its outputs straight into one of these small on-chip RAMs, which is the next layer's input, and a small FSM starts the next layer when the previous one is done. The logits go through a running argmax, so the class is ready as soon as the last logit is written.

### Evidence
- `../submission/01_MLP_FashionMNIST/HDL/rtl/mlp_net.sv`, `../submission/common/HDL/rtl/mlp_core.sv`.

## 07 — MLP · Speedup from P lanes
Duration: 35 seconds | Window: 04:15–04:50

### On slide
| P | Cycles / image | At 100 MHz | Speedup |
|---:|---:|---:|---:|
| 4 | 58,791 | 0.59 ms | 1.0× |
| 8 | 29,479 | 0.29 ms | 2.0× |
| 16 | 14,759 | 0.15 ms | 4.0× |
- Every weight is used exactly once per image: cycles ≈ weights / P = 234,752 / 16 ≈ 14.7k.
- Per layer at P = 16: FC1 12,544 cycles (85%), FC2 2,048, FC3 128 (10 of 16 lanes).

### Visual
Bar chart and table on the left; scaling explanation and per-layer table on the right.

### Speaker notes
Each doubling of P halves the cycles, down to about 15 thousand cycles, or 0.15 milliseconds per image at 16 lanes. The reason is that an MLP uses every weight exactly once per image, so the time is just the number of weights divided by P. FC1 and FC2 have 256 and 128 outputs, so all the lanes stay busy; only FC3, with 10 outputs, leaves some idle, and it is 1 percent of the time. FC1 alone holds 200 thousand of the 235 thousand weights, so it takes 85 percent of the time.

### Evidence

## 08 — LeNet · Model structure and quantization
Duration: 40 seconds | Window: 04:50–05:30

### On slide
- MNIST: 60,000 training / 10,000 test digits; 28×28 input padded to 32×32.
- Conv1: 5×5, 6 channels → 28×28×6 → ReLU → 2×2 max pool → 14×14×6.
- Conv2: 5×5, 16 channels → 10×10×16 → ReLU → pool → 5×5×16.
- Conv3: 5×5, 120 channels → 1×1×120 → ReLU → FC 120→84 → ReLU → FC 84→10.
- Trained in FP32, then converted to INT8, n=10,000: FP32 98.77%, INT8 98.79%, 4 predictions changed. The hardware runs the INT8 model.

### Visual
A centered editable tensor/channel diagram shows the complete LeNet model. The lower quantization section stays centered and uses a compact FP32 / INT8 / predictions-changed table instead of a large metric headline. A line below the table says which model the hardware runs.

### Speaker notes
LeNet is small enough to trace end to end. A padded digit passes through three five-by-five convolutions; the first two feed ReLU and max pooling. The third produces 120 features, then dense layers produce 84 and ten outputs. LeNet is trained in floating point, where it scores 98.77 percent on ten thousand test digits, and converted to INT8 afterwards. INT8 scores 98.79 percent and changes only four predictions.

### Evidence
- `docs/optimizations/lenet.md` — Scope
- `../testing/accuracy.json`
- `../checkpoints/training.json`

## 09 — LeNet · Pipeline stages and layer overlap
Duration: 60 seconds | Window: 05:30–06:30

### On slide
- Stage 1 streams Conv1 → ReLU → Pool1 into Pool1 RAM: 4,175 standalone service cycles. Stage 2 streams Conv2 → ReLU → Pool2 into Pool2 RAM: approximately 4,111 total data-ready service cycles. Stage 3 runs Conv3 → FC1 → FC2 sequentially: 3,600 cycles.
- The two-lane timeline highlights Conv1/Pool1 and Conv2/Pool2 executing concurrently for the same image.
- Approximately 2,743 Conv2 cycles are hidden behind Stage 1 in the first-image schedule. Together with the overlap timeline, reveal the 1,368 cycles remaining after Stage 1 ends in its original position beneath the Stage 2 total. The hidden-work estimate is derived from approximately 4,111 standalone cycles minus 1,368 exposed cycles.

### Visual
A centered three-stage pipeline retains Pool1/Pool2 RAM buffers and the sequential tail. Reveal 1 shows the architecture and standalone service counts, with Stage 1 using the same neutral fill and teal outline as Stage 2. Reveal 2 highlights Stage 1 and its cycle count in amber and changes its heading to BOTTLENECK. Reveal 3 introduces the two-lane overlap timeline, its shaded common interval, dashed boundaries and approximately 2,743-cycle bracket. The same third reveal also shows “1,368 cycles after Stage 1 ends” directly beneath the Stage 2 total in the upper pipeline diagram; there is no separate fourth reveal. The first-result and later-gap figures and committed-words sentence remain off the slide. The timeline is schematic.

### Speaker notes
First reveal: LeNet has three physical pipeline stages. The first streams Conv1 through ReLU and Pool1 into Pool1 RAM; the second streams Conv2 through ReLU and Pool2 into Pool2 RAM. The third runs Conv3, then FC1, then FC2 sequentially. Their standalone service counts are 4,175, about 4,111, and 3,600 cycles. Second reveal: highlight Stage 1 as the bottleneck because its standalone service count is the largest and sets the sustained rate. Third reveal: Conv2 starts reading Pool1 words as soon as they are committed, while Conv1 continues. The shaded timeline shows this overlap, hiding approximately 2,743 cycles of Conv2 work. The label beneath Stage 2 appears with this timeline: only 1,368 cycles remain after Stage 1 finishes. This is the exposed portion, not Stage 2's total work. The first stage sets the sustained rate, so splitting the shorter tail again would add storage without making results arrive faster. The hidden-work figure is approximate because Stage 2's data-ready service count comes from the schedule.

### Evidence
- docs/models/lenet.md — stage accounting, continuous-stream checks and image-slot ownership.
- ../system_verilog/rtl/lenet.sv — fused convolution/post-processing/pool handoffs, p1Buffer and p2Buffer, stage control and the sequential Conv3/FC1/FC2 tail.
- docs/benchmarks/lenet.md — Priority 3 cycle model.
- Development first-result accounting: 4,175 + 1,368 exposed Stage 2 + 3,600 + 5 control = 9,148 cycles; the submission counter gives 9,149. The selected design's Stage 2 no-producer-stall service is approximately 4,111 cycles, derived from its row-chunk schedule. Subtracting 1,368 exposed cycles gives approximately 2,743 hidden cycles. This is not a direct measured standalone Stage 2 busy interval.
- This three-stage balance argument is for the selected configuration, not an exhaustive partition sweep.

## 10 — LeNet · Line buffers feed sliding windows
Duration: 35 seconds | Window: 06:30–07:05

### On slide
- Adjacent stride-one 5×5 windows share 20 of 25 spatial positions.
- RAM prefetch → FIFO → pixel assembler → four line buffers → 5×5 window → term selection feeding the MAC array. Group the path into fetching/assembly, local reuse, and computation.
- Reuse prior rows and the window across output-channel groups; supply parallel terms without multiple random activation reads.
- One new raster pixel per horizontal advance; row wrap needs extra shifts. The line buffers supply the older rows' values for the new window column.
- Historical P8/K5 computed traffic: **22,240 → 374 packed input-RAM reads per image, approximately 59× fewer**.
- These counts are derived from the access schedule, not a power measurement.

### Visual
Six connected workflow blocks span the top: RAM prefetch, FIFO, pixel assembly, four line buffers, 5×5 window and term selection/MACs. Group labels identify fetching/assembly, local reuse and computation. Below, the window-overlap illustration is centered on the left; concise explanations and moderately emphasized 22,240 → 374 counts sit on the right. The 59× line remains smaller than the counts.

### Speaker notes
Follow the path across the top: prefetch packed RAM words into a FIFO, assemble the pixel channels, retain four prior rows, then feed the five-by-five window into parallel term selection and the MACs. Adjacent windows share twenty positions, so keeping this data nearby avoids repeated random reads. A horizontal step brings in one new pixel per row, and the window serves multiple output-channel groups. In the historical P8/K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. That is an access count, not measured energy.

### Evidence
- `docs/benchmarks/lenet.md` — Priority 3 design, cycle model and activation-memory traffic
- `../system_verilog/rtl/conv_line_buffer.sv`

## 11 — LeNet · Why wide words wasted BRAM
Duration: 40 seconds | Window: 07:05–07:45

### On slide
- **The clue:** Conv2 biases store only **64 bytes**, yet use **4 BRAM tiles**.
- **Vivado final memory mapping / Conv2:** biases are **2 × 256 bits → 4 RAMB36, 0 RAMB18**; weights are **40 × 512 bits → 7 RAMB36, 1 RAMB18**. These dimensions and primitive counts are directly reported; 64 bytes is the exact bias payload, not an estimated resource figure.
- Wide reads require parallel blocks; shallow tables leave their depth unused.

| Memory policy | BRAM tiles | Total LUTs | Area limit |
|---|---:|---:|---|
| Original block memories | 51.5 | 20,911 | BRAM |
| Biases + FC inputs → LUT memory | 35 | 21,532 | BRAM |
| Small weight ROMs → LUTs; pack image slots | 21.5 | 19,737 | LUT |

- Result interval: **4,176 cycles throughout**. Later Conv3 narrowing + third slot: **18.5 tiles**.
- Vivado `[Synth 8-7082]`: “The depth (1 address bits) is shallow.” The same message recommends `ram_style = "distributed"`.

### Visual
Use the transformer slides' restrained typography and two-column layout. The first reveal shows the report and BRAM diagram together; the second adds the comparison table and log excerpt. There is no report-only opening reveal. Left: a dark report panel matching the BERT hierarchy excerpt, with original RAMB36/RAMB18 counts and the bias row outlined in amber. The exact 64-byte clue sits above it. Right: a 256-bit bias word split across four BRAM blocks, with only two logical rows needed. Below: the three-step synthesis comparison, then a matching dark log excerpt quoting the real Vivado message. This is editable typeset report evidence, not a GUI screenshot; the diagram is schematic rather than depth-scaled.

### Speaker notes
BRAM was the bottleneck, so we checked utilization by memory instance. Conv2's biases held only 64 bytes but used four BRAM blocks. The mapping report explained why: two words deep, but 256 bits wide. Several blocks served each read, leaving most depth unused. Vivado explicitly flagged shallow memory and recommended distributed RAM. Moving biases and FC inputs saved sixteen and a half tiles, with a small LUT increase. Small-ROM mapping and slot packing brought BRAM to 21.5 and shifted the area limit to LUTs, with the same result interval. Later Conv3 narrowing and a third slot brought it to 18.5.

### Evidence
- Rendered extracts: `assets/lenet_memory_report_excerpt.png` and `assets/lenet_shallow_memory_message.png`, typeset from the saved log. Same colors and monospaced styling as the BERT hierarchy panel.
- Vivado final memory mapping (`benchmark_results/lenet_stream_27907eb/scheduler/vivado.log`): lines 1425–1426 list `40 x 512`, 7 RAMB36 + 1 RAMB18, and `2 x 256`, 4 RAMB36. A RAMB18 counts as half a tile. The hierarchy identifies these as Conv2 weights and biases.
- Vivado synthesis message (`benchmark_results/lenet_stream_27907eb/scheduler/vivado.log`): line 818, `[Synth 8-7082]`, explicitly flags shallow memory and recommends distributed RAM. This is evidence supporting the diagnosis; it does not establish the historical order in which a person read the reports.
- Conv2 bias payload: 16 outputs × 32 bits = 512 bits = 64 bytes. At P8 this is two packed 256-bit words. Diagram block depth is illustrative.
- Historical deterministic-fixture full-top synthesis, P8, same continuous scheduler, 100 MHz constraint. The table uses `scheduler`, `bias`, and `compact` from `../benchmark_results/lenet_stream_27907eb/`.
- Original utilization (`benchmark_results/lenet_stream_27907eb/scheduler/utilization.rpt`), bias/FC-input mapping (`benchmark_results/lenet_stream_27907eb/bias/utilization.rpt`), compact utilization (`benchmark_results/lenet_stream_27907eb/compact/utilization.rpt`).
- Original hierarchy (`benchmark_results/lenet_stream_27907eb/scheduler/utilization_hierarchical.rpt`), compact hierarchy (`benchmark_results/lenet_stream_27907eb/compact/utilization_hierarchical.rpt`): 14.5 bias + 2 FC-input + 10.5 small-weight + 3 activation-bank tiles saved. LUTRAMs exclude the 398 SRL LUTs present in all three runs; Vivado's broader “LUT as Memory” counts are 398 / 1,159 / 1,857.
- Area limit is derived from device resource capacities, not a timing-critical-path claim or a placed multi-engine measurement. No replica counts are shown on the slide.
- Total LUTs: 20,911 → 21,532 → 19,737. The initial mapping costs 621 LUTs; combined mapping and packing saves 1,174 overall. Do not attribute the net saving solely to LUTRAM inference.
- `docs/models/lenet.md` — historical memory-policy comparison and exact 30-tile decomposition. Later Conv3 weight BRAM 14.5 → 11, plus a 0.5-tile third slot, takes total 21.5 → 18.5. This later step is separate from the three-row table.

## 12 — LeNet · Parallel MAC computation
Duration: 75 seconds | Window: 07:45–09:00

### On slide
- A convolution can be read logically as A (output-position patches, M×K) × B (weights, K×N) = C (outputs, M×N). Patches are streamed by the RTL; no materialized im2col matrix is claimed.
- Conv2 example: A is 100×150, B is 150×16, C is 100×16. P covers B's output columns N; K_PAR covers A's reduction columns and the matching B rows K.
| LeNet convolution | A / patches | B / weights | C / outputs |
|---|---:|---:|---:|
| Conv1 | 784×25 | 25×6 | 784×6 |
| Conv2 | 100×150 | 150×16 | 100×16 |
| Conv3 | 1×400 | 400×120 | 1×120 |
- The original matmul consumed one reduction term per cycle while already computing P output channels. The front bottleneck layers have small N (6, 16) but longer K (25, 150), so increasing P alone saturates; K_PAR reduces along K. Conv3 has more output channels, but it was not the original front-stage bottleneck.

- Historical P8 comparison before layer pipelining: **K_PAR=1: 59,510 → K_PAR=5: 15,033 full-image cycles; 3.96× speedup**.

### Visual
Reveal 1 shows the editable A × B = C matrix diagram, the compact dimensions table, and only the P arrow along output columns. Reveal 2 adds both K_PAR arrows (across A columns and down matching B rows) together with the centered before-and-after line: 59,510 cycles → 15,033 cycles, with small K_PAR=1/5 labels above and 3.96× speedup alongside. No table borders around this single result. The patch matrix remains a logical view of streamed image patches.

### Speaker notes
First reveal: convolution maps to matrix multiplication: A holds image patches, B weights, and C outputs. Use the table and P arrow to show that P parallelizes output columns, but the original engine advanced only one reduction term per cycle. Conv1 has just six output channels versus 25 terms; Conv2 has sixteen channels versus 150 terms. Increasing P soon leaves lanes idle. Second reveal: K_PAR instead processes several A columns and matching B rows per issue. The patch matrix is conceptual; hardware streams its values. In the historical P8 comparison, K_PAR=1 took 59,510 cycles and K_PAR=5 took 15,033: a 3.96-times speedup. Both used counter-based addressing, before layer pipelining.


For layer-specific tuning: Here we tune parallelism rather than maximize it. Eight-eight-eight gives a result every 4,176 cycles: about 23,946 images per second per engine at the simulation clock of 100 megahertz. Conv1 only needs five terms per row, so five lanes still finish that row in one issue. Conv2 keeps eight, while Conv3 drops to three. With two image slots, the longer tail causes bubbles; a third slot restores the original result rate. Going down to two in Conv3 increases the gap to 4,581 cycles, dropping throughput to 21,829 images per second. We therefore choose five-eight-three: Conv3 weight BRAM falls from 14.5 to eleven tiles, while sustained rate is preserved.

### Evidence
- `docs/optimizations/lenet.md` — original P-only reduction bottleneck and Conv1/2/3 K and N dimensions.
- `../system_verilog/rtl/matmul_v2.sv` — A is M×K, B is K×N, C is M×N; original K_PAR=1 behavior and widened K_PAR input ports.
- `../system_verilog/rtl/convLayer.sv` — packed input row width can default to `IN_P=P`, but the matmul receives `K_PAR` A terms and produces `P` output-channel lanes; storage packing and MAC parallelism are distinct.
- `docs/benchmarks/lenet.md` — convolution output dimensions and reduction order.

Parameter-tuning evidence (covered verbally on this slide):
- Throughput is per engine, calculated from measured steady gaps at the simulation clock: 100,000,000 / gap, rounded to the nearest image/s. `../system_verilog/tb/tb_lenet_stream.sv` uses a 1 ns timescale and toggles the clock every 5 ns (100 MHz). These are simulated steady rates, not board measurements or whole-chip replication projections.
- `docs/models/lenet.md` — “Queue depth versus tail width”: measured 12-image P8 simulation with explicit output consumption and no intentional stalls; all four rows pass. These are historical deterministic fixtures, not a model accuracy comparison. The selected configuration also passes 100 distinct images with all 99 intervals equal to 4,176.
- `../benchmark_results/lenet_stream_27907eb/local/streams_snapshot/p8_k8_8_8_s2_m2_n12_stall0_reset0_pack1/simulation.log` — first=7873, interval_min=max=4176.
- `../benchmark_results/lenet_stream_27907eb/local/streams_snapshot/p8_k5_8_3_s2_m2_n12_stall0_reset0_pack1/simulation.log` — first=9148, interval_min=4176, interval_max=5230.
- `../benchmark_results/lenet_stream_27907eb/local/streams_snapshot/p8_k5_8_3_s3_m2_n12_stall0_reset0_pack1/simulation.log` — first=9148, interval_min=max=4176.
- `../benchmark_results/lenet_stream_27907eb/local/p8_k5_8_2_s3_m2_n12_stall0_reset0_pack1_wsmall/simulation.log` — first=10123, interval_min=max=4581. Timing-only run; no LUT/BRAM claim for this configuration.
- `../benchmark_results/lenet_stream_27907eb/compact/utilization_hierarchical.rpt` and `../benchmark_results/lenet_stream_27907eb/tail3/utilization_hierarchical.rpt` — Conv3 weight BRAM 14 RAMB36 + 1 RAMB18 → 11 RAMB36. Third slot adds 0.5 activation tile, so the complete design changes 21.5 → 18.5 tiles.
- `../system_verilog/rtl/convLayer.sv` — row chunks = ceil(KERNEL × IN_C / K_PAR). Chunks do not cross kernel rows; final partial chunks are zero-padded.
- `docs/benchmarks/lenet.md` — retained background: counter-only changes leave P8 at 59,510 cycles; K_PAR=5 gives 15,033 before later layer-pipeline work.

## 13 — LeNet · Match lanes to each layer
Duration: 25 seconds | Window: 09:00–09:25

### On slide
- Global P=8 can leave arithmetic lanes idle in layers with fewer outputs or an awkward final group.
- Conv1 has six output channels: eight physical lanes become six, with one output group in either design.
- FC2 has ten outputs: two eight-lane groups become two five-lane groups. Both designs need two output groups.
- Same output-group schedule, fewer MAC lanes, narrower weight and bias words.

### Visual
Reveal 1 shows the green Global P=8 heading and both left-side global-width diagrams, including their Conv1/FC2 and GLOBAL / 8 LANES labels. Reveal 2 adds both right-side local-width diagrams, connecting arrows, unchanged group counts, the color legend and summary sentence. Conv1 changes six useful plus two idle lanes into six lanes; FC2 changes eight-plus-two output groups into two five-lane groups. Teal marks useful lanes and amber idle lanes. Use compact labels and a plain summary sentence, with no large takeaway box.

### Speaker notes
First reveal: output-lane width is separate from K_PAR. With global P8, Conv1 has six outputs, so two lanes are idle. FC2 has ten outputs, requiring one full eight-lane group and a second group with only two useful lanes. Second reveal: build six lanes for Conv1 and five for FC2. Conv1 still needs one group, and FC2 still needs two. The schedule stays unchanged as arithmetic and weight words narrow. The measured resource result also includes fused pooling.

### Evidence
- `../system_verilog/rtl/lenet.sv` — layer-local Conv1 and FC2 lane/group calculations and module instantiations.
- `docs/benchmarks/lenet.md` — Priorities 4 + 5 were benchmarked together; P8 lane counts 8→6 for Conv1 and 8→5 for FC2; group count and cycles unchanged by layer-local widths. The reported −1,430 LUT and −5.5 BRAM for that revision also include fused pooling and must not be attributed solely to lane narrowing.

## 14 — LeNet · Two ideas that did not pay off
Duration: 30 seconds | Window: 09:25–09:55

### On slide
| Experiment | Observation | Why it did not help |
|---|---|---|
| 4×16 systolic Conv2 | Projected whole-chip throughput −9.37% in the matched comparison | Tile fill/drain plus operand-feed / collection work; area gain too small to offset slower spacing |
| Sparse all-zero-chunk scheduler | No cycle gain in the tested two-image fixture; no synthesis-based throughput comparison | Only a whole K_PAR chunk could be skipped; individual zeros do not remove an issued chunk |
- Both experiments were removed; current convolution schedule is dense.
- Systolic numbers come from its own matched snapshot; its replica count is not the earlier trained-current row's 93.
- Sparse test used P8/K5,5,5 random fixture; no synthesis comparison or trained sparse speedup was measured.

### Visual
Two aligned columns use small diagrams: systolic fill/feed → MAC tile → drain/collect, and illustrative all-zero versus nonzero K_PAR chunks. Compact outcome lines −9.37% projected throughput and No cycle gain share one baseline below the diagrams. No large callouts, absolute cycle/copy counts, or blue takeaway box.

### Speaker notes
Two ideas did not pay off. The systolic Conv2 tile added fill, drain, and collection work; projected whole-chip throughput fell 9.37 percent in the matched comparison. The sparse scheduler skipped only entirely zero chunks. In a two-image test, it had the same result spacing as dense execution, so there was no cycle gain. We did not synthesize that sparse variant; we cannot give its hardware-throughput change.

### Evidence
- `docs/optimizations/systolic_experiment.md` — integrated matched test and isolated tile overhead
- `../benchmark_results/lenet_systolic_20261030/comparison.md`
- `docs/optimizations/lenet.md` — Priority 8 (removed bitmap scheduler)
- `docs/optimizations/ideas.md` — separately notes that `matmul_v2` zero skip was removed after worse synthesis results; that is a different experiment from LeNet's all-zero-chunk scheduler and supplies no LeNet sparse-throughput percentage.

## 15 — LeNet · The optimization journey
Duration: 35 seconds | Window: 09:55–10:30

### On slide
Two aligned graphs share the six optimization milestones: teal bars show projected whole-chip throughput; an amber line shows BRAM tiles per copy. Throughput is a **whole-chip resource bound at each row's post-synthesis estimated clock**, not measured board throughput.

### Supporting data (not displayed on slide)

Latency, clock details, and projection assumptions remain here for reference; the slide shows only the two graphs.

| P8 milestone | First cycles | Gap cycles | BRAM tiles | Estimated MHz | Projected million images/s |
|---|---:|---:|---:|---:|---:|
| Initial serial baseline | 59,510 | — | 40.5 | 93.84 | 0.104 |
| K_PAR=5 + counters | 15,033 | — | 56 | 101.04 | 0.323 |
| Line buffers + no row bubbles | 14,542 | — | 54 | 107.09 | 0.361 |
| Fused pool + pipeline, 8/8/8 | 7,872 | 4,175 (pair proxy) | 51.5 | 151.06 | 1.881 |
| Ring + packing + LUT memories | 7,873 | 4,176 | 21.5 | 168.55 | 3.511 |
| Current trained 5/8/3 | 9,148 | 4,176 | 18.5 | 168.55 | 3.754 |

- Formula: feasible copies × frequency / cycles per image for serial rows; / completion interval for pipeline rows.
- Feasible replica counts in row order: 66, 48, 49, 52, 87, 93. Serial rates omit host loading and restart overhead; pair spacing is an optimistic sustained-rate proxy.
- Historical synthetic milestones versus trained final row: design progression, not a controlled cumulative ablation. No cross-fixture speedup claim.

### Visual
Preserve both aligned graphs and all six milestones. Use the same compact typography as the transformer slides, with restrained teal throughput bars and an amber BRAM line. Values, labels and projection scope stay unchanged; no source footer is added.

### Speaker notes
Read the graphs together: teal is projected whole-chip throughput; amber is BRAM per copy. K parallelism cuts compute time but raises memory demand. Line buffers improve reuse, then pooling and pipelining overlap successive images. Packing and LUT mapping reduce BRAM and permit more resource-feasible copies. The final trained design uses 18.5 BRAM tiles and projects 3.754 million images per second. These projections use each revision's estimated clock; they are not board measurements or a controlled ablation across the historical fixtures.

### Evidence
- `docs/benchmarks/lenet.md` — P8 baseline, Priority 2, Priority 3, full-top 8/8/8 comparison
- `docs/models/lenet.md` — deterministic compact-memory row and current trained result
- `docs/models/lenet.md` — trained LeNet synthesis

## 16 — Audio · DS-CNN-S on Speech Commands
Duration: 35 seconds | Window: 10:30–11:05

### On slide
- Select DS-CNN-S from Zhang et al., *Hello Edge: Keyword Spotting on Microcontrollers*, Table 7 (2017 preprint; revised 2018).
- Rationale: compact keyword-spotting architecture with separately schedulable spatial filtering and channel mixing.
- Speech Commands V1, 12 labels: yes, no, up, down, left, right, on, off, stop, go, unknown, silence.
- 1-second 16 kHz audio → 49×10 MFCC → Conv 10×4/stride 2/SAME, 64 outputs → four [DW 3×3 + PW 1×1] blocks → average pool → FC 64→12.
- Local test set: 3,209 clips. FP32: 91.34%; INT8: 91.09%; 62 predictions changed.
- Paper's 94.4% belongs to its training/evaluation setup, not our RTL checkpoint.

### Visual
Use the transformer slides’ compact typography and top alignment. Retain the waveform, MFCC heatmap, stacked feature maps, four DS blocks, pooling vector and classifier diagram, with consistent thin arrows and smaller labels. Beneath it, align dataset/model rationale on the left with a small FP32-versus-INT8 accuracy table on the right.

### Speaker notes
For audio we selected DS-CNN-S from the Hello Edge paper. Speech Commands supplies ten commands plus unknown and silence. Each clip becomes a 49-by-10 MFCC map. A rectangular convolution builds 64 channels, followed by four depthwise-separable blocks, global pooling, and a 12-class head. On 3,209 test clips, the FP32 model scores 91.34 percent and the INT8 version 91.09, with 62 predictions changed.

### Evidence
- [Zhang et al., Hello Edge, §3.5 and Table 7](https://arxiv.org/html/1711.07128) — primary full-text sections inspected
- `docs/models/audio.md` — active model, local implementation and measured results
- `../testing/accuracy.json`

## 17 — Audio · Depthwise + pointwise savings
Duration: 30 seconds | Window: 11:05–11:35

### On slide
- Dense 3×3 convolution, 64 input and 64 output channels: 3×3×64×64 = 36,864 weights.
- Depthwise: independent 3×3 spatial filter per channel = 576 weights.
- Pointwise: 1×1 channel mixing = 64×64 = 4,096 weights.
- Total 4,672; 7.89× fewer weights (87.33% reduction), excluding biases and normalization.

### Visual
Use two balanced columns with channel-coloured depthwise and pointwise drawings, matching arrow and label sizes. Three channels stand in for sixty-four; every output has its own weights. Replace oversized numbers with a compact weight-count table and a body-sized 7.89× reduction. No gray schematic footer.

### Speaker notes
Depthwise separable convolution splits spatial filtering from channel mixing. A dense three-by-three, 64-to-64 layer needs 36,864 weights. Depthwise uses 576, then pointwise mixing uses 4,096: together 4,672, about 7.9 times fewer. Arithmetic falls too, but hardware speed still depends on schedule and memory access. The intermediate feature map remains 25 by 5 by 64, so activation storage is still important.

### Evidence
- `docs/models/audio.md` — DS-CNN-S shape specification
- [Hello Edge §3.5](https://arxiv.org/html/1711.07128) — depthwise/pointwise factorization
- Parameter and MAC-count ratios are direct arithmetic for the repository model dimensions. Counts exclude biases and normalization; the ratio is not measured RTL speedup.

## 18 — Audio · Reuse within each pipeline stage
Duration: 35 seconds | Window: 11:35–12:10

### On slide
- Engine 1: initial convolution, private MAC bank.
- Engine 2: DW1 → PW1 → DW2 → PW2 reuse a second bank.
- Engine 3: DW3 → PW3 → DW4 → PW4, then pool/classifier; a third MAC bank serves its convolution/FC work (pool has a separate summation unit).
- Sharing is across sequential layers **within a stage**, not one physical bank across all pipeline stages. Independent engines preserve cross-clip concurrency.
- Benefits: avoid a MAC instance for every sequential layer; reuse the checked LeNet MAC RTL; configurable term generators. These are structural benefits, not a measured area percentage.
- Full feature-map handoffs, packed channel-group words, local ping-pong buffers and three clip slots.
- P8/K16 current: 50,161 first / 22,161 later cycles.

### Visual
Use five cumulative reveals with fixed positions. Reveal 1 shows Engine 1 and its initial convolution. Reveal 2 adds Engine 2 and its layer sequence, plus the connecting arrow. Reveal 3 adds Engine 3 and its layer sequence, plus the second connecting arrow. Reveal 4 adds all three MAC-bank boxes and their downward arrows together with both reuse/concurrency explanations. Reveal 5 adds the simulation statistics. The three engine outlines remain evenly spaced throughout. Below, align sequential reuse and concurrent execution explanations in two columns; show latency and result spacing in one compact table instead of oversized numbers. Pooling retains its own summation unit; the diagram identifies FC as occurring after pooling.

### Speaker notes
Reveals 1–3 introduce the engines one at a time: initial convolution; DW1/PW1 and DW2/PW2; then DW3/PW3, DW4/PW4 and FC after pooling. Reveal 4 shows that each engine has its own MAC bank. Within an engine, successive depthwise and pointwise layers reuse that bank and local buffers. Across engines, different clips overlap. We reuse checked LeNet MAC RTL with address generators for audio's different convolution shapes. Full-map handoffs handle its padding and stride patterns. Reveal 5: the current run takes 50,161 cycles for the first clip and 22,161 between results. The registered MAC adds drain cycles; its physical area and timing benefits still need measurement.

### Evidence
- `docs/models/audio.md` — repository implementation and current registered-MAC results
- `../system_verilog/rtl/audioCNN.sv`

## 19 — LayerNorm
Duration: 75 seconds | Window: 12:10–13:25

### On slide
- FSM strip: CALC_MEAN (64-input tree sum, ÷64) → CALC_VAR → CALC_ADDR → RSQRT_WAIT (2 KB ROM) → SCALE_NORM ((d·r ≫ k)·γ + β) → DRAIN_PP (requant → INT8).
- No sqrt or divide unit: 1/√var from a 1,024-entry ROM, shift trick for variances up to ~16k; ÷64 is a shift.
- 64 lanes in parallel: one row in ~10 cycles (28 with the read and write).
- Bit-exact with the integer golden model: unit test 80/80; BERT logits and GPT tokens match.
| Change | Idea | Result |
|---|---|---|
| Skip the ×1 | LN always requantizes with M = 1 | DSP 2,176 → 1,792 |
| Narrow widths | INT8 in, so x − μ fits 9 bits | DSP 1,792 → 707 (−61%) |
| One shared unit | 3 copies, never active together | LUT −28%, DSP −128, +0 cycles |
| Adder trees | 6-level trees + register stage | Shorter critical path, +1 cycle / row |

### Visual
Editable FSM strip across the top, ROM step outlined in teal; highlights left, optimization table right.

### Speaker notes
LayerNorm takes each token's 64 values and rescales them to mean zero and variance one, then applies a learned scale and shift. Transformers add each block's output back onto its input, so without this the values drift layer by layer. For us it matters even more, because INT8 has only 256 levels: rows that grow saturate, and rows that shrink lose precision. In hardware the hard parts are the square root and the divide, and we have neither. The divide is by 64, which is just a shift, and one over root-variance comes from a 1,024-entry ROM. Variance can reach about 16 thousand, so for big variances we divide by 4 or 16 before the lookup and shift the answer back. Our hidden width is 64, so a token row has 64 values, and we give each value its own lane: all 64 are normalized at once, and a row takes about 10 cycles. At the start, BERT had three separate LayerNorm copies, and together they used 79 percent of its DSPs. With INT8 inputs, x minus mean always fits in 9 bits, so we cut the 32-bit multipliers to 9 bits: 61 percent fewer DSPs. The three copies also took about half the LUTs but never ran at the same time, so we kept one and shared it: 28 percent fewer LUTs, at zero extra cycles. We come back to that sharing in the transformer section. Every output is still bit-exact.

### Evidence
- `docs/benchmarks/transformers.md` (T2, T3, T5 + T10), `docs/optimizations/transformers.md` (T15).
- `../system_verilog/rtl/layernorm.sv`, `rsqrt_rom.sv`, `ln_row_stage.sv`.

## 20 — Softmax · Six steps in 17 cycles, with a max tree
Duration: 40 seconds | Window: 13:25–14:05

### On slide
- 32 lanes in parallel: max → subtract → exp ROM → sum → divide → INT8; 17 cycles per row.
- No exp unit: 256-entry ROM per lane. No divide operator: exact long-division divider per lane.
- Output INT8 with 1.0 = 127, straight into the A·V matmul.
- Max: serial scan 31 compares deep (157 logic levels, ~34 ns) → pairwise tree, 5 levels, own FSM state (+1 cycle). With 13-bit scores, GPT 29 → 62 MHz. Masked lanes never win; ties go to the lower index.

### Visual
Editable six-step strip (max and divide outlined in teal); serial-chain versus tree diagram on the right.

### Speaker notes
Softmax turns each row of attention scores into probabilities, using an exponential and a division. Our context is 32 tokens, so each row compares one query with 32 keys and holds 32 scores. We give each score its own lane, so all 32 work in parallel: find the row maximum, subtract it, look up the exponential in a small ROM, add them up, and divide each lane by the sum. A row takes 17 cycles. Range analysis showed the divider only needs 23 by 13 bits, not 48 by 32, which alone halved the softmax LUTs. The first step, the maximum, started as a chain of 31 comparisons, the slowest path on the whole chip. As a tree it is only 5 comparisons deep. Ties go to the lower index, so the result is identical to the scan, and the clock doubled.

### Evidence
- `docs/optimizations/transformers.md` (T5, T10); `../system_verilog/rtl/softmax.sv`, `exp_rom.sv`.

## 21 — Softmax · Scale, exp ROM and divider
Duration: 60 seconds | Window: 14:05–15:05

### On slide
- Q, K are INT8 Q3.4, so raw = 256·(q·k); logit x = raw / 1024. raw ≫ 10 gives whole numbers only (2.7× per step); raw ≫ 7 = 8x keeps 3 fractional bits (13% per step); ×1/8 baked into ROM[d] = round(127·e^(−d/8)).
- Subtracting the row max: d = max − s ≥ 0, no overflow, d is the ROM address.
- Worked example: raw 5120 / 4096 / 3072 / 0 → INT8 84 / 31 / 11 / 1, against float 84.1 / 31.0 / 11.4 / 0.6.
- Divider: 24 steps in one cycle (65 logic levels, 15.9 ns) → 3 steps per cycle over 8 cycles; GPT 62 → 194 MHz; BERT LUT per softmax 12.4k → 4.5k (29.2k at the baseline); FFs +15%; +7 cycles per row; still exact.

### Visual
Scale explanation and worked-example table on the left; editable divider loop and comparison table on the right.

### Speaker notes
Q and K are INT8 with four fractional bits, so their dot product comes out 256 times too large. Attention also divides by root d_k, where d_k is the width of one attention head: our hidden width of 64 split over 4 heads gives 16, and the square root of 16 is 4. So the true logit is the raw dot product divided by 1,024. Shifting by 10 would give exactly that, but only as a whole number, and one step in the exponent is a factor of 2.7. So we shift by 7 and keep three fractional bits; the last factor of one eighth is built into the exponential ROM. Subtracting the row maximum does not change softmax, but makes every exponent e to the minus d, which is at most one, so nothing overflows. In this example the hardware gives 84, 31, 11 and 1, against 84.1, 31, 11.4 and 0.6 in float. The last step is the division that makes the probabilities: each lane divides its own exponential, e_j, by the sum of all 32. That division first did all 24 steps of long division in one cycle and limited the clock. Now each lane has a small stage that does three steps per cycle and reuses it for eight cycles, keeping the remainder in registers: 194 megahertz, with less logic, for seven extra cycles per row. Altogether, each softmax went from 29 thousand LUTs to under 5 thousand and stayed bit-exact. Classifiers skip softmax entirely: the largest logit is also the most probable class, so they only need an argmax.

### Evidence
- `docs/optimizations/transformers.md` (T12, T12b, T18); `include/*_params.svh` (`SCALE_SHIFT`).

## 22 — On to Transformers
Duration: 10 seconds | Window: 15:05–15:15

### On slide
- Attention Operation / Masking / Multi-headed / KV Cache
- On to Transformers
- BERT and GPT
- Architecture → Baseline bottlenecks and optimizations → Results

### Visual
A simple section divider with a large left-aligned title, teal model names and generous whitespace, matching the deck’s background and typography.

### Speaker notes
Now we move on to transformers: BERT and GPT. I will first recap the architecture, then explain what motivated our changes to the baseline, and finish with the measured results.

### Evidence
- Section transition introducing the transformer models on the following slide.

## 23 — BERT and GPT: models and shared architecture
Duration: 65 seconds | Window: 15:15–16:20

### On slide
| Configuration | BERT | GPT |
|---|---|---|
| Dataset | SST-2 | TinyStories |
| Task | Sentiment classification | Next-token prediction |
| Vocabulary | 2,048 tokens | 512 tokens |
| Context window | 32 tokens, including CLS | 32 tokens |
| Logical layers | 2 encoder layers | 2 decoder layers |
| Hidden width | 64 | 64 |
| Attention heads | 4 × 16 dimensions | 4 × 16 dimensions |
| FFN width | 256 | 256 |
| Attention visibility | Bidirectional | Causal |
| Output head | CLS vector → 2 sentiment logits | 512 next-token logits |
- Shared model structure: token and position embeddings → embedding LayerNorm → two transformer blocks → task head. Each block has self-attention, residual + LayerNorm, a 64 → 256 → ReLU → 64 FFN, then residual + LayerNorm.
- Why compact? A practical scale for correct RTL, simulation and synthesis; dimensions were not selected by an optimal-size sweep.

### Visual
The existing model comparison table and editable shared-block schematic remain unchanged. Amber arrows carry inputs into residual sums, rather than skipping attention or the FFN. The right bracket marks two logical layers.

### Speaker notes
We started with a compact BERT for SST-2 sentiment classification. The dimensions were a practical starting point, not the outcome of a size sweep: two layers, width 64 and four heads. SST-2 gives us a binary task while still exercising the encoder. The aim was correct RTL with manageable simulation and synthesis. We then used the same building blocks for a small GPT on TinyStories. As a quick recap: embeddings enter multi-head attention, then residual plus normalization, the feed-forward network, and another residual plus normalization. BERT uses bidirectional attention and a CLS classifier; GPT uses causal masking and a next-token head. One physical block runs the two logical layers with different weights. The RTL is modular, so adding decoder layers can reuse the existing attention, FFN and normalization blocks. We would still need to extend the layer controller, layer indexing and per-layer storage, then verify the deeper configuration.

### Evidence
- `../system_verilog/include/bert_params.svh` and `../system_verilog/include/gpt_params.svh` — topology and vocabulary sizes.
- `../system_verilog/rtl/transformer_block.sv` — attention, FFN, residual and LayerNorm order.
- `../system_verilog/rtl/gpt_decoder_top.sv` — reusable physical decoder block, but explicit `S_DEC_L0` / `S_DEC_L1` states and a one-bit layer ID. `transformer_block.sv` also accepts a one-bit layer ID; increasing `NUM_LAYERS` alone does not implement arbitrary depth.
- `../system_verilog/python/weight_gen/train_bert.py` and `../system_verilog/python/weight_gen/train_tinystories.py` — datasets and trained tokenizers.
- [Stanford SST documentation](https://github.com/stanfordnlp/sentiment-treebank) — binary versus five-class sentiment labels. The simpler task is a presentation rationale, not a measured SST-1/SST-2 hardware comparison.

## 24 — 1 · Share hardware when jobs do not overlap
Duration: 50 seconds | Window: 16:20–17:10

### On slide
- An earlier pre-sharing hierarchy showed three physical LayerNorm instances for embedding, LN1 and LN2. Across two logical layers they run as five non-overlapping calls, so one physical LayerNorm unit can serve them all. The categories group changes by motivation, rather than chronological implementation order.
- Matched sharing revision: BERT LUTs **109,922 → 79,191 (−28.0%)**, DSPs **640 → 512 (−20.0%)**, cycles **64,060 unchanged**; GPT LUTs **107,205 → 76,135 (−29.0%)**, DSPs **448 → 320 (−28.6%)**, cycles unchanged. Include both models' DSPs as rows in the resource table.
- Matched FFs: BERT **38,474 → 31,959 (−16.9%)**; GPT **39,552 → 33,068 (−16.4%)**, reflecting removal of duplicated register state.
- The displayed report is an earlier pre-sharing snapshot (111,310 top-level LUTs), not the 109,922-LUT before row of the matched revision.

### Visual
Compact LUT comparison table on the left; a shared datapath and five-call schedule on the right. The saved hierarchy excerpt sits below, with a short provenance caption. Typography follows the architecture slide; no oversized metric headlines.

### Speaker notes
The LUT count was higher than we expected for a small model. The hierarchy report revealed three separate LayerNorm units; the accompanying netlist analysis also traced variance logic into the parent hierarchy. Together, normalization was a major area cost. But these units never needed to run together. We replaced them with one unit and selected the input and parameters for each of five calls. LUTs fell by 28 percent for BERT and 29 percent for GPT. Removing duplicated registers also cut FFs by 16.9 and 16.4 percent, respectively. The matched cycle counts were exactly unchanged. The report image is an earlier snapshot. In a larger design, the same principle applies within a group of non-overlapping calls, rather than necessarily sharing globally.

### Evidence
- `docs/optimizations/transformers.md` — T15 shared LayerNorm matched BERT/GPT results and five sequential jobs. The documented counts are exactly cycle-identical: BERT 64,060 and GPT 52,087. Its netlist analysis attributes additional variance logic to the parent hierarchy; the displayed hierarchy excerpt alone does not establish the complete LayerNorm cost.
- `../benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt` and `assets/bert_layernorm_report_excerpt.png` — earlier report and rendered excerpt; distinct from the matched revision.

## 25 — 2 · Parallelize the dominant computation
Duration: 45 seconds | Window: 17:10–17:55

### On slide
- The FFN occupied **69% of BERT cycles** and **57% of GPT cycles**, yet only about 3% of LUTs. This made it the right place to spend extra arithmetic.
- `K_PAR=2` reduces two adjacent activation-weight terms per cycle. One packed activation read supplies both values; dual-port BRAM supplies two weight rows. Accumulation, bias, requantization and output remain bit-exact.
- Matched full runs: BERT **97,848 → 64,060 cycles (−34.5%)**; GPT **72,527 → 52,087 (−28.2%)**. LUTs rise about **1.5%** and FFs about **0.6%** in both models; BRAM and DSP count are unchanged. Matched FFs: BERT **41,896 → 42,164**; GPT **43,100 → 43,365**.

### Visual
Bars labelled “Cycles spent in the FFN” and a matched cycle table on the left; two operand pairs, parallel multipliers, an adder and the unchanged accumulator on the right. Metrics use body-sized table text.

### Speaker notes
Area was only one bottleneck. In the simulation waveforms, the FFN occupied long stretches of execution; the measured profile put it at 69 percent of BERT cycles and 57 percent of GPT cycles. That motivated spending a little more hardware there. As discussed in the CNN section, K_PAR processes multiple terms of a dot product in parallel. We brought that same idea into the transformer FFN: with K_PAR equal to two, each output lane accumulates two products per cycle. One packed activation read and two weight-memory ports feed the calculation. Complete-run cycles fall by 34.5 and 28.2 percent, for about 1.5 percent more LUTs and 0.6 percent more FFs. BRAM and DSP counts stay unchanged, and checked outputs match.

### Evidence
- `docs/optimizations/transformers.md` — T13 profile (69% BERT / 57% GPT), hardware mapping and matched full-top measurements.
- `../system_verilog/rtl/ffn_core.sv` and `../system_verilog/rtl/packed_row_ram_2r.sv` — implemented two-way reduction and two-read weight storage.

## 26 — 3 · Shorten the critical path
Duration: 45 seconds | Window: 17:55–18:40

### On slide
- After earlier optimization, one 23÷13-bit softmax divide was the longest single-cycle path. The first timing-closing iterative milestone reused a six-step restoring-divider stage for **four cycles**.
- Matched BERT post-synthesis critical period **16.074 → 7.537 ns**; complete-run cycles **97,754 → 97,853 (+99, +0.10%)**. Exact integer quotient and bit-exact regression were retained.
- Matched BERT FFs: **43,468 → 46,354 (+2,886; +6.6%)**. The iterative divider retains intermediate state in registers.
- This slide isolates the measured four-cycle clock-versus-cycle tradeoff. Routed validation is presented with the final combined results on slide 29.

### Visual
Compact critical-period and cycle table on the left, followed by the +99-cycle tradeoff. On the right, a restoring-divider stage feeds remainder/quotient registers and a feedback arrow shows iterative reuse. The clock tradeoff is explained without a large numeric headline.

### Speaker notes
Cycle profiling tells us where execution time goes; timing reports tell us what limits the clock. Here the softmax divide was the longest path. We kept the integer calculation exact but reused a shorter divider stage across four cycles. The same division work is spread across clock edges, so less logic must settle within one cycle. The estimated critical period falls from 16.074 to 7.537 ns, while the complete BERT run gains only 99 cycles. Retaining intermediate divider state raises FF usage by 6.6 percent. At a fixed clock this improves timing closure, not cycle count.

### Evidence
- `docs/benchmarks/transformers.md` — T12/T12b post-synthesis path, exactness, cycles and separately routed timing.
- `docs/optimizations/transformers.md` — T12/T12b notes on the iterative divider and four-cycle comparison.

## 27 — 4 · Remove intermediate storage and copying
Duration: 45 seconds | Window: 18:40–19:25

### On slide
- Lead example: score groups now feed softmax as matmul produces them, removing four intermediate score RAMs and the reread stage. In its matched six-cycle-divider comparison, BRAM falls **149 → 131** for BERT and **135.5 → 117.5** for GPT: **18 tiles per model**. BERT also saves **603 cycles**; GPT saves **140**.
- Supporting examples from separate revisions: direct writes to Kᵀ remove the K copy/transpose (**eight BRAM tiles per model**); one packed X RAM removes activation reloads and private head copies (**six BRAM tiles per model**).
- These separate matched improvements are not additive.

### Visual
A compact score-delivery comparison and two supporting examples occupy the left column. Aligned vertical before/after paths on the right show the removed score RAM.

### Speaker notes
Next we looked at movement that did no useful computation. Matmul wrote scores into RAM, then reread them for softmax. Direct delivery removes that intermediate store: softmax starts when the row is complete, and can overlap the next row’s score computation. This saves 18 BRAM tiles per model, plus 603 BERT cycles and 140 GPT cycles in the matched comparison. Direct K-transpose writes and shared packed activations apply the same idea elsewhere. The tradeoff is tighter producer-consumer coordination. These figures come from separate matched comparisons.

### Evidence
- `docs/optimizations/transformers.md` — T19 direct scores on the same divider setting, T16 direct Kᵀ, T17 packed X matched revisions.
- `../system_verilog/rtl/attention_core.sv`, `../system_verilog/rtl/matmul_v2.sv` — implemented path.

## 28 — 5 · Skip unnecessary work
Duration: 55 seconds | Window: 19:25–20:20

### On slide
- **BERT:** earlier layer computes all rows. The final layer computes only the CLS query and output, retaining every token's K/V context.
- Paired demo: **103,903 → 58,147 cycles; 44.0% fewer cycles**. Baseline computes all final-layer rows; CLS features and logits match.
- **GPT:** compute the new token's Q/K/V, append its K/V to the cache, and reuse earlier K/V for attention.
- Paired demo: **529,795 → 44,885 cycles; 91.5% fewer cycles**. Six prompt tokens plus five generated tokens; generated IDs match.
- Explicit GPT baseline: **recompute all 32 padded rows each step**.

### Visual
Two compact, aligned diagrams each show one query, the retained K/V context, attention, and a simple output label. BERT keeps all tokens' K/V; GPT highlights the newly appended cache row. A single small comparison table below both diagrams holds the baselines, cycle counts, and 44.0% / 91.5% reductions at body-text size. No standalone metric headlines.

### Speaker notes
The last category uses what each model actually consumes. BERT’s classifier needs only CLS, so we compute only the final layer’s CLS output. Earlier layers still process every token, and final-layer keys and values retain the full context. The paired demo saves 44 percent of cycles with matching logits. GPT uses causal attention, so previous tokens’ keys and values remain reusable when a new token arrives. We cache them and compute the new row. Our demo saves 91.5 percent, but its uncached baseline recomputes all 32 padded rows each step. That percentage belongs to this comparison; it is not an additional gain to multiply into the final results.

### Evidence
- `../testing/README.md` — commands for the CLS-only and KV-cache comparisons.
- `docs/optimizations/transformers.md`, `bert_nocls` and `bert_current` runs — 103,903 versus 58,147 cycles; matching CLS features/logits.
- `docs/optimizations/transformers.md`, `gpt_nokv` and `gpt_current` runs — 529,795 versus 44,885 cycles; matching generated IDs.
- Cycle reductions from those runs: BERT reduction 44.037227% and GPT reduction 91.528%.
- BERT changes the last-layer flag in a separate build; it is not a runtime mode switch. Its final Q, scores, AV, output projection, FFN and both LayerNorm calls compute row 0; K/V retain all 32 rows. GPT prompt processing fills the cache before generation.

## 29 — Results · Do the gains survive place and route?
Duration: 55 seconds | Window: 20:20–21:15

### On slide
| Cumulative full-top RTL metric | BERT baseline → final | Reduction | GPT baseline → final | Reduction |
|---|---:|---:|---:|---:|
| Cycles / complete run | 97,622 → 58,149 | 40.4% | 72,390 → 44,887 | 38.0% |
| LUTs / post-synthesis | 187,618 → 73,334 | 60.9% | 284,092 → 70,126 | 75.3% |
| FFs / post-synthesis | 52,395 → 32,658 | 37.7% | 51,828 → 34,745 | 33.0% |
| BRAM tiles / post-synthesis | 178 → 116 | 34.8% | 164.5 → 102.5 | 37.7% |
| DSPs / post-synthesis | 2,176 → 512 | 76.5% | 2,176 → 320 | 85.3% |
- Workloads: BERT one classification; GPT six prompt plus five generated tokens.
- **Both meet 100 MHz after routing**, with positive hold slack and zero routing errors.
| Model | Routed setup slack | Limiting path: shared LayerNorm |
|---|---:|---|
| BERT | +2.516 ns | LayerNorm – normalization step |
| GPT | +2.504 ns | LayerNorm – variance calculation |
- Next timing bottleneck: LayerNorm arithmetic and its interconnect.
- Post-synthesis resource ceiling: **23 BERT or 24 GPT copies**, each model alone. Excludes integration overhead; not board-tested.
- P16, XCU250, Vivado 2022.1; 10 ns target.

### Visual
A compact five-row cumulative table above a routed-timing table. Use teal emphasis for the percentage reductions beside each model’s baseline and final values, a modest 100 MHz headline, and name the two LayerNorm paths. Below the resource table, show the projected capacity of 23 BERT or 24 GPT copies, each model alone. Keep post-synthesis resource comparisons distinct from separate physical implementation results.

### Speaker notes
Finally, the cumulative comparison shows 40.4 percent fewer BERT cycles and 38.0 percent fewer GPT cycles, alongside the resource reductions in the table. FFs also fall by 37.7 percent for BERT and 33.0 percent for GPT. The post-synthesis resource budget projects up to 23 BERT copies or 24 GPT copies on the XCU250, each model alone. That is a resource ceiling before integration overhead, not a verified multi-copy implementation. We used 100 MHz as a common benchmark target across models and revisions. Our objective was to reduce resources and execution cycles while meeting that timing constraint. Separate routed checks pass setup and hold, with about plus 2.5 ns setup slack and no routing errors. Shared LayerNorm now limits timing. This is not the maximum clock: a separate GPT run targeting 6 ns reached a 6.052 ns timing estimate, missing by 0.052 ns. These are implementation results, not measured board throughput.

### Evidence
- `docs/optimizations/transformers.md` — cumulative T0/current tables, and BERT/GPT final implementation summaries.
- `docs/benchmarks/transformers.md` — full-top cycle/resource data and routed critical paths.
- `docs/benchmarks/gpt_place_and_route.md` — GPT routed timing and scope.
- The paired demos report 58,147 / 44,885 cycles; full-top counters report 58,149 / 44,887. Their two-cycle differences are counter conventions, not improvements.
- GPT's cumulative baseline already uses caching; do not apply the 91.5% paired reduction to its baseline again. The cumulative history includes several changes beyond the examples shown.
- Copy estimate: take the minimum whole-copy count across 1,728,000 LUTs, 3,456,000 FFs, 2,688 BRAM tiles and 12,288 DSPs. BERT limits are 23 / 105 / 23 / 24; GPT limits are 24 / 99 / 26 / 38. Counts use the post-synthesis totals displayed above, matching `docs/benchmarks/transformers.md`, “Current design (T13–T20)”. Assume shared host I/O rather than separate external pins per copy; shell/control overhead, bandwidth, power and multi-copy routing/timing are not included.
- Route runs have their own resource totals; the table deliberately retains the standalone post-synthesis cumulative comparison. Do not pair unrelated synthesis WNS with routed timing. Routed hold slack is +0.009 ns BERT / +0.005 ns GPT.
- BERT's critical path is `rsqrt_addr_reg → pp_in_data_reg[38]` (59.3% routing); GPT's is `mean_val_reg → vsum_reg` (66.6% routing). The 10 ns constraint is a comparison target, not a proven maximum clock or a standard.
- The separate GPT 6 ns target run reached a 6.052 ns timing estimate (WNS −0.052 ns), narrowly missing the tighter constraint; see `docs/benchmarks/gpt_place_and_route.md`, “6 ns target”.
- Generated GPT IDs 9, 40, 53, 66, 26 match the INT8 Python reference. Correct RTL execution, not predictive accuracy, is the validation objective.

## 30 — Unified top · One accelerator, five models
Duration: 60 seconds | Window: 21:15–22:15

### On slide
- Host sets a 3-bit model_sel, writes the input over one shared 64-bit bus, pulses start; demux + control FSM → five engines → output mux + argmax + cycle counter.
| Model | model_sel | Cycles | At 100 MHz |
|---|:---:|---:|---:|
| MLP | 000 | 29,481 | 0.29 ms |
| LeNet-5 | 001 | 10,324 | 0.10 ms |
| DS-CNN-S | 010 | 50,162 | 0.50 ms |
| BERT | 011 | 58,149 | 0.58 ms |
| GPT (5 tokens) | 100 | 44,887 | 0.45 ms |
- All five bit-exact with the Python INT8 reference.
- Two lane widths (P = 8; transformer P = 16); CNN streaming (LeNet one result every 6,112 cycles); layer reuse and GPT KV cache (5,519 cycles per token).

### Visual
Editable block diagram on the left; cycles table on the right; three cards along the bottom.

### Speaker notes
Instead of five separate designs, we built one accelerator with one interface. The host picks a model with model_sel, writes the input over a shared 8-lane INT8 bus, and pulses start. A small FSM routes the data to that engine, and an output mux returns the logits, the class or GPT's tokens, and a cycle count. All five models are bit-exact with our Python reference, and each finishes in under 0.6 milliseconds at 100 megahertz. Each engine runs at its best width: 8 lanes for the CNNs and MLP, 16 inside the transformers. The two CNNs are pipelined, so the next image goes in before the previous one is out, and results come back in order with an ID. And the transformers reuse one physical block for all their layers, with a KV cache for GPT.

### Evidence
- `docs/models/unified_top.md` — interface, cycles, CNN streaming.
- `docs/benchmarks/transformers.md` — GPT per-token cycles.

## 31 — Contributions
Duration: 15 seconds | Window: 22:15–22:30

### On slide
| Member | Work |
|---|---|
| Arjav Jain | Matmul, MLP (and optimizations), INT8 hardware; LayerNorm, Softmax, Unified top |
| Harit Mangal | LeNet and AudioCNN: complete RTL implementation, architectural and performance optimizations, verification, and benchmarking |
| Krish Jain | BERT, GPT (Transformers and optimizations) |

### Visual
One table, shown in full on a single reveal with all three members visible at once.

### Speaker notes
Finally, the split of work. Arjav built the matmul engine, the MLP, the INT8 hardware, LayerNorm, softmax and the unified top. Harit handled complete RTL implementation, architectural and performance optimizations, verification, and benchmarking for LeNet and AudioCNN. Krish built the transformers, BERT and GPT, and their optimizations. Thank you.

### Evidence
- Team record.
