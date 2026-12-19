> **Audio benchmark provenance:** All AudioCNN figures in this ledger were measured for the retired 40×100 two-convolution model. They are not DS-CNN-S results. See [docs/models/audio.md](../models/audio.md) for the active model.

# Unified Accelerator Benchmark Ledger

> **Transformer provenance:** BERT and GPT figures in this ledger are the corrected trained-weight baseline (T0), not the current design. `P` values other than 16 are now supported through `TRANSFORMER_P` and table repacking, so the `N/A` entries record the state at that time. Current results are in [docs/benchmarks/transformers.md](transformers.md). Logits in this log come from earlier weights.

This file tracks the original baseline and the corrected RTL state. Numbers are comparable only when the source state, Vivado version, FPGA part, clock constraint, synthesis strategy, memory images, and test vectors are identical.

## Fixed methodology

- RTL top: `unified_accelerator_top`
- Parallelism sweep: `P = 1, 2, 4, 8, 16, 32`
- Functional evaluation: golden-output RTL simulation plus accelerator cycle counter
- Resource evaluation: Vivado post-synthesis utilization
- Timing evaluation: Vivado post-synthesis WNS at one fixed clock constraint
- Power: Vivado vectorless post-synthesis estimate, labelled as an estimate
- Original comparison revision: `99c2e75` (`Wrapper Done`)
- Corrected benchmark revision: `8030bc4` (`fixes`), based on `1b9e5fe` with the SystemVerilog fixes introduced by `982f809`
- Optimization state: interface, memory-layout, warning-remediation, and correctness fixes are present; corrected results are not silently compared with the original RTL

- FPGA part: `xcu250-figd2104-2L-e`
- Vivado: 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)

## Baseline reproducibility audit

| Check | Result | Notes |
|---|---:|---|
| Unified RTL and testbench, all six `P` values | Passes elaboration | Icarus exits successfully for `P=1, 2, 4, 8, 16, 32`. Inputs and outputs now use calculated row counts, sufficient address widths, output groups, and a valid-lane mask. |
| LeNet and AudioCNN, all six `P` values | Pass | Dedicated self-checking RTL simulations match their Python golden outputs. |
| BERT/GPT memory provenance | Pass | Transformer tables were regenerated with `train_bert.py` and `train_tinystories.py`. Outputs from the deleted seeded-random generators are excluded. Both trained/quantized top-level RTL regressions pass bit-exactly. |
| Transformer unit regressions | Pass | LayerNorm and Softmax each pass all 80 focused checks. The Softmax golden now uses the RTL exponential-ROM score step of `0.125`; its previous `1.0` assumption caused 56 false mismatches. |
| MLP memories | Functional checkpoint unavailable | The ignored PyTorch checkpoint and FashionMNIST artifacts are absent. Deterministic nonzero synthesis-only ROMs preserve structure but are never used for an accuracy claim. |

The low-`P` interface limitations in the original audit were repaired by `982f809`. The corrected sweep reports the fixed interface as a separate source state.

### Baseline-enabling synthesis fix

Vivado 2022.1 rejected the original `lenet.sv:320` because it selected ten bits from the seven-bit `c2_pp_addr`. Icarus also warned that it was filling the out-of-range upper bits with X. The expression was changed to `PING_AW'(c2_pp_addr)`, an explicit zero-extension to the destination width. This preserves the intended numeric address and removes X-valued/out-of-range behavior; it is a correctness and tool-portability fix, not a performance optimization.

## Corrected baseline functional simulation

The active trained-weight baseline is **PASS** for both transformers at their canonical `P=16`: BERT passes in 97,622 cycles and GPT passes in 72,390 cycles.

| P | MLP | LeNet | AudioCNN | BERT (trained) | GPT (trained) | Corrected result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | Unavailable | Pass / 426,922 | Pass / 1,456,336 | N/A | N/A | MLP checkpoint absent; transformer flow is canonical `P=16`. |
| 2 | Unavailable | Pass / 213,934 | Pass / 731,928 | N/A | N/A | Unified testbench elaborates, but transformer tables are not defined for this `P`. |
| 4 | Unavailable | Pass / 117,870 | Pass / 369,756 | N/A | N/A | Unified testbench elaborates, but transformer tables are not defined for this `P`. |
| 8 | Unavailable | Pass / 59,510 | Pass / 188,670 | N/A | N/A | Unified testbench elaborates, but transformer tables are not defined for this `P`. |
| 16 | Unavailable | Pass / 40,876 | Pass / 117,646 | **PASS / 97,622** | **PASS / 72,390** | Both transformer tops pass bit-exactly against their trained/quantized integer goldens. |
| 32 | Unavailable | Pass / 38,916 | Pass / 114,610 | N/A | N/A | Unified testbench elaborates, but transformer tables are not defined for this `P`. |

`Unavailable` records the missing trained MLP checkpoint rather than implying a run is still active. `N/A` means the trained transformer export and architecture are canonical `P=16`, so another `P` would require a separately repacked and verified model. Remote synthesis status is tracked separately below and does not change these functional PASS results.

### LeNet parallelism tradeoff

All six dedicated LeNet simulations produced the same ten golden logits. Cycles measure the testbench's accelerator execution interval and exclude input loading.

| P | Correctness | Cycles | Latency at 100 MHz (ms) | Speedup vs P=1 |
|---:|---|---:|---:|---:|
| 1 | Pass | 426,922 | 4.26922 | 1.000x |
| 2 | Pass | 213,934 | 2.13934 | 1.996x |
| 4 | Pass | 117,870 | 1.17870 | 3.622x |
| 8 | Pass | 59,510 | 0.59510 | 7.174x |
| 16 | Pass | 40,876 | 0.40876 | 10.444x |
| 32 | Pass | 38,916 | 0.38916 | 10.970x |

The diminishing return above `P=8` is real for this architecture: several LeNet layers have fewer than 16 output channels, so wider lanes are idle while serial reduction and fixed controller/pooling overhead remain.

### LeNet stage cycles

Stage boundaries come from the existing `tb_lenet.sv` state-transition trace. Conv stage values include their two-cycle post-processing drain. The five-cycle control overhead covers the initial/start-state transitions not assigned to a compute stage.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |
| 32 | 20,394 | 1,177 | 15,110 | 151 | 1,611 | 372 | 96 | 5 | 38,916 |

At `P=16`, Conv1 is 49.9% and Conv2 is 37.0% of total cycles. Conv1 stops improving beyond `P=8` because it has only six output channels; Conv2 stops beyond `P=16` because it has sixteen. FC2 also stops improving because it has only ten outputs. Conv3 and FC1 still improve at `P=32`, but together they are too small to offset the idle-lane and fixed overhead elsewhere.

### AudioCNN parallelism and stage cycles

The table below records the earlier sequential-pooling RTL revision. The
current fused, overlapping AudioCNN has separate measured simulation cycles
and correctness checks in [docs/models/audio.md](../models/audio.md). Its resource and
timing numbers have not yet been remeasured; do not apply the older synthesis
rows to the new RTL.

All six `P` values match the Python golden logits exactly. For `P=1`, lane-index signals use a one-bit fallback because `$clog2(1)` is zero. Stages are measured from each `*_START` state to the next stage's `*_START`; the one remaining cycle is final controller overhead.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Flatten | FC1 | FC2 | Control | Total | Latency at 100 MHz (ms) | Speedup vs P=2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 271,863 | 44,689 | 921,258 | 17,665 | 11,778 | 188,429 | 653 | 1 | 1,456,336 | 14.56336 | 0.503x |
| 2 | 137,799 | 22,345 | 461,034 | 8,833 | 7,362 | 94,221 | 333 | 1 | 731,928 | 7.31928 | 1.000x |
| 4 | 70,767 | 11,173 | 230,922 | 4,417 | 5,154 | 47,117 | 205 | 1 | 369,756 | 3.69756 | 1.979x |
| 8 | 37,251 | 5,587 | 115,866 | 2,209 | 4,050 | 23,565 | 141 | 1 | 188,670 | 1.88670 | 3.879x |
| 16 | 37,251 | 5,587 | 58,338 | 1,105 | 3,498 | 11,789 | 77 | 1 | 117,646 | 1.17646 | 6.222x |
| 32 | 37,251 | 5,587 | 58,338 | 1,105 | 6,350 | 5,901 | 77 | 1 | 114,610 | 1.14610 | 6.386x |

At `P=16`, Conv2 is 49.6% and Conv1 is 31.7% of total cycles. `P=32` cannot accelerate either convolution because their output-channel counts are 8 and 16; it only halves FC1. Flattening actually regresses from 3,498 to 6,350 cycles because the controller serially scans all 32 lanes even though only 16 channels are valid. This directly supports replacing the scalar flatten buffer with streaming/repacking.

### BERT canonical trained-weight Icarus profile (`P=16`)

The exact 32-token input is:

```text
IDs:  [101, 6, 259, 1137, 2005, 118, 39, 90, 1012, 102,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Text: [CLS] a great movie for the whole family . [SEP] [PAD] x22
```

The IDs are the repository's compact SST-2 vocabulary mapping, which preserves the listed fixed IDs. They are not IDs from a stock pretrained BERT tokenizer.

| Phase | Cycles | Share of total |
|---|---:|---:|
| Embedding | 867 | 0.9% |
| Layer 0 buffer load | 2,176 | 2.2% |
| Layer 0 encoder, all 32 tokens | 85,085 | 87.2% |
| Layer 1 buffer load | 2,176 | 2.2% |
| Layer 1 encoder, `[CLS]` only | 7,306 | 7.5% |
| Classifier | 5 | <0.1% |
| Controller/unassigned | 7 | <0.1% |
| **Total** | **97,622** | **100%** |

The `[CLS]` last-layer optimization reduces encoder compute from 85,085 to 7,306 cycles (91.4%). At 100 MHz, total latency is 0.97622 ms. The corrected packed synchronous activation buffers take 2,176 cycles per layer load, 128 cycles more than the old flat-array run.

Correctness is **PASS** with trained weights. Icarus reports all 64 Layer-1 `[CLS]` features and both classifier logits bit-exact with the integer Python golden. RTL and Python both produce logits `[-3124, 4795]` and predict class 1 (positive).

The exact externally visible comparison is:

| Source | Negative logit | Positive logit | Predicted class |
|---|---:|---:|---:|
| Python trained/quantized golden | -3124 | 4795 | 1 (positive) |
| RTL / Icarus | -3124 | 4795 | 1 (positive) |

The trained PyTorch model reached 79.47% best validation accuracy on SST-2 before quantization/export. That software accuracy and the bit-exact RTL check answer different questions: the former measures model quality, while the latter verifies hardware equivalence for the canonical input.

### GPT canonical trained-weight Icarus profile (`P=16`)

The exact six-token prompt is `[45, 50, 9, 39, 37, 10]`, which the vocabulary decodes as “once upon a time there was.” The trained integer golden continues it with `[9, 40, 53, 66, 26]`, or “a little girl named lily.”

| Metric | Result |
|---|---:|
| Prompt tokens | 6 |
| Newly generated tokens | 5 |
| Total tokens | 11 |
| Total cycles | 72,390 |
| Latency at 100 MHz | 0.72390 ms |
| Steady-state cycles per generated token | 8,303 |

After prompt prefill, successive token-completion timestamps are 39,176, 47,479, 55,782, 64,085, and 72,388 cycles, exactly 8,303 cycles apart. Within a steady-state token, the dominant stages are decoder layer 0 (3,004 cycles), decoder layer 1 (3,004 cycles), and LM head/argmax (2,058 cycles). The corrected packed synchronous buffers require 68 cycles for each of the three scalar loads, four cycles more per load than the old flat-array flow and 12 additional cycles per generated token.

Correctness is **PASS**. All six prompt tokens and all five generated tokens match the trained/quantized Python integer golden:

```text
Python golden: [9, 40, 53, 66, 26]
RTL / Icarus:  [9, 40, 53, 66, 26]
```

The complete Python and RTL sequences are therefore:

```text
Python: [45, 50, 9, 39, 37, 10, 9, 40, 53, 66, 26]
RTL:    [45, 50, 9, 39, 37, 10, 9, 40, 53, 66, 26]
```

Icarus does not propagate the unpacked output-array port to the testbench net and displays `X` there. The testbench therefore reads the same DUT output storage hierarchically for its Icarus regression; the external unpacked port still requires an XSIM check. Any token mismatch now calls `$fatal`, so a failed comparison returns a failing simulation status.

## Baseline Vivado synthesis

The full unified top is synthesized once at canonical `P=16`; it instantiates all five accelerators simultaneously. The `P` scaling sweep is performed on the independently verified LeNet and AudioCNN tops so that six copies of the very expensive transformer-heavy unified synthesis are not mistaken for useful model-level scaling data.

### Per-model synthesis sweep

| Model | P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Estimated Fmax (MHz) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LeNet | 1 | 2,449 | 2,101 | 23.5 | 7 | +2.187 | 127.99 | Pass |
| LeNet | 2 | 3,415 | 2,683 | 27 | 17 | +2.125 | 126.98 | Pass |
| LeNet | 4 | 5,280 | 4,056 | 33 | 33 | +1.899 | 123.44 | Pass |
| LeNet | 8 | 9,151 | 6,825 | 40.5 | 64 | -0.656 | 93.84 | Pass; misses 100 MHz |
| LeNet | 16 | 16,163 | 11,813 | 50.5 | 128 | -9.152 | 52.21 | Pass; misses 100 MHz |
| LeNet | 32 | 29,912 | 22,239 | 70 | 256 | -26.380 | 27.49 | Pass; misses 100 MHz |
| AudioCNN | 1 | 810 | 1,043 | 2 | 0 | +6.576 | 292.06 | Pass |
| AudioCNN | 2 | 1,060 | 1,132 | 3 | 4 | +6.576 | 292.06 | Pass |
| AudioCNN | 4 | 4,581 | 3,490 | 68 | 24 | +1.558 | 118.46 | Pass |
| AudioCNN | 8 | 7,694 | 5,884 | 73.5 | 48 | -1.337 | 88.21 | Pass; misses 100 MHz |
| AudioCNN | 16 | 12,170 | 8,983 | 77 | 82 | -9.683 | 50.81 | Pass; misses 100 MHz |
| AudioCNN | 32 | 21,137 | 15,507 | 100 | 150 | -27.730 | 26.50 | Pass; misses 100 MHz |

The earlier original-plus-address-cast LeNet `P=16` point (13,350 LUTs, 9,171 registers, 37.5 BRAM tiles, 128 DSPs, and +2.483 ns WNS) is historical only. It is not substituted for the corrected-revision result above. These are pre-place-and-route figures; estimated Fmax is calculated as `1000 / (10 - WNS)` and is not a routed Fmax.

### Per-model minimum latency and board replication

The selected XCU250 provides 1,728,000 LUTs, 3,456,000 FFs, 2,688 BRAM tiles, and 12,288 DSPs. Estimated minimum compute latency combines the measured accelerator cycles with the post-synthesis timing estimate: `cycles / (estimated Fmax in MHz * 1000)` milliseconds. It is therefore a pre-place-and-route estimate, not a timing-closed guarantee.

| Model | P | Cycles | Estimated Fmax (MHz) | Estimated minimum latency (ms) | LUT use | FF use | BRAM use | DSP use | Ideal max instances | Limiting resource | Ideal aggregate throughput (inferences/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| LeNet | 1 | 426,922 | 127.99 | 3.33559 | 0.142% | 0.061% | 0.874% | 0.057% | 114 | BRAM | 34,177 |
| LeNet | 2 | 213,934 | 126.98 | 1.68479 | 0.198% | 0.078% | 1.004% | 0.138% | 99 | BRAM | 58,761 |
| LeNet | 4 | 117,870 | 123.44 | 0.95488 | 0.306% | 0.117% | 1.228% | 0.269% | 81 | BRAM | 84,827 |
| LeNet | 8 | 59,510 | 93.84 | 0.63416 | 0.530% | 0.197% | 1.507% | 0.521% | 66 | BRAM | 104,075 |
| LeNet | 16 | 40,876 | 52.21 | 0.78292 | 0.935% | 0.342% | 1.879% | 1.042% | 53 | BRAM | 67,695 |
| LeNet | 32 | 38,916 | 27.49 | 1.41564 | 1.731% | 0.643% | 2.604% | 2.083% | 38 | BRAM | 26,843 |
| AudioCNN | 1 | 1,456,336 | 292.06 | 4.98643 | 0.047% | 0.030% | 0.074% | 0.000% | 1,344 | BRAM | 269,532 |
| AudioCNN | 2 | 731,928 | 292.06 | 2.50609 | 0.061% | 0.033% | 0.112% | 0.033% | 896 | BRAM | 357,529 |
| AudioCNN | 4 | 369,756 | 118.46 | 3.12136 | 0.265% | 0.101% | 2.530% | 0.195% | 39 | BRAM | 12,495 |
| AudioCNN | 8 | 188,670 | 88.21 | 2.13887 | 0.445% | 0.170% | 2.734% | 0.391% | 36 | BRAM | 16,831 |
| AudioCNN | 16 | 117,646 | 50.81 | 2.31541 | 0.704% | 0.260% | 2.865% | 0.667% | 34 | BRAM | 14,684 |
| AudioCNN | 32 | 114,610 | 26.50 | 4.32491 | 1.223% | 0.449% | 3.720% | 1.221% | 26 | BRAM | 6,012 |

`Ideal max instances` is `floor(min(board capacity / one-instance use))` across LUTs, FFs, BRAMs, and DSPs. `Ideal aggregate throughput` assumes all those instances run independently and continuously at the listed estimated Fmax. Both are resource-arithmetic upper bounds: replicated placement/routing, clock distribution, memory and I/O bandwidth, host interfaces, power, and board infrastructure can reduce the realizable count and frequency. In particular, the sharp AudioCNN BRAM jump from `P=2` to `P=4` reflects the measured synthesis result and makes `P=2` the arithmetic throughput optimum, while LeNet's corresponding optimum is `P=8`.

Resource use rises monotonically with `P`, while the functional cycle tables show sharply diminishing throughput returns above `P=8` or `P=16`. For LeNet, moving from `P=16` to `P=32` improves latency only 4.8% (40,876 to 38,916 cycles) but increases LUTs 85.1%, registers 88.3%, BRAM tiles 38.6%, and DSPs 100%. For AudioCNN, the same change improves latency only 2.6% (117,646 to 114,610 cycles) while increasing LUTs 73.7%, registers 72.6%, BRAM tiles 29.9%, and DSPs 82.9%.

The first reporting-script version incorrectly queried the `PRIMITIVE_GROUP` cell property and generated four `[Vivado 12-180] No cells matched ...` warnings, producing zeros in `summary.csv`. Those zeros were discarded. The values above come from the authoritative `utilization.rpt`; the script now parses those architectural totals directly.

### Full unified-top synthesis

| P | Synthesis | LUT | FF | BRAM | DSP | WNS (ns) | Estimated Fmax (MHz) | Vectorless power (W) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | N/A | | | | | | | |
| 2 | N/A | | | | | | | |
| 4 | N/A | | | | | | | |
| 8 | N/A | | | | | | | |
| 16 | **Completed** | 423,405 | 124,161 | 525.5 | 4,630 | -24.699 | 28.82 | 11.405 |
| 32 | N/A | | | | | | | |

Raw Vivado reports will be retained under a directory named by revision, part, clock, and `P`. A failed synthesis is a benchmark result and will include its Vivado error rather than a blank or estimated resource count.

The corrected-revision unified `P=16` run completed on the IITD course server with Vivado 2022.1: 0 errors and 0 critical warnings. It does not meet the 10 ns constraint. `10.000 - (-24.699) = 34.699 ns` gives the post-synthesis critical-path estimate and 28.82 MHz estimated Fmax. Vectorless power is 11.405 W (8.288 W dynamic and 3.117 W device static); this is a tool estimate, not measured board power. The remaining unified `P` rows are intentionally not extrapolated because only canonical `P=16` has valid transformer packing.

## Optimization comparisons

The corrected revision already contains packed transformer buffers, AudioCNN flatten streaming, flattened logit storage, LayerNorm ROM cleanup, and wrapper/interface fixes. Resource or timing improvements are claimed only after a fresh Vivado run at the same part, clock, tool version, and memory contents. Later changes must report correctness, cycles, resources, timing, and percentage deltas against an explicitly named source revision.
