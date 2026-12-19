# GPT Place and Route Results

Every number in the current section comes from the out-of-context implementation runs of `gpt_decoder_top`, and is routed unless labelled post-synthesis. Results from the separate standard synthesis run and simulation cycle counts are in [`docs/benchmarks/transformers.md`](transformers.md).

> [!IMPORTANT]
> **The current GPT design meets 100 MHz after place and route.**
>
> | Setup WNS | Routed Fmax | Hold WHS | Routing errors | LUT | FF | BRAM | DSP | Power (estimate) |
> |---:|---:|---:|---:|---:|---:|---:|---:|---:|
> | **+2.504 ns** | **133.4 MHz** | +0.005 ns | **0** | 68,640 | 34,745 | 102.5 | 320 | 3.940 W |

## Current design (T13–T20)

### Run

| Item | Value |
|---|---|
| Design | `gpt_decoder_top`, `P = 16`, `DIV_CYCLES = 8`, trained tables in `mem/gpt/` |
| FPGA | `xcu250-figd2104-2L-e` |
| Tool | Vivado 2022.1, batch mode |
| Clock constraint | 10.000 ns (100 MHz) |
| Script | [`vivado/benchmark_module_impl.tcl`](../../system_verilog/vivado/benchmark_module_impl.tcl) |
| Steps | `opt_design`, `place_design`, `phys_opt_design`, `route_design` |
| Date | 31 October 2026 |
| Local reports (gitignored) | `benchmark_results/tx_T21final_impl_xcu250_2L_100mhz/gpt_decoder_top/` |

The server's RTL, includes, Tcl scripts and 36 weight tables were checked by hash against the tested copy before the run. The run is out of context, with the clock driven by a declared global buffer, because the top has more ports than the package has pins.

### Timing

| Metric | Value |
|---|---:|
| Setup WNS | **+2.504 ns** |
| Critical path (`10 - WNS`) | 7.496 ns |
| Routed Fmax (`1000 / critical path`) | **133.4 MHz** |
| Setup TNS | 0.000 ns |
| Setup failing endpoints | 0 of 82,894 |
| Hold WHS | +0.005 ns |
| Hold failing endpoints | 0 of 82,894 |
| Pulse width WPWS | +4.458 ns |
| Post-synthesis WNS, this run | +4.992 ns (199.7 MHz) |
| Setup WNS after placement | +3.107 ns |
| Lost in placement | 1.885 ns |
| Lost between placement and final routing | 0.603 ns |

Placement and routing cost 2.488 ns in total, against 0.874 ns on the same basis in the T12b run (+2.600 ns to +1.726 ns). The 10 ns target accounts for much of this: see [6 ns target](#6-ns-target). The 194.4 MHz (+4.855 ns, 70,126 LUT) in `docs/benchmarks/transformers.md` comes from the separate in-context synthesis run `tx_T21final_xcu250_2L_100mhz`, so it is not this run's starting point.

**The shared LayerNorm now limits the clock.** All 10 worst setup paths are inside it.

| Item | Worst path | Next path group |
|---|---|---|
| Slack | +2.504 ns | +2.807 ns |
| Source | `u_decoder/u_ln/u_ln/mean_val_reg[2]` | `u_decoder/u_ln/u_ln/rsqrt_addr_reg` (a ROM clock pin) |
| Destination | `u_decoder/u_ln/u_ln/vsum_reg_reg[21]` | `u_decoder/u_ln/u_ln/pp_in_data_reg[28]` (DSP) |
| Data-path delay | 7.258 ns | 6.939 ns |
| Logic | 2.422 ns (33.4%) | 2.593 ns (37.4%) |
| Routing | 4.836 ns (66.6%) | 4.346 ns (62.6%) |
| Logic levels | 21 (CARRY8 = 9, LUT = 12) | 13 |
| Clock path skew | -0.228 ns | -0.233 ns |

The worst path is the mean-to-variance step, one of the five paths with slacks of 2.504, 2.537, 2.618, 2.624 and 2.686 ns. The other five share +2.807 ns.

Worst path into each block, from `benchmark_results/tx_T21final_impl_xcu250_2L_100mhz/pathcmp_gpt/out.txt`:

| Block | Post-synthesis slack | Routed slack | Lost | Routed data path | Routing delay | Logic levels |
|---|---:|---:|---:|---:|---:|---:|
| LayerNorm variance (`vsum_reg`) | +5.194 ns | +2.504 ns | 2.690 ns | 7.258 ns | 4.836 ns | 21 |
| LayerNorm normalize (`pp_in_data_reg`) | +5.833 ns | +2.807 ns | 3.026 ns | 6.939 ns | 4.346 ns | 13 |
| Softmax max (`max_reg`) | +4.992 ns | +3.539 ns | 1.453 ns | 6.379 ns | 4.436 ns | 14 |
| LM head | +5.286 ns | +3.773 ns | 1.513 ns | 6.125 ns | 4.342 ns | 17 |
| Softmax divider (`div_rem_reg`) | +6.597 ns | +3.986 ns | 2.611 ns | 5.799 ns | 4.142 ns | 12 |
| Attention matmul | +6.057 ns | +3.996 ns | 2.061 ns | 5.878 ns | 5.610 ns | 3 |
| `W_O` matmul | +6.554 ns | +4.465 ns | 2.089 ns | 5.312 ns | 4.064 ns | 10 |
| FFN | +6.309 ns | +4.698 ns | 1.611 ns | 5.201 ns | 4.127 ns | 10 |

The worst path in a block can differ between the two columns. Post-synthesis timing has no placement, so it badly underestimates large nets: the reciprocal-root ROM output `out[3]` (fanout 1,152) goes from 0.236 ns to 2.675 ns, and `mean_val_reg[2]` (fanout 64) from 0.212 ns to 1.211 ns.

The worst hold path has +0.005 ns, from `exp_rom_addr_reg[20][4]` to `gen_exp_rom[20].u_exp_lut/exp_out_reg` in head 0's softmax. A small positive hold slack is normal after routing.

### 6 ns target

133.4 MHz is the result of a 10 ns target, not the design's limit. Timing was already met at 10 ns, so the log reports `No setup violation found` and `phys_opt_design` leaves the netlist unchanged. A second run used a 6 ns clock (`benchmark_results/tx_T21final_impl6ns_xcu250_2L_167mhz/gpt_decoder_top/`). Synthesis is unchanged between the two runs, because the clock is created after `synth_design`.

| Metric | 10 ns target | 6 ns target |
|---|---:|---:|
| Setup WNS | +2.504 ns | **-0.052 ns** |
| Setup TNS | 0.000 ns | -0.069 ns |
| Setup failing endpoints | 0 of 82,894 | 2 of 82,903 |
| Critical path | 7.496 ns | 6.052 ns |
| Equivalent Fmax | 133.4 MHz | 165.2 MHz |
| Hold WHS | +0.005 ns | +0.009 ns |
| Post-synthesis critical path | 5.008 ns | 5.008 ns |
| Lost to placement and routing | 2.488 ns | 1.044 ns |
| Routing errors | 0 | 0 |
| LUT | 68,640 | 68,945 |
| FF | 34,745 | 34,754 |
| BRAM / DSP | 102.5 / 320 | 102.5 / 320 |
| Power estimate | 3.940 W | 4.608 W |

The 6 ns run **does not close timing** at 166.7 MHz, so 165.2 MHz is an indication, and this file's throughput figures still use 133.4 MHz. Its worst path is `mean_val_reg[0]` → `vsum_reg_reg[21]`: 5.929 ns data path, 3.727 ns routing (62.9%), 24 levels and -0.112 ns skew. Each target is one run.

### Routing

| Metric | Value |
|---|---:|
| Routable nets | 117,391 |
| Fully routed nets | 117,391 |
| Nets with routing errors | 0 |
| Node overlaps | 0 |
| Global vertical routing utilization | 0.69% |
| Global horizontal routing utilization | 0.84% |
| Critical warnings in the log | 0 |

### Utilization

| Resource | Used | Device | % of device |
|---|---:|---:|---:|
| CLB LUTs | 68,640 | 1,728,000 | 3.97 |
| LUT as logic | 67,940 | 1,728,000 | 3.93 |
| LUT as memory | 700 | 791,040 | 0.09 |
| CLB registers | 34,745 | 3,456,000 | 1.01 |
| CLBs | 14,843 | 216,000 | 6.87 |
| CARRY8 | 8,281 | 216,000 | 3.83 |
| F7 muxes | 336 | 864,000 | 0.04 |
| F8 muxes | 150 | 432,000 | 0.03 |
| BRAM tiles | 102.5 | 2,688 | 3.81 |
| RAMB36 | 100 | 2,688 | 3.72 |
| RAMB18 | 5 | 5,376 | 0.09 |
| DSPs | 320 | 12,288 | 2.60 |

The design has 486 unique control sets.

### Throughput

At 133.4 MHz and 44,887 cycles for 5 new tokens after a 6-token prompt.

| Metric | One copy | 25 copies |
|---|---:|---:|
| First-token latency (22,807 cycles) | 0.171 ms | n/a |
| Whole-run latency | 0.336 ms | n/a |
| Steady decode (5,519 cycles per token) | 24,172 tokens/s | 604,296 tokens/s |
| Whole runs | 2,972 runs/s | 74,300 runs/s |

Copy limits from the routed resources are LUT 25, BRAM 26, DSP 38 and FF 99. The 25-copy figures are a projection: only one copy was routed.

Steady decode is 2.60× the routed T12b figure of 232,506 tokens/s.

### Power

These are Vivado's routed estimates (confidence level Medium), with default switching activity and no simulation activity file. They are not board measurements. They assume the 100 MHz constraint, while the throughput above assumes 133.4 MHz, so the two should not be combined into an energy figure.

| Total on-chip | Dynamic | Device static | Junction temperature |
|---:|---:|---:|---:|
| **3.940 W** | 0.977 W | 2.963 W | 27.1 °C |

| Component | Power (W) |
|---|---:|
| CLB logic | 0.380 |
| Signals | 0.263 |
| Block RAM | 0.195 |
| Clocks | 0.070 |
| DSPs | 0.068 |

| Instance | Dynamic power (W) |
|---|---:|
| `u_decoder` (whole block) | 0.838 |
| `u_decoder/u_mhsa` | 0.526 |
| each attention head in `u_mhsa` | 0.122 to 0.123 |
| `u_decoder/u_ln` | 0.197 |
| `u_decoder/u_ffn` | 0.090 |
| `u_lm_head` | 0.041 |
| `u_embed` | 0.014 |

### Tool runtime

| Step | Elapsed |
|---|---:|
| `opt_design` | 1 min 22 s |
| `place_design` | 7 min 52 s |
| `phys_opt_design` | 19 s |
| `route_design` | 5 min 27 s |
| Whole run, including synthesis and reports | 26 min 29 s |

### Limits

- The ports are unconstrained, so only register-to-register paths are timed. I/O timing is not checked.
- This is one copy of `gpt_decoder_top` alone, not `unified_accelerator_top`.
- Nothing has been run on a board.

### Reproduce

From the repository root, with Vivado 2022.1:

```bash
out=benchmark_results/tx_T21final_impl_xcu250_2L_100mhz/gpt_decoder_top
mkdir -p $out
TRANSFORMER_ROM_DIR=<folder holding the P = 16 GPT tables> \
vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
  -source system_verilog/vivado/benchmark_module_impl.tcl \
  -tclargs xcu250-figd2104-2L-e gpt_decoder_top 16 10.0 $out
```

---

## Historical: T12b RTL

The rest of this file is the earlier routed run. `u_ln1`, `u_ln2`, `u_buf_a`, `u_buf_b` and `DIV_CYCLES = 4` no longer exist in the RTL.

Every number here comes from the placed and routed `gpt_decoder_top`. Synthesis estimates and simulation
cycle counts are in [`docs/benchmarks/transformers.md`](transformers.md).

> [!IMPORTANT]
> **GPT meets 100 MHz after place and route.**
>
> | Setup WNS | Routed Fmax | Hold WHS | Routing errors | LUT | FF | BRAM | DSP | Power (estimate) |
> |---:|---:|---:|---:|---:|---:|---:|---:|---:|
> | **+1.726 ns** | **120.9 MHz** | +0.010 ns | **0** | 106,965 | 47,493 | 152.5 | 448 | 4.533 W |

### Run

| Item | Value |
|---|---|
| Design | `gpt_decoder_top`, `P = 16`, T12b RTL (`DIV_CYCLES = 4`), trained tables in `mem/gpt/` |
| FPGA | `xcu250-figd2104-2L-e` |
| Tool | Vivado 2022.1, batch mode |
| Clock constraint | 10.000 ns (100 MHz) |
| Script | [`vivado/benchmark_module_impl.tcl`](../../system_verilog/vivado/benchmark_module_impl.tcl) |
| Steps | `opt_design`, `place_design`, `phys_opt_design`, `route_design` |
| Date | Night of 29 to 30 October 2026 |
| Local reports (gitignored) | `benchmark_results/tx_T12dc4_impl_xcu250_2L_100mhz/gpt_decoder_top/` |

The run is out of context, because the top has 757 ports and the package has 676 pins. The clock port is
declared as driven by a global clock buffer (`HD.CLK_SRC`), so clock routing and skew are modelled.

### Timing

| Metric | Value |
|---|---:|
| Setup WNS | **+1.726 ns** |
| Critical path (`10 - WNS`) | 8.274 ns |
| Routed Fmax (`1000 / critical path`) | **120.9 MHz** |
| Setup TNS | 0.000 ns |
| Setup failing endpoints | 0 of 115,433 |
| Hold WHS | +0.010 ns |
| Hold THS | 0.000 ns |
| Hold failing endpoints | 0 of 115,433 |
| Pulse width WPWS | +4.458 ns |
| Setup WNS after placement | +2.331 ns |
| Lost between placement and final routing | 0.605 ns |

#### Worst setup path

| Item | Value |
|---|---|
| Slack | +1.726 ns |
| Source | `u_decoder/u_mhsa/gen_heads[1].u_head/u_softmax/exp_sum_reg[6]` |
| Destination | `u_decoder/u_mhsa/gen_heads[1].u_head/u_softmax/div_rem_reg[11][2]` |
| Data-path delay | 8.280 ns |
| Logic delay | 3.393 ns (41.0%) |
| Routing delay | 4.887 ns (59.0%) |
| Logic levels | 25 (CARRY8 = 14, LUT3 = 6, LUT4 = 4, LUT5 = 1) |
| Clock path skew | 0.016 ns |

This is one 6-step softmax divider stage. The 10 worst setup paths have slacks of 1.726, 1.747, 1.751,
1.760, 1.762, 1.768, 1.773, 1.774, 1.778 and 1.793 ns, so they sit within 0.07 ns of each other.

#### Worst hold path

| Item | Value |
|---|---|
| Slack | +0.010 ns |
| Source | `u_decoder/u_mhsa/gen_heads[3].u_head/u_softmax/u_post_proc/out_group_q_reg[1][5]` |
| Destination | `u_decoder/u_mhsa/gen_heads[3].u_head/u_softmax/out_data_reg[1][5]` |

A small positive hold slack is normal after routing, because the router adds only enough delay to meet hold.

### Routing

| Metric | Value |
|---|---:|
| Routable nets | 183,247 |
| Fully routed nets | 183,247 |
| Nets with routing errors | 0 |
| Node overlaps | 0 |
| Global vertical routing utilization | 1.14% |
| Global horizontal routing utilization | 1.39% |
| Critical warnings in the log | 0 |

### Utilization

| Resource | Used | Device | % of device |
|---|---:|---:|---:|
| CLB LUTs | 106,965 | 1,728,000 | 6.19 |
| LUT as logic | 106,796 | 1,728,000 | 6.18 |
| LUT as shift register | 169 | 791,040 | 0.02 |
| CLB registers | 47,493 | 3,456,000 | 1.37 |
| CLBs | 22,902 | 216,000 | 10.60 |
| CARRY8 | 13,567 | 216,000 | 6.28 |
| F7 muxes | 307 | 864,000 | 0.04 |
| F8 muxes | 121 | 432,000 | 0.03 |
| BRAM tiles | 152.5 | 2,688 | 5.67 |
| RAMB36 | 144 | 2,688 | 5.36 |
| RAMB18 | 17 | 5,376 | 0.32 |
| DSPs | 448 | 12,288 | 3.65 |

The whole design was placed in one of the device's four super logic regions (SLR0), where it uses 42.41% of
the CLBs and 24.76% of the LUTs. It has 859 unique control sets.

### Power

These are Vivado's routed estimates (confidence level Medium), with default switching activity and no
simulation activity file. They are not board measurements.

| Total on-chip | Dynamic | Device static | Junction temperature |
|---:|---:|---:|---:|
| **4.533 W** | 1.559 W | 2.975 W | 27.4 °C |

| Component | Power (W) |
|---|---:|
| CLB logic | 0.593 |
| Signals | 0.453 |
| Block RAM | 0.300 |
| DSPs | 0.116 |
| Clocks | 0.097 |

| Instance | Dynamic power (W) |
|---|---:|
| `u_decoder` (whole block) | 1.171 |
| `u_decoder/u_mhsa` | 0.738 |
| each attention head in `u_mhsa` | 0.174 to 0.177 |
| `u_decoder/u_ln2` | 0.156 |
| `u_decoder/u_ln1` | 0.149 |
| `u_decoder/u_ffn` | 0.087 |
| `u_embed` | 0.183 |
| `u_lm_head` | 0.040 |
| `u_buf_a`, `u_buf_b` | 0.005 each |

### Tool runtime

| Step | Elapsed |
|---|---:|
| `opt_design` | 2 min 14 s |
| `place_design` | 15 min 19 s |
| `phys_opt_design` | 38 s |
| `route_design` | 12 min 8 s |

### Limits

- The ports are unconstrained, so only register-to-register paths are timed. I/O timing is not checked.
- This is one copy of `gpt_decoder_top` alone, not `unified_accelerator_top`.
- Nothing has been run on a board.
- Per-instance LUT, FF, BRAM and DSP counts are not listed, because the local hierarchical report is post-synthesis. A routed version needs a new report from `post_route.dcp`, which is on the server.

### Reproduce

From the repository root, with Vivado 2022.1:

```bash
out=benchmark_results/tx_T12dc4_impl_xcu250_2L_100mhz/gpt_decoder_top
mkdir -p $out
vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
  -source system_verilog/vivado/benchmark_module_impl.tcl \
  -tclargs xcu250-figd2104-2L-e gpt_decoder_top 16 10.0 $out
```
