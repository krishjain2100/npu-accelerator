## Design hierarchy

`audioCNN` is the top module: 49×10 audio features → rectangular convolution → four depthwise/pointwise convolution blocks → `global_avg_pool` → 12 output logits. Shared `rect_conv_terms`, `depthwise_conv_terms`, `pointwise_conv_terms`, and MAC modules are in `../common/HDL/rtl/`. The top-level testbenches are `tb_audio_stream` and `tb_correctness_3`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
