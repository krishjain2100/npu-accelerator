## Design hierarchy

`lenet` is the top module: image input → three `convLayer` stages, with `pool_stream` after the first two → two `mlp_core` fully connected stages → 10 logits. Convolution uses shared line buffers and MAC modules from `../common/HDL/rtl/`. The top-level testbenches are `tb_demo_lenet` and `tb_correctness_2`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
