## Design hierarchy

`mlp_net` is the top module: 784 inputs → `mlp_core` (256 neurons, ReLU) → `mlp_core` (128 neurons, ReLU) → `mlp_core` (10 logits). Each core uses shared `matmul_v2` and MAC, bias, and requantization modules from `../common/HDL/rtl/`. The top-level testbenches are `tb_demo_mlp_net` and `tb_correctness_1`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
