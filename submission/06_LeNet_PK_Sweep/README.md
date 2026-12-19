## Design hierarchy

This folder reuses the `lenet` top module from `../02_LeNet_MNIST/HDL/rtl/`: three `convLayer` stages, two `pool_stream` stages, and two `mlp_core` fully connected stages. The five memory configurations vary lane count P and convolution parallel factors K; shared lower-level modules are in `../common/HDL/rtl/`. The top-level testbenches are `tb_lenet_stream` and `tb_correctness_6`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
