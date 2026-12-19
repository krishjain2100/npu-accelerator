## Design hierarchy

`unified_accelerator_top` is the top module. Its host interface selects `mlp_net`, `lenet`, `audioCNN`, `bert_encoder_top`, or `gpt_decoder_top`; each engine uses its own model RTL and the shared modules in `../common/HDL/rtl/`. The top-level testbenches are `tb_unified_accelerator` and `tb_correctness_7`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
