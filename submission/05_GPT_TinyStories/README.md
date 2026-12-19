## Design hierarchy

`gpt_decoder_top` is the top module: `embedding_layer` → causal `transformer_block` reused for two decoder layers with a KV cache → `lm_head` → next-token feedback. Attention, feed-forward, normalization, and memory modules are shared from `../common/HDL/rtl/`. The top-level testbenches are `tb_gpt_decoder_top` and `tb_correctness_5`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
