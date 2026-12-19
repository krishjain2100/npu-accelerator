## Design hierarchy

`bert_encoder_top` is the top module: `embedding_layer` → `transformer_block` reused for two encoder layers → `classifier_head` on the final CLS vector → two sentiment logits. The transformer uses shared attention, feed-forward, normalization, and memory modules in `../common/HDL/rtl/`. The top-level testbenches are `tb_bert_encoder_top` and `tb_correctness_4`.

## HDL used

SystemVerilog (`.sv`, IEEE 1800-2012) with shared parameter headers (`.svh`). No HLS.

## Tool name and version

AMD Vivado 2022.1 (XSim behavioral simulation and GUI); Icarus Verilog 12.0 (RTL validation).
