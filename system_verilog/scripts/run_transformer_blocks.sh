#!/usr/bin/env bash
# run_transformer_blocks.sh
# Usage (from repo root or system_verilog dir):
#   ./system_verilog/scripts/run_transformer_blocks.sh

set -e
cd "$(dirname "$0")/.."

echo "========================================================"
echo "==> 1. Running Python Reference Model & Vector Generator"
echo "========================================================"
python3 python/weight_gen/gen_transformer_blocks.py --dim 16 --outdir mem/blocks/transformer

echo ""
echo "========================================================"
echo "==> 2. Compiling and Running LayerNorm Testbench"
echo "========================================================"
iverilog -g2012 -s tb_layernorm \
    -o /tmp/tb_layernorm.vvp \
    tb/tb_layernorm.sv \
    rtl/layernorm.sv \
    rtl/tree_sum.sv \
    rtl/rsqrt_rom.sv \
    rtl/post_proc.sv

vvp /tmp/tb_layernorm.vvp

echo ""
echo "========================================================"
echo "==> 3. Compiling and Running Softmax Testbench"
echo "========================================================"
iverilog -g2012 -s tb_softmax \
    -o /tmp/tb_softmax.vvp \
    tb/tb_softmax.sv \
    rtl/softmax.sv \
    rtl/tree_sum.sv \
    rtl/tree_argmax.sv \
    rtl/exp_rom.sv \
    rtl/post_proc.sv

vvp /tmp/tb_softmax.vvp

echo ""
echo "========================================================"
echo "==> 4. Verifying Full RTL Compilation with all modules"
echo "========================================================"
iverilog -g2012 -I include \
    -s attention_core \
    -o /tmp/test_all_rtl.vvp \
    rtl/*.sv

echo "==> All transformer block testbenches and RTL compiled successfully!"
