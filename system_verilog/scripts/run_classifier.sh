#!/usr/bin/env bash
# run_classifier.sh
# Runs simulation and verification for classifier_head.sv

set -e
cd "$(dirname "$0")/.."

echo "==> 1. Generating classifier weights and biases"
python3 python/weight_gen/gen_classifier_weights.py --outdir mem/blocks/classifier

echo "==> 2. Compiling classifier_head RTL & Testbench"
iverilog -g2012 -I include -s tb_classifier_head \
    -o /tmp/tb_classifier_sim.vvp \
    tb/tb_classifier_head.sv \
    rtl/classifier_head.sv rtl/tree_sum.sv

echo "==> 3. Running Self-Checking Classifier Simulation"
vvp /tmp/tb_classifier_sim.vvp
