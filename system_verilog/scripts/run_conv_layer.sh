#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p out

run_conv() {
    name=$1
    in_h=$2
    in_w=$3
    in_c=$4
    out_c=$5
    kernel=$6

    iverilog -g2012 -Wall -Wno-timescale -s tb_conv_layer \
        -P tb_conv_layer.IN_H="$in_h" \
        -P tb_conv_layer.IN_W="$in_w" \
        -P tb_conv_layer.IN_C="$in_c" \
        -P tb_conv_layer.OUT_C="$out_c" \
        -P tb_conv_layer.KERNEL="$kernel" \
        -P tb_conv_layer.STRIDE=1 \
        -P tb_conv_layer.PADDING=0 \
        -P tb_conv_layer.P=16 \
        -o "out/$name.vvp" \
        rtl/mac_array.sv rtl/matmul_v2.sv \
        rtl/addBias.sv rtl/bram.sv rtl/packed_row_rom.sv rtl/conv_line_buffer.sv \
        rtl/convLayer.sv tb/tb_conv_layer.sv
    vvp -n "out/$name.vvp"
}

run_conv conv1 32 32 1 6 5
run_conv conv2 14 14 6 16 5
run_conv conv3 5 5 16 120 5
