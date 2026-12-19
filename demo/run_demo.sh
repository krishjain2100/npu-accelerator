#!/bin/sh
# Usage (from any directory; works inside system_verilog/): sh demo/run_demo.sh all | matmul [P] | mlp_layer [P] | mlp_net [P] | lenet | lenet_pipeline
# Creates the trained vectors in mem/demo/ on the first run (exporting the
# weights when they are missing), then compiles and runs each demo
# testbench: logs in ../demo/logs/, waveforms in ../demo/waves/*.fst.
set -eu
cd "$(dirname "$0")/../system_verilog"
WHAT=${1:-all}

PYTHON=${PYTHON:-python3}
for cand in "$PYTHON" python "$HOME"/miniforge3/envs/*/bin/python3 "$HOME"/miniforge3/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import torch, torchvision' 2>/dev/null; then
    PYTHON=$cand
    break
  fi
done
mkdir -p ../demo/out ../demo/waves ../demo/logs

# only the rtl each demo needs, so it does not depend on the other models
MATMUL_SRC="rtl/mac_array.sv rtl/mac_tree_array.sv rtl/matmul_v2.sv"
MLP_SRC="rtl/bram.sv rtl/packed_row_ram.sv rtl/packed_row_rom.sv rtl/mac_array.sv
  rtl/mac_tree_array.sv rtl/matmul_v2.sv rtl/addBias.sv rtl/post_proc.sv
  rtl/reluElement.sv rtl/packedRelu.sv rtl/mlp_core.sv rtl/mlp_net.sv"
CNN_SRC="rtl/bram.sv rtl/packed_row_ram.sv rtl/packed_row_ram_rw.sv rtl/packed_row_rom.sv
  rtl/mac_array.sv rtl/mac_tree_array.sv rtl/matmul_v2.sv rtl/addBias.sv
  rtl/post_proc.sv rtl/reluElement.sv rtl/packedRelu.sv rtl/pool_stream.sv
  rtl/conv_line_buffer.sv rtl/convLayer.sv rtl/mlp_core.sv"

status=0
# run NAME TOP [iverilog options]: compile, simulate, print the PASS/FAIL line
run() {
  name=$1; top=$2; shift 2
  case "$top" in
    tb_demo_matmul) src=$MATMUL_SRC ;;
    tb_demo_lenet) src="$CNN_SRC rtl/lenet.sv" ;;
    *) src=$MLP_SRC ;;
  esac
  iverilog -g2012 -I include -s "$top" "$@" -o "../demo/out/$name.vvp" "../demo/tb/$top.sv" $src
  if [ -n "${VIEW:-}" ]; then
    vvp -n "../demo/out/$name.vvp" -fst "+vcd=../demo/waves/$name.fst" "+view=$VIEW" > "../demo/logs/$name.log"
  else
    vvp -n "../demo/out/$name.vvp" -fst "+vcd=../demo/waves/$name.fst" > "../demo/logs/$name.log"
  fi
  if ! grep '^PASS' "../demo/logs/$name.log"; then
    echo "FAIL $name, see ../demo/logs/$name.log"
    status=1
  fi
}

matmul() {
  [ -f mem/demo/net_logits.hex ] || "$PYTHON" python/weight_gen/gen_demo_vectors.py
  P=${1:-4}
  run "matmul_p${P}_dense" tb_demo_matmul -P tb_demo_matmul.P="$P"
}

mlp_layer() {
  [ -f mem/demo/mlp_quant.env ] || "$PYTHON" python/weight_gen/gen_demo_vectors.py
  . mem/demo/mlp_quant.env
  P=${1:-16}
  run "mlp_layer_p$P" tb_demo_mlp_layer -P tb_demo_mlp_layer.P="$P" \
    -P tb_demo_mlp_layer.M1="$M1" -P tb_demo_mlp_layer.S1="$S1" \
    -P "tb_demo_mlp_layer.W_FILE=\"mem/demo/l1_w_p$P.hex\"" \
    -P "tb_demo_mlp_layer.B_FILE=\"mem/demo/l1_b_p$P.hex\""
}

mlp_net() {
  [ -f mem/demo/mlp_quant.env ] || "$PYTHON" python/weight_gen/gen_demo_vectors.py
  . mem/demo/mlp_quant.env
  P=${1:-16}
  set --
  for l in 0 1 2; do
    set -- "$@" -P "tb_demo_mlp_net.L${l}_W=\"mem/demo/l${l}_w_p$P.hex\"" \
                -P "tb_demo_mlp_net.L${l}_B=\"mem/demo/l${l}_b_p$P.hex\""
  done
  run "mlp_net_p$P" tb_demo_mlp_net -P tb_demo_mlp_net.P="$P" \
    -P tb_demo_mlp_net.M0="$M0" -P tb_demo_mlp_net.S0="$S0" \
    -P tb_demo_mlp_net.M1="$M1" -P tb_demo_mlp_net.S1="$S1" "$@"
}

# LeNet: fixed P=8, the packing its trained ROMs are exported for
lenet() {
  [ -f mem/demo/lenet_logits.hex ] || "$PYTHON" python/weight_gen/gen_cnn_demo_vectors.py
  run lenet_p8 tb_demo_lenet
}

lenet_pipeline() {
  [ -f mem/demo/lenet_logits.hex ] || "$PYTHON" python/weight_gen/gen_cnn_demo_vectors.py
  run lenet_pipeline_p8 tb_demo_lenet -P tb_demo_lenet.IMAGE_SLOTS=3
}

case "$WHAT" in
  all) matmul; mlp_layer; mlp_net; lenet ;;
  matmul|mlp_layer|mlp_net|lenet|lenet_pipeline) shift; "$WHAT" "$@" ;;
  *) echo "Usage: $0 all | matmul [P] | mlp_layer [P] | mlp_net [P] | lenet | lenet_pipeline" >&2; exit 2 ;;
esac
exit $status
