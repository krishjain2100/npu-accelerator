#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

# conv reduction parallelism; the ROM layout depends on it (lenet caps it at
# P+1 only when LINE_BUF=0)
k_par=${K_PAR:-5}
c1_k_par=${C1_K_PAR:-$k_par}
c2_k_par=${C2_K_PAR:-$k_par}
c3_k_par=${C3_K_PAR:-$k_par}
# 1: line-buffer/sliding-window conv front end (lenet default)
line_buf=${LINE_BUF:-1}
suffix=$([[ "$line_buf" == 1 ]] && echo _lb || true)
if [[ "$c1_k_par" == "$k_par" && "$c2_k_par" == "$k_par" && "$c3_k_par" == "$k_par" ]]; then
  factor_suffix="k${k_par}"
else
  factor_suffix="k${c1_k_par}_${c2_k_par}_${c3_k_par}"
fi

if (($#)); then
  parallelism=("$@")
else
  parallelism=(1 2 4 8 16 32)
fi

rom_files=(
  tb_c1_weights.hex tb_c1_bias.hex
  tb_c2_weights.hex tb_c2_bias.hex
  tb_c3_weights.hex tb_c3_bias.hex
  tb_fc1_weights.hex tb_fc1_bias.hex
  tb_fc2_weights.hex tb_fc2_bias.hex
)

# only the lenet hierarchy, so unrelated transformer files cannot break older iverilog
rtl=system_verilog/rtl
lenet_sources=(
  "$rtl/lenet.sv" "$rtl/convLayer.sv" "$rtl/matmul_v2.sv"
  "$rtl/mac_array.sv" "$rtl/mac_tree_array.sv" "$rtl/conv_line_buffer.sv" "$rtl/packed_row_rom.sv"
  "$rtl/packed_row_ram.sv" "$rtl/packed_row_ram_2r.sv" "$rtl/packed_row_ram_rw.sv" "$rtl/bram.sv"
  "$rtl/addBias.sv" "$rtl/post_proc.sv" "$rtl/packedRelu.sv" "$rtl/reluElement.sv"
  "$rtl/pool_stream.sv"
  "$rtl/mlp_core.sv"
)

for p in "${parallelism[@]}"; do
  case "$p" in
    1|2|4|8|16|32) ;;
    *) echo "unsupported LeNet P: $p" >&2; exit 2 ;;
  esac

  python3 system_verilog/python/weight_gen/gen_lenet_golden.py --p "$p" --kpar "$k_par" --line-buf "$line_buf" \
    --c1-kpar "$c1_k_par" --c2-kpar "$c2_k_par" --c3-kpar "$c3_k_par"
  sweep_dir="benchmark_mem_sweeps/lenet/p${p}_${factor_suffix}${suffix}"
  mkdir -p "$sweep_dir"
  for rom in "${rom_files[@]}"; do
    cp "system_verilog/mem/lenet/$rom" "$sweep_dir/$rom"
  done

  sim="${TMPDIR:-/tmp}/tb_lenet_p${p}_${factor_suffix}${suffix}.vvp"
  iverilog -g2012 -s tb_lenet -Ptb_lenet.P="$p" -Ptb_lenet.K_PAR="$k_par" \
    -Ptb_lenet.C1_K_PAR="$c1_k_par" -Ptb_lenet.C2_K_PAR="$c2_k_par" \
    -Ptb_lenet.C3_K_PAR="$c3_k_par" \
    -Ptb_lenet.LINE_BUF="$line_buf" \
    -I system_verilog/include -o "$sim" \
    system_verilog/tb/tb_lenet.sv "${lenet_sources[@]}"
  vvp -n "$sim"
done
