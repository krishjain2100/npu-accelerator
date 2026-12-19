#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
usage='Usage: bash system_verilog/scripts/run_lenet_image.sh image1.png [image2.png ...] [--invert|--no-auto-invert]'
if [[ $# -lt 1 ]]; then
  echo "$usage" >&2
  exit 2
fi
images=()
image_options=()
for arg in "$@"; do
  case "$arg" in
    --invert|--no-auto-invert) image_options+=("$arg") ;;
    -*) echo "Unknown option: $arg" >&2; echo "$usage" >&2; exit 2 ;;
    *) images+=("$arg") ;;
  esac
done
if [[ ${#images[@]} -lt 1 ]]; then
  echo "$usage" >&2
  exit 2
fi
WEIGHTS=${LENET_ROM_DIR:-system_verilog/mem/lenet/trained/p8_k5_8_3}
c1=${C1_K_PAR:-5}; c2=${C2_K_PAR:-8}; c3=${C3_K_PAR:-3}; slots=${LENET_IMAGE_SLOTS:-3}
if [[ ! -f "$WEIGHTS/tb_c1_weights.hex" ]]; then
  echo "Trained ROMs missing. Run python3 system_verilog/python/weight_gen/install_weights.py --models lenet first." >&2
  exit 1
fi

# An activated virtual environment may lack the image packages even when the
# system Python has them. Use one interpreter for preparation and validation.
IMAGE_PYTHON=""
for candidate in "$(command -v python3)" /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import PIL, numpy' >/dev/null 2>&1; then
    IMAGE_PYTHON="$candidate"
    break
  fi
done
if [[ -z "$IMAGE_PYTHON" ]]; then
  echo "Pillow and NumPy are required. Install them in your active environment: python3 -m pip install Pillow numpy" >&2
  exit 1
fi

out=${RESULT_DIR:-system_verilog/out/lenet_images}
mkdir -p "$out" system_verilog/mem/lenet
for image_id in "${!images[@]}"; do
  echo "Image $((image_id+1)): ${images[$image_id]}"
  "$IMAGE_PYTHON" system_verilog/python/prepare_lenet_image.py "${images[$image_id]}" \
    --out "system_verilog/mem/lenet/tb_custom_input${image_id}.hex" ${image_options[@]+"${image_options[@]}"}
done
iverilog -g2012 -s tb_lenet_image -Ptb_lenet_image.IMAGES="${#images[@]}" -Ptb_lenet_image.ROM_DIR="\"$WEIGHTS\"" -I system_verilog/include \
  -Ptb_lenet_image.C1_K_PAR="$c1" -Ptb_lenet_image.C2_K_PAR="$c2" -Ptb_lenet_image.C3_K_PAR="$c3" -Ptb_lenet_image.IMAGE_SLOTS="$slots" \
  -o "$out/simulation.vvp" system_verilog/tb/tb_lenet_image.sv system_verilog/rtl/*.sv > "$out/compile.log" 2>&1
vvp "$out/simulation.vvp" > "$out/simulation.log"
"$IMAGE_PYTHON" system_verilog/python/validate_lenet_image.py "$out/simulation.log" \
  --images "${#images[@]}" --rom-dir "$WEIGHTS" --c1-kpar "$c1" --c2-kpar "$c2" --c3-kpar "$c3"
