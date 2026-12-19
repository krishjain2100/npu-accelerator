#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export P=${P:-8}
export AUDIO_K_PAR=${AUDIO_K_PAR:-16}
wavs=()
while (($#)); do
  case "$1" in
    -p|--p) export P=${2:?missing P}; shift 2 ;;
    --kpar) export AUDIO_K_PAR=${2:?missing K_PAR}; shift 2 ;;
    --synthetic) shift; exec bash system_verilog/scripts/run_audio_regression.sh -p "$P" --kpar "$AUDIO_K_PAR" "$@" ;;
    -h|--help) echo 'Usage: bash system_verilog/scripts/run_audio_cnn.sh [-p P] [--kpar K] [--synthetic] sample1.wav [sample2.wav ...]'; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) wavs+=("$1"); shift ;;
  esac
done
if ((${#wavs[@]}==0)); then echo 'Supply WAV paths or --synthetic.' >&2; exit 2; fi
exec bash system_verilog/scripts/run_audio_stream.sh ${wavs[@]+"${wavs[@]}"}
