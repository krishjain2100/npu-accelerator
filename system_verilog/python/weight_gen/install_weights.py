#!/usr/bin/env python3
"""Export the checkpoints in checkpoints/ to every weight file and constant that uses them.

Writes the ROMs in submission/ (standalone and unified packings), the MLP requantization
constants, the LeNet and DS-CNN-S shifts, the development tables in system_verilog/mem/ and the
SHA-256 list in checkpoints/training.json. Run it after retraining (and, for LeNet or
DS-CNN-S, after quantize_cnn.py); a second run changes nothing.

  python system_verilog/python/weight_gen/install_weights.py --fashion-data DIR
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

import export_mlp_tables as mlp
import gen_audio_cnn_vectors as audio_tables
import quantize_cnn as cnn
import train_bert as bert
import train_tinystories as gpt

REPO = Path(__file__).resolve().parents[3]
SUB = REPO / "submission"
MEM = REPO / "system_verilog/mem"
CKPT = REPO / "checkpoints"
MODELS = ("mlp", "lenet", "audio", "bert", "gpt")
sys.path.insert(0, str(SUB / "common/Python"))
from memory import read


def state(name):
    return torch.load(CKPT / name, map_location="cpu", weights_only=True)


def substitute(path, pattern, text, count=1):
    old = path.read_text()
    new, n = re.subn(pattern, text, old)
    if n != count:
        raise ValueError(f"{path}: expected {count} match(es) of {pattern}, found {n}")
    if new != old:
        path.write_text(new)


def pack(values, bits, p):
    mask = (1 << bits) - 1
    rows = [sum((int(v) & mask) << (i * bits) for i, v in enumerate(values[b:b + p]))
            for b in range(0, len(values), p)]
    return "\n".join(f"{row:0{p * bits // 4}x}" for row in rows) + "\n"


def install_mlp(data_dir):
    mlp.DATA_DIR = data_dir
    model = mlp.MLP()
    model.load_state_dict(state("mlp_fp32.pt"))
    Wq, bq, Ms, Ss = mlp.quantize(model.eval())
    for p, folder, w_name, b_name in (
            (16, SUB / "01_MLP_FashionMNIST/HDL/mem/p16", "l{}_w_p16.hex", "l{}_b_p16.hex"),
            (8, SUB / "07_Unified_Accelerator/HDL/mem/mlp_p8", "l{}_weights.hex", "l{}_bias.hex"),
            (16, MEM / "mlp", "l{}_weights.hex", "l{}_bias.hex")):
        folder.mkdir(parents=True, exist_ok=True)
        for i, (W, b) in enumerate(zip(Wq, bq)):
            n, k = W.shape
            groups = (n + p - 1) // p
            padded = np.zeros((groups * p, k), np.int64)
            padded[:n] = W.numpy()
            rows = padded.reshape(groups, p, k).transpose(0, 2, 1).reshape(-1)
            bias = np.zeros(groups * p, np.int64)
            bias[:n] = b.numpy()
            (folder / w_name.format(i)).write_text(pack(rows, 8, p))
            (folder / b_name.format(i)).write_text(pack(bias, 32, p))
    shutil.copy(CKPT / "mlp_fp32.pt", MEM / "mlp/mlp_fp32.pt")  # so the demo generator does not retrain
    # first test image, used by the unified testbench
    pixels = read(SUB / "inputs/mlp/case_1.hex", 1)[:mlp.DIMS[0]]
    (MEM / "mlp/test_img.hex").write_text(pack(pixels, 8, 16))
    for header in (SUB / "common/HDL/include/mlp_params.svh", REPO / "system_verilog/include/mlp_params.svh"):
        for i in range(2):
            substitute(header, rf"(`define MLP_M{i}) +\d+", rf"\g<1> {Ms[i]}")
            substitute(header, rf"(`define MLP_S{i}) +\d+", rf"\g<1> {Ss[i]}")
    substitute(SUB / "01_MLP_FashionMNIST/Python/model.py", r"QUANT = \{.*\}",
               f"QUANT = {{'M0': {Ms[0]}, 'S0': {Ss[0]}, 'M1': {Ms[1]}, 'S1': {Ss[1]}}}")
    print("MLP requantization", list(zip(Ms, Ss)))


def install_lenet():
    layers, shifts = cnn.quantize_lenet()
    targets = [(8, (5, 8, 3), SUB / "02_LeNet_MNIST/HDL/mem/p8_k5_8_3"),
               (8, (5, 8, 3), MEM / "lenet/trained/p8_k5_8_3"),
               (8, (5, 5, 5), SUB / "07_Unified_Accelerator/HDL/mem/lenet_p8_k5"),
               (8, (5, 5, 5), MEM / "lenet/trained/p8_k5")]
    targets += [(p, k, SUB / "06_LeNet_PK_Sweep/HDL/mem" / f"p{p}_k{k[0]}_{k[1]}_{k[2]}")
                for p, k in ((4, (8, 8, 8)), (8, (8, 8, 8)), (16, (8, 8, 8)), (8, (5, 8, 3)), (8, (5, 8, 2)))]
    for p, factors, folder in targets:
        folder.mkdir(parents=True, exist_ok=True)
        kpar = dict(zip(("c1", "c2", "c3"), factors))
        for name in ("c1", "c2", "c3", "fc1", "fc2"):
            cnn.export_layer(layers[name], name, p, kpar.get(name, 5), folder)
    # The sweep runs the same digits as the standalone LeNet, packed for each P.
    for case in (1, 2, 3):
        pixels = read(SUB / f"inputs/lenet/case_{case}.hex", 8)
        for p in (4, 8, 16):
            (SUB / f"inputs/sweep/case_{case}_p{p}.hex").write_text(pack(pixels, 8, p))
    sv = REPO / "system_verilog"
    for path in (SUB / "02_LeNet_MNIST/HDL/tb/correctness/tb_correctness_2.sv",
                 SUB / "02_LeNet_MNIST/HDL/tb/demo/tb_demo_lenet.sv",
                 SUB / "06_LeNet_PK_Sweep/HDL/tb/correctness/tb_correctness_6.sv",
                 SUB / "06_LeNet_PK_Sweep/HDL/tb/demo/tb_lenet_stream.sv",
                 SUB / "07_Unified_Accelerator/HDL/rtl/unified_accelerator_top.sv",
                 sv / "rtl/unified_accelerator_top.sv", sv / "tb/tb_lenet_image.sv",
                 REPO / "demo/tb/tb_demo_lenet.sv"):
        for name, shift in zip(("C1", "C2", "C3", "FC1"), shifts):
            substitute(path, rf"\.{name}_SHIFT\(\d+\)", f".{name}_SHIFT({shift})")
    for path in (SUB / "common/Python/lenet_model.py", sv / "python/validate_lenet_image.py"):
        substitute(path, r"(?m)^SHIFTS = \(.*\)", f"SHIFTS = {tuple(shifts)}")
    print("LeNet shifts", shifts)


def install_audio():
    weights = cnn.quantize_audio()
    (MEM / "audio/dscnn_s").mkdir(parents=True, exist_ok=True)
    np.savez(MEM / "audio/dscnn_s/weights.npz", **weights)
    for folder in (SUB / "03_DSCNN_SpeechCommands/HDL/mem/p8", SUB / "07_Unified_Accelerator/HDL/mem/audio_p8"):
        audio_tables.weights_to_hex(folder, weights)
    shifts = [int(v) for v in weights["shifts"]]
    substitute(SUB / "03_DSCNN_SpeechCommands/Python/model.py", r"SHIFTS = \[.*\]", f"SHIFTS = {shifts}")
    for path in (SUB / "03_DSCNN_SpeechCommands/HDL/tb/correctness/tb_correctness_3.sv",
                 SUB / "03_DSCNN_SpeechCommands/HDL/tb/demo/tb_audio_stream.sv"):
        for i, shift in enumerate(shifts):
            substitute(path, rf"\bS{i}=\d+", f"S{i}={shift}")
    for path in (SUB / "07_Unified_Accelerator/HDL/rtl/unified_accelerator_top.sv",
                 SUB / "07_Unified_Accelerator/HDL/tb/correctness/tb_correctness_7.sv",
                 SUB / "07_Unified_Accelerator/HDL/tb/demo/tb_unified_accelerator.sv",
                 REPO / "system_verilog/rtl/unified_accelerator_top.sv",
                 REPO / "system_verilog/tb/tb_unified_accelerator.sv",
                 REPO / "system_verilog/tb/tb_unified_cnn_stream.sv"):
        for i, shift in enumerate(shifts):
            substitute(path, rf"\bAUDIO_S{i}=\d+", f"AUDIO_S{i}={shift}")
    print("DS-CNN-S shifts", shifts)


def install_bert():
    model = bert.HardwareAlignedTransformer()
    model.load_state_dict(state("bert_fp32.pt"))
    vocab_file = SUB / "04_BERT_SST2/Miscellaneous/vocab.json"
    out = MEM / "bert"
    out.mkdir(parents=True, exist_ok=True)
    # The development testbenches read case 1's tokens from here.
    tokens = read(SUB / "inputs/bert/case_1.hex", bits=16)
    (out / "input_tokens.mem").write_text("".join(f"{int(t):04x}\n" for t in tokens))
    bert.export_model_to_rtl(model, json.loads(vocab_file.read_text()), str(out), P=16)
    for path in (SUB / "04_BERT_SST2/HDL/mem/p16").glob("*.mem"):
        shutil.copyfile(out / path.name, path)


def install_gpt():
    model = gpt.TinyStoriesGPT()
    model.load_state_dict(state("gpt_fp32.pt"))
    quant = gpt.quantize_weights(model, P=16)
    for out in (MEM / "gpt", SUB / "05_GPT_TinyStories/HDL/mem/p16"):
        gpt.export_weights_to_mem(quant, str(out), P=16)
    # "once upon a time there was", the repository's default prompt
    tokens = gpt.run_bit_exact_simulation(quant, [45, 50, 9, 39, 37, 10], 11, str(MEM / "gpt"))
    print("GPT tokens", tokens)


def record_hashes():
    folders = {"mlp": ["01_MLP_FashionMNIST/HDL/mem/p16/l*.hex", "07_Unified_Accelerator/HDL/mem/mlp_p8/l*.hex"],
               "lenet": ["02_LeNet_MNIST/HDL/mem/p8_k5_8_3/tb_*.hex", "07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_*.hex",
                         "06_LeNet_PK_Sweep/HDL/mem/*/tb_*.hex"],
               "audio": ["03_DSCNN_SpeechCommands/HDL/mem/p8/*.hex", "07_Unified_Accelerator/HDL/mem/audio_p8/*.hex"],
               "bert": ["04_BERT_SST2/HDL/mem/p16/*.mem"], "gpt": ["05_GPT_TinyStories/HDL/mem/p16/*.mem"]}

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    path = CKPT / "training.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record["sha256"] = {
        "checkpoints": {f.name: sha(f) for f in sorted(CKPT.glob("*.pt"))},
        "int8_weight_files": {name: {str(f.relative_to(SUB)): sha(f) for pattern in patterns
                                     for f in sorted(SUB.glob(pattern))} for name, patterns in folders.items()}}
    path.write_text(json.dumps(record, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fashion-data", type=Path, default=mlp.DATA_DIR,
                    help="folder holding FashionMNIST/raw; the MLP activation scales are calibrated on its training images")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = ap.parse_args()
    if "mlp" in args.models:
        install_mlp(args.fashion_data)
    for name in MODELS[1:]:
        if name in args.models:
            globals()[f"install_{name}"]()
    record_hashes()


if __name__ == "__main__":
    main()
