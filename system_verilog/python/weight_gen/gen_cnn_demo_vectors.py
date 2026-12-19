#!/usr/bin/env python3
"""Generate the trained-weight vectors for the LeNet demo testbench (demo/tb).

LeNet (MNIST, P=8, conv K_PAR 5/8/3) uses the ROMs that install_weights.py writes to
mem/lenet/trained/p8_k5_8_3, exported first when missing. Writes mem/demo/:
  lenet_input.hex                 NUM_IMG images, 32x32 pixels 0..15, 8 per word
  lenet_pool1/pool2.hex           pooled maps in buffer order (raster, channel group)
  lenet_c3/fc1.hex                Conv3 and FC1 outputs (int8), lenet_logits.hex (int32)
  lenet_pred/label.hex
The images are the first test images of NUM_IMG different digits.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

SV = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SV / "python"), str(SV / "python" / "weight_gen")]
import validate_lenet_image as lenet_ref
from train_lenet import dataset

DEMO = SV / "mem" / "demo"
LENET_ROM = SV / "mem" / "lenet" / "trained" / "p8_k5_8_3"
LENET_FACTORS = {"c1": 5, "c2": 8, "c3": 3}
MNIST = SV.parent / "data" / "mnist" / "MNIST" / "raw"
if not (MNIST / "t10k-images-idx3-ubyte.gz").exists():
    MNIST = SV / "data" / "mnist"
NUM_IMG = 4


def write_values(path, values, bits):
    mask = (1 << bits) - 1
    path.write_text("".join(f"{int(v) & mask:0{bits // 4}x}\n" for v in values))


def write_rows(path, rows, bits):
    """One packed word per row, element 0 in the least-significant bits."""
    mask = (1 << bits) - 1
    path.write_text("".join(
        f"{sum((int(v) & mask) << (i * bits) for i, v in enumerate(r)):0{len(r) * bits // 4}x}\n"
        for r in rows))


def map_rows(x, lanes):
    """HWC map -> buffer rows in raster order, one row per (position, channel group)."""
    h, w, c = x.shape
    groups = (c + lanes - 1) // lanes
    return [[x[y, xx, g * lanes + l] if g * lanes + l < c else 0 for l in range(lanes)]
            for y in range(h) for xx in range(w) for g in range(groups)]


def first_of_each_class(labels, count):
    picks, seen = [], set()
    for i, y in enumerate(labels):
        if int(y) not in seen:
            picks.append(i)
            seen.add(int(y))
        if len(picks) == count:
            break
    return picks


def lenet():
    if not (LENET_ROM / "tb_c1_weights.hex").exists():
        subprocess.run([sys.executable, str(SV / "python/weight_gen/install_weights.py"),
                        "--models", "lenet"], check=True)
    lenet_ref.ROM = LENET_ROM
    lenet_ref.FACTORS.update(LENET_FACTORS)

    test = dataset(MNIST, False, True)  # downloads the test files if missing
    images, labels = test.tensors
    idx = first_of_each_class(labels.tolist(), NUM_IMG)
    s1, s2, s3, s4 = lenet_ref.SHIFTS

    rows, p1s, p2s, c3s, fc1s, logits = [], [], [], [], [], []
    for i in idx:
        # same preprocessing as the model: 0..15, padded to 32x32
        q = np.pad((images[i].numpy().astype(np.int64) * 15 + 127) // 255, 2)
        x = q.reshape(32, 32, 1)
        p1 = lenet_ref.pool(lenet_ref.conv(x, 1, 6, 5, "c1", s1))
        p2 = lenet_ref.pool(lenet_ref.conv(p1, 6, 16, 5, "c2", s2))
        c3 = lenet_ref.conv(p2, 16, 120, 5, "c3", s3).reshape(120)
        w, b = lenet_ref.layer("fc1", 120, 84)
        fc1 = np.clip((c3 @ w + b + (1 << (s4 - 1))) >> s4, 0, 127)
        w, b = lenet_ref.layer("fc2", 84, 10)
        rows += [q.reshape(-1)[k:k + 8] for k in range(0, 1024, 8)]
        p1s += map_rows(p1, 6)       # Conv1 runs 6 lanes at P=8
        p2s += map_rows(p2, 8)       # Conv2: 2 groups of 8
        c3s += c3.tolist()
        fc1s += fc1.tolist()
        logits.append((fc1 @ w + b).tolist())
    pred = [int(np.argmax(l)) for l in logits]

    write_rows(DEMO / "lenet_input.hex", rows, 8)
    write_rows(DEMO / "lenet_pool1.hex", p1s, 8)
    write_rows(DEMO / "lenet_pool2.hex", p2s, 8)
    write_values(DEMO / "lenet_c3.hex", c3s, 8)
    write_values(DEMO / "lenet_fc1.hex", fc1s, 8)
    write_values(DEMO / "lenet_logits.hex", sum(logits, []), 32)
    write_values(DEMO / "lenet_pred.hex", pred, 8)
    write_values(DEMO / "lenet_label.hex", labels[idx].tolist(), 8)
    print(f"LeNet: test images {idx}, labels {labels[idx].tolist()}, predictions {pred}")
    for n, l in enumerate(logits):
        print(f"  image {n} logits: {l}")



def main():
    DEMO.mkdir(parents=True, exist_ok=True)
    lenet()
    print(f"wrote LeNet demo vectors to {DEMO}")


if __name__ == "__main__":
    main()
