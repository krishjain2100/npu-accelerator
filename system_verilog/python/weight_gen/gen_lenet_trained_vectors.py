#!/usr/bin/env python3
"""Export the trained LeNet ROMs with digit inputs and their integer-model outputs.

Weights are the INT8 conversion of checkpoints/lenet_float.pt. By default this writes the supplied digit 7 for
the unified accelerator (K=5/5/5). With --stream it writes the first --images MNIST test images
and their Pool1, Pool2 and logit values for tb_lenet_stream. The first four are the supplied
digits 7, 2, 1, 0; more than four downloads the MNIST test files if they are missing.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import quantize_cnn as cnn

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "submission/common/Python"))
import lenet_model
from memory import read


def write(path, values, lanes, bits=8):
    """Write one packed word per row; every image starts on a new word."""
    values = np.atleast_2d(values)
    padded = np.pad(values, ((0, 0), (0, -values.shape[1] % lanes))).reshape(-1, lanes)
    path.write_text("\n".join(cnn.pack(row, bits) for row in padded) + "\n")


def stream_images(count):
    """First images of the MNIST test set, scaled to 0..15 and padded to 32x32."""
    supplied = read(REPO / "submission/inputs/lenet/case_1.hex", 8).reshape(-1, 32 * 32)
    if count <= len(supplied):
        return supplied[:count]
    from train_lenet import dataset
    pixels = dataset(REPO / "system_verilog/data/mnist", False, True).tensors[0].numpy()
    if count > len(pixels):
        raise SystemExit(f"the MNIST test set has {len(pixels)} images")
    scaled = (pixels[:count].astype(np.int64) * 15 + 127) // 255
    images = np.pad(scaled, ((0, 0), (2, 2), (2, 2))).reshape(count, -1)
    if not np.array_equal(images[:len(supplied)], supplied):
        raise SystemExit("MNIST test images do not match the supplied digits")
    return images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--kpar", type=int, nargs=3, default=[5, 5, 5], metavar=("C1", "C2", "C3"))
    ap.add_argument("--stream", action="store_true", help="MNIST test images for tb_lenet_stream")
    ap.add_argument("--images", type=int, default=4, help="number of images with --stream")
    ap.add_argument("--outdir", type=Path)
    args = ap.parse_args()
    if args.images < 1:
        ap.error("--images must be positive")
    out = args.outdir or REPO / "system_verilog/mem" / ("lenet" if args.stream else "lenet_unified")
    out.mkdir(parents=True, exist_ok=True)
    layers, shifts = cnn.quantize_lenet()
    if tuple(shifts) != lenet_model.SHIFTS:
        raise SystemExit("run install_weights.py first: the reference model has other shifts")
    factors = dict(zip(("c1", "c2", "c3"), args.kpar))
    for name in ("c1", "c2", "c3", "fc1", "fc2"):
        cnn.export_layer(layers[name], name, args.p, factors.get(name, 5), out)
    lenet_model.ROM, lenet_model.P, lenet_model.FACTORS = out, args.p, factors
    if args.stream:
        images = stream_images(args.images)
    else:
        images = read(REPO / "submission/inputs/unified/lenet.hex", 8).reshape(-1, 32 * 32)
    stages = [lenet_model.forward(image.reshape(32, 32, 1)) for image in images]
    logits = np.stack([s[-1] for s in stages])
    if args.stream:
        def lanes(channels):
            groups = -(-channels // args.p)
            return -(-channels // groups)
        write(out / "tb_stream_input.hex", images, args.p)
        write(out / "tb_stream_pool1.hex", np.stack([s[0].reshape(-1) for s in stages]), lanes(6))
        write(out / "tb_stream_pool2.hex", np.stack([s[1].reshape(-1) for s in stages]), lanes(16))
        write(out / "tb_stream_logits.hex", logits, args.p, 32)
    else:
        write(out / "tb_lenet_input.hex", images, args.p)
        write(out / "tb_lenet_expected_logits.hex", logits, args.p, 32)
    print("shifts:", *shifts)
    for row in logits:
        print("logits:", *row, "class:", int(np.argmax(row)))


if __name__ == "__main__":
    main()
