#!/usr/bin/env python3
"""Train LeNet-5 on MNIST in plain FP32.

The input is the same as the hardware's: MNIST pixels scaled to 0..15 and padded to 32x32.
Nothing is rounded or clipped during training. quantize_cnn.py converts the result to INT8
and testing/score_accuracy.py scores both versions. Writes mem/lenet/fp32/checkpoint.pt;
the released copy is checkpoints/lenet_float.pt.

  python train_lenet.py --download
"""
import argparse
import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": (2051, 60000),
    "train-labels-idx1-ubyte.gz": (2049, 60000),
    "t10k-images-idx3-ubyte.gz": (2051, 10000),
    "t10k-labels-idx1-ubyte.gz": (2049, 10000),
}


def read_idx(path: Path, magic: int, count: int) -> np.ndarray:
    with gzip.open(path, "rb") as src:
        data = src.read()
    actual_magic, actual_count = struct.unpack_from(">II", data)
    if (actual_magic, actual_count) != (magic, count):
        raise ValueError(f"invalid MNIST IDX header in {path}")
    if magic == 2051:
        rows, cols = struct.unpack_from(">II", data, 8)
        if (rows, cols) != (28, 28):
            raise ValueError(f"expected 28x28 images, got {rows}x{cols}")
        array = np.frombuffer(data, dtype=np.uint8, offset=16)
        return array.reshape(count, 28, 28).copy()
    return np.frombuffer(data, dtype=np.uint8, offset=8).copy()


def dataset(data_dir: Path, train: bool, download: bool):
    names = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz") if train else \
            ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = data_dir / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} missing; rerun with --download")
            urllib.request.urlretrieve(URL + name, path)
    images = read_idx(data_dir / names[0], *FILES[names[0]])
    labels = read_idx(data_dir / names[1], *FILES[names[1]])
    return torch.utils.data.TensorDataset(torch.from_numpy(images), torch.from_numpy(labels).long())


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5)
        self.c2 = nn.Conv2d(6, 16, 5)
        self.c3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)

    def forward(self, image_u8):
        # same preprocessing as the hardware: uint8 -> 0..15, pad 2, then /15
        x = ((image_u8.float() * 15 + 127) // 255).unsqueeze(1) / 15
        x = F.pad(x, (2, 2, 2, 2))
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.relu(self.c3(x)).flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/mnist")
    ap.add_argument("--download", action="store_true", help="fetch the MNIST files if missing")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", type=Path, default=ROOT / "mem/lenet/fp32")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train = dataset(args.data_dir, True, args.download)
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True)
    model = LeNet()
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, labels in loader:
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optim.step()
            total += float(loss) * len(labels)
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(train):.4f}", flush=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.outdir / "checkpoint.pt")
    print(f"saved {args.outdir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
