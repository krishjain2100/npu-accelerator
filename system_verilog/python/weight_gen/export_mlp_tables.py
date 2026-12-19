#!/usr/bin/env python3
"""Export FashionMNIST MLP weights and packed biases for mlp_core (P=16).

Loads mem/mlp/mlp_fp32.pt, or trains the float 784-256-128-10 model first
when that checkpoint is missing. Requant constants are printed so they can
be checked against include/mlp_params.svh.
"""
import argparse
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "verilog" / "MLP" / "data"
OUT_DIR = BASE_DIR / "system_verilog" / "mem" / "mlp"
CHECKPOINT = OUT_DIR / "mlp_fp32.pt"

P = 16
DIMS = (784, 256, 128, 10)
FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FASHION_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
IN_QMAX = 127  # input pixels quantized to [0, 127], scale 1/127
CALIB_SAMPLES = 10000
CALIB_PCT = 0.9999
M_BITS = 15    # M normalized to [2^14, 2^15]


class MLP(nn.Module):
    def __init__(self, dims=DIMS):
        super().__init__()
        self.fc1 = nn.Linear(dims[0], dims[1])
        self.fc2 = nn.Linear(dims[1], dims[2])
        self.fc3 = nn.Linear(dims[2], dims[3])

    def forward(self, x, return_hidden=False):
        x = x.flatten(1)
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        out = self.fc3(h2)
        if return_hidden:
            return h1, h2, out
        return out


def fetch_fmnist(path):
    """Download one official FashionMNIST file if it is missing."""
    if path.exists():
        return
    print(f"Downloading {path.name}", flush=True)
    with urllib.request.urlopen(FASHION_URL + path.name, timeout=120) as response:
        data = response.read()
    if hashlib.md5(data).hexdigest() != FASHION_MD5[path.name]:
        raise ValueError(f"checksum mismatch: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def load_fmnist(train):
    # Read the official IDX files directly, so torchvision is not needed.
    raw = DATA_DIR / "FashionMNIST" / "raw"
    prefix = "train" if train else "t10k"
    image_path = raw / f"{prefix}-images-idx3-ubyte.gz"
    label_path = raw / f"{prefix}-labels-idx1-ubyte.gz"
    fetch_fmnist(image_path)
    fetch_fmnist(label_path)
    with gzip.open(image_path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051 or (rows, cols) != (28, 28):
            raise ValueError(f"invalid FashionMNIST image header: {image_path}")
        images = np.frombuffer(f.read(), dtype=np.uint8).copy()
    with gzip.open(label_path, "rb") as f:
        label_magic, label_count = struct.unpack(">II", f.read(8))
        if label_magic != 2049 or label_count != count:
            raise ValueError(f"invalid FashionMNIST label header: {label_path}")
        labels = np.frombuffer(f.read(), dtype=np.uint8).copy()
    if images.size != count * rows * cols or labels.size != count:
        raise ValueError("FashionMNIST IDX payload length mismatch")
    return torch.from_numpy(images.reshape(count, rows, cols)), torch.from_numpy(labels.astype(np.int64))


def quantize_input(img_u8):
    """uint8 pixels [N,28,28] -> int64 [N,784] in [0,127] = round(p*127/255)."""
    p = img_u8.reshape(img_u8.shape[0], -1).long()
    return (p * IN_QMAX + 127) // 255


def input_to_float(xq):
    return xq.float() / IN_QMAX


def requant_params(m):
    """Real multiplier m (0 < m < 1) -> integer (M, S) with m ~= M / 2^S."""
    assert 0 < m < 1
    S = 0
    while round(m * (1 << S)) < (1 << (M_BITS - 1)):
        S += 1
    M = round(m * (1 << S))
    assert 1 <= S <= 47 and M <= (1 << M_BITS)
    return M, S


def train(epochs=20, batch=128, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    xtr_u8, ytr = load_fmnist(train=True)
    xtr = input_to_float(quantize_input(xtr_u8))
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = xtr.shape[0]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
        sched.step()
        print(f"epoch {epoch + 1:2d}  loss {total / n:.4f}")
    torch.save(model.state_dict(), CHECKPOINT)
    print("saved", CHECKPOINT)
    return model


def pack_line(values, bits):
    mask = (1 << bits) - 1
    word = sum((int(v) & mask) << (i * bits) for i, v in enumerate(values))
    return f"{word:0{P * bits // 4}x}"


def load_model(retrain=False):
    """The float model from mem/mlp/mlp_fp32.pt, trained first when missing."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if retrain or not CHECKPOINT.exists():
        model = train()
    else:
        model = MLP()
        model.load_state_dict(torch.load(CHECKPOINT))
    model.eval()
    return model


def quantize(model):
    """int8 weights, int32 biases and the hidden layers' requant constants (M, S)."""
    layers = [model.fc1, model.fc2, model.fc3]
    xtr_u8, _ = load_fmnist(train=True)

    with torch.no_grad():
        h1, h2, _ = model(input_to_float(quantize_input(xtr_u8[:CALIB_SAMPLES])), return_hidden=True)
    act_scale = [1.0 / IN_QMAX]
    for h in (h1, h2):
        act_scale.append(torch.quantile(h.flatten(), CALIB_PCT).item() / 127)

    Wq, bq, Ms, Ss = [], [], [], []
    for l, fc in enumerate(layers):
        W = fc.weight.detach().double()
        b = fc.bias.detach().double()
        s_in = act_scale[l]
        s_w = W.abs().max().item() / 127
        s_b = s_in * s_w
        Wq.append((W / s_w).round().clamp(-128, 127).to(torch.int8))
        bq.append((b / s_b).round().to(torch.int32))
        if l < len(layers) - 1:
            M, S = requant_params(s_b / act_scale[l + 1])
            Ms.append(M)
            Ss.append(S)
    return Wq, bq, Ms, Ss


def main():
    global DATA_DIR, OUT_DIR, CHECKPOINT
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="train even if the checkpoint exists")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder holding FashionMNIST/raw")
    ap.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    DATA_DIR, OUT_DIR, CHECKPOINT = args.data_dir, args.outdir, args.outdir / "mlp_fp32.pt"

    Wq, bq, Ms, Ss = quantize(load_model(args.retrain))
    for l, (M, S) in enumerate(zip(Ms, Ss)):
        print(f"MLP_M{l}={M} MLP_S{l}={S}")

    xte_u8, yte = load_fmnist(train=False)
    xte_q = quantize_input(xte_u8)

    # Export each layer's weights and packed biases
    for l in range(3):
        W = Wq[l]
        N, K = W.shape
        G = (N + P - 1) // P

        # Weights: group g = 0..G-1, input k = 0..K-1, lane p = 0..P-1
        w_lines = []
        for g in range(G):
            for k in range(K):
                row = [W[g * P + p, k].item() if (g * P + p) < N else 0 for p in range(P)]
                w_lines.append(pack_line(row, 8))
        (OUT_DIR / f"l{l}_weights.hex").write_text("\n".join(w_lines) + "\n")
        print(f"Layer {l}: {N}x{K} -> {len(w_lines)} weight rows")

        # Biases: G groups, each P * 32-bit
        b = bq[l].tolist()
        b_lines = []
        for g in range(G):
            row = [b[g * P + p] if (g * P + p) < N else 0 for p in range(P)]
            b_lines.append(pack_line(row, 32))
        (OUT_DIR / f"l{l}_bias.hex").write_text("\n".join(b_lines) + "\n")
        print(f"Layer {l}: {G} bias rows")

    # Export test sample 0 for FashionMNIST
    test_img = xte_q[0].numpy().flatten()
    img_lines = []
    for base in range(0, len(test_img), P):
        row = test_img[base:base + P]
        img_lines.append(pack_line(row, 8))
    (OUT_DIR / "test_img.hex").write_text("\n".join(img_lines) + "\n")
    print(f"Wrote test_img.hex (label={yte[0].item()})")

if __name__ == "__main__":
    main()
