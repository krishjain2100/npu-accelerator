#!/usr/bin/env python3
"""Train the published DS-CNN-S topology on Speech Commands V1 in plain FP32.

The architecture, 10-MFCC input, and 12-class task follow Hello Edge Table 7.
FFT/DCT details and the silence sampling are local reproducibility choices. The input is
the same INT8 MFCCs the hardware receives; nothing inside the network is rounded or clipped.
The best epoch is chosen on the validation split. quantize_cnn.py converts the checkpoint to
INT8 and testing/score_accuracy.py scores both versions on the test split.
"""
import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'preProcess'))
from preprocess_audio import preprocess, mfcc_from_samples, quantize_mfcc, SR

LABELS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go', 'unknown', 'silence']


class DSCNNS(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(1, 64, (10, 4), stride=2, bias=True)])
        for _ in range(4):
            self.convs.append(nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=True))
            self.convs.append(nn.Conv2d(64, 64, 1, bias=True))
        self.norms = nn.ModuleList([nn.BatchNorm2d(64) for _ in self.convs])
        self.classifier = nn.Linear(64, len(LABELS))

    def forward(self, x):
        x = x.float().unsqueeze(1)
        # TensorFlow SAME for 49x10, 10x4 kernel, stride 2: 25x5 output.
        x = F.pad(x, (1, 1, 4, 5))
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x)))
        return self.classifier(x.mean((2, 3)))


def _split_name(path, val, test):
    rel = str(path).replace('\\', '/')
    if rel in val:
        return 1
    if rel in test:
        return 2
    return 0


def _manifest(dataset):
    val = set((dataset / 'validation_list.txt').read_text().splitlines())
    test = set((dataset / 'testing_list.txt').read_text().splitlines())
    rows = [[], [], []]
    for folder in sorted(dataset.iterdir()):
        if not folder.is_dir() or folder.name.startswith('_'):
            continue
        label = LABELS.index(folder.name) if folder.name in LABELS[:10] else 10
        for wav in sorted(folder.glob('*.wav')):
            rel = wav.relative_to(dataset)
            rows[_split_name(rel, val, test)].append((str(wav), label, rel.as_posix()))
    for split_rows in rows:
        known = [r for r in split_rows if r[1] != 10]
        unknown = [r for r in split_rows if r[1] == 10]
        # Hash the path inside the dataset, so every machine samples the same clips.
        unknown.sort(key=lambda r: hashlib.sha256(r[2].encode()).digest())
        # Match the paper's 10% unknown and 10% silence class balance.
        n = round(len(known) / 8)
        split_rows[:] = known + unknown[:n] + [(None, 11, None)] * n
    return rows


def load_data(dataset, cache):
    if cache.exists():
        z = np.load(cache)
        if str(z['dataset']) == str(dataset.resolve()):
            return z['x'], z['y'], z['split']
    if not (dataset / 'validation_list.txt').exists() or not (dataset / 'testing_list.txt').exists():
        raise FileNotFoundError('Speech Commands V1 missing; run preProcess/fetch_speech_commands.py')
    rows = _manifest(dataset)
    background = []
    for path in sorted((dataset / '_background_noise_').glob('*.wav')):
        with wave.open(str(path), 'rb') as f:
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != SR:
                continue
            background.append(np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768)
    x, y, split = [], [], []
    for i, group in enumerate(rows):
        rng = np.random.default_rng(2026 + i)
        for wav, label, _ in group:
            if wav:
                feature = preprocess(wav)
            elif background:
                noise = background[int(rng.integers(len(background)))]
                lo = (len(noise) - SR) * [0.0, 0.8, 0.9][i]
                hi = (len(noise) - SR) * [0.8, 0.9, 1.0][i]
                start = int(rng.integers(max(0, int(lo)), max(1, int(hi))))
                feature = quantize_mfcc(mfcc_from_samples(noise[start:start + SR] * rng.uniform(.05, .5)))
            else:
                feature = np.zeros((49, 10), np.int8)
            x.append(feature)
            y.append(label)
            split.append(i)
        print(f'prepared split {i}: {len(group)} clips', flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=np.asarray(x), y=np.asarray(y), split=np.asarray(split), dataset=str(dataset.resolve()))
    return np.asarray(x), np.asarray(y), np.asarray(split)


def evaluate(model, x, y, batch_size, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for base in range(0, len(y), batch_size):
            xb = torch.from_numpy(x[base:base + batch_size]).to(device)
            correct += int((model(xb).argmax(1).cpu().numpy() == y[base:base + batch_size]).sum())
    return correct / len(y)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, default=ROOT / 'preProcess/speech_commands_v0.01')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--device', default='cpu', help='cpu gives repeatable weights')
    ap.add_argument('--outdir', type=Path, default=ROOT / 'mem/audio/dscnn_s')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    args.outdir.mkdir(parents=True, exist_ok=True)
    x, y, split = load_data(args.dataset, args.outdir / 'features.npz')
    device = torch.device(args.device)
    model = DSCNNS().to(device)
    train_x = torch.from_numpy(x[split == 0])
    train_y = torch.from_numpy(y[split == 0]).long()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_x, train_y),
                                         batch_size=args.batch_size, shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=5e-4)
    best = -1.0
    history = []
    for epoch in range(args.epochs):
        if epoch >= 10:
            optim.param_groups[0]['lr'] = 1e-4 if epoch < 20 else 2e-5
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optim.step()
        va = evaluate(model, x[split == 1], y[split == 1], args.batch_size, device)
        history.append({'epoch': epoch + 1, 'validation_accuracy': va})
        print(history[-1], flush=True)
        if va > best:
            best = va
            torch.save(model.state_dict(), args.outdir / 'checkpoint.pt')
        (args.outdir / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    metrics = {'dataset': 'Speech Commands V1', 'task': LABELS, 'model': 'DS-CNN-S, FP32',
               'best_epoch': max(history, key=lambda h: h['validation_accuracy'])['epoch'],
               'validation_accuracy': best,
               'split_counts': [int((split == i).sum()) for i in range(3)],
               'epochs': args.epochs, 'seed': args.seed}
    (args.outdir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
