"""DS-CNN-S: 10x4 stride-2 conv64, four DW3x3/PW1x1 blocks, GAP, FC12.
Inference copied from gen_audio_cnn_vectors.py; weights loaded from HDL hex.
"""
import numpy as np
import torch
from torch.nn import functional as F

SHIFTS = [8, 5, 7, 6, 7, 5, 7, 6, 7]
SAMPLES = ['Miscellaneous/clips/yes/022cd682_nohash_0.wav', 'Miscellaneous/clips/no/096456f9_nohash_0.wav', 'Miscellaneous/clips/on/022cd682_nohash_0.wav', 'Miscellaneous/clips/off/096456f9_nohash_0.wav']
def integer_reference(x, weights):
    t = torch.from_numpy(x.astype(np.float32))[None, None]
    shifts = weights['shifts']
    features = []
    for i in range(9):
        if i == 0:
            t = F.pad(t, (1, 1, 4, 5))
        w = torch.from_numpy(weights[f'w{i}'].astype(np.float32))
        b = torch.from_numpy(weights[f'b{i}'].astype(np.float32))
        t = F.conv2d(t, w, b, stride=2 if i == 0 else 1,
                     padding=1 if i % 2 else 0, groups=64 if i % 2 else 1)
        shift = int(shifts[i])
        t = torch.floor((t + (1 << (shift - 1)) if shift else t) / (1 << shift)).clamp(0, 127)
        features.append(t[0].permute(1, 2, 0).numpy().astype(np.int8))
    pooled = torch.floor((t.sum((2, 3)) + 62) / 125)
    w = torch.from_numpy(weights['wf'].astype(np.float32))
    b = torch.from_numpy(weights['bf'].astype(np.float32))
    logits = (F.linear(pooled, w, b)[0]).numpy().astype(np.int32)
    return features, pooled[0].numpy().astype(np.int8), logits
