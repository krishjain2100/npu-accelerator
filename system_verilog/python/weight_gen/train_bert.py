#!/usr/bin/env python3
"""
train_bert.py

PyTorch training pipeline for INT8 BERT Transformer on SST-2 Sentiment dataset.
Trains a 2-layer, 4-head, 64-hidden-dimension BERT model directly on the
Stanford Sentiment Treebank (SST-2) dataset, quantizes the parameters into
signed INT8 weights and INT32 biases matching hardware RTL specifications,
and exports all .mem hex tables for bert_encoder_top.sv.
"""

import os
import sys
import re
import math
import json
import random
import zipfile
import urllib.request
import argparse
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ─── Constants matching Hardware RTL Specs ────────────────────────────────────
PAD_ID = 0
UNK_ID = 100
CLS_ID = 101
SEP_ID = 102

FIXED_VOCAB = {
    "[PAD]": PAD_ID,
    "[UNK]": UNK_ID,
    "[CLS]": CLS_ID,
    "[SEP]": SEP_ID,
    "a": 6,
    "great": 259,
    "movie": 1137,
    "for": 2005,
    "the": 118,
    "whole": 39,
    "family": 90,
    ".": 1012,
    ",": 1010,
    "!": 999,
    "?": 1029,
    "-": 1011,
    "film": 150,
    "this": 120,
    "is": 130,
    "was": 140,
    "it": 160,
    "and": 170,
    "good": 200,
    "best": 210,
    "love": 220,
    "bad": 400,
    "terrible": 410,
    "boring": 420,
    "worst": 430,
    "not": 600,
    "no": 620
}


def download_sst2(data_dir):
    """Downloads and extracts the official GLUE SST-2 dataset if missing."""
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train.tsv")
    nested_train_path = os.path.join(data_dir, "SST-2", "train.tsv")
    extracted_train_path = os.path.join(os.path.dirname(data_dir), "SST-2", "train.tsv")
    if os.path.exists(train_path):
        return train_path
    if os.path.exists(nested_train_path):
        return nested_train_path
    if os.path.exists(extracted_train_path):
        return extracted_train_path

    print(f"Downloading GLUE SST-2 dataset into {data_dir}...")
    url = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"
    zip_path = os.path.join(data_dir, "SST-2.zip")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
        f.write(resp.read())

    print("Extracting SST-2.zip...")
    parent_dir = os.path.dirname(data_dir)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(parent_dir)
    if os.path.exists(zip_path):
        os.remove(zip_path)
    return train_path


def tokenize_words(text):
    clean = text.lower()
    clean = re.sub(r"([.,!?'-])", r" \1 ", clean)
    return clean.split()


def build_vocab(train_tsv, vocab_size=2048):
    """Builds a frequency vocabulary from SST-2 while preserving fixed tokens."""
    counter = Counter()
    with open(train_tsv, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                words = tokenize_words(parts[0])
                counter.update(words)

    vocab = dict(FIXED_VOCAB)
    used_ids = set(vocab.values())

    # Map most frequent words into unused IDs < vocab_size
    next_id = 1
    for word, count in counter.most_common():
        if len(vocab) >= vocab_size:
            break
        if word in vocab:
            continue
        while next_id in used_ids and next_id < vocab_size:
            next_id += 1
        if next_id >= vocab_size:
            break
        vocab[word] = next_id
        used_ids.add(next_id)

    return vocab


def split_training_rows(train_tsv, fraction, seed):
    """Hold out full sentences from train.tsv for choosing the epoch.

    train.tsv mixes full sentences with phrases cut from them. The held-out rows are
    sentences that are not part of any longer row, and every training row contained in a
    held-out sentence is dropped, so no validation text is seen in training.
    Returns (training rows, validation rows) as (text, label) lists.
    """
    rows = []
    with open(train_tsv, "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[1] in ("0", "1"):
                rows.append((parts[0].strip(), int(parts[1])))

    def spans(words):
        return (tuple(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1))

    covered, sentences = set(), []
    for text in sorted({text for text, _ in rows}, key=lambda t: (-len(t.split()), t)):
        words = text.split()
        if tuple(words) not in covered:
            sentences.append(text)
            covered.update(spans(words))
    picked = sorted(sentences)
    random.Random(seed).shuffle(picked)
    held = set(picked[:round(len(picked) * fraction)])
    hidden = {span for text in held for span in spans(text.split())}
    train = [row for row in rows if tuple(row[0].split()) not in hidden]
    val = [row for row in rows if row[0] in held]
    print(f"Split: {len(train)} training rows, {len(val)} held-out sentences, "
          f"{len(rows) - len(train) - len(val)} overlapping rows dropped")
    return train, val


class SST2Dataset(Dataset):
    def __init__(self, tsv_file, vocab, max_len=32, vocab_size=2048, max_samples=None, rows=None):
        self.samples = list(rows or [])
        if rows is None:
            self.load(tsv_file, max_samples)

        self.vocab = vocab
        self.max_len = max_len
        self.vocab_size = vocab_size

    def load(self, tsv_file, max_samples):
        with open(tsv_file, "r", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    text = parts[0]
                    try:
                        label = int(parts[1])
                    except ValueError:
                        continue
                    self.samples.append((text, label))
                    if max_samples and len(self.samples) >= max_samples:
                        break

    def __len__(self):
        return len(self.samples)

    def encode(self, text):
        words = tokenize_words(text)
        max_words = self.max_len - 2
        token_ids = [CLS_ID]
        for w in words[:max_words]:
            tid = self.vocab.get(w, UNK_ID)
            token_ids.append(tid % self.vocab_size)
        token_ids.append(SEP_ID)
        while len(token_ids) < self.max_len:
            token_ids.append(PAD_ID)
        return token_ids

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        token_ids = self.encode(text)
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


# ─── PyTorch Model Matching Hardware Topology ─────────────────────────────────
class HardwareAlignedTransformer(nn.Module):
    def __init__(self, vocab_size=2048, d_model=64, num_heads=4, d_ff=256, num_layers=2, seq_len=32):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_k = d_model // num_heads
        self.seq_len = seq_len

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        self.embed_ln = nn.LayerNorm(d_model, eps=1e-5)

        # Multi-layer encoder
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict({
                # Distinct heads for Q, K, V
                "q_heads": nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)]),
                "k_heads": nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)]),
                "v_heads": nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)]),
                "wo": nn.Linear(d_model, d_model, bias=False),
                "ln1": nn.LayerNorm(d_model, eps=1e-5),
                "fc1": nn.Linear(d_model, d_ff, bias=True),
                "relu": nn.ReLU(),
                "fc2": nn.Linear(d_ff, d_model, bias=True),
                "ln2": nn.LayerNorm(d_model, eps=1e-5),
            })
            self.layers.append(layer)

        # Classifier Head (maps [CLS] vector to 2 logits)
        self.classifier = nn.Linear(d_model, 2, bias=True)

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)

        x = self.token_embed(input_ids) + self.pos_embed(pos)
        x = self.embed_ln(x)

        for layer in self.layers:
            # Multi-Head Attention
            head_outs = []
            for h in range(self.num_heads):
                qh = layer["q_heads"][h](x)  # (B, T, d_k)
                kh = layer["k_heads"][h](x)
                vh = layer["v_heads"][h](x)
                scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.d_k)
                attn = torch.softmax(scores, dim=-1)
                oh = torch.matmul(attn, vh)
                head_outs.append(oh)

            concat_o = torch.cat(head_outs, dim=-1)  # (B, T, d_model)
            att_x = layer["wo"](concat_o)
            x_mid = layer["ln1"](x + att_x)

            # Feed-Forward Network
            ffn = layer["fc2"](layer["relu"](layer["fc1"](x_mid)))
            x = layer["ln2"](x_mid + ffn)

        # Classifier on [CLS] token (index 0)
        cls_vec = x[:, 0, :]
        logits = self.classifier(cls_vec)
        return logits, cls_vec


# ─── Quantization and Packaging Engine ─────────────────────────────────────────
def clamp8(v):
    return max(-128, min(127, int(v)))


def quantize_tensor_int8(tensor, scale=None):
    """Quantizes a float tensor to signed INT8 [-127, 127]."""
    if scale is None:
        max_val = float(tensor.abs().max())
        scale = max(max_val / 127.0, 1e-8)
    q = torch.clamp(torch.round(tensor / scale), -127, 127).to(torch.int8)
    return q.cpu().numpy().tolist(), scale


def quantize_bias_int32(tensor, in_scale, weight_scale):
    """Quantizes float bias to INT32 matching int accumulation scale."""
    b_scale = in_scale * weight_scale
    if b_scale <= 0:
        b_scale = 1e-6
    q = torch.clamp(torch.round(tensor / b_scale), -2147483648, 2147483647).to(torch.int32)
    return q.cpu().numpy().tolist(), b_scale


def post_proc(val_int32, mult=1, shift=0):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)


def exp_lut(diff_mag, scale=127.0, step=0.125):
    return int(round(scale * math.exp(-float(diff_mag) * step)))


def softmax_row(scores, div_scale_bits=15, step=0.125):
    s_max = max(scores)
    exp_vals = [exp_lut(min(int(s_max - s), 255), step=step) for s in scores]
    exp_sum = sum(exp_vals)
    out = []
    for e in exp_vals:
        if exp_sum > 0:
            quot = (e << div_scale_bits) // exp_sum
            out.append(post_proc(quot, mult=127, shift=div_scale_bits))
        else:
            out.append(0)
    return out


def rsqrt_q88(variance, epsilon=1):
    val = 256.0 / math.sqrt(float(variance + epsilon))
    return int(round(val))


def c_div(num, den):
    return int(float(num) / float(den))


def rsqrt_lookup(var_val, epsilon=1, rom_depth=1024):
    if var_val < rom_depth:
        idx, r_shift = var_val, 0
    elif (var_val >> 2) < rom_depth:
        idx, r_shift = var_val >> 2, 1
    elif (var_val >> 4) < rom_depth:
        idx, r_shift = var_val >> 4, 2
    else:
        idx, r_shift = rom_depth - 1, 2
    return rsqrt_q88(idx, epsilon=epsilon), r_shift


def layernorm_row(row, gamma, beta, epsilon=1, mult=1, shift=8):
    d = len(row)
    mean = c_div(sum(row), d)
    diff = [x - mean for x in row]
    var_val = c_div(sum(df * df for df in diff), d)
    rsqrt, r_shift = rsqrt_lookup(var_val, epsilon=epsilon)
    out = []
    for i in range(d):
        norm = (diff[i] * rsqrt) >> r_shift
        scaled = (norm * gamma[i]) + beta[i]
        out.append(post_proc(scaled, mult=mult, shift=shift))
    return out


def matmul_int32(A, B):
    M = len(A)
    K = len(A[0])
    N = len(B[0])
    C = [[0] * N for _ in range(M)]
    for m in range(M):
        a_row = A[m]
        c_row = C[m]
        for k in range(K):
            ak = a_row[k]
            if ak != 0:
                b_row = B[k]
                for n in range(N):
                    c_row[n] += ak * b_row[n]
    return C


def transpose_2d(M):
    return [list(col) for col in zip(*M)]


def compute_encoder_golden(
    X, Wq_heads, Wk_heads, Wv_heads, Wo,
    gamma1, beta1,
    W1, b1, W2, b2,
    gamma2, beta2,
    proj_mult=1, proj_shift=1, scale_shift=2, wo_mult=1, wo_shift=3,
    ln1_mult=1, ln1_shift=8,
    fc1_mult=1, fc1_shift=3, fc2_mult=1, fc2_shift=3,
    ln2_mult=1, ln2_shift=8
):
    T = len(X)
    DM = len(X[0])
    H = len(Wq_heads)

    # 1. MHSA across H distinct heads
    heads_O = []
    for h in range(H):
        Qh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq_heads[h])]
        Kh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk_heads[h])]
        Vh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv_heads[h])]

        KT_h = transpose_2d(Kh)
        S_raw = matmul_int32(Qh, KT_h)
        Sh = [[v >> scale_shift for v in row] for row in S_raw]
        Ah = [softmax_row(row) for row in Sh]
        Oh = [[post_proc(v, 1, 7) for v in row] for row in matmul_int32(Ah, Vh)]
        heads_O.append(Oh)

    O_concat = []
    for r in range(T):
        row_concat = []
        for h in range(H):
            row_concat.extend(heads_O[h][r])
        O_concat.append(row_concat)

    Att_X = [[post_proc(v, wo_mult, wo_shift) for v in row] for row in matmul_int32(O_concat, Wo)]
    Res1 = [[clamp8(X[r][c] + Att_X[r][c]) for c in range(DM)] for r in range(T)]
    X_mid = [layernorm_row(row, gamma1, beta1, epsilon=1, mult=ln1_mult, shift=ln1_shift) for row in Res1]

    # 2. FFN
    H_lin = matmul_int32(X_mid, W1)
    H_relu = [[max(0, post_proc(H_lin[r][c] + b1[c], fc1_mult, fc1_shift)) for c in range(len(b1))] for r in range(T)]

    FFN_lin = matmul_int32(H_relu, W2)
    FFN_X = [[post_proc(FFN_lin[r][c] + b2[c], fc2_mult, fc2_shift) for c in range(DM)] for r in range(T)]

    Res2 = [[clamp8(X_mid[r][c] + FFN_X[r][c]) for c in range(DM)] for r in range(T)]
    Y = [layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2]
    return Y


def pack_matrix_lines(matrix, P):
    K = len(matrix)
    N = len(matrix[0])
    cols_padded = ((N + P - 1) // P) * P
    lines = []
    for g in range(cols_padded // P):
        for k in range(K):
            chunk = [matrix[k][g * P + l] if (g * P + l) < N else 0 for l in range(P)]
            hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
            lines.append(hex_str)
    return lines


def write_packed_slices(path, slices, P):
    with open(path, "w") as f:
        for mat in slices:
            for line in pack_matrix_lines(mat, P):
                f.write(line + "\n")


def write_packed_row_hex(path, matrix, P):
    rows = len(matrix)
    cols = len(matrix[0])
    cols_padded = ((cols + P - 1) // P) * P
    with open(path, "w") as f:
        for r in range(rows):
            for g in range(cols_padded // P):
                chunk = [matrix[r][g * P + l] if (g * P + l) < cols else 0 for l in range(P)]
                hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
                f.write(hex_str + "\n")


def write_packed_bias_slices(path, bias_slices, P):
    with open(path, "w") as f:
        for bias_vec in bias_slices:
            N = len(bias_vec)
            padded_len = ((N + P - 1) // P) * P
            for g in range(padded_len // P):
                chunk = [bias_vec[g * P + l] if (g * P + l) < N else 0 for l in range(P)]
                hex_str = "".join(f"{int(val) & 0xFFFFFFFF:08x}" for val in reversed(chunk))
                f.write(hex_str + "\n")


def export_model_to_rtl(model, vocab, outdir, P=16):
    """
    Quantizes PyTorch model parameters using calibrated dyadic scales (MULT, SHIFT=14)
    and aligned activation scale S_in = 1/16.0 (Q3.4), and generates all bit-exact .mem
    files required by bert_encoder_top.sv and tb_bert_encoder_top.sv.
    """
    os.makedirs(outdir, exist_ok=True)
    DM = model.d_model
    H = model.num_heads
    L = model.num_layers

    print(f"\n==> Quantizing and Exporting Model to RTL Memory Files in: {outdir}")

    # Shared activation scale S_in = 1/16.0 (1.0 in float = 16 in INT8, matching Q3.4 LayerNorm)
    S_in = 1.0 / 16.0
    SHIFT = 14
    PROJ_MULT = 35
    WO_MULT   = 35
    FC1_MULT  = 39
    FC2_MULT  = 35

    S_proj = PROJ_MULT / float(1 << SHIFT)
    S_wo   = WO_MULT   / float(1 << SHIFT)
    S_fc1  = FC1_MULT  / float(1 << SHIFT)
    S_fc2  = FC2_MULT  / float(1 << SHIFT)

    # 1. Embeddings (shared scale S_in = 1/16.0 so token_embed + pos_embed is scale-aligned)
    token_emb_q, _ = quantize_tensor_int8(model.token_embed.weight.data, scale=S_in)
    pos_emb_q, _   = quantize_tensor_int8(model.pos_embed.weight.data, scale=S_in)
    write_packed_row_hex(os.path.join(outdir, "token_embed.mem"), token_emb_q, P)
    write_packed_row_hex(os.path.join(outdir, "pos_embed.mem"), pos_emb_q, P)

    # 2. Classifier Head (W_cls: [64, 2], B_cls: [2], bias scale = S_in * w_scale)
    w_cls_t = model.classifier.weight.data.transpose(0, 1)  # (DM, 2)
    b_cls_t = model.classifier.bias.data                    # (2)
    w_cls_q, w_scale = quantize_tensor_int8(w_cls_t)
    b_cls_q, _ = quantize_bias_int32(b_cls_t, in_scale=S_in, weight_scale=w_scale)

    w_neg = [w_cls_q[r][0] for r in range(DM)]
    w_pos = [w_cls_q[r][1] for r in range(DM)]
    with open(os.path.join(outdir, "w_cls.mem"), "w") as f:
        for val in w_neg + w_pos:
            f.write(f"{int(val) & 0xFF:02x}\n")

    with open(os.path.join(outdir, "b_cls.mem"), "w") as f:
        f.write(f"{int(b_cls_q[0]) & 0xFFFFFFFF:08x}\n")
        f.write(f"{int(b_cls_q[1]) & 0xFFFFFFFF:08x}\n")

    # 3. Encoder Blocks: Q, K, V, WO, W1, B1, W2, B2 with matched dyadic scales
    Wq_slices = []
    Wk_slices = []
    Wv_slices = []
    Wo_slices = []
    W1_slices = []
    b1_slices = []
    W2_slices = []
    b2_slices = []

    for l_idx in range(L):
        layer = model.layers[l_idx]
        for h in range(H):
            wq = layer["q_heads"][h].weight.data.transpose(0, 1)
            wk = layer["k_heads"][h].weight.data.transpose(0, 1)
            wv = layer["v_heads"][h].weight.data.transpose(0, 1)
            q_q, _ = quantize_tensor_int8(wq, scale=S_proj)
            k_q, _ = quantize_tensor_int8(wk, scale=S_proj)
            v_q, _ = quantize_tensor_int8(wv, scale=S_proj)
            Wq_slices.append(q_q)
            Wk_slices.append(k_q)
            Wv_slices.append(v_q)

        wo = layer["wo"].weight.data.transpose(0, 1)
        wo_q, _ = quantize_tensor_int8(wo, scale=S_wo)
        Wo_slices.append(wo_q)

        w1 = layer["fc1"].weight.data.transpose(0, 1)  # (DM, DFF)
        b1 = layer["fc1"].bias.data                    # (DFF)
        w1_q, _ = quantize_tensor_int8(w1, scale=S_fc1)
        b1_q, _ = quantize_bias_int32(b1, in_scale=S_in, weight_scale=S_fc1)
        W1_slices.append(w1_q)
        b1_slices.append(b1_q)

        w2 = layer["fc2"].weight.data.transpose(0, 1)  # (DFF, DM)
        b2 = layer["fc2"].bias.data                    # (DM)
        w2_q, _ = quantize_tensor_int8(w2, scale=S_fc2)
        b2_q, _ = quantize_bias_int32(b2, in_scale=S_in, weight_scale=S_fc2)
        W2_slices.append(w2_q)
        b2_slices.append(b2_q)

    write_packed_slices(os.path.join(outdir, "top_wq.mem"), Wq_slices, P)
    write_packed_slices(os.path.join(outdir, "top_wk.mem"), Wk_slices, P)
    write_packed_slices(os.path.join(outdir, "top_wv.mem"), Wv_slices, P)
    write_packed_slices(os.path.join(outdir, "top_wo.mem"), Wo_slices, P)

    write_packed_slices(os.path.join(outdir, "top_w1.mem"), W1_slices, P)
    write_packed_bias_slices(os.path.join(outdir, "top_b1.mem"), b1_slices, P)
    write_packed_slices(os.path.join(outdir, "top_w2.mem"), W2_slices, P)
    write_packed_bias_slices(os.path.join(outdir, "top_b2.mem"), b2_slices, P)

    # 4. LayerNorm weights (Q3.4 gamma: 1.0 = 16.0; Q20.12 beta: 1.0 = 4096.0)
    embed_ln_gamma = torch.clamp(torch.round(model.embed_ln.weight.data * 16.0), -128, 127).to(torch.int8).cpu().tolist()
    embed_ln_beta = torch.clamp(torch.round(model.embed_ln.bias.data * 4096.0), -2147483648, 2147483647).to(torch.int32).cpu().tolist()

    ln1_gamma_layers = []
    ln1_beta_layers = []
    ln2_gamma_layers = []
    ln2_beta_layers = []

    for l_idx in range(L):
        layer = model.layers[l_idx]
        ln1_g = torch.clamp(torch.round(layer["ln1"].weight.data * 16.0), -128, 127).to(torch.int8).cpu().tolist()
        ln1_b = torch.clamp(torch.round(layer["ln1"].bias.data * 4096.0), -2147483648, 2147483647).to(torch.int32).cpu().tolist()
        ln1_gamma_layers.append(ln1_g)
        ln1_beta_layers.append(ln1_b)

        ln2_g = torch.clamp(torch.round(layer["ln2"].weight.data * 16.0), -128, 127).to(torch.int8).cpu().tolist()
        ln2_b = torch.clamp(torch.round(layer["ln2"].bias.data * 4096.0), -2147483648, 2147483647).to(torch.int32).cpu().tolist()
        ln2_gamma_layers.append(ln2_g)
        ln2_beta_layers.append(ln2_b)

    with open(os.path.join(outdir, "top_embed_ln_gamma.mem"), "w") as f:
        for val in embed_ln_gamma:
            f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(outdir, "top_embed_ln_beta.mem"), "w") as f:
        for val in embed_ln_beta:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    with open(os.path.join(outdir, "top_ln1_gamma.mem"), "w") as f:
        for l in range(L):
            for val in ln1_gamma_layers[l]:
                f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(outdir, "top_ln1_beta.mem"), "w") as f:
        for l in range(L):
            for val in ln1_beta_layers[l]:
                f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    with open(os.path.join(outdir, "top_ln2_gamma.mem"), "w") as f:
        for l in range(L):
            for val in ln2_gamma_layers[l]:
                f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(outdir, "top_ln2_beta.mem"), "w") as f:
        for l in range(L):
            for val in ln2_beta_layers[l]:
                f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # 5. Compute bit-exact golden reference outputs for RTL testbench
    input_tokens_path = os.path.join(outdir, "input_tokens.mem")
    token_ids = []
    if os.path.exists(input_tokens_path):
        with open(input_tokens_path) as f:
            token_ids = [int(line.strip(), 16) % model.token_embed.num_embeddings for line in f if line.strip()][:model.seq_len]
    if len(token_ids) < model.seq_len:
        base_tokens = [101, 6, 259, 1137, 2005, 118, 39, 90, 1012, 102]
        token_ids = [base_tokens[i] if i < len(base_tokens) else 0 for i in range(model.seq_len)]

    buf_a = []
    for i in range(model.seq_len):
        tid = token_ids[i]
        summed = [clamp8(token_emb_q[tid][c] + pos_emb_q[i][c]) for c in range(DM)]
        buf_a.append(layernorm_row(summed, embed_ln_gamma, embed_ln_beta, epsilon=1, mult=1, shift=8))

    Wq_layers = [Wq_slices[l * H : (l + 1) * H] for l in range(L)]
    Wk_layers = [Wk_slices[l * H : (l + 1) * H] for l in range(L)]
    Wv_layers = [Wv_slices[l * H : (l + 1) * H] for l in range(L)]

    # Layer 0 (full sequence)
    buf_b = compute_encoder_golden(
        buf_a, Wq_layers[0], Wk_layers[0], Wv_layers[0], Wo_slices[0],
        ln1_gamma_layers[0], ln1_beta_layers[0], W1_slices[0], b1_slices[0], W2_slices[0], b2_slices[0],
        ln2_gamma_layers[0], ln2_beta_layers[0],
        proj_mult=PROJ_MULT, proj_shift=SHIFT, scale_shift=7, wo_mult=WO_MULT, wo_shift=SHIFT,
        ln1_mult=1, ln1_shift=8, fc1_mult=FC1_MULT, fc1_shift=SHIFT, fc2_mult=FC2_MULT, fc2_shift=SHIFT,
        ln2_mult=1, ln2_shift=8
    )

    # Layer 1 ([CLS] Row 0)
    layer1 = compute_encoder_golden(
        buf_b, Wq_layers[1], Wk_layers[1], Wv_layers[1], Wo_slices[1],
        ln1_gamma_layers[1], ln1_beta_layers[1], W1_slices[1], b1_slices[1], W2_slices[1], b2_slices[1],
        ln2_gamma_layers[1], ln2_beta_layers[1],
        proj_mult=PROJ_MULT, proj_shift=SHIFT, scale_shift=7, wo_mult=WO_MULT, wo_shift=SHIFT,
        ln1_mult=1, ln1_shift=8, fc1_mult=FC1_MULT, fc1_shift=SHIFT, fc2_mult=FC2_MULT, fc2_shift=SHIFT,
        ln2_mult=1, ln2_shift=8
    )
    cls_vec = layer1[0]
    logit_neg = sum(cls_vec[i] * w_cls_q[i][0] for i in range(DM)) + b_cls_q[0]
    logit_pos = sum(cls_vec[i] * w_cls_q[i][1] for i in range(DM)) + b_cls_q[1]

    with open(os.path.join(outdir, "expected_cls_vec.mem"), "w") as f:
        for val in cls_vec:
            f.write(f"{int(val) & 0xFF:02x}\n")

    with open(os.path.join(outdir, "expected_logits.mem"), "w") as f:
        f.write(f"{logit_neg & 0xFFFFFFFF:08x}\n")
        f.write(f"{logit_pos & 0xFFFFFFFF:08x}\n")

    # Save vocab.json
    vocab_path = os.path.join(outdir, "vocab.json")
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2)
    torch.save(
        {
            "token_embed": token_emb_q,
            "pos_embed": pos_emb_q,
            "classifier_weight": w_cls_q,
            "classifier_bias": b_cls_q,
            "Wq_layers": Wq_layers,
            "Wk_layers": Wk_layers,
            "Wv_layers": Wv_layers,
            "Wo_layers": Wo_slices,
            "W1_layers": W1_slices,
            "b1_layers": b1_slices,
            "W2_layers": W2_slices,
            "b2_layers": b2_slices,
            "embed_ln_gamma": embed_ln_gamma,
            "embed_ln_beta": embed_ln_beta,
            "ln1_gamma_layers": ln1_gamma_layers,
            "ln1_beta_layers": ln1_beta_layers,
            "ln2_gamma_layers": ln2_gamma_layers,
            "ln2_beta_layers": ln2_beta_layers,
        },
        os.path.join(outdir, "bert_int8_quantized.pt"),
    )

    pred = 1 if logit_pos > logit_neg else 0
    print(f"Export completed: Wrote all .mem tables and vocab.json to {outdir}")
    print(f"RTL Golden Logits: logit_neg={logit_neg}, logit_pos={logit_pos}, prediction={pred}")


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)
    acc = correct / max(1, total)
    avg_loss = total_loss / max(1, total)
    return acc, avg_loss


def train_model(args):
    os.makedirs(args.outdir, exist_ok=True)
    data_dir = args.data_dir
    checkpoint_path = os.path.join(args.outdir, "best_sst2_model.pt")
    vocab_path = os.path.join(args.outdir, "vocab.json")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    if args.export_only and os.path.exists(checkpoint_path):
        print(f"\n==> Fast export mode: Loading model checkpoint from {checkpoint_path}...")
        model = HardwareAlignedTransformer(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            seq_len=args.seq_len
        ).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        if os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab = json.load(f)
        else:
            train_tsv = download_sst2(data_dir)
            vocab = build_vocab(train_tsv, vocab_size=args.vocab_size)
        export_model_to_rtl(model, vocab, args.outdir, P=args.p)
        return

    train_tsv = download_sst2(data_dir)
    dev_tsv = os.path.join(os.path.dirname(train_tsv), "dev.tsv")

    print("\n==> Building vocabulary from SST-2 corpus...")
    vocab = build_vocab(train_tsv, vocab_size=args.vocab_size)
    print(f"Vocabulary size: {len(vocab)} words (including special tokens)")

    # The vocabulary counts words over all of train.tsv, so token IDs do not depend on the split.
    train_rows, val_rows = split_training_rows(train_tsv, args.val_fraction, args.seed)
    train_dataset = SST2Dataset(None, vocab, max_len=args.seq_len, vocab_size=args.vocab_size,
                                rows=train_rows[:args.max_train_samples])
    val_dataset = SST2Dataset(None, vocab, max_len=args.seq_len, vocab_size=args.vocab_size, rows=val_rows)
    dev_dataset = SST2Dataset(dev_tsv, vocab, max_len=args.seq_len, vocab_size=args.vocab_size)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"\n==> Initializing SST-2 Transformer Model on device: {device}")
    model = HardwareAlignedTransformer(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        seq_len=args.seq_len
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,} (d={args.d_model}, L={args.num_layers}, H={args.num_heads})")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\n==> Training for {args.epochs} Epochs on SST-2 ({len(train_dataset)} train samples)...")
    best_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(logits, dim=-1)
            train_correct += (preds == batch_y).sum().item()
            train_total += batch_x.size(0)

        scheduler.step()
        train_acc = train_correct / train_total
        avg_train_loss = train_loss / train_total

        val_acc, val_loss = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_accuracy": train_acc, "validation_accuracy": val_acc})
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.outdir, "best_sst2_model.pt"))

    print(f"\nTraining Complete! Best Validation Accuracy: {best_acc*100:.2f}%")

    # Load best checkpoint
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # The SST-2 dev set is only read here, after the epoch is fixed.
    dev_acc, _ = evaluate(model, dev_loader, device)
    print(f"FP32 accuracy on the SST-2 dev set: {dev_acc*100:.2f}% ({len(dev_dataset)} sentences)")
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump({"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "val_fraction": args.val_fraction, "training_rows": len(train_dataset),
                   "validation_sentences": len(val_dataset), "history": history,
                   "selected_epoch": max(history, key=lambda h: h["validation_accuracy"])["epoch"],
                   "fp32_dev_accuracy": dev_acc}, f, indent=2)

    # Export to RTL Memory Files
    export_model_to_rtl(model, vocab, args.outdir, P=args.p)

    # Test Sample Sentences
    test_sentences = [
        ("a great movie for the whole family .", 1),
        ("this film is terrible and boring .", 0),
        ("a brilliant masterpiece of cinema .", 1),
        ("a waste of time and money .", 0)
    ]

    print("\n==> Testing Model Sentiment Inference:")
    model.eval()
    for text, exp_label in test_sentences:
        t_ids = train_dataset.encode(text)
        t_tensor = torch.tensor([t_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _ = model(t_tensor)
            pred = torch.argmax(logits, dim=-1).item()
            sentiment = "POSITIVE (1)" if pred == 1 else "NEGATIVE (0)"
            status = "MATCH" if pred == exp_label else "MISMATCH"
            print(f"  Sentence: '{text}' -> Predicted: {sentiment} (Logits: {logits.cpu().numpy().tolist()[0]}) [{status}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PyTorch Transformer Model on SST-2 for FPGA RTL")
    default_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/SST-2")
    default_outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../mem/bert")
    parser.add_argument("--data-dir", type=str, default=default_data_dir)
    parser.add_argument("--outdir", type=str, default=default_outdir)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="share of full training sentences held out to choose the epoch")
    parser.add_argument("--device", default="cpu", help="cpu gives repeatable weights")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limit samples for quick test")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--p", type=int, default=16)
    parser.add_argument("--export-only", action="store_true", help="Skip training and export existing checkpoint")

    args = parser.parse_args()
    train_model(args)
