#!/usr/bin/env python3
"""
train_tinystories.py

End-to-End PyTorch Training and Quantization Pipeline for TinyStories GPT Decoder.
Hardware architecture:
  - VOCAB_SIZE = 512
  - SEQ_LEN = 32
  - D_MODEL = 64
  - NUM_HEADS = 4 (d_k = 16, d_v = 16)
  - D_FF = 256
  - NUM_LAYERS = 2
  - P = 16
  - Causal masking & KV-cache ready
"""

import os
import sys
import re
import math
import json
import argparse
from collections import Counter

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    torch = None
    class _DummyNN:
        Module = object
    nn = _DummyNN()
    optim = None
    Dataset = object
    DataLoader = None

# ─── Special Tokens ──────────────────────────────────────────────────────────
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

SPECIAL_TOKENS = {
    "<pad>": PAD_ID,
    "<unk>": UNK_ID,
    "<bos>": BOS_ID,
    "<eos>": EOS_ID,
}


# ─── Tokenizer & Vocabulary ──────────────────────────────────────────────────
class TinyStoriesTokenizer:
    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.word2id = dict(SPECIAL_TOKENS)
        self.id2word = {v: k for k, v in SPECIAL_TOKENS.items()}

    def tokenize_text(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def build_vocab(self, text):
        tokens = self.tokenize_text(text)
        counts = Counter(tokens)
        available_slots = self.vocab_size - len(SPECIAL_TOKENS)
        most_common = counts.most_common(available_slots)

        next_id = len(SPECIAL_TOKENS)
        for word, _ in most_common:
            self.word2id[word] = next_id
            self.id2word[next_id] = word
            next_id += 1

        print(f"Built vocabulary of {len(self.word2id)} words.")

    def encode(self, text):
        tokens = self.tokenize_text(text)
        return [self.word2id.get(t, UNK_ID) for t in tokens]

    def decode(self, token_ids):
        words = []
        for tid in token_ids:
            if tid == PAD_ID or tid == EOS_ID:
                break
            w = self.id2word.get(tid, "<unk>")
            words.append(w)
        # Detokenize nicely
        text = ""
        for w in words:
            if w in [".", ",", "!", "?", ";", ":", "'"]:
                text += w
            else:
                text += (" " if text and not text.endswith('"') else "") + w
        return text.strip()

    def save(self, filepath):
        with open(filepath, "w") as f:
            json.dump({
                "word2id": self.word2id,
                "id2word": {str(k): v for k, v in self.id2word.items()}
            }, f, indent=2)

    def load(self, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
            self.word2id = data["word2id"]
            self.id2word = {int(k): v for k, v in data["id2word"].items()}


# ─── PyTorch Dataset ─────────────────────────────────────────────────────────
class StoryDataset(Dataset):
    def __init__(self, token_ids, seq_len=32):
        self.seq_len = seq_len
        self.data = []
        step = seq_len // 2
        for i in range(0, len(token_ids) - seq_len - 1, step):
            self.data.append(token_ids[i:i + seq_len + 1])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


# ─── PyTorch TinyStories GPT Architecture ────────────────────────────────────
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=64, num_heads=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_heads = nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)])
        self.k_heads = nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)])
        self.v_heads = nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)])
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        head_outs = []
        for h in range(self.num_heads):
            q = self.q_heads[h](x)  # (B, T, d_k)
            k = self.k_heads[h](x)
            v = self.v_heads[h](x)

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out_h = torch.matmul(attn, v)
            head_outs.append(out_h)

        concat_o = torch.cat(head_outs, dim=-1)
        return self.wo(concat_o)


class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model=64, num_heads=4, d_ff=256):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, num_heads)
        self.ln1 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        att_x = self.attn(x)
        x_mid = self.ln1(x + att_x)
        ffn_x = self.fc2(self.relu(self.fc1(x_mid)))
        return self.ln2(x_mid + ffn_x)


class TinyStoriesGPT(nn.Module):
    def __init__(self, vocab_size=512, seq_len=32, d_model=64, num_heads=4, d_ff=256, num_layers=2):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        self.embed_ln = nn.LayerNorm(d_model)

        self.layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        x = self.token_embed(input_ids) + self.pos_embed(pos)
        x = self.embed_ln(x)

        for layer in self.layers:
            x = layer(x)

        logits = self.lm_head(x)
        return logits


# ─── Bit-Exact Integer RTL Math Helpers ──────────────────────────────────────
def clamp8(val):
    return max(-128, min(127, int(val)))


def post_proc(val_int32, mult=1, shift=0):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)


def exp_lut(diff_mag, scale=127.0, step=0.125):
    return int(round(scale * math.exp(-float(diff_mag) * step)))


def causal_softmax_row(scores, cur_row, div_scale_bits=15, step=0.125):
    valid_scores = [scores[i] for i in range(cur_row + 1)]
    s_max = max(valid_scores)
    exp_vals = [exp_lut(min(int(s_max - s), 255), step=step) for s in valid_scores]
    exp_sum = sum(exp_vals)

    out = []
    for i in range(len(scores)):
        if i <= cur_row:
            e = exp_vals[i]
            quot = (e << div_scale_bits) // exp_sum if exp_sum > 0 else 0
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


def compute_decoder_layer_golden(
    X, Wq_heads, Wk_heads, Wv_heads, Wo,
    gamma1, beta1,
    W1, b1, W2, b2,
    gamma2, beta2,
    proj_mult=1, proj_shift=5, scale_shift=4, wo_mult=1, wo_shift=5,
    ln1_mult=1, ln1_shift=8,
    fc1_mult=1, fc1_shift=5, fc2_mult=1, fc2_shift=5,
    ln2_mult=1, ln2_shift=8
):
    T = len(X)
    DM = len(X[0])
    H = len(Wq_heads)

    heads_O = []
    for h in range(H):
        Qh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq_heads[h])]
        Kh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk_heads[h])]
        Vh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv_heads[h])]

        KT_h = transpose_2d(Kh)
        S_raw = matmul_int32(Qh, KT_h)
        Sh = [[v >> scale_shift for v in row] for row in S_raw]

        Ah = [causal_softmax_row(Sh[r], r) for r in range(T)]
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

    H_lin = matmul_int32(X_mid, W1)
    H_relu = [[max(0, post_proc(H_lin[r][c] + b1[c], fc1_mult, fc1_shift)) for c in range(len(b1))] for r in range(T)]

    FFN_lin = matmul_int32(H_relu, W2)
    FFN_X = [[post_proc(FFN_lin[r][c] + b2[c], fc2_mult, fc2_shift) for c in range(DM)] for r in range(T)]

    Res2 = [[clamp8(X_mid[r][c] + FFN_X[r][c]) for c in range(DM)] for r in range(T)]
    Y = [layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2]
    return Y


# ─── Weight Packing Formatters for RTL BRAMs ─────────────────────────────────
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
    K = len(matrix)
    N = len(matrix[0])
    cols_padded = ((N + P - 1) // P) * P
    with open(path, "w") as f:
        for k in range(K):
            for g in range(cols_padded // P):
                chunk = [matrix[k][g * P + l] if (g * P + l) < N else 0 for l in range(P)]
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


# ─── Quantization Function ───────────────────────────────────────────────────
def quantize_weights(model, P=16):
    """Extracts and quantizes PyTorch float weights to signed INT8 and INT32 biases with matched fixed-point scales."""
    with torch.no_grad():
        S_x = 16.0  # Activation scale (dynamic range target [-48, 48])
        S_w = 32.0  # Weight scale (cancels with shift 5: 16 * 32 >> 5 = 16)

        # Token Embeddings: [-127, 127]
        te = model.token_embed.weight.detach().cpu()
        token_embed = torch.clamp(torch.round(te * S_x), -127, 127).to(torch.int8).numpy().tolist()

        # Position Embeddings: [-127, 127]
        pe = model.pos_embed.weight.detach().cpu()
        pos_embed = torch.clamp(torch.round(pe * S_x), -127, 127).to(torch.int8).numpy().tolist()

        # LayerNorm weights: learned Q3.4 gamma (1.0 = 16.0) and Q20.12 beta (1.0 = 4096.0)
        embed_ln_gamma = torch.clamp(torch.round(model.embed_ln.weight.detach().cpu() * 16.0), -128, 127).to(torch.int8).numpy().tolist()
        embed_ln_beta  = torch.clamp(torch.round(model.embed_ln.bias.detach().cpu() * 4096.0), -2147483648, 2147483647).to(torch.int32).numpy().tolist()
        ln1_gamma_layers = []
        ln1_beta_layers  = []
        ln2_gamma_layers = []
        ln2_beta_layers  = []

        Wq_layers = []
        Wk_layers = []
        Wv_layers = []
        Wo_layers = []
        W1_layers = []
        b1_layers = []
        W2_layers = []
        b2_layers = []

        for layer in model.layers:
            ln1_gamma_layers.append(torch.clamp(torch.round(layer.ln1.weight.detach().cpu() * 16.0), -128, 127).to(torch.int8).numpy().tolist())
            ln1_beta_layers.append(torch.clamp(torch.round(layer.ln1.bias.detach().cpu() * 4096.0), -2147483648, 2147483647).to(torch.int32).numpy().tolist())
            ln2_gamma_layers.append(torch.clamp(torch.round(layer.ln2.weight.detach().cpu() * 16.0), -128, 127).to(torch.int8).numpy().tolist())
            ln2_beta_layers.append(torch.clamp(torch.round(layer.ln2.bias.detach().cpu() * 4096.0), -2147483648, 2147483647).to(torch.int32).numpy().tolist())

            # MHSA
            wq_heads = []
            wk_heads = []
            wv_heads = []
            for h in range(4):
                wq_w = layer.attn.q_heads[h].weight.detach().cpu().T  # (64, 16)
                wk_w = layer.attn.k_heads[h].weight.detach().cpu().T
                wv_w = layer.attn.v_heads[h].weight.detach().cpu().T

                wq_heads.append(torch.clamp(torch.round(wq_w * S_w), -127, 127).to(torch.int8).numpy().tolist())
                wk_heads.append(torch.clamp(torch.round(wk_w * S_w), -127, 127).to(torch.int8).numpy().tolist())
                wv_heads.append(torch.clamp(torch.round(wv_w * S_w), -127, 127).to(torch.int8).numpy().tolist())

            wo_w = layer.attn.wo.weight.detach().cpu().T  # (64, 64)
            wo = torch.clamp(torch.round(wo_w * S_w), -127, 127).to(torch.int8).numpy().tolist()

            Wq_layers.append(wq_heads)
            Wk_layers.append(wk_heads)
            Wv_layers.append(wv_heads)
            Wo_layers.append(wo)

            # FFN
            w1_w = layer.fc1.weight.detach().cpu().T  # (64, 256)
            b1_w = layer.fc1.bias.detach().cpu()
            w1 = torch.clamp(torch.round(w1_w * S_w), -127, 127).to(torch.int8).numpy().tolist()
            b1 = torch.clamp(torch.round(b1_w * S_x * S_w), -2147483648, 2147483647).to(torch.int32).numpy().tolist()

            w2_w = layer.fc2.weight.detach().cpu().T  # (256, 64)
            b2_w = layer.fc2.bias.detach().cpu()
            w2 = torch.clamp(torch.round(w2_w * S_w), -127, 127).to(torch.int8).numpy().tolist()
            b2 = torch.clamp(torch.round(b2_w * S_x * S_w), -2147483648, 2147483647).to(torch.int32).numpy().tolist()

            W1_layers.append(w1)
            b1_layers.append(b1)
            W2_layers.append(w2)
            b2_layers.append(b2)

        # LM Head
        w_lm_w = model.lm_head.weight.detach().cpu().T  # (64, 512)
        b_lm_w = model.lm_head.bias.detach().cpu()
        W_lm = torch.clamp(torch.round(w_lm_w * S_w), -127, 127).to(torch.int8).numpy().tolist()
        b_lm = torch.clamp(torch.round(b_lm_w * S_x * S_w), -2147483648, 2147483647).to(torch.int32).numpy().tolist()
        # Suppress special tokens from being generated by LM head
        b_lm[PAD_ID] = -200000
        b_lm[UNK_ID] = -200000
        b_lm[BOS_ID] = -200000

    return {
        "token_embed": token_embed,
        "pos_embed": pos_embed,
        "embed_ln_gamma": embed_ln_gamma,
        "embed_ln_beta": embed_ln_beta,
        "ln1_gamma_layers": ln1_gamma_layers,
        "ln1_beta_layers": ln1_beta_layers,
        "ln2_gamma_layers": ln2_gamma_layers,
        "ln2_beta_layers": ln2_beta_layers,
        "Wq_layers": Wq_layers,
        "Wk_layers": Wk_layers,
        "Wv_layers": Wv_layers,
        "Wo_layers": Wo_layers,
        "W1_layers": W1_layers,
        "b1_layers": b1_layers,
        "W2_layers": W2_layers,
        "b2_layers": b2_layers,
        "W_lm": W_lm,
        "b_lm": b_lm
    }


def export_weights_to_mem(quant_data, outdir, P=16):
    os.makedirs(outdir, exist_ok=True)
    write_packed_row_hex(os.path.join(outdir, "token_embed.mem"), quant_data["token_embed"], P)
    write_packed_row_hex(os.path.join(outdir, "pos_embed.mem"), quant_data["pos_embed"], P)

    embed_ln_gamma = quant_data.get("embed_ln_gamma", quant_data.get("gamma", [16] * 64))
    embed_ln_beta  = quant_data.get("embed_ln_beta", quant_data.get("beta", [0] * 64))
    ln1_gamma_layers = quant_data.get("ln1_gamma_layers", [embed_ln_gamma, embed_ln_gamma])
    ln1_beta_layers  = quant_data.get("ln1_beta_layers", [embed_ln_beta, embed_ln_beta])
    ln2_gamma_layers = quant_data.get("ln2_gamma_layers", [embed_ln_gamma, embed_ln_gamma])
    ln2_beta_layers  = quant_data.get("ln2_beta_layers", [embed_ln_beta, embed_ln_beta])

    with open(os.path.join(outdir, "top_embed_ln_gamma.mem"), "w") as f:
        for val in embed_ln_gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(outdir, "top_embed_ln_beta.mem"), "w") as f:
        for val in embed_ln_beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    Wq_layers = quant_data["Wq_layers"]
    Wk_layers = quant_data["Wk_layers"]
    Wv_layers = quant_data["Wv_layers"]
    Wo_layers = quant_data["Wo_layers"]

    write_packed_slices(os.path.join(outdir, "top_wq.mem"), [m for l_heads in Wq_layers for m in l_heads], P)
    write_packed_slices(os.path.join(outdir, "top_wk.mem"), [m for l_heads in Wk_layers for m in l_heads], P)
    write_packed_slices(os.path.join(outdir, "top_wv.mem"), [m for l_heads in Wv_layers for m in l_heads], P)
    write_packed_slices(os.path.join(outdir, "top_wo.mem"), Wo_layers, P)

    with open(os.path.join(outdir, "top_ln1_gamma.mem"), "w") as f:
        for l_g in ln1_gamma_layers:
            for val in l_g: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(outdir, "top_ln1_beta.mem"), "w") as f:
        for l_b in ln1_beta_layers:
            for val in l_b: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    write_packed_slices(os.path.join(outdir, "top_w1.mem"), quant_data["W1_layers"], P)
    write_packed_bias_slices(os.path.join(outdir, "top_b1.mem"), quant_data["b1_layers"], P)
    write_packed_slices(os.path.join(outdir, "top_w2.mem"), quant_data["W2_layers"], P)
    write_packed_bias_slices(os.path.join(outdir, "top_b2.mem"), quant_data["b2_layers"], P)

    with open(os.path.join(outdir, "top_ln2_gamma.mem"), "w") as f:
        for l_g in ln2_gamma_layers:
            for val in l_g: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(outdir, "top_ln2_beta.mem"), "w") as f:
        for l_b in ln2_beta_layers:
            for val in l_b: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    write_packed_slices(os.path.join(outdir, "w_lm.mem"), [quant_data["W_lm"]], P)
    with open(os.path.join(outdir, "b_lm.mem"), "w") as f:
        for val in quant_data["b_lm"]:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    print(f"Exported all quantized weights and biases to '{outdir}'.")


def run_bit_exact_simulation(quant_data, prompt_tokens, max_gen_len, outdir):
    """Runs integer autoregressive generation matching RTL hardware bit-exact."""
    T = 32
    DM = 64
    V = 512
    token_embed = quant_data["token_embed"]
    pos_embed = quant_data["pos_embed"]
    embed_ln_gamma = quant_data.get("embed_ln_gamma", quant_data.get("gamma", [16] * 64))
    embed_ln_beta  = quant_data.get("embed_ln_beta", quant_data.get("beta", [0] * 64))
    ln1_gamma_layers = quant_data.get("ln1_gamma_layers", [embed_ln_gamma, embed_ln_gamma])
    ln1_beta_layers  = quant_data.get("ln1_beta_layers", [embed_ln_beta, embed_ln_beta])
    ln2_gamma_layers = quant_data.get("ln2_gamma_layers", [embed_ln_gamma, embed_ln_gamma])
    ln2_beta_layers  = quant_data.get("ln2_beta_layers", [embed_ln_beta, embed_ln_beta])
    Wq_layers = quant_data["Wq_layers"]
    Wk_layers = quant_data["Wk_layers"]
    Wv_layers = quant_data["Wv_layers"]
    Wo_layers = quant_data["Wo_layers"]
    W1_layers = quant_data["W1_layers"]
    b1_layers = quant_data["b1_layers"]
    W2_layers = quant_data["W2_layers"]
    b2_layers = quant_data["b2_layers"]
    W_lm = quant_data["W_lm"]
    b_lm = quant_data["b_lm"]

    generated_tokens = list(prompt_tokens)
    all_logits = []

    for step in range(len(prompt_tokens) - 1, max_gen_len - 1):
        cur_len = len(generated_tokens)
        seq = [generated_tokens[i] if i < cur_len else 0 for i in range(T)]

        # 1. Embedding Layer
        buf_a = []
        for i in range(T):
            tid = seq[i]
            summed = [clamp8(token_embed[tid][c] + pos_embed[i][c]) for c in range(DM)]
            buf_a.append(layernorm_row(summed, embed_ln_gamma, embed_ln_beta, epsilon=1, mult=1, shift=8))

        # 2. Layer 0
        buf_b = compute_decoder_layer_golden(
            buf_a, Wq_layers[0], Wk_layers[0], Wv_layers[0], Wo_layers[0],
            ln1_gamma_layers[0], ln1_beta_layers[0], W1_layers[0], b1_layers[0], W2_layers[0], b2_layers[0], ln2_gamma_layers[0], ln2_beta_layers[0],
            proj_shift=5, scale_shift=7, wo_shift=5, ln1_shift=8, fc1_shift=5, fc2_shift=5, ln2_shift=8
        )

        # 3. Layer 1
        layer1_out = compute_decoder_layer_golden(
            buf_b, Wq_layers[1], Wk_layers[1], Wv_layers[1], Wo_layers[1],
            ln1_gamma_layers[1], ln1_beta_layers[1], W1_layers[1], b1_layers[1], W2_layers[1], b2_layers[1], ln2_gamma_layers[1], ln2_beta_layers[1],
            proj_shift=5, scale_shift=7, wo_shift=5, ln1_shift=8, fc1_shift=5, fc2_shift=5, ln2_shift=8
        )

        # 4. LM Head
        token_vec = layer1_out[step]
        logits = [sum(token_vec[c] * W_lm[c][v] for c in range(DM)) + b_lm[v] for v in range(V)]

        best_token = 0
        best_logit = logits[0]
        for v in range(1, V):
            if logits[v] > best_logit:
                best_logit = logits[v]
                best_token = v

        generated_tokens.append(best_token)
        all_logits.extend(logits)

    # Save prompt_tokens.mem, expected_tokens.mem and the logits behind each generated token
    with open(os.path.join(outdir, "prompt_tokens.mem"), "w") as f:
        for val in prompt_tokens: f.write(f"{val:04x}\n")
        for _ in range(T - len(prompt_tokens)): f.write("0000\n")

    with open(os.path.join(outdir, "expected_tokens.mem"), "w") as f:
        for val in generated_tokens: f.write(f"{val:04x}\n")
        for _ in range(T - len(generated_tokens)): f.write("0000\n")

    with open(os.path.join(outdir, "expected_logits.mem"), "w") as f:
        for val in all_logits: f.write(f"{val & 0xffffffff:08x}\n")

    return generated_tokens


# ─── Main Pipeline ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train TinyStories GPT Model and Export RTL Weights")
    parser.add_argument("--data-file", default="data/tinystories/TinyStories-subset.txt", help="Path to text dataset")
    parser.add_argument("--vocab-file", default="data/tinystories/vocab.json", help="Path to save vocab")
    parser.add_argument("--outdir", default="mem/gpt", help="Output directory for .mem files")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--max-steps", type=int, default=2500, help="Max training batches (0 for full epochs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="cpu gives repeatable weights")
    parser.add_argument("--prompt", default="once upon a time there was", help="Inference prompt")
    parser.add_argument("--gen-tokens", type=int, default=5, help="Tokens to generate")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device(args.device)
    print(f"==> Using device: {device}")

    # 1. Load Text and Build Tokenizer
    print(f"==> Loading dataset from {args.data_file}...")
    with open(args.data_file, "r", encoding="utf-8") as f:
        raw_text = f.read()

    tokenizer = TinyStoriesTokenizer(vocab_size=512)
    tokenizer.build_vocab(raw_text)
    tokenizer.save(args.vocab_file)

    # 2. Prepare Dataset
    print("==> Tokenizing dataset...")
    full_tokens = tokenizer.encode(raw_text)
    print(f"==> Total tokens: {len(full_tokens):,}")
    dataset = StoryDataset(full_tokens, seq_len=32)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # 3. Initialize Model
    torch.manual_seed(args.seed)
    print("==> Initializing TinyStories GPT (2-Layer, 4-Head, D=64, D_FF=256)...")
    model = TinyStoriesGPT(
        vocab_size=512, seq_len=32, d_model=64, num_heads=4, d_ff=256, num_layers=2
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"==> Total trainable parameters: {total_params:,}")

    # 4. Training Loop
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_planned_steps = min(len(dataloader) * args.epochs, args.max_steps) if args.max_steps > 0 else (len(dataloader) * args.epochs)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_planned_steps, eta_min=1e-5)

    print(f"\n==> Starting PyTorch Training for {args.epochs} epochs ({total_planned_steps} max steps)...")
    step_count = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0

        for x_b, y_b in dataloader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            logits = model(x_b)  # (B, T, V)
            loss = criterion(logits.view(-1, 512), y_b.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            batches += 1
            step_count += 1

            if batches % 100 == 0 or batches == len(dataloader):
                cur_loss = total_loss / batches
                cur_perp = math.exp(min(cur_loss, 20.0))
                cur_lr = scheduler.get_last_lr()[0]
                print(f"    [Epoch {epoch}/{args.epochs} | Step {step_count}/{total_planned_steps}] Loss: {cur_loss:.4f} | PPL: {cur_perp:.2f} | LR: {cur_lr:.2e}")

            if args.max_steps > 0 and step_count >= args.max_steps:
                break

        avg_loss = total_loss / max(1, batches)
        perplexity = math.exp(min(avg_loss, 20.0))
        print(f"  >>> Epoch {epoch}/{args.epochs} Complete: Avg Loss = {avg_loss:.4f}, Perplexity = {perplexity:.2f} ({batches} batches) <<<\n")
        if args.max_steps > 0 and step_count >= args.max_steps:
            print(f"  Reached max training steps ({args.max_steps}). Finishing training.")
            break

    # 5. Quantize and Export Weights to RTL format
    print("\n==> Quantizing trained model weights to Hardware INT8 / INT32...")
    quant_data = quantize_weights(model, P=16)
    export_weights_to_mem(quant_data, args.outdir, P=16)
    torch.save(model.state_dict(), os.path.join(args.outdir, "tinystories_fp32.pt"))
    torch.save(quant_data, os.path.join(args.outdir, "tinystories_int8.pt"))

    # 6. Run Golden Autoregressive Generation
    prompt_ids = tokenizer.encode(args.prompt)
    if len(prompt_ids) > 6:
        prompt_ids = prompt_ids[:6]
    elif len(prompt_ids) < 6:
        # pad to 6
        prompt_ids = (prompt_ids + [tokenizer.word2id.get("there", 10), tokenizer.word2id.get("was", 11)])[:6]

    max_gen_len = len(prompt_ids) + args.gen_tokens
    print(f"\n==> Running Golden Autoregressive Generation:")
    print(f"    Input Prompt:    '{args.prompt}'")
    print(f"    Prompt Tokens:   {prompt_ids} -> '{tokenizer.decode(prompt_ids)}'")

    golden_tokens = run_bit_exact_simulation(quant_data, prompt_ids, max_gen_len, args.outdir)
    generated_new = golden_tokens[len(prompt_ids):]
    print(f"    Generated Tokens: {generated_new}")
    print(f"    Full Decoded Output: '{tokenizer.decode(golden_tokens)}'")

    print("\n==> Training and export complete! Ready to simulate on hardware.\n")


if __name__ == "__main__":
    main()
