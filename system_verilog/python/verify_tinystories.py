#!/usr/bin/env python3
"""
verify_tinystories.py

Inference and golden reference generator for TinyStories GPT Decoder.
Given an input prompt string:
  1. Tokenizes the prompt using vocab.json.
  2. Runs bit-exact integer forward emulation of the hardware architecture.
  3. Writes prompt_tokens.mem, expected_tokens.mem and expected_logits.mem to mem/gpt/.
  4. Decodes and displays the predicted English continuation.
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "weight_gen"))
from train_tinystories import (
    TinyStoriesTokenizer,
    quantize_weights,
    export_weights_to_mem,
    run_bit_exact_simulation,
    PAD_ID, UNK_ID, BOS_ID
)


def load_packed_matrix(path, rows, cols, P=16):
    """Loads group-packed hex file into a 2D integer matrix (rows, cols)."""
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    cols_padded = ((cols + P - 1) // P) * P
    num_groups = cols_padded // P

    matrix = [[0] * cols for _ in range(rows)]
    line_idx = 0
    for g in range(num_groups):
        for r in range(rows):
            hex_str = lines[line_idx]
            line_idx += 1
            # 16 bytes reversed
            chunk_bytes = [int(hex_str[i:i+2], 16) for i in range(0, len(hex_str), 2)]
            chunk_bytes = list(reversed(chunk_bytes))
            for l in range(P):
                col_idx = g * P + l
                if col_idx < cols:
                    val = chunk_bytes[l]
                    if val >= 128:
                        val -= 256
                    matrix[r][col_idx] = val
    return matrix


def load_packed_row_matrix(path, rows, cols, P=16):
    """Loads row-packed hex file (embeddings) into a 2D matrix (rows, cols)."""
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    cols_padded = ((cols + P - 1) // P) * P
    num_groups = cols_padded // P

    matrix = [[0] * cols for _ in range(rows)]
    line_idx = 0
    for r in range(rows):
        for g in range(num_groups):
            hex_str = lines[line_idx]
            line_idx += 1
            chunk_bytes = [int(hex_str[i:i+2], 16) for i in range(0, len(hex_str), 2)]
            chunk_bytes = list(reversed(chunk_bytes))
            for l in range(P):
                col_idx = g * P + l
                if col_idx < cols:
                    val = chunk_bytes[l]
                    if val >= 128:
                        val -= 256
                    matrix[r][col_idx] = val
    return matrix


def load_packed_biases(path, total_len, P=16):
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    padded_len = ((total_len + P - 1) // P) * P
    num_groups = padded_len // P

    vec = [0] * total_len
    line_idx = 0
    for g in range(num_groups):
        hex_str = lines[line_idx]
        line_idx += 1
        # 16 x 32-bit values (8 hex chars each, reversed)
        words = [int(hex_str[i:i+8], 16) for i in range(0, len(hex_str), 8)]
        words = list(reversed(words))
        for l in range(P):
            idx = g * P + l
            if idx < total_len:
                val = words[l]
                if val >= 0x80000000:
                    val -= 0x100000000
                vec[idx] = val
    return vec


def load_int8_vec(path):
    with open(path, "r") as f:
        vals = [int(l.strip(), 16) for l in f if l.strip()]
    return [(v - 256 if v >= 128 else v) for v in vals]


def load_int32_vec(path):
    with open(path, "r") as f:
        vals = [int(l.strip(), 16) for l in f if l.strip()]
    return [(v - 0x100000000 if v >= 0x80000000 else v) for v in vals]


def load_quant_data_from_mem(mem_dir, P=16):
    """Loads all .mem files from mem_dir into a quant_data dictionary."""
    token_embed = load_packed_row_matrix(os.path.join(mem_dir, "token_embed.mem"), 512, 64, P)
    pos_embed   = load_packed_row_matrix(os.path.join(mem_dir, "pos_embed.mem"), 32, 64, P)

    embed_ln_gamma = load_int8_vec(os.path.join(mem_dir, "top_embed_ln_gamma.mem"))
    embed_ln_beta  = load_int32_vec(os.path.join(mem_dir, "top_embed_ln_beta.mem"))
    ln1_g_all      = load_int8_vec(os.path.join(mem_dir, "top_ln1_gamma.mem"))
    ln1_b_all      = load_int32_vec(os.path.join(mem_dir, "top_ln1_beta.mem"))
    ln2_g_all      = load_int8_vec(os.path.join(mem_dir, "top_ln2_gamma.mem"))
    ln2_b_all      = load_int32_vec(os.path.join(mem_dir, "top_ln2_beta.mem"))

    ln1_gamma_layers = [ln1_g_all[0:64], ln1_g_all[64:128]]
    ln1_beta_layers  = [ln1_b_all[0:64], ln1_b_all[64:128]]
    ln2_gamma_layers = [ln2_g_all[0:64], ln2_g_all[64:128]]
    ln2_beta_layers  = [ln2_b_all[0:64], ln2_b_all[64:128]]

    # Wq, Wk, Wv: 2 layers x 4 heads x (64 x 16)
    with open(os.path.join(mem_dir, "top_wq.mem"), "r") as f:
        wq_lines = [l.strip() for l in f if l.strip()]
    with open(os.path.join(mem_dir, "top_wk.mem"), "r") as f:
        wk_lines = [l.strip() for l in f if l.strip()]
    with open(os.path.join(mem_dir, "top_wv.mem"), "r") as f:
        wv_lines = [l.strip() for l in f if l.strip()]

    lines_per_head = 64  # (16 cols padded / 16) * 64 = 64
    Wq_layers = []
    Wk_layers = []
    Wv_layers = []
    for l in range(2):
        wq_h, wk_h, wv_h = [], [], []
        for h in range(4):
            idx = (l * 4 + h) * lines_per_head
            tmp_wq = os.path.join(mem_dir, "_tmp_wq.mem")
            with open(tmp_wq, "w") as tf:
                for line in wq_lines[idx:idx + lines_per_head]: tf.write(line + "\n")
            wq_h.append(load_packed_matrix(tmp_wq, 64, 16, P))

            with open(tmp_wq, "w") as tf:
                for line in wk_lines[idx:idx + lines_per_head]: tf.write(line + "\n")
            wk_h.append(load_packed_matrix(tmp_wq, 64, 16, P))

            with open(tmp_wq, "w") as tf:
                for line in wv_lines[idx:idx + lines_per_head]: tf.write(line + "\n")
            wv_h.append(load_packed_matrix(tmp_wq, 64, 16, P))

            if os.path.exists(tmp_wq): os.remove(tmp_wq)
        Wq_layers.append(wq_h)
        Wk_layers.append(wk_h)
        Wv_layers.append(wv_h)

    # Wo: 2 layers x (64 x 64)
    with open(os.path.join(mem_dir, "top_wo.mem"), "r") as f:
        wo_lines = [l.strip() for l in f if l.strip()]
    lines_per_wo = 4 * 64  # 256
    Wo_layers = []
    for l in range(2):
        idx = l * lines_per_wo
        tmp = os.path.join(mem_dir, "_tmp_wo.mem")
        with open(tmp, "w") as tf:
            for line in wo_lines[idx:idx + lines_per_wo]: tf.write(line + "\n")
        Wo_layers.append(load_packed_matrix(tmp, 64, 64, P))
        if os.path.exists(tmp): os.remove(tmp)

    # W1, b1: 2 layers x (64 x 256)
    with open(os.path.join(mem_dir, "top_w1.mem"), "r") as f:
        w1_lines = [l.strip() for l in f if l.strip()]
    lines_per_w1 = 16 * 64
    W1_layers = []
    for l in range(2):
        idx = l * lines_per_w1
        tmp = os.path.join(mem_dir, "_tmp_w1.mem")
        with open(tmp, "w") as tf:
            for line in w1_lines[idx:idx + lines_per_w1]: tf.write(line + "\n")
        W1_layers.append(load_packed_matrix(tmp, 64, 256, P))
        if os.path.exists(tmp): os.remove(tmp)

    with open(os.path.join(mem_dir, "top_b1.mem"), "r") as f:
        b1_lines = [l.strip() for l in f if l.strip()]
    lines_per_b1 = 16
    b1_layers = []
    for l in range(2):
        idx = l * lines_per_b1
        tmp = os.path.join(mem_dir, "_tmp_b1.mem")
        with open(tmp, "w") as tf:
            for line in b1_lines[idx:idx + lines_per_b1]: tf.write(line + "\n")
        b1_layers.append(load_packed_biases(tmp, 256, P))
        if os.path.exists(tmp): os.remove(tmp)

    # W2, b2: 2 layers x (256 x 64)
    with open(os.path.join(mem_dir, "top_w2.mem"), "r") as f:
        w2_lines = [l.strip() for l in f if l.strip()]
    lines_per_w2 = 4 * 256
    W2_layers = []
    for l in range(2):
        idx = l * lines_per_w2
        tmp = os.path.join(mem_dir, "_tmp_w2.mem")
        with open(tmp, "w") as tf:
            for line in w2_lines[idx:idx + lines_per_w2]: tf.write(line + "\n")
        W2_layers.append(load_packed_matrix(tmp, 256, 64, P))
        if os.path.exists(tmp): os.remove(tmp)

    with open(os.path.join(mem_dir, "top_b2.mem"), "r") as f:
        b2_lines = [l.strip() for l in f if l.strip()]
    lines_per_b2 = 4
    b2_layers = []
    for l in range(2):
        idx = l * lines_per_b2
        tmp = os.path.join(mem_dir, "_tmp_b2.mem")
        with open(tmp, "w") as tf:
            for line in b2_lines[idx:idx + lines_per_b2]: tf.write(line + "\n")
        b2_layers.append(load_packed_biases(tmp, 64, P))
        if os.path.exists(tmp): os.remove(tmp)

    # LM Head: W_lm (64 x 512), b_lm (512)
    W_lm = load_packed_matrix(os.path.join(mem_dir, "w_lm.mem"), 64, 512, P)
    with open(os.path.join(mem_dir, "b_lm.mem"), "r") as f:
        b_lm_raw = [int(l.strip(), 16) for l in f if l.strip()]
    b_lm = [(v if v < 0x80000000 else v - 0x100000000) for v in b_lm_raw]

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


def main():
    parser = argparse.ArgumentParser(description="Prepare Inference Prompt & Compute Golden Reference Tokens")
    parser.add_argument("--prompt", default="once upon a time there was", help="Text prompt")
    parser.add_argument("--vocab-file", default="data/tinystories/vocab.json", help="Path to vocab.json")
    parser.add_argument("--mem-dir", default="mem/gpt", help="Directory with .mem files")
    parser.add_argument("--gen-tokens", type=int, default=5, help="Number of tokens to generate")
    args = parser.parse_args()

    tokenizer = TinyStoriesTokenizer(vocab_size=512)
    tokenizer.load(args.vocab_file)

    prompt_ids = tokenizer.encode(args.prompt)
    if len(prompt_ids) > 6:
        prompt_ids = prompt_ids[:6]
    elif len(prompt_ids) < 6:
        prompt_ids = (prompt_ids + [tokenizer.word2id.get("there", 10), tokenizer.word2id.get("was", 11)])[:6]

    max_gen_len = len(prompt_ids) + args.gen_tokens

    print("==================================================================")
    print("  TinyStories GPT Golden Inference Reference Generator")
    print("==================================================================")
    print(f"  Input Prompt:      \"{args.prompt}\"")
    print(f"  Prompt Token IDs:  {prompt_ids} -> \"{tokenizer.decode(prompt_ids)}\"")

    quant_data = load_quant_data_from_mem(args.mem_dir)
    golden_tokens = run_bit_exact_simulation(quant_data, prompt_ids, max_gen_len, args.mem_dir)

    gen_ids = golden_tokens[len(prompt_ids):]
    print(f"  Predicted Next IDs:{gen_ids}")
    print(f"  Complete Output:   \"{tokenizer.decode(golden_tokens)}\"")
    print(f"  Saved prompt to:   '{os.path.join(args.mem_dir, 'prompt_tokens.mem')}'")
    print(f"  Saved golden to:   '{os.path.join(args.mem_dir, 'expected_tokens.mem')}'")
    print("==================================================================\n")


if __name__ == "__main__":
    main()
