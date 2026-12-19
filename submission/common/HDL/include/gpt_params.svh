// ============================================================================
// gpt_params.svh
//
// Hardware-Aligned TinyStories GPT Decoder Architecture Parameters
// Autoregressive Transformer with Causal Masking & KV-Cache Support.
// ============================================================================

`ifndef GPT_PARAMS_SVH
`define GPT_PARAMS_SVH

// ─── 1. Global Model Topology & Architectural Dimensions ────────────────────
`define GPT_VOCAB_SIZE        512    // TinyStories vocabulary address space [0..511]
`define GPT_SEQ_LEN           32     // Maximum context sequence length
`define GPT_D_MODEL           64     // Hidden embedding dimension d (log2(d) = 6)
`define GPT_NUM_HEADS         4      // Number of attention heads
`define GPT_D_K               16     // Head dimension: d_model / num_heads = 64 / 4
`define GPT_D_V               16     // Value dimension: d_model / num_heads = 64 / 4
`define GPT_D_FF              256    // Feed-forward expansion: 4 * d_model
`define GPT_NUM_LAYERS        2      // Logical decoder layers (folded onto 1 physical core)
`define GPT_PROMPT_LEN        6      // Default prompt length (tokens 0..5)
`ifndef GPT_MAX_GEN                  // verify_tinystories.sh sets its own length
`define GPT_MAX_GEN           11     // Default max total tokens (6 prompt + 5 generated)
`endif

// ─── 2. Hardware SIMD & Memory Organization ─────────────────────────────────
`define GPT_P                 16     // SIMD lane parallelism width (16 parallel MACs)
`define GPT_VOCAB_AW          9      // clog2(GPT_VOCAB_SIZE) = 9 bits
`define GPT_TOTAL_ELEMENTS    2048   // SEQ_LEN * D_MODEL = 32 * 64
`define GPT_ADDR_WIDTH        16     // Internal activation buffer address width

// Group counts for row-packed memories (packed into P-wide chunks)
`define GPT_DM_GROUPS         ((`GPT_D_MODEL + `GPT_P - 1) / `GPT_P)   // 64 / 16 = 4
`define GPT_DFF_GROUPS        ((`GPT_D_FF    + `GPT_P - 1) / `GPT_P)   // 256 / 16 = 16
`define GPT_VOCAB_GROUPS      ((`GPT_VOCAB_SIZE + `GPT_P - 1) / `GPT_P)// 512 / 16 = 32

// ─── 3. Standard Special Token IDs ──────────────────────────────────────────
`define GPT_PAD_ID            0      // Padding token [PAD]
`define GPT_UNK_ID            1      // Unknown token [UNK]
`define GPT_BOS_ID            2      // Beginning-of-sequence [BOS]
`define GPT_EOS_ID            3      // End-of-sequence [EOS]

// ─── 4. Quantization, Fixed-Point Scaling & Arithmetic Shifts ────────────────
// Multi-Head Causal Self-Attention (MHSA):
`define GPT_PROJ_MULT         17'sd1 // Q, K, V projection multiplier
`define GPT_PROJ_SHIFT        6'd5   // Q, K, V projection arithmetic right shift (cancels S_w = 32)
`define GPT_SCALE_SHIFT       7      // (S_Q * S_K * sqrt(d_k)) / (1 / EXP_STEP_SIZE) = (16 * 16 * 4) / 8 = 128 -> shift >> 7
`define GPT_DIV_SCALE_BITS    15     // Softmax fixed-point reciprocal precision
`define GPT_SOFTMAX_MULT      17'sd127 // Softmax scaling multiplier
`define GPT_WO_MULT           17'sd1 // Output projection W_O multiplier
`define GPT_WO_SHIFT          6'd5   // Output projection W_O shift (cancels S_w = 32)

// LayerNorm (one instance, shared by the embedding, LN1 and LN2):
`define GPT_LN_MULT           17'sd1 // LayerNorm post_proc multiplier
`define GPT_LN_SHIFT          6'd8   // Cancels Q8.8 rsqrt, leaving Q3.4 gamma scale 16.0 (dynamic range [-48, 48])
`define GPT_LN_EPSILON        1      // Variance stabilization epsilon

// Feed-Forward Network (FFN):
`define GPT_FC1_MULT          17'sd1 // W1 linear projection multiplier
`define GPT_FC1_SHIFT         6'd5   // W1 linear projection shift (cancels S_w = 32)
`define GPT_FC2_MULT          17'sd1 // W2 linear projection multiplier
`define GPT_FC2_SHIFT         6'd5   // W2 linear projection shift (cancels S_w = 32)


// Final Language Model Head (LM_HEAD):
`define GPT_LM_HEAD_MULT      17'sd1 // LM Head projection multiplier
`define GPT_LM_HEAD_SHIFT     6'd0   // LM Head keeps full logits for argmax

// ─── 5. Default Hex Memory ROM Tables ───────────────────────────────────────
`define GPT_MEM_DIR                "05_GPT_TinyStories/HDL/mem/p16"
`define GPT_TOKEN_EMBED_FILE       "token_embed.mem"
`define GPT_POS_EMBED_FILE         "pos_embed.mem"
`define GPT_EMBED_LN_GAMMA_FILE    "top_embed_ln_gamma.mem"
`define GPT_EMBED_LN_BETA_FILE     "top_embed_ln_beta.mem"
`define GPT_WQ_FILE                "top_wq.mem"
`define GPT_WK_FILE                "top_wk.mem"
`define GPT_WV_FILE                "top_wv.mem"
`define GPT_WO_FILE                "top_wo.mem"
`define GPT_LN1_GAMMA_FILE         "top_ln1_gamma.mem"
`define GPT_LN1_BETA_FILE          "top_ln1_beta.mem"
`define GPT_W1_FILE                "top_w1.mem"
`define GPT_B1_FILE                "top_b1.mem"
`define GPT_W2_FILE                "top_w2.mem"
`define GPT_B2_FILE                "top_b2.mem"
`define GPT_LN2_GAMMA_FILE         "top_ln2_gamma.mem"
`define GPT_LN2_BETA_FILE          "top_ln2_beta.mem"
`define GPT_W_LM_FILE              "w_lm.mem"
`define GPT_B_LM_FILE              "b_lm.mem"
`define GPT_PROMPT_TOKENS_FILE     "prompt_tokens.mem"
`define GPT_EXPECTED_TOKENS_FILE   "expected_tokens.mem"
`define GPT_EXPECTED_LOGITS_FILE   "expected_logits.mem"

`endif // GPT_PARAMS_SVH
