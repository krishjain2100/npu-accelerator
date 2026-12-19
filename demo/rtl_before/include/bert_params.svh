// ============================================================================
// bert_params.svh
//
// Hardware-Aligned BERT Transformer Architecture Parameters for SST-2
// (Stanford Sentiment Treebank) Binary Sentiment Classification.
//
// Defines compile-time topology dimensions, hardware SIMD lane parameters,
// quantization/requantization scaling factors, and default memory ROM tables.
// ============================================================================

`ifndef BERT_PARAMS_SVH
`define BERT_PARAMS_SVH

// ─── 1. Global Model Topology & Architectural Dimensions ────────────────────
`define BERT_VOCAB_SIZE       2048   // 11-bit vocabulary address space [0..2047]
`define BERT_SEQ_LEN          32     // Sequence length (Index 0 is [CLS])
`define BERT_D_MODEL          64     // Hidden dimension d (log2(d) = 6)
`define BERT_NUM_HEADS        4      // Number of attention heads
`define BERT_D_K              16     // Head dimension: d_model / num_heads = 64 / 4
`define BERT_D_V              16     // Value dimension: d_model / num_heads = 64 / 4
`define BERT_D_FF             256    // Feed-forward expansion: 4 * d_model
`define BERT_NUM_LAYERS       2      // Logical encoder layers (folded onto 1 physical core)
`define BERT_NUM_CLASSES      2      // Binary classification: 0 = Negative, 1 = Positive

// ─── 2. Hardware SIMD & Memory Organization ─────────────────────────────────
`define BERT_P                16     // SIMD lane parallelism width (16 parallel MACs)
`define BERT_VOCAB_AW         11     // clog2(BERT_VOCAB_SIZE) = 11 bits
`define BERT_TOTAL_ELEMENTS   2048   // SEQ_LEN * D_MODEL = 32 * 64
`define BERT_ADDR_WIDTH       16     // Internal activation buffer address width

// Group counts for row-packed memories (packed into P-wide chunks)
`define BERT_DM_GROUPS        ((`BERT_D_MODEL + `BERT_P - 1) / `BERT_P)   // 64 / 16 = 4
`define BERT_DFF_GROUPS       ((`BERT_D_FF    + `BERT_P - 1) / `BERT_P)   // 256 / 16 = 16

// ─── 3. Standard BERT Special Token IDs ──────────────────────────────────────
`define BERT_PAD_ID           0      // Padding token [PAD]
`define BERT_UNK_ID           100    // Unknown / out-of-vocabulary token [UNK]
`define BERT_CLS_ID           101    // Classification anchor token [CLS]
`define BERT_SEP_ID           102    // Sentence separator token [SEP]

// ─── 4. Quantization, Fixed-Point Scaling & Arithmetic Shifts ────────────────
// Data precisions:
//   - Activations & Weights: signed INT8 [-128, 127]
//   - Biases & Accumulators: signed INT32 [-2147483648, 2147483647]

// Multi-Head Self-Attention (MHSA):
// Calibrated dyadic requantization M = (S_x * S_w) / S_y = S_w = MULT / 2^14
`define BERT_PROJ_MULT        17'sd35  // Q, K, V projection dyadic multiplier
`define BERT_PROJ_SHIFT       6'd14    // Q, K, V projection arithmetic right shift
`define BERT_SCALE_SHIFT      7        // (S_Q * S_K * sqrt(d_k)) / (1 / EXP_STEP_SIZE) = (16 * 16 * 4) / 8 = 128 -> shift >> 7
`define BERT_DIV_SCALE_BITS   15       // Softmax fixed-point reciprocal precision
`define BERT_SOFTMAX_MULT     17'sd127 // Softmax scaling multiplier
`define BERT_WO_MULT          17'sd35  // Output projection W_O dyadic multiplier
`define BERT_WO_SHIFT         6'd14    // Output projection W_O shift

// First LayerNorm & Residual 1:
`define BERT_LN1_MULT         17'sd1   // LayerNorm 1 post_proc multiplier
`define BERT_LN1_SHIFT        6'd8     // Cancels rsqrt Q8.8 scaling (2^8 = 256), leaving Q3.4 gamma scale 16.0
`define BERT_LN_EPSILON       1        // Variance stabilization epsilon

// Feed-Forward Network (FFN):
`define BERT_FC1_MULT         17'sd39  // W1 linear projection dyadic multiplier
`define BERT_FC1_SHIFT        6'd14    // W1 linear projection shift
`define BERT_FC2_MULT         17'sd35  // W2 linear projection dyadic multiplier
`define BERT_FC2_SHIFT        6'd14    // W2 linear projection shift

// Second LayerNorm & Residual 2:
`define BERT_LN2_MULT         17'sd1   // LayerNorm 2 post_proc multiplier
`define BERT_LN2_SHIFT        6'd8     // Cancels rsqrt Q8.8 scaling (2^8 = 256), leaving Q3.4 gamma scale 16.0

// ─── 5. Default Hex Memory ROM Tables ───────────────────────────────────────
`define BERT_MEM_DIR               "mem/bert"
`define BERT_TOKEN_EMBED_FILE      "token_embed.mem"
`define BERT_POS_EMBED_FILE        "pos_embed.mem"
`define BERT_EMBED_LN_GAMMA_FILE   "top_embed_ln_gamma.mem"
`define BERT_EMBED_LN_BETA_FILE    "top_embed_ln_beta.mem"
`define BERT_WQ_FILE               "top_wq.mem"
`define BERT_WK_FILE               "top_wk.mem"
`define BERT_WV_FILE               "top_wv.mem"
`define BERT_WO_FILE               "top_wo.mem"
`define BERT_LN1_GAMMA_FILE        "top_ln1_gamma.mem"
`define BERT_LN1_BETA_FILE         "top_ln1_beta.mem"
`define BERT_W1_FILE               "top_w1.mem"
`define BERT_B1_FILE               "top_b1.mem"
`define BERT_W2_FILE               "top_w2.mem"
`define BERT_B2_FILE               "top_b2.mem"
`define BERT_LN2_GAMMA_FILE        "top_ln2_gamma.mem"
`define BERT_LN2_BETA_FILE         "top_ln2_beta.mem"
`define BERT_W_CLS_FILE            "w_cls.mem"
`define BERT_B_CLS_FILE            "b_cls.mem"
`define BERT_INPUT_TOKENS_FILE     "input_tokens.mem"
`define BERT_EXPECTED_CLS_VEC_FILE "expected_cls_vec.mem"
`define BERT_EXPECTED_LOGITS_FILE  "expected_logits.mem"

`endif // BERT_PARAMS_SVH
