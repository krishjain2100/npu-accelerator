// ============================================================================
// attention_core.sv
//
// Scaled Dot-Product Attention Core for INT8 Transformer.
//
// Computes the complete attention pipeline:
//   1. Q = X · W_Q                    (PROJ_Q: int32 projection -> int8)
//   2. K = X · W_K                    (PROJ_K: int32 projection -> int8)
//   3. V = X · W_V                    (PROJ_V: int32 projection -> int8)
//   4. Kᵀ = transpose(K)              (TRANSP_K: row-packed K -> col-packed KT)
//   5. S = Q · Kᵀ                     (SCORES: raw attention logits)
//   6. A = softmax(S >> SCALE_SHIFT)  (SOFTMAX: max-sub, exp ROM, division)
//   7. O = A · V                      (ATTN_V: attention-value multiplication)
//
// Supports distinct per-head and per-layer weight slices via matmul_v2 b_base:
//   slot_idx = layer_id * NUM_HEADS + HEAD_IDX
//   b_base   = slot_idx * (DK_GROUPS * D_MODEL)
// ============================================================================
`timescale 1ns / 1ps

module attention_core #(
    parameter int SEQ_LEN         = 32,  // sequence length T
    parameter int D_MODEL         = 64,  // input embedding dim
    parameter int D_K             = 16,  // query/key projection dim
    parameter int D_V             = 16,  // value projection dim
    parameter int P               = 16,  // parallelism (power of 2)
    parameter int NUM_LAYERS      = 2,   // number of logical layers sharing ROM
    parameter int NUM_HEADS       = 4,   // total attention heads per layer
    parameter int HEAD_IDX        = 0,   // index of this head [0 .. NUM_HEADS-1]
    // Requantisation for Q, K, V projections (int32 -> int8)
    parameter logic signed [16:0] PROJ_MULT  = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT = 6'd0,
    // Score scaling: shift down by sqrt(D_K) (e.g. sqrt(16)=4 -> shift by 2)
    parameter int SCALE_SHIFT     = (D_K >= 64) ? 3 : ((D_K >= 16) ? 2 : 1),
    // Requantisation for context vector O = A · V (scales 1.0=127 back to INT8)
    parameter logic signed [16:0] ATTN_MULT  = 17'sd1,
    parameter logic        [5:0]  ATTN_SHIFT = 6'd7,
    // Weight ROM files
    parameter WQ_FILE             = "",
    parameter WK_FILE             = "",
    parameter WV_FILE             = ""
) (
    input  logic clk,
    input  logic reset,
    input  logic start,
    input  logic layer_id      = 1'b0,
    input  logic is_last_layer = 1'b0,
    input  logic kv_cache_en   = 1'b0,
    input  logic is_causal     = 1'b0,
    input  logic [15:0] cur_pos = 16'd0,

    // ── Input: write X (SEQ_LEN × D_MODEL, int8) before asserting start ──
    input  logic        x_we,
    input  logic [15:0] x_waddr,
    input  logic signed [7:0] x_wdata,

    // ── Output: context matrix O = A · V ─────────────────────────────────
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data_q,

    output logic busy,
    output logic done
);

// ─── Derived constants ────────────────────────────────────────────────────────
localparam int LP          = (P > 1) ? $clog2(P) : 1;
localparam int DK_GROUPS   = (D_K + P - 1) / P;
localparam int DV_GROUPS   = (D_V + P - 1) / P;
localparam int SEQ_GROUPS  = (SEQ_LEN + P - 1) / P;
localparam int SM_LANES    = SEQ_GROUPS * P;
// Exact score widths for INT8 Q and K: |q . k| <= D_K * 128 * 128. Raw scores
// are stored at SCORE_RAW_W; after >>> SCALE_SHIFT they fit SCORE_W.
localparam int SCORE_RAW_W = $clog2(D_K * 16384 + 1) + 1;
localparam int SCORE_W     = $clog2(((D_K * 16384) >> SCALE_SHIFT) + 1) + 1;
localparam int TOTAL_SLOTS = NUM_LAYERS * NUM_HEADS;

localparam int X_DEPTH     = SEQ_LEN * D_MODEL;
localparam int WQ_SLICE    = DK_GROUPS * D_MODEL;
localparam int WK_SLICE    = DK_GROUPS * D_MODEL;
localparam int WV_SLICE    = DV_GROUPS * D_MODEL;
localparam int WQ_DEPTH    = TOTAL_SLOTS * WQ_SLICE;
localparam int WK_DEPTH    = TOTAL_SLOTS * WK_SLICE;
localparam int WV_DEPTH    = TOTAL_SLOTS * WV_SLICE;
localparam int QK_DEPTH    = NUM_LAYERS * SEQ_LEN * DK_GROUPS;
localparam int KT_DEPTH    = NUM_LAYERS * SEQ_GROUPS * D_K;
localparam int V_DEPTH     = NUM_LAYERS * DV_GROUPS * SEQ_LEN;
localparam int S_DEPTH     = SEQ_LEN * SEQ_GROUPS;
localparam int A_DEPTH     = SEQ_LEN * SEQ_GROUPS;
localparam int AW          = 16;

logic [AW-1:0] layer_offset_k;
logic [AW-1:0] layer_offset_kt;
logic [AW-1:0] layer_offset_v;

assign layer_offset_k  = (NUM_LAYERS > 1 && layer_id) ? AW'(SEQ_LEN * DK_GROUPS) : '0;
assign layer_offset_kt = (NUM_LAYERS > 1 && layer_id) ? AW'(SEQ_GROUPS * D_K) : '0;
assign layer_offset_v  = (NUM_LAYERS > 1 && layer_id) ? AW'(DV_GROUPS * SEQ_LEN) : '0;

// ─── FSM ──────────────────────────────────────────────────────────────────────
typedef enum logic [3:0] {
    IDLE,
    PROJ_Q,
    PROJ_K,
    PROJ_V,
    TRANSP_K,
    SCORES,
    SOFTMAX_STAGE,
    ATTN_V,
    FINISH
} state_t;

state_t state;
logic mm_started, mm_finished;

// ─── Per-Head / Per-Layer b_base Offset ───────────────────────────────────────
logic [15:0]   slot_idx;
logic [AW-1:0] mm_b_base;

assign slot_idx = ((layer_id == 1'b1) && (NUM_LAYERS > 1))
                ? 16'(NUM_HEADS + HEAD_IDX)
                : 16'(HEAD_IDX);

always_comb begin
    case (state)
        PROJ_Q:  mm_b_base = AW'(slot_idx * WQ_SLICE);
        PROJ_K:  mm_b_base = AW'(slot_idx * WK_SLICE);
        PROJ_V:  mm_b_base = AW'(slot_idx * WV_SLICE);
        default: mm_b_base = '0;
    endcase
end

// ─── Shared matmul_v2 ─────────────────────────────────────────────────────────
logic         mm_start, mm_busy, mm_done;
logic [15:0]  mm_m, mm_k_dim, mm_n;
logic [AW-1:0] mm_a_addr;
logic signed [7:0] mm_a_data;
logic [AW-1:0] mm_b_addr;
logic [P-1:0][7:0] mm_b_data;
logic         mm_c_valid;
logic [15:0]  mm_c_row, mm_c_base;
logic [P-1:0] mm_c_mask;
logic signed [P-1:0][31:0] mm_c_data;
logic [15:0]  mm_a_row, mm_a_col;

matmul_v2 #(.P(P), .AW(AW), .BW(AW)) u_matmul (
    .clk, .reset, .start(mm_start),
    .m_dim(mm_m), .k_dim(mm_k_dim), .n_dim(mm_n),
    .a_addr(mm_a_addr), .a_data(mm_a_data),
    .a_row(mm_a_row), .a_col(mm_a_col), .a_ready(1'b1),
    .b_base(mm_b_base), .b_addr(mm_b_addr), .b_data(mm_b_data),
    .c_group_valid(mm_c_valid), .c_group_row(mm_c_row),
    .c_group_base_col(mm_c_base), .c_group_mask(mm_c_mask),
    .c_group_data(mm_c_data),
    .busy(mm_busy), .done(mm_done)
);

// BERT's last layer and GPT's KV cache only compute one row
logic single_row;
assign single_row = is_last_layer || kv_cache_en;

// Dimension mux
always_comb begin
    case (state)
        SCORES: begin
            mm_m     = single_row ? 16'd1 : 16'(SEQ_LEN);
            mm_k_dim = 16'(D_K);
            mm_n     = 16'(SEQ_LEN);
        end
        ATTN_V: begin
            mm_m     = single_row ? 16'd1 : 16'(SEQ_LEN);
            mm_k_dim = 16'(SEQ_LEN);
            mm_n     = 16'(D_V);
        end
        default: begin // PROJ_Q, PROJ_K, PROJ_V
            mm_m     = ((state == PROJ_Q && is_last_layer) || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN);
            mm_k_dim = 16'(D_MODEL);
            mm_n     = (state == PROJ_V) ? 16'(D_V) : 16'(D_K);
        end
    endcase
end

// ─── X flat RAM ───────────────────────────────────────────────────────────────
logic signed [7:0] x_rdata;

bram #(.DATA_WIDTH(8), .MEM_DEPTH(X_DEPTH), .ADDR_WIDTH(AW)) u_x (
    .clk,
    .we      (x_we && (state == IDLE)),
    .addr    ((state == IDLE && x_we) ? x_waddr : mm_a_addr),
    .data_in (x_wdata),
    .data_out(x_rdata)
);

// ─── W_Q / W_K / W_V packed ROMs ─────────────────────────────────────────────
logic [P-1:0][7:0] wq_rdata, wk_rdata, wv_rdata;

packed_row_rom #(
    .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
    .NUM_ROWS(WQ_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WQ_FILE)
) u_wq (.clk, .row_addr(mm_b_addr), .row_data(wq_rdata));

packed_row_rom #(
    .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
    .NUM_ROWS(WK_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WK_FILE)
) u_wk (.clk, .row_addr(mm_b_addr), .row_data(wk_rdata));

packed_row_rom #(
    .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
    .NUM_ROWS(WV_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(WV_FILE)
) u_wv (.clk, .row_addr(mm_b_addr), .row_data(wv_rdata));

// ─── post_proc: projection & context requantization ──────────────────────────
logic pp_in_valid;
logic [AW-1:0] pp_in_base;
logic [P-1:0] pp_in_mask;
logic signed [P-1:0][31:0] pp_in_data;
logic pp_out_valid, pp_busy;
logic [AW-1:0] pp_out_base;
logic [P-1:0] pp_out_mask;
logic signed [P-1:0][7:0]  pp_out_q;

logic signed [16:0] pp_mult;
logic [5:0]         pp_shift;

assign pp_mult  = (state == ATTN_V) ? ATTN_MULT  : PROJ_MULT;
assign pp_shift = (state == ATTN_V) ? ATTN_SHIFT : PROJ_SHIFT;

assign pp_in_valid = mm_c_valid && (state == PROJ_Q || state == PROJ_K || state == PROJ_V || state == ATTN_V);

always_comb begin
    if (state == PROJ_V)
        // Col-packed write address: g * SEQ_LEN + row
        pp_in_base = AW'(layer_offset_v + (mm_c_base >> LP) * SEQ_LEN + (kv_cache_en ? cur_pos : mm_c_row));
    else if (state == ATTN_V)
        pp_in_base = AW'(mm_c_row * DV_GROUPS + (mm_c_base >> LP));
    else if (state == PROJ_K)
        pp_in_base = AW'(layer_offset_k + ((kv_cache_en ? cur_pos : mm_c_row) * DK_GROUPS) + (mm_c_base >> LP));
    else // PROJ_Q
        pp_in_base = AW'(mm_c_row * DK_GROUPS + (mm_c_base >> LP));
end

assign pp_in_mask  = mm_c_mask;
assign pp_in_data  = mm_c_data;

post_proc #(.P(P), .NW(AW),
           .MULT_IS_ONE(PROJ_MULT == 17'sd1 && ATTN_MULT == 17'sd1)) u_post (
    .clk, .reset,
    .in_group_valid(pp_in_valid), .in_group_base(pp_in_base),
    .in_group_mask(pp_in_mask),   .in_group_data(pp_in_data),
    .mult(pp_mult), .shift(pp_shift),
    .out_group_valid(pp_out_valid), .out_group_base(pp_out_base),
    .out_group_mask(pp_out_mask),   .out_group_raw(),
    .out_group_q(pp_out_q),         .busy(pp_busy)
);

// ─── Q packed RAM (row-packed int8) ───────────────────────────────────────────
logic [P-1:0][7:0] q_pack_rdata;
logic [AW-1:0] q_pack_raddr;
logic [15:0]   q_col_idx;
assign q_col_idx    = mm_a_col;
assign q_pack_raddr = (state == SCORES) ? AW'(mm_a_row * DK_GROUPS + (q_col_idx >> LP)) : '0;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(QK_DEPTH), .ADDR_WIDTH(AW)
) u_q (
    .clk,
    .we      (pp_out_valid && (state == PROJ_Q)),
    .row_addr(pp_out_valid && (state == PROJ_Q) ? pp_out_base : q_pack_raddr),
    .row_in  (pp_out_q),
    .row_out (q_pack_rdata)
);

logic [LP-1:0] q_lane_r;
always_ff @(posedge clk) q_lane_r <= q_col_idx[LP-1:0];

// ─── K packed RAM (row-packed int8) ───────────────────────────────────────────
logic [P-1:0][7:0] k_pack_rdata;
logic [AW-1:0] k_transp_raddr;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(QK_DEPTH), .ADDR_WIDTH(AW)
) u_k (
    .clk,
    .we      (pp_out_valid && (state == PROJ_K)),
    .row_addr(pp_out_valid && (state == PROJ_K) ? pp_out_base : k_transp_raddr),
    .row_in  (pp_out_q),
    .row_out (k_pack_rdata)
);

// ─── KT packed RAM (col-packed int8 – Kᵀ format for SCORES B matrix) ──────────
logic kt_we_comb;
logic [AW-1:0] kt_waddr_comb;
logic signed [P-1:0][7:0] kt_wdata_comb;
logic [P-1:0][7:0] kt_rdata;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(KT_DEPTH), .ADDR_WIDTH(AW)
) u_kt (
    .clk,
    .we      (kt_we_comb),
    .row_addr(kt_we_comb ? kt_waddr_comb : AW'(layer_offset_kt + mm_b_addr)),
    .row_in  (kt_wdata_comb),
    .row_out (kt_rdata)
);

// ─── V packed RAM (col-packed int8 – V format for ATTN_V B matrix) ────────────
logic [P-1:0][7:0] v_pack_rdata;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(V_DEPTH), .ADDR_WIDTH(AW)
) u_v (
    .clk,
    .we      (pp_out_valid && (state == PROJ_V)),
    .row_addr(pp_out_valid && (state == PROJ_V) ? pp_out_base : AW'(layer_offset_v + mm_b_addr)),
    .row_in  (pp_out_q),
    .row_out (v_pack_rdata)
);

// ─── Score RAM (stores raw pre-softmax INT32 scores) ──────────────────────────
logic [AW-1:0] score_raddr;
logic signed [P-1:0][SCORE_RAW_W-1:0] score_rdata;
logic signed [P-1:0][SCORE_RAW_W-1:0] score_wdata;
logic score_we;
logic [AW-1:0] score_waddr;

assign score_we    = mm_c_valid && (state == SCORES);
assign score_waddr = AW'(mm_c_row * SEQ_GROUPS + (mm_c_base >> LP));
always_comb
    for (int l = 0; l < P; l++) score_wdata[l] = SCORE_RAW_W'($signed(mm_c_data[l]));

packed_row_ram #(
    .ELEMENT_WIDTH(SCORE_RAW_W), .P(P), .NUM_ROWS(S_DEPTH), .ADDR_WIDTH(AW)
) u_score_ram (
    .clk,
    .we      (score_we),
    .row_addr(score_we ? score_waddr : score_raddr),
    .row_in  (score_wdata),
    .row_out (score_rdata)
);

// ─── A packed RAM (stores post-softmax probabilities A for ATTN_V) ────────────
logic [P-1:0][7:0] a_pack_rdata;
logic [AW-1:0]     a_pack_raddr;
logic [15:0]       a_col_idx;
logic              a_we;
logic [AW-1:0]     a_waddr;
logic signed [P-1:0][7:0] a_wdata;

assign a_col_idx    = mm_a_col;
assign a_pack_raddr = (state == ATTN_V) ? AW'(mm_a_row * SEQ_GROUPS + (a_col_idx >> LP)) : '0;

packed_row_ram #(
    .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(A_DEPTH), .ADDR_WIDTH(AW)
) u_a (
    .clk,
    .we      (a_we),
    .row_addr(a_we ? a_waddr : a_pack_raddr),
    .row_in  (a_wdata),
    .row_out (a_pack_rdata)
);

logic [LP-1:0] a_lane_r;
always_ff @(posedge clk) a_lane_r <= a_col_idx[LP-1:0];

// ─── Softmax Module Integration ───────────────────────────────────────────────
logic                      sm_start, sm_busy, sm_done, sm_out_valid;
logic signed [SM_LANES-1:0][SCORE_W-1:0] sm_in_scores;
logic [SM_LANES-1:0]              sm_in_mask;
logic [SM_LANES-1:0]              sm_out_mask;
logic signed [SM_LANES-1:0][7:0]  sm_out_data;

softmax #(
    .P(SM_LANES),
    .SCORE_WIDTH(SCORE_W),
    .EXP_ROM_DEPTH(256),
    .DIV_SCALE_BITS(15),
    .MULT(17'sd127),
    .SHIFT(6'd15)
) u_softmax (
    .clk,
    .reset,
    .start   (sm_start),
    .in_data (sm_in_scores),
    .in_mask (sm_in_mask),
    .out_valid(sm_out_valid),
    .out_mask (sm_out_mask),
    .out_data (sm_out_data),
    .busy    (sm_busy),
    .done    (sm_done)
);

// ─── A / B data muxes ─────────────────────────────────────────────────────────
always_comb begin
    case (state)
        SCORES:  mm_a_data = q_pack_rdata[q_lane_r];
        ATTN_V:  mm_a_data = a_pack_rdata[a_lane_r];
        default: mm_a_data = x_rdata;
    endcase

    case (state)
        PROJ_Q:  mm_b_data = wq_rdata;
        PROJ_K:  mm_b_data = wk_rdata;
        PROJ_V:  mm_b_data = wv_rdata;
        SCORES:  mm_b_data = kt_rdata;
        ATTN_V:  mm_b_data = v_pack_rdata;
        default: mm_b_data = '0;
    endcase
end

// ─── TRANSP_K FSM state variables ─────────────────────────────────────────────
logic [15:0] tk_g, tk_k_cnt, tk_p_cnt;
logic signed [P-2:0][7:0] tk_gather;
logic [15:0] tk_k_grp, tk_k_ln;
assign tk_k_grp = tk_k_cnt >> LP;
assign tk_k_ln  = tk_k_cnt & 16'(P - 1);

logic [15:0] tk_seq_idx;
assign tk_seq_idx = tk_g * P + tk_p_cnt;
assign k_transp_raddr = (tk_seq_idx < SEQ_LEN) ? AW'(layer_offset_k + tk_seq_idx * DK_GROUPS + tk_k_grp) : '0;

assign kt_we_comb    = (state == TRANSP_K) && (tk_p_cnt == P);
assign kt_waddr_comb = AW'(layer_offset_kt + tk_g * D_K + tk_k_cnt);
always_comb begin
    for (int l = 0; l < P-1; l++) kt_wdata_comb[l] = tk_gather[l];
    kt_wdata_comb[P-1] = (tk_g * P + (P - 1) < SEQ_LEN) ? $signed(k_pack_rdata[tk_k_ln]) : 8'sd0;
end

// ─── Softmax sequencing registers ─────────────────────────────────────────────
logic [15:0] sm_row;
logic [15:0] sm_grp;
typedef enum logic [2:0] {
    SM_RD_ADDR,   // ask the score RAM for one group of this row
    SM_RD_WAIT,   // synchronous RAM latency
    SM_LATCH,     // shift and keep the group; start the softmax after the last
    SM_RUN,       // wait for the softmax, write group 0 on its done
    SM_WRITE      // write the remaining groups to the A RAM
} sm_sub_t;
sm_sub_t sm_substate;

// ─── Output assignment ────────────────────────────────────────────────────────
// Directly emits the context vector O = A · V
assign out_valid    = pp_out_valid && (state == ATTN_V);
assign out_row      = (DV_GROUPS > 1) ? 16'(pp_out_base / DV_GROUPS) : pp_out_base;
assign out_base_col = (DV_GROUPS > 1) ? 16'((pp_out_base % DV_GROUPS) * P) : 16'd0;
assign out_mask     = pp_out_mask;
assign out_data_q   = pp_out_q;
assign busy         = (state != IDLE);

// ─── Main Sequencing FSM ──────────────────────────────────────────────────────
// Matmul states (PROJ_Q/K/V, SCORES, ATTN_V) start the shared matmul once on
// entry and latch its done; each state then only decides when to move on.
logic mm_phase, mm_phase_done;
assign mm_phase      = (state == PROJ_Q) || (state == PROJ_K) || (state == PROJ_V)
                    || (state == SCORES) || (state == ATTN_V);
assign mm_phase_done = mm_finished && !pp_busy;   // engine done and post_proc drained

always_ff @(posedge clk) begin
    if (reset) begin
        state          <= IDLE;
        mm_start       <= 1'b0;
        mm_started     <= 1'b0;
        mm_finished    <= 1'b0;
        done           <= 1'b0;
        tk_g           <= '0;
        tk_k_cnt       <= '0;
        tk_p_cnt       <= '0;
        tk_gather      <= '0;
        score_raddr    <= '0;
        sm_start       <= 1'b0;
        sm_row         <= '0;
        sm_grp         <= '0;
        sm_substate    <= SM_RD_ADDR;
        sm_in_scores   <= '0;
        sm_in_mask     <= '0;
        a_we           <= 1'b0;
        a_waddr        <= '0;
        a_wdata        <= '0;
    end else begin
        mm_start      <= 1'b0;
        done          <= 1'b0;
        a_we          <= 1'b0;

        if (mm_phase && !mm_started) begin
            mm_start   <= 1'b1;
            mm_started <= 1'b1;
        end
        if (mm_phase && mm_done) mm_finished <= 1'b1;

        case (state)

            // ── IDLE ──────────────────────────────────────────────────────
            IDLE: if (start) begin
                state       <= PROJ_Q;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
                tk_g        <= '0;
                tk_k_cnt    <= '0;
                tk_p_cnt    <= '0;
                tk_gather   <= '0;
            end

            // ── PROJ_Q : Q = X · W_Q ──────────────────────────────────────
            PROJ_Q: if (mm_phase_done) begin
                state       <= PROJ_K;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── PROJ_K : K = X · W_K ──────────────────────────────────────
            PROJ_K: if (mm_phase_done) begin
                state       <= PROJ_V;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── PROJ_V : V = X · W_V ──────────────────────────────────────
            PROJ_V: if (mm_phase_done) begin
                state       <= TRANSP_K;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
                tk_g        <= kv_cache_en ? 16'(cur_pos >> LP) : 16'd0;
                tk_k_cnt    <= '0;
                tk_p_cnt    <= '0;
                tk_gather   <= '0;
            end

            // ── TRANSP_K : K (row-packed) → KT (col-packed) ───────────────
            TRANSP_K: begin
                if (tk_p_cnt < P) begin
                    if (tk_p_cnt > 0) begin
                        if (tk_g * P + (tk_p_cnt - 1) < SEQ_LEN)
                            tk_gather[tk_p_cnt - 1] <= $signed(k_pack_rdata[tk_k_ln]);
                        else
                            tk_gather[tk_p_cnt - 1] <= 8'sd0;
                    end
                    tk_p_cnt <= tk_p_cnt + 1'b1;
                end else begin
                    tk_p_cnt <= '0;
                    if (tk_k_cnt == 16'(D_K - 1)) begin
                        tk_k_cnt <= '0;
                        if (kv_cache_en || (tk_g == 16'(SEQ_GROUPS - 1)))
                            state <= SCORES;
                        else
                            tk_g <= tk_g + 1'b1;
                    end else begin
                        tk_k_cnt <= tk_k_cnt + 1'b1;
                    end
                end
            end

            // ── SCORES : S = Q · Kᵀ ───────────────────────────────────────
            // scores go straight to the score RAM (no post_proc), so leave on done
            SCORES: if (mm_done) begin
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
                state       <= SOFTMAX_STAGE;
                sm_row      <= '0;
                sm_grp      <= '0;
                sm_substate <= SM_RD_ADDR;
            end

            // ── SOFTMAX_STAGE : A = softmax(S >> SCALE_SHIFT) ─────────────
            SOFTMAX_STAGE: begin
                case (sm_substate)
                    SM_RD_ADDR: begin
                        score_raddr <= AW'(sm_row * SEQ_GROUPS + sm_grp);
                        sm_substate <= SM_RD_WAIT;
                    end
                    SM_RD_WAIT: sm_substate <= SM_LATCH;
                    SM_LATCH: begin
                        // Latch group sm_grp and apply sqrt(d_k) arithmetic right shift
                        for (int lane = 0; lane < P; lane++) begin
                            sm_in_scores[sm_grp * P + lane] <= SCORE_W'($signed(score_rdata[lane]) >>> SCALE_SHIFT);
                        end
                        if (sm_grp + 1 < SEQ_GROUPS) begin
                            sm_grp      <= sm_grp + 1'b1;
                            sm_substate <= SM_RD_ADDR;
                        end else begin
                            for (int i = 0; i < SM_LANES; i++) begin
                                sm_in_mask[i] <= (i < SEQ_LEN) && (!is_causal || (i <= (single_row ? cur_pos : sm_row)));
                            end
                            sm_start    <= 1'b1;
                            sm_substate <= SM_RUN;
                        end
                    end
                    SM_RUN, SM_WRITE: begin
                        sm_start <= 1'b0;
                        if (sm_substate == SM_WRITE || sm_done) begin
                            // softmax holds out_data until its next run
                            logic [15:0] wr_grp;
                            wr_grp  = (sm_substate == SM_WRITE) ? sm_grp : 16'd0;
                            a_we    <= 1'b1;
                            a_waddr <= AW'(sm_row * SEQ_GROUPS + wr_grp);
                            for (int lane = 0; lane < P; lane++) begin
                                a_wdata[lane] <= sm_out_data[wr_grp * P + lane];
                            end
                            if (wr_grp + 1 < SEQ_GROUPS) begin
                                sm_grp      <= wr_grp + 1'b1;
                                sm_substate <= SM_WRITE;
                            end else if (sm_row == (single_row ? 16'd0 : 16'(SEQ_LEN - 1))) begin
                                state       <= ATTN_V;
                                mm_started  <= 1'b0;
                                mm_finished <= 1'b0;
                            end else begin
                                sm_row      <= sm_row + 1'b1;
                                sm_grp      <= '0;
                                sm_substate <= SM_RD_ADDR;
                            end
                        end
                    end
                    default: sm_substate <= SM_RD_ADDR;
                endcase
            end

            // ── ATTN_V : O = A · V ────────────────────────────────────────
            ATTN_V: if (mm_phase_done) begin
                state       <= FINISH;
                mm_started  <= 1'b0;
                mm_finished <= 1'b0;
            end

            // ── FINISH ────────────────────────────────────────────────────
            FINISH: begin
                done  <= 1'b1;
                state <= IDLE;
            end

            default: state <= IDLE;
        endcase
    end
end

endmodule
