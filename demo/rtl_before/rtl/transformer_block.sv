// ============================================================================
// transformer_block.sv
//
// One physical transformer layer for signed INT8, shared by the BERT encoder
// (CAUSAL = 0) and the GPT decoder (CAUSAL = 1, with KV-cache support).
// Logical layers are folded onto it with layer_id.
//
// Datapath:
//   1. Multi-Head Self-Attention:
//      Att(X) = mhsa_core(X, layer_id, kv_cache_en, is_causal = CAUSAL, cur_pos)
//   2. First residual:   Res1  = sat(X + Att(X))
//   3. LayerNorm 1:      X_mid = layernorm(Res1, gamma1, beta1)
//   4. Feed-forward:     FFN(X_mid) = ffn_core(X_mid, layer_id, kv_cache_en)
//   5. Second residual:  Res2  = sat(X_mid + FFN(X_mid))
//   6. LayerNorm 2:      Y     = layernorm(Res2, gamma2, beta2)
//
// Rows processed: all SEQ_LEN rows, or only row 0 when is_last_layer (BERT
// [CLS]) or kv_cache_en (GPT, one new token).
// ============================================================================
`timescale 1ns / 1ps

module transformer_block #(
    parameter bit CAUSAL            = 1'b0,   // 1: causal mask (decoder)
    parameter int SEQ_LEN           = 32,     // Sequence length N
    parameter int D_MODEL           = 64,     // Hidden embedding dimension d
    parameter int NUM_HEADS         = 4,      // Number of attention heads
    parameter int D_K               = D_MODEL / NUM_HEADS, // Key/query dimension
    parameter int D_V               = D_MODEL / NUM_HEADS, // Value dimension
    parameter int D_FF              = 256,    // FFN intermediate dimension
    parameter int P                 = 16,     // Parallel lanes
    parameter int NUM_LAYERS        = 2,      // Logical layers sharing the weight ROMs
    // MHSA requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = 17'sd1,
    parameter logic        [5:0]  PROJ_SHIFT   = 6'd1,
    parameter int                 SCALE_SHIFT  = 7,
    parameter logic signed [16:0] WO_MULT      = 17'sd1,
    parameter logic        [5:0]  WO_SHIFT     = 6'd3,
    // LayerNorm 1 requantization parameters
    parameter logic signed [16:0] LN1_MULT     = 17'sd1,
    parameter logic        [5:0]  LN1_SHIFT    = 6'd8,
    // FFN requantization parameters
    parameter logic signed [16:0] FC1_MULT     = 17'sd1,
    parameter logic        [5:0]  FC1_SHIFT    = 6'd3,
    parameter logic signed [16:0] FC2_MULT     = 17'sd1,
    parameter logic        [5:0]  FC2_SHIFT    = 6'd3,
    // LayerNorm 2 requantization parameters
    parameter logic signed [16:0] LN2_MULT     = 17'sd1,
    parameter logic        [5:0]  LN2_SHIFT    = 6'd8,
    // Memory initialization hex files
    parameter WQ_FILE               = "",
    parameter WK_FILE               = "",
    parameter WV_FILE               = "",
    parameter WO_FILE               = "",
    parameter LN1_GAMMA_FILE        = "",
    parameter LN1_BETA_FILE         = "",
    parameter W1_FILE               = "",
    parameter B1_FILE               = "",
    parameter W2_FILE               = "",
    parameter B2_FILE               = "",
    parameter LN2_GAMMA_FILE        = "",
    parameter LN2_BETA_FILE         = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      layer_id      = 1'b0,
    input  logic                      is_last_layer = 1'b0,
    input  logic                      kv_cache_en   = 1'b0,
    input  logic [15:0]               cur_pos       = 16'd0,

    // ── Input: write X (SEQ_LEN × D_MODEL or 1 × D_MODEL, signed int8) ───
    input  logic                      x_we,
    input  logic [15:0]               x_waddr,
    input  logic signed [7:0]         x_wdata,

    // ── Output: block output Y, one P-lane group per cycle ──────────────────
    output logic                      out_valid,
    output logic [15:0]               out_row,
    output logic [15:0]               out_base_col,
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data_q,

    output logic                      busy,
    output logic                      done
);

    localparam int AW        = 16;
    localparam int LP        = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    // ─── FSM States ─────────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        MHSA_STAGE,
        LN1_STAGE,
        FFN_STAGE,
        LN2_STAGE,
        FINISH
    } state_t;

    state_t state;

    logic [15:0] num_rows;
    assign num_rows = (is_last_layer || kv_cache_en) ? 16'd1 : 16'(SEQ_LEN);

    // ─── Buffer 1: Original Input X (for Residual 1 Addition) ───────────────
    logic [AW-1:0]     res1_x_raddr, res1_x_waddr;
    logic              res1_x_we;
    logic [P-1:0][7:0] res1_x_wdata, res1_x_rdata;

    logic signed [P-2:0][7:0] x_gather;
    always_ff @(posedge clk) begin
        if (x_we && (state == IDLE)) begin
            if (x_waddr[LP-1:0] < P - 1) begin
                x_gather[x_waddr[LP-1:0]] <= x_wdata;
            end
        end
    end

    assign res1_x_we    = x_we && (state == IDLE) && (x_waddr[LP-1:0] == P - 1);
    assign res1_x_waddr = AW'(x_waddr >> LP);

    always_comb begin
        for (int l = 0; l < P - 1; l++) res1_x_wdata[l] = x_gather[l];
        res1_x_wdata[P - 1] = x_wdata;
    end

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .ADDR_WIDTH(AW)
    ) u_res1_x_buf (
        .clk,
        .we      (res1_x_we),
        .row_addr(res1_x_we ? res1_x_waddr : res1_x_raddr),
        .row_in  (res1_x_wdata),
        .row_out (res1_x_rdata)
    );

    // ─── Multi-Head Self-Attention (MHSA) ───────────────────────────────────
    logic                      mhsa_start, mhsa_busy, mhsa_done;
    logic                      mhsa_out_valid;
    logic [AW-1:0]             mhsa_out_addr;
    logic [P-1:0]              mhsa_out_mask;
    logic signed [P-1:0][7:0]  mhsa_out_data_q;

    mhsa_core #(
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .P(P),
        .NUM_LAYERS(NUM_LAYERS),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .WQ_FILE(WQ_FILE),
        .WK_FILE(WK_FILE),
        .WV_FILE(WV_FILE),
        .WO_FILE(WO_FILE)
    ) u_mhsa (
        .clk, .reset, .start(mhsa_start),
        .layer_id(layer_id),
        .is_last_layer(is_last_layer),
        .kv_cache_en(kv_cache_en),
        .is_causal(CAUSAL),
        .cur_pos(cur_pos),
        .x_we(x_we && (state == IDLE)),
        .x_waddr(x_waddr),
        .x_wdata(x_wdata),
        .out_valid(mhsa_out_valid),
        .out_addr(mhsa_out_addr),
        .out_mask(mhsa_out_mask),
        .out_data_q(mhsa_out_data_q),
        .busy(mhsa_busy),
        .done(mhsa_done)
    );

    // ─── First Residual Addition (X + Att(X)) ───────────────────────────────
    logic [AW-1:0]     res1_sum_raddr;
    logic [P-1:0][7:0] res1_sum_rdata;
    logic              res1_busy;

    assign res1_x_raddr = (state == MHSA_STAGE) ? mhsa_out_addr : '0;

    residual_add #(.P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .AW(AW)) u_res1 (
        .clk, .reset,
        .in_valid(mhsa_out_valid), .in_addr(mhsa_out_addr), .in_data(mhsa_out_data_q),
        .x_rdata(res1_x_rdata),
        .rd_addr(res1_sum_raddr), .rd_data(res1_sum_rdata),
        .busy(res1_busy)
    );

    // ─── LayerNorm 1 (LN1): Res1 → X_mid (to the FFN and the Res2 buffer) ───
    logic              ln1_clear, ln1_finish, ln1_wr_en;
    logic [15:0]       ln1_wr_row, ln1_wr_grp;
    logic [P-1:0][7:0] ln1_wr_data;

    assign ln1_clear = (state == MHSA_STAGE) && mhsa_done && !mhsa_busy && !res1_busy;

    ln_row_stage #(
        .D_MODEL(D_MODEL), .P(P), .NUM_LAYERS(NUM_LAYERS), .AW(AW),
        .MULT(LN1_MULT), .SHIFT(LN1_SHIFT),
        .GAMMA_FILE(LN1_GAMMA_FILE), .BETA_FILE(LN1_BETA_FILE)
    ) u_ln1 (
        .clk, .reset,
        .clear(ln1_clear), .en(state == LN1_STAGE),
        .layer_id(layer_id), .num_rows(num_rows),
        .rd_addr(res1_sum_raddr), .rd_data(res1_sum_rdata),
        .wr_en(ln1_wr_en), .wr_row(ln1_wr_row), .wr_grp(ln1_wr_grp), .wr_data(ln1_wr_data),
        .finish(ln1_finish)
    );

    // ─── Feed-Forward Network (FFN) ─────────────────────────────────────────
    logic                      ffn_start, ffn_busy, ffn_done;
    logic                      ffn_out_valid;
    logic [AW-1:0]             ffn_out_addr;
    logic [P-1:0]              ffn_out_mask;
    logic signed [P-1:0][7:0]  ffn_out_data_q;
    logic [P-1:0][7:0]         ffn_x_rdata;

    ffn_core #(
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .D_FF(D_FF),
        .P(P),
        .NUM_LAYERS(NUM_LAYERS),
        .FC1_MULT(FC1_MULT),
        .FC1_SHIFT(FC1_SHIFT),
        .FC2_MULT(FC2_MULT),
        .FC2_SHIFT(FC2_SHIFT),
        .W1_FILE(W1_FILE),
        .B1_FILE(B1_FILE),
        .W2_FILE(W2_FILE),
        .B2_FILE(B2_FILE)
    ) u_ffn (
        .clk, .reset, .start(ffn_start),
        .layer_id(layer_id),
        .num_rows(num_rows),
        .in_row_we(ln1_wr_en),
        .in_row_addr(AW'(ln1_wr_row * DM_GROUPS + ln1_wr_grp)),
        .in_row_data(ln1_wr_data),
        .out_valid(ffn_out_valid),
        .out_addr(ffn_out_addr),
        .out_mask(ffn_out_mask),
        .out_data_q(ffn_out_data_q),
        .out_x_rdata(ffn_x_rdata),
        .busy(ffn_busy),
        .done(ffn_done)
    );

    // ─── Second Residual Addition (X_mid + FFN(X_mid)) ──────────────────────
    // X_mid is the FFN's own input buffer: FC1 reads it, then FC2 outputs read it here.
    logic [AW-1:0]     res2_sum_raddr;
    logic [P-1:0][7:0] res2_sum_rdata;
    logic              res2_busy;

    residual_add #(.P(P), .NUM_ROWS(SEQ_LEN * DM_GROUPS), .AW(AW)) u_res2 (
        .clk, .reset,
        .in_valid(ffn_out_valid), .in_addr(ffn_out_addr), .in_data(ffn_out_data_q),
        .x_rdata(ffn_x_rdata),
        .rd_addr(res2_sum_raddr), .rd_data(res2_sum_rdata),
        .busy(res2_busy)
    );

    // ─── LayerNorm 2 (LN2): Res2 → block output Y ───────────────────────────
    logic              ln2_clear, ln2_finish, ln2_wr_en;
    logic [15:0]       ln2_wr_row, ln2_wr_grp;
    logic [P-1:0][7:0] ln2_wr_data;

    assign ln2_clear = (state == FFN_STAGE) && ffn_done && !ffn_busy && !res2_busy;

    ln_row_stage #(
        .D_MODEL(D_MODEL), .P(P), .NUM_LAYERS(NUM_LAYERS), .AW(AW),
        .MULT(LN2_MULT), .SHIFT(LN2_SHIFT),
        .GAMMA_FILE(LN2_GAMMA_FILE), .BETA_FILE(LN2_BETA_FILE)
    ) u_ln2 (
        .clk, .reset,
        .clear(ln2_clear), .en(state == LN2_STAGE),
        .layer_id(layer_id), .num_rows(num_rows),
        .rd_addr(res2_sum_raddr), .rd_data(res2_sum_rdata),
        .wr_en(ln2_wr_en), .wr_row(ln2_wr_row), .wr_grp(ln2_wr_grp), .wr_data(ln2_wr_data),
        .finish(ln2_finish)
    );

    assign out_valid    = ln2_wr_en;
    assign out_row      = ln2_wr_row;
    assign out_base_col = 16'(ln2_wr_grp * P);
    assign out_mask     = {P{1'b1}};
    assign out_data_q   = ln2_wr_data;

    // ─── Stage sequencer ────────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (reset) begin
            state      <= IDLE;
            mhsa_start <= 1'b0;
            ffn_start  <= 1'b0;
            done       <= 1'b0;
        end else begin
            mhsa_start <= 1'b0;
            ffn_start  <= 1'b0;
            done       <= 1'b0;

            case (state)
                IDLE:       if (start)      begin state <= MHSA_STAGE; mhsa_start <= 1'b1; end
                MHSA_STAGE: if (ln1_clear)        state <= LN1_STAGE;
                LN1_STAGE:  if (ln1_finish) begin state <= FFN_STAGE;  ffn_start  <= 1'b1; end
                FFN_STAGE:  if (ln2_clear)        state <= LN2_STAGE;
                LN2_STAGE:  if (ln2_finish)       state <= FINISH;
                FINISH:                     begin state <= IDLE;       done       <= 1'b1; end
                default:                          state <= IDLE;
            endcase
        end
    end

    assign busy = (state != IDLE);

endmodule
