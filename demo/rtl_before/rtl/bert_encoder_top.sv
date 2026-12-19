// ============================================================================
// bert_encoder_top.sv
//
// Complete Synthesizable Top-Level Architecture for INT8 BERT Transformer.
// (Configured for SST-2 Sentiment Classification).
//
// Features & Specifications:
//   - Parameterized for power-of-two golden specifications:
//       VOCAB_SIZE  = 2048 (11-bit Token IDs)
//       SEQ_LEN (N) = 32   (Token sequence length; index 0 is [CLS])
//       D_MODEL (d) = 64   (Hidden embedding dimension)
//       NUM_HEADS   = 4    (Head dimension d_k = 16, sqrt(d_k) = 4, score shift = 7)
//       D_FF        = 256  (FFN intermediate dimension = 4 * d)
//       NUM_LAYERS  = 2    (Folded onto 1 physical transformer_block)
//       NUM_CLASSES = 2    (0 = Negative, 1 = Positive)
//
// Hardware Architecture:
//   - On-Chip Embedding Layer (embedding_layer.sv) with TOKEN_EMBED_ROM & POS_EMBED_ROM
//   - Ping-Pong Activation Buffers (BUF_A and BUF_B, each SEQ_LEN × D_MODEL INT8)
//   - Single Reused Physical Block (transformer_block.sv, CAUSAL=0) with per-head & per-layer offsets
//   - [CLS] Last-Layer Optimization (is_last_layer flag skips rows 1..N-1 in Layer 1)
//   - Terminal Classification Head (classifier_head.sv) mapping [CLS] vector to logits
//
// 100% pure SystemVerilog (no vendor IP blocks) synthesizable & verifiable on macOS.
// ============================================================================
`timescale 1ns / 1ps
`include "bert_params.svh"

module bert_encoder_top #(
    parameter int VOCAB_SIZE       = `BERT_VOCAB_SIZE,
    parameter int SEQ_LEN          = `BERT_SEQ_LEN,
    parameter int D_MODEL          = `BERT_D_MODEL,
    parameter int NUM_HEADS        = `BERT_NUM_HEADS,
    parameter int D_K              = `BERT_D_K,
    parameter int D_V              = `BERT_D_V,
    parameter int D_FF             = `BERT_D_FF,
    parameter int P                = `BERT_P,
    parameter int NUM_LAYERS       = `BERT_NUM_LAYERS,
    parameter int NUM_CLASSES      = `BERT_NUM_CLASSES,
    parameter int VOCAB_AW         = `BERT_VOCAB_AW,
    // Requantization parameters
    parameter logic signed [16:0] PROJ_MULT    = `BERT_PROJ_MULT,
    parameter logic        [5:0]  PROJ_SHIFT   = `BERT_PROJ_SHIFT,
    parameter int                 SCALE_SHIFT  = `BERT_SCALE_SHIFT,
    parameter logic signed [16:0] WO_MULT      = `BERT_WO_MULT,
    parameter logic        [5:0]  WO_SHIFT     = `BERT_WO_SHIFT,
    parameter logic signed [16:0] LN1_MULT     = `BERT_LN1_MULT,
    parameter logic        [5:0]  LN1_SHIFT    = `BERT_LN1_SHIFT,
    parameter logic signed [16:0] FC1_MULT     = `BERT_FC1_MULT,
    parameter logic        [5:0]  FC1_SHIFT    = `BERT_FC1_SHIFT,
    parameter logic signed [16:0] FC2_MULT     = `BERT_FC2_MULT,
    parameter logic        [5:0]  FC2_SHIFT    = `BERT_FC2_SHIFT,
    parameter logic signed [16:0] LN2_MULT     = `BERT_LN2_MULT,
    parameter logic        [5:0]  LN2_SHIFT    = `BERT_LN2_SHIFT,
    // File paths
    parameter TOKEN_EMBED_FILE     = `BERT_TOKEN_EMBED_FILE,
    parameter POS_EMBED_FILE       = `BERT_POS_EMBED_FILE,
    parameter W_CLS_FILE           = `BERT_W_CLS_FILE,
    parameter B_CLS_FILE           = `BERT_B_CLS_FILE,
    parameter WQ_FILE              = "",
    parameter WK_FILE              = "",
    parameter WV_FILE              = "",
    parameter WO_FILE              = "",
    parameter LN1_GAMMA_FILE       = "",
    parameter LN1_BETA_FILE        = "",
    parameter W1_FILE              = "",
    parameter B1_FILE              = "",
    parameter W2_FILE              = "",
    parameter B2_FILE              = "",
    parameter EMBED_LN_GAMMA_FILE = "",
    parameter EMBED_LN_BETA_FILE  = "",
    parameter LN2_GAMMA_FILE       = "",
    parameter LN2_BETA_FILE        = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      ap_start,

    // ── Input: Token IDs (array of SEQ_LEN IDs) ─────────────────────────────
    input  logic [VOCAB_AW-1:0]       token_ids [0:SEQ_LEN-1],

    // ── Output: Handshake & Classification Result ───────────────────────────
    output logic                      ap_done,
    output logic                      ap_idle,
    output logic                      ap_ready,
    output logic                      prediction, // 1 = Positive, 0 = Negative
    output logic signed [31:0]        logit_pos,
    output logic signed [31:0]        logit_neg,
    output logic [2:0]                fsm_state
);

    localparam int TOTAL_ELEMENTS = SEQ_LEN * D_MODEL;
    localparam int AW             = 16;
    localparam int LP             = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS      = (D_MODEL + P - 1) / P;
    localparam int BUF_DEPTH      = SEQ_LEN * DM_GROUPS;
    localparam int BUF_AW         = (BUF_DEPTH > 1) ? $clog2(BUF_DEPTH) : 1;

    // ─── Top-Level Ping-Pong FSM States ─────────────────────────────────────
    typedef enum logic [2:0] {
        S_IDLE      = 3'd0,
        S_EMBED     = 3'd1,
        S_ENC_L0_LD = 3'd2,
        S_ENC_L0    = 3'd3,
        S_ENC_L1_LD = 3'd4,
        S_ENC_L1    = 3'd5,
        S_CLASSIFY  = 3'd6,
        S_DONE      = 3'd7
    } top_state_t;

    top_state_t state;
    assign fsm_state = state;

    assign ap_idle  = (state == S_IDLE);
    assign ap_ready = (state == S_DONE);
    assign ap_done  = (state == S_DONE);

    // ─── Ping-Pong Activation Buffers (BUF_A & BUF_B) ───────────────────────
    logic                      buf_a_we, buf_b_we;
    logic [BUF_AW-1:0]         buf_a_addr, buf_b_addr;
    logic signed [P-1:0][7:0]  buf_a_row_in, buf_b_row_in;
    logic signed [P-1:0][7:0]  buf_a_row_out, buf_b_row_out;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(BUF_DEPTH), .ADDR_WIDTH(BUF_AW)
    ) u_buf_a (
        .clk(clk), .we(buf_a_we), .row_addr(buf_a_addr),
        .row_in(buf_a_row_in), .row_out(buf_a_row_out)
    );

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(BUF_DEPTH), .ADDR_WIDTH(BUF_AW)
    ) u_buf_b (
        .clk(clk), .we(buf_b_we), .row_addr(buf_b_addr),
        .row_in(buf_b_row_in), .row_out(buf_b_row_out)
    );

    // ─── Module 1: Embedding Layer ──────────────────────────────────────────
    logic                      embed_start, embed_busy, embed_done;
    logic                      embed_out_valid;
    logic [15:0]               embed_out_row, embed_out_base_col;
    logic [P-1:0]              embed_out_mask;
    logic signed [P-1:0][7:0]  embed_out_data;

    embedding_layer #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .LN_MULT(LN1_MULT),
        .LN_SHIFT(LN1_SHIFT),
        .TOKEN_EMBED_FILE(TOKEN_EMBED_FILE),
        .POS_EMBED_FILE(POS_EMBED_FILE),
        .LN_GAMMA_FILE(EMBED_LN_GAMMA_FILE),
        .LN_BETA_FILE(EMBED_LN_BETA_FILE)
    ) u_embed (
        .clk, .reset, .start(embed_start),
        .token_ids(token_ids),
        .out_valid(embed_out_valid),
        .out_row(embed_out_row),
        .out_base_col(embed_out_base_col),
        .out_mask(embed_out_mask),
        .out_data(embed_out_data),
        .busy(embed_busy),
        .embed_done(embed_done)
    );

    // ─── Module 2: Single Reused Physical Encoder Block ─────────────────────
    logic                      enc_start, enc_busy, enc_done;
    logic                      enc_layer_id;
    logic                      enc_is_last_layer;
    logic                      enc_x_we;
    logic [15:0]               enc_x_waddr;
    logic signed [7:0]         enc_x_wdata;

    logic                      enc_out_valid;
    logic [15:0]               enc_out_row, enc_out_base_col;
    logic [P-1:0]              enc_out_mask;
    logic signed [P-1:0][7:0]  enc_out_data_q;

    transformer_block #(
        .CAUSAL(1'b0),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .D_FF(D_FF),
        .P(P),
        .NUM_LAYERS(NUM_LAYERS),
        .PROJ_MULT(PROJ_MULT),
        .PROJ_SHIFT(PROJ_SHIFT),
        .SCALE_SHIFT(SCALE_SHIFT),
        .WO_MULT(WO_MULT),
        .WO_SHIFT(WO_SHIFT),
        .LN1_MULT(LN1_MULT),
        .LN1_SHIFT(LN1_SHIFT),
        .FC1_MULT(FC1_MULT),
        .FC1_SHIFT(FC1_SHIFT),
        .FC2_MULT(FC2_MULT),
        .FC2_SHIFT(FC2_SHIFT),
        .LN2_MULT(LN2_MULT),
        .LN2_SHIFT(LN2_SHIFT),
        .WQ_FILE(WQ_FILE),
        .WK_FILE(WK_FILE),
        .WV_FILE(WV_FILE),
        .WO_FILE(WO_FILE),
        .LN1_GAMMA_FILE(LN1_GAMMA_FILE),
        .LN1_BETA_FILE(LN1_BETA_FILE),
        .W1_FILE(W1_FILE),
        .B1_FILE(B1_FILE),
        .W2_FILE(W2_FILE),
        .B2_FILE(B2_FILE),
        .LN2_GAMMA_FILE(LN2_GAMMA_FILE),
        .LN2_BETA_FILE(LN2_BETA_FILE)
    ) u_encoder (
        .clk, .reset, .start(enc_start),
        .layer_id(enc_layer_id),
        .is_last_layer(enc_is_last_layer),
        .x_we(enc_x_we),
        .x_waddr(enc_x_waddr),
        .x_wdata(enc_x_wdata),
        .out_valid(enc_out_valid),
        .out_row(enc_out_row),
        .out_base_col(enc_out_base_col),
        .out_mask(enc_out_mask),
        .out_data_q(enc_out_data_q),
        .busy(enc_busy),
        .done(enc_done)
    );

    // ─── Module 3: Classification Head ──────────────────────────────────────
    logic                      cls_start, cls_busy, cls_done;
    logic signed [D_MODEL-1:0][7:0] cls_vec;
    logic signed [31:0]        cls_logit_neg, cls_logit_pos;
    logic                      cls_pred;

    classifier_head #(
        .D_MODEL(D_MODEL),
        .W_FILE(W_CLS_FILE),
        .B_FILE(B_CLS_FILE)
    ) u_cls_head (
        .clk, .reset, .start(cls_start),
        .in_data(cls_vec),
        .logit_neg(cls_logit_neg),
        .logit_pos(cls_logit_pos),
        .prediction(cls_pred),
        .out_valid(),
        .busy(cls_busy),
        .done(cls_done)
    );

    // ─── Loading Counters & Datapath Control ────────────────────────────────
    logic [15:0] ld_cnt;
    logic        ld_row_ready;

    // Each activation group is one legal synchronous packed-row RAM access.
    // During load states, ld_row_ready accounts for the BRAM read latency
    // before the selected lane is serialized into the encoder input memory.
    always_comb begin
        buf_a_we     = 1'b0;
        buf_a_addr   = BUF_AW'(ld_cnt / P);
        buf_a_row_in = '0;
        buf_b_we     = 1'b0;
        buf_b_addr   = BUF_AW'(ld_cnt / P);
        buf_b_row_in = '0;

        if ((state == S_EMBED) && embed_out_valid) begin
            buf_a_we     = 1'b1;
            buf_a_addr   = BUF_AW'((embed_out_row * DM_GROUPS) + (embed_out_base_col / P));
            buf_a_row_in = embed_out_data;
        end

        if ((state == S_ENC_L0) && enc_out_valid) begin
            buf_b_we     = 1'b1;
            buf_b_addr   = BUF_AW'((enc_out_row * DM_GROUPS) + (enc_out_base_col / P));
            buf_b_row_in = enc_out_data_q;
        end
    end

    // The final BERT layer only emits row zero. Capture those packed groups
    // directly for the classifier instead of creating asynchronous BRAM reads.
    always_ff @(posedge clk) begin
        if (reset) begin
            cls_vec <= '0;
        end else if ((state == S_ENC_L1) && enc_out_valid && (enc_out_row == 0)) begin
            for (int l = 0; l < P; l++) begin
                if ((enc_out_base_col + l) < D_MODEL)
                    cls_vec[enc_out_base_col + l] <= enc_out_data_q[l];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state             <= S_IDLE;
            embed_start       <= 1'b0;
            enc_start         <= 1'b0;
            enc_layer_id      <= 1'b0;
            enc_is_last_layer <= 1'b0;
            enc_x_we          <= 1'b0;
            enc_x_waddr       <= '0;
            enc_x_wdata       <= '0;
            cls_start         <= 1'b0;
            ld_cnt            <= '0;
            ld_row_ready      <= 1'b0;
            prediction        <= 1'b0;
            logit_pos         <= 32'sd0;
            logit_neg         <= 32'sd0;
        end else begin
            embed_start <= 1'b0;
            enc_start   <= 1'b0;
            enc_x_we    <= 1'b0;
            cls_start   <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (ap_start) begin
                        embed_start <= 1'b1;
                        state       <= S_EMBED;
                    end
                end

                S_EMBED: begin
                    if (embed_done) begin
                        ld_cnt <= '0;
                        ld_row_ready <= 1'b0;
                        state  <= S_ENC_L0_LD;
                    end
                end

                S_ENC_L0_LD, S_ENC_L1_LD: begin
                    // Layer 0 reads BUF_A; layer 1 reads BUF_B and only computes
                    // row 0 ([CLS] optimization).
                    if (!ld_row_ready) begin
                        ld_row_ready <= 1'b1;
                    end else begin
                        enc_x_we    <= 1'b1;
                        enc_x_waddr <= ld_cnt;
                        enc_x_wdata <= (state == S_ENC_L1_LD) ? buf_b_row_out[ld_cnt % P]
                                                              : buf_a_row_out[ld_cnt % P];

                        if (ld_cnt + 1 < TOTAL_ELEMENTS) begin
                            ld_cnt <= ld_cnt + 1;
                            if (((ld_cnt + 1) % P) == 0)
                                ld_row_ready <= 1'b0;
                        end else begin
                            ld_row_ready      <= 1'b0;
                            enc_layer_id      <= (state == S_ENC_L1_LD);
                            enc_is_last_layer <= (state == S_ENC_L1_LD);
                            enc_start         <= 1'b1;
                            if (state == S_ENC_L1_LD) state <= S_ENC_L1;
                            else                      state <= S_ENC_L0;
                        end
                    end
                end

                S_ENC_L0: begin
                    if (enc_done && !enc_busy) begin
                        ld_cnt <= '0;
                        ld_row_ready <= 1'b0;
                        state  <= S_ENC_L1_LD;
                    end
                end

                S_ENC_L1: begin
                    if (enc_done && !enc_busy) begin
                        cls_start <= 1'b1;
                        state     <= S_CLASSIFY;
                    end
                end

                S_CLASSIFY: begin
                    if (cls_done && !cls_busy) begin
                        prediction <= cls_pred;
                        logit_pos  <= cls_logit_pos;
                        logit_neg  <= cls_logit_neg;
                        state      <= S_DONE;
                    end
                end

                S_DONE: begin
                    if (ap_start) begin
                        embed_start <= 1'b1;
                        state       <= S_EMBED;
                    end
                end

                default: begin
                    state        <= S_IDLE;
                    ld_row_ready <= 1'b0;
                end
            endcase
        end
    end

endmodule

