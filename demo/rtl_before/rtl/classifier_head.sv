// ============================================================================
// classifier_head.sv
//
// Binary Sentiment Classification Head for INT8 Transformer Encoder.
//
// Computes logits for the normalized [CLS] token vector (Row 0, shape 1 × D):
//   Logit_neg = sum_{i=0}^{D-1} (X_CLS[i] * W_cls[i, 0]) + B_neg
//   Logit_pos = sum_{i=0}^{D-1} (X_CLS[i] * W_cls[i, 1]) + B_pos
//
// Hardware Specifications:
//   - Input: X_CLS (shape 1 × D, signed INT8 [-128, 127])
//   - Weights: W_cls (shape D × 2, signed INT8 [-128, 127])
//   - Biases:  B_cls (shape 1 × 2, signed INT32)
//   - Final Layer Shortcut: No post_proc required! Logits remain raw INT32.
//   - Prediction Comparator:
//       assign prediction = (logit_pos > logit_neg) ? 1'b1 : 1'b0;
//       (1 = Positive, 0 = Negative)
//
// Synthesizable, pure SystemVerilog without proprietary external IP cores.
// ============================================================================
`timescale 1ns / 1ps

module classifier_head #(
    parameter int D_MODEL     = 64,     // Dimension of [CLS] token vector
    parameter W_FILE          = "w_cls.mem", // Weights file (2*D INT8 hex values)
    parameter B_FILE          = "b_cls.mem"  // Biases file (2 INT32 hex values: B_neg, B_pos)
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,

    // ── Input: [CLS] token vector ───────────────────────────────────────────
    input  logic signed [D_MODEL-1:0][7:0] in_data,   // sampled on start

    // ── Output: Logits & Prediction ─────────────────────────────────────────
    output logic signed [31:0]        logit_neg,
    output logic signed [31:0]        logit_pos,
    output logic                      prediction, // 1 = Positive, 0 = Negative
    output logic                      out_valid,
    output logic                      busy,
    output logic                      done
);

    // ─── Weights and Biases Storage ─────────────────────────────────────────
    logic signed [7:0]  w_mem [0:2*D_MODEL-1];
    logic signed [31:0] b_mem [0:1];

    logic signed [D_MODEL-1:0][7:0] w_neg;
    logic signed [D_MODEL-1:0][7:0] w_pos;
    logic signed [31:0]             b_neg;
    logic signed [31:0]             b_pos;

    initial begin
        for (int i = 0; i < 2 * D_MODEL; i++) w_mem[i] = 8'sd0;
        b_mem[0] = 32'sd0;
        b_mem[1] = 32'sd0;

        if (W_FILE != "") $readmemh(W_FILE, w_mem);
        if (B_FILE != "") $readmemh(B_FILE, b_mem);
    end

    for (genvar i = 0; i < D_MODEL; i++) begin : g_w
        assign w_neg[i] = w_mem[i];
        assign w_pos[i] = w_mem[D_MODEL + i];
    end
    assign b_neg = b_mem[0];
    assign b_pos = b_mem[1];

    // ─── Input X_CLS Storage ────────────────────────────────────────────────
    logic signed [D_MODEL-1:0][7:0] x_cls_reg;

    always_ff @(posedge clk) begin
        if (start) x_cls_reg <= in_data;
    end

    // ─── FSM & Pipelined Multiply-Accumulate ─────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        MULT_STAGE,
        ACCUM_STAGE,
        ACCUM2_STAGE,
        DONE_STAGE
    } state_t;

    state_t state;

    logic signed [D_MODEL-1:0][15:0] prod_neg;
    logic signed [D_MODEL-1:0][15:0] prod_pos;

    logic signed [31:0] acc_neg;
    logic signed [31:0] acc_pos;

    // The D_MODEL-term dot products are summed as trees over two cycles
    // (groups of GRP, then the group sums plus bias) instead of one
    // D_MODEL-long carry chain; integer addition is associative.
    localparam int GRP    = 8;
    localparam int NGRP   = (D_MODEL + GRP - 1) / GRP;
    localparam int PART_W = 16 + $clog2(GRP) + 1;

    logic signed [NGRP-1:0][PART_W-1:0] part_neg, part_pos;   // registered group sums
    logic signed [NGRP-1:0][PART_W-1:0] grp_neg, grp_pos;
    logic signed [31:0]                 tot_neg, tot_pos, sum_neg, sum_pos;

    // products grouped GRP at a time, zero-padded past D_MODEL
    logic [NGRP-1:0][GRP-1:0][15:0] pneg_grp, ppos_grp;

    for (genvar gi = 0; gi < NGRP; gi++) begin : g_grp
        for (genvar ii = 0; ii < GRP; ii++) begin : g_lane
            if (gi * GRP + ii < D_MODEL) begin : g_in
                assign pneg_grp[gi][ii] = prod_neg[gi * GRP + ii];
                assign ppos_grp[gi][ii] = prod_pos[gi * GRP + ii];
            end else begin : g_pad
                assign pneg_grp[gi][ii] = 16'd0;
                assign ppos_grp[gi][ii] = 16'd0;
            end
        end
        tree_sum #(.N(GRP), .IN_W(16), .OUT_W(PART_W), .SIGNED(1'b1)) u_neg (.in(pneg_grp[gi]), .sum(grp_neg[gi]));
        tree_sum #(.N(GRP), .IN_W(16), .OUT_W(PART_W), .SIGNED(1'b1)) u_pos (.in(ppos_grp[gi]), .sum(grp_pos[gi]));
    end

    tree_sum #(.N(NGRP), .IN_W(PART_W), .OUT_W(32), .SIGNED(1'b1)) u_tot_neg (.in(part_neg), .sum(sum_neg));
    tree_sum #(.N(NGRP), .IN_W(PART_W), .OUT_W(32), .SIGNED(1'b1)) u_tot_pos (.in(part_pos), .sum(sum_pos));
    assign tot_neg = sum_neg + b_neg;
    assign tot_pos = sum_pos + b_pos;

    always_ff @(posedge clk) begin
        if (reset) begin
            state       <= IDLE;
            busy        <= 1'b0;
            done        <= 1'b0;
            out_valid   <= 1'b0;
            logit_neg   <= 32'sd0;
            logit_pos   <= 32'sd0;
            prediction  <= 1'b0;
            prod_neg    <= '0;
            prod_pos    <= '0;
            acc_neg     <= 32'sd0;
            acc_pos     <= 32'sd0;
        end else begin
            out_valid <= 1'b0;
            done      <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy  <= 1'b1;
                        state <= MULT_STAGE;
                    end else begin
                        busy  <= 1'b0;
                    end
                end

                MULT_STAGE: begin
                    // Parallel multiply: INT8 x INT8 -> INT16
                    for (int i = 0; i < D_MODEL; i++) begin
                        prod_neg[i] <= $signed(x_cls_reg[i]) * $signed(w_neg[i]);
                        prod_pos[i] <= $signed(x_cls_reg[i]) * $signed(w_pos[i]);
                    end
                    state <= ACCUM_STAGE;
                end

                ACCUM_STAGE: begin
                    // Sum products within each group of GRP lanes
                    part_neg <= grp_neg;
                    part_pos <= grp_pos;
                    state <= ACCUM2_STAGE;
                end

                ACCUM2_STAGE: begin
                    // Sum the group partials and add the INT32 bias
                    acc_neg <= tot_neg;
                    acc_pos <= tot_pos;
                    state   <= DONE_STAGE;
                end

                DONE_STAGE: begin
                    logit_neg  <= acc_neg;
                    logit_pos  <= acc_pos;
                    // Binary prediction comparator: 1 = Positive, 0 = Negative
                    prediction <= (acc_pos > acc_neg) ? 1'b1 : 1'b0;
                    out_valid  <= 1'b1;
                    done       <= 1'b1;
                    busy       <= 1'b0;
                    state      <= IDLE;
                end
            endcase
        end
    end

endmodule
