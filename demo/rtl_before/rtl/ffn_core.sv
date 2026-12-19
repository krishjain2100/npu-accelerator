// ============================================================================
// ffn_core.sv
//
// Synthesizable 2-Layer Feed-Forward Network (FFN) for INT8 Transformer Encoder.
//
// Complete Datapath:
//   1. Linear Layer 1 (Expansion):
//      H_unbiased = X_mid · W1^(layer_id)
//      H_biased   = H_unbiased + b1^(layer_id)
//      H_quant    = post_proc(H_biased, FC1_MULT, FC1_SHIFT)
//      H          = ReLU(H_quant)
//   2. Linear Layer 2 (Contraction):
//      Y_unbiased = H · W2^(layer_id)
//      Y_biased   = Y_unbiased + b2^(layer_id)
//      Y_ffn      = post_proc(Y_biased, FC2_MULT, FC2_SHIFT)
// ============================================================================
`timescale 1ns / 1ps

module ffn_core #(
    parameter int SEQ_LEN         = 32,     // Sequence length N
    parameter int D_MODEL         = 64,     // Hidden dimension d
    parameter int D_FF            = 256,    // Intermediate FFN dimension (4 * d)
    parameter int P               = 16,     // Output lane parallelism
    parameter int NUM_LAYERS      = 2,      // Number of logical layers sharing ROM
    // Requantization parameters
    parameter logic signed [16:0] FC1_MULT  = 17'sd1,
    parameter logic        [5:0]  FC1_SHIFT = 6'd3,
    parameter logic signed [16:0] FC2_MULT  = 17'sd1,
    parameter logic        [5:0]  FC2_SHIFT = 6'd3,
    // Weight and bias files
    parameter W1_FILE             = "",
    parameter B1_FILE             = "",
    parameter W2_FILE             = "",
    parameter B2_FILE             = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      layer_id      = 1'b0,
    input  logic [15:0]               num_rows,

    // ── Input: write X_mid in packed rows (SEQ_LEN × DM_GROUPS, signed int8)
    input  logic                      in_row_we,
    input  logic [15:0]               in_row_addr,
    input  logic [P-1:0][7:0]         in_row_data,

    // ── Output: projected INT8 representation Y_ffn (SEQ_LEN × D_MODEL) ───
    output logic                      out_valid,
    output logic [15:0]               out_addr,    // row * DM_GROUPS + group
    output logic [P-1:0]              out_mask,
    output logic signed [P-1:0][7:0]  out_data_q,
    // X_mid at out_addr, one cycle after out_valid (for the block's residual)
    output logic [P-1:0][7:0]         out_x_rdata,

    output logic                      busy,
    output logic                      done
);

    localparam int LP           = (P > 1) ? $clog2(P) : 1;
    localparam int DM_GROUPS    = (D_MODEL + P - 1) / P;
    localparam int DFF_GROUPS   = (D_FF + P - 1) / P;
    localparam int X_DEPTH      = SEQ_LEN * DM_GROUPS;
    localparam int H_DEPTH      = SEQ_LEN * DFF_GROUPS;
    localparam int W1_SLICE     = DFF_GROUPS * D_MODEL;
    localparam int W2_SLICE     = DM_GROUPS * D_FF;
    localparam int W1_DEPTH     = NUM_LAYERS * W1_SLICE;
    localparam int W2_DEPTH     = NUM_LAYERS * W2_SLICE;
    localparam int B1_DEPTH     = NUM_LAYERS * DFF_GROUPS;
    localparam int B2_DEPTH     = NUM_LAYERS * DM_GROUPS;
    localparam int AW           = 16;

    // ─── FSM States ─────────────────────────────────────────────────────────
    typedef enum logic [1:0] {
        IDLE,
        FC1_STAGE,
        FC2_STAGE,
        FINISH
    } state_t;

    state_t state;

    // ─── Input X_mid Buffer (packed_row_ram, SEQ_LEN * DM_GROUPS) ───────────
    logic [P-1:0][7:0] x_pack_rdata;
    logic [AW-1:0]     x_pack_raddr;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(X_DEPTH), .ADDR_WIDTH(AW)
    ) u_x_buf (
        .clk,
        .we      (in_row_we && (state == IDLE)),
        .row_addr((state == IDLE && in_row_we) ? in_row_addr : x_pack_raddr),
        .row_in  (in_row_data),
        .row_out (x_pack_rdata)
    );

    // ─── Weights and Biases ROMs ────────────────────────────────────────────
    logic [P-1:0][7:0] w1_rdata, w2_rdata;
    logic [AW-1:0]     w_raddr;

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(W1_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(W1_FILE)
    ) u_w1 (
        .clk, .row_addr(w_raddr), .row_data(w1_rdata)
    );

    packed_row_rom #(
        .ELEMENT_WIDTH(8), .ELEMENTS_PER_ROW(P),
        .NUM_ROWS(W2_DEPTH), .ADDR_WIDTH(AW), .INIT_FILE(W2_FILE)
    ) u_w2 (
        .clk, .row_addr(w_raddr), .row_data(w2_rdata)
    );

    // Biases: 32-bit packed rows indexed by layer_id
    logic signed [P-1:0][31:0] b1_rdata, b2_rdata;
    logic [AW-1:0]             b1_raddr, b2_raddr;

    packed_row_ram #(
        .ELEMENT_WIDTH(32), .P(P), .NUM_ROWS(B1_DEPTH),
        .ADDR_WIDTH(AW), .INIT_FILE(B1_FILE)
    ) u_b1 (
        .clk, .we(1'b0), .row_addr(b1_raddr), .row_in('0), .row_out(b1_rdata)
    );

    packed_row_ram #(
        .ELEMENT_WIDTH(32), .P(P), .NUM_ROWS(B2_DEPTH),
        .ADDR_WIDTH(AW), .INIT_FILE(B2_FILE)
    ) u_b2 (
        .clk, .we(1'b0), .row_addr(b2_raddr), .row_in('0), .row_out(b2_rdata)
    );

    // ─── Intermediate H Buffer (packed rows of INT8, SEQ_LEN * DFF_GROUPS) ───
    logic [AW-1:0]            h_pack_waddr;
    logic                     h_pack_we;
    logic [P-1:0][7:0]        h_pack_wdata;
    logic [P-1:0][7:0]        h_pack_rdata;
    logic [AW-1:0]            h_pack_raddr;

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(H_DEPTH), .ADDR_WIDTH(AW)
    ) u_h_buf (
        .clk,
        .we      (h_pack_we),
        .row_addr(h_pack_we ? h_pack_waddr : h_pack_raddr),
        .row_in  (h_pack_wdata),
        .row_out (h_pack_rdata)
    );

    // ─── Shared matmul_v2 Engine ────────────────────────────────────────────
    logic         mm_start, mm_busy, mm_done;
    logic [15:0]  mm_m, mm_k_dim, mm_n;
    logic signed [7:0] mm_a_data;
    logic [AW-1:0] mm_b_base, mm_b_addr;
    logic [P-1:0][7:0] mm_b_data;
    logic         mm_c_valid;
    logic [15:0]  mm_c_row, mm_c_base;
    logic [P-1:0] mm_c_mask;
    logic signed [P-1:0][31:0] mm_c_data;
    logic [15:0]  mm_a_row, mm_a_col;

    always_comb begin
        if ((layer_id == 1'b1) && (NUM_LAYERS > 1)) begin
            mm_b_base = (state == FC1_STAGE) ? AW'(W1_SLICE) : AW'(W2_SLICE);
        end else begin
            mm_b_base = '0;
        end
    end

    matmul_v2 #(.P(P), .AW(AW), .BW(AW)) u_matmul (
        .clk, .reset, .start(mm_start),
        .m_dim(mm_m), .k_dim(mm_k_dim), .n_dim(mm_n),
        .a_addr(), .a_data(mm_a_data),
        .a_row(mm_a_row), .a_col(mm_a_col), .a_ready(1'b1),
        .b_base(mm_b_base), .b_addr(mm_b_addr), .b_data(mm_b_data),
        .c_group_valid(mm_c_valid), .c_group_row(mm_c_row),
        .c_group_base_col(mm_c_base), .c_group_mask(mm_c_mask),
        .c_group_data(mm_c_data),
        .busy(mm_busy), .done(mm_done)
    );

    // Matrix Dimension Mux
    assign mm_m     = num_rows;
    assign mm_k_dim = (state == FC1_STAGE) ? 16'(D_MODEL) : 16'(D_FF);
    assign mm_n     = (state == FC1_STAGE) ? 16'(D_FF) : 16'(D_MODEL);

    // Input A Muxing. After FC1 the X_mid buffer serves the block's residual add.
    logic [AW-1:0] pp_out_base;
    logic [15:0]   x_col_idx;
    logic [LP-1:0] x_lane_r;
    assign x_col_idx    = mm_a_col;
    assign x_pack_raddr = (state == FC1_STAGE) ? AW'(mm_a_row * DM_GROUPS + (x_col_idx >> LP)) : pp_out_base;
    assign out_x_rdata  = x_pack_rdata;
    always_ff @(posedge clk) x_lane_r <= x_col_idx[LP-1:0];

    logic [15:0]   h_col_idx;
    logic [LP-1:0] h_lane_r;
    assign h_col_idx    = mm_a_col;
    assign h_pack_raddr = (state == FC2_STAGE) ? AW'(mm_a_row * DFF_GROUPS + (h_col_idx >> LP)) : '0;
    always_ff @(posedge clk) h_lane_r <= h_col_idx[LP-1:0];

    always_comb begin
        if (state == FC1_STAGE)
            mm_a_data = x_pack_rdata[x_lane_r];
        else
            mm_a_data = h_pack_rdata[h_lane_r];
    end

    // Weight B Muxing
    assign w_raddr   = mm_b_addr;
    assign mm_b_data = (state == FC1_STAGE) ? w1_rdata : w2_rdata;

    // ─── Bias Addition Pipeline ─────────────────────────────────────────────
    assign b1_raddr = (((layer_id == 1'b1) && (NUM_LAYERS > 1)) ? AW'(DFF_GROUPS) : '0) + AW'(mm_c_base >> LP);
    assign b2_raddr = (((layer_id == 1'b1) && (NUM_LAYERS > 1)) ? AW'(DM_GROUPS)  : '0) + AW'(mm_c_base >> LP);

    logic        d_valid;
    logic [15:0] d_row;
    logic [15:0] d_base;
    logic [P-1:0] d_mask;
    logic signed [P-1:0][31:0] d_data;
    state_t d_state;

    always_ff @(posedge clk) begin
        if (reset) begin
            d_valid <= 1'b0;
            d_state <= IDLE;
        end else begin
            d_valid <= mm_c_valid;
            d_state <= state;
        end
        d_row   <= mm_c_row;
        d_base  <= mm_c_base;
        d_mask  <= mm_c_mask;
        d_data  <= mm_c_data;
    end

    logic signed [P-1:0][31:0] bias_active;
    assign bias_active = (d_state == FC1_STAGE) ? b1_rdata : b2_rdata;

    logic        bias_valid;
    logic [AW-1:0] bias_addr;
    logic [P-1:0] bias_mask;
    logic signed [P-1:0][31:0] biased_data;

    addBias #(.P(P), .AW(AW)) u_bias_add (
        .clk, .reset,
        .in_group_valid(d_valid),
        .in_group_addr (AW'(d_row * ((d_state == FC1_STAGE) ? DFF_GROUPS : DM_GROUPS) + (d_base >> LP))),
        .in_group_mask (d_mask),
        .in_group_acc  (d_data),
        .in_group_bias (bias_active),
        .out_group_valid(bias_valid),
        .out_group_addr (bias_addr),
        .out_group_mask (bias_mask),
        .out_group_data (biased_data)
    );

    // ─── post_proc Requantization ───────────────────────────────────────────
    logic signed [16:0] pp_mult;
    logic [5:0]         pp_shift;
    assign pp_mult  = (d_state == FC1_STAGE) ? FC1_MULT  : FC2_MULT;
    assign pp_shift = (d_state == FC1_STAGE) ? FC1_SHIFT : FC2_SHIFT;

    logic        pp_out_valid, pp_busy;
    logic [P-1:0] pp_out_mask;
    logic signed [P-1:0][7:0]  pp_out_q;

    post_proc #(.P(P), .NW(AW),
               .MULT_IS_ONE(FC1_MULT == 17'sd1 && FC2_MULT == 17'sd1)) u_post (
        .clk, .reset,
        .in_group_valid(bias_valid),
        .in_group_base (bias_addr),
        .in_group_mask (bias_mask),
        .in_group_data (biased_data),
        .mult(pp_mult), .shift(pp_shift),
        .out_group_valid(pp_out_valid),
        .out_group_base (pp_out_base),
        .out_group_mask (pp_out_mask),
        .out_group_raw  (),
        .out_group_q    (pp_out_q),
        .busy(pp_busy)
    );

    // ─── ReLU Activation for FC1 ────────────────────────────────────────────
    logic signed [P-1:0][7:0] relu_out;
    packedRelu #(.ELEMENT_WIDTH(8), .P(P)) u_relu (
        .in_data (pp_out_q),
        .out_data(relu_out)
    );

    // Write FC1 activated outputs to intermediate H buffer
    assign h_pack_we    = pp_out_valid && (state == FC1_STAGE);
    assign h_pack_waddr = pp_out_base;
    assign h_pack_wdata = relu_out;

    // ─── Final Output Wiring for FC2 ────────────────────────────────────────
    assign out_valid    = pp_out_valid && (state == FC2_STAGE);
    assign out_addr     = pp_out_base;
    assign out_mask     = pp_out_mask;
    assign out_data_q   = pp_out_q;

    // ─── Control FSM ────────────────────────────────────────────────────────
    logic mm_finished;

    always_ff @(posedge clk) begin
        if (reset) begin
            state       <= IDLE;
            mm_start    <= 1'b0;
            mm_finished <= 1'b0;
            done        <= 1'b0;
        end else begin
            mm_start <= 1'b0;
            done     <= 1'b0;

            case (state)
                IDLE: begin
                    mm_finished <= 1'b0;
                    if (start) begin
                        state    <= FC1_STAGE;
                        mm_start <= 1'b1;
                    end
                end

                FC1_STAGE: begin
                    if (mm_done)  mm_finished <= 1'b1;
                    if (mm_finished && !mm_busy && !d_valid && !bias_valid && !pp_busy) begin
                        state       <= FC2_STAGE;
                        mm_start    <= 1'b1;
                        mm_finished <= 1'b0;
                    end
                end

                FC2_STAGE: begin
                    if (mm_done)  mm_finished <= 1'b1;
                    if (mm_finished && !mm_busy && !d_valid && !bias_valid && !pp_busy) begin
                        state <= FINISH;
                    end
                end

                FINISH: begin
                    done  <= 1'b1;
                    state <= IDLE;
                end
            endcase
        end
    end

    assign busy = (state != IDLE);

endmodule
