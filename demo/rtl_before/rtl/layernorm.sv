// ============================================================================
// layernorm.sv
//
// Synthesizable LayerNorm module for INT8 Transformer Encoder.
//
// Computes row-wise mean and variance across the hidden dimension D:
//   1. mu          = sum(x) / D
//   2. var         = sum((x - mu)^2) / D
//   3. rsqrt       = 1 / sqrt((var >> (2 * rsqrt_shift)) + epsilon) via Q8.8 ROM
//   4. norm        = ((x - mu) * rsqrt) >>> rsqrt_shift   [Q8.8]
//   5. scaled      = (norm * gamma) + beta                [Q20.12 with Q3.4 gamma]
//   6. post_proc   : round-half-up, arithmetic right-shift (default >> 8),
//                    saturation to signed INT8 [-128, 127] (output in Q3.4).
// ============================================================================
`timescale 1ns / 1ps

module layernorm #(
    parameter int D          = 64,     // Hidden dimension d
    parameter int P          = D,      // Parallel lanes (the transformer uses P = D)
    parameter int NUM_LAYERS = 2,      // Number of logical layers sharing gamma/beta ROM
    parameter int EPSILON    = 1,      // Epsilon added to variance
    parameter int ROM_DEPTH  = 1024,   // Reciprocal square root ROM depth
    // Requantization parameters for post_proc:
    // SHIFT=8 cancels the Q8.8 (2^8 = 256) scale factor of rsqrt, leaving the
    // Q3.4 scale (16.0) of gamma on the normalized output.
    parameter logic signed [16:0] MULT  = 17'sd1,
    parameter logic        [5:0]  SHIFT = 6'd8,
    // Optional weight files for gamma and beta
    parameter GAMMA_FILE     = "",
    parameter BETA_FILE      = ""
)(
    input  logic                      clk,
    input  logic                      reset,
    input  logic                      start,
    input  logic                      layer_id = 1'b0,

    // Token input vector: D signed INT8 elements
    input  logic signed [P-1:0][7:0]  in_data,

    // Normalized INT8 output vector
    output logic                      out_valid,
    output logic signed [P-1:0][7:0]  out_data,

    output logic                      busy,
    output logic                      done
);

    localparam int ROM_AW = (ROM_DEPTH > 1) ? $clog2(ROM_DEPTH) : 1;
    // Exact datapath widths for INT8 inputs: the mean is within [-128, 127],
    // so x - mean fits 9 bits and a sum of D squares (<= 255^2 each) fits
    // VSUM_W bits. rsqrt_rom holds 256/sqrt(i + EPSILON) <= 256 for
    // EPSILON >= 1, so 9 bits of rsqrt_val are exact.
    localparam int DIFF_W = 9;
    localparam int VSUM_W = 16 + ((D > 1) ? $clog2(D) : 1);
    localparam int RSQ_W  = 9;
    localparam int NORM_W = DIFF_W + RSQ_W + 1;

    initial if (EPSILON < 1) $fatal(1, "layernorm: EPSILON must be >= 1");

    // ─── Learnable parameters ROM / Registers (supports NUM_LAYERS slices) ───
    // Distributed: each lane reads only NUM_LAYERS entries, and a registered read
    // would otherwise be inferred as one block ROM per lane.
    (* rom_style = "distributed" *) logic signed [7:0]  gamma_mem [0:NUM_LAYERS*P-1];
    (* rom_style = "distributed" *) logic signed [31:0] beta_mem  [0:NUM_LAYERS*P-1];

    initial begin
        for (int l = 0; l < NUM_LAYERS; l++) begin
            for (int i = 0; i < P; i++) begin
                gamma_mem[l * P + i] = 8'sd16;  // Default Q3.4 identity scaling (1.0 = 16)
                beta_mem[l * P + i]  = 32'sd0;  // Default zero bias (Q20.12)
            end
        end
        if (GAMMA_FILE != "") $readmemh(GAMMA_FILE, gamma_mem, 0, NUM_LAYERS * P - 1);
        if (BETA_FILE != "")  $readmemh(BETA_FILE,  beta_mem,  0, NUM_LAYERS * P - 1);
    end

    // Selected weights for active layer
    logic active_layer;
    assign active_layer = ((layer_id == 1'b1) && (NUM_LAYERS > 1)) ? 1'b1 : 1'b0;

    logic signed [P-1:0][7:0]  gamma_active;
    logic signed [P-1:0][31:0] beta_active;
    always_comb begin
        for (int i = 0; i < P; i++) begin
            gamma_active[i] = gamma_mem[(active_layer * P) + i];
            beta_active[i]  = beta_mem[(active_layer * P) + i];
        end
    end

    // ─── Reciprocal Square Root ROM ──────────────────────────────────────────
    logic [ROM_AW-1:0] rsqrt_addr;
    logic [15:0]       rsqrt_val;

    rsqrt_rom #(
        .ADDR_WIDTH(ROM_AW),
        .ROM_DEPTH(ROM_DEPTH),
        .EPSILON(EPSILON)
    ) u_rsqrt_rom (
        .clk(clk),
        .addr(rsqrt_addr),
        .rsqrt_out(rsqrt_val)
    );

    // ─── post_proc Requantization Pipeline ───────────────────────────────────
    logic                      pp_in_valid;
    logic [15:0]               pp_in_base;
    logic signed [P-1:0][31:0] pp_in_data;
    logic                      pp_out_valid;
    logic [15:0]               pp_out_base;
    logic signed [P-1:0][7:0]  pp_out_q;
    logic                      pp_busy;

    post_proc #(
        .P(P),
        .NW(16),
        .MULT_IS_ONE(MULT == 17'sd1)
    ) u_post_proc (
        .clk(clk),
        .reset(reset),
        .in_group_valid(pp_in_valid),
        .in_group_base(pp_in_base),
        .in_group_mask('1),
        .in_group_data(pp_in_data),
        .mult(MULT),
        .shift(SHIFT),
        .out_group_valid(pp_out_valid),
        .out_group_base(pp_out_base),
        .out_group_mask(),
        .out_group_raw(),
        .out_group_q(pp_out_q),
        .busy(pp_busy)
    );

    // ─── FSM & Datapath Registers ────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        CALC_MEAN,
        CALC_VAR,
        CALC_ADDR,
        RSQRT_WAIT,
        SCALE_NORM,
        DRAIN_PP
    } state_t;

    state_t state;

    logic signed [P-1:0][7:0]  x_reg;
    logic signed [P-1:0][7:0]  gamma_reg;
    logic signed [P-1:0][31:0] beta_reg;

    logic signed [31:0] mean_val;
    logic signed [P-1:0][DIFF_W-1:0] diff_reg;
    logic [1:0] rsqrt_shift;

    // Row reductions are pairwise trees (log2(D) levels) rather than D-long
    // chains; integer addition is associative, so the sums are unchanged.
    localparam int MSUM_W = 8 + ((D > 1) ? $clog2(D) : 1) + 1;

    // Sum of the active inputs (for the mean)
    logic [P-1:0][7:0]        x_masked;
    logic signed [MSUM_W-1:0] tree_xsum;
    always_comb
        for (int i = 0; i < P; i++) x_masked[i] = (i < D) ? x_reg[i] : 8'd0;
    tree_sum #(.N(P), .IN_W(8), .OUT_W(MSUM_W), .SIGNED(1'b1)) u_xsum (
        .in(x_masked), .sum(tree_xsum)
    );

    // Centered differences and the sum of their squares (for the variance)
    logic signed [P-1:0][DIFF_W-1:0]  lane_d;
    logic        [P-1:0][2*DIFF_W-1:0] lane_sq;
    logic [VSUM_W-1:0]                tree_vsum;
    always_comb begin
        for (int i = 0; i < P; i++) begin
            logic signed [2*DIFF_W-1:0] sq;
            lane_d[i]  = (i < D) ? DIFF_W'($signed(x_reg[i]) - mean_val) : '0;
            sq         = $signed(lane_d[i]) * $signed(lane_d[i]);
            lane_sq[i] = unsigned'(sq);
        end
    end
    tree_sum #(.N(P), .IN_W(2*DIFF_W), .OUT_W(VSUM_W), .SIGNED(1'b0)) u_vsum (
        .in(lane_sq), .sum(tree_vsum)
    );

    logic [VSUM_W-1:0] vsum_reg;

    always_ff @(posedge clk) begin
        if (reset) begin
            state        <= IDLE;
            out_valid    <= 1'b0;
            done         <= 1'b0;
            busy         <= 1'b0;
            pp_in_valid  <= 1'b0;
            pp_in_base   <= '0;
            pp_in_data   <= '0;
            rsqrt_addr   <= '0;
            rsqrt_shift  <= '0;
            mean_val     <= '0;
            diff_reg     <= '0;
            out_data     <= '0;
        end else begin
            out_valid   <= 1'b0;
            done        <= 1'b0;
            pp_in_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy      <= 1'b1;
                        x_reg     <= in_data;
                        gamma_reg <= gamma_active;
                        beta_reg  <= beta_active;
                        state     <= CALC_MEAN;
                    end else begin
                        busy      <= 1'b0;
                    end
                end

                CALC_MEAN: begin
                    // Sum across hidden dimension D, then the INT32 mean
                    mean_val <= $signed(32'(tree_xsum)) / $signed(D);
                    state    <= CALC_VAR;
                end

                CALC_VAR: begin
                    // Centered differences and the sum of their squares
                    diff_reg <= lane_d;
                    vsum_reg <= tree_vsum;
                    state    <= CALC_ADDR;
                end

                CALC_ADDR: begin
                    // Range-shifted address into rsqrt ROM:
                    // 1 / sqrt(4^k * v) = (1 / 2^k) * (1 / sqrt(v))
                    logic signed [31:0] var_val;
                    var_val = signed'(32'(vsum_reg / D));
                    if (var_val < ROM_DEPTH) begin
                        rsqrt_addr  <= (ROM_AW)'(var_val);
                        rsqrt_shift <= 2'd0;
                    end else if ((var_val >>> 2) < ROM_DEPTH) begin
                        rsqrt_addr  <= (ROM_AW)'(var_val >>> 2);
                        rsqrt_shift <= 2'd1;
                    end else if ((var_val >>> 4) < ROM_DEPTH) begin
                        rsqrt_addr  <= (ROM_AW)'(var_val >>> 4);
                        rsqrt_shift <= 2'd2;
                    end else begin
                        rsqrt_addr  <= (ROM_AW)'(ROM_DEPTH - 1);
                        rsqrt_shift <= 2'd2;
                    end

                    state <= RSQRT_WAIT;
                end

                RSQRT_WAIT: begin
                    // Synchronous ROM read completes; proceed to normalization & scaling
                    state <= SCALE_NORM;
                end

                SCALE_NORM: begin
                    // Multiplies centered token vector by Q8.8 rsqrt (adjusted by rsqrt_shift),
                    // then applies Q3.4 gamma and Q20.12 beta
                    pp_in_valid <= 1'b1;
                    pp_in_base  <= 16'd0;

                    for (int i = 0; i < P; i++) begin
                        // Only bits [31:0] are kept, so the scale and bias
                        // can wrap at 32 bits without changing the result.
                        logic signed [NORM_W-1:0] norm_step;
                        norm_step   = ($signed(diff_reg[i]) * $signed({1'b0, rsqrt_val[RSQ_W-1:0]})) >>> rsqrt_shift;
                        pp_in_data[i] <= 32'(norm_step) * 32'($signed(gamma_reg[i])) + $signed(beta_reg[i]);
                    end

                    state <= DRAIN_PP;
                end

                DRAIN_PP: begin
                    if (pp_out_valid) begin
                        out_valid <= 1'b1;
                        out_data  <= pp_out_q;
                        done      <= 1'b1;
                        busy      <= 1'b0;
                        state     <= IDLE;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
