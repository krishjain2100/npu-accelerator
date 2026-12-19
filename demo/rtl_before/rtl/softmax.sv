// ============================================================================
// softmax.sv
//
// Synthesizable Softmax module for INT8 Transformer Encoder.
//
// Operates on row-wise attention score vectors:
//   Step 1 (Numerical Stability):
//     Finds row maximum s_max (registered max tree) and subtracts:
//     delta_s = s_j - s_max <= 0.
//   Step 2 (Exponentials):
//     Maps negative integer indices to pre-scaled integers using an exponential
//     ROM lookup table (exp_rom) where 1.0 is represented as 127.
//   Step 3 (Summation & Division):
//     Sums the exponents with an adder tree, then divides (e_j << 15) by the
//     sum with an iterative restoring divider (DIV_CYCLES cycles, an equal
//     share of the quotient bits per cycle; exactly floor division), and
//     passes the quotients into post_proc.sv for INT8 requantization and
//     saturation.
//
// Widths:
//   - Inputs: SCORE_WIDTH-bit signed scores; outputs: signed INT8.
//   - The exponent sum and the divider are sized to their exact ranges
//     (SUM_W, NUM_W, QUO_W below), not to 32 bits.
//   - Routes through post_proc.sv for round-half-up, right-shift, and saturation.
//   - Pure, synthesizable SystemVerilog without external IP dependencies.
// ============================================================================
`timescale 1ns / 1ps

module softmax #(
    parameter int P               = 16,     // Parallel lanes (vector length)
    parameter int SCORE_WIDTH     = 8,      // Input score bitwidth (default signed INT8)
    parameter int EXP_ROM_DEPTH   = 256,    // Depth of exponential lookup table
    parameter real EXP_STEP_SIZE  = 0.125,  // Score LSB represented by one ROM address
    parameter int DIV_SCALE_BITS  = 15,     // Fixed-point division scale (1.0 = 2^15 = 32768)
    parameter int DIV_CYCLES      = 4,      // Cycles per division (quotient bits split evenly)
    // post_proc requantization parameters:
    // MULT=127 and SHIFT=15 scale (quotient * 127) >>> 15 to INT8 [0, 127]
    parameter logic signed [16:0] MULT  = 17'sd127,
    parameter logic        [5:0]  SHIFT = 6'd15,
    parameter EXP_INIT_FILE       = ""
)(
    input  logic                                clk,
    input  logic                                reset,
    input  logic                                start,

    // Row-wise attention scores input
    input  logic signed [P-1:0][SCORE_WIDTH-1:0] in_data,
    input  logic [P-1:0]                        in_mask,

    // Normalized INT8 probability outputs
    output logic                                out_valid,
    output logic [P-1:0]                        out_mask,
    output logic signed [P-1:0][7:0]            out_data,

    output logic                                busy,
    output logic                                done
);

    localparam int EXP_AW = (EXP_ROM_DEPTH > 1) ? $clog2(EXP_ROM_DEPTH) : 1;
    // Exact divider widths: the sum of P 8-bit exponents, the exponent shifted
    // by DIV_SCALE_BITS, and a quotient <= 2^DIV_SCALE_BITS (sum >= each term)
    localparam int SUM_W = $clog2(P * 255 + 1);
    localparam int NUM_W = 8 + DIV_SCALE_BITS;
    localparam int QUO_W = DIV_SCALE_BITS + 1;
    // Iterative divider: DIV_STEPS long-division steps per cycle. The
    // numerator is padded to NUM_PW bits; leading zeros do not change the
    // quotient, which always fits QUO_W bits.
    localparam int DIV_STEPS = (NUM_W + DIV_CYCLES - 1) / DIV_CYCLES;
    localparam int NUM_PW    = DIV_STEPS * DIV_CYCLES;
    localparam int REM_W     = SUM_W + 1;
    localparam int DCNT_W    = (DIV_CYCLES > 1) ? $clog2(DIV_CYCLES) : 1;

    // ─── Parallel Exponential ROM Lookup Tables ─────────────────────────────
    logic [P-1:0][EXP_AW-1:0] exp_rom_addr;
    logic [P-1:0][7:0]        exp_rom_out;

    generate
        for (genvar lane = 0; lane < P; lane++) begin : gen_exp_rom
            exp_rom #(
                .ADDR_WIDTH(EXP_AW),
                .ROM_DEPTH(EXP_ROM_DEPTH),
                .SCALE(127.0),
                .STEP_SIZE(EXP_STEP_SIZE),
                .INIT_FILE(EXP_INIT_FILE)
            ) u_exp_lut (
                .clk(clk),
                .addr(exp_rom_addr[lane]),
                .exp_out(exp_rom_out[lane])
            );
        end
    endgenerate

    // ─── post_proc Requantization Pipeline ───────────────────────────────────
    logic                      pp_in_valid;
    logic [15:0]               pp_in_base;
    logic [P-1:0]              pp_in_mask;
    logic signed [P-1:0][31:0] pp_in_data;
    logic                      pp_out_valid;
    logic [15:0]               pp_out_base;
    logic [P-1:0]              pp_out_mask;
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
        .in_group_mask(pp_in_mask),
        .in_group_data(pp_in_data),
        .mult(MULT),
        .shift(SHIFT),
        .out_group_valid(pp_out_valid),
        .out_group_base(pp_out_base),
        .out_group_mask(pp_out_mask),
        .out_group_raw(),
        .out_group_q(pp_out_q),
        .busy(pp_busy)
    );

    // ─── FSM & Datapath ──────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        IDLE,
        STEP1_MAX,
        STEP1_MAX_SUB,
        STEP2_EXP_WAIT,
        STEP3_SUM,
        STEP3_DIVIDE,
        DRAIN_PP
    } state_t;

    state_t state;

    logic signed [P-1:0][SCORE_WIDTH-1:0] s_reg;
    logic [P-1:0]                         mask_reg;
    logic [SUM_W-1:0]                     exp_sum;

    // ─── Iterative restoring divider state, one lane per score ──────────────
    logic [P-1:0][NUM_PW-1:0] div_num;   // numerator bits not yet brought down (MSB first)
    logic [P-1:0][REM_W-1:0]  div_rem;
    logic [P-1:0][QUO_W-1:0]  div_q;
    logic [DCNT_W-1:0]        div_cnt;
    logic [P-1:0][NUM_PW-1:0] nx_num;
    logic [P-1:0][REM_W-1:0]  nx_rem;
    logic [P-1:0][QUO_W-1:0]  nx_q;

    // DIV_STEPS steps of long division: bring down a bit, subtract if it fits.
    // The remainder stays below exp_sum, so it fits SUM_W bits before each shift.
    always_comb begin
        for (int j = 0; j < P; j++) begin
            logic [NUM_PW-1:0] nm;
            logic [REM_W-1:0]  r;
            logic [QUO_W-1:0]  q;
            nm = div_num[j];
            r  = div_rem[j];
            q  = div_q[j];
            for (int t = 0; t < DIV_STEPS; t++) begin
                r  = {r[REM_W-2:0], nm[NUM_PW-1]};
                nm = nm << 1;
                if (r >= REM_W'(exp_sum)) begin
                    r = r - REM_W'(exp_sum);
                    q = {q[QUO_W-2:0], 1'b1};
                end else begin
                    q = {q[QUO_W-2:0], 1'b0};
                end
            end
            nx_num[j] = nm;
            nx_rem[j] = r;
            nx_q[j]   = q;
        end
    end
    logic signed [SCORE_WIDTH-1:0]        max_reg;

    // Reductions are pairwise trees (log2(P) levels) rather than P-long chains.
    // Max over the active lanes; masked lanes never win.
    logic signed [SCORE_WIDTH-1:0] max_val;
    logic                          max_ok;
    logic signed [SCORE_WIDTH-1:0] tree_max;
    tree_argmax #(.N(P), .W(SCORE_WIDTH)) u_max (
        .val(s_reg), .ok(mask_reg), .max_val(max_val), .max_idx(), .max_ok(max_ok)
    );
    assign tree_max = max_ok ? max_val : '0;

    // Sum of the active lanes' exponents
    logic [P-1:0][7:0] exp_masked;
    logic [SUM_W-1:0]  tree_sum_out;
    always_comb
        for (int j = 0; j < P; j++) exp_masked[j] = mask_reg[j] ? exp_rom_out[j] : 8'd0;
    tree_sum #(.N(P), .IN_W(8), .OUT_W(SUM_W), .SIGNED(1'b0)) u_sum (
        .in(exp_masked), .sum(tree_sum_out)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            state         <= IDLE;
            out_valid     <= 1'b0;
            done          <= 1'b0;
            busy          <= 1'b0;
            pp_in_valid   <= 1'b0;
            pp_in_base    <= '0;
            pp_in_mask    <= '0;
            pp_in_data    <= '0;
            exp_rom_addr  <= '0;
            s_reg         <= '0;
            mask_reg      <= '0;
            exp_sum       <= '0;
            div_cnt       <= '0;
            out_mask      <= '0;
            out_data      <= '0;
        end else begin
            out_valid   <= 1'b0;
            done        <= 1'b0;
            pp_in_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy     <= 1'b1;
                        s_reg    <= in_data;
                        mask_reg <= in_mask;
                        state    <= STEP1_MAX;
                    end else begin
                        busy     <= 1'b0;
                    end
                end

                STEP1_MAX: begin
                    // Step 1a: maximum across active lanes for numerical stability
                    max_reg <= tree_max;
                    state   <= STEP1_MAX_SUB;
                end

                STEP1_MAX_SUB: begin
                    // Address into exp_rom: non-negative magnitude u = s_max - s_j >= 0.
                    // A masked lane's exponent is ignored (exp_masked), so its address
                    // does not matter.
                    for (int j = 0; j < P; j++) begin
                        logic signed [SCORE_WIDTH:0] diff;
                        diff = $signed(max_reg) - $signed(s_reg[j]);
                        if (diff < EXP_ROM_DEPTH)
                            exp_rom_addr[j] <= (EXP_AW)'(diff);
                        else
                            exp_rom_addr[j] <= (EXP_AW)'(EXP_ROM_DEPTH - 1);
                    end

                    state <= STEP2_EXP_WAIT;
                end

                STEP2_EXP_WAIT: begin
                    // Wait for synchronous ROM lookup to produce exponent values
                    state <= STEP3_SUM;
                end

                STEP3_SUM: begin
                    // Step 3 (Summation): register the tree sum and load the
                    // divider with the numerators e_j << DIV_SCALE_BITS
                    for (int j = 0; j < P; j++)
                        div_num[j] <= NUM_PW'(exp_masked[j]) << DIV_SCALE_BITS;
                    div_rem <= '0;
                    div_q   <= '0;
                    div_cnt <= '0;
                    exp_sum <= tree_sum_out;
                    state   <= STEP3_DIVIDE;
                end

                STEP3_DIVIDE: begin
                    // Step 3 (Division): DIV_STEPS quotient bits per cycle; after
                    // DIV_CYCLES cycles pass the quotients to post_proc
                    div_num <= nx_num;
                    div_rem <= nx_rem;
                    div_q   <= nx_q;
                    div_cnt <= div_cnt + 1'b1;
                    if (div_cnt == DCNT_W'(DIV_CYCLES - 1)) begin
                        pp_in_valid <= 1'b1;
                        pp_in_base  <= 16'd0;
                        pp_in_mask  <= mask_reg;
                        for (int j = 0; j < P; j++)
                            pp_in_data[j] <= (mask_reg[j] && (exp_sum > 0)) ? 32'(nx_q[j]) : 32'sd0;
                        state <= DRAIN_PP;
                    end
                end

                DRAIN_PP: begin
                    if (pp_out_valid) begin
                        out_valid <= 1'b1;
                        out_mask  <= pp_out_mask;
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
