// P-lane fixed-point requantization pipeline (int32 to saturated int8).
module post_proc #(
    parameter int P = 16,
    parameter int NW = 16,
    // Set when every mult the caller can select is 1: the product is then a
    // sign extension and no multiplier is built (Vivado does not fold it).
    parameter bit MULT_IS_ONE = 1'b0
)(
    input logic clk,
    input logic reset,
    input logic in_group_valid,
    input logic [NW-1:0] in_group_base,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][31:0] in_group_data,
    input logic signed [16:0] mult,
    input logic [5:0] shift,
    output logic out_group_valid,
    output logic [NW-1:0] out_group_base,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][31:0] out_group_raw,
    output logic signed [P-1:0][7:0] out_group_q,
    output logic busy
);
    logic s1_valid;
    logic [NW-1:0] s1_base;
    logic [P-1:0] s1_mask;
    logic signed [P-1:0][31:0] s1_data;
    logic s2_valid;
    logic [NW-1:0] s2_base;
    logic [P-1:0] s2_mask;
    logic signed [P-1:0][31:0] s2_data;
    logic signed [P-1:0][47:0] s2_prod;
    logic signed [P-1:0][7:0] s1_q, s2_q;
    logic signed [P-1:0][7:0] q_sat;

    // round half up, arithmetic shift, saturate to int8
    function automatic logic signed [7:0] requant(input logic signed [47:0] prod,
                                                  input logic [5:0] sh);
        logic signed [47:0] rounded, scaled;
        rounded = (sh == 0) ? prod : prod + (48'sd1 <<< (sh - 1'b1));
        scaled  = (sh == 0) ? rounded : (rounded >>> sh);
        if (scaled < -128)     return -8'sd128;
        else if (scaled > 127) return 8'sd127;
        else                   return scaled[7:0];
    endfunction

    always_ff @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
            s2_valid <= 1'b0;
            out_group_valid <= 1'b0;
        end else begin
            s1_valid <= in_group_valid;
            s2_valid <= s1_valid;
            out_group_valid <= s2_valid;
        end
        s1_base <= in_group_base;
        s1_mask <= in_group_mask;
        s2_base <= s1_base;
        s2_mask <= s1_mask;
        out_group_base <= s2_base;
        out_group_mask <= s2_mask;
        for (int lane = 0; lane < P; lane++) begin
            s1_data[lane] <= in_group_data[lane];
            s2_prod[lane] <= $signed(s1_data[lane]) * $signed(mult);
            s2_data[lane] <= s1_data[lane];
            // with MULT_IS_ONE, q is formed at the input and only its 8 bits
            // travel down the pipeline (same latency); the 32-bit data stages
            // remain only where out_group_raw is used
            s1_q[lane] <= requant(48'($signed(in_group_data[lane])), shift);
            s2_q[lane] <= s1_q[lane];
            out_group_raw[lane] <= s2_data[lane];
            // registered with raw, so q matches the group flagged valid
            // even when the input changes on the next cycle
            out_group_q[lane] <= q_sat[lane];
        end
    end

    always @* begin
        for (int lane = 0; lane < P; lane++)
            q_sat[lane] = MULT_IS_ONE ? s2_q[lane] : requant($signed(s2_prod[lane]), shift);
    end

    // synthesis translate_off
    always @(posedge clk)
        if (MULT_IS_ONE && s1_valid && mult != 17'sd1)
            $error("post_proc: MULT_IS_ONE set but mult=%0d", mult);
    // synthesis translate_on

    assign busy = s1_valid | s2_valid | out_group_valid;
endmodule
