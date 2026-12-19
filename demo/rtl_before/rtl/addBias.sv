// Adds one packed bias vector to one packed accumulator vector.
module addBias #(
    parameter int P = 16,
    parameter int AW = 16
)(
    input logic clk,
    input logic reset,
    input logic in_group_valid,
    input logic [AW-1:0] in_group_addr,
    input logic [P-1:0] in_group_mask,
    input logic signed [P-1:0][31:0] in_group_acc,
    input logic signed [P-1:0][31:0] in_group_bias,
    output logic out_group_valid,
    output logic [AW-1:0] out_group_addr,
    output logic [P-1:0] out_group_mask,
    output logic signed [P-1:0][31:0] out_group_data
);
    always_ff @(posedge clk) begin
        if (reset) out_group_valid <= 1'b0;
        else out_group_valid <= in_group_valid;
        out_group_addr <= in_group_addr;
        out_group_mask <= in_group_mask;
        for (int lane = 0; lane < P; lane++)
            out_group_data[lane] <= in_group_acc[lane] + in_group_bias[lane];
    end
endmodule
