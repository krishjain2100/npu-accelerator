// One residual connection of a transformer block: Sum = sat(In + X), written to
// a packed row RAM and read back by the next LayerNorm pass. The caller owns X
// and puts in_addr on its read port, so x_rdata arrives one cycle after in_valid;
// In is delayed one cycle here to line up with it.
module residual_add #(
    parameter int P        = 16,
    parameter int NUM_ROWS = 128,
    parameter int AW       = 16
) (
    input  logic                     clk,
    input  logic                     reset,
    input  logic                     in_valid,
    input  logic [AW-1:0]            in_addr,
    input  logic signed [P-1:0][7:0] in_data,
    input  logic [P-1:0][7:0]        x_rdata,
    input  logic [AW-1:0]            rd_addr,
    output logic [P-1:0][7:0]        rd_data,
    output logic                     busy
);
    logic                     pipe_valid;
    logic [AW-1:0]            pipe_addr;
    logic signed [P-1:0][7:0] pipe_data;
    logic [P-1:0][7:0]        sum;

    always_ff @(posedge clk) begin
        if (reset) pipe_valid <= 1'b0;
        else       pipe_valid <= in_valid;
        pipe_addr <= in_addr;
        pipe_data <= in_data;
    end

    assign busy = pipe_valid;

    sat_add_i8 #(.P(P)) u_add (.a(pipe_data), .b(x_rdata), .y(sum));

    packed_row_ram #(
        .ELEMENT_WIDTH(8), .P(P), .NUM_ROWS(NUM_ROWS), .ADDR_WIDTH(AW)
    ) u_sum_ram (
        .clk,
        .we      (pipe_valid),
        .row_addr(pipe_valid ? pipe_addr : rd_addr),
        .row_in  (sum),
        .row_out (rd_data)
    );
endmodule
