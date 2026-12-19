module packed_row_ram #(
    parameter int ELEMENT_WIDTH= 8,
    parameter int P = 16,
    parameter int NUM_ROWS=8,
    parameter int ADDR_WIDTH= (NUM_ROWS > 1) ? $clog2(NUM_ROWS) : 1,
    parameter MEMORY_STYLE = "block",
    parameter INIT_FILE= ""
)(    
    input logic clk,
    input logic we,
    input logic [ADDR_WIDTH-1:0] row_addr,
    input logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_in,
    output logic signed [P-1:0][ELEMENT_WIDTH-1:0] row_out
);
    localparam int ROW_WIDTH = ELEMENT_WIDTH * P;
    logic signed [ROW_WIDTH-1:0] packed_row_in;
    logic signed [ROW_WIDTH-1:0] packed_row_out;

    assign packed_row_in = row_in;

    bram #(
        .DATA_WIDTH (ROW_WIDTH),
        .MEM_DEPTH (NUM_ROWS),
        .ADDR_WIDTH (ADDR_WIDTH),
        .INIT_FILE (INIT_FILE),
        .MEMORY_STYLE (MEMORY_STYLE)
    ) myBram (
        .clk (clk),
        .we (we),
        .addr (row_addr),
        .data_in (packed_row_in),
        .data_out (packed_row_out)
    );

    // Element 0 occupies the least-significant ELEMENT_WIDTH bits in the file.
    // This is wiring only: it does not add a register or another clock cycle.
    assign row_out = packed_row_out;

endmodule