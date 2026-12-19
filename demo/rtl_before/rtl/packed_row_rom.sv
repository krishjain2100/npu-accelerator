// Read-only memory where each address contains a complete row of elements.
//
// Example: ELEMENTS_PER_ROW=8 and ELEMENT_WIDTH=8 makes every address hold
// one 8-element (64-bit) row. The underlying BRAM still performs one read;
// this wrapper only unpacks that wide word into an easy-to-use array.
module packed_row_rom #(
    parameter int ELEMENT_WIDTH= 8,
    parameter int ELEMENTS_PER_ROW = 8,
    parameter int NUM_ROWS= 8,
    parameter int ADDR_WIDTH= (NUM_ROWS > 1) ? $clog2(NUM_ROWS) : 1,
    parameter MEMORY_STYLE = "block",
    parameter INIT_FILE= ""
) (
    input logic clk,
    input logic [ADDR_WIDTH-1:0] row_addr,
    output logic [ELEMENTS_PER_ROW-1:0][ELEMENT_WIDTH-1:0] row_data
);
    localparam int ROW_WIDTH = ELEMENT_WIDTH * ELEMENTS_PER_ROW;
    logic signed [ROW_WIDTH-1:0] packed_row;

    bram #(
        .DATA_WIDTH (ROW_WIDTH),
        .MEM_DEPTH (NUM_ROWS),
        .ADDR_WIDTH (ADDR_WIDTH),
        .INIT_FILE (INIT_FILE),
        .MEMORY_STYLE (MEMORY_STYLE)
    ) myBram (
        .clk (clk),
        .we (1'b0),
        .addr (row_addr),
        .data_in ('0),
        .data_out (packed_row)
    );

    // Element 0 occupies the least-significant ELEMENT_WIDTH bits in the file.
    // This is wiring only: it does not add a register or another clock cycle.
    assign row_data = packed_row;
endmodule
