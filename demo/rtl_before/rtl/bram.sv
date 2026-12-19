// Synchronous single-read-port memory used for activations, biases, and logits.
module bram #(
    parameter int DATA_WIDTH = 8,
    parameter int MEM_DEPTH = 64,
    parameter int ADDR_WIDTH = (MEM_DEPTH > 1) ? $clog2(MEM_DEPTH) : 1,
    parameter INIT_FILE = "",
    parameter MEMORY_STYLE = "block"
) (
    input logic clk,
    input logic we,
    input logic [ADDR_WIDTH-1:0] addr,
    input logic signed [DATA_WIDTH-1:0] data_in,
    output logic signed [DATA_WIDTH-1:0] data_out
);
    (* ram_style = MEMORY_STYLE *)
    logic signed [DATA_WIDTH-1:0] memory [0:MEM_DEPTH-1];

    //either use IP --gui on vivado
    initial begin
        for (int i = 0; i < MEM_DEPTH; i++) memory[i] = '0;
        if (INIT_FILE != "") $readmemh(INIT_FILE, memory);
    end

    always_ff @(posedge clk) begin
        if(we) memory[addr] <= data_in;
        data_out<= memory[addr];
    end
endmodule
