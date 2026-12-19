// ============================================================================
// exp_rom.sv
//
// Exponential ROM Lookup Table for Softmax.
// Maps negative integer differences (s_j - s_max <= 0) to pre-scaled integers
// where 1.0 is represented as 127.
//
// Address is the non-negative magnitude u = s_max - s_j >= 0:
//   u = 0 (diff = 0)  -> round(127 * exp(0))  = 127
//   u = 1 (diff = -1) -> round(127 * exp(-0.125)) = 112
//   u = 2 (diff = -2) -> round(127 * exp(-0.250)) = 99
//   u = 3 (diff = -3) -> round(127 * exp(-0.375)) = 87
//   Each address represents STEP_SIZE score units; the default is 1/8.
//
// Synthesizable, pure SystemVerilog without external IP dependencies.
// Supports both compile-time mathematical initialization and $readmemh.
// ============================================================================
`timescale 1ns / 1ps

module exp_rom #(
    parameter int ADDR_WIDTH = 8,
    parameter int ROM_DEPTH  = 256,
    parameter real SCALE     = 127.0,
    parameter real STEP_SIZE = 0.125, // Fractional fixed-point step (1/8) to avoid delta collapse
    parameter INIT_FILE      = ""
)(
    input  logic                  clk,
    input  logic [ADDR_WIDTH-1:0] addr,
    output logic [7:0]            exp_out
);
    logic [7:0] rom [0:ROM_DEPTH-1];

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, rom);
        end else begin
            for (int i = 0; i < ROM_DEPTH; i++) begin
                real val;
                val = SCALE * $exp(-1.0 * real'(i) * STEP_SIZE);
                rom[i] = 8'($rtoi(val + 0.5));
            end
        end
    end

    always_ff @(posedge clk) begin
        exp_out <= rom[addr];
    end
endmodule
