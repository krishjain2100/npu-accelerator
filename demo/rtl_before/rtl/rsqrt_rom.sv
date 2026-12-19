// ============================================================================
// rsqrt_rom.sv
//
// Reciprocal Square Root ROM Lookup Table for LayerNorm.
// Computes / looks up 1 / sqrt(variance + epsilon) in Q8.8 fixed-point format.
//
// Output format:
//   Q8.8 unsigned/positive fixed-point (16 bits):
//   - 8 integer bits, 8 fractional bits
//   - 1.0 is represented as 16'd256 (16'h0100)
//
// Synthesizable, pure SystemVerilog without external IP dependencies.
// Supports both compile-time mathematical initialization and $readmemh.
// ============================================================================
`timescale 1ns / 1ps

module rsqrt_rom #(
    parameter int ADDR_WIDTH = 10,
    parameter int ROM_DEPTH  = 1024,
    parameter int EPSILON    = 1,
    parameter INIT_FILE      = ""
)(
    input  logic                  clk,
    input  logic [ADDR_WIDTH-1:0] addr,
    output logic [15:0]           rsqrt_out
);
    logic [15:0] rom [0:ROM_DEPTH-1];

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, rom);
        end else begin
            for (int i = 0; i < ROM_DEPTH; i++) begin
                real val;
                // Compute 256.0 / sqrt(i + EPSILON) in Q8.8 (1.0 = 256)
                val = 256.0 / $sqrt(real'(i + EPSILON));
                rom[i] = 16'($rtoi(val + 0.5));
            end
        end
    end

    always_ff @(posedge clk) begin
        rsqrt_out <= rom[addr];
    end
endmodule
