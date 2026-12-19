module packedRelu #(
    parameter int ELEMENT_WIDTH = 8,
    parameter int P = 16
)(
    input logic signed [P-1:0][ELEMENT_WIDTH-1:0] in_data,
    output logic signed [P-1:0][ELEMENT_WIDTH-1:0] out_data
);
    generate
        for (genvar i = 0; i < P; i++) begin : relu_gen
            reluElement #(
                .DATA_WIDTH (ELEMENT_WIDTH)
            ) u_relu (
                .in_data (in_data[i]),
                .out_data (out_data[i])
            );
        end
    endgenerate

endmodule