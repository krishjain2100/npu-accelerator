module reluElement #(
    parameter int DATA_WIDTH = 8
)(
    input logic signed [DATA_WIDTH-1:0] in_data,
    output logic signed [DATA_WIDTH-1:0] out_data
);
    assign out_data = in_data[DATA_WIDTH-1] ? '0 : in_data;

endmodule