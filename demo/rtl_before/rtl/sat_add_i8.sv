// P-lane signed INT8 addition with saturation to [-128, 127].
// Used for the transformer residual connections and token + position embedding.
module sat_add_i8 #(
    parameter int P = 16
) (
    input  logic signed [P-1:0][7:0] a,
    input  logic signed [P-1:0][7:0] b,
    output logic signed [P-1:0][7:0] y
);
    always_comb begin
        for (int l = 0; l < P; l++) begin
            logic signed [8:0] s;
            s = $signed(a[l]) + $signed(b[l]);
            if (s > 9'sd127)       y[l] = 8'sd127;
            else if (s < -9'sd128) y[l] = -8'sd128;
            else                   y[l] = s[7:0];
        end
    end
endmodule
