`timescale 1ns/1ps
`include "mlp_params.svh"

module tb_demo_mlp_net;
    parameter ROOT = ".";
    parameter INPUT_DIR = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16"};
    parameter INPUT_FILE = {ROOT, "/inputs/mlp/case_1.hex"};

    parameter int P = 16;
    parameter int NUM_IMG = 4;
    parameter int M0 = `MLP_M0, S0 = `MLP_S0, M1 = `MLP_M1, S1 = `MLP_S1;
    parameter L0_W = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l0_w_p16.hex"}, L0_B = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l0_b_p16.hex"};
    parameter L1_W = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l1_w_p16.hex"}, L1_B = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l1_b_p16.hex"};
    parameter L2_W = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l2_w_p16.hex"}, L2_B = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l2_b_p16.hex"};

    localparam int INPUT_CASE =
        INPUT_FILE == ({ROOT, "/inputs/mlp/case_1.hex"}) ? 1 :
        INPUT_FILE == ({ROOT, "/inputs/mlp/case_2.hex"}) ? 2 :
        INPUT_FILE == ({ROOT, "/inputs/mlp/case_3.hex"}) ? 3 :
        0; // custom input file
    localparam int D0 = `MLP_D0, D1 = `MLP_D1, D2 = `MLP_D2, D3 = `MLP_D3;
    localparam int IG = (D0 + P - 1) / P, OG = (D3 + P - 1) / P;
    localparam int IAW = (IG > 1) ? $clog2(IG) : 1, OAW = (OG > 1) ? $clog2(OG) : 1;

    logic clk = 0, reset = 1, start = 0, in_group_we = 0;
    always #5 clk = ~clk;

    logic [IAW-1:0] in_group_addr = 0;
    logic [P-1:0] in_group_mask = 0;
    logic signed [P-1:0][7:0] in_group_data = 0;
    logic busy, done;
    logic [OAW-1:0] out_group_addr = 0;
    logic signed [P-1:0][31:0] out_group_data;
    logic [P-1:0] out_group_mask;
    logic [3:0] pred_class;

    mlp_net #(
        .P(P), .L0_MULT(M0), .L0_SHIFT(S0), .L1_MULT(M1), .L1_SHIFT(S1),
        .L0_W_FILE(L0_W), .L0_B_FILE(L0_B),
        .L1_W_FILE(L1_W), .L1_B_FILE(L1_B),
        .L2_W_FILE(L2_W), .L2_B_FILE(L2_B)
    ) dut (.*);

    // Trained input batch and labels.
    logic [7:0] image [0:NUM_IMG*D0-1];
    logic [7:0] label [0:NUM_IMG-1];
    logic signed [31:0] got_logit [0:D3-1];

    function automatic string name(input int c);
        case (c)
            0: return "T-shirt/top";  1: return "Trouser";   2: return "Pullover";
            3: return "Dress";        4: return "Coat";      5: return "Sandal";
            6: return "Shirt";        7: return "Sneaker";   8: return "Bag";
            default: return "Ankle boot";
        endcase
    endfunction

    int img = 0;
    int n_correct = 0;
    int cycles = 0, total_cycles = 0;

    initial begin
        $timeformat(-9, 0, " ns", 0);
        $readmemh(INPUT_FILE, image);
        $readmemh({INPUT_DIR, "/net_label.hex"}, label);
        if (INPUT_CASE != 0) begin
            for (int j=0;j<4;j++) label[j]=label[INPUT_CASE-1];
        end

        repeat (3) @(negedge clk);
        reset = 0;

        for (img = 0; img < NUM_IMG; img++) begin
            // load the 28x28 image (int8 pixels), P per word
            for (int g = 0; g < IG; g++) begin
                @(negedge clk);
                in_group_we = 1;
                in_group_addr = g;
                for (int l = 0; l < P; l++) begin
                    in_group_data[l] = (g*P + l < D0) ? image[img*D0 + g*P + l] : 0;
                    in_group_mask[l] = (g*P + l < D0);
                end
            end
            @(negedge clk) in_group_we = 0;
            start = 1;
            @(negedge clk) start = 0;
            cycles = 0;
            while (!done) begin
                @(negedge clk);
                cycles++;
                if (cycles > 200000) $fatal(1, "timeout");
            end
            total_cycles += cycles;

            // read the logits back through the output port, one group at a time
            for (int g = 0; g < OG; g++) begin
                out_group_addr = g;
                #1;
                for (int l = 0; l < P; l++)
                    if (g*P + l < D3) got_logit[g*P + l] = out_group_data[l];
            end
            out_group_addr = 0;
            if (pred_class == label[img]) n_correct++;
            repeat (4) @(negedge clk);
        end
        img = NUM_IMG - 1;

        $finish;
    end
endmodule
