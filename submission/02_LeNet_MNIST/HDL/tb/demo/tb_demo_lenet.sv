`timescale 1ns/1ps
`include "lenet_params.svh"

module tb_demo_lenet;
    parameter ROOT = ".";
    parameter ROM = {ROOT, "/02_LeNet_MNIST/HDL/mem/p8_k5_8_3"};
    parameter INPUT_FILE = {ROOT, "/inputs/lenet/case_1.hex"};

    parameter int NUM_IMG = 4;
    parameter int IMAGE_SLOTS = 3;

    localparam int INPUT_CASE =
        INPUT_FILE == ({ROOT, "/inputs/lenet/case_1.hex"}) ? 1 :
        INPUT_FILE == ({ROOT, "/inputs/lenet/case_2.hex"}) ? 2 :
        INPUT_FILE == ({ROOT, "/inputs/lenet/case_3.hex"}) ? 3 :
        0; // custom/default input file
    localparam int P = 8, IG = `CNN_IN_DEPTH / P, IAW = $clog2(IG);
    localparam int P1R = 14*14, P2R = 5*5*2, C3G = 15, F1G = 11;

    logic clk = 0, reset = 1, start = 0, in_group_we = 0, result_ready = 0;
    always #5 clk = ~clk;

    logic [IAW-1:0] in_group_addr = 0;
    logic [P-1:0] in_group_mask = '1;
    logic signed [P-1:0][7:0] in_group_data = 0;
    logic busy, done, input_ready, result_valid;
    logic [31:0] result_id;
    logic [0:0] out_group_addr = 0, pred_group_addr;
    logic signed [P-1:0][31:0] out_group_data;
    logic [P-1:0] out_group_mask, pred_group_lane;

    lenet #(.P(P), .IMAGE_SLOTS(IMAGE_SLOTS), .K_PAR(5), .C1_K_PAR(5), .C2_K_PAR(8), .C3_K_PAR(3),
        .C1_SHIFT(6), .C2_SHIFT(9), .C3_SHIFT(9), .FC1_SHIFT(9), .OUTPUT_BACKPRESSURE(1),
        .C1_W_FILE({ROM, "/tb_c1_weights.hex"}), .C1_B_FILE({ROM, "/tb_c1_bias.hex"}),
        .C2_W_FILE({ROM, "/tb_c2_weights.hex"}), .C2_B_FILE({ROM, "/tb_c2_bias.hex"}),
        .C3_W_FILE({ROM, "/tb_c3_weights.hex"}), .C3_B_FILE({ROM, "/tb_c3_bias.hex"}),
        .FC1_W_FILE({ROM, "/tb_fc1_weights.hex"}), .FC1_B_FILE({ROM, "/tb_fc1_bias.hex"}),
        .FC2_W_FILE({ROM, "/tb_fc2_weights.hex"}), .FC2_B_FILE({ROM, "/tb_fc2_bias.hex"})
    ) dut (.*);

    // Input batch and dataset labels. Model outputs are computed by the DUT.
    logic [P*8-1:0] image [0:NUM_IMG*IG-1];
    logic [7:0] label [0:NUM_IMG-1];

    int img_in = 0;
    logic [3:0] pred = 0;
    logic correct = 0;

    // Count stage writes and check that pooled output addresses stay ordered.
    int p1_n = 0, p2_n = 0, c3_n = 0, f1_n = 0;
    int p1_bad = 0, p2_bad = 0, errors = 0;
    always @(posedge clk) if (!reset) begin
        if (dut.p1_we) begin
            if (dut.pool1_addr !== p1_n % P1R) p1_bad++;
            p1_n++;
        end
        if (dut.p2_we) begin
            if (dut.pool2_addr !== p2_n % P2R) p2_bad++;
            p2_n++;
        end
        if (dut.c3_pp_valid) begin
            c3_n++;
        end
        if (dut.fc1_we) begin
            f1_n++;
        end
    end

    int cycles = 0, n_correct = 0, first_start = 0;
    int first_latency_cycles = 0, result_gap_cycles = 0, result_cycle = 0;
    int last_result_cycle = 0;
    always @(posedge clk) if (!reset) cycles <= cycles + 1;
    always @(posedge clk) if (cycles > 100000*(NUM_IMG+1)) $fatal(1, "timeout");

    initial begin
        $timeformat(-9, 0, " ns", 0);
        $readmemh(INPUT_FILE, image);
        $readmemh({ROM, "/lenet_label.hex"}, label);
        if (INPUT_CASE == 2) begin
            label[0]=2; label[1]=1; label[2]=0; label[3]=7;
        end else if (INPUT_CASE == 3) begin
            label[0]=1; label[1]=0; label[2]=7; label[3]=2;
        end

        repeat (3) @(negedge clk);
        reset = 0;
        fork
            // host: load each 32x32 image as soon as a slot is free
            for (img_in = 0; img_in < NUM_IMG; img_in++) begin
                while (!input_ready) @(negedge clk);
                for (int g = 0; g < IG; g++) begin
                    @(negedge clk);
                    in_group_we = 1;
                    in_group_addr = g;
                    in_group_data = image[img_in*IG + g];
                end
                @(negedge clk) in_group_we = 0;
                start = 1;
                if (img_in == 0) first_start = cycles;
                @(negedge clk) start = 0;
            end
            // host: read the logits of each finished image
            for (int n = 0; n < NUM_IMG; n++) begin
                logic signed [31:0] got [0:9];
                while (!result_valid) @(negedge clk);
                result_cycle = cycles;
                if (n == 0) first_latency_cycles = cycles - first_start;
                else result_gap_cycles = cycles - last_result_cycle;
                last_result_cycle = cycles;
                for (int g = 0; g < 2; g++) begin
                    out_group_addr = g;
                    #1;
                    for (int l = 0; l < P; l++) if (g*P + l < 10) got[g*P + l] = out_group_data[l];
                end
                out_group_addr = 0;
                pred = pred_group_addr*P + $clog2(pred_group_lane);
                if (result_id !== n) begin
                    errors++;
                end
                correct = (pred == label[n]);
                if (correct) n_correct++;
                @(negedge clk) result_ready = 1;
                @(negedge clk) result_ready = 0;
            end
        join
        repeat (5) @(negedge clk);

        errors += p1_bad + p2_bad;
        if (p1_n != NUM_IMG*P1R || p2_n != NUM_IMG*P2R || c3_n != NUM_IMG*C3G || f1_n != NUM_IMG*F1G) begin
            errors++;
        end
        if (errors != 0) $fatal(1,"FAIL lenet: %0d stream errors", errors);
        $finish;
    end
endmodule
