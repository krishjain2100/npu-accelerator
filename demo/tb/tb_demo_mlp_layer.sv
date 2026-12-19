`timescale 1ns/1ps
`include "mlp_params.svh"

// demo: one trained MLP layer (mlp_core) = FC2 of the FashionMNIST MLP.
// input  = real FC1 outputs h1 (256 int8) of NUM_IMG test images
// output = h2 = relu(requant(h1 x W2^T + b2)), 128 int8, checked against python
module tb_demo_mlp_layer;
    parameter int P = 16;
    parameter int NUM_IMG = 4;
    parameter int M1 = `MLP_M1, S1 = `MLP_S1;
    // trained FC2 weights packed for this P (run_demo.sh sets them)
    parameter W_FILE = "mem/demo/l1_w_p16.hex";
    parameter B_FILE = "mem/demo/l1_b_p16.hex";
    localparam int IN_DIM = `MLP_D1, OUT_DIM = `MLP_D2;
    localparam int IG = (IN_DIM + P - 1) / P, OG = (OUT_DIM + P - 1) / P;
    localparam int IAW = (IG > 1) ? $clog2(IG) : 1, OAW = (OG > 1) ? $clog2(OG) : 1;

    logic clk = 0, reset = 1, start = 0, in_group_we = 0;
    always #5 clk = ~clk;

    logic [IAW-1:0] in_group_addr = 0;
    logic [P-1:0] in_group_mask = 0;
    logic signed [P-1:0][7:0] in_group_data = 0;
    logic busy, done, out_group_we;
    logic [OAW-1:0] out_group_addr;
    logic [P-1:0] out_group_mask;
    logic signed [P-1:0][31:0] out_group_raw;
    logic signed [P-1:0][7:0] out_group_data;

    mlp_core #(
        .IN_DIM(IN_DIM), .OUT_DIM(OUT_DIM), .P(P), .RELU(1'b1),
        .MULT(17'(M1)), .SHIFT(6'(S1)),
        .W_FILE(W_FILE), .B_FILE(B_FILE)
    ) dut (.*);

    // trained data from python/weight_gen/gen_demo_vectors.py
    logic signed [7:0] h1 [0:NUM_IMG*IN_DIM-1];
    logic signed [31:0] exp_raw [0:NUM_IMG*OUT_DIM-1];
    logic signed [7:0] exp_out [0:NUM_IMG*OUT_DIM-1];

    // readable copies of internal signals for the waveform
    int img = 0;
    wire [1:0] mm_state = dut.u_matmul.state;  // 0 idle, 1 row, 2 issue, 3 flush
    wire [15:0] k_step = dut.u_matmul.j;
    wire [15:0] neuron_base = dut.u_matmul.cb;
    wire signed [7:0] mac_x = dut.u_matmul.s1_x;
    wire mac_en = dut.u_matmul.s1_v;
    wire mac_first = dut.u_matmul.s1_first;
    wire mm_group_valid = dut.mm_group_valid;
    wire bias_valid = dut.bias_valid;
    for (genvar l = 0; l < P; l++) begin : lane
        wire signed [7:0] in = in_group_data[l];
        wire signed [7:0] w = dut.weight_data[l];
        wire signed [31:0] acc = dut.u_matmul.acc_flat[l*32 +: 32];
        wire signed [31:0] bias = dut.bias_data[l];
        wire signed [31:0] biased = dut.biased_data[l];
        wire signed [31:0] raw = out_group_raw[l];
        wire signed [7:0] out = out_group_data[l];
        // held from the last output write, so both line up in the waveform
        logic signed [7:0] written = 0, expected = 0;
        always @(posedge clk) if (out_group_we) begin
            written <= out_group_data[l];
            expected <= exp_out[img*OUT_DIM + out_group_addr*P + l];
        end
    end

    // checker: every output group against python
    int errors = 0, checked = 0, cycles = 0, total_cycles = 0;
    logic group_ok = 0;
    always @(posedge clk) begin
        if (out_group_we) begin
            int idx;
            group_ok <= 1;
            for (int l = 0; l < P; l++) if (out_group_mask[l]) begin
                idx = img*OUT_DIM + out_group_addr*P + l;
                if (out_group_raw[l] !== exp_raw[idx] || out_group_data[l] !== exp_out[idx]) begin
                    $display("  ERROR img %0d neuron %0d: raw %0d q %0d, expected raw %0d q %0d",
                             img, out_group_addr*P + l, out_group_raw[l], out_group_data[l],
                             exp_raw[idx], exp_out[idx]);
                    errors++;
                    group_ok <= 0;
                end
                checked++;
            end
        end
    end

    string vcd;
    initial begin
        if (!$value$plusargs("vcd=%s", vcd)) vcd = "../demo/waves/mlp_layer.vcd";
        if (!$test$plusargs("nodump")) begin
            $dumpfile(vcd);
            $dumpvars(0, tb_demo_mlp_layer);
        end
        $timeformat(-9, 0, " ns", 0);
        $readmemh("mem/demo/fc2_in.hex", h1);
        $readmemh("mem/demo/fc2_raw.hex", exp_raw);
        $readmemh("mem/demo/fc2_out.hex", exp_out);

        $display("mlp layer demo: FC2 %0d -> %0d, P=%0d, requant M=%0d S=%0d + ReLU",
                 IN_DIM, OUT_DIM, P, `MLP_M1, `MLP_S1);
        repeat (3) @(negedge clk);
        reset = 0;

        for (img = 0; img < NUM_IMG; img++) begin
            // write h1 into the layer's input ram, P values per word
            for (int g = 0; g < IG; g++) begin
                @(negedge clk);
                in_group_we = 1;
                in_group_addr = g;
                for (int l = 0; l < P; l++) begin
                    in_group_data[l] = (g*P + l < IN_DIM) ? h1[img*IN_DIM + g*P + l] : 0;
                    in_group_mask[l] = (g*P + l < IN_DIM);
                end
            end
            @(negedge clk) in_group_we = 0;
            start = 1;
            @(negedge clk) start = 0;
            cycles = 0;
            while (!done) begin
                @(negedge clk);
                cycles++;
                if (cycles > 100000) $fatal(1, "timeout");
            end
            total_cycles += cycles;
            $display("  image %0d done in %0d cycles (t=%0t), h2[0:7] = %0d %0d %0d %0d %0d %0d %0d %0d",
                     img, cycles, $time, exp_out[img*OUT_DIM], exp_out[img*OUT_DIM+1],
                     exp_out[img*OUT_DIM+2], exp_out[img*OUT_DIM+3], exp_out[img*OUT_DIM+4],
                     exp_out[img*OUT_DIM+5], exp_out[img*OUT_DIM+6], exp_out[img*OUT_DIM+7]);
            repeat (4) @(negedge clk);
        end
        img = NUM_IMG - 1;

        $display("%0d/%0d neurons match python (raw int32 and int8 after requant + ReLU)",
                 checked - errors, NUM_IMG*OUT_DIM);
        if (errors == 0 && checked == NUM_IMG*OUT_DIM)
            $display("PASS mlp layer P=%0d, %0d images, %0d cycles per image", P, NUM_IMG,
                     total_cycles / NUM_IMG);
        else $display("FAIL mlp layer: %0d errors, %0d checked", errors, checked);
        $finish;
    end
endmodule
