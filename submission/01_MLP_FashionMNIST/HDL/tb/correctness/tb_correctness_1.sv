`timescale 1ns/1ps
`include "mlp_params.svh"

// demo: full trained FashionMNIST MLP (mlp_net, 784 -> 256 -> 128 -> 10).
// runs NUM_IMG real test images back to back and checks h1, h2, the logits
// and the predicted class against the python int8 model.
module tb_correctness_1;
    // Vivado: set ROOT to the absolute path of the submission folder.
    parameter ROOT = ".";
    // Optional external reference package; empty means print outputs for local comparison.
    parameter REFERENCE_ROOT = "";
    parameter INPUT_DIR = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16"};
    parameter REFERENCE_DIR = {REFERENCE_ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16"};
    // Keep ONE INPUT_FILE line active. Compare the printed outputs with local Python.
    parameter INPUT_FILE = {ROOT, "/inputs/mlp/case_1.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/mlp/case_2.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/mlp/case_3.hex"};

    parameter int P = 16;
    parameter int NUM_IMG = 4;
    parameter int M0 = `MLP_M0, S0 = `MLP_S0, M1 = `MLP_M1, S1 = `MLP_S1;
    parameter L0_W = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l0_w_p16.hex"}, L0_B = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l0_b_p16.hex"};
    parameter L1_W = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l1_w_p16.hex"}, L1_B = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l1_b_p16.hex"};
    parameter L2_W = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l2_w_p16.hex"}, L2_B = {ROOT, "/01_MLP_FashionMNIST/HDL/mem/p16/l2_b_p16.hex"};

    localparam bit CHECK_REFERENCE = REFERENCE_ROOT != "";
    localparam int INPUT_CASE =
        INPUT_FILE == ({ROOT, "/inputs/mlp/case_1.hex"}) ? 1 :
        INPUT_FILE == ({ROOT, "/inputs/mlp/case_2.hex"}) ? 2 :
        INPUT_FILE == ({ROOT, "/inputs/mlp/case_3.hex"}) ? 3 :
        0; // custom/default file uses the supplied reference directory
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

    // trained data and Python reference outputs
    logic [7:0] image [0:NUM_IMG*D0-1];
    logic signed [7:0] exp_h1 [0:NUM_IMG*D1-1];
    logic signed [7:0] exp_h2 [0:NUM_IMG*D2-1];
    logic signed [31:0] exp_logit [0:NUM_IMG*D3-1];
    logic [7:0] exp_pred [0:NUM_IMG-1];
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

    // readable copies of internal signals for the waveform
    int img = 0;
    wire [2:0] net_state = dut.state;
    wire l0_start = dut.l0_start, l0_busy = dut.l0_busy, l0_done = dut.l0_done;
    wire l1_start = dut.l1_start, l1_busy = dut.l1_busy, l1_done = dut.l1_done;
    wire l2_start = dut.l2_start, l2_busy = dut.l2_busy, l2_done = dut.l2_done;
    wire [15:0] l0_k = dut.u_layer0.u_matmul.j;
    wire [15:0] l0_neuron = dut.u_layer0.u_matmul.cb;
    wire [15:0] l1_k = dut.u_layer1.u_matmul.j;
    wire [15:0] l1_neuron = dut.u_layer1.u_matmul.cb;
    wire [15:0] l2_k = dut.u_layer2.u_matmul.j;
    wire l0_out_we = dut.l0_out_we, l1_out_we = dut.l1_out_we, l2_out_we = dut.l2_out_we;
    wire [15:0] l0_out_addr = dut.l0_out_addr;
    wire [15:0] l1_out_addr = dut.l1_out_addr;
    wire signed [7:0] h1_0 = dut.l0_out_data[0], h1_1 = dut.l0_out_data[1];
    wire signed [7:0] h2_0 = dut.l1_out_data[0], h2_1 = dut.l1_out_data[1];
    // logits as stored inside mlp_net (written group by group)
    for (genvar c = 0; c < D3; c++) begin : logit
        wire signed [31:0] value = dut.logits_flat[c*32 +: 32];
    end
    logic [3:0] true_label = 0, golden_pred = 0;
    logic result_valid = 0, correct = 0;

    // checker: hidden layers as they stream out, then the logits
    int errors = 0, h1_bad = 0, h2_bad = 0, logit_bad = 0, n_correct = 0;
    int cycles = 0, total_cycles = 0;
    always @(posedge clk) begin
        if (l0_out_we)
            for (int l = 0; l < P; l++) if (dut.l0_out_addr*P + l < D1)
                if (CHECK_REFERENCE && (dut.l0_out_data[l] !== exp_h1[img*D1 + dut.l0_out_addr*P + l])) h1_bad++;
        if (l1_out_we)
            for (int l = 0; l < P; l++) if (dut.l1_out_addr*P + l < D2)
                if (CHECK_REFERENCE && (dut.l1_out_data[l] !== exp_h2[img*D2 + dut.l1_out_addr*P + l])) h2_bad++;
        if (l2_out_we)
            for (int l = 0; l < P; l++) if (dut.l2_out_addr*P + l < D3)
                if (CHECK_REFERENCE && (dut.l2_out_raw[l] !== exp_logit[img*D3 + dut.l2_out_addr*P + l])) logit_bad++;
    end

    string vcd;
    initial begin
        if (!$value$plusargs("vcd=%s", vcd)) vcd = "wave.fst";
        if ($test$plusargs("dump")) begin
            $dumpfile(vcd);
            $dumpvars(0, tb_correctness_1);
        end
        $timeformat(-9, 0, " ns", 0);
        $readmemh(INPUT_FILE, image);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/net_h1.hex"}, exp_h1);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/net_h2.hex"}, exp_h2);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/net_logits.hex"}, exp_logit);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/net_pred.hex"}, exp_pred);
        $readmemh({INPUT_DIR, "/net_label.hex"}, label);
        if (INPUT_CASE != 0) begin
            for (int j=0;j<4;j++) label[j]=label[INPUT_CASE-1];
        end



        $display("mlp net demo: %0d -> %0d -> %0d -> %0d, P=%0d, trained FashionMNIST weights",
                 D0, D1, D2, D3, P);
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
            for (int c = 0; c < D3; c++)
                if (CHECK_REFERENCE && (got_logit[c] !== exp_logit[img*D3 + c])) begin
                    $display("  ERROR image %0d logit %0d = %0d, expected %0d", img, c,
                             got_logit[c], exp_logit[img*D3 + c]);
                    errors++;
                end
            if (CHECK_REFERENCE && (pred_class !== exp_pred[img])) begin
                $display("  ERROR image %0d pred_class %0d, expected %0d", img, pred_class,
                         exp_pred[img]);
                errors++;
            end
            true_label = label[img];
            golden_pred = CHECK_REFERENCE ? exp_pred[img] : 0;
            correct = (pred_class == label[img]);
            result_valid = 1;
            if (pred_class == label[img]) n_correct++;
            $display("  image %0d: %0d cycles (t=%0t) predicted %0d (%s), label %0d (%s), %s",
                     img, cycles, $time, pred_class, name(pred_class), label[img],
                     name(label[img]), (pred_class == label[img]) ? "correct" : "WRONG");
            $display("    logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                     got_logit[0], got_logit[1], got_logit[2], got_logit[3], got_logit[4],
                     got_logit[5], got_logit[6], got_logit[7], got_logit[8], got_logit[9]);
            repeat (4) @(negedge clk);
            result_valid = 0;
        end
        img = NUM_IMG - 1;

        errors += h1_bad + h2_bad + logit_bad;
        if (CHECK_REFERENCE) $display("mismatches vs python: h1 %0d, h2 %0d, logits %0d", h1_bad, h2_bad, logit_bad);
        $display("%0d/%0d images classified correctly", n_correct, NUM_IMG);
        if (errors == 0 && CHECK_REFERENCE)
            $display("PASS mlp net P=%0d, %0d images, %0d cycles per image", P, NUM_IMG,
                     total_cycles / NUM_IMG);
        else if (errors != 0) $fatal(1,"FAIL mlp net: %0d errors", errors);
        $display("HDL_OUTPUT_READY: compare printed logits/tokens with local Python");
        $finish;
    end
endmodule
