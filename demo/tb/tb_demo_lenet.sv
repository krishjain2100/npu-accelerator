`timescale 1ns/1ps
`include "lenet_params.svh"

// demo: trained LeNet-5 on MNIST (lenet, P=8, conv K_PAR 5/8/3).
// streams NUM_IMG real test digits and checks every stage against the
// python integer model as it is written: Pool1, Pool2, Conv3, FC1, logits
// and the predicted class.
module tb_demo_lenet;
    parameter int NUM_IMG = 4;
    parameter int IMAGE_SLOTS = 2;
    parameter ROM = "mem/lenet/trained/p8_k5_8_3";
    parameter REFERENCE_DIR = "mem/demo";
    parameter INPUT_FILE = {REFERENCE_DIR, "/lenet_input.hex"};
    // Set to 0 for Vivado's native Wave window; it does not need a VCD/FST dump.
    parameter bit DUMP_WAVES = 1;
    localparam int P = 8, IG = `CNN_IN_DEPTH / P, IAW = $clog2(IG);
    localparam int P1R = 14*14, P2R = 5*5*2, C3G = 15, F1G = 11, F2G = 2;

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

    // trained data from python/weight_gen/gen_cnn_demo_vectors.py
    logic [P*8-1:0] image [0:NUM_IMG*IG-1];
    logic [6*8-1:0] exp_p1 [0:NUM_IMG*P1R-1];
    logic [8*8-1:0] exp_p2 [0:NUM_IMG*P2R-1];
    logic signed [7:0] exp_c3 [0:NUM_IMG*120-1];
    logic signed [7:0] exp_fc1 [0:NUM_IMG*84-1];
    logic signed [31:0] exp_logit [0:NUM_IMG*10-1];
    logic [7:0] exp_pred [0:NUM_IMG-1];
    logic [7:0] label [0:NUM_IMG-1];

    // readable copies of internal signals for the waveform
    int img_in = 0;
    wire [4:0] tail_state = dut.state;
    wire [31:0] c1_img = dut.image_ids[dut.c1_bank];
    wire [31:0] c2_img = dut.image_ids[dut.c2_bank];
    wire c1_busy = dut.c1_busy, c2_busy = dut.c2_busy, c3_busy = dut.c3_busy;
    wire fc1_busy = dut.fc1_busy, fc2_busy = dut.fc2_busy;
    wire [IMAGE_SLOTS-1:0] allocated = dut.allocated;
    wire c1_c2_overlap = c1_busy && c2_busy;
    wire cross_image_overlap = c1_c2_overlap && (c1_img != c2_img);
    // conv1: output position, kernel row, the 5 window terms and 6 lanes
    wire [4:0] c1_out_x = dut.conv1.out_x, c1_out_y = dut.conv1.out_y;
    wire [2:0] c1_kernel_row = dut.conv1.kernel_y;
    wire c1_mac_en = dut.conv1.u_matmul.s1_v;
    wire c1_mac_first = dut.conv1.u_matmul.s1_first;
    for (genvar t = 0; t < 5; t++) begin : c1_term
        wire [7:0] x = dut.conv1.mm_a_data[t];
    end
    for (genvar l = 0; l < 6; l++) begin : c1_lane
        wire signed [31:0] acc = dut.conv1.u_matmul.acc_flat[l*32 +: 32];
        wire signed [31:0] conv = dut.c1_odata[l];
        wire signed [7:0] relu = dut.c1_relu_data[l];
        wire signed [7:0] pool = dut.p1_in[l];
    end
    wire c1_out_we = dut.c1_we, c1_relu_valid = dut.pp_valid;
    wire p1_we = dut.p1_we;
    wire [7:0] p1_addr = dut.pool1_addr;
    // conv2 reads Pool1 rows only after Conv1 has committed them
    wire [8:0] p1_committed = dut.c2_committed;
    wire [7:0] c2_read_row = dut.conv2.g_line_buf.u_line_buf.row_addr;
    wire c2_read_issue = dut.conv2.g_line_buf.u_line_buf.read_request;
    wire c2_stream_guard = dut.conv2.stream_guard;
    wire c2_waiting = dut.c2_running && c2_stream_guard &&
                      !dut.conv2.g_line_buf.u_line_buf.ready &&
                      !dut.conv2.g_line_buf.u_line_buf.pixel_valid &&
                      !dut.conv2.g_line_buf.u_line_buf.is_padding &&
                      !dut.conv2.g_line_buf.u_line_buf.read_pending &&
                      ({1'b0, c2_read_row} >= p1_committed);
    wire c2_working = dut.c2_running && !c2_waiting;
    wire c2_mac_issue = dut.conv2.mm_a_issue;
    wire [3:0] c2_out_x = dut.conv2.out_x, c2_out_y = dut.conv2.out_y;
    wire p2_we = dut.p2_we;
    wire [5:0] p2_addr = dut.pool2_addr;
    // tail: Conv3 -> FC1 -> FC2
    wire c3_we = dut.c3_pp_valid, fc1_we = dut.fc1_we, fc2_we = dut.fc2_we;
    wire [3:0] c3_addr = dut.c3_pp_addr, fc1_addr = dut.fc1_addr;
    wire [0:0] fc2_addr = dut.fc2_addr;
    wire signed [7:0] c3_lane0 = dut.c3_relu_data[0], fc1_lane0 = dut.fc1_data[0];
    for (genvar c = 0; c < 10; c++) begin : logit
        wire signed [31:0] value = dut.logits_flat[c*32 +: 32];
    end
    wire [3:0] best_class = dut.best_class;
    logic [3:0] pred = 0, true_label = 0;
    logic correct = 0;

    // checkers: each stream is written in image order, so a running count
    // gives the image and the expected address
    int p1_n = 0, p2_n = 0, c3_n = 0, f1_n = 0, f2_n = 0;
    int p1_bad = 0, p2_bad = 0, c3_bad = 0, fc1_bad = 0, logit_bad = 0, errors = 0;
    always @(posedge clk) if (!reset) begin
        if (dut.p1_we) begin
            if (dut.pool1_addr !== p1_n % P1R || dut.p1_in !== exp_p1[p1_n]) p1_bad++;
            p1_n++;
        end
        if (dut.p2_we) begin
            if (dut.pool2_addr !== p2_n % P2R || dut.p2_in !== exp_p2[p2_n]) p2_bad++;
            p2_n++;
        end
        if (dut.c3_pp_valid) begin
            for (int l = 0; l < 8; l++)
                if (dut.c3_relu_data[l] !== exp_c3[(c3_n / C3G)*120 + dut.c3_pp_addr*8 + l]) c3_bad++;
            c3_n++;
        end
        if (dut.fc1_we) begin
            for (int l = 0; l < 8; l++) if (dut.fc1_mask[l])
                if (dut.fc1_data[l] !== exp_fc1[(f1_n / F1G)*84 + dut.fc1_addr*8 + l]) fc1_bad++;
            f1_n++;
        end
        if (dut.fc2_we) begin
            for (int l = 0; l < 5; l++) if (dut.fc2_mask[l])
                if (dut.fc2_raw[l] !== exp_logit[(f2_n / F2G)*10 + dut.fc2_addr*5 + l]) logit_bad++;
            f2_n++;
        end
    end

    string vcd;
    reg [255:0] wave_view;
    int cycles = 0, n_correct = 0, first_start = 0;
    int first_latency_cycles = 0, result_gap_cycles = 0, result_cycle = 0;
    int last_result_cycle = 0;
    always @(posedge clk) if (!reset) cycles <= cycles + 1;
    always @(posedge clk) if (cycles > 100000*(NUM_IMG+1)) $fatal(1, "timeout");

    initial begin
        if (!$value$plusargs("vcd=%s", vcd)) vcd = "../demo/waves/lenet.fst";
        if (DUMP_WAVES && !$test$plusargs("nodump")) begin
            $dumpfile(vcd);
            // Match the selected existing GTKWave view; never dump the DUT hierarchy.
            if (!$value$plusargs("view=%s", wave_view)) wave_view = "pipeline";
            case (wave_view)
                "pipeline": begin
                    $dumpvars(0, clk, in_group_we, start, input_ready,
                                 img_in, allocated, c1_busy, c2_busy,
                                 c2_waiting, c2_working, c1_c2_overlap, cross_image_overlap,
                                 c1_img, c2_img, p1_we, c2_stream_guard,
                                 c2_read_issue, c2_mac_issue, p1_committed, c2_read_row,
                                 c3_busy, fc1_busy, fc2_busy, result_valid,
                                 result_ready, result_id, result_cycle, first_latency_cycles,
                                 result_gap_cycles, best_class, pred,
                                 correct, dut.logits_valid, logit[0].value, logit[1].value,
                                 logit[2].value, logit[3].value, logit[4].value, logit[5].value,
                                 logit[6].value, logit[7].value, logit[8].value, logit[9].value);
                end
                "result": begin
                    $dumpvars(0, clk, tail_state, fc2_we, fc2_addr,
                                 logit[0].value, logit[1].value, logit[2].value, logit[3].value,
                                 logit[4].value, logit[5].value, logit[6].value, logit[7].value,
                                 logit[8].value, logit[9].value, best_class, result_valid,
                                 result_id, pred, true_label,
                                 correct);
                end
                "overview": begin
                    $dumpvars(0, start, input_ready, img_in, allocated,
                                 c1_busy, c1_img, c2_busy, c2_img,
                                 tail_state, c3_busy, fc1_busy, fc2_busy,
                                 result_valid, result_ready, result_id, pred,
                                 true_label, correct, p1_bad,
                                 p2_bad, c3_bad, fc1_bad, logit_bad);
                end
                "streaming": begin
                    $dumpvars(0, c1_busy, c1_img, c1_out_y, p1_committed,
                                 c2_busy, c2_img, c2_read_row, c2_out_y,
                                 p2_we, p2_addr, c3_busy, p1_bad,
                                 p2_bad);
                end
                "conv1": begin
                    $dumpvars(0, clk, c1_busy, c1_out_y, c1_out_x,
                                 c1_kernel_row, c1_term[0].x, c1_term[1].x, c1_term[2].x,
                                 c1_term[3].x, c1_term[4].x, c1_mac_first, c1_lane[0].acc,
                                 c1_lane[1].acc, c1_lane[2].acc, c1_lane[3].acc, c1_lane[4].acc,
                                 c1_lane[5].acc, c1_out_we, c1_lane[0].conv, c1_lane[1].conv,
                                 c1_lane[2].conv);
                end
                "pool1": begin
                    $dumpvars(0, clk, c1_out_y, c1_out_x, c1_out_we,
                                 c1_lane[0].conv, c1_lane[1].conv, c1_lane[2].conv, c1_relu_valid,
                                 c1_lane[0].relu, c1_lane[1].relu, c1_lane[2].relu, p1_we,
                                 p1_addr, c1_lane[0].pool, c1_lane[1].pool, c1_lane[2].pool,
                                 p1_n, p1_bad);
                end
                "tail": begin
                    $dumpvars(0, tail_state, c3_busy, c3_we, c3_addr,
                                 c3_lane0, fc1_busy, fc1_we, fc1_addr,
                                 fc1_lane0, fc2_busy, fc2_we, result_valid,
                                 pred, c3_bad, fc1_bad);
                end
                default: $fatal(1, "Unknown waveform view: %s", wave_view);
            endcase
        end
        $timeformat(-9, 0, " ns", 0);
        $readmemh(INPUT_FILE, image);
        $readmemh({REFERENCE_DIR, "/lenet_pool1.hex"}, exp_p1);
        $readmemh({REFERENCE_DIR, "/lenet_pool2.hex"}, exp_p2);
        $readmemh({REFERENCE_DIR, "/lenet_c3.hex"}, exp_c3);
        $readmemh({REFERENCE_DIR, "/lenet_fc1.hex"}, exp_fc1);
        $readmemh({REFERENCE_DIR, "/lenet_logits.hex"}, exp_logit);
        $readmemh({REFERENCE_DIR, "/lenet_pred.hex"}, exp_pred);
        $readmemh({REFERENCE_DIR, "/lenet_label.hex"}, label);
        $display("lenet demo: trained MNIST LeNet-5, P=%0d, conv K_PAR 5/8/3, %0d images", P, NUM_IMG);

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
                for (int c = 0; c < 10; c++) if (got[c] !== exp_logit[n*10 + c]) begin
                    $display("  ERROR image %0d logit %0d = %0d, expected %0d", n, c, got[c], exp_logit[n*10 + c]);
                    errors++;
                end
                pred = pred_group_addr*P + $clog2(pred_group_lane);
                if (result_id !== n || pred !== exp_pred[n]) begin
                    $display("  ERROR image %0d: result_id %0d, class %0d, expected %0d", n, result_id, pred, exp_pred[n]);
                    errors++;
                end
                true_label = label[n];
                correct = (pred == label[n]);
                if (correct) n_correct++;
                $display("  image %0d: done at cycle %0d (t=%0t), predicted %0d, label %0d, %s",
                         n, cycles, $time, pred, label[n], correct ? "correct" : "WRONG");
                $display("    logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d", got[0], got[1], got[2],
                         got[3], got[4], got[5], got[6], got[7], got[8], got[9]);
                if (n == 0) $display("    first image latency: %0d cycles", first_latency_cycles);
                else $display("    result gap: %0d cycles", result_gap_cycles);
                @(negedge clk) result_ready = 1;
                @(negedge clk) result_ready = 0;
            end
        join
        repeat (5) @(negedge clk);

        errors += p1_bad + p2_bad + c3_bad + fc1_bad + logit_bad;
        if (p1_n != NUM_IMG*P1R || p2_n != NUM_IMG*P2R || c3_n != NUM_IMG*C3G || f1_n != NUM_IMG*F1G) begin
            $display("  ERROR missing writes: pool1 %0d pool2 %0d conv3 %0d fc1 %0d", p1_n, p2_n, c3_n, f1_n);
            errors++;
        end
        $display("mismatches vs python: pool1 %0d/%0d rows, pool2 %0d/%0d rows, conv3 %0d, fc1 %0d, logits %0d",
                 p1_bad, p1_n, p2_bad, p2_n, c3_bad, fc1_bad, logit_bad);
        $display("%0d/%0d images classified correctly, %0d cycles for %0d images", n_correct, NUM_IMG,
                 cycles - first_start, NUM_IMG);
        if (errors == 0) $display("PASS lenet P=%0d, %0d images", P, NUM_IMG);
        else $display("FAIL lenet: %0d errors", errors);
        $finish;
    end
endmodule
