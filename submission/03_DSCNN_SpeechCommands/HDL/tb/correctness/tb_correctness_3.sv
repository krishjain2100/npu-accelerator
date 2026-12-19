`timescale 1ns/1ps
module tb_correctness_3 #(
    // Vivado: set ROOT to the absolute path of the submission folder.
    parameter ROOT = ".",
    // Optional external reference package; empty means print outputs for local comparison.
    parameter REFERENCE_ROOT = "",
    parameter REFERENCE_DIR = {REFERENCE_ROOT, "/03_DSCNN_SpeechCommands/HDL/mem/p8"},
    parameter ROM_DIR = {ROOT, "/03_DSCNN_SpeechCommands/HDL/mem/p8"},
    // Keep ONE INPUT_FILE line active. Compare the printed outputs with local Python.
    parameter INPUT_FILE = {ROOT, "/inputs/audio/case_1.hex"},
    // parameter INPUT_FILE = {ROOT, "/inputs/audio/case_2.hex"},
    // parameter INPUT_FILE = {ROOT, "/inputs/audio/case_3.hex"},

    parameter int P = 8,
    parameter int K_PAR = 16,
    parameter int IMAGE_SLOTS = 3,
    parameter int IMAGES = 4,
    parameter int STALL = 1,
    parameter int RESET_MID = 1,
    parameter int S0=8, S1=5, S2=7, S3=6, S4=7, S5=5, S6=7, S7=6, S8=7
);
    localparam bit CHECK_REFERENCE = REFERENCE_ROOT != "";
    localparam int INPUT_CASE =
        INPUT_FILE == ({ROOT, "/inputs/audio/case_1.hex"}) ? 1 :
        INPUT_FILE == ({ROOT, "/inputs/audio/case_2.hex"}) ? 2 :
        INPUT_FILE == ({ROOT, "/inputs/audio/case_3.hex"}) ? 3 :
        0; // custom/default file uses the supplied reference directory

    localparam int INPUT_GROUPS = (490+P-1)/P;
    localparam int INPUT_AW = (INPUT_GROUPS>1) ? $clog2(INPUT_GROUPS) : 1;
    localparam int OUTPUT_GROUPS = (12+P-1)/P;
    localparam int OUTPUT_AW = (OUTPUT_GROUPS>1) ? $clog2(OUTPUT_GROUPS) : 1;
    localparam int FEATURE_GROUPS = (64+P-1)/P;
    localparam int FEATURE_ROWS = 125*FEATURE_GROUPS;

    logic clk=0, reset=1, start=0, in_group_we=0, result_ready=0;
    logic [INPUT_AW-1:0] in_group_addr=0;
    logic [OUTPUT_AW-1:0] out_group_addr=0;
    logic [P-1:0] in_group_mask='1, out_group_mask;
    logic signed [P-1:0][7:0] in_group_data=0;
    logic signed [P-1:0][31:0] out_group_data;
    logic [3:0] pred_class;
    logic busy, done, input_ready, result_valid;
    logic [31:0] result_id;
    logic [P*8-1:0] inputs [0:IMAGES*INPUT_GROUPS-1];
    logic [P*32-1:0] expected [0:IMAGES*OUTPUT_GROUPS-1];
    logic [P*8-1:0] expected_feature [0:IMAGES*FEATURE_ROWS-1];
    logic [P*8-1:0] expected_gap [0:IMAGES*FEATURE_GROUPS-1];
    integer ticks=0, received=0, overlap_cycles=0;
    integer last_result_tick=0;
    integer submit_tick [0:IMAGES-1];

    // These are DUT outputs only; the Python reference stays out of the dump
    wire signed [31:0] rtl_logit_0 = dut.logits[0];
    wire signed [31:0] rtl_logit_1 = dut.logits[1];
    wire signed [31:0] rtl_logit_2 = dut.logits[2];
    wire signed [31:0] rtl_logit_3 = dut.logits[3];
    wire signed [31:0] rtl_logit_4 = dut.logits[4];
    wire signed [31:0] rtl_logit_5 = dut.logits[5];
    wire signed [31:0] rtl_logit_6 = dut.logits[6];
    wire signed [31:0] rtl_logit_7 = dut.logits[7];
    wire signed [31:0] rtl_logit_8 = dut.logits[8];
    wire signed [31:0] rtl_logit_9 = dut.logits[9];
    wire signed [31:0] rtl_logit_10 = dut.logits[10];
    wire signed [31:0] rtl_logit_11 = dut.logits[11];

    // Dump only the signals used in the demo
    initial begin : demo_wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, reset, start, input_ready, busy,
                      result_valid, result_ready, result_id, pred_class,
                      out_group_addr, out_group_data, out_group_mask,
                      ticks, received, overlap_cycles,
                      rtl_logit_0, rtl_logit_1, rtl_logit_2, rtl_logit_3,
                      rtl_logit_4, rtl_logit_5, rtl_logit_6, rtl_logit_7,
                      rtl_logit_8, rtl_logit_9, rtl_logit_10, rtl_logit_11,
                      dut.stage_done, dut.stage[0], dut.stage[1], dut.stage[2]);
        end
    end
    always #5 clk = ~clk;
    audioCNN #(
        .P(P), .K_PAR(K_PAR), .IMAGE_SLOTS(IMAGE_SLOTS), .OUTPUT_BACKPRESSURE(1),
        .S0(S0), .S1(S1), .S2(S2), .S3(S3), .S4(S4),
        .S5(S5), .S6(S6), .S7(S7), .S8(S8),
        .W0_FILE({ROM_DIR,"/audio_w0.hex"}), .B0_FILE({ROM_DIR,"/audio_b0.hex"}),
        .W1_FILE({ROM_DIR,"/audio_w1.hex"}), .B1_FILE({ROM_DIR,"/audio_b1.hex"}),
        .W2_FILE({ROM_DIR,"/audio_w2.hex"}), .B2_FILE({ROM_DIR,"/audio_b2.hex"}),
        .W3_FILE({ROM_DIR,"/audio_w3.hex"}), .B3_FILE({ROM_DIR,"/audio_b3.hex"}),
        .W4_FILE({ROM_DIR,"/audio_w4.hex"}), .B4_FILE({ROM_DIR,"/audio_b4.hex"}),
        .W5_FILE({ROM_DIR,"/audio_w5.hex"}), .B5_FILE({ROM_DIR,"/audio_b5.hex"}),
        .W6_FILE({ROM_DIR,"/audio_w6.hex"}), .B6_FILE({ROM_DIR,"/audio_b6.hex"}),
        .W7_FILE({ROM_DIR,"/audio_w7.hex"}), .B7_FILE({ROM_DIR,"/audio_b7.hex"}),
        .W8_FILE({ROM_DIR,"/audio_w8.hex"}), .B8_FILE({ROM_DIR,"/audio_b8.hex"}),
        .WF_FILE({ROM_DIR,"/audio_wf.hex"}), .BF_FILE({ROM_DIR,"/audio_bf.hex"})
    ) dut (.*);
    always @(posedge clk) begin
        if (reset) ticks <= 0;
        else begin
            ticks <= ticks+1;
            if (ticks>(IMAGES+2)*4000000)
                $fatal(1, "audio stream timeout");
        end
    end

    // State 2 is TERM, when an engine feeds its MAC
    always @(posedge clk) begin
        if (reset) overlap_cycles <= 0;
        else if ((dut.state[0]==2 && dut.state[1]==2) ||
                 (dut.state[1]==2 && dut.state[2]==2))
            overlap_cycles <= overlap_cycles+1;
    end

    task automatic send_sample(input integer id);
        while (!input_ready) @(negedge clk);
        for (integer i=0; i<INPUT_GROUPS; i++) begin
            @(negedge clk);
            in_group_we = 1;
            in_group_addr = INPUT_AW'(i);
            in_group_data = inputs[id*INPUT_GROUPS+i];
            if (STALL && i%11==0) begin
                @(negedge clk);
                in_group_we = 0;
                repeat (2) @(negedge clk);
            end
        end
        @(negedge clk);
        in_group_we = 0;
        start = 1;
        @(negedge clk);
        start = 0;
        submit_tick[id] = ticks;
    endtask

    task automatic receive_sample(input integer id);
        integer completed_tick, best_class;
        logic signed [31:0] best_value;
        logic [3:0] held_class;

        while (!result_valid) @(negedge clk);
        completed_tick = ticks;
        if (result_id!==id)
            $fatal(1, "result ID %0d expected %0d",result_id,id);
        held_class = pred_class;

        // Hold the result before letting the host accept it
        if (STALL) repeat (200) begin
            @(negedge clk);
            if (!result_valid || pred_class!==held_class || result_id!==id)
                $fatal(1, "stalled output changed");
        end

        for (integer pix=0; pix<125; pix++)
            for (integer ch=0; ch<64; ch++) begin
                if (CHECK_REFERENCE && (dut.fmap_a[pix*FEATURE_GROUPS+ch/P][(ch%P)*8+:8] !==
                    expected_feature[id*FEATURE_ROWS+pix*FEATURE_GROUPS+ch/P][(ch%P)*8+:8]))
                    $fatal(1, "final feature mismatch sample=%0d pixel=%0d channel=%0d",id,pix,ch);
            end
        for (integer ch=0; ch<64; ch++)
            if (CHECK_REFERENCE && (dut.gap[ch] !== expected_gap[id*FEATURE_GROUPS+ch/P][(ch%P)*8+:8]))
                $fatal(1, "GAP mismatch sample=%0d channel=%0d",id,ch);

        best_class = -1;
        best_value = 0;
        for (integer g=0; g<OUTPUT_GROUPS; g++) begin
            out_group_addr = OUTPUT_AW'(g);
            #1;
            for (integer lane=0; lane<P; lane++) if (g*P+lane<12) begin
                if (CHECK_REFERENCE && (!out_group_mask[lane] ||
                    out_group_data[lane] !== expected[id*OUTPUT_GROUPS+g][lane*32+:32]))
                    $fatal(1, "logit mismatch sample=%0d class=%0d got=%0d expected=%0d",
                           id,g*P+lane,$signed(out_group_data[lane]),
                           $signed(expected[id*OUTPUT_GROUPS+g][lane*32+:32]));
                $display("LOGIT sample=%0d class=%0d value=%0d",
                         id,g*P+lane,$signed(out_group_data[lane]));
                if (best_class<0 || $signed(out_group_data[lane])>best_value) begin
                    best_class = g*P+lane;
                    best_value = $signed(out_group_data[lane]);
                end
            end
        end
        if (pred_class!==best_class)
            $fatal(1, "argmax mismatch got=%0d expected=%0d",pred_class,best_class);
        $display("RESULT sample=%0d class=%0d latency=%0d interval=%0d",
                 id,best_class,completed_tick-submit_tick[id],
                 id==0 ? 0 : completed_tick-last_result_tick);
        last_result_tick = completed_tick;
        @(negedge clk);
        result_ready = 1;
        @(negedge clk);
        result_ready = 0;
        received++;
    endtask

    initial begin
        $readmemh(INPUT_FILE, inputs);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR,"/audio_expected.hex"}, expected);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR,"/audio_final_feature.hex"}, expected_feature);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR,"/audio_gap.hex"}, expected_gap);


        repeat (4) @(negedge clk);
        reset = 0;

        if (RESET_MID) begin
            send_sample(0);
            repeat (100) @(negedge clk);
            reset = 1;
            repeat (4) @(negedge clk);
            reset = 0;
        end
        fork
            begin
                for (integer id=0; id<IMAGES; id++) send_sample(id);
            end
            begin
                for (integer id=0; id<IMAGES; id++) receive_sample(id);
            end
        join
        repeat (4) @(negedge clk);
        if (busy || result_valid || received!=IMAGES)
            $fatal(1, "stream did not drain");
        if (IMAGES>1 && overlap_cycles==0)
            $fatal(1, "independent audio stages did not overlap");
        $display("PIPELINE overlap_cycles=%0d",overlap_cycles);
        if (CHECK_REFERENCE) $display("PASS audio stream samples=%0d stalls=%0d reset=%0d",IMAGES,STALL,RESET_MID);
        $display("HDL_OUTPUT_READY: compare printed logits/tokens with local Python");
        $finish;
    end
endmodule
