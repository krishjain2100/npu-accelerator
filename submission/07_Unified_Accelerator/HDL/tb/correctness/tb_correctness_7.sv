// ==============================================================================
// tb_correctness_7.sv
//
// Unified accelerator smoke test for all 5 model selectors.
// Checks every final logit and all 11 GPT tokens; see each task below.
//   - Model 0: FashionMNIST MLP
//   - Model 1: Image LeNet CNN
//   - Model 2: Audio Spectrogram CNN
//   - Model 3: SST-2 Sentiment BERT
//   - Model 4: TinyStories Generative GPT
// ==============================================================================
`timescale 1ns / 1ps

module tb_correctness_7;
    // Keep ONE INPUT_FILE line active; no Python is needed.
    parameter ROOT = ".";
    // Optional external reference package; empty means print outputs for local comparison.
    parameter REFERENCE_ROOT = "";
    parameter INPUT_FILE = {ROOT, "/inputs/unified/mlp.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/unified/lenet.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/unified/audio.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/unified/bert.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/unified/gpt.hex"};
    localparam bit CHECK_REFERENCE = REFERENCE_ROOT != "";
    localparam PREPARED_INPUT = INPUT_FILE != "";
    localparam int MODEL_ID =
        INPUT_FILE == {ROOT, "/inputs/unified/mlp.hex"} ? 0 :
        INPUT_FILE == {ROOT, "/inputs/unified/lenet.hex"} ? 1 :
        INPUT_FILE == {ROOT, "/inputs/unified/audio.hex"} ? 2 :
        INPUT_FILE == {ROOT, "/inputs/unified/bert.hex"} ? 3 :
        INPUT_FILE == {ROOT, "/inputs/unified/gpt.hex"} ? 4 :
        -1;

    parameter MLP_INPUT_DIR = {ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8"};
    parameter MLP_REFERENCE_DIR = {REFERENCE_ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8"};
    parameter LENET_INPUT_DIR = {ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5"};
    parameter LENET_REFERENCE_DIR = {REFERENCE_ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5"};
    parameter AUDIO_INPUT_DIR = {ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8"};
    parameter AUDIO_REFERENCE_DIR = {REFERENCE_ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8"};
    parameter BERT_INPUT_DIR = {ROOT, "/04_BERT_SST2/HDL/mem/p16"};
    parameter BERT_REFERENCE_DIR = {REFERENCE_ROOT, "/04_BERT_SST2/HDL/mem/p16"};
    parameter GPT_INPUT_DIR = {ROOT, "/05_GPT_TinyStories/HDL/mem/p16"};
    parameter GPT_REFERENCE_DIR = {REFERENCE_ROOT, "/05_GPT_TinyStories/HDL/mem/p16"};
    parameter int P = 8;
    parameter int TRANSFORMER_P = 16;
    parameter int AUDIO_K_PAR=16;
    parameter int AUDIO_S0=8,AUDIO_S1=5,AUDIO_S2=7,AUDIO_S3=6,AUDIO_S4=7,
                  AUDIO_S5=5,AUDIO_S6=7,AUDIO_S7=6,AUDIO_S8=7;

    logic clk = 0;
    logic reset = 1;
    logic start = 0;
    logic [2:0] model_sel = 0;
    logic [15:0] param_0 = 0;
    logic [15:0] param_1 = 0;
    logic busy, done, input_ready, result_valid, result_ready=1;
    logic [31:0] result_id;

    logic in_we = 0;
    logic [15:0] in_addr = 0;
    logic [P-1:0] in_mask = '0;
    logic signed [P-1:0][7:0] in_data = '0;

    logic [15:0] out_group_addr = 0;
    logic [15:0] pred_class;
    logic signed [P-1:0][31:0] out_logits;
    logic [P-1:0] out_logits_mask;
    logic [31:0][15:0] gen_token_ids;
    logic [15:0] gen_tokens_count;
    logic [15:0] last_gen_token;
    logic [63:0] total_cycles;

    always #5 clk = ~clk;

    // Focused wrapper trace: the five workload transitions without ROM arrays.
    initial begin : demo_wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, reset, model_sel, dut.active_model,
                      dut.wrap_state, start, in_we, in_addr, input_ready,
                      busy, done, result_valid, result_ready, result_id,
                      pred_class, gen_tokens_count, last_gen_token,
                      total_cycles, dut.mlp_busy, dut.lenet_busy,
                      dut.audio_busy, dut.bert_busy, dut.gpt_busy);
        end
    end

    // Instantiate Unified Accelerator Top
    unified_accelerator_top #(.ROOT(ROOT),.P(P),.TRANSFORMER_P(TRANSFORMER_P),.AUDIO_K_PAR(AUDIO_K_PAR),
        .AUDIO_S0(AUDIO_S0),.AUDIO_S1(AUDIO_S1),
        .AUDIO_S2(AUDIO_S2),.AUDIO_S3(AUDIO_S3),.AUDIO_S4(AUDIO_S4),
        .AUDIO_S5(AUDIO_S5),.AUDIO_S6(AUDIO_S6),.AUDIO_S7(AUDIO_S7),
        .AUDIO_S8(AUDIO_S8)) dut (.*);

    always @(posedge clk) begin
        if (dut.wrap_state == dut.WRAP_RUN) begin
            // progress heartbeat: reports only the model that is running
            if (dut.cycle_cnt % 20000 == 0 && dut.cycle_cnt > 0) begin
                case (dut.active_model)
                    0: $display("  [PROGRESS] Cycle %0d | MLP running   | busy=%b", dut.cycle_cnt, dut.mlp_busy);
                    1: $display("  [PROGRESS] Cycle %0d | LeNet running | busy=%b state=%0d", dut.cycle_cnt, dut.lenet_busy, dut.u_lenet.state);
                    2: $display("  [PROGRESS] Cycle %0d | Audio running | busy=%b tail_state=%0d", dut.cycle_cnt, dut.audio_busy, dut.u_audiocnn.state[2]);
                    3: $display("  [PROGRESS] Cycle %0d | BERT running", dut.cycle_cnt);
                    4: $display("  [PROGRESS] Cycle %0d | GPT running", dut.cycle_cnt);
                    default: $display("  [PROGRESS] Cycle %0d | model=%0d", dut.cycle_cnt, dut.active_model);
                endcase
                $fflush();
            end
        end
    end

    localparam int MLP_ELEMENTS   = 784;
    localparam int LENET_ELEMENTS = 1024;
    localparam int AUDIO_ELEMENTS = 490;
    localparam int MLP_ROWS   = (MLP_ELEMENTS + P - 1) / P;
    localparam int LENET_ROWS = (LENET_ELEMENTS + P - 1) / P;
    localparam int AUDIO_ROWS = (AUDIO_ELEMENTS + P - 1) / P;

    // Buffers for loading datasets
    logic [P*8-1:0] mlp_img   [0:MLP_ROWS-1];
    logic [P*8-1:0] lenet_img [0:LENET_ROWS-1];
    logic [P*8-1:0] audio_img [0:AUDIO_ROWS-1];
    logic [15:0]    bert_tok  [0:31];   // 32 token IDs
    logic [15:0]    gpt_tok   [0:31];   // prompt token IDs
    logic signed [31:0] class_logits [0:11];
    logic signed [31:0] mlp_expected [0:9];
    logic [P*32-1:0] lenet_expected [0:(10+P-1)/P-1];
    logic [15:0] gpt_expected [0:31];
    initial begin
        if (PREPARED_INPUT && MODEL_ID == -1) $fatal(1,"Choose one of the five commented INPUT_FILE paths");
        if (PREPARED_INPUT && $test$plusargs("INPUT_FILE=")) $fatal(1,"Use the selected INPUT_FILE parameter without a plusarg override");
        if (PREPARED_INPUT && (P != 8 || TRANSFORMER_P != 16)) $fatal(1,"Prepared unified inputs require P=8 and TRANSFORMER_P=16");

    end
    logic [P*32-1:0] audio_expected [0:(12+P-1)/P-1];

    string run_only;
    int errors = 0;

    string custom_file = "";
    int    custom_param_0 = -1;
    int    custom_param_1 = -1;

    task automatic capture_class_logits(input int class_count);
        for (int c = 0; c < 12; c++) class_logits[c] = '0;
        for (int group = 0; group < (class_count + P - 1) / P; group++) begin
            out_group_addr = group;
            #1;
            for (int lane = 0; lane < P; lane++) begin
                if (out_logits_mask[lane] && (group * P + lane < class_count))
                    class_logits[group * P + lane] = out_logits[lane];
            end
        end
        out_group_addr = '0;
    endtask

    // -------------------------------------------------------------------------
    // Tasks to test each model
    // -------------------------------------------------------------------------
    task automatic test_mlp();
        string img_file = {MLP_INPUT_DIR, "/test_img.hex"};
        if (PREPARED_INPUT) img_file = INPUT_FILE;
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) img_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 0: FashionMNIST 3-Layer MLP");
        $display("    Input file: %s", img_file);
        $display("=======================================================");
        $readmemh(img_file, mlp_img);
        if (CHECK_REFERENCE) $readmemh({MLP_REFERENCE_DIR, "/expected_logits.hex"}, mlp_expected);
        model_sel = 3'b000;

        for (int r = 0; r < MLP_ROWS; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_data = mlp_img[r];
            in_mask = '0;
            for (int lane = 0; lane < P; lane++)
                if (r * P + lane < MLP_ELEMENTS) in_mask[lane] = 1'b1;
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        capture_class_logits(10);
        $display("MLP Completed in %0d cycles.", total_cycles);
        $display("Predicted Class: %0d", pred_class);
        $display("Output Logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(class_logits[0]), $signed(class_logits[1]), $signed(class_logits[2]), $signed(class_logits[3]),
            $signed(class_logits[4]), $signed(class_logits[5]), $signed(class_logits[6]), $signed(class_logits[7]),
            $signed(class_logits[8]), $signed(class_logits[9]));
        if (CHECK_REFERENCE && !$test$plusargs("INPUT_FILE=")) begin
            int golden_class;
            golden_class = 0;
            for (int c=1;c<10;c++)
                if (mlp_expected[c] > mlp_expected[golden_class]) golden_class = c;
            for (int c=0;c<10;c++)
                if (class_logits[c] !== mlp_expected[c]) $fatal(1,"MLP logit %0d mismatch",c);
            if (pred_class !== golden_class) begin
                $error("[FAIL] Expected class %0d, got %0d", golden_class, pred_class);
                errors++;
            end else begin
                $display("[PASS] FashionMNIST MLP matched golden prediction!");
            end
        end else begin
            $display("[INFO] Custom MLP input inference complete. Predicted Class: %0d", pred_class);
        end
    endtask

    task automatic test_lenet();
        string img_file = {LENET_INPUT_DIR, "/tb_lenet_input.hex"};
        if (PREPARED_INPUT) img_file = INPUT_FILE;
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) img_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 1: Image LeNet-5 CNN");
        $display("    Input file: %s", img_file);
        $display("=======================================================");
        $readmemh(img_file, lenet_img);
        if (CHECK_REFERENCE) $readmemh({LENET_REFERENCE_DIR, "/tb_lenet_expected_logits.hex"}, lenet_expected);
        model_sel = 3'b001;

        for (int r = 0; r < LENET_ROWS; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_data = lenet_img[r];
            in_mask = '0;
            for (int lane = 0; lane < P; lane++)
                if (r * P + lane < LENET_ELEMENTS) in_mask[lane] = 1'b1;
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        capture_class_logits(10);
        $display("LeNet Completed in %0d cycles.", total_cycles);
        $display("Predicted Class: %0d", pred_class);
        $display("Output Logits: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            $signed(class_logits[0]), $signed(class_logits[1]), $signed(class_logits[2]), $signed(class_logits[3]),
            $signed(class_logits[4]), $signed(class_logits[5]), $signed(class_logits[6]), $signed(class_logits[7]),
            $signed(class_logits[8]), $signed(class_logits[9]));
        if (CHECK_REFERENCE && !$test$plusargs("INPUT_FILE=")) begin
            int golden_class;
            golden_class = 0;
            for (int c=1;c<10;c++)
                if ($signed(lenet_expected[c/P][(c%P)*32+:32]) >
                    $signed(lenet_expected[golden_class/P][(golden_class%P)*32+:32])) golden_class = c;
            for (int c=0;c<10;c++)
                if (class_logits[c] !== lenet_expected[c/P][(c%P)*32+:32]) $fatal(1,"LeNet logit %0d mismatch",c);
            if (pred_class !== golden_class) begin
                $error("[FAIL] LeNet logits do not match expected golden values!");
                errors++;
            end else begin
                $display("[PASS] LeNet CNN bit-exact match with golden logits!");
            end
        end else begin
            $display("[INFO] Custom LeNet input inference complete. Predicted Class: %0d", pred_class);
        end
    endtask

    task automatic test_audiocnn();
        string img_file = {AUDIO_INPUT_DIR, "/audio_input.hex"};
        if (PREPARED_INPUT) img_file = INPUT_FILE;
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) img_file = custom_file;
        $display("Running Model 2: DS-CNN-S keyword spotter (Speech Commands V1)");
        $readmemh(img_file, audio_img);
        if (CHECK_REFERENCE && !$test$plusargs("INPUT_FILE="))
        begin
            $readmemh({AUDIO_REFERENCE_DIR, "/audio_expected.hex"}, audio_expected);
        end
        model_sel = 3'b010;
        for (int r = 0; r < AUDIO_ROWS; r++) begin
            @(negedge clk);
            in_we = 1'b1; in_addr = r; in_data = audio_img[r];
            in_mask = '0;
            for (int lane = 0; lane < P; lane++)
                if (r * P + lane < AUDIO_ELEMENTS) in_mask[lane] = 1'b1;
        end
        @(negedge clk); in_we = 0; start = 1;
        @(negedge clk); start = 0;
        while (!done) @(negedge clk);
        capture_class_logits(12);
        for (int c=0;c<12;c++) $display("LOGIT sample=0 class=%0d value=%0d",c,$signed(class_logits[c]));
        $display("Audio DS-CNN-S completed in %0d cycles; class=%0d", total_cycles, pred_class);
        if (CHECK_REFERENCE && !$test$plusargs("INPUT_FILE=")) begin
            for (int c = 0; c < 12; c++)
                if (class_logits[c] !== audio_expected[c/P][(c%P)*32+:32]) begin
                    $error("Audio logit %0d mismatch: got %0d expected %0d", c,
                           class_logits[c], $signed(audio_expected[c/P][(c%P)*32+:32]));
                    errors++;
                end
            if (errors == 0) $display("[PASS] DS-CNN-S bit-exact golden logits");
        end
    endtask

    task automatic test_bert();
        string tok_file = {BERT_INPUT_DIR, "/input_tokens.mem"};
        if (PREPARED_INPUT) tok_file = INPUT_FILE;
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) tok_file = custom_file;
        $display("\n=======================================================");
        $display("==> Running Model 3: SST-2 Sentiment BERT Transformer");
        $display("    Input file: %s", tok_file);
        $display("=======================================================");
        $readmemh(tok_file, bert_tok);
        model_sel = 3'b011;

        // Pack the 32 little-endian 16-bit token IDs into P-byte rows.
        for (int r = 0; r < (64 + P - 1) / P; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_data = '0;
            in_mask = '0;
            for (int lane = 0; lane < P; lane++) begin
                if (r * P + lane < 64) begin
                    in_mask[lane] = 1'b1;
                    if (((r * P + lane) % 2) == 0)
                        in_data[lane] = bert_tok[(r * P + lane) / 2][7:0];
                    else
                        in_data[lane] = bert_tok[(r * P + lane) / 2][15:8];
                end
            end
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        capture_class_logits(2);
        $display("BERT Completed in %0d cycles.", total_cycles);
        $display("Prediction: %0d (%s)", pred_class, (pred_class == 1) ? "POSITIVE" : "NEGATIVE");
        $display("Logit Neg: %0d | Logit Pos: %0d", $signed(class_logits[0]), $signed(class_logits[1]));
        // compare with the Python integer golden for the default input
        if (CHECK_REFERENCE && !$test$plusargs("INPUT_FILE=")) begin
            logic signed [31:0] golden [0:1];
            logic               golden_pred;
            $readmemh({BERT_REFERENCE_DIR, "/expected_logits.mem"}, golden);

            golden_pred = (golden[1] > golden[0]);
            if ($signed(class_logits[0]) !== golden[0] || $signed(class_logits[1]) !== golden[1]
                || pred_class !== golden_pred) begin
                $error("[FAIL] BERT logits [%0d, %0d] do not match Python golden [%0d, %0d]!",
                       $signed(class_logits[0]), $signed(class_logits[1]), golden[0], golden[1]);
                errors++;
            end else begin
                $display("[PASS] BERT bit-exact match with Python golden logits [%0d, %0d]!",
                         golden[0], golden[1]);
            end
        end else begin
            $display("[INFO] Custom BERT input: no golden to compare against.");
        end
    endtask

    task automatic test_gpt();
        string tok_file = {GPT_INPUT_DIR, "/prompt_tokens.mem"};
        int p0 = 6;
        int p1 = 11;
        if (PREPARED_INPUT) tok_file = INPUT_FILE;
        if ($value$plusargs("INPUT_FILE=%s", custom_file)) tok_file = custom_file;
        if ($value$plusargs("PARAM_0=%d", custom_param_0)) p0 = custom_param_0;
        if ($value$plusargs("PARAM_1=%d", custom_param_1)) p1 = custom_param_1;

        $display("\n=======================================================");
        $display("==> Running Model 4: TinyStories GPT Transformer Decoder");
        $display("    Prompt file: %s | Prompt Len: %0d | Max Tokens: %0d", tok_file, p0, p1);
        $display("=======================================================");
        $readmemh(tok_file, gpt_tok);
        if (CHECK_REFERENCE) $readmemh({GPT_REFERENCE_DIR, "/expected_tokens.mem"}, gpt_expected);
        model_sel = 3'b100;
        param_0   = p0[15:0];
        param_1   = p1[15:0];

        // Pack the prompt's little-endian 16-bit token IDs into P-byte rows.
        for (int r = 0; r < (2 * p0 + P - 1) / P; r++) begin
            @(negedge clk);
            in_we   = 1'b1;
            in_addr = r;
            in_data = '0;
            in_mask = '0;
            for (int lane = 0; lane < P; lane++) begin
                if (r * P + lane < 2 * p0) begin
                    in_mask[lane] = 1'b1;
                    if (((r * P + lane) % 2) == 0)
                        in_data[lane] = gpt_tok[(r * P + lane) / 2][7:0];
                    else
                        in_data[lane] = gpt_tok[(r * P + lane) / 2][15:8];
                end
            end
        end
        @(negedge clk);
        in_we = 1'b0;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        while (!done) @(negedge clk);
        $display("GPT Completed in %0d cycles.", total_cycles);
        $display("Total tokens generated: %0d", gen_tokens_count);
        $write("Full token sequence: ");
        for (int i = 0; i < p1; i++) $write("%0d ", gen_token_ids[i]);
        $write("\n");
        $write("Newly generated tokens: ");
        for (int i = p0; i < p1; i++) $write("%0d ", gen_token_ids[i]);
        $write("\n");
        if (CHECK_REFERENCE && !$test$plusargs("INPUT_FILE=") && p0 == 6 && p1 == 11) begin
            for (int pos=0;pos<11;pos++)
                if (gen_token_ids[pos] !== gpt_expected[pos]) $fatal(1,"GPT token %0d mismatch: got %0d expected %0d",pos,gen_token_ids[pos],gpt_expected[pos]);
            if (gen_tokens_count !== (p1-p0)) begin
                $display("GPT debug: prompt0=%0d core6=%0d core7=%0d core8=%0d wrapper6=%0d",
                         dut.gpt_prompt_reg[0], dut.gpt_gen_tokens[6],
                         dut.gpt_gen_tokens[7], dut.gpt_gen_tokens[8], gen_token_ids[6]);
                $error("[FAIL] GPT generated-token count or token IDs mismatch!");
                errors++;
            end else begin
                $display("[PASS] TinyStories GPT all generated tokens match golden values!");
            end
        end else begin
            $display("[INFO] Custom GPT text generation complete.");
        end
    endtask

    // -------------------------------------------------------------------------
    // Main Test Sequence
    // -------------------------------------------------------------------------
    initial begin
        $display("****************************************************************");
        $display("** UNIFIED HARDWARE ACCELERATOR TESTBENCH (COL-8085)          **");
        $display("****************************************************************");

        repeat (4) @(negedge clk);
        reset = 0;

        case (MODEL_ID)
            0: run_only = "mlp";
            1: run_only = "lenet";
            2: run_only = "audio";
            3: run_only = "bert";
            4: run_only = "gpt";
            default: run_only = "all";
        endcase
        if ($value$plusargs("MODEL=%s", run_only)) begin end
        if (PREPARED_INPUT && !((MODEL_ID==0 && run_only=="mlp") ||
            (MODEL_ID==1 && run_only=="lenet") || (MODEL_ID==2 && run_only=="audio") ||
            (MODEL_ID==3 && run_only=="bert") || (MODEL_ID==4 && run_only=="gpt"))) $fatal(1,"MODEL must match selected INPUT_FILE");
        if (run_only != "all") begin
            $display("Filter requested: MODEL=%s", run_only);
            if (run_only == "mlp")       test_mlp();
            else if (run_only == "lenet") test_lenet();
            else if (run_only == "audio") test_audiocnn();
            else if (run_only == "bert")  test_bert();
            else if (run_only == "gpt")   test_gpt();
            else begin
                // an unknown name must not end in "ALL ... PASSED" with nothing run
                $error("[FAIL] Unknown model filter: %s (use mlp, lenet, audio, bert, gpt or all)", run_only);
                errors++;
            end
        end else begin
            // Run all 5 workloads sequentially with inter-workload resets
            test_mlp();
            $fflush();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_lenet();
            $fflush();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_audiocnn();
            $fflush();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_bert();
            $fflush();
            repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
            test_gpt();
            $fflush();
        end

        $display("\n****************************************************************");
        if (errors == 0) begin
            if (CHECK_REFERENCE) $display("** ALL ACCELERATOR WORKLOADS PASSED ALL OUTPUT CHECKS       **");
        end else begin
            $display("** ACCELERATOR TESTBENCH COMPLETED WITH %0d ERROR(S)           **", errors);
        end
        $display("****************************************************************\n");
        $display("HDL_OUTPUT_READY: compare printed logits/tokens with local Python");
        $finish;
    end

initial begin #200000000; $fatal(1,"submission watchdog timeout"); end
endmodule
