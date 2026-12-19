`timescale 1ns / 1ps

module tb_unified_accelerator;
    parameter ROOT = ".";
    parameter INPUT_FILE = {ROOT, "/inputs/unified/mlp.hex"};
    localparam PREPARED_INPUT = INPUT_FILE != "";
    localparam int MODEL_ID =
        INPUT_FILE == {ROOT, "/inputs/unified/mlp.hex"} ? 0 :
        INPUT_FILE == {ROOT, "/inputs/unified/lenet.hex"} ? 1 :
        INPUT_FILE == {ROOT, "/inputs/unified/audio.hex"} ? 2 :
        INPUT_FILE == {ROOT, "/inputs/unified/bert.hex"} ? 3 :
        INPUT_FILE == {ROOT, "/inputs/unified/gpt.hex"} ? 4 :
        -1;

    parameter MLP_INPUT_DIR = {ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8"};
    parameter LENET_INPUT_DIR = {ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5"};
    parameter AUDIO_INPUT_DIR = {ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8"};
    parameter BERT_INPUT_DIR = {ROOT, "/04_BERT_SST2/HDL/mem/p16"};
    parameter GPT_INPUT_DIR = {ROOT, "/05_GPT_TinyStories/HDL/mem/p16"};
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

    // Instantiate Unified Accelerator Top
    unified_accelerator_top #(.ROOT(ROOT),.P(P),.TRANSFORMER_P(TRANSFORMER_P),.AUDIO_K_PAR(AUDIO_K_PAR),
        .AUDIO_S0(AUDIO_S0),.AUDIO_S1(AUDIO_S1),
        .AUDIO_S2(AUDIO_S2),.AUDIO_S3(AUDIO_S3),.AUDIO_S4(AUDIO_S4),
        .AUDIO_S5(AUDIO_S5),.AUDIO_S6(AUDIO_S6),.AUDIO_S7(AUDIO_S7),
        .AUDIO_S8(AUDIO_S8)) dut (.*);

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
    initial begin
        if (PREPARED_INPUT && MODEL_ID == -1) $fatal(1,"Set INPUT_FILE to a prepared unified input path, or leave it empty to run all models");
        if (PREPARED_INPUT && (P != 8 || TRANSFORMER_P != 16)) $fatal(1,"Prepared unified inputs require P=8 and TRANSFORMER_P=16");
    end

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

    task automatic test_mlp();
        string img_file = {MLP_INPUT_DIR, "/test_img.hex"};
        if (PREPARED_INPUT) img_file = INPUT_FILE;
        $readmemh(img_file, mlp_img);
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
    endtask

    task automatic test_lenet();
        string img_file = {LENET_INPUT_DIR, "/tb_lenet_input.hex"};
        if (PREPARED_INPUT) img_file = INPUT_FILE;
        $readmemh(img_file, lenet_img);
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
    endtask

    task automatic test_audiocnn();
        string img_file = {AUDIO_INPUT_DIR, "/audio_input.hex"};
        if (PREPARED_INPUT) img_file = INPUT_FILE;
        $readmemh(img_file, audio_img);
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
    endtask

    task automatic test_bert();
        string tok_file = {BERT_INPUT_DIR, "/input_tokens.mem"};
        if (PREPARED_INPUT) tok_file = INPUT_FILE;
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
    endtask

    task automatic test_gpt();
        string tok_file = {GPT_INPUT_DIR, "/prompt_tokens.mem"};
        int p0 = 6;
        int p1 = 11;
        if (PREPARED_INPUT) tok_file = INPUT_FILE;
        $readmemh(tok_file, gpt_tok);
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
    endtask

    initial begin

        repeat (4) @(negedge clk);
        reset = 0;

        case (MODEL_ID)
            0: test_mlp();
            1: test_lenet();
            2: test_audiocnn();
            3: test_bert();
            4: test_gpt();
            default: begin
                test_mlp();
                repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
                test_lenet();
                repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
                test_audiocnn();
                repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
                test_bert();
                repeat (10) @(negedge clk); reset = 1; repeat (5) @(negedge clk); reset = 0; repeat (5) @(negedge clk);
                test_gpt();
            end
        endcase
        $finish;
    end

    initial begin
        #200000000;
        $fatal(1, "Simulation timed out");
    end
endmodule
