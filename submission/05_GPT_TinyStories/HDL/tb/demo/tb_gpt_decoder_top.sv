`timescale 1ns / 1ps
`include "gpt_params.svh"

module tb_gpt_decoder_top;
    parameter ROOT = ".";
    parameter MEM_DIR         = {ROOT, "/05_GPT_TinyStories/HDL/mem/p16"};
    parameter int P           = `GPT_P;   // other values need repacked tables in MEM_DIR
    parameter INPUT_FILE = {ROOT, "/inputs/gpt/case_1.hex"};

    localparam int VOCAB_SIZE = `GPT_VOCAB_SIZE;
    localparam int SEQ_LEN    = `GPT_SEQ_LEN;
    localparam int D_MODEL    = `GPT_D_MODEL;
    localparam int VOCAB_AW   = `GPT_VOCAB_AW;
    localparam int PROMPT_LEN = `GPT_PROMPT_LEN;
    localparam int MAX_GEN    = `GPT_MAX_GEN; // Generate up to MAX_GEN tokens total (prompt + generated)
    parameter bit KV_CACHE = 1;

    logic clk;
    logic reset;
    logic start;
    logic kv_cache_en;
    logic [15:0] prompt_len_in;
    logic [15:0] max_gen_len_in;

    logic [VOCAB_AW-1:0] prompt_token_ids [0:SEQ_LEN-1];
    logic [VOCAB_AW-1:0] gen_token_ids    [0:SEQ_LEN-1];
    logic [15:0]         gen_tokens_count;
    logic [15:0]         last_gen_token;
    logic [63:0]         total_cycles;
    logic [15:0]         cur_pos_out;
    logic [3:0]          fsm_state;

    logic ap_idle, ap_ready, ap_done;

    // Clock generation (100 MHz, 10ns period)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Prompt and capture memories
    logic [15:0]         prompt_file_tokens[0:SEQ_LEN-1];

    // Device Under Test (DUT)
    gpt_decoder_top #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(`GPT_NUM_HEADS),
        .D_K(`GPT_D_K),
        .D_V(`GPT_D_V),
        .D_FF(`GPT_D_FF),
        .NUM_LAYERS(`GPT_NUM_LAYERS),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .PROMPT_LEN(PROMPT_LEN),
        .TOKEN_EMBED_FILE   ({MEM_DIR, "/token_embed.mem"}),
        .POS_EMBED_FILE     ({MEM_DIR, "/pos_embed.mem"}),
        .EMBED_LN_GAMMA_FILE({MEM_DIR, "/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE ({MEM_DIR, "/top_embed_ln_beta.mem"}),
        .WQ_FILE            ({MEM_DIR, "/top_wq.mem"}),
        .WK_FILE            ({MEM_DIR, "/top_wk.mem"}),
        .WV_FILE            ({MEM_DIR, "/top_wv.mem"}),
        .WO_FILE            ({MEM_DIR, "/top_wo.mem"}),
        .LN1_GAMMA_FILE     ({MEM_DIR, "/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE      ({MEM_DIR, "/top_ln1_beta.mem"}),
        .W1_FILE            ({MEM_DIR, "/top_w1.mem"}),
        .B1_FILE            ({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE            ({MEM_DIR, "/top_w2.mem"}),
        .B2_FILE            ({MEM_DIR, "/top_b2.mem"}),
        .LN2_GAMMA_FILE     ({MEM_DIR, "/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE      ({MEM_DIR, "/top_ln2_beta.mem"}),
        .W_LM_FILE          ({MEM_DIR, "/w_lm.mem"}),
        .B_LM_FILE          ({MEM_DIR, "/b_lm.mem"})
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .kv_cache_en(kv_cache_en),
        .prompt_len_in(prompt_len_in),
        .max_gen_len_in(max_gen_len_in),
        .prompt_token_ids(prompt_token_ids),
        .gen_token_ids(gen_token_ids),
        .gen_tokens_count(gen_tokens_count),
        .last_gen_token(last_gen_token),
        .total_cycles(total_cycles),
        .cur_pos_out(cur_pos_out),
        .fsm_state(fsm_state),
        .ap_idle(ap_idle),
        .ap_ready(ap_ready),
        .ap_done(ap_done)
    );

    initial begin

        // Load prompt tokens.
        $readmemh(INPUT_FILE, prompt_file_tokens);

        for (int i = 0; i < SEQ_LEN; i++) begin
            prompt_token_ids[i] = prompt_file_tokens[i][VOCAB_AW-1:0];
        end

        reset = 1'b1;
        start = 1'b0;
        kv_cache_en = 1'b0;
        prompt_len_in = 16'(PROMPT_LEN);
        max_gen_len_in = 16'(MAX_GEN);

        repeat (5) @(posedge clk);
        reset = 1'b0;
        repeat (5) @(posedge clk);

        kv_cache_en = (KV_CACHE);
        @(posedge clk);
        start <= 1'b1;
        @(posedge clk);
        start <= 1'b0;

        while (!ap_done) @(posedge clk);

        $finish;
    end

    initial begin
        #200000000;
        $fatal(1, "Simulation timed out");
    end
endmodule
