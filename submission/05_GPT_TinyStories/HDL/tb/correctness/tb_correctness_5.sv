// ============================================================================
// tb_correctness_5.sv
//
// Testbench for TinyStories GPT Decoder (gpt_decoder_top.sv).
//
// Verification Flow:
//   1. Runs the stored prompt with kv_cache_en = 1 (KV-cache fast decode mode).
//   2. Verifies that every logit and generated token ID matches the Python reference.
//   3. Displays the total cycle count.
// ============================================================================
`timescale 1ns / 1ps
`include "gpt_params.svh"

module tb_correctness_5;
    // Vivado: set ROOT to the absolute path of the submission folder.
    parameter ROOT = ".";
    // Optional external reference package; empty means print outputs for local comparison.
    parameter REFERENCE_ROOT = "";
    parameter REFERENCE_DIR = {REFERENCE_ROOT, "/05_GPT_TinyStories/HDL/mem/p16"};
    parameter MEM_DIR         = {ROOT, "/05_GPT_TinyStories/HDL/mem/p16"};
    parameter int P           = `GPT_P;   // other values need repacked tables in MEM_DIR
    // Keep ONE INPUT_FILE line active. Compare the printed outputs with local Python.
    parameter INPUT_FILE = {ROOT, "/inputs/gpt/case_1.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/gpt/case_2.hex"};
    // parameter INPUT_FILE = {ROOT, "/inputs/gpt/case_3.hex"};



    localparam bit CHECK_REFERENCE = REFERENCE_ROOT != "";
    localparam int INPUT_CASE =
        INPUT_FILE == ({ROOT, "/inputs/gpt/case_1.hex"}) ? 1 :
        INPUT_FILE == ({ROOT, "/inputs/gpt/case_2.hex"}) ? 2 :
        INPUT_FILE == ({ROOT, "/inputs/gpt/case_3.hex"}) ? 3 :
        0; // custom/default file uses the supplied reference directory
    localparam int VOCAB_SIZE = `GPT_VOCAB_SIZE;
    localparam int SEQ_LEN    = `GPT_SEQ_LEN;
    localparam int D_MODEL    = `GPT_D_MODEL;
    localparam int VOCAB_AW   = `GPT_VOCAB_AW;
    localparam int PROMPT_LEN = `GPT_PROMPT_LEN;
    localparam int MAX_GEN    = `GPT_MAX_GEN; // Generate up to MAX_GEN tokens total (prompt + generated)
    int kv = 1;                           // +kv=0 runs without the KV cache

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
    // Focused GTKWave trace, enabled with +wave=path/to/gpt.fst.
    initial begin : demo_wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, reset, start, kv_cache_en, fsm_state,
                      cur_pos_out, gen_tokens_count, last_gen_token,
                      total_cycles, ap_done, dut.dec_layer_id,
                      dut.dec_busy, dut.lm_busy, dut.lm_done);
        end
    end

    // Clock generation (100 MHz, 10ns period)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Golden and capture memories
    logic [15:0]         expected_tokens   [0:SEQ_LEN-1];
    logic signed [31:0]  expected_logits   [0:(MAX_GEN-PROMPT_LEN)*VOCAB_SIZE-1];
    logic [15:0]         prompt_file_tokens[0:SEQ_LEN-1];
    logic [15:0]         tokens_kv_cache   [0:SEQ_LEN-1];
    logic [63:0]         cycles_kv_cache;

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

    int errors;
    int logits_checked = 0, logit_errors = 0;

    // Compare each logit as the output head computes it. The first one scored is at the last prompt token.
    always @(posedge clk) if (CHECK_REFERENCE && !reset && dut.u_lm_head.s1_valid)
        for (int lane = 0; lane < P; lane++) if (dut.u_lm_head.s1_ok[lane]) begin
            logits_checked++;
            if (dut.u_lm_head.s1_logit[lane] !==
                expected_logits[(cur_pos_out - (PROMPT_LEN-1))*VOCAB_SIZE + dut.u_lm_head.s1_base + lane]) logit_errors++;
        end

    logic [3:0] prev_state;
    always @(posedge clk) begin
        if (dut.state !== prev_state) begin
            $display("    [FSM] cycle %0d: state -> %0d (cur_pos=%0d)", total_cycles, dut.state, cur_pos_out);
            $fflush;
            prev_state <= dut.state;
        end
        if (dut.state == dut.S_LM_HEAD && dut.lm_done && !dut.lm_busy) begin
            $display("    [Token %0d Generated] at cur_pos=%0d: token_id=%0d (cycle %0d)",
                     gen_tokens_count + 1, cur_pos_out, dut.next_token_id, total_cycles);
            $fflush;
        end
    end

    initial begin
        $display("==================================================================");
        $display("  TinyStories GPT Decoder Autoregressive Generation Testbench");
        $display("==================================================================");

        // Load prompt and expected tokens
        $readmemh(INPUT_FILE, prompt_file_tokens);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/", `GPT_EXPECTED_TOKENS_FILE}, expected_tokens);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/", `GPT_EXPECTED_LOGITS_FILE}, expected_logits);


        for (int i = 0; i < SEQ_LEN; i++) begin
            prompt_token_ids[i] = prompt_file_tokens[i][VOCAB_AW-1:0];
        end

        errors = 0;
        reset = 1'b1;
        start = 1'b0;
        kv_cache_en = 1'b0;
        prompt_len_in = 16'(PROMPT_LEN);
        max_gen_len_in = 16'(MAX_GEN);

        repeat (5) @(posedge clk);
        reset = 1'b0;
        repeat (5) @(posedge clk);

        // ────────────────────────────────────────────────────────────────
        // Fast Hardware Inference: kv_cache_en = 1 (KV-Cache Fast Decode)
        // ────────────────────────────────────────────────────────────────
        if (!$value$plusargs("kv=%d", kv)) kv = 1;
        $display("\n>>> Starting Generation with kv_cache_en = %0d...", kv != 0);
        $fflush;
        kv_cache_en = (kv != 0);
        @(posedge clk);
        start <= 1'b1;
        @(posedge clk);
        start <= 1'b0;

        while (!ap_done) @(posedge clk);

        cycles_kv_cache = total_cycles;
        for (int i = 0; i < MAX_GEN; i++) begin
            // Icarus does not propagate this unpacked output-array port to the
            // testbench net and reports X. Read the same DUT output storage
            // hierarchically for the Icarus regression; XSIM should continue
            // to verify the external port connection.
            tokens_kv_cache[i] = dut.gen_token_ids[i];
        end

        $display(">>> [GENERATION COMPLETED] Total Cycles: %0d", cycles_kv_cache);
        $write("    Generated Tokens: [");
        for (int i = 0; i < MAX_GEN; i++) begin
            $write("%0d%s", tokens_kv_cache[i], (i == MAX_GEN-1) ? "" : ", ");
        end
        $display("]");
        $fflush;

        // ────────────────────────────────────────────────────────────────
        // Verification & Comparisons
        // ────────────────────────────────────────────────────────────────
        if (CHECK_REFERENCE) begin
        $display("\n==================================================================");
        $display("  VERIFICATION & BIT-EXACT COMPARISON");
        $display("==================================================================");
        $display("%-6s | %-12s | %-18s | %-8s", "Pos", "Expected", "Hardware (KV-Cache)", "Status");
        $display("------------------------------------------------------------------");

        for (int i = 0; i < MAX_GEN; i++) begin
            string status;
            if (CHECK_REFERENCE && (tokens_kv_cache[i] === expected_tokens[i])) begin
                status = "PASS";
            end else begin
                status = "FAIL";
                errors++;
            end

            $display("%-6d | %-12d | %-18d | %-8s", i, expected_tokens[i], tokens_kv_cache[i], status);
        end
        $display("==================================================================");

        $display("Logits checked: %0d, mismatches: %0d", logits_checked, logit_errors);
        if (logit_errors != 0 || logits_checked != (MAX_GEN-PROMPT_LEN)*VOCAB_SIZE)
            $fatal(1, "[FAILURE] TEST FAILED: %0d of %0d logits differ, %0d expected", logit_errors, logits_checked,
                   (MAX_GEN-PROMPT_LEN)*VOCAB_SIZE);
        if (errors == 0) begin
            $display("\n[SUCCESS] TEST PASSED: All %0d logits and all generated token IDs match the Python reference.\n", logits_checked);
        end else begin
            $fatal(1, "[FAILURE] TEST FAILED: Found %0d token mismatches!", errors);
        end

        end
        $display("HDL_OUTPUT_READY: compare printed logits/tokens with local Python");
        $finish;
    end

initial begin #200000000; $fatal(1,"submission watchdog timeout"); end
endmodule
