// ============================================================================
// tb_correctness_4.sv
//
// Self-contained SystemVerilog testbench for bert_encoder_top.sv.
//
// Verifies:
//   1. Initialization of on-chip ROMs via .mem files.
//   2. Ingestion of a 32-token sequence (index 0 is [CLS]).
//   3. Precise tracking of top-level FSM transitions:
//        S_IDLE -> S_EMBED -> S_ENC_L0 -> S_ENC_L1 -> S_CLASSIFY -> S_DONE
//   4. Cycle counting for Layer 0 vs Layer 1.
//   5. Verifies that Layer 1 executes significantly fewer cycles than Layer 0
//      due to the [CLS] last-layer optimization (skipping rows 1..N-1).
//   6. Emits final binary sentiment prediction (1 = Positive, 0 = Negative).
// ============================================================================
`timescale 1ns / 1ps
`include "bert_params.svh"

module tb_correctness_4 #(
    // Vivado: set ROOT to the absolute path of the submission folder.
    parameter ROOT = ".",
    // Optional external reference package; empty means print outputs for local comparison.
    parameter REFERENCE_ROOT = "",
    parameter REFERENCE_DIR = {REFERENCE_ROOT, "/04_BERT_SST2/HDL/mem/p16"},
    parameter MEM_DIR              = {ROOT, "/04_BERT_SST2/HDL/mem/p16"},
    // Keep ONE INPUT_FILE line active. Compare the printed outputs with local Python.
    parameter INPUT_FILE = {ROOT, "/inputs/bert/case_1.hex"},
    // parameter INPUT_FILE = {ROOT, "/inputs/bert/case_2.hex"},
    // parameter INPUT_FILE = {ROOT, "/inputs/bert/case_3.hex"},

    parameter int VOCAB_SIZE       = `BERT_VOCAB_SIZE,
    parameter int SEQ_LEN          = `BERT_SEQ_LEN,
    parameter int D_MODEL          = `BERT_D_MODEL,
    parameter int NUM_HEADS        = `BERT_NUM_HEADS,
    parameter int D_K              = `BERT_D_K,
    parameter int D_V              = `BERT_D_V,
    parameter int D_FF             = `BERT_D_FF,
    parameter int P                = `BERT_P,
    parameter int VOCAB_AW         = `BERT_VOCAB_AW
);
    localparam bit CHECK_REFERENCE = REFERENCE_ROOT != "";
    localparam int INPUT_CASE =
        INPUT_FILE == ({ROOT, "/inputs/bert/case_1.hex"}) ? 1 :
        INPUT_FILE == ({ROOT, "/inputs/bert/case_2.hex"}) ? 2 :
        INPUT_FILE == ({ROOT, "/inputs/bert/case_3.hex"}) ? 3 :
        0; // custom/default file uses the supplied reference directory


    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic ap_start;
    logic [VOCAB_AW-1:0] token_ids [0:SEQ_LEN-1];

    logic ap_done;
    logic ap_idle;
    logic ap_ready;
    logic prediction;
    logic signed [31:0] logit_pos;
    logic signed [31:0] logit_neg;
    logic [2:0] fsm_state;
    // Focused GTKWave trace, enabled with +wave=path/to/bert.fst.
    initial begin : demo_wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, reset, ap_start, fsm_state, ap_done,
                      prediction, logit_neg, logit_pos,
                      dut.embed_busy, dut.enc_busy, dut.enc_layer_id,
                      dut.enc_is_last_layer, dut.cls_busy);
        end
    end

    // Instantiate Top-Level BERT Transformer
    bert_encoder_top #(
        .VOCAB_SIZE(VOCAB_SIZE),
        .SEQ_LEN(SEQ_LEN),
        .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS),
        .D_K(D_K),
        .D_V(D_V),
        .D_FF(D_FF),
        .P(P),
        .VOCAB_AW(VOCAB_AW),
        .TOKEN_EMBED_FILE({MEM_DIR, "/token_embed.mem"}),
        .POS_EMBED_FILE  ({MEM_DIR, "/pos_embed.mem"}),
        .W_CLS_FILE      ({MEM_DIR, "/w_cls.mem"}),
        .B_CLS_FILE      ({MEM_DIR, "/b_cls.mem"}),
        .WQ_FILE         ({MEM_DIR, "/top_wq.mem"}),
        .WK_FILE         ({MEM_DIR, "/top_wk.mem"}),
        .WV_FILE         ({MEM_DIR, "/top_wv.mem"}),
        .WO_FILE         ({MEM_DIR, "/top_wo.mem"}),
        .LN1_GAMMA_FILE  ({MEM_DIR, "/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE   ({MEM_DIR, "/top_ln1_beta.mem"}),
        .EMBED_LN_GAMMA_FILE({MEM_DIR, "/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE ({MEM_DIR, "/top_embed_ln_beta.mem"}),
        .W1_FILE         ({MEM_DIR, "/top_w1.mem"}),
        .B1_FILE         ({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE         ({MEM_DIR, "/top_w2.mem"}),
        .B2_FILE         ({MEM_DIR, "/top_b2.mem"}),
        .LN2_GAMMA_FILE  ({MEM_DIR, "/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE   ({MEM_DIR, "/top_ln2_beta.mem"})
    ) dut (
        .clk(clk),
        .reset(reset),
        .ap_start(ap_start),
        .token_ids(token_ids),
        .ap_done(ap_done),
        .ap_idle(ap_idle),
        .ap_ready(ap_ready),
        .prediction(prediction),
        .logit_pos(logit_pos),
        .logit_neg(logit_neg),
        .fsm_state(fsm_state)
    );

    // ─── Cycle & Phase Tracking ─────────────────────────────────────────────
    int total_cycles;
    int embed_start_cyc, embed_cycles;
    int l0_start_cyc,    l0_cycles;
    int l1_start_cyc,    l1_cycles;
    int cls_start_cyc,   cls_cycles;

    logic [2:0] prev_state;

    always_ff @(posedge clk) begin
        if (reset) begin
            total_cycles <= 0;
            prev_state   <= 3'd0;
        end else begin
            total_cycles <= total_cycles + 1;
            prev_state   <= fsm_state;

            // Detect state transitions
            if (fsm_state != prev_state) begin
                case (fsm_state)
                    3'd1: begin
                        $display("[Cycle %0d] FSM -> S_EMBED: On-Chip Token & Position Embedding...", total_cycles);
                        embed_start_cyc = total_cycles;
                    end
                    3'd2: begin
                        embed_cycles = total_cycles - embed_start_cyc;
                        $display("[Cycle %0d] FSM -> S_ENC_L0: Running Physical Encoder Block (Layer 0, full 32 rows; embedding took %0d cycles)...", total_cycles, embed_cycles);
                        $display("  DEBUG X packed row 0 = %h", dut.u_encoder.u_x.myBram.memory[0]);
                        l0_start_cyc = total_cycles;
                    end
                    3'd3: begin
                        l0_cycles = total_cycles - l0_start_cyc;
                        $display("[Cycle %0d] FSM -> S_ENC_L1: Running Layer 1 with [CLS] LAST-LAYER OPTIMIZATION (Row 0 only; Layer 0 took %0d cycles)...", total_cycles, l0_cycles);
                        $display("  DEBUG X packed row 0 = %h", dut.u_encoder.u_x.myBram.memory[0]);
                        l1_start_cyc = total_cycles;
                    end
                    3'd4: begin
                        l1_cycles = total_cycles - l1_start_cyc;
                        $display("[Cycle %0d] FSM -> S_CLASSIFY: Terminal Classifier Head (Layer 1 took %0d cycles)...", total_cycles, l1_cycles);
                        $display("  DEBUG: cls_vec[0..7] = %0d, %0d, %0d, %0d, %0d, %0d, %0d, %0d",
                                 dut.cls_vec[0], dut.cls_vec[1], dut.cls_vec[2], dut.cls_vec[3],
                                 dut.cls_vec[4], dut.cls_vec[5], dut.cls_vec[6], dut.cls_vec[7]);
`ifdef BERT_DEBUG
                        // Debug only (compile with -DBERT_DEBUG): classifier internals
                        $display("  DEBUG: w_neg[0..3] = %0d, %0d, %0d, %0d",
                                 dut.u_cls_head.w_neg[0], dut.u_cls_head.w_neg[1], dut.u_cls_head.w_neg[2], dut.u_cls_head.w_neg[3]);
                        $display("  DEBUG: b_neg = %0d, b_pos = %0d",
                                 dut.u_cls_head.b_neg, dut.u_cls_head.b_pos);
`endif
                        cls_start_cyc = total_cycles;
                    end
                    3'd5: begin
                        cls_cycles = total_cycles - cls_start_cyc;
                        $display("[Cycle %0d] FSM -> S_DONE: Complete SST-2 Inference Finished!", total_cycles);
                    end
                endcase
            end
        end
    end

    initial begin
        reset    = 1'b1;
        ap_start = 1'b0;

        // Initialize 32-token input sequence:
        // Index 0: 101 ([CLS] token)
        // Indices 1..31: Realistic SST-2 token IDs within [0, 2047]
        token_ids[0]  = 11'd101;  // [CLS]
        token_ids[1]  = 11'd6;    // "a"
        token_ids[2]  = 11'd259;  // "great"
        token_ids[3]  = 11'd1137; // "movie"
        token_ids[4]  = 11'd2005; // "for"
        token_ids[5]  = 11'd118;  // "the"
        token_ids[6]  = 11'd39;   // "whole"
        token_ids[7]  = 11'd90;   // "family"
        token_ids[8]  = 11'd1012; // "."
        token_ids[9]  = 11'd102;  // [SEP]
        for (int i = 10; i < SEQ_LEN; i++) token_ids[i] = 11'd0; // [PAD]

        begin
            int tf;
            tf = $fopen(INPUT_FILE, "r");
            if (tf != 0) begin
                $fclose(tf);
                $readmemh(INPUT_FILE, token_ids);
            end else $fatal(1,"Cannot open input: %s",INPUT_FILE);
        end

        repeat (5) @(posedge clk);
        reset = 1'b0;
        repeat (3) @(posedge clk);

        $display("================================================================================");
        $display("   TESTBENCH: Top-Level BERT Sentiment Transformer (bert_encoder_top)");
        $display("   VOCAB=%0d, SEQ_LEN=%0d, D_MODEL=%0d, HEADS=%0d, D_K=%0d, D_FF=%0d",
                 VOCAB_SIZE, SEQ_LEN, D_MODEL, NUM_HEADS, D_K, D_FF);
        $display("   [CLS] Token Sequence Ingested: [CLS]=%0d, Words=[%0d, %0d, %0d, %0d...]",
                 token_ids[0], token_ids[1], token_ids[2], token_ids[3], token_ids[4]);
        $display("================================================================================");

        // Assert ap_start
        @(negedge clk);
        ap_start = 1'b1;
        @(negedge clk);
        ap_start = 1'b0;

        // Wait for ap_done with timeout
        while (!ap_done && total_cycles < 5000000) begin
            @(posedge clk);
        end

        if (!ap_done) begin
            $fatal(1, "[FAIL] Timeout waiting for ap_done! (%0d cycles)", total_cycles);
        end

        repeat (2) @(posedge clk);

        $display("================================================================================");
        $display("   SST-2 INFERENCE SUMMARY & BENCHMARK REPORT");
        $display("================================================================================");
        $display("Phase 1: Embedding Layer Execution:         %6d cycles", embed_cycles);
        $display("Phase 2: Layer 0 Encoder Block (Full 32):   %6d cycles", l0_cycles);
        $display("Phase 3: Layer 1 Encoder Block ([CLS] Opt): %6d cycles", l1_cycles);
        $display("Phase 4: Classifier Head Execution:         %6d cycles", cls_cycles);
        $display("--------------------------------------------------------------------------------");
        $display("TOTAL INFERENCE LATENCY:                    %6d cycles", total_cycles);
        $display("================================================================================");

        // Verification of [CLS] optimization
        $display(">>> [CLS] OPTIMIZATION BENCHMARK VERIFICATION <<<");
        $display("  Layer 0 Compute (32 tokens): %0d cycles", l0_cycles);
        $display("  Layer 1 Compute ([CLS] only): %0d cycles", l1_cycles);
        $display("  Cycles Saved on Layer 1:      %0d cycles (%0.1f%% reduction!)",
                 (l0_cycles - l1_cycles),
                 100.0 * real'(l0_cycles - l1_cycles) / real'(l0_cycles));

        // +cls_off: the comparison run with the last-layer optimisation disabled
        if ($test$plusargs("cls_off")) begin
            $display("  [INFO] [CLS] last-layer optimisation is off for this run");
        end else if (l1_cycles >= l0_cycles) begin
            $fatal(1, "[FAIL] Layer 1 ([CLS] opt) did not execute faster than Layer 0!");
        end else begin
            $display("  [VERIFIED] Layer 1 executed significantly faster than Layer 0 due to [CLS] skip!");
        end

        // Output Sentiment Logits & Prediction
        $display("--------------------------------------------------------------------------------");
        $display("FINAL SENTIMENT PREDICTION:");
        $display("  Logit Neg (Class 0): %0d", logit_neg);
        $display("  Logit Pos (Class 1): %0d", logit_pos);
        $display("  Predicted Class:     %0d -> %s",
                 prediction, (prediction ? "POSITIVE SENTIMENT (1)" : "NEGATIVE SENTIMENT (0)"));
        $display("--------------------------------------------------------------------------------");

        // Optional comparison with locally generated references
        if (CHECK_REFERENCE) begin
            logic signed [7:0]  expected_cls_vec [0:D_MODEL-1];
            logic signed [31:0] expected_logits  [0:1];
            logic               expected_pred;
            int                 cls_errors;


            cls_errors = 0;
            if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/expected_cls_vec.mem"}, expected_cls_vec);
            if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR, "/expected_logits.mem"},  expected_logits);

            expected_pred = (expected_logits[1] > expected_logits[0]) ? 1'b1 : 1'b0;

            for (int i = 0; i < D_MODEL; i++) begin
                if (CHECK_REFERENCE && ($signed(dut.cls_vec[i]) !== expected_cls_vec[i])) begin
                    $display("[MISMATCH] cls_vec[%0d]: got %0d, expected %0d",
                             i, $signed(dut.cls_vec[i]), expected_cls_vec[i]);
                    cls_errors++;
                end
            end

            if (CHECK_REFERENCE && (logit_neg !== expected_logits[0])) begin
                $display("[MISMATCH] logit_neg: got %0d, expected %0d", logit_neg, expected_logits[0]);
                cls_errors++;
            end
            if (CHECK_REFERENCE && (logit_pos !== expected_logits[1])) begin
                $display("[MISMATCH] logit_pos: got %0d, expected %0d", logit_pos, expected_logits[1]);
                cls_errors++;
            end
            if (prediction !== expected_pred) begin
                $display("[MISMATCH] prediction: got %0d, expected %0d", prediction, expected_pred);
                cls_errors++;
            end

            if (cls_errors != 0) begin
                $fatal(1, "[FAIL] %0d bit-exact golden verification mismatches in bert_encoder_top!", cls_errors);
            end else begin
                $display("  [VERIFIED] All %0d [CLS] features and both final logits bit-exact with Python golden model!", D_MODEL);
            end
        end

        $display("================================================================================");
        if (CHECK_REFERENCE) $display(">>> PASS: FULL BERT TRANSFORMER TOP SIMULATION SUCCESSFUL! <<<");
        $display("================================================================================");

        $display("HDL_OUTPUT_READY: compare printed logits/tokens with local Python");
        $finish;
    end

initial begin #200000000; $fatal(1,"submission watchdog timeout"); end
endmodule

