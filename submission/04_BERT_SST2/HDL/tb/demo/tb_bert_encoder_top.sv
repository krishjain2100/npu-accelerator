`timescale 1ns / 1ps
`include "bert_params.svh"

module tb_bert_encoder_top #(
    parameter ROOT = ".",
    parameter MEM_DIR              = {ROOT, "/04_BERT_SST2/HDL/mem/p16"},
    parameter INPUT_FILE = {ROOT, "/inputs/bert/case_1.hex"},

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
                        embed_start_cyc = total_cycles;
                    end
                    3'd2: begin
                        embed_cycles = total_cycles - embed_start_cyc;
                        l0_start_cyc = total_cycles;
                    end
                    3'd3: begin
                        l0_cycles = total_cycles - l0_start_cyc;
                        l1_start_cyc = total_cycles;
                    end
                    3'd4: begin
                        l1_cycles = total_cycles - l1_start_cyc;
                        cls_start_cyc = total_cycles;
                    end
                    3'd5: begin
                        cls_cycles = total_cycles - cls_start_cyc;
                    end
                endcase
            end
        end
    end

    initial begin
        reset    = 1'b1;
        ap_start = 1'b0;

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

        // Verification of [CLS] optimization
        if (l1_cycles >= l0_cycles) begin
            $fatal(1, "[FAIL] Layer 1 ([CLS] opt) did not execute faster than Layer 0!");
        end

        // Output Sentiment Logits & Prediction

        $finish;
    end

    initial begin
        #200000000;
        $fatal(1, "Simulation timed out");
    end
endmodule

