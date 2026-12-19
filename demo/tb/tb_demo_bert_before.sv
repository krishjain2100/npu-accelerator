// ============================================================================
// tb_demo_bert_before.sv
//
// Demo testbench for the pre-optimisation bert_encoder_top: runs one SST-2
// inference, dumps the waveform for the demo views and prints the hardware
// outputs as RESULT lines.
// testing/prepare_inputs.py --variant bert-before adds the output checks and runs it.
//
// +wave=path/to/trace.fst   enable the waveform
//
// Builds against demo/rtl_before/, the BERT RTL at commit d1d1bbe, before the
// packed X RAM: it dumps the ping-pong buffers and the per-head byte reload.
// ============================================================================
`timescale 1ns / 1ps
`include "bert_params.svh"

module tb_demo_bert_before #(
    parameter int VOCAB_SIZE = `BERT_VOCAB_SIZE,
    parameter int SEQ_LEN    = `BERT_SEQ_LEN,
    parameter int D_MODEL    = `BERT_D_MODEL,
    parameter int NUM_HEADS  = `BERT_NUM_HEADS,
    parameter int D_K        = `BERT_D_K,
    parameter int D_V        = `BERT_D_V,
    parameter int D_FF       = `BERT_D_FF,
    parameter int P          = `BERT_P,
    parameter int VOCAB_AW   = `BERT_VOCAB_AW,
    parameter MEM_DIR        = `BERT_MEM_DIR
);

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset;
    logic ap_start;
    logic [VOCAB_AW-1:0] token_ids [0:SEQ_LEN-1];
    logic ap_done, ap_idle, ap_ready;
    logic prediction;
    logic signed [31:0] logit_pos, logit_neg;
    logic [2:0] fsm_state;
    logic [31:0] total_cycles;   // cycles from ap_start to ap_done

    bert_encoder_top #(
        .VOCAB_SIZE(VOCAB_SIZE), .SEQ_LEN(SEQ_LEN), .D_MODEL(D_MODEL),
        .NUM_HEADS(NUM_HEADS), .D_K(D_K), .D_V(D_V), .D_FF(D_FF),
        .P(P), .VOCAB_AW(VOCAB_AW),
        .TOKEN_EMBED_FILE   ({MEM_DIR, "/token_embed.mem"}),
        .POS_EMBED_FILE     ({MEM_DIR, "/pos_embed.mem"}),
        .W_CLS_FILE         ({MEM_DIR, "/w_cls.mem"}),
        .B_CLS_FILE         ({MEM_DIR, "/b_cls.mem"}),
        .WQ_FILE            ({MEM_DIR, "/top_wq.mem"}),
        .WK_FILE            ({MEM_DIR, "/top_wk.mem"}),
        .WV_FILE            ({MEM_DIR, "/top_wv.mem"}),
        .WO_FILE            ({MEM_DIR, "/top_wo.mem"}),
        .LN1_GAMMA_FILE     ({MEM_DIR, "/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE      ({MEM_DIR, "/top_ln1_beta.mem"}),
        .EMBED_LN_GAMMA_FILE({MEM_DIR, "/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE ({MEM_DIR, "/top_embed_ln_beta.mem"}),
        .W1_FILE            ({MEM_DIR, "/top_w1.mem"}),
        .B1_FILE            ({MEM_DIR, "/top_b1.mem"}),
        .W2_FILE            ({MEM_DIR, "/top_w2.mem"}),
        .B2_FILE            ({MEM_DIR, "/top_b2.mem"}),
        .LN2_GAMMA_FILE     ({MEM_DIR, "/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE      ({MEM_DIR, "/top_ln2_beta.mem"})
    ) dut (
        .clk, .reset, .ap_start, .token_ids,
        .ap_done, .ap_idle, .ap_ready,
        .prediction, .logit_pos, .logit_neg, .fsm_state
    );

    always_ff @(posedge clk)
        if (reset || ap_start) total_cycles <= 0;
        else if (!ap_done)     total_cycles <= total_cycles + 1;

    // ─── Waveform ───────────────────────────────────────────────────────────
    initial begin : wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            // flow: top FSM, block stage, head 0 and FFN, result
            $dumpvars(0, clk, ap_start, fsm_state, total_cycles, ap_done,
                      prediction, logit_neg, logit_pos,
                      dut.enc_layer_id, dut.enc_busy, dut.enc_is_last_layer, dut.cls_busy,
                      dut.u_encoder.state, dut.u_encoder.u_ffn.state,
                      dut.u_encoder.u_mhsa.gen_heads[0].u_head.state,
                      dut.u_encoder.u_mhsa.gen_heads[0].u_head.mm_c_row);
            // Before the packed X RAM: ping-pong buffers, then one byte per cycle into each head's X copy
            $dumpvars(0, dut.ld_cnt, dut.buf_a_we, dut.buf_b_we, dut.enc_x_we,
                      dut.u_encoder.u_mhsa.gen_heads[0].u_head.x_we,
                      dut.u_encoder.u_mhsa.gen_heads[1].u_head.x_we,
                      dut.u_encoder.u_mhsa.gen_heads[2].u_head.x_we,
                      dut.u_encoder.u_mhsa.gen_heads[3].u_head.x_we,
                      dut.u_encoder.u_mhsa.gen_heads[0].u_head.x_waddr);
        end
    end

    // ─── Stimulus and outputs ───────────────────────────────────────────────
    initial begin
        $readmemh({MEM_DIR, "/input_tokens.mem"}, token_ids);
        reset    = 1'b1;
        ap_start = 1'b0;
        repeat (5) @(posedge clk);
        reset = 1'b0;
        repeat (3) @(posedge clk);

        $write("RESULT tokens");
        for (int i = 0; i < SEQ_LEN; i++) $write(" %0d", token_ids[i]);
        $display("");

        @(negedge clk) ap_start = 1'b1;
        @(negedge clk) ap_start = 1'b0;
        while (!ap_done) @(posedge clk);
        @(posedge clk);

        $write("RESULT cls_vec");
        for (int i = 0; i < D_MODEL; i++) $write(" %0d", $signed(dut.cls_vec[i]));
        $display("");
        $display("RESULT logit_neg %0d", logit_neg);
        $display("RESULT logit_pos %0d", logit_pos);
        $display("RESULT prediction %0d", prediction);
        $display("RESULT cycles %0d", total_cycles);
        $finish;
    end

endmodule
