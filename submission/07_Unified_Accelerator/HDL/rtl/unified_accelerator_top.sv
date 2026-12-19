// ==============================================================================
// unified_accelerator_top.sv
//
// Master Unified Top-Level Accelerator for COL-8085 Inference Hardware.
// Encapsulates 5 Distinct Deep Learning Models & Workloads:
//   1. [3'b000] MLP           : FashionMNIST 3-layer Classification (784 -> 256 -> 128 -> 10)
//   2. [3'b001] CNN (LeNet)   : Image Classification (32x32x1 -> Conv-Pool-Conv-Pool-FC)
//   3. [3'b010] Audio CNN     : DS-CNN-S Speech Commands V1 (49x10 MFCC -> 12 logits)
//   4. [3'b011] BERT          : SST-2 Sentiment Classification (Bi-directional Transformer)
//   5. [3'b100] GPT           : TinyStories Generative LM (Causal Transformer Decoder + KV-Cache)
//
// Pure SystemVerilog, 100% Synthesizable, Vectorized INT8/INT32 Architecture.
// ==============================================================================
`timescale 1ns / 1ps
`include "lenet_params.svh"
`include "bert_params.svh"
`include "gpt_params.svh"
`include "mlp_params.svh"

module unified_accelerator_top #(
    parameter ROOT = ".",
    parameter int P = 8,
    // BERT and GPT lanes, independent of the P-wide bus: tokens reach them through registers
    parameter int TRANSFORMER_P = 16,
    parameter int LENET_IMAGE_SLOTS=2, AUDIO_IMAGE_SLOTS=3,
    parameter int AUDIO_K_PAR=16,
    parameter int AUDIO_S0=8,AUDIO_S1=5,AUDIO_S2=7,AUDIO_S3=6,AUDIO_S4=7,
                  AUDIO_S5=5,AUDIO_S6=7,AUDIO_S7=6,AUDIO_S8=7,
    // Model Selection IDs
    localparam logic [2:0] MODEL_MLP      = 3'b000,
    localparam logic [2:0] MODEL_LENET    = 3'b001,
    localparam logic [2:0] MODEL_AUDIOCNN = 3'b010,
    localparam logic [2:0] MODEL_BERT     = 3'b011,
    localparam logic [2:0] MODEL_GPT      = 3'b100
)(
    input  logic                          clk,
    input  logic                          reset,

    // ── Command & Control Interface ──────────────────────────────────────────
    input  logic                          start,
    input  logic [2:0]                    model_sel,
    input  logic [15:0]                   param_0,      // GPT: prompt_len
    input  logic [15:0]                   param_1,      // GPT: max_gen_len (param_1[0]=kv_cache_en)
    output logic                          busy,
    output logic                          done,
    // CNN stream admission and ordered result handshake. For non-CNN models,
    // input_ready is high only while idle and result_valid follows done.
    output logic                          input_ready,
    output logic                          result_valid,
    input  logic                          result_ready,
    output logic [31:0]                   result_id,

    // ── Universal P×8-bit Packed Input Data Bus (64 bits by default) ────────
    input  logic                          in_we,
    input  logic [15:0]                   in_addr,
    input  logic [P-1:0]                  in_mask,
    input  logic signed [P-1:0][7:0]      in_data,

    // ── Classification Outputs (MLP, LeNet, AudioCNN, BERT) ─────────────────
    input  logic [15:0]                   out_group_addr,
    output logic [15:0]                   pred_class,
    output logic signed [P-1:0][31:0]     out_logits,
    output logic [P-1:0]                  out_logits_mask,

    // ── Generative Outputs (GPT TinyStories) ────────────────────────────────
    output logic [31:0][15:0]             gen_token_ids,
    output logic [15:0]                   gen_tokens_count,
    output logic [15:0]                   last_gen_token,

    // ── Execution Profiler ──────────────────────────────────────────────────
    output logic [63:0]                   total_cycles
);

    // -------------------------------------------------------------------------
    // Internal FSM & Demux / Mux Registers
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        WRAP_IDLE,
        WRAP_RUN,
        WRAP_DONE
    } wrap_state_t;
    wrap_state_t wrap_state;

    logic [2:0] active_model;
    logic [63:0] cycle_cnt;
    logic [63:0] wall_cycle,legacy_total_cycles;
    logic legacy_done;

    localparam int MLP_IN_GROUPS   = (`MLP_D0 + P - 1) / P;
    localparam int MLP_IN_AW       = (MLP_IN_GROUPS > 1) ? $clog2(MLP_IN_GROUPS) : 1;
    localparam int CLASS_GROUPS    = (12 + P - 1) / P;
    localparam int CLASS_GROUP_AW  = (CLASS_GROUPS > 1) ? $clog2(CLASS_GROUPS) : 1;
    localparam int LENET_IN_GROUPS = (`CNN_IN_DEPTH + P - 1) / P;
    localparam int LENET_IN_AW     = (LENET_IN_GROUPS > 1) ? $clog2(LENET_IN_GROUPS) : 1;
    localparam int AUDIO_IN_GROUPS = (49 * 10 + P - 1) / P;
    localparam int AUDIO_IN_AW     = (AUDIO_IN_GROUPS > 1) ? $clog2(AUDIO_IN_GROUPS) : 1;

    // Submodule Start & Done signals
    logic mlp_start, mlp_busy, mlp_done;
    logic lenet_start, lenet_busy, lenet_done;
    logic audio_start, audio_busy, audio_done;
    logic lenet_input_ready,lenet_result_valid,lenet_result_ready;
    logic audio_input_ready,audio_result_valid,audio_result_ready;
    logic [31:0] lenet_result_id,audio_result_id;
    logic bert_start, bert_busy, bert_done;
    logic gpt_start, gpt_busy, gpt_done;

    // Submodule Result signals
    logic [3:0]                mlp_pred;
    logic signed [P-1:0][31:0] mlp_logits;
    logic [P-1:0]              mlp_mask;

    logic [P-1:0]              lenet_mask;
    logic signed [P-1:0][31:0] lenet_logits;
    logic [CLASS_GROUP_AW-1:0] lenet_pred_group;
    logic [P-1:0]              lenet_pred_lane;

    logic [P-1:0]              audio_mask;
    logic signed [P-1:0][31:0] audio_logits;
    logic [3:0]                audio_pred;

    logic                      bert_pred;
    logic signed [31:0]        bert_pos, bert_neg;

    wire [8:0]                 gpt_gen_tokens [0:31];
    logic [15:0]               gpt_tokens_count, gpt_last_token;
    logic [63:0]               gpt_cycles;

    wire cnn_stream_busy=lenet_busy || audio_busy;
    wire [2:0] cur_target_model = busy ? active_model : model_sel;
    assign lenet_start=start && wrap_state==WRAP_IDLE && model_sel==MODEL_LENET &&
                       cur_target_model==MODEL_LENET && lenet_input_ready;
    assign audio_start=start && wrap_state==WRAP_IDLE && model_sel==MODEL_AUDIOCNN &&
                       cur_target_model==MODEL_AUDIOCNN && audio_input_ready;
    assign lenet_result_ready=(active_model==MODEL_LENET) && result_ready;
    assign audio_result_ready=(active_model==MODEL_AUDIOCNN) && result_ready;
    always_comb begin
        case(cur_target_model)
          MODEL_LENET:input_ready=(model_sel==MODEL_LENET) && lenet_input_ready;
          MODEL_AUDIOCNN:input_ready=(model_sel==MODEL_AUDIOCNN) && audio_input_ready;
          default:input_ready=!busy && !reset;
        endcase
        case(active_model)
          MODEL_LENET:begin result_valid=lenet_result_valid;result_id=lenet_result_id;end
          MODEL_AUDIOCNN:begin result_valid=audio_result_valid;result_id=audio_result_id;end
          default:begin result_valid=legacy_done;result_id=0;end
        endcase
    end
    assign done=legacy_done || (result_valid && result_ready &&
                       (active_model==MODEL_LENET || active_model==MODEL_AUDIOCNN));

    // -------------------------------------------------------------------------
    // 1. Model 0: 3-Layer MLP for FashionMNIST
    // -------------------------------------------------------------------------
    // mlp_net defaults to the P=16 tables; the runner repacks them for this P.
    mlp_net #(.P(P),
        .L0_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8/l0_weights.hex"}), .L0_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8/l0_bias.hex"}),
        .L1_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8/l1_weights.hex"}), .L1_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8/l1_bias.hex"}),
        .L2_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8/l2_weights.hex"}), .L2_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/mlp_p8/l2_bias.hex"})
    ) u_mlp (
        .clk(clk), .reset(reset),
        .start(mlp_start),
        .in_group_we(in_we && (cur_target_model == MODEL_MLP)),
        .in_group_addr(in_addr[MLP_IN_AW-1:0]),
        .in_group_mask(in_mask),
        .in_group_data(in_data),
        .busy(mlp_busy), .done(mlp_done),
        .out_group_addr(out_group_addr[CLASS_GROUP_AW-1:0]),
        .out_group_data(mlp_logits),
        .out_group_mask(mlp_mask),
        .pred_class(mlp_pred)
    );

    // -------------------------------------------------------------------------
    // 2. Model 1: LeNet-5 for Images
    // The runner generates these tables for this P.
    // -------------------------------------------------------------------------
    lenet #(.P(P),.IMAGE_SLOTS(LENET_IMAGE_SLOTS),.OUTPUT_BACKPRESSURE(1'b1),
        .C1_SHIFT(6),.C2_SHIFT(9),.C3_SHIFT(9),.FC1_SHIFT(9), // trained model's shifts
        .C1_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_c1_weights.hex"}), .C1_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_c1_bias.hex"}),
        .C2_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_c2_weights.hex"}), .C2_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_c2_bias.hex"}),
        .C3_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_c3_weights.hex"}), .C3_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_c3_bias.hex"}),
        .FC1_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_fc1_weights.hex"}), .FC1_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_fc1_bias.hex"}),
        .FC2_W_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_fc2_weights.hex"}), .FC2_B_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/lenet_p8_k5/tb_fc2_bias.hex"})
    ) u_lenet (
        .clk(clk), .reset(reset),
        .start(lenet_start),
        .in_group_we(in_we && (cur_target_model == MODEL_LENET) && model_sel==MODEL_LENET),
        .in_group_addr(in_addr[LENET_IN_AW-1:0]),
        .in_group_mask(in_mask),
        .in_group_data(in_data),
        .busy(lenet_busy), .done(lenet_done),
        .input_ready(lenet_input_ready),.result_valid(lenet_result_valid),
        .result_ready(lenet_result_ready),.result_id(lenet_result_id),
        .out_group_addr(out_group_addr[CLASS_GROUP_AW-1:0]),
        .out_group_data(lenet_logits),
        .out_group_mask(lenet_mask),
        .pred_group_addr(lenet_pred_group),
        .pred_group_lane(lenet_pred_lane)
    );

    // -------------------------------------------------------------------------
    // 3. Model 2: DS-CNN-S keyword spotting (12 classes).
    // The runner packs either trained weights or an explicitly selected synthetic fixture.
    // -------------------------------------------------------------------------
    audioCNN #(.P(P),.K_PAR(AUDIO_K_PAR),.IMAGE_SLOTS(AUDIO_IMAGE_SLOTS),
        .OUTPUT_BACKPRESSURE(1'b1),.S0(AUDIO_S0),.S1(AUDIO_S1),.S2(AUDIO_S2),
        .S3(AUDIO_S3),.S4(AUDIO_S4),.S5(AUDIO_S5),.S6(AUDIO_S6),
        .S7(AUDIO_S7),.S8(AUDIO_S8),
        .W0_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w0.hex"}), .B0_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b0.hex"}),
        .W1_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w1.hex"}), .B1_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b1.hex"}),
        .W2_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w2.hex"}), .B2_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b2.hex"}),
        .W3_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w3.hex"}), .B3_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b3.hex"}),
        .W4_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w4.hex"}), .B4_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b4.hex"}),
        .W5_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w5.hex"}), .B5_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b5.hex"}),
        .W6_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w6.hex"}), .B6_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b6.hex"}),
        .W7_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w7.hex"}), .B7_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b7.hex"}),
        .W8_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_w8.hex"}), .B8_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_b8.hex"}),
        .WF_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_wf.hex"}), .BF_FILE({ROOT, "/07_Unified_Accelerator/HDL/mem/audio_p8/audio_bf.hex"})
    ) u_audiocnn (
        .clk(clk), .reset(reset),
        .start(audio_start),
        .in_group_we(in_we && (cur_target_model == MODEL_AUDIOCNN) && model_sel==MODEL_AUDIOCNN),
        .in_group_addr(in_addr[AUDIO_IN_AW-1:0]),
        .in_group_mask(in_mask),
        .in_group_data(in_data),
        .out_group_addr(out_group_addr[CLASS_GROUP_AW-1:0]),
        .out_group_data(audio_logits),
        .out_group_mask(audio_mask),
        .pred_class(audio_pred),
        .busy(audio_busy), .done(audio_done),
        .input_ready(audio_input_ready), .result_valid(audio_result_valid),
        .result_ready(audio_result_ready), .result_id(audio_result_id)
    );

    logic [10:0] bert_token_reg [0:31];
    logic [8:0]  gpt_prompt_reg  [0:31];

    always_ff @(posedge clk) begin
        if (reset) begin
            for (int i = 0; i < 32; i++) begin
                bert_token_reg[i] <= '0;
                gpt_prompt_reg[i]  <= '0;
            end
        end else if (in_we) begin
            // Two adjacent packed bytes form one little-endian token. This
            // also works for P=1, where a token arrives over two rows.
            for (int lane = 0; lane < P; lane++) begin
                if (in_mask[lane] && ((in_addr * P + lane) < 64)) begin
                    if (cur_target_model == MODEL_BERT) begin
                        if (((in_addr * P + lane) % 2) == 0)
                            bert_token_reg[(in_addr * P + lane) / 2][7:0] <= in_data[lane];
                        else
                            bert_token_reg[(in_addr * P + lane) / 2][10:8] <= in_data[lane];
                    end
                    if (cur_target_model == MODEL_GPT) begin
                        if (((in_addr * P + lane) % 2) == 0)
                            gpt_prompt_reg[(in_addr * P + lane) / 2][7:0] <= in_data[lane];
                        else
                            gpt_prompt_reg[(in_addr * P + lane) / 2][8] <= in_data[lane];
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. Model 3: BERT for SST-2 Sentiment Classification
    // The runner repacks these tables for TRANSFORMER_P.
    // -------------------------------------------------------------------------
    bert_encoder_top #(
        .P                   (TRANSFORMER_P),
        .TOKEN_EMBED_FILE    ({ROOT, "/04_BERT_SST2/HDL/mem/p16/token_embed.mem"}),
        .POS_EMBED_FILE      ({ROOT, "/04_BERT_SST2/HDL/mem/p16/pos_embed.mem"}),
        .W_CLS_FILE          ({ROOT, "/04_BERT_SST2/HDL/mem/p16/w_cls.mem"}),
        .B_CLS_FILE          ({ROOT, "/04_BERT_SST2/HDL/mem/p16/b_cls.mem"}),
        .WQ_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_wq.mem"}),
        .WK_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_wk.mem"}),
        .WV_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_wv.mem"}),
        .WO_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_wo.mem"}),
        .LN1_GAMMA_FILE      ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE       ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_ln1_beta.mem"}),
        .EMBED_LN_GAMMA_FILE ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE  ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_embed_ln_beta.mem"}),
        .W1_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_w1.mem"}),
        .B1_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_b1.mem"}),
        .W2_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_w2.mem"}),
        .B2_FILE             ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_b2.mem"}),
        .LN2_GAMMA_FILE      ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE       ({ROOT, "/04_BERT_SST2/HDL/mem/p16/top_ln2_beta.mem"})
    ) u_bert (
        .clk(clk), .reset(reset),
        .ap_start(bert_start),
        .token_ids(bert_token_reg),
        .ap_done(bert_done),
        .ap_idle(), .ap_ready(),
        .prediction(bert_pred),
        .logit_pos(bert_pos),
        .logit_neg(bert_neg),
        .fsm_state()
    );

    // -------------------------------------------------------------------------
    // 5. Model 4: GPT Decoder for TinyStories Text Generation
    // The runner repacks these tables for TRANSFORMER_P.
    // -------------------------------------------------------------------------
    gpt_decoder_top #(
        .P                   (TRANSFORMER_P),
        .TOKEN_EMBED_FILE    ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/token_embed.mem"}),
        .POS_EMBED_FILE      ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/pos_embed.mem"}),
        .WQ_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_wq.mem"}),
        .WK_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_wk.mem"}),
        .WV_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_wv.mem"}),
        .WO_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_wo.mem"}),
        .LN1_GAMMA_FILE      ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_ln1_gamma.mem"}),
        .LN1_BETA_FILE       ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_ln1_beta.mem"}),
        .EMBED_LN_GAMMA_FILE ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_embed_ln_gamma.mem"}),
        .EMBED_LN_BETA_FILE  ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_embed_ln_beta.mem"}),
        .W1_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_w1.mem"}),
        .B1_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_b1.mem"}),
        .W2_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_w2.mem"}),
        .B2_FILE             ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_b2.mem"}),
        .LN2_GAMMA_FILE      ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_ln2_gamma.mem"}),
        .LN2_BETA_FILE       ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/top_ln2_beta.mem"}),
        .W_LM_FILE           ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/w_lm.mem"}),
        .B_LM_FILE           ({ROOT, "/05_GPT_TinyStories/HDL/mem/p16/b_lm.mem"})
    ) u_gpt (
        .clk(clk), .reset(reset),
        .start(gpt_start),
        .kv_cache_en(1'b1),
        .prompt_len_in(param_0),
        .max_gen_len_in(param_1),
        .prompt_token_ids(gpt_prompt_reg),
        .gen_token_ids(gpt_gen_tokens),
        .gen_tokens_count(gpt_tokens_count),
        .last_gen_token(gpt_last_token),
        .total_cycles(gpt_cycles),
        .cur_pos_out(),
        .fsm_state(),
        .ap_idle(), .ap_ready(),
        .ap_done(gpt_done)
    );

    // -------------------------------------------------------------------------
    // Wrapper Main Controller FSM
    // -------------------------------------------------------------------------
    localparam int LENET_BW=(LENET_IMAGE_SLOTS>1)?$clog2(LENET_IMAGE_SLOTS):1;
    localparam int AUDIO_BW=(AUDIO_IMAGE_SLOTS>1)?$clog2(AUDIO_IMAGE_SLOTS):1;
    logic [LENET_BW-1:0] lenet_submit_slot,lenet_retire_slot;
    logic [AUDIO_BW-1:0] audio_submit_slot,audio_retire_slot;
    logic [63:0] lenet_accepted_at [0:LENET_IMAGE_SLOTS-1];
    logic [63:0] audio_accepted_at [0:AUDIO_IMAGE_SLOTS-1];
    always_ff @(posedge clk) begin
        if(reset)begin
            wall_cycle<=0;
            lenet_submit_slot<=0;lenet_retire_slot<=0;
            audio_submit_slot<=0;audio_retire_slot<=0;
        end else begin
            wall_cycle<=wall_cycle+1'b1;
            if(lenet_start)begin
                lenet_accepted_at[lenet_submit_slot]<=wall_cycle;
                lenet_submit_slot<=(lenet_submit_slot==LENET_IMAGE_SLOTS-1)?'0:lenet_submit_slot+1'b1;
            end
            if(audio_start)begin
                audio_accepted_at[audio_submit_slot]<=wall_cycle;
                audio_submit_slot<=(audio_submit_slot==AUDIO_IMAGE_SLOTS-1)?'0:audio_submit_slot+1'b1;
            end
            if(lenet_result_valid && lenet_result_ready)
                lenet_retire_slot<=(lenet_retire_slot==LENET_IMAGE_SLOTS-1)?'0:lenet_retire_slot+1'b1;
            if(audio_result_valid && audio_result_ready)
                audio_retire_slot<=(audio_retire_slot==AUDIO_IMAGE_SLOTS-1)?'0:audio_retire_slot+1'b1;
        end
    end
    always_comb begin
        case(active_model)
          MODEL_LENET:total_cycles=lenet_result_valid?
              wall_cycle-lenet_accepted_at[lenet_retire_slot]:64'd0;
          MODEL_AUDIOCNN:total_cycles=audio_result_valid?
              wall_cycle-audio_accepted_at[audio_retire_slot]:64'd0;
          default:total_cycles=legacy_total_cycles;
        endcase
    end
    always_ff @(posedge clk) begin
        if (reset) begin
            wrap_state   <= WRAP_IDLE;
            active_model <= MODEL_MLP;
            cycle_cnt    <= 64'd0;
            legacy_total_cycles <= 64'd0;
            legacy_done  <= 1'b0;
            mlp_start    <= 1'b0;
            bert_start   <= 1'b0;
            gpt_start    <= 1'b0;
        end else begin
            mlp_start   <= 1'b0;
            bert_start  <= 1'b0;
            gpt_start   <= 1'b0;
            legacy_done <= 1'b0;

            case (wrap_state)
                WRAP_IDLE: begin
                    if (lenet_start || audio_start) begin
                        active_model <= model_sel;
                    end else if (start && !cnn_stream_busy && model_sel!=MODEL_LENET && model_sel!=MODEL_AUDIOCNN) begin
                        active_model <= model_sel;
                        wrap_state   <= WRAP_RUN;
                        cycle_cnt    <= 64'd0;
                        case (model_sel)
                            MODEL_MLP:      mlp_start   <= 1'b1;
                            MODEL_BERT:     bert_start  <= 1'b1;
                            MODEL_GPT:      gpt_start   <= 1'b1;
                            default:        mlp_start   <= 1'b1;
                        endcase
                    end else if (in_we && !cnn_stream_busy) begin
                        active_model <= model_sel;
                    end
                end

                WRAP_RUN: begin
                    cycle_cnt <= cycle_cnt + 1'b1;
                    case (active_model)
                        MODEL_MLP:      if (mlp_done)   wrap_state <= WRAP_DONE;
                        MODEL_BERT:     if (bert_done)  wrap_state <= WRAP_DONE;
                        MODEL_GPT:      if (gpt_done)   wrap_state <= WRAP_DONE;
                        default:        wrap_state <= WRAP_DONE;
                    endcase
                end

                WRAP_DONE: begin
                    legacy_done  <= 1'b1;
                    legacy_total_cycles <= cycle_cnt;
                    wrap_state   <= WRAP_IDLE;
                end

                default: begin
                    wrap_state <= WRAP_IDLE;
                    cycle_cnt  <= 64'd0;
                end
            endcase
        end
    end

    assign busy = (wrap_state != WRAP_IDLE) || cnn_stream_busy;

    for (genvar token = 0; token < 32; token++) begin : g_gpt_output
        assign gen_token_ids[token] = (active_model == MODEL_GPT)
                                    ? {7'd0, gpt_gen_tokens[token]} : 16'd0;
    end

    // -------------------------------------------------------------------------
    // Output Result Multiplexer & Argmax Decoding
    // -------------------------------------------------------------------------
    always_comb begin
        out_logits = '0;
        out_logits_mask = '0;
        pred_class = 16'd0;
        gen_tokens_count = 16'd0;
        last_gen_token   = 16'd0;

        case (active_model)
            MODEL_MLP: begin
                out_logits = mlp_logits;
                out_logits_mask = mlp_mask;
                pred_class = {12'd0, mlp_pred};
            end

            MODEL_LENET: begin
                out_logits = lenet_logits;
                out_logits_mask = lenet_mask;
                pred_class = 16'(lenet_pred_group * P);
                for (int lane = 0; lane < P; lane++) begin
                    if (lenet_pred_lane[lane]) begin
                        pred_class = 16'(lenet_pred_group * P + lane);
                    end
                end
            end

            MODEL_AUDIOCNN: begin
                out_logits = audio_logits;
                out_logits_mask = audio_mask;
                pred_class = {12'd0, audio_pred};
            end

            MODEL_BERT: begin
                for (int lane = 0; lane < P; lane++) begin
                    if ((out_group_addr * P + lane) == 0) begin
                        out_logits[lane] = bert_neg;
                        out_logits_mask[lane] = 1'b1;
                    end else if ((out_group_addr * P + lane) == 1) begin
                        out_logits[lane] = bert_pos;
                        out_logits_mask[lane] = 1'b1;
                    end
                end
                pred_class    = {15'd0, bert_pred};
            end

            MODEL_GPT: begin
                gen_tokens_count = gpt_tokens_count;
                last_gen_token   = gpt_last_token;
                pred_class       = gpt_last_token;
            end

            default: begin
                // Defaults assigned above provide safe outputs for an invalid model.
            end
        endcase
    end

endmodule
