`timescale 1ns/1ps
`include "lenet_params.svh"
// Independent Python tensors for every image, with ordered result IDs,
// ring wraparound, input bubbles, output backpressure, and reset cancellation.
module tb_correctness_6 #(
    // Vivado: set ROOT to the absolute path of the submission folder.
    parameter ROOT = ".",
    // Optional external reference package; empty means print outputs for local comparison.
    parameter REFERENCE_ROOT = "",
    parameter int P=8, K_PAR=8, C1_K_PAR=K_PAR, C2_K_PAR=K_PAR, C3_K_PAR=K_PAR,
    parameter ROM_DIR={ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p8_k8_8_8"},
    parameter REFERENCE_DIR =
        P==4 ? {REFERENCE_ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p4_k8_8_8"} :
        P==16 ? {REFERENCE_ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p16_k8_8_8"} :
        C1_K_PAR==8 ? {REFERENCE_ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p8_k8_8_8"} :
        C3_K_PAR==3 ? {REFERENCE_ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p8_k5_8_3"} :
        {REFERENCE_ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p8_k5_8_2"},
    // Keep ONE INPUT_FILE line active. Compare the printed outputs with local Python.
    parameter INPUT_FILE = P == 4 ? {ROOT, "/inputs/sweep/case_1_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_1_p8.hex"} : {ROOT, "/inputs/sweep/case_1_p16.hex"},
    // parameter INPUT_FILE = P == 4 ? {ROOT, "/inputs/sweep/case_2_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_2_p8.hex"} : {ROOT, "/inputs/sweep/case_2_p16.hex"},
    // parameter INPUT_FILE = P == 4 ? {ROOT, "/inputs/sweep/case_3_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_3_p8.hex"} : {ROOT, "/inputs/sweep/case_3_p16.hex"},

    parameter int IMAGE_SLOTS=3, MEMORY_OPT=2, IMAGES=4,
    parameter bit PACK_ACTIVATIONS=1, STALLS=1, RESET_TEST=1
);
    localparam bit CHECK_REFERENCE = REFERENCE_ROOT != "";
    localparam int INPUT_CASE =
        INPUT_FILE == (P == 4 ? {ROOT, "/inputs/sweep/case_1_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_1_p8.hex"} : {ROOT, "/inputs/sweep/case_1_p16.hex"}) ? 1 :
        INPUT_FILE == (P == 4 ? {ROOT, "/inputs/sweep/case_2_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_2_p8.hex"} : {ROOT, "/inputs/sweep/case_2_p16.hex"}) ? 2 :
        INPUT_FILE == (P == 4 ? {ROOT, "/inputs/sweep/case_3_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_3_p8.hex"} : {ROOT, "/inputs/sweep/case_3_p16.hex"}) ? 3 :
        0; // custom/default file uses the supplied reference directory

    localparam int IG=(1024+P-1)/P, IAW=(IG>1)?$clog2(IG):1;
    localparam int OG=(10+P-1)/P, OAW=(OG>1)?$clog2(OG):1;
    localparam int G1=(6+P-1)/P, PC1=(6+G1-1)/G1;
    localparam int G2=(16+P-1)/P, PC2=(16+G2-1)/G2;
    localparam int P1R=196*G1, P2R=25*G2;
    localparam int P1AW=(P1R>1)?$clog2(P1R):1;
    logic clk=0,reset=1,start=0,in_group_we=0;
    always #5 clk=~clk;
    logic [IAW-1:0] in_group_addr=0;
    logic [P-1:0] in_group_mask='1;
    logic signed [P-1:0][7:0] in_group_data=0;
    wire busy,done,input_ready,result_valid;
    logic result_ready=0;
    wire [31:0] result_id;
    logic [OAW-1:0] out_group_addr=0;
    wire [OAW-1:0] pred_group_addr;
    wire signed [P-1:0][31:0] out_group_data;
    wire [P-1:0] out_group_mask,pred_group_lane;
    logic [P*8-1:0] inputs [IMAGES*IG];
    logic [P*32-1:0] logits [IMAGES*OG];
    logic [PC1*8-1:0] pool1 [IMAGES*P1R];
    logic [PC2*8-1:0] pool2 [IMAGES*P2R];
    integer p1_count[IMAGES],p2_count[IMAGES],accepted_tick[IMAGES];
    integer ticks=0, received=0, accepted=0, first_done=0,last_done=0;
    integer min_gap=2147483647,max_gap=0, max_active=0, cross_overlap=0;
    integer c1_first=0,c1_end=0,c2_first=0,c2_end=0,c3_first=0,c3_end=0,f1_first=0,f1_end=0,f2_first=0;
    bit checking=0;
    wire c2_guard = dut.conv2.stream_guard;
    wire [P1AW:0] c2_committed = dut.c2_committed;
    wire c2_waiting = dut.c2_running && c2_guard &&
                      !dut.conv2.g_line_buf.u_line_buf.ready &&
                      !dut.conv2.g_line_buf.u_line_buf.pixel_valid &&
                      !dut.conv2.g_line_buf.u_line_buf.is_padding &&
                      !dut.conv2.g_line_buf.u_line_buf.read_pending &&
                      ({1'b0, dut.c2_row_addr} >= c2_committed);
    wire c2_working = dut.c2_running && !c2_waiting;
    wire signed [31:0] logit_0 = dut.logits_flat[  0 +: 32];
    wire signed [31:0] logit_1 = dut.logits_flat[ 32 +: 32];
    wire signed [31:0] logit_2 = dut.logits_flat[ 64 +: 32];
    wire signed [31:0] logit_3 = dut.logits_flat[ 96 +: 32];
    wire signed [31:0] logit_4 = dut.logits_flat[128 +: 32];
    wire signed [31:0] logit_5 = dut.logits_flat[160 +: 32];
    wire signed [31:0] logit_6 = dut.logits_flat[192 +: 32];
    wire signed [31:0] logit_7 = dut.logits_flat[224 +: 32];
    wire signed [31:0] logit_8 = dut.logits_flat[256 +: 32];
    wire signed [31:0] logit_9 = dut.logits_flat[288 +: 32];
    // Focused stream trace for the demo sweep; no activation or ROM arrays.
    initial begin : demo_wave
        reg [1023:0] wave_file;
        if ($value$plusargs("wave=%s", wave_file)) begin
            $dumpfile(wave_file);
            $dumpvars(0, clk, reset, start, input_ready, busy,
                      result_valid, result_ready, result_id, ticks,
                      accepted, received, out_group_addr, out_group_data,
                      out_group_mask, pred_group_addr, pred_group_lane,
                      dut.c1_busy, dut.c2_busy, c2_guard, c2_committed,
                      c2_waiting, c2_working,
                      dut.c3_busy, dut.fc1_busy, dut.fc2_busy, dut.c1_bank, dut.c2_bank,
                      dut.logits_valid, logit_0, logit_1, logit_2, logit_3, logit_4,
                      logit_5, logit_6, logit_7, logit_8, logit_9);
        end
    end
    lenet #(.P(P),.K_PAR(K_PAR),.C1_K_PAR(C1_K_PAR),.C2_K_PAR(C2_K_PAR),.C3_K_PAR(C3_K_PAR),
        .C1_SHIFT(6),.C2_SHIFT(9),.C3_SHIFT(9),.FC1_SHIFT(9),
        .IMAGE_SLOTS(IMAGE_SLOTS),.PACK_ACTIVATIONS(PACK_ACTIVATIONS),.MEMORY_OPT(MEMORY_OPT),.OUTPUT_BACKPRESSURE(1),
        .C1_W_FILE({ROM_DIR,"/tb_c1_weights.hex"}),.C1_B_FILE({ROM_DIR,"/tb_c1_bias.hex"}),
        .C2_W_FILE({ROM_DIR,"/tb_c2_weights.hex"}),.C2_B_FILE({ROM_DIR,"/tb_c2_bias.hex"}),
        .C3_W_FILE({ROM_DIR,"/tb_c3_weights.hex"}),.C3_B_FILE({ROM_DIR,"/tb_c3_bias.hex"}),
        .FC1_W_FILE({ROM_DIR,"/tb_fc1_weights.hex"}),.FC1_B_FILE({ROM_DIR,"/tb_fc1_bias.hex"}),
        .FC2_W_FILE({ROM_DIR,"/tb_fc2_weights.hex"}),.FC2_B_FILE({ROM_DIR,"/tb_fc2_bias.hex"})) dut(.*);

    always @(posedge clk) begin
        if (reset) ticks=0;
        else if (checking) begin
            ticks=ticks+1;
            if (ticks > IMAGES*500000+100000) $fatal(1,"stream timeout received=%0d",received);
            if (dut.accept) begin
                if (accepted>=IMAGES) $fatal(1,"extra admission");
                accepted_tick[accepted]=ticks;
                accepted=accepted+1;
            end
            if ($countones(dut.allocated)>max_active) max_active=$countones(dut.allocated);
            if (dut.c1_busy && dut.c2_busy && dut.c1_bank!=dut.c2_bank) cross_overlap++;
            if (dut.p1_we) begin
                if (dut.image_ids[dut.c1_bank]>=IMAGES || dut.pool1_addr>=P1R) $fatal(1,"Pool1 bounds");
                if (CHECK_REFERENCE && (dut.p1_in !== pool1[dut.image_ids[dut.c1_bank]*P1R+dut.pool1_addr]))
                    $fatal(1,"Pool1 image=%0d row=%0d mismatch",dut.image_ids[dut.c1_bank],dut.pool1_addr);
                p1_count[dut.image_ids[dut.c1_bank]]++;
            end
            if (dut.p2_we) begin
                if (dut.image_ids[dut.c2_bank]>=IMAGES || dut.pool2_addr>=P2R) $fatal(1,"Pool2 bounds");
                if (CHECK_REFERENCE && (dut.p2_in !== pool2[dut.image_ids[dut.c2_bank]*P2R+dut.pool2_addr]))
                    $fatal(1,"Pool2 image=%0d row=%0d mismatch",dut.image_ids[dut.c2_bank],dut.pool2_addr);
                p2_count[dut.image_ids[dut.c2_bank]]++;
            end
            if(dut.c1_start && dut.image_ids[dut.c1_next]==0) c1_first=ticks;
            if(dut.c1_drained && dut.image_ids[dut.c1_bank]==0) c1_end=ticks;
            if(dut.c2_start && dut.image_ids[dut.c2_next]==0) c2_first=ticks;
            if(dut.c2_drained && dut.image_ids[dut.c2_bank]==0) c2_end=ticks;
            if(dut.c3_start && result_id==0) c3_first=ticks;
            if(dut.c3_done && result_id==0) c3_end=ticks;
            if(dut.fc1_start && result_id==0) f1_first=ticks;
            if(dut.fc1_done && result_id==0) f1_end=ticks;
            if(dut.fc2_start && result_id==0) f2_first=ticks;
        end
    end
    task automatic load_image(input integer id);
        for(integer r=0;r<IG;r++) begin
            @(negedge clk);
            while(!input_ready) @(negedge clk);
            if(STALLS && (r+id)%31==0) repeat(3) @(negedge clk);
            in_group_we=1;in_group_addr=IAW'(r);in_group_data=inputs[id*IG+r];
            @(negedge clk);in_group_we=0;
        end
        start=1;
        @(negedge clk);start=0;
    endtask
    task automatic consume_image(input integer id);
        integer gap, completed_tick, best;
        logic signed [31:0] best_value;
        logic [319:0] held;
        while(!result_valid) @(negedge clk);
        completed_tick=ticks;
        if(result_id!==id) $fatal(1,"result ID got %0d expected %0d",result_id,id);
        if(p1_count[id]!=P1R || p2_count[id]!=P2R) $fatal(1,"missing/duplicate pooled writes");
        best=-1;best_value=0;
        for(integer g=0;g<OG;g++) begin
            out_group_addr=OAW'(g);#1;
            for(integer l=0;l<P;l++) if(g*P+l<10) begin
                if(CHECK_REFERENCE && (!out_group_mask[l] || out_group_data[l]!==logits[id*OG+g][l*32+:32]))
                    $fatal(1,"logit image=%0d class=%0d got=%0d expected=%0d",id,g*P+l,$signed(out_group_data[l]),$signed(logits[id*OG+g][l*32+:32]));
                $display("LOGIT sample=%0d class=%0d value=%0d",id,g*P+l,$signed(out_group_data[l]));
                if(best<0 || $signed(out_group_data[l])>best_value) begin best=g*P+l;best_value=$signed(out_group_data[l]);end
            end
        end
        if(pred_group_addr!==OAW'(best/P) || pred_group_lane!==(P'(1)<<(best%P))) $fatal(1,"prediction mismatch");
        if(id==0) begin
            first_done=completed_tick;
            $display("FIRST latency=%0d c1_start=%0d c1_drain=%0d c2_start=%0d c2_drain=%0d c3_start=%0d c3_done=%0d fc1_start=%0d fc1_done=%0d fc2_start=%0d done=%0d",completed_tick-accepted_tick[0],c1_first,c1_end,c2_first,c2_end,c3_first,c3_end,f1_first,f1_end,f2_first,completed_tick);
        end else begin
            gap=completed_tick-last_done;
            if(gap<min_gap)min_gap=gap;
            if(gap>max_gap)max_gap=gap;
        end
        $display("COMPLETE image=%0d cycle=%0d latency=%0d",id,completed_tick,completed_tick-accepted_tick[id]);
        $fflush();
        last_done=completed_tick;
        held=dut.logits_flat;
        if(STALLS) repeat((id%5==1)?12000:((id*17)%73)) begin
            @(negedge clk);
            if(!result_valid || result_id!==id || dut.logits_flat!==held) $fatal(1,"stalled result changed");
            if(pred_group_addr!==OAW'(best/P) || pred_group_lane!==(P'(1)<<(best%P)))
                $fatal(1,"stalled prediction changed");
        end
        @(negedge clk);result_ready=1;
        @(negedge clk);result_ready=0;received++;
    endtask
    initial begin
        if(IMAGES<2) $fatal(1,"stream regression requires at least two images to measure overlap and interval");
        $readmemh(INPUT_FILE,inputs);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR,"/tb_stream_logits.hex"},logits);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR,"/tb_stream_pool1.hex"},pool1);
        if (CHECK_REFERENCE) $readmemh({REFERENCE_DIR,"/tb_stream_pool2.hex"},pool2);


        for(integer i=0;i<IMAGES;i++)begin p1_count[i]=0;p2_count[i]=0;end
        repeat(3)@(negedge clk);reset=0;
        if(RESET_TEST) begin
            load_image(0);load_image(1);repeat(100)@(negedge clk);
            reset=1;repeat(3)@(negedge clk);reset=0;
            if(result_valid || busy) $fatal(1,"reset failed to cancel pending work");
        end
        checking=1;
        fork
            begin for(integer i=0;i<IMAGES;i++)load_image(i);end
            begin for(integer i=0;i<IMAGES;i++)consume_image(i);end
        join
        repeat(5)@(negedge clk);
        if(busy || result_valid || !input_ready || accepted!=IMAGES || received!=IMAGES) $fatal(1,"stream failed to drain");
        if(cross_overlap==0) $fatal(1,"no cross-image overlap");
        if (CHECK_REFERENCE) $display("PASS stream P=%0d K=%0d/%0d/%0d slots=%0d memory=%0d images=%0d stalls=%0d reset=%0d first=%0d interval_mean=%0f interval_min=%0d interval_max=%0d occupancy=%0d overlap=%0d",P,C1_K_PAR,C2_K_PAR,C3_K_PAR,IMAGE_SLOTS,MEMORY_OPT,IMAGES,STALLS,RESET_TEST,first_done-accepted_tick[0],1.0*(last_done-first_done)/(IMAGES-1),min_gap,max_gap,max_active,cross_overlap);
        $display("HDL_OUTPUT_READY: compare printed logits/tokens with local Python");
        $finish;
    end
endmodule
