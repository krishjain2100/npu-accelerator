`timescale 1ns/1ps
`include "lenet_params.svh"
module tb_lenet_stream #(
    parameter ROOT = ".",
    parameter int P=8, K_PAR=8, C1_K_PAR=K_PAR, C2_K_PAR=K_PAR, C3_K_PAR=K_PAR,
    parameter ROM_DIR={ROOT, "/06_LeNet_PK_Sweep/HDL/mem/p8_k8_8_8"},
    parameter INPUT_FILE = P == 4 ? {ROOT, "/inputs/sweep/case_1_p4.hex"} : P == 8 ? {ROOT, "/inputs/sweep/case_1_p8.hex"} : {ROOT, "/inputs/sweep/case_1_p16.hex"},

    parameter int IMAGE_SLOTS=3, MEMORY_OPT=2, IMAGES=4,
    parameter bit PACK_ACTIVATIONS=1, STALLS=0, RESET_TEST=0
);
    localparam int IG=(1024+P-1)/P, IAW=(IG>1)?$clog2(IG):1;
    localparam int OG=(10+P-1)/P, OAW=(OG>1)?$clog2(OG):1;
    localparam int G1=(6+P-1)/P;
    localparam int G2=(16+P-1)/P;
    localparam int P1R=196*G1, P2R=25*G2;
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
    integer p1_count[IMAGES],p2_count[IMAGES],accepted_tick[IMAGES];
    integer ticks=0, received=0, accepted=0, first_done=0,last_done=0;
    integer min_gap=2147483647,max_gap=0, max_active=0, cross_overlap=0;
    bit checking=0;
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
                p1_count[dut.image_ids[dut.c1_bank]]++;
            end
            if (dut.p2_we) begin
                if (dut.image_ids[dut.c2_bank]>=IMAGES || dut.pool2_addr>=P2R) $fatal(1,"Pool2 bounds");
                p2_count[dut.image_ids[dut.c2_bank]]++;
            end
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
                if(best<0 || $signed(out_group_data[l])>best_value) begin best=g*P+l;best_value=$signed(out_group_data[l]);end
            end
        end
        if(pred_group_addr!==OAW'(best/P) || pred_group_lane!==(P'(1)<<(best%P))) $fatal(1,"prediction mismatch");
        if(id==0) begin
            first_done=completed_tick;
        end else begin
            gap=completed_tick-last_done;
            if(gap<min_gap)min_gap=gap;
            if(gap>max_gap)max_gap=gap;
        end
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
        $finish;
    end
endmodule
