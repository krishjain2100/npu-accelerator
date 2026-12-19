`timescale 1ns/1ps
// Exercises the public wrapper handshake, including slot reuse and held results.
module tb_unified_cnn_stream;
    parameter int P=8,AUDIO_K_PAR=16,LENET_IMAGE_SLOTS=2,AUDIO_IMAGE_SLOTS=3;
    parameter int AUDIO_S0=8,AUDIO_S1=5,AUDIO_S2=7,AUDIO_S3=6,AUDIO_S4=7,
                  AUDIO_S5=5,AUDIO_S6=7,AUDIO_S7=6,AUDIO_S8=7;
    localparam int LR=1024/P, AR=(490+P-1)/P;
    logic clk=0,reset=1,start=0,in_we=0,result_ready=0;
    logic [2:0] model_sel=0;
    logic [15:0] param_0=0,param_1=0,in_addr=0,out_group_addr=0;
    logic [P-1:0] in_mask='0,out_logits_mask;
    logic signed [P-1:0][7:0] in_data='0;
    logic signed [P-1:0][31:0] out_logits;
    logic [15:0] pred_class,gen_tokens_count,last_gen_token;
    logic [31:0][15:0] gen_token_ids;
    logic [31:0] result_id;
    logic [63:0] total_cycles;
    logic busy,done,input_ready,result_valid;
    logic [P*8-1:0] lenet_input[0:LR-1],audio_input[0:AR-1];
    logic [P*32-1:0] lenet_expected[0:(10+P-1)/P-1],audio_expected[0:(12+P-1)/P-1];
    int ticks=0,accepted[0:2],finished[0:2];
    always #5 clk=~clk;
    always @(posedge clk)begin
        ticks<=ticks+1;
        if(ticks>1200000)$fatal(1,"unified CNN stream timeout");
    end
    unified_accelerator_top #(.P(P),.AUDIO_K_PAR(AUDIO_K_PAR),
        .LENET_IMAGE_SLOTS(LENET_IMAGE_SLOTS),.AUDIO_IMAGE_SLOTS(AUDIO_IMAGE_SLOTS),
        .AUDIO_S0(AUDIO_S0),.AUDIO_S1(AUDIO_S1),.AUDIO_S2(AUDIO_S2),
        .AUDIO_S3(AUDIO_S3),.AUDIO_S4(AUDIO_S4),.AUDIO_S5(AUDIO_S5),
        .AUDIO_S6(AUDIO_S6),.AUDIO_S7(AUDIO_S7),.AUDIO_S8(AUDIO_S8)) dut(.*);

    task automatic send_one(input int model,input int id);
        int rows,valid;
        rows=(model==1)?LR:AR;
        valid=(model==1)?1024:490;
        while(!input_ready)@(negedge clk);
        for(int r=0;r<rows;r++)begin
            @(negedge clk);
            if(!input_ready)$fatal(1,"input readiness dropped during a frame");
            in_we=1;in_addr=r;
            in_data=(model==1)?lenet_input[r]:audio_input[r];
            in_mask='0;
            for(int l=0;l<P;l++)if(r*P+l<valid)in_mask[l]=1;
        end
        @(negedge clk);in_we=0;start=1;
        if(!input_ready)$fatal(1,"start without a free slot");
        @(negedge clk);start=0;accepted[id]=ticks;
    endtask

    task automatic receive_one(input int model,input int id);
        int classes,best;
        logic signed [31:0] value,best_value;
        logic [P*32-1:0] held_logits;
        logic [15:0] held_class;
        classes=(model==1)?10:12;
        while(!result_valid)@(negedge clk);
        if(result_id!==id)$fatal(1,"model %0d result ID %0d expected %0d",model,result_id,id);
        if(done)$fatal(1,"done while result_ready is low");
        out_group_addr=0;#1;
        held_logits=out_logits;held_class=pred_class;
        repeat(20)begin
            @(negedge clk);
            if(!result_valid || result_id!==id || done || out_logits!==held_logits || pred_class!==held_class)
                $fatal(1,"stalled result changed");
        end
        best=-1;best_value=0;
        for(int g=0;g<(classes+P-1)/P;g++)begin
            out_group_addr=g;#1;
            for(int l=0;l<P;l++)if(g*P+l<classes)begin
                value=(model==1)?lenet_expected[g][l*32+:32]:audio_expected[g][l*32+:32];
                if(!out_logits_mask[l] || out_logits[l]!==value)
                    $fatal(1,"model %0d image %0d class %0d got %0d expected %0d",model,id,g*P+l,
                           $signed(out_logits[l]),value);
                if(best<0 || value>best_value)begin best=g*P+l;best_value=value;end
            end
        end
        if(pred_class!==best)$fatal(1,"model %0d image %0d argmax %0d expected %0d",model,id,pred_class,best);
        finished[id]=ticks;
        if(total_cycles!==64'(finished[id]-accepted[id]+1))
            $fatal(1,"model %0d image %0d cycle tag %0d expected %0d",model,id,
                   total_cycles,finished[id]-accepted[id]+1);
        result_ready=1;#1;
        if(!done)$fatal(1,"done missing on result handshake");
        $display("STREAM model=%0d id=%0d class=%0d latency=%0d cycles=%0d",model,id,best,
                 finished[id]-accepted[id],total_cycles);
        @(negedge clk);result_ready=0;out_group_addr=0;
    endtask

    task automatic run_model(input int model);
        model_sel=model;
        #1;
        if(!input_ready || busy)$fatal(1,"model %0d not idle before stream",model);
        fork
            begin for(int id=0;id<3;id++)send_one(model,id);end
            begin for(int id=0;id<3;id++)receive_one(model,id);end
        join
        @(negedge clk);
        if(busy || result_valid || !input_ready)$fatal(1,"model %0d did not drain",model);
        if(finished[1]-finished[0]>=finished[0]-accepted[0])
            $fatal(1,"model %0d did not overlap successive samples",model);
        $display("STREAM_PASS model=%0d gap=%0d first_latency=%0d",model,
                 finished[1]-finished[0],finished[0]-accepted[0]);
    endtask

    task automatic establish_lenet_reference();
        model_sel=1;
        send_one(1,0);
        while(!result_valid)@(negedge clk);
        if(result_id!==0)$fatal(1,"LeNet reference result ID");
        out_group_addr=0;#1;
        for(int g=0;g<(10+P-1)/P;g++)begin
            out_group_addr=g;#1;
            lenet_expected[g]=out_logits;
        end
        out_group_addr=0;
        result_ready=1;
        @(negedge clk);result_ready=0;
        reset=1;repeat(4)@(negedge clk);reset=0;
    endtask

    initial begin
        $readmemh("system_verilog/mem/lenet_unified/tb_lenet_input.hex",lenet_input);
        $readmemh("system_verilog/mem/audio/dscnn_s_unified/audio_input.hex",audio_input);
        $readmemh("system_verilog/mem/audio/dscnn_s_unified/audio_expected.hex",audio_expected);
        repeat(4)@(negedge clk);reset=0;
        establish_lenet_reference();
        run_model(1);
        run_model(2);
        $display("PASS unified CNN streams");
        $finish;
    end
endmodule
