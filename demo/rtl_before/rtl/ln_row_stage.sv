// ============================================================================
// ln_row_stage.sv
//
// One LayerNorm pass over a packed row buffer, as used twice per transformer
// block (LN1 after attention, LN2 after the FFN). For each of num_rows rows:
//   1. gather   : read the row's DM_GROUPS packed groups from the source RAM
//   2. normalize: run layernorm over the full D_MODEL-wide row
//   3. scatter  : emit the normalized row one P-lane group per cycle (wr_*)
//
// Handshake with the parent FSM:
//   clear  - pulse on the edge the parent enters its stage; resets the row and
//            group counters.
//   en     - high while the parent is in its stage; the sequencer only steps
//            while en is high.
//   finish - combinational; high in the cycle that emits the last group of
//            the last row, so the parent leaves its stage on that same edge.
// ============================================================================
`timescale 1ns / 1ps

module ln_row_stage #(
    parameter int D_MODEL    = 64,
    parameter int P          = 16,
    parameter int NUM_LAYERS = 2,
    parameter int AW         = 16,
    parameter logic signed [16:0] MULT  = 17'sd1,
    parameter logic        [5:0]  SHIFT = 6'd8,
    parameter GAMMA_FILE     = "",
    parameter BETA_FILE      = ""
)(
    input  logic                     clk,
    input  logic                     reset,
    input  logic                     clear,
    input  logic                     en,
    input  logic                     layer_id,
    input  logic [15:0]              num_rows,

    // source row buffer (synchronous read, one cycle latency)
    output logic [AW-1:0]            rd_addr,
    input  logic [P-1:0][7:0]        rd_data,

    // normalized output, one group per cycle while wr_en is high
    output logic                     wr_en,
    output logic [15:0]              wr_row,
    output logic [15:0]              wr_grp,
    output logic signed [P-1:0][7:0] wr_data,

    output logic                     finish
);
    localparam int DM_GROUPS = (D_MODEL + P - 1) / P;

    typedef enum logic [2:0] {
        RD_ADDR,
        RD_WAIT,
        RD_CAPTURE,
        LN_START,
        LN_WAIT,
        SCATTER
    } sub_t;

    sub_t sub;
    logic [15:0] row_cnt, grp_cnt, wr_cnt;
    logic signed [D_MODEL-1:0][7:0] row_buf;

    // ─── LayerNorm over one full row ─────────────────────────────────────────
    logic                            ln_start;
    logic                            ln_out_valid;
    logic signed [D_MODEL-1:0][7:0]  ln_out_data;

    layernorm #(
        .D(D_MODEL),
        .P(D_MODEL),
        .NUM_LAYERS(NUM_LAYERS),
        .MULT(MULT),
        .SHIFT(SHIFT),
        .GAMMA_FILE(GAMMA_FILE),
        .BETA_FILE(BETA_FILE)
    ) u_ln (
        .clk, .reset, .start(ln_start),
        .layer_id(layer_id),
        .in_data(row_buf),
        .out_valid(ln_out_valid),
        .out_data(ln_out_data),
        .busy(),
        .done()
    );

    // ─── Sequencer ───────────────────────────────────────────────────────────
    assign finish = en && (sub == SCATTER) && (wr_cnt + 1 >= DM_GROUPS)
                       && (row_cnt + 1 >= num_rows);

    always_ff @(posedge clk) begin
        if (reset) begin
            sub      <= RD_ADDR;
            row_cnt  <= '0;
            grp_cnt  <= '0;
            wr_cnt   <= '0;
            wr_en    <= 1'b0;
            row_buf  <= '0;
            rd_addr  <= '0;
            ln_start <= 1'b0;
        end else begin
            ln_start <= 1'b0;
            if (clear) begin
                sub     <= RD_ADDR;
                row_cnt <= '0;
                grp_cnt <= '0;
                wr_en   <= 1'b0;
            end else if (en) begin
                case (sub)
                    RD_ADDR: begin
                        rd_addr <= AW'(row_cnt * DM_GROUPS + grp_cnt);
                        sub     <= RD_WAIT;
                    end
                    RD_WAIT: sub <= RD_CAPTURE;   // synchronous RAM latency
                    RD_CAPTURE: begin
                        for (int l = 0; l < P; l++)
                            row_buf[grp_cnt * P + l] <= rd_data[l];
                        if (grp_cnt + 1 < DM_GROUPS) begin
                            grp_cnt <= grp_cnt + 1;
                            sub     <= RD_ADDR;
                        end else begin
                            sub <= LN_START;
                        end
                    end
                    LN_START: begin
                        ln_start <= 1'b1;
                        sub      <= LN_WAIT;
                    end
                    LN_WAIT: begin
                        if (ln_out_valid) begin
                            wr_cnt  <= '0;
                            wr_en   <= 1'b1;
                            sub     <= SCATTER;
                        end
                    end
                    SCATTER: begin
                        if (wr_cnt + 1 < DM_GROUPS) begin
                            wr_cnt <= wr_cnt + 1;
                        end else begin
                            wr_en <= 1'b0;
                            if (row_cnt + 1 < num_rows) begin
                                row_cnt <= row_cnt + 1;
                                grp_cnt <= '0;
                                sub     <= RD_ADDR;
                            end
                        end
                    end
                    default: begin
                        sub     <= RD_ADDR;
                        grp_cnt <= '0;
                        wr_cnt  <= '0;
                        wr_en   <= 1'b0;
                    end
                endcase
            end
        end
    end

    assign wr_row = row_cnt;
    assign wr_grp = wr_cnt;
    always_comb
        for (int l = 0; l < P; l++) wr_data[l] = ln_out_data[wr_cnt * P + l];
endmodule
