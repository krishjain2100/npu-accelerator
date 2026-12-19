// P-lane output-stationary matrix multiplier. B is stored as packed P-byte words.
module matmul_v2 #(
    parameter int P = 16,
    parameter int AW = 10,
    parameter int BW = 14,
    parameter int K_PAR = 1,
    parameter bit STREAM_ROWS = 1'b0
) (
    //contorl
    input logic clk,
    input logic reset,
    input logic start,

    //A = Mxk, b=kxn and c=mxn
    input logic [15:0] m_dim,
    input logic [15:0] k_dim,
    input logic [15:0] n_dim,

    //it wants to read from A
    output logic [AW-1:0] a_addr,
    input logic [K_PAR-1:0][7:0] a_data,
    //which a row currently being processed
    output logic [15:0] a_row,
    //which A column a_addr points to in that row
    output logic [15:0] a_col,
    // Address-generator strobes. Both describe the request
    // presented to the A memory on this cycle.
    output logic a_issue,
    output logic a_advance_row,
    // A data for the current row can be requested; ISSUE waits while low
    input logic a_ready,

    //starting address of B 
    input logic [BW-1:0] b_base,
    //which addr to read
    output logic [BW-1:0] b_addr,
    //packed word from rom
    input logic [K_PAR*P-1:0][7:0] b_data,

    // One completed group of up to P adjacent output columns.
    output logic c_group_valid,
    output logic [15:0] c_group_row,
    output logic [15:0] c_group_base_col,
    output logic [P-1:0] c_group_mask,
    output logic signed [P-1:0][31:0] c_group_data,

    output logic busy,
    output logic done
);
    //fsm states
    typedef enum logic [1:0] {IDLE, ROW, ISSUE, FLUSH} state_t;
    state_t state;
    //stroe current matmul dims
    logic [15:0] m_r, k_r, n_r;
    //inner loop var
    //base output column of curr grp
    logic [15:0] j, cb;
    //base addrs -- b ka base and col grp ka base
    logic [BW-1:0] base_r, gbase;
    //base addr of current row of A, used to compute a_addr
    logic [AW-1:0] a_rbase;

    logic s0_v, s0_first, s0_last;
    logic [15:0] s0_k, s0_cb, s0_row;
    logic [BW-1:0] s0_gbase;
    logic s1_v, s1_first, s1_last;
    logic [15:0] s1_cb, s1_row;
    logic [K_PAR-1:0][7:0] s1_x;
    logic s2_last;
    logic [15:0] s2_cb, s2_row;
    // the adder tree adds one stage before the accumulator
    logic s3_last;
    logic [15:0] s3_cb, s3_row;
    logic out_last;
    logic [15:0] out_cb, out_row;
    logic [P*32-1:0] acc_flat;
    logic is_last;

    assign busy = (state != IDLE);
    assign a_addr = a_rbase + j;
    assign a_col = j;
    assign a_issue = (state == ISSUE) && a_ready;
    assign a_advance_row = a_issue && is_last &&
                           (cb + P >= n_r) && (a_row != m_r - 1'b1);
    assign is_last = (j == k_r - 16'd1);
    assign b_addr = s0_gbase + s0_k;

    if (K_PAR == 1) begin : g_mac
        mac_array #(.P(P), .WIDTH_IN(8), .WIDTH_ACC(32)) u_mac (
            .clk, .en(s1_v), .first(s1_first), .x(s1_x), .w(b_data), .acc_flat
        );
        assign out_last = s2_last;
        assign out_cb = s2_cb;
        assign out_row = s2_row;
    end else begin : g_mac_tree
        mac_tree_array #(.P(P), .K_PAR(K_PAR), .WIDTH_IN(8), .WIDTH_ACC(32)) u_mac (
            .clk, .en(s1_v), .first(s1_first), .x(s1_x), .w(b_data), .acc_flat
        );
        assign out_last = s3_last;
        assign out_cb = s3_cb;
        assign out_row = s3_row;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            a_row <= '0;
            a_rbase <= '0;
            j <= '0;
            cb <= '0;
            s0_v <= 1'b0;
            s1_v <= 1'b0;
            s2_last <= 1'b0;
            s3_last <= 1'b0;
            c_group_valid <= 1'b0;
            c_group_mask <= '0;
            done <= 1'b0;
        end else begin
            s0_v <= 1'b0;
            done <= 1'b0;

            unique case (state)
                IDLE: if (start) begin
                    m_r <= m_dim;
                    k_r <= k_dim;
                    n_r <= n_dim;
                    base_r <= b_base;
                    a_row <= '0;
                    a_rbase <= '0;
                    state <= ROW;
                end
                ROW: begin
                    j <= '0;
                    cb <= '0;
                    gbase <= base_r;
                    state <= ISSUE;
                end
                ISSUE: if (a_ready) begin
                    s0_v <= 1'b1;
                    s0_first <= (j == 0);
                    s0_last <= is_last;
                    s0_k <= j;
                    s0_gbase <= gbase;
                    s0_cb <= cb;
                    s0_row <= a_row;
                    if (is_last) begin
                        j <= '0;
                        if (cb + P >= n_r) begin
                            if (a_row == m_r - 1'b1) state <= FLUSH;
                            else begin
                                a_row <= a_row + 1'b1;
                                a_rbase <= a_rbase + k_r;
                                if (STREAM_ROWS) begin
                                    // what ROW would do for a dense row
                                    cb <= '0;
                                    gbase <= base_r;
                                end else begin
                                    state <= ROW;
                                end
                            end
                        end else begin
                            cb <= cb + P;
                            gbase <= gbase + k_r;
                        end
                    end else begin
                        j <= j + 1'b1;
                    end
                end
                FLUSH: if (!s0_v && !s1_v && !s2_last && !s3_last && !c_group_valid) begin
                    done <= 1'b1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase

            s1_v <= s0_v;
            s1_first <= s0_first;
            s1_last <= s0_last;
            s1_cb <= s0_cb;
            s1_row <= s0_row;
            s1_x <= a_data;
            s2_last <= s1_v & s1_last;
            s2_cb <= s1_cb;
            s2_row <= s1_row;
            s3_last <= s2_last;
            s3_cb <= s2_cb;
            s3_row <= s2_row;

            c_group_valid <= 1'b0;
            if (out_last) begin
                c_group_valid <= 1'b1;
                c_group_row <= out_row;
                c_group_base_col <= out_cb;
                c_group_data <= acc_flat;
                for (int lane = 0; lane < P; lane++)
                    c_group_mask[lane] <= (out_cb + lane < n_r);
            end
        end
    end
endmodule
