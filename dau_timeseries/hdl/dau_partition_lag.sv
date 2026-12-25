`default_nettype none

// One int32 field of each quad row LAG rows earlier in its partition, or the
// row's change since then, written into another field; the other fields pass
// through (dau_timeseries.temporal:partition_lag_rows is the golden). A ROW
// STAGE: every row in is a row out, so it sits anywhere in a lane's chain,
// beside other stateful stages.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}; field 0 is the partition key. Rows are staged
// grouped by partition in order, so a key change starts a fresh partition,
// and so does a new batch. With v the source field and prev its value LAG
// rows earlier in the partition, cfg_op 0 DIFF writes v - prev, exact in 33
// bits, and 1 SHIFT writes prev. A partition's first LAG rows have no prev
// and take cfg_fill. These are polars' diff(LAG) and shift(LAG), each
// .over(partition), which leave those rows null.
//
// The last LAG source values of the partition wait in a ring of LAG
// entries: a row reads the entry it overwrites. One row per two cycles: the
// result is formed as the row's second word is accepted, while earlier rows
// leave through a two-row queue. cfg_op, cfg_fill and the fields latch on a
// batch's first row. Silent on success. Errors, each consuming the rest of
// the batch and then closing it out: a row torn by input_last on its first
// word is ERR_STREAM; a difference outside int32 is ERR_RANGE (that row and
// those after it are not forwarded), because the fields encode the user's
// columns and a wrapped value would be a wrong answer.
module dau_partition_lag #(
    parameter int LAG = 2
) (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [1:0]  cfg_src_field,
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic        cfg_op,
    input  wire logic [31:0] cfg_fill,
    input  wire logic        input_valid,
    output logic             input_ready,
    input  wire logic [63:0] input_data,
    input  wire logic        input_last,
    output logic             output_valid,
    input  wire logic        output_ready,
    output logic [63:0]      output_data,
    output logic             output_last,
    output logic             status_valid,
    input  wire logic        status_ready,
    output logic             status_error,
    output logic [7:0]       status_error_code
);
    localparam logic [7:0] ERR_STREAM = 8'd2;
    localparam logic [7:0] ERR_RANGE  = 8'd4;
    localparam logic OP_DIFF = 1'b0;
    // a ring index, and a row count from 0 to LAG
    localparam int AW = (LAG > 1) ? $clog2(LAG) : 1;
    localparam int CW = $clog2(LAG + 1);
    localparam int QUEUE = 2;

    if (LAG < 1 || LAG > 256) begin : g_lag_range
        $error("LAG must be in [1, 256]");
    end

    function automatic logic [127:0] place_field(input logic [127:0] row, input logic [1:0] dst, input logic [31:0] value);
        place_field = row;
        place_field[dst*32 +: 32] = value;
    endfunction

    typedef enum logic [1:0] {
        MODE_RUN,      // rows flow
        MODE_DISCARD,  // an error: consume the batch to input_last
        MODE_DRAIN,    // an error: let the forwarded rows leave
        MODE_STATUS    // an error is offered until accepted
    } mode_t;

    mode_t mode;
    logic [7:0] pending_code;

    logic        batch_open;
    logic [1:0]  active_src;
    logic [1:0]  active_dst;
    logic        active_op;
    logic signed [31:0] active_fill;
    logic        word_idx;
    logic [63:0] w0_q;

    // the partition's key, its last LAG source values and how many of its
    // rows have passed, up to LAG
    logic        have_prev;
    logic [31:0] prev_key;
    logic signed [31:0] ring [LAG];
    logic [AW-1:0] ring_ptr;
    logic [CW-1:0] seen;

    logic [127:0] queue_row [QUEUE];
    logic         queue_last[QUEUE];
    logic         rd_ptr;
    logic         wr_ptr;
    logic [1:0]   queue_count;
    logic         out_word;

    wire queue_room = queue_count < 2'(QUEUE);
    assign input_ready = (mode == MODE_DISCARD) || (mode == MODE_RUN && queue_room);

    wire input_fire = input_valid && input_ready;
    wire first_word = input_fire && !word_idx && (mode == MODE_RUN);
    wire torn = first_word && input_last;
    wire row_fire = input_fire && word_idx && (mode == MODE_RUN);

    wire [127:0] row_in = {input_data, w0_q};
    wire [31:0]  row_key = w0_q[31:0];
    wire signed [31:0] value = signed'(row_in[active_src*32 +: 32]);
    wire first = !have_prev || (row_key != prev_key);
    // the rows of the partition ahead of this one, up to LAG
    wire [CW-1:0] earlier = first ? '0 : seen;
    wire signed [31:0] prev = ring[ring_ptr];
    wire full = earlier == CW'(LAG);

    // the result, 33 bits wide so a difference outside int32 is seen, not wrapped
    wire signed [32:0] result = !full ? 33'(active_fill) : ((active_op == OP_DIFF) ? 33'(value) - 33'(prev) : 33'(prev));

    wire range_bad = row_fire && (result[32] != result[31]);
    wire push = row_fire && !range_bad;

    assign output_valid = queue_count != 2'd0;
    assign output_data  = out_word ? queue_row[rd_ptr][127:64] : queue_row[rd_ptr][63:0];
    assign output_last  = out_word && queue_last[rd_ptr];
    wire output_fire = output_valid && output_ready;
    wire pop = output_fire && out_word;

    always_ff @(posedge clk) begin
        if (push) begin
            queue_row[wr_ptr]  <= place_field(row_in, active_dst, result[31:0]);
            queue_last[wr_ptr] <= input_last;
        end
        if (row_fire) begin
            ring[ring_ptr] <= value;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode         <= MODE_RUN;
            pending_code <= 8'd0;
            batch_open   <= 1'b0;
            active_src   <= 2'd0;
            active_dst   <= 2'd0;
            active_op    <= 1'b0;
            active_fill  <= '0;
            word_idx     <= 1'b0;
            w0_q         <= 64'd0;
            have_prev    <= 1'b0;
            prev_key     <= 32'd0;
            ring_ptr     <= '0;
            seen         <= '0;
            rd_ptr       <= 1'b0;
            wr_ptr       <= 1'b0;
            queue_count  <= 2'd0;
            out_word     <= 1'b0;
            status_valid <= 1'b0;
            status_error <= 1'b0;
            status_error_code <= 8'd0;
        end else begin
            if (push) wr_ptr <= !wr_ptr;
            if (pop) rd_ptr <= !rd_ptr;
            queue_count <= queue_count + 2'(push) - 2'(pop);
            if (output_fire) out_word <= !out_word;

            if (first_word) begin
                word_idx <= 1'b1;
                w0_q <= input_data;
                if (!batch_open) begin
                    batch_open  <= 1'b1;
                    active_src  <= cfg_src_field;
                    active_dst  <= cfg_dst_field;
                    active_op   <= cfg_op;
                    active_fill <= signed'(cfg_fill);
                end
            end
            if (row_fire) begin
                word_idx   <= 1'b0;
                batch_open <= !input_last;
                // a batch's last row ends its partitions: the next batch starts
                // fresh even on the same key
                have_prev  <= !input_last;
                prev_key   <= row_key;
                ring_ptr   <= (ring_ptr == AW'(LAG - 1)) ? '0 : ring_ptr + AW'(1);
                seen       <= full ? earlier : earlier + CW'(1);
            end

            case (mode)
                MODE_RUN: begin
                    if (torn) begin
                        word_idx     <= 1'b0;
                        batch_open   <= 1'b0;
                        pending_code <= ERR_STREAM;
                        mode         <= MODE_DRAIN;
                    end else if (range_bad) begin
                        batch_open   <= 1'b0;
                        pending_code <= ERR_RANGE;
                        mode         <= input_last ? MODE_DRAIN : MODE_DISCARD;
                    end
                end
                MODE_DISCARD: begin
                    if (input_fire && input_last) begin
                        mode <= MODE_DRAIN;
                    end
                end
                MODE_DRAIN: begin
                    if (queue_count == 2'd0) begin
                        have_prev    <= 1'b0;
                        status_valid <= 1'b1;
                        status_error <= 1'b1;
                        status_error_code <= pending_code;
                        mode <= MODE_STATUS;
                    end
                end
                MODE_STATUS: begin
                    if (status_ready) begin
                        status_valid <= 1'b0;
                        status_error <= 1'b0;
                        status_error_code <= 8'd0;
                        pending_code <= 8'd0;
                        mode <= MODE_RUN;
                    end
                end
                default: mode <= MODE_RUN;
            endcase
        end
    end
endmodule

`default_nettype wire
