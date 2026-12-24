`default_nettype none

// A running function of one int32 field of each quad row over the rows of its
// partition so far, written into another field; the other fields pass
// through (dau_timeseries.temporal:partition_scan_rows is the golden). A ROW
// STAGE: every row in is a row out, so it sits anywhere in a lane's chain,
// beside other stateful stages.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}; field 0 is the partition key. Rows are staged
// grouped by partition in time order, so a key change starts a fresh scan,
// and so does a new batch.
//
// cfg_op, with v the source field, prev the partition's previous row's and
// d = v - prev, exact in 33 bits:
//   0 DIFF       d                                 cfg_fill on the first row
//   1 CUM_SUM    running sum
//   2 CUM_COUNT  rows so far, from 1
//   3 CUM_MAX    running maximum
//   4 CUM_MIN    running minimum
//   5 GAP        d > cfg_threshold ? 1 : 0         0 on the first row
//   6 SESSION    rows so far with d > cfg_threshold, from 0
//   7 INCREASE   d < 0 (a counter reset) ? v : d   cfg_fill on the first row
//   8 SHIFT      prev                              cfg_fill on the first row
//   9 RUN_ID     rows so far with d != 0, from 0
// These are polars' diff, cum_sum, cum_count, cum_max, cum_min, the gap test
// on diff, its cumulative sum, the counter increase, shift(1) and rle_id, each
// .over(partition), with the first row's null filled (fill_null) where polars
// leaves one.
//
// One row per two cycles: the result is formed as the row's second word is
// accepted, from one 32-bit state register, while earlier rows leave through
// a two-row queue. cfg_op, cfg_threshold, cfg_fill and the fields latch on a
// batch's first row. Silent on success. Errors, each consuming the rest of
// the batch and then closing it out: cfg_op 10 to 15 is ERR_CONFIG; a row torn
// by input_last on its first word is ERR_STREAM; a difference, increase or
// running sum outside int32 is ERR_RANGE (that row and those after it are
// not forwarded), because the fields encode the user's columns and a wrapped
// value would be a wrong answer.
module dau_partition_scan (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [1:0]  cfg_src_field,
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic [3:0]  cfg_op,
    input  wire logic [31:0] cfg_threshold,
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
    localparam logic [7:0] ERR_CONFIG = 8'd1;
    localparam logic [7:0] ERR_STREAM = 8'd2;
    localparam logic [7:0] ERR_RANGE  = 8'd4;
    localparam logic [3:0] OP_DIFF      = 4'd0;
    localparam logic [3:0] OP_CUM_SUM   = 4'd1;
    localparam logic [3:0] OP_CUM_COUNT = 4'd2;
    localparam logic [3:0] OP_CUM_MAX   = 4'd3;
    localparam logic [3:0] OP_CUM_MIN   = 4'd4;
    localparam logic [3:0] OP_GAP       = 4'd5;
    localparam logic [3:0] OP_SESSION   = 4'd6;
    localparam logic [3:0] OP_INCREASE  = 4'd7;
    localparam logic [3:0] OP_SHIFT     = 4'd8;
    localparam logic [3:0] OP_RUN_ID    = 4'd9;
    localparam int QUEUE = 2;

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
    logic [3:0]  active_op;
    logic signed [31:0] active_threshold;
    logic signed [31:0] active_fill;
    logic        word_idx;
    logic [63:0] w0_q;

    // the scan's state: the partition's key and previous source value, and
    // the accumulator the running scans keep
    logic        have_prev;
    logic [31:0] prev_key;
    logic signed [31:0] prev_value;
    logic signed [31:0] acc;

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
    wire config_bad = !batch_open && (cfg_op > OP_RUN_ID);
    wire row_fire = input_fire && word_idx && (mode == MODE_RUN);

    wire [127:0] row_in = {input_data, w0_q};
    wire [31:0]  row_key = w0_q[31:0];
    wire signed [31:0] value = signed'(row_in[active_src*32 +: 32]);
    wire first = !have_prev || (row_key != prev_key);
    wire signed [32:0] delta = 33'(value) - 33'(prev_value);
    wire over = delta > 33'(active_threshold);
    wire signed [32:0] running = 33'(acc) + 33'(value);

    // the result, 33 bits wide so a value outside int32 is seen, not wrapped
    logic signed [32:0] result;
    always_comb begin
        case (active_op)
            OP_DIFF:      result = first ? 33'(active_fill) : delta;
            OP_CUM_SUM:   result = first ? 33'(value) : running;
            OP_CUM_COUNT: result = first ? 33'sd1 : 33'(acc) + 33'sd1;
            OP_CUM_MAX:   result = 33'((first || value > acc) ? value : acc);
            OP_CUM_MIN:   result = 33'((first || value < acc) ? value : acc);
            OP_GAP:       result = (!first && over) ? 33'sd1 : 33'sd0;
            OP_SESSION:   result = first ? 33'sd0 : 33'(acc) + ((!first && over) ? 33'sd1 : 33'sd0);
            OP_INCREASE:  result = first ? 33'(active_fill) : (delta[32] ? 33'(value) : delta);
            OP_SHIFT:     result = first ? 33'(active_fill) : 33'(prev_value);
            OP_RUN_ID:    result = first ? 33'sd0 : 33'(acc) + ((delta != 33'sd0) ? 33'sd1 : 33'sd0);
            // an unknown cfg_op is ERR_CONFIG before any row is forwarded
            default:      result = 33'sd0;
        endcase
    end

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
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode             <= MODE_RUN;
            pending_code     <= 8'd0;
            batch_open       <= 1'b0;
            active_src       <= 2'd0;
            active_dst       <= 2'd0;
            active_op        <= 4'd0;
            active_threshold <= '0;
            active_fill      <= '0;
            word_idx         <= 1'b0;
            w0_q             <= 64'd0;
            have_prev        <= 1'b0;
            prev_key         <= 32'd0;
            prev_value       <= '0;
            acc              <= '0;
            rd_ptr           <= 1'b0;
            wr_ptr           <= 1'b0;
            queue_count      <= 2'd0;
            out_word         <= 1'b0;
            status_valid     <= 1'b0;
            status_error     <= 1'b0;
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
                    batch_open       <= 1'b1;
                    active_src       <= cfg_src_field;
                    active_dst       <= cfg_dst_field;
                    active_op        <= cfg_op;
                    active_threshold <= signed'(cfg_threshold);
                    active_fill      <= signed'(cfg_fill);
                end
            end
            if (row_fire) begin
                word_idx   <= 1'b0;
                batch_open <= !input_last;
                // a batch's last row ends its partitions: the next batch starts
                // fresh even on the same key
                have_prev  <= !input_last;
                prev_key   <= row_key;
                prev_value <= value;
                acc        <= result[31:0];
            end

            case (mode)
                MODE_RUN: begin
                    if (first_word && config_bad) begin
                        word_idx     <= 1'b0;
                        batch_open   <= 1'b0;
                        pending_code <= ERR_CONFIG;
                        mode         <= input_last ? MODE_DRAIN : MODE_DISCARD;
                    end else if (torn) begin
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
