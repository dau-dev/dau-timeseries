`default_nettype none

// Drops rows of each partition and forwards the rest of the quad rows
// untouched (dau_timeseries.temporal:partition_skip_rows is the golden). A
// FILTER STAGE in a lane's chain. cfg_op selects which rows drop:
//   0 FIRST   the partition's first cfg_count rows: polars'
//             frame.filter(pl.int_range(pl.len()).over(partition) >= count),
//             which is how a query keeps only the full windows of a rolling
//             statistic computed with min_samples=1
//   1 REPEAT  a row whose field cfg_src_field equals the previous row's in
//             the partition: frame.filter(pl.col(x).ne_missing(
//             pl.col(x).shift(1)).over(partition)), which drops consecutive
//             repeats and keeps each partition's first row
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}; field 0 is the partition key. Rows are staged
// grouped by partition, so a key change starts a fresh count and a fresh
// comparison, and so does a new batch. cfg_op, cfg_src_field and cfg_count
// latch on a batch's first row. cfg_count is a signed int32; zero or less
// forwards every row. The row index saturates at int32's maximum, past which
// no count can still be dropping.
//
// Because the final rows of a batch may drop, the newest forwarded row is
// held back until a newer one arrives or the batch ends, so output_last lands
// on the last row forwarded. One row per two cycles, through a two-row queue.
// Silent on success while forwarding; a batch that forwards nothing closes
// out clean, because zero rows is the one outcome a downstream core cannot
// tell from a stall. A row torn by input_last on its first word reports
// ERR_STREAM once the rows ahead of it have left, dropping the row held back.
module dau_partition_skip (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic        cfg_op,
    input  wire logic [1:0]  cfg_src_field,
    input  wire logic [31:0] cfg_count,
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
    localparam logic OP_FIRST = 1'b0;
    localparam int QUEUE = 2;

    typedef enum logic [1:0] {
        MODE_RUN,     // rows flow
        MODE_DRAIN,   // a torn row: let the rows ahead of it leave
        MODE_STATUS   // a status is offered until accepted
    } mode_t;

    mode_t mode;

    logic        batch_open;
    logic        active_op;
    logic [1:0]  active_src;
    logic signed [31:0] active_count;
    logic        word_idx;
    logic [63:0] w0_q;

    logic        have_prev;
    logic [31:0] prev_key;
    logic [31:0] prev_value;
    // the row's index in its partition, from 0
    logic signed [31:0] index;

    // the newest forwarded row, held back until it is known whether it ends
    // the batch; flush_pending is set when the last row of a batch is itself
    // forwarded, so the row before it goes out first
    logic         held_valid;
    logic [127:0] held_row;
    logic         flush_pending;

    logic [127:0] queue_row [QUEUE];
    logic         queue_last[QUEUE];
    logic         rd_ptr;
    logic         wr_ptr;
    logic [1:0]   queue_count;
    logic         out_word;

    wire queue_room = queue_count < 2'(QUEUE);
    assign input_ready = mode == MODE_RUN && queue_room && !flush_pending;

    wire input_fire = input_valid && input_ready;
    wire first_word = input_fire && !word_idx;
    wire torn = first_word && input_last;
    wire row_fire = input_fire && word_idx;

    wire [127:0] row_in = {input_data, w0_q};
    wire [31:0]  row_key = w0_q[31:0];
    wire [31:0]  value = row_in[active_src*32 +: 32];
    wire first = !have_prev || (row_key != prev_key);
    wire signed [31:0] row_index = first ? 32'sd0 : ((index == 32'sh7FFF_FFFF) ? index : index + 32'sd1);
    wire keep = row_fire && ((active_op == OP_FIRST) ? (row_index >= active_count) : (first || (value != prev_value)));

    logic         push;
    logic [127:0] push_row;
    logic         push_last;
    always_comb begin
        push = 1'b0;
        push_row = held_row;
        push_last = 1'b0;
        if (flush_pending && queue_room) begin
            push = 1'b1;
            push_last = 1'b1;
        end else if (row_fire && held_valid && (keep || input_last)) begin
            push = 1'b1;
            push_last = input_last && !keep;
        end
    end

    assign output_valid = queue_count != 2'd0;
    assign output_data  = out_word ? queue_row[rd_ptr][127:64] : queue_row[rd_ptr][63:0];
    assign output_last  = out_word && queue_last[rd_ptr];
    wire output_fire = output_valid && output_ready;
    wire pop = output_fire && out_word;

    always_ff @(posedge clk) begin
        if (push) begin
            queue_row[wr_ptr]  <= push_row;
            queue_last[wr_ptr] <= push_last;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode          <= MODE_RUN;
            batch_open    <= 1'b0;
            active_op     <= 1'b0;
            active_src    <= 2'd0;
            active_count  <= '0;
            word_idx      <= 1'b0;
            w0_q          <= 64'd0;
            have_prev     <= 1'b0;
            prev_key      <= 32'd0;
            prev_value    <= 32'd0;
            index         <= '0;
            held_valid    <= 1'b0;
            held_row      <= 128'd0;
            flush_pending <= 1'b0;
            rd_ptr        <= 1'b0;
            wr_ptr        <= 1'b0;
            queue_count   <= 2'd0;
            out_word      <= 1'b0;
            status_valid  <= 1'b0;
            status_error  <= 1'b0;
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
                    batch_open   <= 1'b1;
                    active_op    <= cfg_op;
                    active_src   <= cfg_src_field;
                    active_count <= signed'(cfg_count);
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
                index      <= row_index;
            end

            if (flush_pending && queue_room) begin
                flush_pending <= 1'b0;
                held_valid    <= 1'b0;
            end
            if (keep) begin
                held_row      <= row_in;
                held_valid    <= 1'b1;
                flush_pending <= input_last;
            end else if (row_fire && input_last) begin
                held_valid <= 1'b0;
            end

            case (mode)
                MODE_RUN: begin
                    if (torn) begin
                        word_idx   <= 1'b0;
                        batch_open <= 1'b0;
                        mode       <= MODE_DRAIN;
                    end else if (row_fire && input_last && !keep && !held_valid) begin
                        // the batch forwarded nothing: close it out clean
                        status_valid <= 1'b1;
                        status_error <= 1'b0;
                        status_error_code <= 8'd0;
                        mode <= MODE_STATUS;
                    end
                end
                MODE_DRAIN: begin
                    if (queue_count == 2'd0 && !flush_pending) begin
                        // the held row belongs to the torn batch
                        held_valid   <= 1'b0;
                        have_prev    <= 1'b0;
                        status_valid <= 1'b1;
                        status_error <= 1'b1;
                        status_error_code <= ERR_STREAM;
                        mode <= MODE_STATUS;
                    end
                end
                MODE_STATUS: begin
                    if (status_ready) begin
                        status_valid <= 1'b0;
                        status_error <= 1'b0;
                        status_error_code <= 8'd0;
                        mode <= MODE_RUN;
                    end
                end
                default: mode <= MODE_RUN;
            endcase
        end
    end
endmodule

`default_nettype wire
