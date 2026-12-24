`default_nettype none

// The sum of one int32 field, or the number of rows, over the rows of a
// partition within a span of time before each row, written into another
// field; the other fields pass through
// (dau_timeseries.temporal:rolling_time_window_rows is the golden). A ROW
// STAGE: every row in is a row out, so it sits anywhere in a lane's chain,
// beside other stateful stages.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}; field 0 is the partition key, and the time is the
// int32 field cfg_time_field. Rows are staged grouped by partition in time
// order, so a key change starts a fresh window, and so does a new batch. A
// row at time t takes the partition's rows with time in
// (t - cfg_period, t], cfg_period >= 1: cfg_op 0 writes their sum of field
// cfg_src_field, 1 their number. These are polars'
// rolling_sum_by(time, window_size=cfg_period) and
// sum() / count().rolling(index_column=time, period=cfg_period), each
// .over(partition). Rows of equal time share one window, the rows of that
// time after the current one included, so a row is forwarded once a later
// time, a new partition or the batch's end closes its run of equal times.
//
// The window's rows are kept in a buffer of DEPTH rows, with their sum: a
// row adds its value as it enters, and leaves from the head, subtracting
// it, once a row arrives cfg_period or more after it. The sum runs
// 32 + log2(DEPTH) bits wide, so it never wraps, and time differences are
// exact in 33 bits. A closed run is forwarded from its slots at the output's
// pace while the rows after it enter: a row takes two cycles to arrive and
// one more for each row it evicts after the first, and a row that closes a
// run waits until the run before it is forwarded, as does a row with no
// free slot. In the common case rows arrive two cycles apart; at worst a
// batch sustains one row per five cycles, since it evicts each row at most
// once and forwards each in two cycles.
//
// cfg_op, cfg_period and the fields latch on a batch's first row. Silent on
// success. Errors, each consuming the rest of the batch and then closing it
// out, the rows not yet forwarded dropped: cfg_period below 1 is ERR_CONFIG;
// a row torn by input_last on its first word is ERR_STREAM; a row whose
// window would hold more than DEPTH rows is ERR_CAPACITY; a window sum
// outside int32 is ERR_RANGE; a row earlier in time than the row before it
// in its partition is ERR_TIME_ORDER.
module dau_rolling_time_window #(
    parameter int DEPTH = 16
) (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [1:0]  cfg_src_field,
    input  wire logic [1:0]  cfg_time_field,
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic        cfg_op,
    input  wire logic [31:0] cfg_period,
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
    localparam logic [7:0] ERR_CONFIG     = 8'd1;
    localparam logic [7:0] ERR_STREAM     = 8'd2;
    localparam logic [7:0] ERR_CAPACITY   = 8'd3;
    localparam logic [7:0] ERR_RANGE      = 8'd4;
    localparam logic [7:0] ERR_TIME_ORDER = 8'd5;
    localparam logic OP_SUM = 1'b0;
    localparam int AW = $clog2(DEPTH);
    // a row count, 0 to DEPTH
    localparam int CW = AW + 1;
    // a sum of DEPTH int32 values fits 32 + log2(DEPTH) bits
    localparam int SW = 32 + AW;
    localparam int QUEUE = 2;

    if (DEPTH < 2 || DEPTH > 256) begin : g_depth_range
        $error("DEPTH must be in [2, 256]");
    end
    if ((DEPTH & (DEPTH - 1)) != 0) begin : g_depth_pow2
        $error("DEPTH must be a power of two");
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
    logic [1:0]  active_time;
    logic [1:0]  active_dst;
    logic        active_op;
    logic signed [31:0] active_period;
    logic        word_idx;
    logic [63:0] w0_q;

    // the row waiting to enter the window
    logic         pend_valid;
    logic [127:0] pend_row;
    logic         pend_last;
    // the batch's last row has entered: forward its run, then empty the window
    logic         flushing;

    // The buffer, addressed by pointers one bit wider than an index so that a
    // full buffer is told from an empty one. The window is head to tail, with
    // its sum; the open run of equal times at run_time is run_start to tail.
    // A closed run is forwarded from emit_ptr to emit_end with the result it
    // closed with, while the rows after it enter: its rows keep their slots
    // until forwarded, evicted or not.
    logic [127:0]         window_row [DEPTH];
    logic [AW:0]          head;
    logic [AW:0]          tail;
    logic [AW:0]          run_start;
    logic [AW:0]          emit_ptr;
    logic [AW:0]          emit_end;
    logic [31:0]          emit_value;
    logic                 emit_last;
    logic signed [SW-1:0] sum;
    logic                 have_part;
    logic [31:0]          part_key;
    logic signed [31:0]   run_time;

    logic [127:0] queue_row [QUEUE];
    logic         queue_last[QUEUE];
    logic         rd_ptr;
    logic         wr_ptr;
    logic [1:0]   queue_count;
    logic         out_word;

    wire queue_room = queue_count < 2'(QUEUE);

    wire [31:0]        pend_key   = pend_row[31:0];
    wire signed [31:0] pend_time  = signed'(pend_row[active_time*32 +: 32]);
    wire signed [31:0] pend_value = signed'(pend_row[active_src*32 +: 32]);
    wire [127:0]       head_row   = window_row[head[AW-1:0]];
    wire signed [31:0] head_time  = signed'(head_row[active_time*32 +: 32]);
    wire signed [31:0] head_value = signed'(head_row[active_src*32 +: 32]);

    wire [AW:0] count     = tail - head;
    wire [AW:0] run_rows  = tail - run_start;
    wire        run_open  = run_rows != '0;
    wire        emit_idle = emit_ptr == emit_end;
    // the slots still occupied by the run being forwarded
    wire [AW:0] emit_rows = emit_idle ? '0 : tail - emit_ptr;

    wire new_part  = !have_part || (pend_key != part_key);
    wire backwards = !new_part && (pend_time < run_time);
    wire expired   = (count != '0) && (33'(head_time) <= 33'(pend_time) - 33'(active_period));

    // the closing run's result: the window it closed with
    wire signed [SW-1:0] result = (active_op == OP_SUM) ? sum : signed'(SW'(count));
    wire result_fits = (result[SW-1:31] == '0) || (result[SW-1:31] == '1);

    // a run closes when a later time or a new partition arrives, or the batch
    // has ended, once the run before it is forwarded; the waiting row then
    // restarts the window, or evicts the head, or enters, in the same cycle
    wire acting     = (mode == MODE_RUN) && pend_valid;
    wire order_bad  = acting && backwards;
    wire need_close = run_open && ((acting && !backwards && (new_part || (pend_time != run_time))) || ((mode == MODE_RUN) && flushing));
    wire range_bad  = need_close && emit_idle && !result_fits;
    wire close      = need_close && emit_idle && result_fits;
    wire settled    = acting && !backwards && (!need_close || close);
    // a new partition drops the window: only the run being forwarded occupies slots
    wire restart    = settled && new_part && ((close ? run_rows : emit_rows) != CW'(DEPTH));
    wire evict      = settled && !new_part && expired;
    wire window_full = count == CW'(DEPTH);
    wire capacity_bad = settled && !new_part && !expired && window_full;
    // the row waits while the run being forwarded occupies the free slots
    wire push       = settled && !new_part && !expired && !window_full && (close || emit_rows != CW'(DEPTH));
    wire enter      = restart || push;
    wire input_done = flushing || (pend_valid && pend_last);
    wire emit_fire  = (mode == MODE_RUN) && !emit_idle && queue_room;

    // a batch's first word waits for the batch before it to be forwarded
    assign input_ready = (mode == MODE_DISCARD)
        || (mode == MODE_RUN && !flushing && (word_idx ? (!pend_valid || enter) : !(pend_valid && pend_last)));

    wire input_fire = input_valid && input_ready;
    wire first_word = input_fire && !word_idx && (mode == MODE_RUN);
    wire torn = first_word && input_last;
    wire config_bad = !batch_open && (signed'(cfg_period) < 32'sd1);
    wire row_fire = input_fire && word_idx && (mode == MODE_RUN);

    assign output_valid = queue_count != 2'd0;
    assign output_data  = out_word ? queue_row[rd_ptr][127:64] : queue_row[rd_ptr][63:0];
    assign output_last  = out_word && queue_last[rd_ptr];
    wire output_fire = output_valid && output_ready;
    wire pop = output_fire && out_word;

    always_ff @(posedge clk) begin
        if (enter) begin
            window_row[tail[AW-1:0]] <= pend_row;
        end
        if (emit_fire) begin
            queue_row[wr_ptr]  <= place_field(window_row[emit_ptr[AW-1:0]], active_dst, emit_value);
            queue_last[wr_ptr] <= emit_last && (emit_end - emit_ptr == CW'(1));
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode          <= MODE_RUN;
            pending_code  <= 8'd0;
            batch_open    <= 1'b0;
            active_src    <= 2'd0;
            active_time   <= 2'd0;
            active_dst    <= 2'd0;
            active_op     <= 1'b0;
            active_period <= '0;
            word_idx      <= 1'b0;
            w0_q          <= 64'd0;
            pend_valid    <= 1'b0;
            pend_row      <= 128'd0;
            pend_last     <= 1'b0;
            flushing      <= 1'b0;
            head          <= '0;
            tail          <= '0;
            run_start     <= '0;
            emit_ptr      <= '0;
            emit_end      <= '0;
            emit_value    <= 32'd0;
            emit_last     <= 1'b0;
            sum           <= '0;
            have_part     <= 1'b0;
            part_key      <= 32'd0;
            run_time      <= '0;
            rd_ptr        <= 1'b0;
            wr_ptr        <= 1'b0;
            queue_count   <= 2'd0;
            out_word      <= 1'b0;
            status_valid  <= 1'b0;
            status_error  <= 1'b0;
            status_error_code <= 8'd0;
        end else begin
            if (emit_fire) wr_ptr <= !wr_ptr;
            if (pop) rd_ptr <= !rd_ptr;
            queue_count <= queue_count + 2'(emit_fire) - 2'(pop);
            if (output_fire) out_word <= !out_word;

            if (first_word) begin
                word_idx <= 1'b1;
                w0_q <= input_data;
                if (!batch_open) begin
                    batch_open    <= 1'b1;
                    active_src    <= cfg_src_field;
                    active_time   <= cfg_time_field;
                    active_dst    <= cfg_dst_field;
                    active_op     <= cfg_op;
                    active_period <= signed'(cfg_period);
                end
            end
            if (row_fire) begin
                word_idx   <= 1'b0;
                batch_open <= !input_last;
                pend_valid <= 1'b1;
                pend_row   <= {input_data, w0_q};
                pend_last  <= input_last;
            end else if (enter) begin
                pend_valid <= 1'b0;
            end

            if (emit_fire) begin
                emit_ptr <= emit_ptr + CW'(1);
                if (emit_last && (emit_end - emit_ptr == CW'(1))) begin
                    // the batch is forwarded: the next one starts fresh even
                    // on the same key
                    flushing  <= 1'b0;
                    emit_last <= 1'b0;
                    have_part <= 1'b0;
                    head      <= tail;
                    sum       <= '0;
                end
            end
            if (close) begin
                emit_ptr   <= run_start;
                emit_end   <= tail;
                emit_value <= result[31:0];
                emit_last  <= flushing;
                run_start  <= tail;
            end
            if (restart) begin
                head      <= tail;
                tail      <= tail + CW'(1);
                run_start <= tail;
                sum       <= SW'(pend_value);
                have_part <= 1'b1;
                part_key  <= pend_key;
                run_time  <= pend_time;
                flushing  <= pend_last;
            end
            if (evict) begin
                head <= head + CW'(1);
                sum  <= sum - SW'(head_value);
            end
            if (push) begin
                tail     <= tail + CW'(1);
                sum      <= sum + SW'(pend_value);
                run_time <= pend_time;
                flushing <= pend_last;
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
                    end else if (order_bad || capacity_bad || range_bad) begin
                        word_idx     <= 1'b0;
                        batch_open   <= 1'b0;
                        pending_code <= order_bad ? ERR_TIME_ORDER : (capacity_bad ? ERR_CAPACITY : ERR_RANGE);
                        mode         <= input_done ? MODE_DRAIN : MODE_DISCARD;
                    end
                end
                MODE_DISCARD: begin
                    if (input_fire && input_last) begin
                        mode <= MODE_DRAIN;
                    end
                end
                MODE_DRAIN: begin
                    if (queue_count == 2'd0) begin
                        // the batch's rows not yet forwarded are dropped
                        pend_valid   <= 1'b0;
                        flushing     <= 1'b0;
                        have_part    <= 1'b0;
                        head         <= tail;
                        run_start    <= tail;
                        emit_ptr     <= tail;
                        emit_end     <= tail;
                        emit_last    <= 1'b0;
                        sum          <= '0;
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
