`default_nettype none

// Rolling sum, minimum or maximum of one int32 field of each quad row over
// the last WINDOW rows of its partition, written into another field; the
// other fields pass through (dau_timeseries.temporal:rolling_window_rows is
// the golden). A ROW STAGE: every row in is a row out, so it sits anywhere in
// a lane's chain, beside other stateful stages.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}; field 0 is the partition key. Rows are staged
// grouped by partition, so a key change starts a fresh window, and so does a
// new batch. The first WINDOW-1 rows of a partition take the partial window
// of the rows so far, which is polars' rolling_*(window_size=WINDOW,
// min_samples=1).
//
// The window is a SEGMENTED Hillis-Steele network of K = log2(WINDOW)
// stages: stage k combines the value entering it with the value that entered
// it 2**k rows earlier, when that row is in the same partition. The two spans
// are disjoint and adjacent, so the network is exact for the sum as well as
// for the minimum and maximum, and after K stages a row carries its window,
// cut at the partition start. Values run 32 + K bits wide, enough for any sum
// of WINDOW int32 values, so no partial sum wraps; a window sum that does not
// fit int32 is reported, never written. The critical path is one adder or
// comparator and a mux per stage, whatever WINDOW is.
//
// cfg_op (0 sum, 1 min, 2 max), cfg_src_field and cfg_dst_field latch on a
// batch's first row, which waits for the previous batch to leave the
// network, so two batches never share it. Silent on success. Errors, each
// consuming the rest of the batch and then closing it out: cfg_op 3 is
// ERR_CONFIG; a row torn by input_last on its first word is ERR_STREAM; a
// window sum outside int32 is ERR_RANGE (the row and those behind it are not
// forwarded).
module dau_rolling_window #(
    parameter int WINDOW = 4
) (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [1:0]  cfg_src_field,
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic [1:0]  cfg_op,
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
    localparam logic [1:0] OP_SUM = 2'd0;
    localparam logic [1:0] OP_MIN = 2'd1;
    localparam int K = $clog2(WINDOW);
    // the run length saturates at WINDOW: nothing above it changes a decision
    localparam int CW = $clog2(WINDOW + 1) + 1;
    // a sum of WINDOW int32 values fits 32 + K bits
    localparam int VW = 32 + K;
    localparam int QUEUE = 2;

    if (WINDOW < 2 || WINDOW > 256) begin : g_window_range
        $error("WINDOW must be in [2, 256]");
    end
    if ((WINDOW & (WINDOW - 1)) != 0) begin : g_window_pow2
        $error("WINDOW must be a power of two");
    end

    function automatic logic [VW-1:0] combine(input logic [1:0] op, input logic [VW-1:0] a, input logic [VW-1:0] b);
        if (op == OP_SUM) begin
            combine = a + b;
        end else if (op == OP_MIN) begin
            combine = (signed'(a) < signed'(b)) ? a : b;
        end else begin
            combine = (signed'(a) > signed'(b)) ? a : b;
        end
    endfunction

    function automatic logic [127:0] place_field(input logic [127:0] row, input logic [1:0] dst, input logic [31:0] value);
        place_field = row;
        place_field[dst*32 +: 32] = value;
    endfunction

    typedef enum logic [1:0] {
        MODE_RUN,      // rows flow
        MODE_DISCARD,  // a bad cfg_op: consume the batch to input_last
        MODE_DRAIN,    // an error is pending: let the rows ahead of it leave
        MODE_STATUS    // an error is offered until accepted
    } mode_t;

    mode_t mode;
    logic [7:0] pending_code;

    // the network moves only when the queue behind it has room
    logic advance;

    logic        batch_open;
    logic [1:0]  active_src;
    logic [1:0]  active_dst;
    logic [1:0]  active_op;
    logic        word_idx;
    logic [63:0] w0_q;

    wire input_fire = input_valid && input_ready;
    wire first_word = input_fire && !word_idx;
    wire torn = first_word && input_last;
    wire config_bad = !batch_open && (cfg_op == 2'd3);
    wire row_fire = input_fire && word_idx && (mode == MODE_RUN);

    wire [127:0] row_in = {input_data, w0_q};
    wire [31:0]  row_key = w0_q[31:0];

    logic [31:0]   prev_key;
    logic          have_prev;
    logic [CW-1:0] run_len;
    wire           new_segment = !have_prev || (row_key != prev_key);
    wire [CW-1:0]  run_next = new_segment ? CW'(1) : ((run_len >= CW'(WINDOW)) ? run_len : run_len + CW'(1));

    // stage k's inputs; index K is the network's output
    logic [VW-1:0] stage_value[K+1];
    logic [127:0]  stage_row  [K+1];
    logic [CW-1:0] stage_run  [K+1];
    logic          stage_valid[K+1];
    logic          stage_last [K+1];

    assign stage_value[0] = VW'(signed'(row_in[active_src*32 +: 32]));
    assign stage_row[0]   = row_in;
    assign stage_run[0]   = run_next;
    assign stage_valid[0] = row_fire;
    assign stage_last[0]  = input_last;

    // which stages hold a row, apart from the stage_valid array so the input's
    // ready does not read through stage 0
    logic [K:1] stage_busy;

    for (genvar k = 0; k < K; k++) begin : g_stage
        localparam int DEPTH = 1 << k;
        logic [VW-1:0] line [DEPTH];
        logic [VW-1:0] value_q;
        logic [127:0]  row_q;
        logic [CW-1:0] run_q;
        logic          valid_q;
        logic          last_q;

        // the row DEPTH back is in this partition iff the run here already
        // exceeds DEPTH; only then is the line's oldest value this partition's
        wire in_segment = stage_run[k] > CW'(DEPTH);

        always_ff @(posedge clk) begin
            if (rst) begin
                valid_q <= 1'b0;
            end else if (advance) begin
                valid_q <= stage_valid[k];
            end
        end

        always_ff @(posedge clk) begin
            if (advance && stage_valid[k]) begin
                for (int d = DEPTH - 1; d > 0; d--) begin
                    line[d] <= line[d-1];
                end
                line[0] <= stage_value[k];
                value_q <= in_segment ? combine(active_op, stage_value[k], line[DEPTH-1]) : stage_value[k];
                row_q   <= stage_row[k];
                run_q   <= stage_run[k];
                last_q  <= stage_last[k];
            end
        end

        assign stage_value[k+1] = value_q;
        assign stage_row[k+1]   = row_q;
        assign stage_run[k+1]   = run_q;
        assign stage_valid[k+1] = valid_q;
        assign stage_last[k+1]  = last_q;
        assign stage_busy[k+1]  = valid_q;
    end

    wire in_flight = |stage_busy;

    logic [127:0] queue_row [QUEUE];
    logic         queue_last[QUEUE];
    logic         rd_ptr;
    logic         wr_ptr;
    logic [1:0]   queue_count;
    logic         out_word;

    wire queue_room = queue_count < 2'(QUEUE);
    assign advance = queue_room && (mode != MODE_STATUS);

    // the row leaving the network goes straight to the queue, unless its sum
    // leaves int32: the top K + 1 bits of a value that fits are all its sign
    wire exit_fire = advance && stage_valid[K];
    wire exit_fits = (stage_value[K][VW-1:31] == '0) || (stage_value[K][VW-1:31] == '1);
    wire range_bad = exit_fire && (active_op == OP_SUM) && !exit_fits;
    wire push = exit_fire && (mode == MODE_RUN) && !range_bad;

    assign output_valid = queue_count != 2'd0;
    assign output_data  = out_word ? queue_row[rd_ptr][127:64] : queue_row[rd_ptr][63:0];
    assign output_last  = out_word && queue_last[rd_ptr];
    wire output_fire = output_valid && output_ready;
    wire pop = output_fire && out_word;

    // a batch's first word waits for the batch before it to leave the network
    assign input_ready = (mode == MODE_DISCARD) || (mode == MODE_RUN && advance && (batch_open || !in_flight));

    always_ff @(posedge clk) begin
        if (push) begin
            queue_row[wr_ptr]  <= place_field(stage_row[K], active_dst, stage_value[K][31:0]);
            queue_last[wr_ptr] <= stage_last[K];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode          <= MODE_RUN;
            pending_code  <= 8'd0;
            batch_open    <= 1'b0;
            active_src    <= 2'd0;
            active_dst    <= 2'd0;
            active_op     <= 2'd0;
            word_idx      <= 1'b0;
            w0_q          <= 64'd0;
            prev_key      <= 32'd0;
            have_prev     <= 1'b0;
            run_len       <= '0;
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

            if (input_fire && mode == MODE_RUN) begin
                word_idx <= !word_idx;
                if (first_word) begin
                    w0_q <= input_data;
                    if (!batch_open) begin
                        batch_open <= 1'b1;
                        active_src <= cfg_src_field;
                        active_dst <= cfg_dst_field;
                        active_op  <= cfg_op;
                    end
                end else if (input_last) begin
                    batch_open <= 1'b0;
                end
            end

            if (row_fire) begin
                // a batch's last row ends its partitions: the next batch starts
                // fresh even on the same key
                prev_key  <= row_key;
                have_prev <= !input_last;
                run_len   <= run_next;
            end

            case (mode)
                MODE_RUN: begin
                    if (range_bad) begin
                        word_idx <= 1'b0;
                        batch_open <= 1'b0;
                        pending_code <= ERR_RANGE;
                        mode <= (batch_open && !(input_fire && input_last)) ? MODE_DISCARD : MODE_DRAIN;
                    end else if (first_word && config_bad) begin
                        word_idx <= 1'b0;
                        batch_open <= 1'b0;
                        pending_code <= ERR_CONFIG;
                        mode <= input_last ? MODE_DRAIN : MODE_DISCARD;
                    end else if (torn) begin
                        word_idx <= 1'b0;
                        batch_open <= 1'b0;
                        pending_code <= ERR_STREAM;
                        mode <= MODE_DRAIN;
                    end
                end
                MODE_DISCARD: begin
                    if (input_fire && input_last) begin
                        mode <= MODE_DRAIN;
                    end
                end
                MODE_DRAIN: begin
                    if (!in_flight && queue_count == 2'd0) begin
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
