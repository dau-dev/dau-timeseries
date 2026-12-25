`default_nettype none

// Whether one int32 field of each quad row is a local maximum or minimum of
// its partition, written as 1 or 0 into another field; the other fields pass
// through (dau_timeseries.temporal:local_peak_rows is the golden). A ROW
// STAGE: every row in is a row out, so it sits anywhere in a lane's chain,
// beside other stateful stages.
//
// The quad row is two 64-bit words, w0 = {field1, field0} and
// w1 = {field3, field2}; field 0 is the partition key. Rows are staged
// grouped by partition in order, so a key change starts a fresh partition,
// and so does a new batch. With v the source field and its neighbors the
// partition's previous and next rows' source fields, cfg_op 0 MAX writes
// v > previous && v > next, and 1 MIN writes v < previous && v < next, both
// signed. A partition's first row takes 0 as its previous neighbor and its
// last row 0 as its next, so a partition of one row is a maximum when v > 0
// and a minimum when v < 0. These are polars' peak_max() and peak_min(),
// each .over(partition).
//
// A row's next neighbor is the row after it, so each row waits until the
// next row arrives, or the batch ends, and is then forwarded through a
// two-row queue: one row per two cycles, and one more cycle at a batch's end
// to forward its last row. cfg_op and the fields latch on a batch's first
// row. Silent on success. A row torn by input_last on its first word is
// ERR_STREAM: the waiting row is dropped, and the rows already forwarded
// leave before the status.
module dau_local_peak (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [1:0]  cfg_src_field,
    input  wire logic [1:0]  cfg_dst_field,
    input  wire logic        cfg_op,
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
    localparam logic OP_MAX = 1'b0;
    localparam int QUEUE = 2;

    function automatic logic [127:0] place_field(input logic [127:0] row, input logic [1:0] dst, input logic [31:0] value);
        place_field = row;
        place_field[dst*32 +: 32] = value;
    endfunction

    typedef enum logic [1:0] {
        MODE_RUN,    // rows flow
        MODE_DRAIN,  // a torn row: let the forwarded rows leave
        MODE_STATUS  // the error is offered until accepted
    } mode_t;

    mode_t mode;

    logic        batch_open;
    logic [1:0]  active_src;
    logic [1:0]  active_dst;
    logic        active_op;
    logic        word_idx;
    logic [63:0] w0_q;

    // the row waiting for its next neighbor, with its previous one
    logic         held_valid;
    logic [127:0] held_row;
    logic signed [31:0] held_left;
    // the batch's last row is held: forward it with 0 as its next neighbor
    logic         flushing;

    logic [127:0] queue_row [QUEUE];
    logic         queue_last[QUEUE];
    logic         rd_ptr;
    logic         wr_ptr;
    logic [1:0]   queue_count;
    logic         out_word;

    wire queue_room = queue_count < 2'(QUEUE);
    assign input_ready = (mode == MODE_RUN) && !flushing && queue_room;

    wire input_fire = input_valid && input_ready;
    wire first_word = input_fire && !word_idx;
    wire torn = first_word && input_last;
    wire row_fire = input_fire && word_idx;

    wire [127:0] row_in = {input_data, w0_q};
    wire [31:0]  row_key = w0_q[31:0];
    wire signed [31:0] value = signed'(row_in[active_src*32 +: 32]);
    wire signed [31:0] held_value = signed'(held_row[active_src*32 +: 32]);
    // the arriving row continues the held row's partition
    wire same = held_valid && (row_key == held_row[31:0]);
    wire signed [31:0] held_right = (row_fire && same) ? value : 32'sd0;
    wire peak = (active_op == OP_MAX) ? (held_value > held_left && held_value > held_right)
                                      : (held_value < held_left && held_value < held_right);

    // the held row leaves when the next row arrives, or by itself at the batch's end
    wire flush = flushing && queue_room;
    wire push = (row_fire && held_valid) || flush;

    assign output_valid = queue_count != 2'd0;
    assign output_data  = out_word ? queue_row[rd_ptr][127:64] : queue_row[rd_ptr][63:0];
    assign output_last  = out_word && queue_last[rd_ptr];
    wire output_fire = output_valid && output_ready;
    wire pop = output_fire && out_word;

    always_ff @(posedge clk) begin
        if (push) begin
            queue_row[wr_ptr]  <= place_field(held_row, active_dst, {31'd0, peak});
            queue_last[wr_ptr] <= flush;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            mode         <= MODE_RUN;
            batch_open   <= 1'b0;
            active_src   <= 2'd0;
            active_dst   <= 2'd0;
            active_op    <= 1'b0;
            word_idx     <= 1'b0;
            w0_q         <= 64'd0;
            held_valid   <= 1'b0;
            held_row     <= 128'd0;
            held_left    <= '0;
            flushing     <= 1'b0;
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
                    batch_open <= 1'b1;
                    active_src <= cfg_src_field;
                    active_dst <= cfg_dst_field;
                    active_op  <= cfg_op;
                end
            end
            if (row_fire) begin
                word_idx   <= 1'b0;
                batch_open <= !input_last;
                held_valid <= 1'b1;
                held_row   <= row_in;
                held_left  <= same ? held_value : 32'sd0;
                flushing   <= input_last;
            end
            if (flush) begin
                // the batch is forwarded: the next one starts fresh even on
                // the same key
                held_valid <= 1'b0;
                flushing   <= 1'b0;
            end

            case (mode)
                MODE_RUN: begin
                    if (torn) begin
                        word_idx   <= 1'b0;
                        batch_open <= 1'b0;
                        mode       <= MODE_DRAIN;
                    end
                end
                MODE_DRAIN: begin
                    if (queue_count == 2'd0) begin
                        // the held row belongs to the torn batch
                        held_valid   <= 1'b0;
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
