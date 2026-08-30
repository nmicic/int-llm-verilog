// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Byte-level implementation of the Phase 1A framed UART contract.  UART bit
// timing is kept in separate modules so this control path can be tested with
// one ready/valid transfer per cycle.
module framed_uart_transport (
    input  wire       clk,
    input  wire       rst_n,

    input  wire       rx_valid,
    output logic      rx_ready,
    input  wire [7:0] rx_data,
    input  wire       rx_overflow,

    output logic      tx_valid,
    input  wire       tx_ready,
    output logic [7:0] tx_data,

    output logic      model_valid,
    input  wire       model_ready,
    output logic [7:0] model_data,
    output logic      model_last,

    output logic      run_valid,
    input  wire       run_ready,

    input  wire       result_valid,
    output logic      result_ready,
    input  wire [7:0] result_data,
    input  wire       result_last,

    output logic [7:0] transport_error,
    output logic      final_acknowledged
);

    localparam logic [7:0] END_BYTE = 8'hc0;
    localparam logic [7:0] ESC_BYTE = 8'hdb;
    localparam logic [7:0] ESC_END_BYTE = 8'hdc;
    localparam logic [7:0] ESC_ESC_BYTE = 8'hdd;

    localparam logic [7:0] TYPE_LOAD_CHUNK = 8'h01;
    localparam logic [7:0] TYPE_LOAD_FINAL = 8'h02;
    localparam logic [7:0] TYPE_RUN = 8'h03;
    localparam logic [7:0] TYPE_READY = 8'h80;
    localparam logic [7:0] TYPE_RESULT = 8'h81;
    localparam logic [7:0] TYPE_LOAD_ACK = 8'h82;
    localparam logic [7:0] TYPE_ERROR = 8'hff;

    localparam logic [7:0] ERROR_BAD_ESCAPE = 8'h01;
    localparam logic [7:0] ERROR_BAD_TYPE = 8'h02;
    localparam logic [7:0] ERROR_BAD_LENGTH = 8'h03;
    localparam logic [7:0] ERROR_BAD_STATE = 8'h04;
    localparam logic [7:0] ERROR_RX_OVERFLOW = 8'h05;

    localparam logic [15:0] MODEL_BYTES = 16'd29944;

    // Decoder state and the uncommitted frame description.
    logic frame_open;
    logic escape_pending;
    logic have_type;
    logic [7:0] frame_type;
    logic [6:0] payload_length;
    logic frame_too_long;

    wire rx_fire = rx_valid && rx_ready;
    logic decoded_valid;
    logic decoded_bad_escape;
    logic [7:0] decoded_byte;

    // A load remains locked from frame validation through the closing END of
    // its LOAD_ACK.  New decoded types during that interval are BAD_STATE.
    wire load_locked;
    logic run_pending;

    // Parser-to-drain pulses and retained accepted-frame fields.
    logic load_accept_pulse;
    logic run_accept_pulse;
    logic [6:0] accepted_length;
    logic accepted_final;

    // The buffer write happens on the decoded payload transfer.  It is never
    // read until the closing END validates the complete frame.
    wire buffer_write_enable = decoded_valid && have_type && !load_locked &&
        !frame_too_long && (payload_length < 7'd64) &&
        ((frame_type == TYPE_LOAD_CHUNK) ||
         (frame_type == TYPE_LOAD_FINAL)) &&
        (transport_error == 8'd0);
    wire [5:0] buffer_write_address = payload_length[5:0];
    wire [7:0] buffer_write_data = decoded_byte;

    logic buffer_read_enable;
    logic [5:0] buffer_read_address;
    logic [7:0] buffer_read_data;

    chunk_buffer_ebr chunk_buffer (
        .clk(clk),
        .write_enable(buffer_write_enable),
        .write_address(buffer_write_address),
        .write_data(buffer_write_data),
        .read_enable(buffer_read_enable),
        .read_address(buffer_read_address),
        .read_data(buffer_read_data)
    );

    // Translate exactly one decoded byte, or identify an illegal escape.
    always_comb begin
        decoded_valid = 1'b0;
        decoded_bad_escape = 1'b0;
        decoded_byte = 8'd0;
        if (rx_fire && frame_open) begin
            if (escape_pending) begin
                if (rx_data == ESC_END_BYTE) begin
                    decoded_valid = 1'b1;
                    decoded_byte = END_BYTE;
                end else if (rx_data == ESC_ESC_BYTE) begin
                    decoded_valid = 1'b1;
                    decoded_byte = ESC_BYTE;
                end else begin
                    decoded_bad_escape = 1'b1;
                end
            end else if ((rx_data != END_BYTE) &&
                         (rx_data != ESC_BYTE)) begin
                decoded_valid = 1'b1;
                decoded_byte = rx_data;
            end
        end
    end

    // The byte-level decoder is always drained.  After a terminal error,
    // bytes are consumed and ignored so the UART holding register cannot
    // replace the already-latched first error with an overflow.
    always_comb rx_ready = 1'b1;

    // Frame parsing and validation.  Nothing reaches model_valid here.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            frame_open <= 1'b0;
            escape_pending <= 1'b0;
            have_type <= 1'b0;
            frame_type <= 8'd0;
            payload_length <= 7'd0;
            frame_too_long <= 1'b0;
            load_accept_pulse <= 1'b0;
            run_accept_pulse <= 1'b0;
            accepted_length <= 7'd0;
            accepted_final <= 1'b0;
            transport_error <= 8'd0;
        end else begin
            load_accept_pulse <= 1'b0;
            run_accept_pulse <= 1'b0;

            if ((transport_error == 8'd0) && rx_overflow) begin
                transport_error <= ERROR_RX_OVERFLOW;
                frame_open <= 1'b0;
                escape_pending <= 1'b0;
            end else if ((transport_error == 8'd0) && rx_fire) begin
                if (!frame_open) begin
                    if (rx_data == END_BYTE) begin
                        frame_open <= 1'b1;
                        escape_pending <= 1'b0;
                        have_type <= 1'b0;
                        payload_length <= 7'd0;
                        frame_too_long <= 1'b0;
                    end
                end else if (decoded_bad_escape) begin
                    transport_error <= ERROR_BAD_ESCAPE;
                    frame_open <= 1'b0;
                    escape_pending <= 1'b0;
                end else if (decoded_valid) begin
                    escape_pending <= 1'b0;
                    if (!have_type) begin
                        if (load_locked) begin
                            transport_error <= ERROR_BAD_STATE;
                            frame_open <= 1'b0;
                        end else begin
                            frame_type <= decoded_byte;
                            have_type <= 1'b1;
                        end
                    end else if (payload_length < 7'd64) begin
                        payload_length <= payload_length + 7'd1;
                    end else begin
                        frame_too_long <= 1'b1;
                    end
                end else if (!escape_pending &&
                             (rx_data == ESC_BYTE)) begin
                    escape_pending <= 1'b1;
                end else if (!escape_pending &&
                             (rx_data == END_BYTE)) begin
                    if (!have_type) begin
                        // Consecutive END bytes delimit no frame and the most
                        // recent END may serve as the next opening delimiter.
                        frame_open <= 1'b1;
                        payload_length <= 7'd0;
                        frame_too_long <= 1'b0;
                    end else begin
                        frame_open <= 1'b0;
                        if ((frame_type != TYPE_LOAD_CHUNK) &&
                            (frame_type != TYPE_LOAD_FINAL) &&
                            (frame_type != TYPE_RUN)) begin
                            transport_error <= ERROR_BAD_TYPE;
                        end else if ((frame_type == TYPE_RUN) &&
                                     (payload_length != 7'd0)) begin
                            transport_error <= ERROR_BAD_LENGTH;
                        end else if ((frame_type == TYPE_RUN) &&
                                     !final_acknowledged) begin
                            transport_error <= ERROR_BAD_STATE;
                        end else if (frame_type == TYPE_RUN) begin
                            run_accept_pulse <= 1'b1;
                        end else if (frame_too_long ||
                                     (payload_length == 7'd0)) begin
                            transport_error <= ERROR_BAD_LENGTH;
                        end else if (final_acknowledged) begin
                            transport_error <= ERROR_BAD_STATE;
                        end else if ((frame_type == TYPE_LOAD_CHUNK) &&
                            (({1'b0, cumulative_count} +
                              {10'd0, payload_length}) >=
                             {1'b0, MODEL_BYTES})) begin
                            transport_error <= ERROR_BAD_LENGTH;
                        end else if ((frame_type == TYPE_LOAD_FINAL) &&
                            (({1'b0, cumulative_count} +
                              {10'd0, payload_length}) >
                             {1'b0, MODEL_BYTES})) begin
                            transport_error <= ERROR_BAD_LENGTH;
                        end else begin
                            accepted_length <= payload_length;
                            accepted_final <=
                                frame_type == TYPE_LOAD_FINAL;
                            load_accept_pulse <= 1'b1;
                        end
                    end
                end
            end
        end
    end

    // Drain a validated chunk through the common ready/valid model stream.
    typedef enum logic [1:0] {
        DRAIN_IDLE,
        DRAIN_READ,
        DRAIN_SEND
    } drain_state_t;

    drain_state_t drain_state;
    logic [5:0] drain_index;
    logic [6:0] drain_length;
    logic drain_final;
    logic [14:0] cumulative_count;
    logic drain_complete;

    always_comb begin
        buffer_read_enable = (drain_state == DRAIN_READ) &&
                             (transport_error == 8'd0);
        buffer_read_address = drain_index;
        model_valid = (drain_state == DRAIN_SEND) &&
                      (transport_error == 8'd0);
        model_data = buffer_read_data;
        model_last = drain_final &&
                     ({1'b0, drain_index} == (drain_length - 7'd1));
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drain_state <= DRAIN_IDLE;
            drain_index <= 6'd0;
            drain_length <= 7'd0;
            drain_final <= 1'b0;
            cumulative_count <= 15'd0;
            drain_complete <= 1'b0;
        end else begin
            drain_complete <= 1'b0;
            if (transport_error != 8'd0) begin
                drain_state <= DRAIN_IDLE;
            end else begin
                case (drain_state)
                    DRAIN_IDLE: if (load_accept_pulse) begin
                        drain_index <= 6'd0;
                        drain_length <= accepted_length;
                        drain_final <= accepted_final;
                        drain_state <= DRAIN_READ;
                    end

                    DRAIN_READ: drain_state <= DRAIN_SEND;

                    DRAIN_SEND: if (model_valid && model_ready) begin
                        if ({1'b0, drain_index} ==
                            (drain_length - 7'd1)) begin
                            cumulative_count <= cumulative_count +
                                {8'd0, drain_length};
                            drain_complete <= 1'b1;
                            drain_state <= DRAIN_IDLE;
                        end else begin
                            drain_index <= drain_index + 6'd1;
                            drain_state <= DRAIN_READ;
                        end
                    end

                    default: drain_state <= DRAIN_IDLE;
                endcase
            end
        end
    end

    // RUN is held until the core can accept it.  An autonomous loader-error
    // result wins and discards a pending RUN exactly as required.
    always_comb run_valid = run_pending && final_acknowledged &&
                            !result_valid &&
                            (transport_error == 8'd0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run_pending <= 1'b0;
        end else if (transport_error != 8'd0) begin
            run_pending <= 1'b0;
        end else if (result_valid) begin
            run_pending <= 1'b0;
        end else begin
            if (run_accept_pulse)
                run_pending <= 1'b1;
            if (run_valid && run_ready)
                run_pending <= 1'b0;
        end
    end

    // Shared byte-stuffing engine for READY, ACK, RESULT, and ERROR frames.
    logic slip_start_valid;
    logic slip_start_ready;
    logic slip_data_valid;
    logic slip_data_ready;
    logic [7:0] slip_data;
    logic slip_data_last;
    logic slip_frame_done;

    slip_frame_tx encoder (
        .clk(clk), .rst_n(rst_n),
        .start_valid(slip_start_valid),
        .start_ready(slip_start_ready),
        .data_valid(slip_data_valid),
        .data_ready(slip_data_ready),
        .data(slip_data), .data_last(slip_data_last),
        .frame_done(slip_frame_done),
        .tx_valid(tx_valid), .tx_ready(tx_ready), .tx_data(tx_data)
    );

    typedef enum logic [2:0] {
        OUT_IDLE,
        OUT_START,
        OUT_FIXED_DATA,
        OUT_RESULT_DATA,
        OUT_WAIT_DONE,
        OUT_TERMINAL
    } out_state_t;

    localparam logic [1:0] OUT_READY = 2'd0;
    localparam logic [1:0] OUT_ACK = 2'd1;
    localparam logic [1:0] OUT_ERROR = 2'd2;
    localparam logic [1:0] OUT_RESULT = 2'd3;

    out_state_t out_state;
    logic [1:0] out_kind;
    logic [2:0] out_index;
    logic ack_pending;
    logic error_sent;

    assign load_locked = load_accept_pulse || drain_complete ||
        (drain_state != DRAIN_IDLE) || ack_pending ||
        ((out_kind == OUT_ACK) && (out_state != OUT_IDLE));

    always_comb begin
        slip_start_valid = out_state == OUT_START;
        slip_data_valid = 1'b0;
        slip_data = 8'd0;
        slip_data_last = 1'b0;
        result_ready = 1'b0;

        if (out_state == OUT_FIXED_DATA) begin
            slip_data_valid = 1'b1;
            case (out_kind)
                OUT_READY: begin
                    slip_data = TYPE_READY;
                    slip_data_last = 1'b1;
                end
                OUT_ACK: begin
                    case (out_index)
                        3'd0: slip_data = TYPE_LOAD_ACK;
                        3'd1: slip_data = cumulative_count[7:0];
                        3'd2: slip_data = {1'b0,
                                           cumulative_count[14:8]};
                        default: slip_data = 8'd0;
                    endcase
                    slip_data_last = out_index == 3'd4;
                end
                OUT_ERROR: begin
                    slip_data = (out_index == 3'd0)
                        ? TYPE_ERROR : transport_error;
                    slip_data_last = out_index == 3'd1;
                end
                default: begin
                    slip_data = TYPE_RESULT;
                    slip_data_last = 1'b0;
                end
            endcase
        end else if (out_state == OUT_RESULT_DATA) begin
            slip_data_valid = result_valid;
            slip_data = result_data;
            slip_data_last = result_last;
            result_ready = slip_data_ready;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_state <= OUT_START;
            out_kind <= OUT_READY;
            out_index <= 3'd0;
            ack_pending <= 1'b0;
            final_acknowledged <= 1'b0;
            error_sent <= 1'b0;
        end else begin
            if (drain_complete)
                ack_pending <= 1'b1;

            case (out_state)
                OUT_IDLE: begin
                    out_index <= 3'd0;
                    if ((transport_error != 8'd0) && !error_sent) begin
                        out_kind <= OUT_ERROR;
                        out_state <= OUT_START;
                    end else if (ack_pending) begin
                        out_kind <= OUT_ACK;
                        out_state <= OUT_START;
                    end else if (final_acknowledged && result_valid) begin
                        out_kind <= OUT_RESULT;
                        out_state <= OUT_START;
                    end
                end

                OUT_START: if (slip_start_valid && slip_start_ready) begin
                    out_index <= 3'd0;
                    out_state <= OUT_FIXED_DATA;
                end

                OUT_FIXED_DATA: if (slip_data_valid && slip_data_ready) begin
                    if (out_kind == OUT_RESULT) begin
                        out_state <= OUT_RESULT_DATA;
                    end else if (slip_data_last) begin
                        out_state <= OUT_WAIT_DONE;
                    end else begin
                        out_index <= out_index + 3'd1;
                    end
                end

                OUT_RESULT_DATA: if (result_valid && result_ready &&
                                    result_last)
                    out_state <= OUT_WAIT_DONE;

                OUT_WAIT_DONE: if (slip_frame_done) begin
                    case (out_kind)
                        OUT_READY: begin end
                        OUT_ACK: begin
                            ack_pending <= 1'b0;
                            if (drain_final)
                                final_acknowledged <= 1'b1;
                        end
                        OUT_ERROR: error_sent <= 1'b1;
                        default: begin end
                    endcase
                    out_state <= (out_kind == OUT_ERROR)
                        ? OUT_TERMINAL : OUT_IDLE;
                end

                OUT_TERMINAL: begin end

                default: out_state <= OUT_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
