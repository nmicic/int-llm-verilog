// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Byte-stuffs one decoded frame onto a ready/valid byte stream.  The caller
// supplies the type as its first data byte and marks the final decoded byte.
module slip_frame_tx (
    input  wire       clk,
    input  wire       rst_n,

    input  wire       start_valid,
    output logic      start_ready,
    input  wire       data_valid,
    output logic      data_ready,
    input  wire [7:0] data,
    input  wire       data_last,
    output logic      frame_done,

    output logic      tx_valid,
    input  wire       tx_ready,
    output logic [7:0] tx_data
);

    localparam logic [7:0] END_BYTE = 8'hc0;
    localparam logic [7:0] ESC_BYTE = 8'hdb;
    localparam logic [7:0] ESC_END_BYTE = 8'hdc;
    localparam logic [7:0] ESC_ESC_BYTE = 8'hdd;

    typedef enum logic [2:0] {
        ST_IDLE,
        ST_OPEN,
        ST_WAIT_DATA,
        ST_BYTE,
        ST_ESCAPE,
        ST_ESCAPE_CODE,
        ST_CLOSE
    } state_t;

    state_t state;
    logic [7:0] held_data;
    logic held_last;

    always_comb begin
        start_ready = (state == ST_IDLE);
        data_ready = (state == ST_WAIT_DATA);
        frame_done = 1'b0;
        tx_valid = 1'b0;
        tx_data = 8'd0;
        case (state)
            ST_OPEN, ST_CLOSE: begin
                tx_valid = 1'b1;
                tx_data = END_BYTE;
            end
            ST_BYTE: begin
                tx_valid = 1'b1;
                tx_data = held_data;
            end
            ST_ESCAPE: begin
                tx_valid = 1'b1;
                tx_data = ESC_BYTE;
            end
            ST_ESCAPE_CODE: begin
                tx_valid = 1'b1;
                tx_data = (held_data == END_BYTE)
                    ? ESC_END_BYTE : ESC_ESC_BYTE;
            end
            default: begin end
        endcase
        frame_done = (state == ST_CLOSE) && tx_valid && tx_ready;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            held_data <= 8'd0;
            held_last <= 1'b0;
        end else begin
            case (state)
                ST_IDLE: if (start_valid && start_ready)
                    state <= ST_OPEN;

                ST_OPEN: if (tx_valid && tx_ready)
                    state <= ST_WAIT_DATA;

                ST_WAIT_DATA: if (data_valid && data_ready) begin
                    held_data <= data;
                    held_last <= data_last;
                    if ((data == END_BYTE) || (data == ESC_BYTE))
                        state <= ST_ESCAPE;
                    else
                        state <= ST_BYTE;
                end

                ST_BYTE: if (tx_valid && tx_ready)
                    state <= held_last ? ST_CLOSE : ST_WAIT_DATA;

                ST_ESCAPE: if (tx_valid && tx_ready)
                    state <= ST_ESCAPE_CODE;

                ST_ESCAPE_CODE: if (tx_valid && tx_ready)
                    state <= held_last ? ST_CLOSE : ST_WAIT_DATA;

                ST_CLOSE: if (tx_valid && tx_ready)
                    state <= ST_IDLE;

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
