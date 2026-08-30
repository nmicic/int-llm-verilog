// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Fixed 115200-baud, 8N1 receiver for the declared 25 MHz ECP5 clock.
// 25 MHz / 217 = 115207.4 baud (0.006% fast).
module ecp5_uart_rx_8n1 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       uart_rx,
    output logic      byte_valid,
    input  wire       byte_ready,
    output logic [7:0] byte_data,
    output logic      overflow
);
    localparam logic [7:0] BIT_RELOAD = 8'd216;
    localparam logic [7:0] HALF_RELOAD = 8'd107;

    typedef enum logic [1:0] {ST_IDLE, ST_START, ST_DATA, ST_STOP} state_t;
    state_t state;
    logic rx_meta;
    logic rx_sync;
    logic [7:0] baud_count;
    logic [2:0] bit_index;
    logic [7:0] shift_register;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_meta <= 1'b1;
            rx_sync <= 1'b1;
        end else begin
            rx_meta <= uart_rx;
            rx_sync <= rx_meta;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            baud_count <= 8'd0;
            bit_index <= 3'd0;
            shift_register <= 8'd0;
            byte_valid <= 1'b0;
            byte_data <= 8'd0;
            overflow <= 1'b0;
        end else begin
            overflow <= 1'b0;
            if (byte_valid && byte_ready)
                byte_valid <= 1'b0;
            case (state)
                ST_IDLE: if (!rx_sync) begin
                    baud_count <= HALF_RELOAD;
                    state <= ST_START;
                end
                ST_START: begin
                    if (baud_count != 8'd0)
                        baud_count <= baud_count - 8'd1;
                    else if (!rx_sync) begin
                        baud_count <= BIT_RELOAD;
                        bit_index <= 3'd0;
                        state <= ST_DATA;
                    end else begin
                        state <= ST_IDLE;
                    end
                end
                ST_DATA: begin
                    if (baud_count != 8'd0)
                        baud_count <= baud_count - 8'd1;
                    else begin
                        shift_register[bit_index] <= rx_sync;
                        baud_count <= BIT_RELOAD;
                        if (bit_index == 3'd7)
                            state <= ST_STOP;
                        else
                            bit_index <= bit_index + 3'd1;
                    end
                end
                ST_STOP: begin
                    if (baud_count != 8'd0)
                        baud_count <= baud_count - 8'd1;
                    else begin
                        state <= ST_IDLE;
                        if (rx_sync) begin
                            if (!byte_valid || byte_ready) begin
                                byte_data <= shift_register;
                                byte_valid <= 1'b1;
                            end else begin
                                overflow <= 1'b1;
                            end
                        end
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
