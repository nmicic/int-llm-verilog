// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Fixed 115200-baud, 8N1 receiver for the iCEBreaker's 12 MHz clock.
// 12 MHz / 104 = 115384.6 baud (0.16% fast).  A one-byte output holding
// register provides the only FIFO stage; completing another byte while that
// register is stalled raises overflow for the framed transport to latch.
module uart_rx_8n1 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       uart_rx,
    output logic      byte_valid,
    input  wire       byte_ready,
    output logic [7:0] byte_data,
    output logic      overflow
);

    localparam logic [6:0] BIT_RELOAD = 7'd103;
    localparam logic [6:0] HALF_RELOAD = 7'd51;

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_START,
        ST_DATA,
        ST_STOP
    } state_t;

    state_t state;
    logic rx_meta;
    logic rx_sync;
    logic [6:0] baud_count;
    logic [2:0] bit_index;
    logic [7:0] shift_register;

    // UART RX is asynchronous to the FPGA clock.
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
            baud_count <= 7'd0;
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
                ST_IDLE: begin
                    if (!rx_sync) begin
                        baud_count <= HALF_RELOAD;
                        state <= ST_START;
                    end
                end

                ST_START: begin
                    if (baud_count != 7'd0) begin
                        baud_count <= baud_count - 7'd1;
                    end else if (!rx_sync) begin
                        baud_count <= BIT_RELOAD;
                        bit_index <= 3'd0;
                        state <= ST_DATA;
                    end else begin
                        state <= ST_IDLE;
                    end
                end

                ST_DATA: begin
                    if (baud_count != 7'd0) begin
                        baud_count <= baud_count - 7'd1;
                    end else begin
                        shift_register[bit_index] <= rx_sync;
                        baud_count <= BIT_RELOAD;
                        if (bit_index == 3'd7)
                            state <= ST_STOP;
                        else
                            bit_index <= bit_index + 3'd1;
                    end
                end

                ST_STOP: begin
                    if (baud_count != 7'd0) begin
                        baud_count <= baud_count - 7'd1;
                    end else begin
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
