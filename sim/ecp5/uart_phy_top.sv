// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

module uart_phy_top (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       uart_rx,
    output wire       rx_valid,
    input  wire       rx_ready,
    output wire [7:0] rx_data,
    output wire       rx_overflow,
    input  wire       tx_valid,
    output wire       tx_ready,
    input  wire [7:0] tx_data,
    output wire       uart_tx
);
    ecp5_uart_rx_8n1 receiver (
        .clk(clk), .rst_n(rst_n), .uart_rx(uart_rx),
        .byte_valid(rx_valid), .byte_ready(rx_ready),
        .byte_data(rx_data), .overflow(rx_overflow)
    );

    ecp5_uart_tx_8n1 transmitter (
        .clk(clk), .rst_n(rst_n),
        .byte_valid(tx_valid), .byte_ready(tx_ready),
        .byte_data(tx_data), .uart_tx(uart_tx)
    );
endmodule

`default_nettype wire
