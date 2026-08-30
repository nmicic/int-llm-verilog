// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić
//
// Toolchain-only smoke design. This is not MicroGPT RTL.

`default_nettype none

module toolchain_smoke (
    input  wire clk_12mhz,
    input  wire reset_n,
    input  wire uart_rx,
    output wire uart_tx,
    output wire led_red_n,
    output wire led_green_n
);
    reg [23:0] counter = 24'd0;

    always @(posedge clk_12mhz) begin
        if (!reset_n)
            counter <= 24'd0;
        else
            counter <= counter + 24'd1;
    end

    assign uart_tx = uart_rx ^ counter[22];
    assign led_red_n = ~counter[23];
    assign led_green_n = ~counter[22];
endmodule

`default_nettype wire
