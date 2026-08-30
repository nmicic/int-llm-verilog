// SPDX-License-Identifier: Apache-2.0
// Tiny toolchain-only ECP5 smoke design. This is not the MicroGPT target top.
module ecp5_toolchain_smoke (
    input  wire clk_25mhz,
    input  wire reset_n,
    input  wire uart_rx,
    output wire uart_tx,
    output wire status_busy,
    output wire status_error
);
    reg [23:0] counter;

    always @(posedge clk_25mhz or negedge reset_n) begin
        if (!reset_n)
            counter <= 24'd0;
        else
            counter <= counter + 24'd1;
    end

    assign uart_tx = uart_rx;
    assign status_busy = counter[22];
    assign status_error = counter[23];
endmodule
