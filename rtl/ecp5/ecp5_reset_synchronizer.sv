// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// ECP5-local active-low reset adapter: asynchronous assertion, two-clock
// synchronized release.
module ecp5_reset_synchronizer (
    input  wire clk,
    input  wire reset_n_async,
    output wire reset_n_sync
);
    /* verilator lint_off SYNCASYNCNET */
    logic [1:0] release_pipe;
    /* verilator lint_on SYNCASYNCNET */

    always_ff @(posedge clk or negedge reset_n_async) begin
        if (!reset_n_async)
            release_pipe <= 2'b00;
        else
            release_pipe <= {release_pipe[0], 1'b1};
    end

    assign reset_n_sync = release_pipe[1];
endmodule

`default_nettype wire
