// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Synthesis-only inference probe for the scheduler register-file shape.
module rf_fit_top (
    input  wire        clk_12mhz,
    input  wire        read_enable,
    input  wire [7:0]  read_address,
    output wire [63:0] read_data,
    input  wire        write_enable,
    input  wire [7:0]  write_address,
    input  wire [63:0] write_data
);

    wide_register_file register_file (
        .clk(clk_12mhz),
        .read_enable(read_enable), .read_address(read_address),
        .read_data(read_data),
        .write_enable(write_enable), .write_address(write_address),
        .write_mask(4'b1111),
        .write_data(write_data)
    );

endmodule

`default_nettype wire
