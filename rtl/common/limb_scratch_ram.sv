// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Synchronous 256 x 16 simple-dual-port scratch RAM. No initial contents are
// assumed; clients overwrite every location before reading it.
module limb_scratch_ram (
    input  wire        clk,
    input  wire        read_enable,
    input  wire [7:0]  read_address,
    output logic [15:0] read_data,
    input  wire        write_enable,
    input  wire [7:0]  write_address,
    input  wire [15:0] write_data
);

    (* ram_style = "block", no_rw_check *) logic [15:0] storage [0:255];

    always_ff @(posedge clk) begin
        if (read_enable)
            read_data <= storage[read_address];
        if (write_enable)
            storage[write_address] <= write_data;
    end

endmodule

`default_nettype wire
