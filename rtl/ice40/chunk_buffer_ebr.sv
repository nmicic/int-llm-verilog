// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// The transport requires only 64 bytes, but declaring the native 512 x 8
// EBR geometry prevents the buffer from becoming 512 distributed flip-flops.
// No initialization is required: a validated frame writes every byte before
// the corresponding address is read.
module chunk_buffer_ebr (
    input  wire       clk,
    input  wire       write_enable,
    input  wire [5:0] write_address,
    input  wire [7:0] write_data,
    input  wire       read_enable,
    input  wire [5:0] read_address,
    output logic [7:0] read_data
);

    (* ram_style = "block", no_rw_check *)
    logic [7:0] storage [0:511];

    always_ff @(posedge clk) begin
        if (write_enable)
            storage[{3'd0, write_address}] <= write_data;
        if (read_enable)
            read_data <= storage[{3'd0, read_address}];
    end

endmodule

`default_nettype wire
