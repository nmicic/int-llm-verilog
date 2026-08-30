// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Scheduler working-state store. The array is deliberately not initialized:
// software-visible behavior may only read entries written by the current run.
// On iCE40, 256 x 64 maps to four 256 x 16 SB_RAM40_4K blocks. Read data is
// registered with one-cycle latency; simultaneous read/write to the same
// address is outside the contract and must be avoided by the caller.
module wide_register_file (
    input  wire        clk,
    input  wire        read_enable,
    input  wire [7:0]  read_address,
    output logic [63:0] read_data,
    input  wire        write_enable,
    input  wire [7:0]  write_address,
    input  wire [3:0]  write_mask,
    input  wire [63:0] write_data
);

    (* ram_style = "block", no_rw_check *)
    logic [63:0] storage [0:255];

    always_ff @(posedge clk) begin
        if (read_enable)
            read_data <= storage[read_address];
        if (write_enable) begin
            if (write_mask[0])
                storage[write_address][15:0] <= write_data[15:0];
            if (write_mask[1])
                storage[write_address][31:16] <= write_data[31:16];
            if (write_mask[2])
                storage[write_address][47:32] <= write_data[47:32];
            if (write_mask[3])
                storage[write_address][63:48] <= write_data[63:48];
        end
    end

endmodule

`default_nettype wire
