// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

/* verilator lint_off DECLFILENAME */

// Registered simple-dual-port storage used by the scheduled training core.
// Read and write transactions may occur together. Read-during-write behavior
// is never part of the training contract.
module training_fit_sdp_ram #(
    parameter integer WIDTH = 16,
    parameter integer DEPTH = 1024,
    parameter integer ADDR_WIDTH = 10
) (
    input  wire                  clk,
    input  wire                  read_enable,
    input  wire [ADDR_WIDTH-1:0] read_address,
    output logic [WIDTH-1:0]     read_data,
    input  wire                  write_enable,
    input  wire [ADDR_WIDTH-1:0] write_address,
    input  wire [WIDTH-1:0]      write_data
);
    (* ram_style = "block", no_rw_check *)
    logic [WIDTH-1:0] storage [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (read_enable)
            read_data <= storage[read_address];
        if (write_enable)
            storage[write_address] <= write_data;
    end
endmodule

// The 64-bit activation region is four independently inferred 16-bit lanes.
// Together they provide one registered 64-bit read and one 64-bit write.
module training_fit_wide_sdp_ram #(
    parameter integer DEPTH = 6144,
    parameter integer ADDR_WIDTH = 13
) (
    input  wire                  clk,
    input  wire                  read_enable,
    input  wire [ADDR_WIDTH-1:0] read_address,
    output logic [63:0]          read_data,
    input  wire                  write_enable,
    input  wire [ADDR_WIDTH-1:0] write_address,
    input  wire [63:0]           write_data
);
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane0 [0:DEPTH-1];
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane1 [0:DEPTH-1];
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane2 [0:DEPTH-1];
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane3 [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (read_enable) begin
            read_data[15:0] <= lane0[read_address];
            read_data[31:16] <= lane1[read_address];
            read_data[47:32] <= lane2[read_address];
            read_data[63:48] <= lane3[read_address];
        end
        if (write_enable) begin
            lane0[write_address] <= write_data[15:0];
            lane1[write_address] <= write_data[31:16];
            lane2[write_address] <= write_data[47:32];
            lane3[write_address] <= write_data[63:48];
        end
    end
endmodule

/* verilator lint_on DECLFILENAME */

`default_nettype wire
