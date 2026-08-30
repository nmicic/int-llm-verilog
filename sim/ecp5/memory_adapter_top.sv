// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

module memory_adapter_top #(
    parameter integer MEMORY_STALL_MODE = 0
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         req_valid,
    output wire         req_ready,
    input  wire         req_write,
    input  wire [13:0]  req_addr,
    input  wire [15:0]  req_wdata,
    input  wire [3:0]   req_wmask,
    output wire         rsp_valid,
    input  wire         rsp_ready,
    output wire [15:0]  rsp_rdata
);
    ecp5_ebr16_adapter #(
        .STALL_MODE(MEMORY_STALL_MODE),
        .STALL_SEED(32'h6d2b79f5)
    ) memory (.*);
endmodule

`default_nettype wire
