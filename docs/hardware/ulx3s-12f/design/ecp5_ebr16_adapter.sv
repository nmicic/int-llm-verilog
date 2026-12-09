// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// ECP5 implementation of the common 16K x 16 request/response memory
// contract. Four independent nibble lanes preserve req_wmask semantics while
// allowing synth_ecp5 to infer DP16KD block RAM. No initial value is assumed.
//
// STALL_MODE is a simulation/conformance aid. The physical top uses zero;
// staged tests use one (deterministic) and two (pseudo-random) to prove that
// the core does not depend on adapter request latency.
module ecp5_ebr16_adapter #(
    parameter integer ADDR_BITS = 14,
    parameter integer STALL_MODE = 0,
    parameter logic [31:0] STALL_SEED = 32'h6d2b79f5
) (
    input  wire         clk,
    input  wire         rst_n,

    input  wire         req_valid,
    output logic        req_ready,
    input  wire         req_write,
    input  wire [ADDR_BITS-1:0] req_addr,
    input  wire [15:0]  req_wdata,
    input  wire [3:0]   req_wmask,

    output logic        rsp_valid,
    input  wire         rsp_ready,
    output wire [15:0]  rsp_rdata
);

    (* ram_style = "block", no_rw_check *)
    logic [3:0] lane0 [0:(1<<ADDR_BITS)-1];
    (* ram_style = "block", no_rw_check *)
    logic [3:0] lane1 [0:(1<<ADDR_BITS)-1];
    (* ram_style = "block", no_rw_check *)
    logic [3:0] lane2 [0:(1<<ADDR_BITS)-1];
    (* ram_style = "block", no_rw_check *)
    logic [3:0] lane3 [0:(1<<ADDR_BITS)-1];

    logic [3:0] read_lane0;
    logic [3:0] read_lane1;
    logic [3:0] read_lane2;
    logic [3:0] read_lane3;
    logic [31:0] stall_lfsr;
    logic [31:0] stall_cycle;

    wire deterministic_stall = (stall_cycle[2:0] == 3'd1) ||
                               (stall_cycle[2:0] == 3'd2);
    wire random_stall = (stall_lfsr[2:0] == 3'd0) ||
                        (stall_lfsr[2:0] == 3'd3);
    wire request_stall = (STALL_MODE == 1) ? deterministic_stall :
                         (STALL_MODE == 2) ? random_stall : 1'b0;
    wire request_transfer = req_valid && req_ready;

    always_comb begin
        req_ready = !rsp_valid && !request_stall;
    end

    assign rsp_rdata = {read_lane3, read_lane2, read_lane1, read_lane0};

    // Keep memory access in a reset-free clocked process. Applying an
    // asynchronous reset to this process would force Yosys to lower all four
    // arrays into registers instead of DP16KD blocks.
    always_ff @(posedge clk) begin
        if (request_transfer) begin
            if (req_write) begin
                if (req_wmask[0]) lane0[req_addr] <= req_wdata[3:0];
                if (req_wmask[1]) lane1[req_addr] <= req_wdata[7:4];
                if (req_wmask[2]) lane2[req_addr] <= req_wdata[11:8];
                if (req_wmask[3]) lane3[req_addr] <= req_wdata[15:12];
            end else begin
                read_lane0 <= lane0[req_addr];
                read_lane1 <= lane1[req_addr];
                read_lane2 <= lane2[req_addr];
                read_lane3 <= lane3[req_addr];
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsp_valid <= 1'b0;
            stall_lfsr <= STALL_SEED;
            stall_cycle <= 32'd0;
        end else begin
            stall_cycle <= stall_cycle + 32'd1;
            stall_lfsr <= {stall_lfsr[30:0],
                           stall_lfsr[31] ^ stall_lfsr[21] ^
                           stall_lfsr[1] ^ stall_lfsr[0]};

            if (rsp_valid && rsp_ready)
                rsp_valid <= 1'b0;

            if (request_transfer) begin
                rsp_valid <= 1'b1;
            end
        end
    end

endmodule

`default_nettype wire
