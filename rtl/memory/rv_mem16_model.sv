// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Behavioral 16K x 16 request/response memory for simulation.  It models a
// registered read and provides no read-during-write forwarding.  DELAY adds
// deterministic response wait cycles; randomized request/response stalls are
// injected by the transport-only Verilator harness around this contract.
module rv_mem16_model #(
    parameter integer DELAY = 1
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         req_valid,
    output logic        req_ready,
    input  wire         req_write,
    input  wire [13:0]  req_addr,
    input  wire [15:0]  req_wdata,
    input  wire [3:0]   req_wmask,
    output logic        rsp_valid,
    input  wire         rsp_ready,
    output logic [15:0] rsp_rdata
);

    logic [15:0] memory [0:16383];
    logic [15:0] captured_read;
    logic [15:0] delay_count;
    logic        pending;
    integer      nibble;

    always_comb begin
        req_ready = !pending && !rsp_valid;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsp_valid <= 1'b0;
            rsp_rdata <= 16'hxxxx;
            captured_read <= 16'hxxxx;
            delay_count <= 16'd0;
            pending <= 1'b0;
        end else begin
            if (rsp_valid && rsp_ready)
                rsp_valid <= 1'b0;

            if (pending) begin
                if (delay_count == 16'd0) begin
                    rsp_rdata <= captured_read;
                    rsp_valid <= 1'b1;
                    pending <= 1'b0;
                end else begin
                    delay_count <= delay_count - 16'd1;
                end
            end

            if (req_valid && req_ready) begin
                pending <= 1'b1;
                delay_count <= DELAY[15:0];
                if (req_write) begin
                    captured_read <= 16'hxxxx;
                    for (nibble = 0; nibble < 4; nibble = nibble + 1)
                        if (req_wmask[nibble])
                            memory[req_addr][nibble*4 +: 4] <=
                                req_wdata[nibble*4 +: 4];
                end else begin
                    captured_read <= memory[req_addr];
                end
            end
        end
    end

endmodule

`default_nettype wire
