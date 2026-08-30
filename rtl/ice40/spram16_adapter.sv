// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Ready/valid wrapper for one iCE40 UltraPlus 16K x 16 SPRAM block.  At most
// one request is outstanding.  The primitive's registered DATAOUT is held by
// issuing no further request until the response is accepted; write response
// data is deliberately unspecified and must be ignored by the caller.
module spram16_adapter (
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
    output wire [15:0]  rsp_rdata
);

    wire request_transfer = req_valid && req_ready;
    wire [15:0] primitive_dataout;

    always_comb begin
        req_ready = !rsp_valid;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsp_valid <= 1'b0;
        end else begin
            if (rsp_valid && rsp_ready)
                rsp_valid <= 1'b0;
            if (request_transfer)
                rsp_valid <= 1'b1;
        end
    end

    assign rsp_rdata = primitive_dataout;

    SB_SPRAM256KA storage (
        .ADDRESS(req_addr),
        .DATAIN(req_wdata),
        .MASKWREN(req_wmask),
        .WREN(request_transfer && req_write),
        .CHIPSELECT(request_transfer),
        .CLOCK(clk),
        .STANDBY(1'b0),
        .SLEEP(1'b0),
        .POWEROFF(1'b1),
        .DATAOUT(primitive_dataout)
    );

endmodule

`default_nettype wire
