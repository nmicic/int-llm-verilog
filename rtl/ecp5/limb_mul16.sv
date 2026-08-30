// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// ECP5 implementation of the common registered narrow-multiplier boundary.
// This file intentionally defines the same module interface as the generic
// common implementation; ECP5 source lists select this file instead. The
// target-local multiply is required to map to exactly one MULT18X18D, which is
// asserted from the synthesized netlist by the Phase 2A gate.
module limb_mul16 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [15:0] req_a,
    input  wire [15:0] req_b,
    output logic       rsp_valid,
    input  wire        rsp_ready,
    output logic [31:0] rsp_product
);

    (* use_dsp = "yes" *) wire [31:0] target_product = req_a * req_b;

    always_comb begin
        req_ready = !rsp_valid;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsp_valid <= 1'b0;
            rsp_product <= 32'd0;
        end else begin
            if (rsp_valid && rsp_ready)
                rsp_valid <= 1'b0;
            if (req_valid && req_ready) begin
                rsp_product <= target_product;
                rsp_valid <= 1'b1;
            end
        end
    end

endmodule

`default_nettype wire
