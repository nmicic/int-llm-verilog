// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// The sole model multiplier: one registered unsigned 16 x 16 product.
// synth_ice40 -dsp maps this operation to one SB_MAC16.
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
                rsp_product <= req_a * req_b;
                rsp_valid <= 1'b1;
            end
        end
    end

endmodule

`default_nettype wire
