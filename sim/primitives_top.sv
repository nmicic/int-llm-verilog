// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Test-only arbiter around the same synthesized primitive engines used by the
// common inference core.  The harness supplies and compares frozen vectors;
// no expected arithmetic is performed here.
module primitives_top (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [1:0]  req_unit,
    input  wire [2:0]  req_op,
    input  wire [63:0] req_a,
    input  wire [63:0] req_b,
    input  wire [5:0]  req_shift,
    input  wire [7:0]  req_byte,
    output logic       rsp_valid,
    input  wire        rsp_ready,
    output logic [63:0] rsp_result,
    output logic [63:0] rsp_aux
);

    localparam logic [1:0] UNIT_MATH = 2'd0;
    localparam logic [1:0] UNIT_INT  = 2'd1;
    localparam logic [1:0] UNIT_FNV  = 2'd2;

    logic busy;
    logic [1:0] active_unit;

    logic math_req_ready;
    logic math_rsp_valid;
    logic [63:0] math_rsp_result;
    logic int_req_ready;
    logic int_rsp_valid;
    logic [63:0] int_rsp_result;
    logic [63:0] int_rsp_aux;
    logic fnv_req_ready;
    logic fnv_rsp_valid;
    logic [15:0] fnv_rsp_limb;
    logic [1:0] fnv_rsp_limb_index;
    logic fnv_rsp_last;
    logic fnv_result_valid;
    logic [63:0] fnv_result;

    wire math_req_valid = req_valid && !busy && (req_unit == UNIT_MATH);
    wire int_req_valid = req_valid && !busy && (req_unit == UNIT_INT);
    wire fnv_req_valid = req_valid && !busy && (req_unit == UNIT_FNV);
    wire math_rsp_ready = rsp_ready && busy && (active_unit == UNIT_MATH);
    wire int_rsp_ready = rsp_ready && busy && (active_unit == UNIT_INT);
    wire fnv_rsp_ready = busy && (active_unit == UNIT_FNV) &&
                         !fnv_result_valid;

    fixed_math_engine math (
        .clk(clk), .rst_n(rst_n),
        .req_valid(math_req_valid), .req_ready(math_req_ready),
        .req_op(req_op), .req_a(req_a), .req_b(req_b),
        .rsp_valid(math_rsp_valid), .rsp_ready(math_rsp_ready),
        .rsp_result(math_rsp_result)
    );

    integer_primitives integer_unit (
        .clk(clk), .rst_n(rst_n),
        .req_valid(int_req_valid), .req_ready(int_req_ready),
        .req_op(req_op), .req_a(req_a), .req_b(req_b),
        .req_shift(req_shift),
        .rsp_valid(int_rsp_valid), .rsp_ready(int_rsp_ready),
        .rsp_result(int_rsp_result), .rsp_aux(int_rsp_aux)
    );

    fnv1a_byte fnv (
        .clk(clk), .rst_n(rst_n),
        .req_valid(fnv_req_valid), .req_ready(fnv_req_ready),
        .req_hash(req_a), .req_byte(req_byte),
        .rsp_valid(fnv_rsp_valid), .rsp_ready(fnv_rsp_ready),
        .rsp_limb(fnv_rsp_limb),
        .rsp_limb_index(fnv_rsp_limb_index),
        .rsp_last(fnv_rsp_last)
    );

    always_comb begin
        if (busy) begin
            req_ready = 1'b0;
        end else begin
            case (req_unit)
                UNIT_MATH: req_ready = math_req_ready;
                UNIT_INT: req_ready = int_req_ready;
                UNIT_FNV: req_ready = fnv_req_ready;
                default: req_ready = 1'b0;
            endcase
        end

        rsp_valid = 1'b0;
        rsp_result = 64'd0;
        rsp_aux = 64'd0;
        case (active_unit)
            UNIT_MATH: begin
                rsp_valid = busy && math_rsp_valid;
                rsp_result = math_rsp_result;
            end
            UNIT_INT: begin
                rsp_valid = busy && int_rsp_valid;
                rsp_result = int_rsp_result;
                rsp_aux = int_rsp_aux;
            end
            UNIT_FNV: begin
                rsp_valid = busy && fnv_result_valid;
                rsp_result = fnv_result;
            end
            default: begin end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0;
            active_unit <= UNIT_MATH;
            fnv_result_valid <= 1'b0;
            fnv_result <= 64'd0;
        end else begin
            if (req_valid && req_ready) begin
                busy <= 1'b1;
                active_unit <= req_unit;
                if (req_unit == UNIT_FNV) begin
                    fnv_result_valid <= 1'b0;
                    fnv_result <= 64'd0;
                end
            end
            if (fnv_rsp_valid && fnv_rsp_ready) begin
                case (fnv_rsp_limb_index)
                    2'd0: fnv_result[15:0] <= fnv_rsp_limb;
                    2'd1: fnv_result[31:16] <= fnv_rsp_limb;
                    2'd2: fnv_result[47:32] <= fnv_rsp_limb;
                    default: fnv_result[63:48] <= fnv_rsp_limb;
                endcase
                if (fnv_rsp_last)
                    fnv_result_valid <= 1'b1;
            end
            if (rsp_valid && rsp_ready) begin
                busy <= 1'b0;
                if (active_unit == UNIT_FNV)
                    fnv_result_valid <= 1'b0;
            end
        end
    end

endmodule

`default_nettype wire
