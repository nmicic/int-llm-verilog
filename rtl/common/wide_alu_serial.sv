// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Modulo-2^64 add/subtract with an optional signed comparison against a third
// operand. The scheduler retains request operands through the response. One
// 16-bit carry lane emits each completed result limb directly to the shared
// EBR register file instead of building a duplicate 64-bit fabric register.
module wide_alu_serial (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [63:0] req_a,
    input  wire [63:0] req_b,
    input  wire        req_subtract,
    input  wire        req_compare,
    input  wire [63:0] req_compare_value,
    output logic       rsp_valid,
    input  wire        rsp_ready,
    output logic [15:0] rsp_limb,
    output logic [1:0]  rsp_limb_index,
    output logic        rsp_last,
    output logic        rsp_greater
);

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_CALCULATE,
        ST_EMIT
    } state_t;

    state_t state;
    logic [1:0] limb_index;
    logic carry_bit;
    logic subtract_latched;
    logic compare_latched;
    logic compare_greater;
    logic [15:0] response_limb;
    logic [1:0] response_limb_index;
    logic [15:0] operand_a_limb;
    logic [15:0] operand_b_limb;
    logic [15:0] compare_limb;
    logic [16:0] sum_next;
    logic compare_next;

    always_comb begin
        req_ready = state == ST_IDLE;
        rsp_valid = state == ST_EMIT;
        rsp_limb = response_limb;
        rsp_limb_index = response_limb_index;
        rsp_last = response_limb_index == 2'd3;

        case (limb_index)
            2'd0: begin
                operand_a_limb = req_a[15:0];
                operand_b_limb = req_b[15:0];
                compare_limb = req_compare_value[15:0];
            end
            2'd1: begin
                operand_a_limb = req_a[31:16];
                operand_b_limb = req_b[31:16];
                compare_limb = req_compare_value[31:16];
            end
            2'd2: begin
                operand_a_limb = req_a[47:32];
                operand_b_limb = req_b[47:32];
                compare_limb = req_compare_value[47:32];
            end
            default: begin
                operand_a_limb = req_a[63:48];
                operand_b_limb = req_b[63:48];
                compare_limb = req_compare_value[63:48];
            end
        endcase

        sum_next = {1'b0, operand_a_limb} +
                   {1'b0, operand_b_limb ^ {16{subtract_latched}}} +
                   {{16{1'b0}}, carry_bit};
        compare_next = (sum_next[15:0] == compare_limb)
            ? compare_greater : (sum_next[15:0] > compare_limb);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            limb_index <= 2'd0;
            carry_bit <= 1'b0;
            subtract_latched <= 1'b0;
            compare_latched <= 1'b0;
            compare_greater <= 1'b0;
            response_limb <= 16'd0;
            response_limb_index <= 2'd0;
            rsp_greater <= 1'b0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid && req_ready) begin
                        limb_index <= 2'd0;
                        carry_bit <= req_subtract;
                        subtract_latched <= req_subtract;
                        compare_latched <= req_compare;
                        compare_greater <= 1'b0;
                        rsp_greater <= 1'b0;
                        state <= ST_CALCULATE;
                    end
                end

                ST_CALCULATE: begin
                    response_limb <= sum_next[15:0];
                    response_limb_index <= limb_index;
                    carry_bit <= sum_next[16];
                    if (compare_latched) begin
                        compare_greater <= compare_next;
                        if (limb_index == 2'd3) begin
                            if (sum_next[15] != req_compare_value[63])
                                rsp_greater <= !sum_next[15];
                            else
                                rsp_greater <= compare_next;
                        end
                    end
                    state <= ST_EMIT;
                end

                ST_EMIT: begin
                    if (rsp_valid && rsp_ready) begin
                        if (rsp_last) begin
                            state <= ST_IDLE;
                        end else begin
                            limb_index <= limb_index + 2'd1;
                            state <= ST_CALCULATE;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
