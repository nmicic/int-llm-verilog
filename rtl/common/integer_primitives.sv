// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Modulo-2^64 integer operations and xorshift64.  Variable shifts are
// deliberately bit-serial so they do not infer a wide barrel shifter.
module integer_primitives (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [2:0]  req_op,
    input  wire [63:0] req_a,
    input  wire [63:0] req_b,
    input  wire [5:0]  req_shift,
    output logic       rsp_valid,
    input  wire        rsp_ready,
    output logic [63:0] rsp_result,
    output logic [63:0] rsp_aux
);

    localparam logic [2:0] OP_ADD = 3'd0;
    localparam logic [2:0] OP_SUB = 3'd1;
    localparam logic [2:0] OP_NEG = 3'd2;
    localparam logic [2:0] OP_SHL = 3'd3;
    localparam logic [2:0] OP_ASR = 3'd4;
    localparam logic [2:0] OP_RNG = 3'd5;

    typedef enum logic [1:0] {ST_IDLE, ST_SHIFT, ST_RESULT} state_t;
    state_t state;
    logic [63:0] shift_value;
    logic [5:0] shifts_left;
    logic       shift_arithmetic;

    logic [63:0] rng_x1;
    logic [63:0] rng_x2;
    logic [63:0] rng_x3;

    always_comb begin
        req_ready = (state == ST_IDLE);
        rsp_valid = (state == ST_RESULT);
        rng_x1 = req_a ^ (req_a << 13);
        rng_x2 = rng_x1 ^ (rng_x1 >> 7);
        rng_x3 = rng_x2 ^ (rng_x2 << 17);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            shift_value <= 64'd0;
            shifts_left <= 6'd0;
            shift_arithmetic <= 1'b0;
            rsp_result <= 64'd0;
            rsp_aux <= 64'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid && req_ready) begin
                        rsp_aux <= 64'd0;
                        case (req_op)
                            OP_ADD: begin
                                rsp_result <= req_a + req_b;
                                state <= ST_RESULT;
                            end
                            OP_SUB: begin
                                rsp_result <= req_a - req_b;
                                state <= ST_RESULT;
                            end
                            OP_NEG: begin
                                rsp_result <= ~req_a + 64'd1;
                                state <= ST_RESULT;
                            end
                            OP_SHL, OP_ASR: begin
                                if (req_shift == 6'd0) begin
                                    rsp_result <= req_a;
                                    state <= ST_RESULT;
                                end else begin
                                    shift_value <= req_a;
                                    shifts_left <= req_shift;
                                    shift_arithmetic <= (req_op == OP_ASR);
                                    state <= ST_SHIFT;
                                end
                            end
                            OP_RNG: begin
                                rsp_result <= rng_x3;
                                rsp_aux <= {16'd0, rng_x3[63:16]};
                                state <= ST_RESULT;
                            end
                            default: begin
                                rsp_result <= 64'd0;
                                state <= ST_RESULT;
                            end
                        endcase
                    end
                end

                ST_SHIFT: begin
                    if (shift_arithmetic)
                        shift_value <= {shift_value[63], shift_value[63:1]};
                    else
                        shift_value <= shift_value << 1;
                    if (shifts_left == 6'd1) begin
                        rsp_result <= shift_arithmetic
                            ? {shift_value[63], shift_value[63:1]}
                            : (shift_value << 1);
                        state <= ST_RESULT;
                    end else begin
                        shifts_left <= shifts_left - 6'd1;
                    end
                end

                ST_RESULT: begin
                    if (rsp_valid && rsp_ready)
                        state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
