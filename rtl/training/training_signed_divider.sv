// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Exact signed fixed-point division. The restoring divider evaluates
// trunc((a << req_fraction_bits) / b) one numerator bit per cycle and applies
// the result sign only after the unsigned magnitude is complete. Q16.48 model
// division and raw integer Newton quotients therefore share one physical lane.
module training_signed_divider (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         req_valid,
    output wire         req_ready,
    input  wire [63:0]  req_numerator,
    input  wire [63:0]  req_denominator,
    input  wire [5:0]   req_fraction_bits,
    output logic        rsp_valid,
    input  wire         rsp_ready,
    output logic [63:0] rsp_result
);
    typedef enum logic [1:0] {
        ST_IDLE,
        ST_DIVIDE,
        ST_RESPONSE
    } state_t;

    state_t state;
    logic [63:0] numerator_magnitude;
    logic [63:0] denominator_magnitude;
    logic [64:0] remainder;
    logic [63:0] quotient;
    logic [6:0] bit_index;
    logic [5:0] fraction_bits_latched;
    logic negative_result;

    wire [63:0] request_numerator_magnitude = req_numerator[63]
        ? (~req_numerator + 64'd1) : req_numerator;
    wire [63:0] request_denominator_magnitude = req_denominator[63]
        ? (~req_denominator + 64'd1) : req_denominator;

    logic numerator_bit;
    logic [5:0] numerator_index;
    logic [64:0] shifted_remainder;
    logic quotient_bit;
    logic [64:0] next_remainder;
    logic [63:0] next_quotient;

    assign req_ready = state == ST_IDLE;

    always_comb begin
        numerator_bit = 1'b0;
        numerator_index = 6'(bit_index -
            {1'b0, fraction_bits_latched});
        if (bit_index >= {1'b0, fraction_bits_latched})
            numerator_bit = numerator_magnitude[numerator_index];
        shifted_remainder = (remainder << 1) |
            {{64{1'b0}}, numerator_bit};
        quotient_bit = shifted_remainder >=
            {1'b0, denominator_magnitude};
        next_remainder = quotient_bit
            ? shifted_remainder - {1'b0, denominator_magnitude}
            : shifted_remainder;
        next_quotient = quotient;
        if (bit_index < 7'd64)
            next_quotient[bit_index[5:0]] = quotient_bit;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            numerator_magnitude <= 64'd0;
            denominator_magnitude <= 64'd0;
            remainder <= 65'd0;
            quotient <= 64'd0;
            bit_index <= 7'd0;
            fraction_bits_latched <= 6'd0;
            negative_result <= 1'b0;
            rsp_valid <= 1'b0;
            rsp_result <= 64'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    rsp_valid <= 1'b0;
                    if (req_valid && req_ready) begin
                        numerator_magnitude <= request_numerator_magnitude;
                        denominator_magnitude <= request_denominator_magnitude;
                        remainder <= 65'd0;
                        quotient <= 64'd0;
                        bit_index <= 7'd63 +
                            {1'b0, req_fraction_bits};
                        fraction_bits_latched <= req_fraction_bits;
                        negative_result <= req_numerator[63] ^
                            req_denominator[63];
                        if (req_denominator == 64'd0) begin
                            rsp_result <= 64'd0;
                            rsp_valid <= 1'b1;
                            state <= ST_RESPONSE;
                        end else begin
                            state <= ST_DIVIDE;
                        end
                    end
                end

                ST_DIVIDE: begin
                    remainder <= next_remainder;
                    quotient <= next_quotient;
                    if (bit_index == 7'd0) begin
                        rsp_result <= negative_result
                            ? (~next_quotient + 64'd1) : next_quotient;
                        rsp_valid <= 1'b1;
                        state <= ST_RESPONSE;
                    end else begin
                        bit_index <= bit_index - 7'd1;
                    end
                end

                ST_RESPONSE: begin
                    if (rsp_valid && rsp_ready) begin
                        rsp_valid <= 1'b0;
                        state <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
