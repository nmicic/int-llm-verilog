// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Exact unsigned quotient floor(2^96 / denominator). Denominator, remainder,
// and tentative difference live as 16-bit limbs in one EBR. Quotient bits are
// accumulated sixteen at a time and streamed directly to the caller, avoiding
// a 64-bit fabric shift register.
module reciprocal_divider (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [63:0] req_denominator,
    output logic       rsp_valid,
    input  wire        rsp_ready,
    output logic [15:0] rsp_limb,
    output logic [1:0]  rsp_limb_index,
    output logic        rsp_last
);

    localparam logic [7:0] DEN_BASE = 8'd0;
    localparam logic [7:0] REM_BASE = 8'd4;
    localparam logic [7:0] DIFF_BASE = 8'd8;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_LOAD,
        ST_CLEAR,
        ST_SHIFT_REQ,
        ST_SHIFT_WRITE,
        ST_SUB_REM_REQ,
        ST_SUB_DEN_REQ,
        ST_SUB_WRITE,
        ST_COPY_REQ,
        ST_COPY_WRITE,
        ST_EMIT
    } state_t;

    state_t state;
    logic [1:0] limb_index;
    logic [6:0] bit_index;
    logic shift_carry;
    logic subtract_borrow;
    logic [15:0] remainder_limb;
    logic [14:0] quotient_partial;
    logic [15:0] response_limb;
    logic [1:0] response_limb_index;

    logic memory_read_enable;
    logic [7:0] memory_read_address;
    logic [15:0] memory_read_data;
    logic memory_write_enable;
    logic [7:0] memory_write_address;
    logic [15:0] memory_write_data;
    logic [15:0] request_limb;
    logic [16:0] subtract_sum;
    wire [15:0] quotient_with_zero = {quotient_partial, 1'b0};
    wire [15:0] quotient_with_one = {quotient_partial, 1'b1};

    limb_scratch_ram work_ram (
        .clk(clk),
        .read_enable(memory_read_enable),
        .read_address(memory_read_address),
        .read_data(memory_read_data),
        .write_enable(memory_write_enable),
        .write_address(memory_write_address),
        .write_data(memory_write_data)
    );

    always_comb begin
        req_ready = (state == ST_LOAD) && (limb_index == 2'd3);
        rsp_valid = state == ST_EMIT;
        rsp_limb = response_limb;
        rsp_limb_index = response_limb_index;
        rsp_last = response_limb_index == 2'd0;

        case (limb_index)
            2'd0: request_limb = req_denominator[15:0];
            2'd1: request_limb = req_denominator[31:16];
            2'd2: request_limb = req_denominator[47:32];
            default: request_limb = req_denominator[63:48];
        endcase

        // Carry-out is the inverse of the next borrow for
        // remainder_limb - denominator_limb - subtract_borrow.
        subtract_sum = {1'b0, remainder_limb} +
                       {1'b0, ~memory_read_data} +
                       {{16{1'b0}}, ~subtract_borrow};

        memory_read_enable = 1'b0;
        memory_read_address = REM_BASE + {6'd0, limb_index};
        case (state)
            ST_SHIFT_REQ, ST_SUB_REM_REQ:
                memory_read_enable = 1'b1;
            ST_SUB_DEN_REQ: begin
                memory_read_enable = 1'b1;
                memory_read_address = DEN_BASE + {6'd0, limb_index};
            end
            ST_COPY_REQ: begin
                memory_read_enable = 1'b1;
                memory_read_address = DIFF_BASE + {6'd0, limb_index};
            end
            default: begin end
        endcase

        memory_write_enable = 1'b0;
        memory_write_address = DEN_BASE + {6'd0, limb_index};
        memory_write_data = 16'd0;
        case (state)
            ST_LOAD: begin
                memory_write_enable = req_valid;
                memory_write_data = request_limb;
            end
            ST_CLEAR: begin
                memory_write_enable = 1'b1;
                memory_write_address = REM_BASE + {6'd0, limb_index};
            end
            ST_SHIFT_WRITE: begin
                memory_write_enable = 1'b1;
                memory_write_address = REM_BASE + {6'd0, limb_index};
                memory_write_data = {
                    memory_read_data[14:0],
                    (limb_index == 2'd0)
                        ? (bit_index == 7'd96) : shift_carry
                };
            end
            ST_SUB_WRITE: begin
                memory_write_enable = 1'b1;
                memory_write_address = DIFF_BASE + {6'd0, limb_index};
                memory_write_data = subtract_sum[15:0];
            end
            ST_COPY_WRITE: begin
                memory_write_enable = 1'b1;
                memory_write_address = REM_BASE + {6'd0, limb_index};
                memory_write_data = memory_read_data;
            end
            default: begin end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            limb_index <= 2'd0;
            bit_index <= 7'd0;
            shift_carry <= 1'b0;
            subtract_borrow <= 1'b0;
            remainder_limb <= 16'd0;
            quotient_partial <= 15'd0;
            response_limb <= 16'd0;
            response_limb_index <= 2'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid) begin
                        limb_index <= 2'd0;
                        state <= ST_LOAD;
                    end
                end

                ST_LOAD: begin
                    if (req_valid) begin
                        if (limb_index == 2'd3) begin
                            limb_index <= 2'd0;
                            state <= ST_CLEAR;
                        end else begin
                            limb_index <= limb_index + 2'd1;
                        end
                    end
                end

                ST_CLEAR: begin
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        bit_index <= 7'd96;
                        shift_carry <= 1'b0;
                        subtract_borrow <= 1'b0;
                        quotient_partial <= 15'd0;
                        state <= ST_SHIFT_REQ;
                    end else begin
                        limb_index <= limb_index + 2'd1;
                    end
                end

                ST_SHIFT_REQ: state <= ST_SHIFT_WRITE;

                ST_SHIFT_WRITE: begin
                    shift_carry <= memory_read_data[15];
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        shift_carry <= 1'b0;
                        subtract_borrow <= 1'b0;
                        state <= ST_SUB_REM_REQ;
                    end else begin
                        limb_index <= limb_index + 2'd1;
                        state <= ST_SHIFT_REQ;
                    end
                end

                ST_SUB_REM_REQ: state <= ST_SUB_DEN_REQ;

                ST_SUB_DEN_REQ: begin
                    remainder_limb <= memory_read_data;
                    state <= ST_SUB_WRITE;
                end

                ST_SUB_WRITE: begin
                    subtract_borrow <= ~subtract_sum[16];
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        subtract_borrow <= 1'b0;
                        if (subtract_sum[16]) begin
                            state <= ST_COPY_REQ;
                        end else begin
                            if (bit_index <= 7'd63)
                                quotient_partial <= quotient_with_zero[14:0];
                            if ((bit_index <= 7'd63) &&
                                (bit_index[3:0] == 4'd0)) begin
                                response_limb <= quotient_with_zero;
                                response_limb_index <= bit_index[5:4];
                                state <= ST_EMIT;
                            end else begin
                                bit_index <= bit_index - 7'd1;
                                shift_carry <= 1'b0;
                                state <= ST_SHIFT_REQ;
                            end
                        end
                    end else begin
                        limb_index <= limb_index + 2'd1;
                        state <= ST_SUB_REM_REQ;
                    end
                end

                ST_COPY_REQ: state <= ST_COPY_WRITE;

                ST_COPY_WRITE: begin
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        if (bit_index <= 7'd63)
                            quotient_partial <= quotient_with_one[14:0];
                        if ((bit_index <= 7'd63) &&
                            (bit_index[3:0] == 4'd0)) begin
                            response_limb <= quotient_with_one;
                            response_limb_index <= bit_index[5:4];
                            state <= ST_EMIT;
                        end else begin
                            bit_index <= bit_index - 7'd1;
                            shift_carry <= 1'b0;
                            state <= ST_SHIFT_REQ;
                        end
                    end else begin
                        limb_index <= limb_index + 2'd1;
                        state <= ST_COPY_REQ;
                    end
                end

                ST_EMIT: begin
                    if (rsp_valid && rsp_ready) begin
                        if (rsp_last) begin
                            state <= ST_IDLE;
                        end else begin
                            bit_index <= bit_index - 7'd1;
                            shift_carry <= 1'b0;
                            state <= ST_SHIFT_REQ;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
