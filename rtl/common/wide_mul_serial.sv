// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Signed 64 x (16 or 64) multiplication using one unsigned limb_mul16.
// Operand magnitudes are ingested into one 16-bit EBR before request
// acceptance, then read serially into the sole DSP lane.
module wide_mul_serial (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         req_valid,
    output logic        req_ready,
    input  wire [63:0]  req_a,
    input  wire [63:0]  req_b,
    input  wire         req_b_is_16,
    input  wire [1:0]   req_shift,
    output logic        rsp_valid,
    input  wire         rsp_ready,
    output logic [15:0] rsp_limb,
    output logic [1:0]  rsp_limb_index,
    output logic        rsp_last
);

    localparam logic [1:0] SHIFT_12 = 2'd0;
    localparam logic [1:0] SHIFT_48 = 2'd1;
    localparam logic [1:0] SHIFT_49 = 2'd2;
    localparam logic [7:0] A_BASE = 8'd0;
    localparam logic [7:0] B_BASE = 8'd4;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_LOAD_A,
        ST_LOAD_B,
        ST_CONV_INIT,
        ST_PAIR_CHECK,
        ST_A_READ_REQ,
        ST_B_READ_REQ,
        ST_LIMB_REQ,
        ST_LIMB_RSP,
        ST_COMMIT_LIMB,
        ST_EMIT
    } state_t;

    state_t state;
    logic [34:0] convolution_sum;
    logic [18:0] convolution_carry;
    logic [2:0] output_index;
    logic [1:0] pair_i;
    logic [2:0] pair_j;
    logic [1:0] load_index;
    logic magnitude_carry;
    logic sign_carry;
    logic negative;
    logic b_is_16;
    logic [1:0] shift_select;
    logic [15:0] operand_a_limb;
    logic [14:0] shift_partial;
    logic [15:0] response_limb;
    logic [1:0] response_limb_index;

    logic [15:0] raw_load_limb;
    logic load_negative;
    logic [16:0] magnitude_sum;
    logic [16:0] sign_sum;
    logic [15:0] committed_limb;
    logic pair_in_range;

    logic memory_read_enable;
    logic [7:0] memory_read_address;
    logic [15:0] memory_read_data;
    logic memory_write_enable;
    logic [7:0] memory_write_address;
    logic [15:0] memory_write_data;

    logic limb_req_valid;
    logic limb_req_ready;
    logic limb_rsp_valid;
    logic limb_rsp_ready;
    logic [31:0] limb_product;

    limb_scratch_ram operand_ram (
        .clk(clk),
        .read_enable(memory_read_enable),
        .read_address(memory_read_address),
        .read_data(memory_read_data),
        .write_enable(memory_write_enable),
        .write_address(memory_write_address),
        .write_data(memory_write_data)
    );

    limb_mul16 limb (
        .clk(clk), .rst_n(rst_n),
        .req_valid(limb_req_valid), .req_ready(limb_req_ready),
        .req_a(operand_a_limb), .req_b(memory_read_data),
        .rsp_valid(limb_rsp_valid), .rsp_ready(limb_rsp_ready),
        .rsp_product(limb_product)
    );

    always_comb begin
        req_ready = (state == ST_LOAD_B) && (load_index == 2'd3);
        rsp_valid = (state == ST_EMIT);
        rsp_limb = response_limb;
        rsp_limb_index = response_limb_index;
        rsp_last = response_limb_index == 2'd3;
        limb_req_valid = (state == ST_LIMB_REQ);
        limb_rsp_ready = (state == ST_LIMB_RSP);

        case (load_index)
            2'd0: raw_load_limb = (state == ST_LOAD_A)
                ? req_a[15:0] : req_b[15:0];
            2'd1: raw_load_limb = (state == ST_LOAD_A)
                ? req_a[31:16] : req_b[31:16];
            2'd2: raw_load_limb = (state == ST_LOAD_A)
                ? req_a[47:32] : req_b[47:32];
            default: raw_load_limb = (state == ST_LOAD_A)
                ? req_a[63:48] : req_b[63:48];
        endcase
        load_negative = (state == ST_LOAD_A)
            ? req_a[63] : (req_b_is_16 ? req_b[15] : req_b[63]);
        if ((state == ST_LOAD_B) && req_b_is_16 &&
            (load_index != 2'd0)) begin
            raw_load_limb = 16'd0;
            load_negative = 1'b0;
        end
        magnitude_sum = {1'b0, ~raw_load_limb} +
                        {{16{1'b0}}, magnitude_carry};

        pair_j = output_index - {1'b0, pair_i};
        pair_in_range = ({1'b0, pair_i} <= output_index) &&
                        (pair_j <= 3'd3) &&
                        (!b_is_16 || (pair_j == 3'd0));

        sign_sum = {1'b0, ~convolution_sum[15:0]} +
                   {{16{1'b0}}, sign_carry};
        committed_limb = negative ? sign_sum[15:0]
                                  : convolution_sum[15:0];

        memory_read_enable = 1'b0;
        memory_read_address = A_BASE + {6'd0, pair_i};
        case (state)
            ST_A_READ_REQ:
                memory_read_enable = 1'b1;
            ST_B_READ_REQ: begin
                memory_read_enable = 1'b1;
                memory_read_address = B_BASE + {5'd0, pair_j};
            end
            default: begin end
        endcase

        memory_write_enable = 1'b0;
        memory_write_address = (state == ST_LOAD_A)
            ? (A_BASE + {6'd0, load_index})
            : (B_BASE + {6'd0, load_index});
        memory_write_data = load_negative
            ? magnitude_sum[15:0] : raw_load_limb;
        if ((state == ST_LOAD_A) || (state == ST_LOAD_B))
            memory_write_enable = req_valid;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            convolution_sum <= 35'd0;
            convolution_carry <= 19'd0;
            output_index <= 3'd0;
            pair_i <= 2'd0;
            load_index <= 2'd0;
            magnitude_carry <= 1'b1;
            sign_carry <= 1'b1;
            negative <= 1'b0;
            b_is_16 <= 1'b0;
            shift_select <= SHIFT_48;
            operand_a_limb <= 16'd0;
            shift_partial <= 15'd0;
            response_limb <= 16'd0;
            response_limb_index <= 2'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid) begin
                        load_index <= 2'd0;
                        magnitude_carry <= 1'b1;
                        shift_partial <= 15'd0;
                        state <= ST_LOAD_A;
                    end
                end

                ST_LOAD_A: begin
                    if (req_valid) begin
                        if (load_negative)
                            magnitude_carry <= magnitude_sum[16];
                        if (load_index == 2'd3) begin
                            load_index <= 2'd0;
                            magnitude_carry <= 1'b1;
                            state <= ST_LOAD_B;
                        end else begin
                            load_index <= load_index + 2'd1;
                        end
                    end
                end

                ST_LOAD_B: begin
                    if (req_valid) begin
                        if (load_negative)
                            magnitude_carry <= magnitude_sum[16];
                        if (load_index == 2'd3) begin
                            negative <= req_a[63] ^
                                (req_b_is_16 ? req_b[15] : req_b[63]);
                            b_is_16 <= req_b_is_16;
                            shift_select <= req_shift;
                            output_index <= 3'd0;
                            convolution_carry <= 19'd0;
                            sign_carry <= 1'b1;
                            state <= ST_CONV_INIT;
                        end else begin
                            load_index <= load_index + 2'd1;
                        end
                    end
                end

                ST_CONV_INIT: begin
                    convolution_sum <= {16'd0, convolution_carry};
                    pair_i <= 2'd0;
                    state <= ST_PAIR_CHECK;
                end

                ST_PAIR_CHECK: begin
                    if (pair_in_range) begin
                        state <= ST_A_READ_REQ;
                    end else if (pair_i == 2'd3) begin
                        state <= ST_COMMIT_LIMB;
                    end else begin
                        pair_i <= pair_i + 2'd1;
                    end
                end

                ST_A_READ_REQ: state <= ST_B_READ_REQ;

                ST_B_READ_REQ: begin
                    operand_a_limb <= memory_read_data;
                    state <= ST_LIMB_REQ;
                end

                ST_LIMB_REQ: begin
                    if (limb_req_valid && limb_req_ready)
                        state <= ST_LIMB_RSP;
                end

                ST_LIMB_RSP: begin
                    if (limb_rsp_valid && limb_rsp_ready) begin
                        convolution_sum <= convolution_sum +
                                           {3'd0, limb_product};
                        if (pair_i == 2'd3)
                            state <= ST_COMMIT_LIMB;
                        else begin
                            pair_i <= pair_i + 2'd1;
                            state <= ST_PAIR_CHECK;
                        end
                    end
                end

                ST_COMMIT_LIMB: begin
                    convolution_carry <= convolution_sum[34:16];
                    if (negative)
                        sign_carry <= sign_sum[16];

                    case (shift_select)
                        SHIFT_12: begin
                            if (output_index == 3'd0) begin
                                shift_partial[3:0] <=
                                    committed_limb[15:12];
                                output_index <= 3'd1;
                                state <= ST_CONV_INIT;
                            end else begin
                                response_limb <= {
                                    committed_limb[11:0],
                                    shift_partial[3:0]
                                };
                                response_limb_index <=
                                    output_index[1:0] - 2'd1;
                                shift_partial[3:0] <=
                                    committed_limb[15:12];
                                state <= ST_EMIT;
                            end
                        end
                        SHIFT_49: begin
                            if (output_index < 3'd3) begin
                                output_index <= output_index + 3'd1;
                                state <= ST_CONV_INIT;
                            end else if (output_index == 3'd3) begin
                                shift_partial <= committed_limb[15:1];
                                output_index <= 3'd4;
                                state <= ST_CONV_INIT;
                            end else begin
                                response_limb <= {
                                    committed_limb[0], shift_partial
                                };
                                response_limb_index <=
                                    output_index[1:0];
                                shift_partial <= committed_limb[15:1];
                                state <= ST_EMIT;
                            end
                        end
                        default: begin
                            if (output_index < 3'd3) begin
                                output_index <= output_index + 3'd1;
                                state <= ST_CONV_INIT;
                            end else begin
                                response_limb <= committed_limb;
                                response_limb_index <=
                                    output_index[1:0] - 2'd3;
                                state <= ST_EMIT;
                            end
                        end
                    endcase
                end

                ST_EMIT: begin
                    if (rsp_valid && rsp_ready) begin
                        if (rsp_last) begin
                            state <= ST_IDLE;
                        end else begin
                            output_index <= output_index + 3'd1;
                            state <= ST_CONV_INIT;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
