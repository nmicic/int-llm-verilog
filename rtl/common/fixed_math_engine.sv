// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Inference-only Q16.48 arithmetic sequencer. Wide intermediate values live
// in a synchronous EBR file so every arithmetic phase shares one read path
// and one write path instead of synthesizing independent 64-bit mux trees.
module fixed_math_engine (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [2:0]  req_op,
    input  wire [63:0] req_a,
    input  wire [63:0] req_b,
    output logic       rsp_valid,
    input  wire        rsp_ready,
    output logic [63:0] rsp_result
);

    localparam logic [2:0] OP_PACKED_MUL = 3'd0;
    localparam logic [2:0] OP_FP_MUL     = 3'd1;
    localparam logic [2:0] OP_DIV1       = 3'd2;
    localparam logic [2:0] OP_SAFE_EXP   = 3'd3;
    localparam logic [2:0] OP_INV_SQRT   = 3'd4;
    localparam logic [2:0] OP_DIV32      = 3'd5;

    localparam logic [1:0] SHIFT_12 = 2'd0;
    localparam logic [1:0] SHIFT_48 = 2'd1;
    localparam logic [1:0] SHIFT_49 = 2'd2;

    localparam logic [63:0] FP_ONE = 64'h0001_0000_0000_0000;
    localparam logic [63:0] FP_HALF = 64'h0000_8000_0000_0000;
    localparam logic [63:0] FP_THREE = 64'h0003_0000_0000_0000;
    localparam logic signed [63:0] FP_TEN = 64'sh000a_0000_0000_0000;
    localparam logic [63:0] INT64_MAX_VALUE = 64'h7fff_ffff_ffff_ffff;

    localparam logic [7:0] WORK0 = 8'd0;
    localparam logic [7:0] WORK1 = 8'd1;
    localparam logic [7:0] WORK2 = 8'd2;
    localparam logic [7:0] WORK3 = 8'd3;

    localparam logic [2:0] MUL_DIRECT = 3'd0;
    localparam logic [2:0] MUL_EXP = 3'd1;
    localparam logic [2:0] MUL_ISQ_Y2 = 3'd2;
    localparam logic [2:0] MUL_ISQ_XY2 = 3'd3;
    localparam logic [2:0] MUL_ISQ_YF = 3'd4;
    localparam logic [2:0] MUL_ISQ_NORMALIZE = 3'd5;

    typedef enum logic [4:0] {
        ST_IDLE,
        ST_INPUT_STORE_A,
        ST_INPUT_STORE_B,
        ST_INPUT_TRANSFORM_READ,
        ST_INPUT_TRANSFORM_WRITE,
        ST_MUL_A_READ,
        ST_MUL_A_CAPTURE,
        ST_MUL_REQ,
        ST_MUL_RSP,
        ST_DIV_READ,
        ST_DIV_REQ,
        ST_DIV_RSP,
        ST_ISQ_NORMALIZE_READ,
        ST_ISQ_NORMALIZE,
        ST_ISQ_SCALE_READ,
        ST_ISQ_SCALE,
        ST_RESULT_READ,
        ST_RESULT
    } state_t;

    state_t state;
    logic [2:0] operation_latched;
    logic [2:0] mul_context;
    logic [63:0] operand_latch;
    logic [1:0] store_limb_index;
    logic serial_carry;
    logic direct_b_is_16;
    logic [1:0] direct_shift;
    logic exp_negative;
    logic [3:0] iteration;
    logic signed [6:0] isq_k;
    logic [5:0] isq_steps;

    logic work_read_enable;
    logic [7:0] work_read_address;
    logic [63:0] work_read_data;
    logic work_write_enable;
    logic [7:0] work_write_address;
    logic [3:0] work_write_mask;
    logic [63:0] work_write_data;

    logic mul_req_valid;
    logic mul_req_ready;
    logic [63:0] mul_req_a;
    logic [63:0] mul_req_b;
    logic mul_req_b_is_16;
    logic [1:0] mul_req_shift;
    logic mul_rsp_valid;
    logic mul_rsp_ready;
    logic [15:0] mul_rsp_limb;
    logic [1:0] mul_rsp_limb_index;
    logic mul_rsp_last;

    logic div_req_valid;
    logic div_req_ready;
    logic [63:0] div_req_denominator;
    logic div_rsp_valid;
    logic div_rsp_ready;
    logic [15:0] div_rsp_limb;
    logic [1:0] div_rsp_limb_index;
    logic div_rsp_last;

    logic [15:0] serial_write_limb;
    logic [15:0] selected_work_limb;
    logic [15:0] selected_input_limb;
    logic [15:0] selected_input_b_limb;
    logic [15:0] selected_fp_ten_limb;
    logic [15:0] selected_transform_limb;
    logic [15:0] selected_shift_right1_limb;
    logic [15:0] selected_shift_right2_limb;
    logic [15:0] selected_shift_left1_limb;
    logic [15:0] selected_shift_left2_limb;
    logic [15:0] selected_constant_limb;
    logic [16:0] serial_magnitude_sum;
    logic [16:0] serial_adjust_sum;
    logic [16:0] serial_subtract_sum;

    function automatic logic [15:0] select_limb(
        input logic [63:0] value,
        input logic [1:0] index
    );
        begin
            case (index)
                2'd0: select_limb = value[15:0];
                2'd1: select_limb = value[31:16];
                2'd2: select_limb = value[47:32];
                default: select_limb = value[63:48];
            endcase
        end
    endfunction

    // These comparisons deliberately use the fixed-point word structure
    // instead of general 64-bit comparators.  The constants have zero low
    // fractional fields (or are powers of two), so the reduced predicates
    // are bit-for-bit equivalent over every 64-bit input.
    wire req_a_gt_ten = (!req_a[63]) &&
        (($signed(req_a[63:48]) > 16'sd10) ||
         ((req_a[63:48] == 16'd10) && (req_a[47:0] != 48'd0)));
    wire req_a_lt_neg_ten = req_a[63] &&
        ($signed(req_a[63:48]) < -16'sd10);
    wire req_a_positive = !req_a[63] && (req_a != 64'd0);
    wire work_nonpositive = work_read_data[63] ||
        (work_read_data[62:0] == 63'd0);
    wire work_ge_four = work_read_data[63:48] >= 16'd4;
    wire work_lt_one = work_read_data[63:48] == 16'd0;
    wire work_above_half_max = work_read_data[63:62] != 2'b00;

    function automatic logic [5:0] signed_magnitude_7(
        input logic signed [6:0] value
    );
        begin
            signed_magnitude_7 = value[6]
                ? (~value[5:0] + 6'd1) : value[5:0];
        end
    endfunction

    wide_register_file work_file (
        .clk(clk),
        .read_enable(work_read_enable),
        .read_address(work_read_address),
        .read_data(work_read_data),
        .write_enable(work_write_enable),
        .write_address(work_write_address),
        .write_mask(work_write_mask),
        .write_data(work_write_data)
    );

    wide_mul_serial multiplier (
        .clk(clk), .rst_n(rst_n),
        .req_valid(mul_req_valid), .req_ready(mul_req_ready),
        .req_a(mul_req_a), .req_b(mul_req_b),
        .req_b_is_16(mul_req_b_is_16), .req_shift(mul_req_shift),
        .rsp_valid(mul_rsp_valid), .rsp_ready(mul_rsp_ready),
        .rsp_limb(mul_rsp_limb),
        .rsp_limb_index(mul_rsp_limb_index),
        .rsp_last(mul_rsp_last)
    );

    reciprocal_divider divider (
        .clk(clk), .rst_n(rst_n),
        .req_valid(div_req_valid), .req_ready(div_req_ready),
        .req_denominator(div_req_denominator),
        .rsp_valid(div_rsp_valid), .rsp_ready(div_rsp_ready),
        .rsp_limb(div_rsp_limb),
        .rsp_limb_index(div_rsp_limb_index),
        .rsp_last(div_rsp_last)
    );

    always_comb begin
        req_ready = ((state == ST_INPUT_STORE_A) &&
                     (store_limb_index == 2'd3) &&
                     (operation_latched != OP_PACKED_MUL) &&
                     (operation_latched != OP_FP_MUL)) ||
                    ((state == ST_INPUT_STORE_B) &&
                     (store_limb_index == 2'd3));
        rsp_valid = (state == ST_RESULT);
        rsp_result = work_read_data;

        selected_input_limb = select_limb(req_a, store_limb_index);
        selected_input_b_limb = select_limb(req_b, store_limb_index);
        selected_fp_ten_limb = select_limb(
            $unsigned(FP_TEN), store_limb_index);
        selected_work_limb = select_limb(work_read_data, store_limb_index);
        selected_shift_right1_limb = select_limb(
            work_read_data >> 1, store_limb_index);
        selected_shift_right2_limb = select_limb(
            work_read_data >> 2, store_limb_index);
        selected_shift_left1_limb = select_limb(
            work_read_data << 1, store_limb_index);
        selected_shift_left2_limb = select_limb(
            work_read_data << 2, store_limb_index);
        selected_constant_limb = select_limb(
            work_read_data[49] ? FP_HALF : FP_ONE, store_limb_index);
        serial_magnitude_sum = {1'b0, ~selected_input_limb} +
            {{16{1'b0}}, serial_carry};
        serial_adjust_sum = {1'b0, selected_input_limb} +
            ((store_limb_index == 2'd0) ? 17'd31 : 17'd0) +
            {{16{1'b0}}, serial_carry};
        serial_subtract_sum =
            {1'b0, select_limb(FP_THREE, store_limb_index)} +
            {1'b0, ~selected_work_limb} +
            {{16{1'b0}}, serial_carry};
        if (operation_latched == OP_SAFE_EXP) begin
            selected_transform_limb = select_limb(
                work_read_data >> 14, store_limb_index);
            if (store_limb_index == 2'd3)
                selected_transform_limb = selected_transform_limb + 16'd1;
        end else begin
            selected_transform_limb = select_limb(
                $signed(work_read_data) >>> 5, store_limb_index);
        end

        serial_write_limb = 16'd0;
        case (state)
            ST_INPUT_STORE_A: begin
                case (operation_latched)
                    OP_SAFE_EXP: begin
                        if (req_a_lt_neg_ten)
                            serial_write_limb = 16'd0;
                        else if (req_a[63])
                            serial_write_limb = serial_magnitude_sum[15:0];
                        else if (req_a_gt_ten)
                            serial_write_limb = selected_fp_ten_limb;
                        else
                            serial_write_limb = selected_input_limb;
                    end
                    OP_INV_SQRT: serial_write_limb = req_a_positive
                        ? selected_input_limb : 16'd0;
                    OP_DIV32: serial_write_limb = req_a[63]
                        ? serial_adjust_sum[15:0] : selected_input_limb;
                    default: serial_write_limb = selected_input_limb;
                endcase
            end
            ST_INPUT_STORE_B:
                serial_write_limb = selected_input_b_limb;
            ST_INPUT_TRANSFORM_WRITE:
                serial_write_limb = selected_transform_limb;
            ST_MUL_RSP: serial_write_limb = mul_rsp_limb;
            ST_DIV_RSP: serial_write_limb = div_rsp_limb;
            ST_ISQ_NORMALIZE: begin
                if (mul_context == MUL_ISQ_XY2)
                    serial_write_limb = serial_subtract_sum[15:0];
                else if (mul_context == MUL_ISQ_YF)
                    serial_write_limb = (store_limb_index == 2'd0)
                        ? 16'd1 : 16'd0;
                else if (work_ge_four)
                    serial_write_limb = selected_shift_right2_limb;
                else if (work_lt_one)
                    serial_write_limb = selected_shift_left2_limb;
                else
                    serial_write_limb = selected_constant_limb;
            end
            ST_ISQ_SCALE: begin
                if (isq_steps == 6'd0)
                    serial_write_limb = selected_work_limb;
                else if (!isq_k[6])
                    serial_write_limb = selected_shift_right1_limb;
                else if (work_above_half_max)
                    serial_write_limb = select_limb(
                        INT64_MAX_VALUE, store_limb_index);
                else
                    serial_write_limb = selected_shift_left1_limb;
            end
            default: begin end
        endcase

        work_read_enable = 1'b0;
        work_read_address = WORK0;
        case (state)
            ST_MUL_A_READ: begin
                work_read_enable = 1'b1;
                case (mul_context)
                    MUL_ISQ_Y2, MUL_ISQ_YF:
                        work_read_address = WORK1;
                    default: work_read_address = WORK0;
                endcase
            end
            ST_MUL_A_CAPTURE: begin
                work_read_enable = 1'b1;
                case (mul_context)
                    MUL_DIRECT: work_read_address = WORK1;
                    MUL_EXP: work_read_address = WORK0;
                    MUL_ISQ_Y2: work_read_address = WORK1;
                    MUL_ISQ_XY2: work_read_address = WORK2;
                    default: work_read_address = WORK3;
                endcase
            end
            ST_INPUT_TRANSFORM_READ, ST_DIV_READ, ST_RESULT_READ: begin
                work_read_enable = 1'b1;
                work_read_address = WORK0;
            end
            ST_ISQ_NORMALIZE_READ: begin
                work_read_enable = 1'b1;
                case (mul_context)
                    MUL_ISQ_XY2: work_read_address = WORK3;
                    MUL_ISQ_YF: work_read_address = WORK1;
                    default: work_read_address = WORK0;
                endcase
            end
            ST_ISQ_SCALE_READ: begin
                work_read_enable = 1'b1;
                work_read_address = WORK1;
            end
            default: begin end
        endcase

        mul_req_valid = (state == ST_MUL_REQ);
        mul_req_a = operand_latch;
        mul_req_b = work_read_data;
        mul_req_b_is_16 = (mul_context == MUL_DIRECT)
            ? direct_b_is_16 : 1'b0;
        if (mul_context == MUL_DIRECT)
            mul_req_shift = direct_shift;
        else if (mul_context == MUL_ISQ_YF)
            mul_req_shift = SHIFT_49;
        else
            mul_req_shift = SHIFT_48;
        mul_rsp_ready = (state == ST_MUL_RSP);

        div_req_valid = (state == ST_DIV_REQ);
        div_req_denominator = work_read_data;
        div_rsp_ready = (state == ST_DIV_RSP);

        work_write_enable = 1'b0;
        work_write_address = WORK0;
        work_write_mask = 4'b0001 << store_limb_index;
        work_write_data = {4{serial_write_limb}};
        if ((state == ST_INPUT_STORE_A) && req_valid) begin
            work_write_enable = 1'b1;
        end else if ((state == ST_INPUT_STORE_B) && req_valid) begin
            work_write_enable = 1'b1;
            work_write_address = WORK1;
        end else if (state == ST_INPUT_TRANSFORM_WRITE) begin
            work_write_enable = 1'b1;
        end else if ((state == ST_MUL_RSP) &&
                     mul_rsp_valid && mul_rsp_ready) begin
            work_write_enable = 1'b1;
            work_write_mask = 4'b0001 << mul_rsp_limb_index;
            case (mul_context)
                MUL_ISQ_Y2: work_write_address = WORK2;
                MUL_ISQ_XY2: work_write_address = WORK3;
                MUL_ISQ_YF: work_write_address = WORK1;
                default: work_write_address = WORK0;
            endcase
        end else if ((state == ST_DIV_RSP) &&
                     div_rsp_valid && div_rsp_ready) begin
            work_write_enable = 1'b1;
            work_write_address = WORK0;
            work_write_mask = 4'b0001 << div_rsp_limb_index;
        end else if (state == ST_ISQ_NORMALIZE) begin
            if (mul_context == MUL_ISQ_XY2) begin
                work_write_enable = 1'b1;
                work_write_address = WORK3;
            end else if (mul_context == MUL_ISQ_YF) begin
                if (work_nonpositive) begin
                    work_write_enable = 1'b1;
                    work_write_address = WORK1;
                end
            end else if (work_ge_four) begin
                work_write_enable = 1'b1;
                work_write_address = WORK0;
            end else if (work_lt_one) begin
                work_write_enable = 1'b1;
                work_write_address = WORK0;
            end else begin
                work_write_enable = 1'b1;
                work_write_address = WORK1;
            end
        end else if (state == ST_ISQ_SCALE) begin
            if (isq_steps == 6'd0) begin
                work_write_enable = 1'b1;
                work_write_address = WORK0;
            end else if (!isq_k[6]) begin
                work_write_enable = 1'b1;
                work_write_address = WORK1;
            end else if (work_above_half_max) begin
                work_write_enable = 1'b1;
                work_write_address = WORK0;
            end else begin
                work_write_enable = 1'b1;
                work_write_address = WORK1;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            operation_latched <= OP_PACKED_MUL;
            mul_context <= MUL_DIRECT;
            operand_latch <= 64'd0;
            store_limb_index <= 2'd0;
            serial_carry <= 1'b0;
            direct_b_is_16 <= 1'b0;
            direct_shift <= SHIFT_48;
            exp_negative <= 1'b0;
            iteration <= 4'd0;
            isq_k <= 7'sd0;
            isq_steps <= 6'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid) begin
                        operation_latched <= req_op;
                        store_limb_index <= 2'd0;
                        serial_carry <= ((req_op == OP_SAFE_EXP) &&
                                         req_a[63] &&
                                         !req_a_lt_neg_ten);
                        case (req_op)
                            OP_PACKED_MUL: begin
                                direct_b_is_16 <= 1'b1;
                                direct_shift <= SHIFT_12;
                                mul_context <= MUL_DIRECT;
                            end
                            OP_FP_MUL: begin
                                direct_b_is_16 <= 1'b0;
                                direct_shift <= SHIFT_48;
                                mul_context <= MUL_DIRECT;
                            end
                            OP_SAFE_EXP: begin
                                exp_negative <= req_a[63];
                                iteration <= 4'd0;
                                mul_context <= MUL_EXP;
                            end
                            OP_INV_SQRT: begin
                                isq_k <= 7'sd0;
                                iteration <= 4'd0;
                                mul_context <= MUL_ISQ_NORMALIZE;
                            end
                            default: begin end
                        endcase
                        state <= ST_INPUT_STORE_A;
                    end
                end

                ST_INPUT_STORE_A: begin
                    if (req_valid) begin
                        if ((operation_latched == OP_SAFE_EXP) &&
                            req_a[63] && !req_a_lt_neg_ten)
                            serial_carry <= serial_magnitude_sum[16];
                        else if ((operation_latched == OP_DIV32) && req_a[63])
                            serial_carry <= serial_adjust_sum[16];
                        if (store_limb_index == 2'd3) begin
                            store_limb_index <= 2'd0;
                            case (operation_latched)
                                OP_PACKED_MUL, OP_FP_MUL:
                                    state <= ST_INPUT_STORE_B;
                                OP_DIV1: state <= ST_DIV_READ;
                                OP_SAFE_EXP: begin
                                    if (req_a_lt_neg_ten)
                                        state <= ST_RESULT_READ;
                                    else
                                        state <= ST_INPUT_TRANSFORM_READ;
                                end
                                OP_INV_SQRT: begin
                                    if (!req_a_positive)
                                        state <= ST_RESULT_READ;
                                    else
                                        state <= ST_ISQ_NORMALIZE_READ;
                                end
                                OP_DIV32: state <= ST_INPUT_TRANSFORM_READ;
                                default: state <= ST_RESULT_READ;
                            endcase
                        end else begin
                            store_limb_index <= store_limb_index + 2'd1;
                        end
                    end
                end

                ST_INPUT_STORE_B: begin
                    if (req_valid) begin
                        if (store_limb_index == 2'd3) begin
                            store_limb_index <= 2'd0;
                            state <= ST_MUL_A_READ;
                        end else begin
                            store_limb_index <= store_limb_index + 2'd1;
                        end
                    end
                end

                ST_INPUT_TRANSFORM_READ: begin
                    store_limb_index <= 2'd0;
                    state <= ST_INPUT_TRANSFORM_WRITE;
                end

                ST_INPUT_TRANSFORM_WRITE: begin
                    if (store_limb_index == 2'd3) begin
                        store_limb_index <= 2'd0;
                        if (operation_latched == OP_SAFE_EXP)
                            state <= ST_MUL_A_READ;
                        else
                            state <= ST_RESULT_READ;
                    end else begin
                        store_limb_index <= store_limb_index + 2'd1;
                    end
                end

                ST_MUL_A_READ: state <= ST_MUL_A_CAPTURE;
                ST_MUL_A_CAPTURE: begin
                    operand_latch <= work_read_data;
                    state <= ST_MUL_REQ;
                end
                ST_MUL_REQ: begin
                    if (mul_req_valid && mul_req_ready)
                        state <= ST_MUL_RSP;
                end
                ST_MUL_RSP: begin
                    if (mul_rsp_valid && mul_rsp_ready) begin
                        if (mul_rsp_last) begin
                            case (mul_context)
                                MUL_DIRECT: begin
                                    state <= ST_RESULT_READ;
                                end
                                MUL_EXP: begin
                                    if (iteration == 4'd13) begin
                                        if (exp_negative)
                                            state <= ST_DIV_READ;
                                        else begin
                                            state <= ST_RESULT_READ;
                                        end
                                    end else begin
                                        iteration <= iteration + 4'd1;
                                        state <= ST_MUL_A_READ;
                                    end
                                end
                                MUL_ISQ_Y2: begin
                                    mul_context <= MUL_ISQ_XY2;
                                    state <= ST_MUL_A_READ;
                                end
                                MUL_ISQ_XY2, MUL_ISQ_YF: begin
                                    state <= ST_ISQ_NORMALIZE_READ;
                                end
                                default: state <= ST_RESULT_READ;
                            endcase
                        end
                    end
                end

                ST_DIV_READ: state <= ST_DIV_REQ;
                ST_DIV_REQ: begin
                    if (div_req_valid && div_req_ready)
                        state <= ST_DIV_RSP;
                end
                ST_DIV_RSP: begin
                    if (div_rsp_valid && div_rsp_ready) begin
                        if (div_rsp_last)
                            state <= ST_RESULT_READ;
                    end
                end

                ST_ISQ_NORMALIZE_READ: begin
                    store_limb_index <= 2'd0;
                    serial_carry <= (mul_context == MUL_ISQ_XY2);
                    state <= ST_ISQ_NORMALIZE;
                end
                ST_ISQ_NORMALIZE: begin
                    if (mul_context == MUL_ISQ_XY2) begin
                        serial_carry <= serial_subtract_sum[16];
                        if (store_limb_index == 2'd3) begin
                            store_limb_index <= 2'd0;
                            mul_context <= MUL_ISQ_YF;
                            state <= ST_MUL_A_READ;
                        end else begin
                            store_limb_index <= store_limb_index + 2'd1;
                        end
                    end else if (mul_context == MUL_ISQ_YF) begin
                        if (work_nonpositive) begin
                            if (store_limb_index == 2'd3) begin
                                store_limb_index <= 2'd0;
                                isq_steps <= signed_magnitude_7(isq_k);
                                state <= ST_ISQ_SCALE_READ;
                            end else begin
                                store_limb_index <= store_limb_index + 2'd1;
                            end
                        end else if (iteration == 4'd7) begin
                            isq_steps <= signed_magnitude_7(isq_k);
                            state <= ST_ISQ_SCALE_READ;
                        end else begin
                            iteration <= iteration + 4'd1;
                            mul_context <= MUL_ISQ_Y2;
                            state <= ST_MUL_A_READ;
                        end
                    end else if (work_ge_four) begin
                        if (store_limb_index == 2'd3) begin
                            store_limb_index <= 2'd0;
                            isq_k <= isq_k + 7'sd1;
                            state <= ST_ISQ_NORMALIZE_READ;
                        end else begin
                            store_limb_index <= store_limb_index + 2'd1;
                        end
                    end else if (work_lt_one) begin
                        if (store_limb_index == 2'd3) begin
                            store_limb_index <= 2'd0;
                            isq_k <= isq_k - 7'sd1;
                            state <= ST_ISQ_NORMALIZE_READ;
                        end else begin
                            store_limb_index <= store_limb_index + 2'd1;
                        end
                    end else begin
                        if (store_limb_index == 2'd3) begin
                            store_limb_index <= 2'd0;
                            mul_context <= MUL_ISQ_Y2;
                            state <= ST_MUL_A_READ;
                        end else begin
                            store_limb_index <= store_limb_index + 2'd1;
                        end
                    end
                end

                ST_ISQ_SCALE_READ: begin
                    store_limb_index <= 2'd0;
                    state <= ST_ISQ_SCALE;
                end
                ST_ISQ_SCALE: begin
                    if (store_limb_index == 2'd3) begin
                        store_limb_index <= 2'd0;
                        if (isq_steps == 6'd0) begin
                            state <= ST_RESULT_READ;
                        end else if (!isq_k[6]) begin
                            isq_steps <= isq_steps - 6'd1;
                            state <= ST_ISQ_SCALE_READ;
                        end else if (work_above_half_max) begin
                            state <= ST_RESULT_READ;
                        end else begin
                            isq_steps <= isq_steps - 6'd1;
                            state <= ST_ISQ_SCALE_READ;
                        end
                    end else begin
                        store_limb_index <= store_limb_index + 2'd1;
                    end
                end

                ST_RESULT_READ: state <= ST_RESULT;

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
