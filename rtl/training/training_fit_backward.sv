// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Config-C backward scheduler. The derivative pass overwrites forward values
// only after their final read. Completed gradients are accumulated in the
// oracle's per-parameter contribution order, observed as full Q16.48 words,
// and then retained as signed 8-bit config-C codes.
module training_fit_backward (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,
    input  wire [3:0]   token_count,
    input  wire [71:0]  tokens_flat,
    input  wire         params_narrow,
    input  wire [63:0]  attn_scale,

    output logic        state_read_enable,
    output logic        state_write_enable,
    output logic [16:0] state_address,
    output logic [15:0] state_write_data,
    input  wire [15:0]  state_read_data,

    output logic        scratch_read_enable,
    output logic        scratch_write_enable,
    output logic [12:0] scratch_address,
    output logic [63:0] scratch_write_data,
    input  wire [63:0]  scratch_read_data,

    output logic        math_req_valid,
    input  wire         math_req_ready,
    output logic [2:0]  math_req_op,
    output logic [63:0] math_req_a,
    output logic [63:0] math_req_b,
    input  wire         math_rsp_valid,
    input  wire [63:0]  math_rsp_result,

    output logic        alu_req_valid,
    input  wire         alu_req_ready,
    output logic [63:0] alu_req_a,
    output logic [63:0] alu_req_b,
    output logic        alu_req_subtract,
    input  wire         alu_rsp_valid,
    input  wire [15:0]  alu_rsp_limb,
    input  wire [1:0]   alu_rsp_limb_index,
    input  wire         alu_rsp_last,

    output logic        div_req_valid,
    input  wire         div_req_ready,
    output logic [63:0] div_req_numerator,
    output logic [63:0] div_req_denominator,
    input  wire         div_rsp_valid,
    output logic        div_rsp_ready,
    input  wire [63:0]  div_rsp_result,

    output logic        fnv_req_valid,
    input  wire         fnv_req_ready,
    output logic [63:0] fnv_req_hash,
    output logic [7:0]  fnv_req_byte,
    input  wire         fnv_rsp_valid,
    output logic        fnv_rsp_ready,
    input  wire [15:0]  fnv_rsp_limb,
    input  wire [1:0]   fnv_rsp_limb_index,
    input  wire         fnv_rsp_last,

    output logic        done,
    output logic        error,
    output logic [63:0] gradients_hash,
    output logic [63:0] backward_hash,
    output logic [63:0] gradient_stores_shadow,
    output logic [63:0] gradient_saturations_shadow,
    output logic [63:0] gradient_underflows_shadow
);
    localparam logic [16:0] STATE_PARAMS_BASE = 17'd64224;
    localparam logic [63:0] FP_ONE = 64'h0001_0000_0000_0000;
    localparam logic [63:0] FP_32 = 64'h0020_0000_0000_0000;
    localparam logic [63:0] FNV_OFFSET_LOCAL =
        64'hcbf2_9ce4_8422_2325;

    localparam logic [13:0] P_WTE = 14'd0;
    localparam logic [13:0] P_WPE = 14'd864;
    localparam logic [13:0] P_LM = 14'd1120;
    localparam logic [13:0] P_WQ = 14'd1984;
    localparam logic [13:0] P_WK = 14'd3008;
    localparam logic [13:0] P_WV = 14'd4032;
    localparam logic [13:0] P_WO = 14'd5056;
    localparam logic [13:0] P_FC1 = 14'd6080;
    localparam logic [13:0] P_FC2 = 14'd10176;
    localparam logic [13:0] PARAM_LAST = 14'd14271;

    localparam logic [12:0] MEM_EMB = 13'd0;
    localparam logic [12:0] MEM_RMS_INIT = 13'd256;
    localparam logic [12:0] MEM_RMS_MS_INIT = 13'd264;
    localparam logic [12:0] MEM_X_IN = 13'd272;
    localparam logic [12:0] MEM_RMS_ATTN = 13'd528;
    localparam logic [12:0] MEM_RMS_MS_ATTN = 13'd536;
    localparam logic [12:0] MEM_XN_ATTN = 13'd544;
    localparam logic [12:0] MEM_Q = 13'd800;
    localparam logic [12:0] MEM_K = 13'd1056;
    localparam logic [12:0] MEM_V = 13'd1312;
    localparam logic [12:0] MEM_ATTN_W = 13'd1568;
    localparam logic [12:0] MEM_ATTN_OUT = 13'd1712;
    localparam logic [12:0] MEM_X_MID = 13'd1968;
    localparam logic [12:0] MEM_RMS_MLP = 13'd2224;
    localparam logic [12:0] MEM_RMS_MS_MLP = 13'd2232;
    localparam logic [12:0] MEM_XN_MLP = 13'd2240;
    localparam logic [12:0] MEM_MLP_PRE = 13'd2496;
    localparam logic [12:0] MEM_MLP_POST = 13'd3520;
    localparam logic [12:0] MEM_X_OUT = 13'd4544;
    localparam logic [12:0] MEM_PROBS = 13'd4800;
    localparam logic [12:0] MEM_BWD_DK = 13'd5016;
    localparam logic [12:0] MEM_BWD_DV = 13'd5272;
    localparam logic [12:0] MEM_BWD_DQ = 13'd5528;
    localparam logic [12:0] MEM_BWD_D_RES = 13'd5784;
    localparam logic [12:0] MEM_WORK_A = 13'd6040;
    localparam logic [12:0] MEM_WORK_B = 13'd6072;
    localparam logic [12:0] MEM_WORK_ATTN = 13'd6104;

    // Initial wide parameters occupy state bytes 0..114175. Packed gradient
    // codes use the cleared state tail until the first Adam conversion.
    localparam logic [16:0] GRADIENT_TEMP_WORD_BASE = 17'd57088;

    typedef enum logic [7:0] {
        ST_IDLE,
        ST_PARAM_READ_REQUEST, ST_PARAM_READ_CAPTURE,
        ST_STATE_WRITE,
        ST_SCRATCH_READ_REQUEST, ST_SCRATCH_READ_CAPTURE,
        ST_SCRATCH_WRITE,
        ST_MATH_REQUEST, ST_MATH_RESPONSE,
        ST_ALU_REQUEST, ST_ALU_RESPONSE,
        ST_DIV_REQUEST, ST_DIV_RESPONSE,
        ST_HASH_REQUEST, ST_HASH_RESPONSE,

        ST_INVERSE_DONE,
        ST_CLEAR_DERIVATIVE, ST_CLEAR_DERIVATIVE_DONE,

        ST_REV_DLOGIT_BEGIN, ST_REV_DLOGIT_READ_DONE,
        ST_REV_DLOGIT_SUB_DONE, ST_REV_DLOGIT_MUL_DONE,
        ST_REV_DLOGIT_WRITE_DONE,
        ST_REV_DX_BEGIN, ST_REV_DX_DLOGIT_DONE,
        ST_REV_DX_PARAM_DONE, ST_REV_DX_MUL_DONE,
        ST_REV_DX_ACCUM_DONE, ST_REV_DX_WRITE_DONE,
        ST_REV_DPRE_BEGIN, ST_REV_DPRE_DX_DONE,
        ST_REV_DPRE_PARAM_DONE, ST_REV_DPRE_MUL_DONE,
        ST_REV_DPRE_ACCUM_DONE, ST_REV_DPRE_GATE_DONE,
        ST_REV_DPRE_WRITE_DONE,
        ST_REV_DXN_BEGIN, ST_REV_DXN_DPRE_DONE,
        ST_REV_DXN_PARAM_DONE, ST_REV_DXN_MUL_DONE,
        ST_REV_DXN_ACCUM_DONE, ST_REV_DXN_WRITE_DONE,

        ST_REV_MLP_DOT_BEGIN, ST_REV_MLP_DOT_LEFT_DONE,
        ST_REV_MLP_DOT_RIGHT_DONE, ST_REV_MLP_DOT_MUL_DONE,
        ST_REV_MLP_DOT_ACCUM_DONE, ST_REV_MLP_MS_DONE,
        ST_REV_MLP_NMS_DONE, ST_REV_MLP_INV_DONE,
        ST_REV_MLP_SCALE_DONE, ST_REV_MLP_TERM_X_DONE,
        ST_REV_MLP_TERM_INNER_DONE, ST_REV_MLP_TERM_DONE,
        ST_REV_MLP_DX_DONE, ST_REV_MLP_SCALED_DONE,
        ST_REV_MLP_SUB_DONE, ST_REV_MLP_DOUT_DONE,
        ST_REV_MLP_DMID_DONE, ST_REV_MLP_SAVE_DX_DONE,
        ST_REV_MLP_SAVE_RES_DONE,

        ST_REV_WO_BEGIN, ST_REV_WO_LEFT_DONE,
        ST_REV_WO_PARAM_DONE, ST_REV_WO_MUL_DONE,
        ST_REV_WO_ACCUM_DONE, ST_REV_WO_WRITE_DONE,
        ST_REV_DQ_CLEAR, ST_REV_DQ_CLEAR_DONE,

        ST_ATTN_HEAD_BEGIN, ST_ATTN_A_CLEAR,
        ST_ATTN_A_CLEAR_DONE, ST_ATTN_COMPONENT_BEGIN,
        ST_ATTN_DOUT_DONE, ST_ATTN_V_DONE,
        ST_ATTN_A_MUL_DONE, ST_ATTN_A_OLD_DONE,
        ST_ATTN_A_ADD_DONE, ST_ATTN_A_WRITE_DONE,
        ST_ATTN_W_DV_DONE, ST_ATTN_DV_MUL_DONE,
        ST_ATTN_DV_OLD_DONE, ST_ATTN_DV_ADD_DONE,
        ST_ATTN_DV_WRITE_DONE,
        ST_ATTN_DOT_BEGIN, ST_ATTN_DOT_A_DONE,
        ST_ATTN_DOT_W_DONE, ST_ATTN_DOT_MUL_DONE,
        ST_ATTN_DOT_ADD_DONE,
        ST_ATTN_B_BEGIN, ST_ATTN_B_A_DONE,
        ST_ATTN_B_SUB_DONE, ST_ATTN_B_W_DONE,
        ST_ATTN_B_MUL_DONE, ST_ATTN_B_WRITE_DONE,
        ST_ATTN_QK_SOURCE_BEGIN, ST_ATTN_B_VALUE_DONE,
        ST_ATTN_K_DONE, ST_ATTN_DQ_MUL1_DONE,
        ST_ATTN_DQ_MUL2_DONE, ST_ATTN_DQ_OLD_DONE,
        ST_ATTN_DQ_ADD_DONE, ST_ATTN_DQ_WRITE_DONE,
        ST_ATTN_Q_DONE, ST_ATTN_DK_MUL1_DONE,
        ST_ATTN_DK_MUL2_DONE, ST_ATTN_DK_OLD_DONE,
        ST_ATTN_DK_ADD_DONE, ST_ATTN_DK_WRITE_DONE,
        ST_REV_TIME_DONE,

        ST_FWD_PROJ_BEGIN, ST_FWD_PROJ_SEED_DONE,
        ST_FWD_PROJ_LEFT_DONE, ST_FWD_PROJ_PARAM_DONE,
        ST_FWD_PROJ_MUL_DONE, ST_FWD_PROJ_ACCUM_DONE,
        ST_FWD_PROJ_WRITE_DONE,
        ST_FWD_ATTN_DOT_BEGIN, ST_FWD_ATTN_DOT_LEFT_DONE,
        ST_FWD_ATTN_DOT_RIGHT_DONE, ST_FWD_ATTN_DOT_MUL_DONE,
        ST_FWD_ATTN_DOT_ACCUM_DONE, ST_FWD_ATTN_MS_DONE,
        ST_FWD_ATTN_NMS_DONE, ST_FWD_ATTN_INV_DONE,
        ST_FWD_ATTN_SCALE_DONE, ST_FWD_ATTN_TERM_X_DONE,
        ST_FWD_ATTN_TERM_INNER_DONE, ST_FWD_ATTN_TERM_DONE,
        ST_FWD_ATTN_DX_DONE, ST_FWD_ATTN_SCALED_DONE,
        ST_FWD_ATTN_SUB_DONE, ST_FWD_ATTN_RES_DONE,
        ST_FWD_ATTN_ADD_DONE, ST_FWD_ATTN_WRITE_DONE,
        ST_FWD_INIT_DOT_BEGIN, ST_FWD_INIT_DOT_LEFT_DONE,
        ST_FWD_INIT_DOT_RIGHT_DONE, ST_FWD_INIT_DOT_MUL_DONE,
        ST_FWD_INIT_DOT_ACCUM_DONE, ST_FWD_INIT_MS_DONE,
        ST_FWD_INIT_NMS_DONE, ST_FWD_INIT_INV_DONE,
        ST_FWD_INIT_SCALE_DONE, ST_FWD_INIT_TERM_X_DONE,
        ST_FWD_INIT_TERM_INNER_DONE, ST_FWD_INIT_TERM_DONE,
        ST_FWD_INIT_DX_DONE, ST_FWD_INIT_SCALED_DONE,
        ST_FWD_INIT_SUB_DONE, ST_FWD_INIT_WRITE_DONE,
        ST_FWD_TIME_DONE,

        ST_GRADIENT_BEGIN, ST_GRADIENT_PARAM_BEGIN,
        ST_GRADIENT_WTE_READ_DONE, ST_GRADIENT_WTE_ADD_DONE,
        ST_GRADIENT_WPE_READ_DONE, ST_GRADIENT_WPE_ADD_DONE,
        ST_GRADIENT_LEFT_DONE, ST_GRADIENT_RIGHT_DONE,
        ST_GRADIENT_MUL_DONE, ST_GRADIENT_ADD_DONE,
        ST_GRADIENT_HASH_DONE, ST_GRADIENT_CODE_WRITE_DONE,
        ST_GRADIENT_NEXT,
        ST_BACKWARD_HASH_BEGIN, ST_BACKWARD_HASH_READ_DONE,
        ST_BACKWARD_HASH_WORD_DONE,
        ST_DONE
    } state_t;

    state_t state;
    state_t memory_return_state;
    state_t math_return_state;
    state_t alu_return_state;
    state_t div_return_state;
    state_t hash_return_state;

    logic [3:0] run_token_count;
    logic [71:0] run_tokens;
    logic [2:0] time_index;
    logic [7:0] vector_index;
    logic [7:0] row_index;
    logic [2:0] source_index;
    logic [1:0] head_index;
    logic [2:0] component_index;
    logic [1:0] projection_kind;
    logic [12:0] clear_index;

    logic [13:0] parameter_index;
    logic [1:0] parameter_limb_index;
    logic [63:0] parameter_latch;
    logic [63:0] parameter_value;
    logic [16:0] state_address_reg;
    logic [15:0] state_write_data_reg;
    logic [12:0] scratch_address_reg;
    logic [63:0] scratch_write_data_reg;
    logic [63:0] scratch_value;

    logic [2:0] math_op_reg;
    logic [63:0] math_a_reg;
    logic [63:0] math_b_reg;
    logic [63:0] math_result_reg;
    logic [63:0] alu_a_reg;
    logic [63:0] alu_b_reg;
    logic alu_subtract_reg;
    logic [63:0] alu_result_latch;
    logic [63:0] alu_result_reg;
    wire [63:0] alu_completed_value =
        {alu_rsp_limb, alu_result_latch[47:0]};
    logic [63:0] div_numerator_reg;
    logic [63:0] div_denominator_reg;
    logic [63:0] div_result_reg;

    logic [63:0] hash_value;
    logic [63:0] hash_source;
    logic [3:0] hash_bytes_remaining;
    wire [63:0] fnv_completed_hash =
        {fnv_rsp_limb, hash_value[47:0]};

    logic [63:0] inverse_n;
    logic [63:0] accumulator;
    logic [63:0] dot_value;
    logic [63:0] inverse_nms;
    logic [63:0] scale_value;
    logic [63:0] term_value;
    logic [63:0] left_value;
    logic [63:0] right_value;
    logic [63:0] saved_value;
    logic [63:0] attention_value;

    logic [13:0] gradient_parameter;
    logic [2:0] gradient_time;
    logic [63:0] gradient_accumulator;
    logic [7:0] gradient_pair_low;
    logic [1:0] backward_hash_segment;
    logic [8:0] backward_hash_index;

    wire signed [63:0] gradient_code_full =
        training_math_pkg::trs_quantize_code(
        $signed(gradient_accumulator), 2, 8);
    wire signed [63:0] gradient_unclamped =
        training_math_pkg::trs_round_grid(
            $signed(gradient_accumulator), 46) >>> 46;

    function automatic logic [7:0] token_at(
        input logic [71:0] values,
        input logic [3:0] index
    );
        begin
            token_at = values[index * 8 +: 8];
        end
    endfunction

    function automatic logic [12:0] time32_address(
        input logic [12:0] base,
        input logic [2:0] t,
        input logic [7:0] item
    );
        begin
            time32_address = base + ({10'd0, t} << 5) + item;
        end
    endfunction

    function automatic logic [12:0] time128_address(
        input logic [12:0] base,
        input logic [2:0] t,
        input logic [7:0] item
    );
        begin
            time128_address = base + ({10'd0, t} << 7) + item;
        end
    endfunction

    function automatic logic [12:0] probability_address(
        input logic [2:0] t,
        input logic [7:0] item
    );
        logic [12:0] wide_t;
        begin
            wide_t = {10'd0, t};
            probability_address = MEM_PROBS + (wide_t << 5) -
                (wide_t << 2) - wide_t + item;
        end
    endfunction

    function automatic logic [12:0] compact_attention_address(
        input logic [2:0] t,
        input logic [1:0] h,
        input logic [2:0] s
    );
        logic [7:0] triangle;
        logic [3:0] length;
        logic [5:0] head_offset;
        begin
            case (t)
                3'd0: triangle = 8'd0;
                3'd1: triangle = 8'd4;
                3'd2: triangle = 8'd12;
                3'd3: triangle = 8'd24;
                3'd4: triangle = 8'd40;
                3'd5: triangle = 8'd60;
                3'd6: triangle = 8'd84;
                default: triangle = 8'd112;
            endcase
            length = {1'b0, t} + 4'd1;
            case (h)
                2'd0: head_offset = 6'd0;
                2'd1: head_offset = length;
                2'd2: head_offset = length << 1;
                default: head_offset = length + (length << 1);
            endcase
            compact_attention_address = MEM_ATTN_W + triangle +
                head_offset + s;
        end
    endfunction

    function automatic logic [12:0] gradient_left_address_fn(
        input logic [13:0] p,
        input logic [2:0] t
    );
        logic [13:0] delta;
        logic [7:0] row;
        begin
            if (p < P_WQ) begin
                delta = p - P_LM;
                row = delta >> 5;
                gradient_left_address_fn = probability_address(t, row);
            end else if (p < P_WK) begin
                delta = p - P_WQ;
                row = delta >> 5;
                gradient_left_address_fn = time32_address(
                    MEM_BWD_DQ, t, row);
            end else if (p < P_WV) begin
                delta = p - P_WK;
                row = delta >> 5;
                gradient_left_address_fn = time32_address(
                    MEM_BWD_DK, t, row);
            end else if (p < P_WO) begin
                delta = p - P_WV;
                row = delta >> 5;
                gradient_left_address_fn = time32_address(
                    MEM_BWD_DV, t, row);
            end else if (p < P_FC1) begin
                delta = p - P_WO;
                row = delta >> 5;
                gradient_left_address_fn = time32_address(
                    MEM_BWD_D_RES, t, row);
            end else if (p < P_FC2) begin
                delta = p - P_FC1;
                row = delta >> 5;
                gradient_left_address_fn = time128_address(
                    MEM_MLP_PRE, t, row);
            end else begin
                delta = p - P_FC2;
                row = delta >> 7;
                gradient_left_address_fn = time32_address(
                    MEM_X_MID, t, row);
            end
        end
    endfunction

    function automatic logic [12:0] gradient_right_address_fn(
        input logic [13:0] p,
        input logic [2:0] t
    );
        logic [13:0] delta;
        logic [7:0] column;
        begin
            if (p < P_WQ) begin
                delta = p - P_LM;
                column = delta[4:0];
                gradient_right_address_fn = time32_address(
                    MEM_X_OUT, t, column);
            end else if (p < P_WO) begin
                if (p < P_WK)
                    delta = p - P_WQ;
                else if (p < P_WV)
                    delta = p - P_WK;
                else
                    delta = p - P_WV;
                column = delta[4:0];
                gradient_right_address_fn = time32_address(
                    MEM_XN_ATTN, t, column);
            end else if (p < P_FC1) begin
                delta = p - P_WO;
                column = delta[4:0];
                gradient_right_address_fn = time32_address(
                    MEM_ATTN_OUT, t, column);
            end else if (p < P_FC2) begin
                delta = p - P_FC1;
                column = delta[4:0];
                gradient_right_address_fn = time32_address(
                    MEM_XN_MLP, t, column);
            end else begin
                delta = p - P_FC2;
                column = delta[6:0];
                gradient_right_address_fn = time128_address(
                    MEM_MLP_POST, t, column);
            end
        end
    endfunction

    always_comb begin
        state_read_enable = state == ST_PARAM_READ_REQUEST;
        state_write_enable = state == ST_STATE_WRITE;
        state_address = state_write_enable ? state_address_reg
            : (params_narrow
                ? STATE_PARAMS_BASE + {3'd0, parameter_index}
                : {1'b0, parameter_index, parameter_limb_index});
        state_write_data = state_write_data_reg;
        scratch_read_enable = state == ST_SCRATCH_READ_REQUEST;
        scratch_write_enable = state == ST_SCRATCH_WRITE;
        scratch_address = scratch_address_reg;
        scratch_write_data = scratch_write_data_reg;

        math_req_valid = state == ST_MATH_REQUEST;
        math_req_op = math_op_reg;
        math_req_a = math_a_reg;
        math_req_b = math_b_reg;
        alu_req_valid = state == ST_ALU_REQUEST;
        alu_req_a = alu_a_reg;
        alu_req_b = alu_b_reg;
        alu_req_subtract = alu_subtract_reg;
        div_req_valid = state == ST_DIV_REQUEST;
        div_req_numerator = div_numerator_reg;
        div_req_denominator = div_denominator_reg;
        div_rsp_ready = state == ST_DIV_RESPONSE;
        fnv_req_valid = state == ST_HASH_REQUEST;
        fnv_req_hash = hash_value;
        fnv_req_byte = hash_source[7:0];
        fnv_rsp_ready = state == ST_HASH_RESPONSE;
    end

    assign start_ready = state == ST_IDLE;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            memory_return_state <= ST_IDLE;
            math_return_state <= ST_IDLE;
            alu_return_state <= ST_IDLE;
            div_return_state <= ST_IDLE;
            hash_return_state <= ST_IDLE;
            run_token_count <= 4'd0;
            run_tokens <= 72'd0;
            time_index <= 3'd0;
            vector_index <= 8'd0;
            row_index <= 8'd0;
            source_index <= 3'd0;
            head_index <= 2'd0;
            component_index <= 3'd0;
            projection_kind <= 2'd0;
            clear_index <= 13'd0;
            parameter_index <= 14'd0;
            parameter_limb_index <= 2'd0;
            parameter_latch <= 64'd0;
            parameter_value <= 64'd0;
            state_address_reg <= 17'd0;
            state_write_data_reg <= 16'd0;
            scratch_address_reg <= 13'd0;
            scratch_write_data_reg <= 64'd0;
            scratch_value <= 64'd0;
            math_op_reg <= 3'd0;
            math_a_reg <= 64'd0;
            math_b_reg <= 64'd0;
            math_result_reg <= 64'd0;
            alu_a_reg <= 64'd0;
            alu_b_reg <= 64'd0;
            alu_subtract_reg <= 1'b0;
            alu_result_latch <= 64'd0;
            alu_result_reg <= 64'd0;
            div_numerator_reg <= 64'd0;
            div_denominator_reg <= 64'd0;
            div_result_reg <= 64'd0;
            hash_value <= FNV_OFFSET_LOCAL;
            hash_source <= 64'd0;
            hash_bytes_remaining <= 4'd0;
            inverse_n <= 64'd0;
            accumulator <= 64'd0;
            dot_value <= 64'd0;
            inverse_nms <= 64'd0;
            scale_value <= 64'd0;
            term_value <= 64'd0;
            left_value <= 64'd0;
            right_value <= 64'd0;
            saved_value <= 64'd0;
            attention_value <= 64'd0;
            gradient_parameter <= 14'd0;
            gradient_time <= 3'd0;
            gradient_accumulator <= 64'd0;
            gradient_pair_low <= 8'd0;
            backward_hash_segment <= 2'd0;
            backward_hash_index <= 9'd0;
            done <= 1'b0;
            error <= 1'b0;
            gradients_hash <= 64'd0;
            backward_hash <= 64'd0;
            gradient_stores_shadow <= 64'd0;
            gradient_saturations_shadow <= 64'd0;
            gradient_underflows_shadow <= 64'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    done <= 1'b0;
                    if (start_valid && start_ready) begin
                        run_token_count <= token_count;
                        run_tokens <= tokens_flat;
                        error <= token_count == 0;
                        gradients_hash <= 64'd0;
                        backward_hash <= 64'd0;
                        div_numerator_reg <= FP_ONE;
                        div_denominator_reg <= {token_count, 48'd0};
                        div_return_state <= ST_INVERSE_DONE;
                        state <= ST_DIV_REQUEST;
                    end
                end

                ST_PARAM_READ_REQUEST: state <= ST_PARAM_READ_CAPTURE;
                ST_PARAM_READ_CAPTURE: begin
                    if (params_narrow) begin
                        parameter_value <= $unsigned($signed({
                            {48{state_read_data[15]}}, state_read_data
                        }) <<< 36);
                        state <= memory_return_state;
                    end else begin
                        case (parameter_limb_index)
                            2'd0: parameter_latch[15:0] <= state_read_data;
                            2'd1: parameter_latch[31:16] <= state_read_data;
                            2'd2: parameter_latch[47:32] <= state_read_data;
                            default: parameter_latch[63:48] <= state_read_data;
                        endcase
                        if (parameter_limb_index == 2'd3) begin
                            parameter_value <= {state_read_data,
                                                parameter_latch[47:0]};
                            state <= memory_return_state;
                        end else begin
                            parameter_limb_index <=
                                parameter_limb_index + 2'd1;
                            state <= ST_PARAM_READ_REQUEST;
                        end
                    end
                end

                ST_STATE_WRITE: state <= memory_return_state;
                ST_SCRATCH_READ_REQUEST: state <= ST_SCRATCH_READ_CAPTURE;
                ST_SCRATCH_READ_CAPTURE: begin
                    scratch_value <= scratch_read_data;
                    state <= memory_return_state;
                end
                ST_SCRATCH_WRITE: state <= memory_return_state;

                ST_MATH_REQUEST: begin
                    if (math_req_valid && math_req_ready)
                        state <= ST_MATH_RESPONSE;
                end
                ST_MATH_RESPONSE: begin
                    if (math_rsp_valid) begin
                        math_result_reg <= math_rsp_result;
                        state <= math_return_state;
                    end
                end

                ST_ALU_REQUEST: begin
                    if (alu_req_valid && alu_req_ready) begin
                        alu_result_latch <= 64'd0;
                        state <= ST_ALU_RESPONSE;
                    end
                end
                ST_ALU_RESPONSE: begin
                    if (alu_rsp_valid) begin
                        case (alu_rsp_limb_index)
                            2'd0: alu_result_latch[15:0] <= alu_rsp_limb;
                            2'd1: alu_result_latch[31:16] <= alu_rsp_limb;
                            2'd2: alu_result_latch[47:32] <= alu_rsp_limb;
                            default: alu_result_latch[63:48] <= alu_rsp_limb;
                        endcase
                        if (alu_rsp_last) begin
                            alu_result_reg <= alu_completed_value;
                            state <= alu_return_state;
                        end
                    end
                end

                ST_DIV_REQUEST: begin
                    if (div_req_valid && div_req_ready)
                        state <= ST_DIV_RESPONSE;
                end
                ST_DIV_RESPONSE: begin
                    if (div_rsp_valid) begin
                        div_result_reg <= div_rsp_result;
                        state <= div_return_state;
                    end
                end

                ST_HASH_REQUEST: begin
                    if (fnv_req_valid && fnv_req_ready)
                        state <= ST_HASH_RESPONSE;
                end
                ST_HASH_RESPONSE: begin
                    if (fnv_rsp_valid) begin
                        case (fnv_rsp_limb_index)
                            2'd0: hash_value[15:0] <= fnv_rsp_limb;
                            2'd1: hash_value[31:16] <= fnv_rsp_limb;
                            2'd2: hash_value[47:32] <= fnv_rsp_limb;
                            default: hash_value[63:48] <= fnv_rsp_limb;
                        endcase
                        if (fnv_rsp_last) begin
                            if (hash_bytes_remaining > 4'd1) begin
                                hash_source <= hash_source >> 8;
                                hash_bytes_remaining <=
                                    hash_bytes_remaining - 4'd1;
                                state <= ST_HASH_REQUEST;
                            end else begin
                                hash_bytes_remaining <= 4'd0;
                                state <= hash_return_state;
                            end
                        end
                    end
                end

                ST_INVERSE_DONE: begin
                    inverse_n <= div_result_reg;
                    projection_kind <= 2'd0;
                    clear_index <= 13'd0;
                    state <= ST_CLEAR_DERIVATIVE;
                end

                ST_CLEAR_DERIVATIVE: begin
                    scratch_address_reg <= (projection_kind == 2'd0)
                        ? MEM_BWD_DK + clear_index
                        : MEM_BWD_DV + clear_index;
                    scratch_write_data_reg <= 64'd0;
                    memory_return_state <= ST_CLEAR_DERIVATIVE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_CLEAR_DERIVATIVE_DONE: begin
                    if (clear_index + 13'd1 ==
                        ({9'd0, run_token_count} << 5)) begin
                        if (projection_kind == 2'd0) begin
                            projection_kind <= 2'd1;
                            clear_index <= 13'd0;
                            state <= ST_CLEAR_DERIVATIVE;
                        end else begin
                            time_index <= run_token_count[2:0] - 3'd1;
                            vector_index <= 8'd0;
                            state <= ST_REV_DLOGIT_BEGIN;
                        end
                    end else begin
                        clear_index <= clear_index + 13'd1;
                        state <= ST_CLEAR_DERIVATIVE;
                    end
                end

                ST_REV_DLOGIT_BEGIN: begin
                    scratch_address_reg <= probability_address(
                        time_index, vector_index);
                    memory_return_state <= ST_REV_DLOGIT_READ_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_DLOGIT_READ_DONE: begin
                    if (vector_index == token_at(run_tokens,
                        {1'b0, time_index} + 4'd1)) begin
                        alu_a_reg <= scratch_value;
                        alu_b_reg <= FP_ONE;
                        alu_subtract_reg <= 1'b1;
                        alu_return_state <= ST_REV_DLOGIT_SUB_DONE;
                        state <= ST_ALU_REQUEST;
                    end else begin
                        math_op_reg <= 3'd1;
                        math_a_reg <= scratch_value;
                        math_b_reg <= inverse_n;
                        math_return_state <= ST_REV_DLOGIT_MUL_DONE;
                        state <= ST_MATH_REQUEST;
                    end
                end

                ST_REV_DLOGIT_SUB_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= alu_result_reg;
                    math_b_reg <= inverse_n;
                    math_return_state <= ST_REV_DLOGIT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_DLOGIT_MUL_DONE: begin
                    scratch_address_reg <= probability_address(
                        time_index, vector_index);
                    scratch_write_data_reg <= math_result_reg;
                    memory_return_state <= ST_REV_DLOGIT_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_REV_DLOGIT_WRITE_DONE: begin
                    if (vector_index == 8'd26) begin
                        vector_index <= 8'd0;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_DX_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        state <= ST_REV_DLOGIT_BEGIN;
                    end
                end

                ST_REV_DX_BEGIN: begin
                    scratch_address_reg <= probability_address(
                        time_index, row_index);
                    memory_return_state <= ST_REV_DX_DLOGIT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_DX_DLOGIT_DONE: begin
                    left_value <= scratch_value;
                    parameter_index <= P_LM +
                        ({6'd0, row_index} << 5) + vector_index;
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    memory_return_state <= ST_REV_DX_PARAM_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end

                ST_REV_DX_PARAM_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= parameter_value;
                    math_return_state <= ST_REV_DX_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_DX_MUL_DONE: begin
                    alu_a_reg <= accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_REV_DX_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_DX_ACCUM_DONE: begin
                    accumulator <= alu_result_reg;
                    if (row_index == 8'd26) begin
                        scratch_address_reg <= MEM_WORK_A + vector_index;
                        scratch_write_data_reg <= alu_result_reg;
                        memory_return_state <= ST_REV_DX_WRITE_DONE;
                        state <= ST_SCRATCH_WRITE;
                    end else begin
                        row_index <= row_index + 8'd1;
                        state <= ST_REV_DX_BEGIN;
                    end
                end

                ST_REV_DX_WRITE_DONE: begin
                    if (vector_index == 8'd31) begin
                        vector_index <= 8'd0;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_DPRE_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_DX_BEGIN;
                    end
                end

                ST_REV_DPRE_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_A + row_index;
                    memory_return_state <= ST_REV_DPRE_DX_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_DPRE_DX_DONE: begin
                    left_value <= scratch_value;
                    parameter_index <= P_FC2 +
                        ({6'd0, row_index} << 7) + vector_index;
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    memory_return_state <= ST_REV_DPRE_PARAM_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end

                ST_REV_DPRE_PARAM_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= parameter_value;
                    math_return_state <= ST_REV_DPRE_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_DPRE_MUL_DONE: begin
                    alu_a_reg <= accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_REV_DPRE_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_DPRE_ACCUM_DONE: begin
                    accumulator <= alu_result_reg;
                    if (row_index == 8'd31) begin
                        scratch_address_reg <= time128_address(
                            MEM_MLP_PRE, time_index, vector_index);
                        memory_return_state <= ST_REV_DPRE_GATE_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        row_index <= row_index + 8'd1;
                        state <= ST_REV_DPRE_BEGIN;
                    end
                end

                ST_REV_DPRE_GATE_DONE: begin
                    scratch_address_reg <= time128_address(
                        MEM_MLP_PRE, time_index, vector_index);
                    scratch_write_data_reg <= (!scratch_value[63] &&
                        (scratch_value != 64'd0)) ? accumulator : 64'd0;
                    memory_return_state <= ST_REV_DPRE_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_REV_DPRE_WRITE_DONE: begin
                    if (vector_index == 8'd127) begin
                        vector_index <= 8'd0;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_DXN_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_DPRE_BEGIN;
                    end
                end

                ST_REV_DXN_BEGIN: begin
                    scratch_address_reg <= time128_address(
                        MEM_MLP_PRE, time_index, row_index);
                    memory_return_state <= ST_REV_DXN_DPRE_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_DXN_DPRE_DONE: begin
                    left_value <= scratch_value;
                    parameter_index <= P_FC1 +
                        ({6'd0, row_index} << 5) + vector_index;
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    memory_return_state <= ST_REV_DXN_PARAM_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end

                ST_REV_DXN_PARAM_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= parameter_value;
                    math_return_state <= ST_REV_DXN_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_DXN_MUL_DONE: begin
                    alu_a_reg <= accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_REV_DXN_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_DXN_ACCUM_DONE: begin
                    accumulator <= alu_result_reg;
                    if (row_index == 8'd127) begin
                        scratch_address_reg <= MEM_WORK_B + vector_index;
                        scratch_write_data_reg <= alu_result_reg;
                        memory_return_state <= ST_REV_DXN_WRITE_DONE;
                        state <= ST_SCRATCH_WRITE;
                    end else begin
                        row_index <= row_index + 8'd1;
                        state <= ST_REV_DXN_BEGIN;
                    end
                end

                ST_REV_DXN_WRITE_DONE: begin
                    if (vector_index == 8'd31) begin
                        vector_index <= 8'd0;
                        dot_value <= 64'd0;
                        state <= ST_REV_MLP_DOT_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_DXN_BEGIN;
                    end
                end

                ST_REV_MLP_DOT_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_B + vector_index;
                    memory_return_state <= ST_REV_MLP_DOT_LEFT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_MLP_DOT_LEFT_DONE: begin
                    left_value <= scratch_value;
                    scratch_address_reg <= time32_address(
                        MEM_X_MID, time_index, vector_index);
                    memory_return_state <= ST_REV_MLP_DOT_RIGHT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_MLP_DOT_RIGHT_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_REV_MLP_DOT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_MLP_DOT_MUL_DONE: begin
                    alu_a_reg <= dot_value;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_REV_MLP_DOT_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_MLP_DOT_ACCUM_DONE: begin
                    dot_value <= alu_result_reg;
                    if (vector_index == 8'd31) begin
                        scratch_address_reg <= MEM_RMS_MS_MLP + time_index;
                        memory_return_state <= ST_REV_MLP_MS_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        state <= ST_REV_MLP_DOT_BEGIN;
                    end
                end

                ST_REV_MLP_MS_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= FP_32;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_REV_MLP_NMS_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_MLP_NMS_DONE: begin
                    div_numerator_reg <= FP_ONE;
                    div_denominator_reg <= math_result_reg;
                    div_return_state <= ST_REV_MLP_INV_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_REV_MLP_INV_DONE: begin
                    inverse_nms <= div_result_reg;
                    scratch_address_reg <= MEM_RMS_MLP + time_index;
                    memory_return_state <= ST_REV_MLP_SCALE_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_MLP_SCALE_DONE: begin
                    scale_value <= scratch_value;
                    vector_index <= 8'd0;
                    scratch_address_reg <= time32_address(
                        MEM_X_MID, time_index, 8'd0);
                    memory_return_state <= ST_REV_MLP_TERM_X_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_MLP_TERM_X_DONE: begin
                    saved_value <= scratch_value;
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= dot_value;
                    math_return_state <= ST_REV_MLP_TERM_INNER_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_MLP_TERM_INNER_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= inverse_nms;
                    math_b_reg <= math_result_reg;
                    math_return_state <= ST_REV_MLP_TERM_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_MLP_TERM_DONE: begin
                    term_value <= math_result_reg;
                    scratch_address_reg <= MEM_WORK_B + vector_index;
                    memory_return_state <= ST_REV_MLP_DX_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_MLP_DX_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scale_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_REV_MLP_SCALED_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_MLP_SCALED_DONE: begin
                    alu_a_reg <= math_result_reg;
                    alu_b_reg <= term_value;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_REV_MLP_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_MLP_SUB_DONE: begin
                    term_value <= alu_result_reg;
                    scratch_address_reg <= MEM_WORK_A + vector_index;
                    memory_return_state <= ST_REV_MLP_DOUT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_MLP_DOUT_DONE: begin
                    saved_value <= scratch_value;
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= term_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_REV_MLP_DMID_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_MLP_DMID_DONE: begin
                    accumulator <= alu_result_reg;
                    scratch_address_reg <= time32_address(
                        MEM_X_MID, time_index, vector_index);
                    scratch_write_data_reg <= saved_value;
                    memory_return_state <= ST_REV_MLP_SAVE_DX_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_REV_MLP_SAVE_DX_DONE: begin
                    scratch_address_reg <= time32_address(
                        MEM_BWD_D_RES, time_index, vector_index);
                    scratch_write_data_reg <= accumulator;
                    memory_return_state <= ST_REV_MLP_SAVE_RES_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_REV_MLP_SAVE_RES_DONE: begin
                    if (vector_index == 8'd31) begin
                        vector_index <= 8'd0;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_WO_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        scratch_address_reg <= time32_address(
                            MEM_X_MID, time_index,
                            vector_index + 8'd1);
                        memory_return_state <= ST_REV_MLP_TERM_X_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_REV_WO_BEGIN: begin
                    scratch_address_reg <= time32_address(
                        MEM_BWD_D_RES, time_index, row_index);
                    memory_return_state <= ST_REV_WO_LEFT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_REV_WO_LEFT_DONE: begin
                    left_value <= scratch_value;
                    parameter_index <= P_WO +
                        ({6'd0, row_index} << 5) + vector_index;
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    memory_return_state <= ST_REV_WO_PARAM_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end

                ST_REV_WO_PARAM_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= parameter_value;
                    math_return_state <= ST_REV_WO_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_REV_WO_MUL_DONE: begin
                    alu_a_reg <= accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_REV_WO_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_REV_WO_ACCUM_DONE: begin
                    accumulator <= alu_result_reg;
                    if (row_index == 8'd31) begin
                        scratch_address_reg <= MEM_WORK_B + vector_index;
                        scratch_write_data_reg <= alu_result_reg;
                        memory_return_state <= ST_REV_WO_WRITE_DONE;
                        state <= ST_SCRATCH_WRITE;
                    end else begin
                        row_index <= row_index + 8'd1;
                        state <= ST_REV_WO_BEGIN;
                    end
                end

                ST_REV_WO_WRITE_DONE: begin
                    if (vector_index == 8'd31) begin
                        vector_index <= 8'd0;
                        state <= ST_REV_DQ_CLEAR;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_REV_WO_BEGIN;
                    end
                end

                ST_REV_DQ_CLEAR: begin
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DQ, time_index, vector_index);
                    scratch_write_data_reg <= 64'd0;
                    memory_return_state <= ST_REV_DQ_CLEAR_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_REV_DQ_CLEAR_DONE: begin
                    if (vector_index == 8'd31) begin
                        head_index <= 2'd0;
                        state <= ST_ATTN_HEAD_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        state <= ST_REV_DQ_CLEAR;
                    end
                end

                ST_ATTN_HEAD_BEGIN: begin
                    source_index <= 3'd0;
                    state <= ST_ATTN_A_CLEAR;
                end

                ST_ATTN_A_CLEAR: begin
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    scratch_write_data_reg <= 64'd0;
                    memory_return_state <= ST_ATTN_A_CLEAR_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_ATTN_A_CLEAR_DONE: begin
                    if (source_index == time_index) begin
                        component_index <= 3'd0;
                        state <= ST_ATTN_COMPONENT_BEGIN;
                    end else begin
                        source_index <= source_index + 3'd1;
                        state <= ST_ATTN_A_CLEAR;
                    end
                end

                ST_ATTN_COMPONENT_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_B +
                        ({9'd0, head_index} << 3) + component_index;
                    memory_return_state <= ST_ATTN_DOUT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_DOUT_DONE: begin
                    attention_value <= scratch_value;
                    source_index <= 3'd0;
                    scratch_address_reg <= time32_address(
                        MEM_V, 3'd0,
                        ({6'd0, head_index} << 3) + component_index);
                    memory_return_state <= ST_ATTN_V_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_V_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= attention_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_ATTN_A_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_A_MUL_DONE: begin
                    left_value <= math_result_reg;
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    memory_return_state <= ST_ATTN_A_OLD_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_A_OLD_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= left_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_A_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_ATTN_A_ADD_DONE: begin
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    scratch_write_data_reg <= alu_result_reg;
                    memory_return_state <= ST_ATTN_A_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_ATTN_A_WRITE_DONE: begin
                    scratch_address_reg <= compact_attention_address(
                        time_index, head_index, source_index);
                    memory_return_state <= ST_ATTN_W_DV_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_W_DV_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= attention_value;
                    math_return_state <= ST_ATTN_DV_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_DV_MUL_DONE: begin
                    left_value <= math_result_reg;
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DV, source_index,
                        ({6'd0, head_index} << 3) + component_index);
                    memory_return_state <= ST_ATTN_DV_OLD_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_DV_OLD_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= left_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_DV_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_ATTN_DV_ADD_DONE: begin
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DV, source_index,
                        ({6'd0, head_index} << 3) + component_index);
                    scratch_write_data_reg <= alu_result_reg;
                    memory_return_state <= ST_ATTN_DV_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_ATTN_DV_WRITE_DONE: begin
                    if (source_index == time_index) begin
                        if (component_index == 3'd7) begin
                            source_index <= 3'd0;
                            dot_value <= 64'd0;
                            state <= ST_ATTN_DOT_BEGIN;
                        end else begin
                            component_index <= component_index + 3'd1;
                            state <= ST_ATTN_COMPONENT_BEGIN;
                        end
                    end else begin
                        source_index <= source_index + 3'd1;
                        scratch_address_reg <= time32_address(
                            MEM_V, source_index + 3'd1,
                            ({6'd0, head_index} << 3) + component_index);
                        memory_return_state <= ST_ATTN_V_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_ATTN_DOT_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    memory_return_state <= ST_ATTN_DOT_A_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_DOT_A_DONE: begin
                    left_value <= scratch_value;
                    scratch_address_reg <= compact_attention_address(
                        time_index, head_index, source_index);
                    memory_return_state <= ST_ATTN_DOT_W_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_DOT_W_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_ATTN_DOT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_DOT_MUL_DONE: begin
                    alu_a_reg <= dot_value;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_DOT_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_ATTN_DOT_ADD_DONE: begin
                    dot_value <= alu_result_reg;
                    if (source_index == time_index) begin
                        source_index <= 3'd0;
                        state <= ST_ATTN_B_BEGIN;
                    end else begin
                        source_index <= source_index + 3'd1;
                        state <= ST_ATTN_DOT_BEGIN;
                    end
                end

                ST_ATTN_B_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    memory_return_state <= ST_ATTN_B_A_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_B_A_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= dot_value;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_ATTN_B_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_ATTN_B_SUB_DONE: begin
                    left_value <= alu_result_reg;
                    scratch_address_reg <= compact_attention_address(
                        time_index, head_index, source_index);
                    memory_return_state <= ST_ATTN_B_W_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_B_W_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= left_value;
                    math_return_state <= ST_ATTN_B_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_B_MUL_DONE: begin
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    scratch_write_data_reg <= math_result_reg;
                    memory_return_state <= ST_ATTN_B_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_ATTN_B_WRITE_DONE: begin
                    if (source_index == time_index) begin
                        source_index <= 3'd0;
                        component_index <= 3'd0;
                        state <= ST_ATTN_QK_SOURCE_BEGIN;
                    end else begin
                        source_index <= source_index + 3'd1;
                        state <= ST_ATTN_B_BEGIN;
                    end
                end

                ST_ATTN_QK_SOURCE_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_ATTN + source_index;
                    memory_return_state <= ST_ATTN_B_VALUE_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_B_VALUE_DONE: begin
                    attention_value <= scratch_value;
                    scratch_address_reg <= time32_address(
                        MEM_K, source_index,
                        ({6'd0, head_index} << 3) + component_index);
                    memory_return_state <= ST_ATTN_K_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_K_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= attention_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_ATTN_DQ_MUL1_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_DQ_MUL1_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= math_result_reg;
                    math_b_reg <= attn_scale;
                    math_return_state <= ST_ATTN_DQ_MUL2_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_DQ_MUL2_DONE: begin
                    left_value <= math_result_reg;
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DQ, time_index,
                        ({6'd0, head_index} << 3) + component_index);
                    memory_return_state <= ST_ATTN_DQ_OLD_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_DQ_OLD_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= left_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_DQ_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_ATTN_DQ_ADD_DONE: begin
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DQ, time_index,
                        ({6'd0, head_index} << 3) + component_index);
                    scratch_write_data_reg <= alu_result_reg;
                    memory_return_state <= ST_ATTN_DQ_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_ATTN_DQ_WRITE_DONE: begin
                    scratch_address_reg <= time32_address(
                        MEM_Q, time_index,
                        ({6'd0, head_index} << 3) + component_index);
                    memory_return_state <= ST_ATTN_Q_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_Q_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= attention_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_ATTN_DK_MUL1_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_DK_MUL1_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= math_result_reg;
                    math_b_reg <= attn_scale;
                    math_return_state <= ST_ATTN_DK_MUL2_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ATTN_DK_MUL2_DONE: begin
                    left_value <= math_result_reg;
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DK, source_index,
                        ({6'd0, head_index} << 3) + component_index);
                    memory_return_state <= ST_ATTN_DK_OLD_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_ATTN_DK_OLD_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= left_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_DK_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_ATTN_DK_ADD_DONE: begin
                    scratch_address_reg <= time32_address(
                        MEM_BWD_DK, source_index,
                        ({6'd0, head_index} << 3) + component_index);
                    scratch_write_data_reg <= alu_result_reg;
                    memory_return_state <= ST_ATTN_DK_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_ATTN_DK_WRITE_DONE: begin
                    if (component_index == 3'd7) begin
                        if (source_index == time_index) begin
                            if (head_index == 2'd3)
                                state <= ST_REV_TIME_DONE;
                            else begin
                                head_index <= head_index + 2'd1;
                                state <= ST_ATTN_HEAD_BEGIN;
                            end
                        end else begin
                            source_index <= source_index + 3'd1;
                            component_index <= 3'd0;
                            state <= ST_ATTN_QK_SOURCE_BEGIN;
                        end
                    end else begin
                        component_index <= component_index + 3'd1;
                        scratch_address_reg <= time32_address(
                            MEM_K, source_index,
                            ({6'd0, head_index} << 3) +
                            component_index + 3'd1);
                        memory_return_state <= ST_ATTN_K_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_REV_TIME_DONE: begin
                    if (time_index == 3'd0) begin
                        time_index <= 3'd0;
                        projection_kind <= 2'd0;
                        vector_index <= 8'd0;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_FWD_PROJ_BEGIN;
                    end else begin
                        time_index <= time_index - 3'd1;
                        vector_index <= 8'd0;
                        state <= ST_REV_DLOGIT_BEGIN;
                    end
                end

                ST_FWD_PROJ_BEGIN: begin
                    if (projection_kind == 2'd0) begin
                        accumulator <= 64'd0;
                        row_index <= 8'd0;
                        scratch_address_reg <= time32_address(
                            MEM_BWD_DQ, time_index, 8'd0);
                        memory_return_state <= ST_FWD_PROJ_LEFT_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        scratch_address_reg <= MEM_WORK_A + vector_index;
                        memory_return_state <= ST_FWD_PROJ_SEED_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_FWD_PROJ_SEED_DONE: begin
                    accumulator <= scratch_value;
                    row_index <= 8'd0;
                    scratch_address_reg <= time32_address(
                        (projection_kind == 2'd1)
                            ? MEM_BWD_DK : MEM_BWD_DV,
                        time_index, 8'd0);
                    memory_return_state <= ST_FWD_PROJ_LEFT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_PROJ_LEFT_DONE: begin
                    left_value <= scratch_value;
                    case (projection_kind)
                        2'd0: parameter_index <= P_WQ +
                            ({6'd0, row_index} << 5) + vector_index;
                        2'd1: parameter_index <= P_WK +
                            ({6'd0, row_index} << 5) + vector_index;
                        default: parameter_index <= P_WV +
                            ({6'd0, row_index} << 5) + vector_index;
                    endcase
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    memory_return_state <= ST_FWD_PROJ_PARAM_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end

                ST_FWD_PROJ_PARAM_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= parameter_value;
                    math_return_state <= ST_FWD_PROJ_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_PROJ_MUL_DONE: begin
                    alu_a_reg <= accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_FWD_PROJ_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_FWD_PROJ_ACCUM_DONE: begin
                    accumulator <= alu_result_reg;
                    if (row_index == 8'd31) begin
                        scratch_address_reg <= MEM_WORK_A + vector_index;
                        scratch_write_data_reg <= alu_result_reg;
                        memory_return_state <= ST_FWD_PROJ_WRITE_DONE;
                        state <= ST_SCRATCH_WRITE;
                    end else begin
                        row_index <= row_index + 8'd1;
                        scratch_address_reg <= time32_address(
                            (projection_kind == 2'd0) ? MEM_BWD_DQ
                                : ((projection_kind == 2'd1)
                                    ? MEM_BWD_DK : MEM_BWD_DV),
                            time_index, row_index + 8'd1);
                        memory_return_state <= ST_FWD_PROJ_LEFT_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_FWD_PROJ_WRITE_DONE: begin
                    if (vector_index == 8'd31) begin
                        if (projection_kind == 2'd2) begin
                            vector_index <= 8'd0;
                            dot_value <= 64'd0;
                            state <= ST_FWD_ATTN_DOT_BEGIN;
                        end else begin
                            projection_kind <= projection_kind + 2'd1;
                            vector_index <= 8'd0;
                            state <= ST_FWD_PROJ_BEGIN;
                        end
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        state <= ST_FWD_PROJ_BEGIN;
                    end
                end

                ST_FWD_ATTN_DOT_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_A + vector_index;
                    memory_return_state <= ST_FWD_ATTN_DOT_LEFT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_ATTN_DOT_LEFT_DONE: begin
                    left_value <= scratch_value;
                    scratch_address_reg <= time32_address(
                        MEM_X_IN, time_index, vector_index);
                    memory_return_state <= ST_FWD_ATTN_DOT_RIGHT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_ATTN_DOT_RIGHT_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_FWD_ATTN_DOT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_ATTN_DOT_MUL_DONE: begin
                    alu_a_reg <= dot_value;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_FWD_ATTN_DOT_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_FWD_ATTN_DOT_ACCUM_DONE: begin
                    dot_value <= alu_result_reg;
                    if (vector_index == 8'd31) begin
                        scratch_address_reg <= MEM_RMS_MS_ATTN + time_index;
                        memory_return_state <= ST_FWD_ATTN_MS_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        state <= ST_FWD_ATTN_DOT_BEGIN;
                    end
                end

                ST_FWD_ATTN_MS_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= FP_32;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_FWD_ATTN_NMS_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_ATTN_NMS_DONE: begin
                    div_numerator_reg <= FP_ONE;
                    div_denominator_reg <= math_result_reg;
                    div_return_state <= ST_FWD_ATTN_INV_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_FWD_ATTN_INV_DONE: begin
                    inverse_nms <= div_result_reg;
                    scratch_address_reg <= MEM_RMS_ATTN + time_index;
                    memory_return_state <= ST_FWD_ATTN_SCALE_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_ATTN_SCALE_DONE: begin
                    scale_value <= scratch_value;
                    vector_index <= 8'd0;
                    scratch_address_reg <= time32_address(
                        MEM_X_IN, time_index, 8'd0);
                    memory_return_state <= ST_FWD_ATTN_TERM_X_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_ATTN_TERM_X_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= dot_value;
                    math_return_state <= ST_FWD_ATTN_TERM_INNER_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_ATTN_TERM_INNER_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= inverse_nms;
                    math_b_reg <= math_result_reg;
                    math_return_state <= ST_FWD_ATTN_TERM_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_ATTN_TERM_DONE: begin
                    term_value <= math_result_reg;
                    scratch_address_reg <= MEM_WORK_A + vector_index;
                    memory_return_state <= ST_FWD_ATTN_DX_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_ATTN_DX_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scale_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_FWD_ATTN_SCALED_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_ATTN_SCALED_DONE: begin
                    alu_a_reg <= math_result_reg;
                    alu_b_reg <= term_value;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_FWD_ATTN_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_FWD_ATTN_SUB_DONE: begin
                    saved_value <= alu_result_reg;
                    scratch_address_reg <= time32_address(
                        MEM_BWD_D_RES, time_index, vector_index);
                    memory_return_state <= ST_FWD_ATTN_RES_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_ATTN_RES_DONE: begin
                    alu_a_reg <= saved_value;
                    alu_b_reg <= scratch_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_FWD_ATTN_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_FWD_ATTN_ADD_DONE: begin
                    scratch_address_reg <= MEM_WORK_B + vector_index;
                    scratch_write_data_reg <= alu_result_reg;
                    memory_return_state <= ST_FWD_ATTN_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_FWD_ATTN_WRITE_DONE: begin
                    if (vector_index == 8'd31) begin
                        vector_index <= 8'd0;
                        dot_value <= 64'd0;
                        state <= ST_FWD_INIT_DOT_BEGIN;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        scratch_address_reg <= time32_address(
                            MEM_X_IN, time_index,
                            vector_index + 8'd1);
                        memory_return_state <= ST_FWD_ATTN_TERM_X_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_FWD_INIT_DOT_BEGIN: begin
                    scratch_address_reg <= MEM_WORK_B + vector_index;
                    memory_return_state <= ST_FWD_INIT_DOT_LEFT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_INIT_DOT_LEFT_DONE: begin
                    left_value <= scratch_value;
                    scratch_address_reg <= time32_address(
                        MEM_EMB, time_index, vector_index);
                    memory_return_state <= ST_FWD_INIT_DOT_RIGHT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_INIT_DOT_RIGHT_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_FWD_INIT_DOT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_INIT_DOT_MUL_DONE: begin
                    alu_a_reg <= dot_value;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_FWD_INIT_DOT_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_FWD_INIT_DOT_ACCUM_DONE: begin
                    dot_value <= alu_result_reg;
                    if (vector_index == 8'd31) begin
                        scratch_address_reg <= MEM_RMS_MS_INIT + time_index;
                        memory_return_state <= ST_FWD_INIT_MS_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        vector_index <= vector_index + 8'd1;
                        state <= ST_FWD_INIT_DOT_BEGIN;
                    end
                end

                ST_FWD_INIT_MS_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= FP_32;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_FWD_INIT_NMS_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_INIT_NMS_DONE: begin
                    div_numerator_reg <= FP_ONE;
                    div_denominator_reg <= math_result_reg;
                    div_return_state <= ST_FWD_INIT_INV_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_FWD_INIT_INV_DONE: begin
                    inverse_nms <= div_result_reg;
                    scratch_address_reg <= MEM_RMS_INIT + time_index;
                    memory_return_state <= ST_FWD_INIT_SCALE_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_INIT_SCALE_DONE: begin
                    scale_value <= scratch_value;
                    vector_index <= 8'd0;
                    scratch_address_reg <= time32_address(
                        MEM_EMB, time_index, 8'd0);
                    memory_return_state <= ST_FWD_INIT_TERM_X_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_INIT_TERM_X_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= dot_value;
                    math_return_state <= ST_FWD_INIT_TERM_INNER_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_INIT_TERM_INNER_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= inverse_nms;
                    math_b_reg <= math_result_reg;
                    math_return_state <= ST_FWD_INIT_TERM_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_INIT_TERM_DONE: begin
                    term_value <= math_result_reg;
                    scratch_address_reg <= MEM_WORK_B + vector_index;
                    memory_return_state <= ST_FWD_INIT_DX_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_FWD_INIT_DX_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scale_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_FWD_INIT_SCALED_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_FWD_INIT_SCALED_DONE: begin
                    alu_a_reg <= math_result_reg;
                    alu_b_reg <= term_value;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_FWD_INIT_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_FWD_INIT_SUB_DONE: begin
                    scratch_address_reg <= time32_address(
                        MEM_EMB, time_index, vector_index);
                    scratch_write_data_reg <= alu_result_reg;
                    memory_return_state <= ST_FWD_INIT_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end

                ST_FWD_INIT_WRITE_DONE: begin
                    if (vector_index == 8'd31)
                        state <= ST_FWD_TIME_DONE;
                    else begin
                        vector_index <= vector_index + 8'd1;
                        scratch_address_reg <= time32_address(
                            MEM_EMB, time_index,
                            vector_index + 8'd1);
                        memory_return_state <= ST_FWD_INIT_TERM_X_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_FWD_TIME_DONE: begin
                    if ({1'b0, time_index} + 4'd1 == run_token_count) begin
                        state <= ST_GRADIENT_BEGIN;
                    end else begin
                        time_index <= time_index + 3'd1;
                        projection_kind <= 2'd0;
                        vector_index <= 8'd0;
                        row_index <= 8'd0;
                        accumulator <= 64'd0;
                        state <= ST_FWD_PROJ_BEGIN;
                    end
                end

                ST_GRADIENT_BEGIN: begin
                    gradient_parameter <= 14'd0;
                    gradient_accumulator <= 64'd0;
                    gradient_pair_low <= 8'd0;
                    hash_value <= FNV_OFFSET_LOCAL;
                    state <= ST_GRADIENT_PARAM_BEGIN;
                end

                ST_GRADIENT_PARAM_BEGIN: begin
                    gradient_accumulator <= 64'd0;
                    if (gradient_parameter < P_WPE) begin
                        gradient_time <= 3'd0;
                        scratch_address_reg <= time32_address(
                            MEM_EMB, 3'd0,
                            {3'd0, gradient_parameter[4:0]});
                        memory_return_state <= ST_GRADIENT_WTE_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else if (gradient_parameter < P_LM) begin
                        gradient_time <=
                            (gradient_parameter - P_WPE) >> 5;
                        if (((gradient_parameter - P_WPE) >> 5) <
                            run_token_count) begin
                            scratch_address_reg <= time32_address(
                                MEM_EMB,
                                (gradient_parameter - P_WPE) >> 5,
                                {3'd0, gradient_parameter[4:0]});
                            memory_return_state <=
                                ST_GRADIENT_WPE_READ_DONE;
                            state <= ST_SCRATCH_READ_REQUEST;
                        end else begin
                            hash_source <= 64'd0;
                            hash_bytes_remaining <= 4'd8;
                            hash_return_state <= ST_GRADIENT_HASH_DONE;
                            state <= ST_HASH_REQUEST;
                        end
                    end else begin
                        if ((gradient_parameter < P_WQ) ||
                            (gradient_parameter >= P_WO))
                            gradient_time <= run_token_count[2:0] - 3'd1;
                        else
                            gradient_time <= 3'd0;
                        scratch_address_reg <= gradient_left_address_fn(
                            gradient_parameter,
                            ((gradient_parameter < P_WQ) ||
                             (gradient_parameter >= P_WO))
                                ? run_token_count[2:0] - 3'd1 : 3'd0);
                        memory_return_state <= ST_GRADIENT_LEFT_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_GRADIENT_WTE_READ_DONE: begin
                    alu_a_reg <= gradient_accumulator;
                    alu_b_reg <= (token_at(run_tokens,
                        {1'b0, gradient_time}) ==
                        {3'd0, gradient_parameter[13:5]})
                            ? scratch_value : 64'd0;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_GRADIENT_WTE_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_GRADIENT_WTE_ADD_DONE: begin
                    gradient_accumulator <= alu_result_reg;
                    if ({1'b0, gradient_time} + 4'd1 ==
                        run_token_count) begin
                        hash_source <= alu_result_reg;
                        hash_bytes_remaining <= 4'd8;
                        hash_return_state <= ST_GRADIENT_HASH_DONE;
                        state <= ST_HASH_REQUEST;
                    end else begin
                        gradient_time <= gradient_time + 3'd1;
                        scratch_address_reg <= time32_address(
                            MEM_EMB, gradient_time + 3'd1,
                            {3'd0, gradient_parameter[4:0]});
                        memory_return_state <= ST_GRADIENT_WTE_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_GRADIENT_WPE_READ_DONE: begin
                    alu_a_reg <= 64'd0;
                    alu_b_reg <= scratch_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_GRADIENT_WPE_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_GRADIENT_WPE_ADD_DONE: begin
                    gradient_accumulator <= alu_result_reg;
                    hash_source <= alu_result_reg;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_GRADIENT_HASH_DONE;
                    state <= ST_HASH_REQUEST;
                end

                ST_GRADIENT_LEFT_DONE: begin
                    left_value <= scratch_value;
                    scratch_address_reg <= gradient_right_address_fn(
                        gradient_parameter, gradient_time);
                    memory_return_state <= ST_GRADIENT_RIGHT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_GRADIENT_RIGHT_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= left_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_GRADIENT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_GRADIENT_MUL_DONE: begin
                    alu_a_reg <= gradient_accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_GRADIENT_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_GRADIENT_ADD_DONE: begin
                    gradient_accumulator <= alu_result_reg;
                    if (((gradient_parameter < P_WQ) ||
                         (gradient_parameter >= P_WO))
                            ? (gradient_time == 3'd0)
                            : ({1'b0, gradient_time} + 4'd1 ==
                               run_token_count)) begin
                        hash_source <= alu_result_reg;
                        hash_bytes_remaining <= 4'd8;
                        hash_return_state <= ST_GRADIENT_HASH_DONE;
                        state <= ST_HASH_REQUEST;
                    end else begin
                        if ((gradient_parameter < P_WQ) ||
                            (gradient_parameter >= P_WO))
                            gradient_time <= gradient_time - 3'd1;
                        else
                            gradient_time <= gradient_time + 3'd1;
                        scratch_address_reg <= gradient_left_address_fn(
                            gradient_parameter,
                            ((gradient_parameter < P_WQ) ||
                             (gradient_parameter >= P_WO))
                                ? gradient_time - 3'd1
                                : gradient_time + 3'd1);
                        memory_return_state <= ST_GRADIENT_LEFT_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_GRADIENT_HASH_DONE: begin
                    gradient_stores_shadow <=
                        gradient_stores_shadow + 64'd1;
                    if (gradient_code_full != gradient_unclamped)
                        gradient_saturations_shadow <=
                            gradient_saturations_shadow + 64'd1;
                    if ((gradient_code_full == 64'sd0) &&
                        (gradient_accumulator != 64'd0))
                        gradient_underflows_shadow <=
                            gradient_underflows_shadow + 64'd1;
                    if (!gradient_parameter[0]) begin
                        gradient_pair_low <= gradient_code_full[7:0];
                        state <= ST_GRADIENT_NEXT;
                    end else begin
                        state_address_reg <= GRADIENT_TEMP_WORD_BASE +
                            (gradient_parameter >> 1);
                        state_write_data_reg <= {
                            gradient_code_full[7:0], gradient_pair_low};
                        memory_return_state <=
                            ST_GRADIENT_CODE_WRITE_DONE;
                        state <= ST_STATE_WRITE;
                    end
                end

                ST_GRADIENT_CODE_WRITE_DONE: begin
                    if (gradient_parameter == PARAM_LAST) begin
                        gradients_hash <= hash_value;
                        state <= ST_BACKWARD_HASH_BEGIN;
                    end else begin
                        state <= ST_GRADIENT_NEXT;
                    end
                end

                ST_GRADIENT_NEXT: begin
                    if (gradient_parameter == PARAM_LAST) begin
                        gradients_hash <= hash_value;
                        state <= ST_BACKWARD_HASH_BEGIN;
                    end else begin
                        gradient_parameter <= gradient_parameter + 14'd1;
                        state <= ST_GRADIENT_PARAM_BEGIN;
                    end
                end

                ST_BACKWARD_HASH_BEGIN: begin
                    hash_value <= FNV_OFFSET_LOCAL;
                    backward_hash_segment <= 2'd0;
                    backward_hash_index <= 9'd0;
                    scratch_address_reg <= MEM_BWD_DK;
                    memory_return_state <= ST_BACKWARD_HASH_READ_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end

                ST_BACKWARD_HASH_READ_DONE: begin
                    hash_source <= scratch_value;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_BACKWARD_HASH_WORD_DONE;
                    state <= ST_HASH_REQUEST;
                end

                ST_BACKWARD_HASH_WORD_DONE: begin
                    if (backward_hash_index + 9'd1 ==
                        ({5'd0, run_token_count} << 5)) begin
                        if (backward_hash_segment == 2'd3) begin
                            backward_hash <= hash_value;
                            state <= ST_DONE;
                        end else begin
                            backward_hash_segment <=
                                backward_hash_segment + 2'd1;
                            backward_hash_index <= 9'd0;
                            case (backward_hash_segment)
                                2'd0: scratch_address_reg <= MEM_BWD_DV;
                                2'd1: scratch_address_reg <= MEM_BWD_DQ;
                                default: scratch_address_reg <=
                                    MEM_BWD_D_RES;
                            endcase
                            memory_return_state <=
                                ST_BACKWARD_HASH_READ_DONE;
                            state <= ST_SCRATCH_READ_REQUEST;
                        end
                    end else begin
                        backward_hash_index <= backward_hash_index + 9'd1;
                        case (backward_hash_segment)
                            2'd0: scratch_address_reg <= MEM_BWD_DK +
                                backward_hash_index + 9'd1;
                            2'd1: scratch_address_reg <= MEM_BWD_DV +
                                backward_hash_index + 9'd1;
                            2'd2: scratch_address_reg <= MEM_BWD_DQ +
                                backward_hash_index + 9'd1;
                            default: scratch_address_reg <= MEM_BWD_D_RES +
                                backward_hash_index + 9'd1;
                        endcase
                        memory_return_state <= ST_BACKWARD_HASH_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                ST_DONE: begin
                    done <= 1'b1;
                    if (!start_valid)
                        state <= ST_IDLE;
                end

                default: begin
                    error <= 1'b1;
                    state <= ST_DONE;
                end
            endcase
        end
    end
endmodule

`default_nettype wire
