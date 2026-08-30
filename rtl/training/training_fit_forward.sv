// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Config-C teacher-forced forward scheduler. All arrays use the shared state
// and activation memory ports; arithmetic is issued to the same serialized
// lanes used by initialization. The layout retains every value consumed by
// the backward pass while omitting unread stride and causal-mask padding.
module training_fit_forward (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,
    input  wire [3:0]   token_count,
    input  wire [71:0]  tokens_flat,
    input  wire         params_narrow,
    input  wire [63:0]  attn_scale,

    output logic        state_read_enable,
    output logic [16:0] state_read_address,
    input  wire [15:0]  state_read_data,

    output logic        scratch_read_enable,
    output logic [12:0] scratch_address,
    input  wire [63:0]  scratch_read_data,
    output logic        scratch_write_enable,
    output logic [63:0] scratch_write_data,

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
    output logic        alu_req_compare,
    output logic [63:0] alu_req_compare_value,
    input  wire         alu_rsp_valid,
    input  wire [15:0]  alu_rsp_limb,
    input  wire [1:0]   alu_rsp_limb_index,
    input  wire         alu_rsp_last,
    input  wire         alu_rsp_greater,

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
    output logic [63:0] loss,
    output logic [63:0] tokens_hash,
    output logic [63:0] activations_hash
);
    localparam logic [16:0] STATE_PARAMS_BASE = 17'd64224;
    localparam logic [63:0] FP_ONE = 64'h0001_0000_0000_0000;
    localparam logic [63:0] FP_EPSILON = 64'd2814749767;
    localparam logic [63:0] FP_LN2 = 64'd195103586505167;
    localparam logic [63:0] FNV_OFFSET = 64'hcbf2_9ce4_8422_2325;

    localparam logic [13:0] P_WTE = 14'd0;
    localparam logic [13:0] P_WPE = 14'd864;
    localparam logic [13:0] P_LM = 14'd1120;
    localparam logic [13:0] P_WQ = 14'd1984;
    localparam logic [13:0] P_WK = 14'd3008;
    localparam logic [13:0] P_WV = 14'd4032;
    localparam logic [13:0] P_WO = 14'd5056;
    localparam logic [13:0] P_FC1 = 14'd6080;
    localparam logic [13:0] P_FC2 = 14'd10176;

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

    typedef enum logic [7:0] {
        ST_IDLE,
        ST_PARAM_READ_REQUEST, ST_PARAM_READ_CAPTURE,
        ST_SCRATCH_READ_REQUEST, ST_SCRATCH_READ_CAPTURE, ST_SCRATCH_WRITE,
        ST_MATH_REQUEST, ST_MATH_RESPONSE,
        ST_ALU_REQUEST, ST_ALU_RESPONSE,
        ST_DIV_REQUEST, ST_DIV_RESPONSE,
        ST_HASH_REQUEST, ST_HASH_RESPONSE,

        ST_EXP_BEGIN, ST_EXP_NEGATE_DONE, ST_EXP_INITIAL_DONE,
        ST_EXP_SQUARE_START, ST_EXP_SQUARE_DONE, ST_EXP_RECIP_DONE,
        ST_LOG_BEGIN, ST_LOG_INITIAL_DONE, ST_LOG_EXP_DONE,
        ST_LOG_DIV_DONE, ST_LOG_SUB_DONE, ST_LOG_NEW_DONE,
        ST_LOG_DIFF_DONE, ST_LOG_ABS_DONE,

        ST_RMS_BEGIN, ST_RMS_READ_DONE, ST_RMS_SQUARE_DONE,
        ST_RMS_ACCUM_DONE, ST_RMS_MEAN_DONE, ST_RMS_EPSILON_DONE,
        ST_RMS_SCALE_DONE, ST_RMS_SCALE_WRITE_DONE,
        ST_RMS_MS_WRITE_DONE, ST_RMS_INPUT_READ_DONE,
        ST_RMS_INPUT_MUL_DONE, ST_RMS_OUTPUT_WRITE_DONE,

        ST_MV_BEGIN, ST_MV_PARAM_DONE, ST_MV_INPUT_DONE,
        ST_MV_MUL_DONE, ST_MV_ACCUM_DONE, ST_MV_RESIDUAL_DONE,
        ST_MV_RESIDUAL_ADD_DONE, ST_MV_RAW_WRITE_DONE,
        ST_MV_POST_WRITE_DONE,

        ST_SOFTMAX_BEGIN, ST_SOFTMAX_FIRST_DONE,
        ST_SOFTMAX_MAX_READ_DONE, ST_SOFTMAX_MAX_COMPARE_DONE,
        ST_SOFTMAX_EXP_READ_DONE, ST_SOFTMAX_SUB_DONE,
        ST_SOFTMAX_EXP_DONE, ST_SOFTMAX_ACCUM_DONE,
        ST_SOFTMAX_EXP_WRITE_DONE, ST_SOFTMAX_INV_DONE,
        ST_SOFTMAX_NORM_READ_DONE, ST_SOFTMAX_NORM_MUL_DONE,
        ST_SOFTMAX_NORM_WRITE_DONE,

        ST_EMBED_WTE_DONE, ST_EMBED_WPE_DONE, ST_EMBED_ADD_DONE,
        ST_EMBED_WRITE_DONE, ST_EMBED_RMS_DONE,
        ST_ATTN_RMS_DONE, ST_QKV_DONE,
        ST_ATTN_SCORE_Q_DONE, ST_ATTN_SCORE_K_DONE,
        ST_ATTN_SCORE_MUL_DONE, ST_ATTN_SCORE_ACCUM_DONE,
        ST_ATTN_SCORE_SCALE_DONE, ST_ATTN_SCORE_WRITE_DONE,
        ST_ATTN_SOFTMAX_DONE, ST_ATTN_OUT_WEIGHT_DONE,
        ST_ATTN_OUT_VALUE_DONE, ST_ATTN_OUT_MUL_DONE,
        ST_ATTN_OUT_ACCUM_DONE, ST_ATTN_OUT_WRITE_DONE,
        ST_WO_DONE, ST_MLP_RMS_DONE, ST_FC1_DONE, ST_FC2_DONE,
        ST_LM_DONE, ST_LOGIT_SOFTMAX_DONE, ST_LOGIT_PROB_DONE,
        ST_LOGIT_LOG_DONE, ST_LOSS_ACCUM_DONE, ST_LOSS_DIV_DONE,
        ST_TOKEN_HASH_BEGIN, ST_TOKEN_HASH_COUNT_DONE,
        ST_TOKEN_HASH_WORD_DONE, ST_ACT_HASH_BEGIN,
        ST_ACT_HASH_READ_DONE, ST_ACT_HASH_WORD_DONE,
        ST_DONE
    } state_t;

    state_t state;
    state_t return_state;
    state_t math_return_state;
    state_t alu_return_state;
    state_t div_return_state;
    state_t hash_return_state;
    state_t exp_return_state;
    state_t log_return_state;
    state_t rms_return_state;
    state_t mv_return_state;
    state_t softmax_return_state;

    logic [13:0] parameter_index;
    logic [1:0] parameter_limb_index;
    logic [63:0] parameter_latch;
    logic [63:0] parameter_value;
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
    logic alu_compare_reg;
    logic [63:0] alu_compare_value_reg;
    logic [63:0] alu_result_latch;
    logic [63:0] alu_result_reg;
    logic alu_greater_reg;
    wire [63:0] alu_completed_value =
        {alu_rsp_limb, alu_result_latch[47:0]};

    logic [63:0] div_numerator_reg;
    logic [63:0] div_denominator_reg;

    logic [63:0] hash_value;
    logic [63:0] hash_source;
    logic [3:0] hash_bytes_remaining;
    wire [63:0] fnv_completed_hash = {fnv_rsp_limb, hash_value[47:0]};

    logic [63:0] exp_input;
    logic [63:0] exp_magnitude;
    logic [63:0] exp_value;
    logic [63:0] exp_result;
    logic exp_negative;
    logic [3:0] exp_iteration;

    logic [63:0] log_input;
    logic [63:0] log_y;
    logic [63:0] log_y_new;
    logic [63:0] log_difference;
    logic [63:0] log_result;
    logic [3:0] log_iteration;

    logic [12:0] rms_input_base;
    logic [12:0] rms_output_base;
    logic [12:0] rms_scale_address;
    logic [12:0] rms_ms_address;
    logic [5:0] rms_index;
    logic [63:0] rms_accumulator;
    logic [63:0] rms_scale_value;
    logic [63:0] rms_ms_value;

    logic [13:0] mv_parameter_base;
    logic [12:0] mv_input_base;
    logic [12:0] mv_output_base;
    logic [12:0] mv_residual_base;
    logic [12:0] mv_post_base;
    logic [7:0] mv_rows;
    logic [7:0] mv_columns;
    logic [7:0] mv_row;
    logic [7:0] mv_column;
    logic mv_add_residual;
    logic mv_write_post;
    logic [63:0] mv_accumulator;
    logic [63:0] mv_parameter_value;
    logic [63:0] mv_result_value;

    logic [12:0] softmax_base;
    logic [5:0] softmax_length;
    logic [5:0] softmax_index;
    logic [63:0] softmax_maximum;
    logic [63:0] softmax_sum;
    logic [63:0] softmax_inverse;
    logic [63:0] softmax_value;

    logic [3:0] run_token_count;
    logic [71:0] run_tokens;
    logic [2:0] time_index;
    logic [5:0] vector_index;
    logic [1:0] qkv_kind;
    logic [5:0] qkv_row;
    logic [1:0] attention_head;
    logic [2:0] attention_source;
    logic [2:0] attention_component;
    logic [63:0] attention_left;
    logic [63:0] attention_accumulator;
    logic [63:0] total_loss;
    logic [63:0] probability_value;

    logic [3:0] token_hash_index;
    logic [4:0] activation_hash_segment;
    logic [10:0] activation_hash_index;

    function automatic logic [7:0] token_at(
        input logic [71:0] values,
        input logic [3:0] index
    );
        begin
            token_at = values[index * 8 +: 8];
        end
    endfunction

    function automatic logic [12:0] compact_attention_address(
        input logic [2:0] t,
        input logic [1:0] h,
        input logic [2:0] s
    );
        logic [8:0] offset;
        begin
            offset = (t * (t + 4'd1) * 2) + (h * (t + 4'd1)) + s;
            compact_attention_address = MEM_ATTN_W + offset;
        end
    endfunction

    function automatic logic [5:0] highest_set_bit(input logic [63:0] value);
        integer index;
        logic found;
        begin
            highest_set_bit = 6'd0;
            found = 1'b0;
            for (index = 63; index >= 0; index = index - 1) begin
                if (!found && value[index]) begin
                    highest_set_bit = index[5:0];
                    found = 1'b1;
                end
            end
        end
    endfunction

    logic [12:0] activation_segment_base;
    logic [12:0] activation_next_segment_base;
    logic [10:0] activation_segment_length;
    logic [7:0] log_msb;
    logic signed [6:0] log2_approximation;
    logic [63:0] log2_fixed;

    always_comb begin
        case (activation_hash_segment)
            5'd0: activation_next_segment_base = MEM_RMS_INIT;
            5'd1: activation_next_segment_base = MEM_RMS_MS_INIT;
            5'd2: activation_next_segment_base = MEM_X_IN;
            5'd3: activation_next_segment_base = MEM_RMS_ATTN;
            5'd4: activation_next_segment_base = MEM_RMS_MS_ATTN;
            5'd5: activation_next_segment_base = MEM_XN_ATTN;
            5'd6: activation_next_segment_base = MEM_Q;
            5'd7: activation_next_segment_base = MEM_K;
            5'd8: activation_next_segment_base = MEM_V;
            5'd9: activation_next_segment_base = MEM_ATTN_W;
            5'd10: activation_next_segment_base = MEM_ATTN_OUT;
            5'd11: activation_next_segment_base = MEM_X_MID;
            5'd12: activation_next_segment_base = MEM_RMS_MLP;
            5'd13: activation_next_segment_base = MEM_RMS_MS_MLP;
            5'd14: activation_next_segment_base = MEM_XN_MLP;
            5'd15: activation_next_segment_base = MEM_MLP_PRE;
            5'd16: activation_next_segment_base = MEM_MLP_POST;
            5'd17: activation_next_segment_base = MEM_X_OUT;
            default: activation_next_segment_base = MEM_PROBS;
        endcase

        case (activation_hash_segment)
            5'd0: begin
                activation_segment_base = MEM_EMB;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd1: begin
                activation_segment_base = MEM_RMS_INIT;
                activation_segment_length = run_token_count;
            end
            5'd2: begin
                activation_segment_base = MEM_RMS_MS_INIT;
                activation_segment_length = run_token_count;
            end
            5'd3: begin
                activation_segment_base = MEM_X_IN;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd4: begin
                activation_segment_base = MEM_RMS_ATTN;
                activation_segment_length = run_token_count;
            end
            5'd5: begin
                activation_segment_base = MEM_RMS_MS_ATTN;
                activation_segment_length = run_token_count;
            end
            5'd6: begin
                activation_segment_base = MEM_XN_ATTN;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd7: begin
                activation_segment_base = MEM_Q;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd8: begin
                activation_segment_base = MEM_K;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd9: begin
                activation_segment_base = MEM_V;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd10: begin
                activation_segment_base = MEM_ATTN_W;
                activation_segment_length =
                    2 * run_token_count * (run_token_count + 5'd1);
            end
            5'd11: begin
                activation_segment_base = MEM_ATTN_OUT;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd12: begin
                activation_segment_base = MEM_X_MID;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd13: begin
                activation_segment_base = MEM_RMS_MLP;
                activation_segment_length = run_token_count;
            end
            5'd14: begin
                activation_segment_base = MEM_RMS_MS_MLP;
                activation_segment_length = run_token_count;
            end
            5'd15: begin
                activation_segment_base = MEM_XN_MLP;
                activation_segment_length = {run_token_count, 5'd0};
            end
            5'd16: begin
                activation_segment_base = MEM_MLP_PRE;
                activation_segment_length = {run_token_count, 7'd0};
            end
            5'd17: begin
                activation_segment_base = MEM_MLP_POST;
                activation_segment_length = {run_token_count, 7'd0};
            end
            5'd18: begin
                activation_segment_base = MEM_X_OUT;
                activation_segment_length = {run_token_count, 5'd0};
            end
            default: begin
                activation_segment_base = MEM_PROBS;
                activation_segment_length =
                    (run_token_count * 5'd27);
            end
        endcase

        log_msb = {2'd0, highest_set_bit(log_input)};
        log2_approximation = $signed({1'b0, log_msb[5:0]}) - 7'sd48;
        log2_fixed = {{9{log2_approximation[6]}},
                      log2_approximation, 48'd0};

        state_read_enable = state == ST_PARAM_READ_REQUEST;
        state_read_address = params_narrow
            ? STATE_PARAMS_BASE + {3'd0, parameter_index}
            : {1'b0, parameter_index, parameter_limb_index};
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
        alu_req_compare = alu_compare_reg;
        alu_req_compare_value = alu_compare_value_reg;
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
            return_state <= ST_IDLE;
            math_return_state <= ST_IDLE;
            alu_return_state <= ST_IDLE;
            div_return_state <= ST_IDLE;
            hash_return_state <= ST_IDLE;
            exp_return_state <= ST_IDLE;
            log_return_state <= ST_IDLE;
            rms_return_state <= ST_IDLE;
            mv_return_state <= ST_IDLE;
            softmax_return_state <= ST_IDLE;
            parameter_index <= 14'd0;
            parameter_limb_index <= 2'd0;
            parameter_latch <= 64'd0;
            parameter_value <= 64'd0;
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
            alu_compare_reg <= 1'b0;
            alu_compare_value_reg <= 64'd0;
            alu_result_latch <= 64'd0;
            alu_result_reg <= 64'd0;
            alu_greater_reg <= 1'b0;
            div_numerator_reg <= 64'd0;
            div_denominator_reg <= 64'd0;
            hash_value <= FNV_OFFSET;
            hash_source <= 64'd0;
            hash_bytes_remaining <= 4'd0;
            exp_input <= 64'd0;
            exp_magnitude <= 64'd0;
            exp_value <= 64'd0;
            exp_result <= 64'd0;
            exp_negative <= 1'b0;
            exp_iteration <= 4'd0;
            log_input <= 64'd0;
            log_y <= 64'd0;
            log_y_new <= 64'd0;
            log_difference <= 64'd0;
            log_result <= 64'd0;
            log_iteration <= 4'd0;
            rms_input_base <= 13'd0;
            rms_output_base <= 13'd0;
            rms_scale_address <= 13'd0;
            rms_ms_address <= 13'd0;
            rms_index <= 6'd0;
            rms_accumulator <= 64'd0;
            rms_scale_value <= 64'd0;
            rms_ms_value <= 64'd0;
            mv_parameter_base <= 14'd0;
            mv_input_base <= 13'd0;
            mv_output_base <= 13'd0;
            mv_residual_base <= 13'd0;
            mv_post_base <= 13'd0;
            mv_rows <= 8'd0;
            mv_columns <= 8'd0;
            mv_row <= 8'd0;
            mv_column <= 8'd0;
            mv_add_residual <= 1'b0;
            mv_write_post <= 1'b0;
            mv_accumulator <= 64'd0;
            mv_parameter_value <= 64'd0;
            mv_result_value <= 64'd0;
            softmax_base <= 13'd0;
            softmax_length <= 6'd0;
            softmax_index <= 6'd0;
            softmax_maximum <= 64'd0;
            softmax_sum <= 64'd0;
            softmax_inverse <= 64'd0;
            softmax_value <= 64'd0;
            run_token_count <= 4'd0;
            run_tokens <= 72'd0;
            time_index <= 3'd0;
            vector_index <= 6'd0;
            qkv_kind <= 2'd0;
            qkv_row <= 6'd0;
            attention_head <= 2'd0;
            attention_source <= 3'd0;
            attention_component <= 3'd0;
            attention_left <= 64'd0;
            attention_accumulator <= 64'd0;
            total_loss <= 64'd0;
            probability_value <= 64'd0;
            token_hash_index <= 4'd0;
            activation_hash_segment <= 5'd0;
            activation_hash_index <= 11'd0;
            done <= 1'b0;
            error <= 1'b0;
            loss <= 64'd0;
            tokens_hash <= 64'd0;
            activations_hash <= 64'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    done <= 1'b0;
                    if (start_valid && start_ready) begin
                        run_token_count <= token_count;
                        run_tokens <= tokens_flat;
                        error <= 1'b0;
                        loss <= 64'd0;
                        tokens_hash <= 64'd0;
                        activations_hash <= 64'd0;
                        time_index <= 3'd0;
                        vector_index <= 6'd0;
                        parameter_index <= P_WTE +
                            ({6'd0, token_at(tokens_flat, 4'd0)} << 5);
                        parameter_limb_index <= 2'd0;
                        parameter_latch <= 64'd0;
                        return_state <= ST_EMBED_WTE_DONE;
                        state <= ST_PARAM_READ_REQUEST;
                    end
                end

                ST_PARAM_READ_REQUEST: state <= ST_PARAM_READ_CAPTURE;
                ST_PARAM_READ_CAPTURE: begin
                    if (params_narrow) begin
                        parameter_value <= $unsigned($signed({
                            {48{state_read_data[15]}}, state_read_data
                        }) <<< 36);
                        state <= return_state;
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
                            state <= return_state;
                        end else begin
                            parameter_limb_index <=
                                parameter_limb_index + 2'd1;
                            state <= ST_PARAM_READ_REQUEST;
                        end
                    end
                end

                ST_SCRATCH_READ_REQUEST: state <= ST_SCRATCH_READ_CAPTURE;
                ST_SCRATCH_READ_CAPTURE: begin
                    scratch_value <= scratch_read_data;
                    state <= return_state;
                end
                ST_SCRATCH_WRITE: state <= return_state;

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
                            alu_greater_reg <= alu_rsp_greater;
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
                        state <= div_return_state;
                    end
                end

                ST_HASH_REQUEST: begin
                    if (fnv_req_valid && fnv_req_ready)
                        state <= ST_HASH_RESPONSE;
                end
                ST_HASH_RESPONSE: begin
                    if (fnv_rsp_valid && fnv_rsp_ready) begin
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
                                hash_value <= fnv_completed_hash;
                                hash_bytes_remaining <= 4'd0;
                                state <= hash_return_state;
                            end
                        end
                    end
                end

                // Raw fp_exp used by the logarithm Newton loop.
                ST_EXP_BEGIN: begin
                    exp_negative <= exp_input[63];
                    if (exp_input[63]) begin
                        alu_a_reg <= 64'd0;
                        alu_b_reg <= exp_input;
                        alu_subtract_reg <= 1'b1;
                        alu_compare_reg <= 1'b0;
                        alu_return_state <= ST_EXP_NEGATE_DONE;
                        state <= ST_ALU_REQUEST;
                    end else begin
                        exp_magnitude <= exp_input;
                        alu_a_reg <= FP_ONE;
                        alu_b_reg <= $signed(exp_input) >>> 14;
                        alu_subtract_reg <= 1'b0;
                        alu_compare_reg <= 1'b0;
                        alu_return_state <= ST_EXP_INITIAL_DONE;
                        state <= ST_ALU_REQUEST;
                    end
                end
                ST_EXP_NEGATE_DONE: begin
                    exp_magnitude <= alu_result_reg;
                    alu_a_reg <= FP_ONE;
                    alu_b_reg <= $signed(alu_result_reg) >>> 14;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_EXP_INITIAL_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_EXP_INITIAL_DONE: begin
                    exp_value <= alu_result_reg;
                    exp_iteration <= 4'd0;
                    state <= ST_EXP_SQUARE_START;
                end
                ST_EXP_SQUARE_START: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= exp_value;
                    math_b_reg <= exp_value;
                    math_return_state <= ST_EXP_SQUARE_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_EXP_SQUARE_DONE: begin
                    exp_value <= math_result_reg;
                    if (exp_iteration == 4'd13) begin
                        if (exp_negative) begin
                            math_op_reg <= 3'd2;
                            math_a_reg <= math_result_reg;
                            math_b_reg <= 64'd0;
                            math_return_state <= ST_EXP_RECIP_DONE;
                            state <= ST_MATH_REQUEST;
                        end else begin
                            exp_result <= math_result_reg;
                            state <= exp_return_state;
                        end
                    end else begin
                        exp_iteration <= exp_iteration + 4'd1;
                        state <= ST_EXP_SQUARE_START;
                    end
                end
                ST_EXP_RECIP_DONE: begin
                    exp_result <= math_result_reg;
                    state <= exp_return_state;
                end

                ST_LOG_BEGIN: begin
                    if ($signed(log_input) <= 0) begin
                        log_result <= -64'sh0032_0000_0000_0000;
                        state <= log_return_state;
                    end else begin
                        if (log_input < 64'd4)
                            log_input <= 64'd4;
                        math_op_reg <= 3'd1;
                        math_a_reg <= log2_fixed;
                        math_b_reg <= FP_LN2;
                        math_return_state <= ST_LOG_INITIAL_DONE;
                        state <= ST_MATH_REQUEST;
                    end
                end
                ST_LOG_INITIAL_DONE: begin
                    log_y <= math_result_reg;
                    log_iteration <= 4'd0;
                    exp_input <= math_result_reg;
                    exp_return_state <= ST_LOG_EXP_DONE;
                    state <= ST_EXP_BEGIN;
                end
                ST_LOG_EXP_DONE: begin
                    if (exp_result == 64'd0) begin
                        if (log_iteration == 4'd9) begin
                            log_result <= log_y;
                            state <= log_return_state;
                        end else begin
                            log_iteration <= log_iteration + 4'd1;
                            exp_input <= log_y;
                            exp_return_state <= ST_LOG_EXP_DONE;
                            state <= ST_EXP_BEGIN;
                        end
                    end else begin
                        div_numerator_reg <= log_input;
                        div_denominator_reg <= exp_result;
                        div_return_state <= ST_LOG_DIV_DONE;
                        state <= ST_DIV_REQUEST;
                    end
                end
                ST_LOG_DIV_DONE: begin
                    alu_a_reg <= log_y;
                    alu_b_reg <= FP_ONE;
                    alu_subtract_reg <= 1'b1;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_LOG_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_LOG_SUB_DONE: begin
                    alu_a_reg <= alu_result_reg;
                    alu_b_reg <= div_rsp_result;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_LOG_NEW_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_LOG_NEW_DONE: begin
                    log_y_new <= alu_result_reg;
                    alu_a_reg <= alu_result_reg;
                    alu_b_reg <= log_y;
                    alu_subtract_reg <= 1'b1;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_LOG_DIFF_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_LOG_DIFF_DONE: begin
                    if (alu_result_reg[63]) begin
                        alu_a_reg <= 64'd0;
                        alu_b_reg <= alu_result_reg;
                        alu_subtract_reg <= 1'b1;
                        alu_compare_reg <= 1'b0;
                        alu_return_state <= ST_LOG_ABS_DONE;
                        state <= ST_ALU_REQUEST;
                    end else begin
                        log_difference <= alu_result_reg;
                        if (alu_result_reg >= 64'd2)
                            log_y <= log_y_new;
                        if (log_iteration == 4'd9) begin
                            log_result <= (alu_result_reg >= 64'd2)
                                ? log_y_new : log_y;
                            state <= log_return_state;
                        end else begin
                            log_iteration <= log_iteration + 4'd1;
                            exp_input <= (alu_result_reg >= 64'd2)
                                ? log_y_new : log_y;
                            exp_return_state <= ST_LOG_EXP_DONE;
                            state <= ST_EXP_BEGIN;
                        end
                    end
                end
                ST_LOG_ABS_DONE: begin
                    log_difference <= alu_result_reg;
                    if (alu_result_reg >= 64'd2)
                        log_y <= log_y_new;
                    if (log_iteration == 4'd9) begin
                        log_result <= (alu_result_reg >= 64'd2)
                            ? log_y_new : log_y;
                        state <= log_return_state;
                    end else begin
                        log_iteration <= log_iteration + 4'd1;
                        exp_input <= (alu_result_reg >= 64'd2)
                            ? log_y_new : log_y;
                        exp_return_state <= ST_LOG_EXP_DONE;
                        state <= ST_EXP_BEGIN;
                    end
                end

                // Shared 32-element RMS normalization schedule.
                ST_RMS_BEGIN: begin
                    rms_index <= 6'd0;
                    rms_accumulator <= 64'd0;
                    scratch_address_reg <= rms_input_base;
                    return_state <= ST_RMS_READ_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_RMS_READ_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_RMS_SQUARE_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_RMS_SQUARE_DONE: begin
                    alu_a_reg <= rms_accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_RMS_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_RMS_ACCUM_DONE: begin
                    rms_accumulator <= alu_result_reg;
                    if (rms_index == 6'd31) begin
                        math_op_reg <= 3'd5;
                        math_a_reg <= alu_result_reg;
                        math_b_reg <= 64'd0;
                        math_return_state <= ST_RMS_MEAN_DONE;
                        state <= ST_MATH_REQUEST;
                    end else begin
                        rms_index <= rms_index + 6'd1;
                        scratch_address_reg <= rms_input_base +
                            rms_index + 13'd1;
                        return_state <= ST_RMS_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_RMS_MEAN_DONE: begin
                    alu_a_reg <= math_result_reg;
                    alu_b_reg <= FP_EPSILON;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_RMS_EPSILON_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_RMS_EPSILON_DONE: begin
                    rms_ms_value <= alu_result_reg;
                    math_op_reg <= 3'd4;
                    math_a_reg <= alu_result_reg;
                    math_b_reg <= 64'd0;
                    math_return_state <= ST_RMS_SCALE_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_RMS_SCALE_DONE: begin
                    rms_scale_value <= math_result_reg;
                    scratch_address_reg <= rms_scale_address;
                    scratch_write_data_reg <= math_result_reg;
                    return_state <= ST_RMS_SCALE_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_RMS_SCALE_WRITE_DONE: begin
                    scratch_address_reg <= rms_ms_address;
                    scratch_write_data_reg <= rms_ms_value;
                    return_state <= ST_RMS_MS_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_RMS_MS_WRITE_DONE: begin
                    rms_index <= 6'd0;
                    scratch_address_reg <= rms_input_base;
                    return_state <= ST_RMS_INPUT_READ_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_RMS_INPUT_READ_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= rms_scale_value;
                    math_return_state <= ST_RMS_INPUT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_RMS_INPUT_MUL_DONE: begin
                    scratch_address_reg <= rms_output_base + rms_index;
                    scratch_write_data_reg <= math_result_reg;
                    return_state <= ST_RMS_OUTPUT_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_RMS_OUTPUT_WRITE_DONE: begin
                    if (rms_index == 6'd31) begin
                        state <= rms_return_state;
                    end else begin
                        rms_index <= rms_index + 6'd1;
                        scratch_address_reg <= rms_input_base +
                            rms_index + 13'd1;
                        return_state <= ST_RMS_INPUT_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                // Shared row-major matrix-vector schedule.
                ST_MV_BEGIN: begin
                    mv_row <= 8'd0;
                    mv_column <= 8'd0;
                    mv_accumulator <= 64'd0;
                    parameter_index <= mv_parameter_base;
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    return_state <= ST_MV_PARAM_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end
                ST_MV_PARAM_DONE: begin
                    mv_parameter_value <= parameter_value;
                    scratch_address_reg <= mv_input_base + mv_column;
                    return_state <= ST_MV_INPUT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_MV_INPUT_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= mv_parameter_value;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_MV_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_MV_MUL_DONE: begin
                    alu_a_reg <= mv_accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_MV_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_MV_ACCUM_DONE: begin
                    mv_accumulator <= alu_result_reg;
                    if (mv_column + 8'd1 == mv_columns) begin
                        if (mv_add_residual) begin
                            scratch_address_reg <= mv_residual_base + mv_row;
                            return_state <= ST_MV_RESIDUAL_DONE;
                            state <= ST_SCRATCH_READ_REQUEST;
                        end else begin
                            mv_result_value <= alu_result_reg;
                            scratch_address_reg <= mv_output_base + mv_row;
                            scratch_write_data_reg <= alu_result_reg;
                            return_state <= ST_MV_RAW_WRITE_DONE;
                            state <= ST_SCRATCH_WRITE;
                        end
                    end else begin
                        mv_column <= mv_column + 8'd1;
                        parameter_index <= mv_parameter_base +
                            (mv_row * mv_columns) + mv_column + 14'd1;
                        parameter_limb_index <= 2'd0;
                        parameter_latch <= 64'd0;
                        return_state <= ST_MV_PARAM_DONE;
                        state <= ST_PARAM_READ_REQUEST;
                    end
                end
                ST_MV_RESIDUAL_DONE: begin
                    alu_a_reg <= mv_accumulator;
                    alu_b_reg <= scratch_value;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_MV_RESIDUAL_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_MV_RESIDUAL_ADD_DONE: begin
                    mv_result_value <= alu_result_reg;
                    scratch_address_reg <= mv_output_base + mv_row;
                    scratch_write_data_reg <= alu_result_reg;
                    return_state <= ST_MV_RAW_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_MV_RAW_WRITE_DONE: begin
                    if (mv_write_post) begin
                        scratch_address_reg <= mv_post_base + mv_row;
                        scratch_write_data_reg <= mv_result_value[63]
                            ? 64'd0 : mv_result_value;
                        return_state <= ST_MV_POST_WRITE_DONE;
                        state <= ST_SCRATCH_WRITE;
                    end else if (mv_row + 8'd1 == mv_rows) begin
                        state <= mv_return_state;
                    end else begin
                        mv_row <= mv_row + 8'd1;
                        mv_column <= 8'd0;
                        mv_accumulator <= 64'd0;
                        parameter_index <= mv_parameter_base +
                            ((mv_row + 8'd1) * mv_columns);
                        parameter_limb_index <= 2'd0;
                        parameter_latch <= 64'd0;
                        return_state <= ST_MV_PARAM_DONE;
                        state <= ST_PARAM_READ_REQUEST;
                    end
                end
                ST_MV_POST_WRITE_DONE: begin
                    if (mv_row + 8'd1 == mv_rows) begin
                        state <= mv_return_state;
                    end else begin
                        mv_row <= mv_row + 8'd1;
                        mv_column <= 8'd0;
                        mv_accumulator <= 64'd0;
                        parameter_index <= mv_parameter_base +
                            ((mv_row + 8'd1) * mv_columns);
                        parameter_limb_index <= 2'd0;
                        parameter_latch <= 64'd0;
                        return_state <= ST_MV_PARAM_DONE;
                        state <= ST_PARAM_READ_REQUEST;
                    end
                end

                // In-place softmax over one contiguous scratch window.
                ST_SOFTMAX_BEGIN: begin
                    softmax_index <= 6'd0;
                    scratch_address_reg <= softmax_base;
                    return_state <= ST_SOFTMAX_FIRST_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_SOFTMAX_FIRST_DONE: begin
                    softmax_maximum <= scratch_value;
                    if (softmax_length == 6'd1) begin
                        softmax_index <= 6'd0;
                        softmax_sum <= 64'd0;
                        scratch_address_reg <= softmax_base;
                        return_state <= ST_SOFTMAX_EXP_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        softmax_index <= 6'd1;
                        scratch_address_reg <= softmax_base + 13'd1;
                        return_state <= ST_SOFTMAX_MAX_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_SOFTMAX_MAX_READ_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= 64'd0;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b1;
                    alu_compare_value_reg <= softmax_maximum;
                    alu_return_state <= ST_SOFTMAX_MAX_COMPARE_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_SOFTMAX_MAX_COMPARE_DONE: begin
                    if (alu_greater_reg)
                        softmax_maximum <= alu_result_reg;
                    if (softmax_index + 6'd1 == softmax_length) begin
                        softmax_index <= 6'd0;
                        softmax_sum <= 64'd0;
                        scratch_address_reg <= softmax_base;
                        return_state <= ST_SOFTMAX_EXP_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end else begin
                        softmax_index <= softmax_index + 6'd1;
                        scratch_address_reg <= softmax_base +
                            softmax_index + 13'd1;
                        return_state <= ST_SOFTMAX_MAX_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_SOFTMAX_EXP_READ_DONE: begin
                    alu_a_reg <= scratch_value;
                    alu_b_reg <= softmax_maximum;
                    alu_subtract_reg <= 1'b1;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_SOFTMAX_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_SOFTMAX_SUB_DONE: begin
                    math_op_reg <= 3'd3;
                    math_a_reg <= alu_result_reg;
                    math_b_reg <= 64'd0;
                    math_return_state <= ST_SOFTMAX_EXP_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_SOFTMAX_EXP_DONE: begin
                    softmax_value <= math_result_reg;
                    alu_a_reg <= softmax_sum;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_SOFTMAX_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_SOFTMAX_ACCUM_DONE: begin
                    softmax_sum <= alu_result_reg;
                    scratch_address_reg <= softmax_base + softmax_index;
                    scratch_write_data_reg <= softmax_value;
                    return_state <= ST_SOFTMAX_EXP_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_SOFTMAX_EXP_WRITE_DONE: begin
                    if (softmax_index + 6'd1 == softmax_length) begin
                        math_op_reg <= 3'd2;
                        math_a_reg <= (softmax_sum == 64'd0)
                            ? 64'd1 : softmax_sum;
                        math_b_reg <= 64'd0;
                        math_return_state <= ST_SOFTMAX_INV_DONE;
                        state <= ST_MATH_REQUEST;
                    end else begin
                        softmax_index <= softmax_index + 6'd1;
                        scratch_address_reg <= softmax_base +
                            softmax_index + 13'd1;
                        return_state <= ST_SOFTMAX_EXP_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_SOFTMAX_INV_DONE: begin
                    softmax_inverse <= math_result_reg;
                    softmax_index <= 6'd0;
                    scratch_address_reg <= softmax_base;
                    return_state <= ST_SOFTMAX_NORM_READ_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_SOFTMAX_NORM_READ_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= scratch_value;
                    math_b_reg <= softmax_inverse;
                    math_return_state <= ST_SOFTMAX_NORM_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_SOFTMAX_NORM_MUL_DONE: begin
                    scratch_address_reg <= softmax_base + softmax_index;
                    scratch_write_data_reg <= math_result_reg;
                    return_state <= ST_SOFTMAX_NORM_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_SOFTMAX_NORM_WRITE_DONE: begin
                    if (softmax_index + 6'd1 == softmax_length) begin
                        state <= softmax_return_state;
                    end else begin
                        softmax_index <= softmax_index + 6'd1;
                        scratch_address_reg <= softmax_base +
                            softmax_index + 13'd1;
                        return_state <= ST_SOFTMAX_NORM_READ_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                // Token embedding and initial RMS normalization.
                ST_EMBED_WTE_DONE: begin
                    mv_parameter_value <= parameter_value;
                    parameter_index <= P_WPE +
                        ({8'd0, time_index} << 5) + vector_index;
                    parameter_limb_index <= 2'd0;
                    parameter_latch <= 64'd0;
                    return_state <= ST_EMBED_WPE_DONE;
                    state <= ST_PARAM_READ_REQUEST;
                end
                ST_EMBED_WPE_DONE: begin
                    alu_a_reg <= mv_parameter_value;
                    alu_b_reg <= parameter_value;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_EMBED_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_EMBED_ADD_DONE: begin
                    scratch_address_reg <= MEM_EMB +
                        ({8'd0, time_index} << 5) + vector_index;
                    scratch_write_data_reg <= alu_result_reg;
                    return_state <= ST_EMBED_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_EMBED_WRITE_DONE: begin
                    if (vector_index == 6'd31) begin
                        rms_input_base <= MEM_EMB +
                            ({8'd0, time_index} << 5);
                        rms_output_base <= MEM_X_IN +
                            ({8'd0, time_index} << 5);
                        rms_scale_address <= MEM_RMS_INIT + time_index;
                        rms_ms_address <= MEM_RMS_MS_INIT + time_index;
                        rms_return_state <= ST_EMBED_RMS_DONE;
                        state <= ST_RMS_BEGIN;
                    end else begin
                        vector_index <= vector_index + 6'd1;
                        parameter_index <= P_WTE +
                            ({6'd0, token_at(run_tokens, time_index)} << 5) +
                            vector_index + 14'd1;
                        parameter_limb_index <= 2'd0;
                        parameter_latch <= 64'd0;
                        return_state <= ST_EMBED_WTE_DONE;
                        state <= ST_PARAM_READ_REQUEST;
                    end
                end
                ST_EMBED_RMS_DONE: begin
                    if (time_index + 4'd1 == run_token_count) begin
                        time_index <= 3'd0;
                        rms_input_base <= MEM_X_IN;
                        rms_output_base <= MEM_XN_ATTN;
                        rms_scale_address <= MEM_RMS_ATTN;
                        rms_ms_address <= MEM_RMS_MS_ATTN;
                        rms_return_state <= ST_ATTN_RMS_DONE;
                        state <= ST_RMS_BEGIN;
                    end else begin
                        time_index <= time_index + 3'd1;
                        vector_index <= 6'd0;
                        parameter_index <= P_WTE +
                            ({6'd0, token_at(run_tokens, time_index + 4'd1)} << 5);
                        parameter_limb_index <= 2'd0;
                        parameter_latch <= 64'd0;
                        return_state <= ST_EMBED_WTE_DONE;
                        state <= ST_PARAM_READ_REQUEST;
                    end
                end

                // Attention RMS and Q/K/V projections, one row at a time.
                ST_ATTN_RMS_DONE: begin
                    qkv_row <= 6'd0;
                    qkv_kind <= 2'd0;
                    mv_parameter_base <= P_WQ;
                    mv_input_base <= MEM_XN_ATTN +
                        ({8'd0, time_index} << 5);
                    mv_output_base <= MEM_Q +
                        ({8'd0, time_index} << 5);
                    mv_rows <= 8'd1;
                    mv_columns <= 8'd32;
                    mv_add_residual <= 1'b0;
                    mv_write_post <= 1'b0;
                    mv_return_state <= ST_QKV_DONE;
                    state <= ST_MV_BEGIN;
                end
                ST_QKV_DONE: begin
                    if (qkv_kind == 2'd0) begin
                        qkv_kind <= 2'd1;
                        mv_parameter_base <= P_WK + ({8'd0, qkv_row} << 5);
                        mv_output_base <= MEM_K +
                            ({8'd0, time_index} << 5) + qkv_row;
                        state <= ST_MV_BEGIN;
                    end else if (qkv_kind == 2'd1) begin
                        qkv_kind <= 2'd2;
                        mv_parameter_base <= P_WV + ({8'd0, qkv_row} << 5);
                        mv_output_base <= MEM_V +
                            ({8'd0, time_index} << 5) + qkv_row;
                        state <= ST_MV_BEGIN;
                    end else if (qkv_row == 6'd31) begin
                        if (time_index + 4'd1 == run_token_count) begin
                            time_index <= 3'd0;
                            attention_head <= 2'd0;
                            attention_source <= 3'd0;
                            attention_component <= 3'd0;
                            attention_accumulator <= 64'd0;
                            scratch_address_reg <= MEM_Q;
                            return_state <= ST_ATTN_SCORE_Q_DONE;
                            state <= ST_SCRATCH_READ_REQUEST;
                        end else begin
                            time_index <= time_index + 3'd1;
                            rms_input_base <= MEM_X_IN +
                                ({8'd0, time_index + 3'd1} << 5);
                            rms_output_base <= MEM_XN_ATTN +
                                ({8'd0, time_index + 3'd1} << 5);
                            rms_scale_address <= MEM_RMS_ATTN +
                                time_index + 13'd1;
                            rms_ms_address <= MEM_RMS_MS_ATTN +
                                time_index + 13'd1;
                            rms_return_state <= ST_ATTN_RMS_DONE;
                            state <= ST_RMS_BEGIN;
                        end
                    end else begin
                        qkv_row <= qkv_row + 6'd1;
                        qkv_kind <= 2'd0;
                        mv_parameter_base <= P_WQ +
                            ({8'd0, qkv_row + 6'd1} << 5);
                        mv_output_base <= MEM_Q +
                            ({8'd0, time_index} << 5) + qkv_row + 13'd1;
                        state <= ST_MV_BEGIN;
                    end
                end

                // Causal attention scores and weighted values.
                ST_ATTN_SCORE_Q_DONE: begin
                    attention_left <= scratch_value;
                    scratch_address_reg <= MEM_K +
                        ({8'd0, attention_source} << 5) +
                        ({9'd0, attention_head} << 3) + attention_component;
                    return_state <= ST_ATTN_SCORE_K_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_ATTN_SCORE_K_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= attention_left;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_ATTN_SCORE_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_ATTN_SCORE_MUL_DONE: begin
                    alu_a_reg <= attention_accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_SCORE_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_ATTN_SCORE_ACCUM_DONE: begin
                    attention_accumulator <= alu_result_reg;
                    if (attention_component == 3'd7) begin
                        math_op_reg <= 3'd1;
                        math_a_reg <= alu_result_reg;
                        math_b_reg <= attn_scale;
                        math_return_state <= ST_ATTN_SCORE_SCALE_DONE;
                        state <= ST_MATH_REQUEST;
                    end else begin
                        attention_component <= attention_component + 3'd1;
                        scratch_address_reg <= MEM_Q +
                            ({8'd0, time_index} << 5) +
                            ({9'd0, attention_head} << 3) +
                            attention_component + 13'd1;
                        return_state <= ST_ATTN_SCORE_Q_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_ATTN_SCORE_SCALE_DONE: begin
                    scratch_address_reg <= compact_attention_address(
                        time_index, attention_head, attention_source);
                    scratch_write_data_reg <= math_result_reg;
                    return_state <= ST_ATTN_SCORE_WRITE_DONE;
                    state <= ST_SCRATCH_WRITE;
                end
                ST_ATTN_SCORE_WRITE_DONE: begin
                    if (attention_source == time_index) begin
                        softmax_base <= compact_attention_address(
                            time_index, attention_head, 3'd0);
                        softmax_length <= {3'd0, time_index} + 6'd1;
                        softmax_return_state <= ST_ATTN_SOFTMAX_DONE;
                        state <= ST_SOFTMAX_BEGIN;
                    end else begin
                        attention_source <= attention_source + 3'd1;
                        attention_component <= 3'd0;
                        attention_accumulator <= 64'd0;
                        scratch_address_reg <= MEM_Q +
                            ({8'd0, time_index} << 5) +
                            ({9'd0, attention_head} << 3);
                        return_state <= ST_ATTN_SCORE_Q_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_ATTN_SOFTMAX_DONE: begin
                    attention_component <= 3'd0;
                    attention_source <= 3'd0;
                    attention_accumulator <= 64'd0;
                    scratch_address_reg <= compact_attention_address(
                        time_index, attention_head, 3'd0);
                    return_state <= ST_ATTN_OUT_WEIGHT_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_ATTN_OUT_WEIGHT_DONE: begin
                    attention_left <= scratch_value;
                    scratch_address_reg <= MEM_V +
                        ({8'd0, attention_source} << 5) +
                        ({9'd0, attention_head} << 3) + attention_component;
                    return_state <= ST_ATTN_OUT_VALUE_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_ATTN_OUT_VALUE_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= attention_left;
                    math_b_reg <= scratch_value;
                    math_return_state <= ST_ATTN_OUT_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end
                ST_ATTN_OUT_MUL_DONE: begin
                    alu_a_reg <= attention_accumulator;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_ATTN_OUT_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_ATTN_OUT_ACCUM_DONE: begin
                    attention_accumulator <= alu_result_reg;
                    if (attention_source == time_index) begin
                        scratch_address_reg <= MEM_ATTN_OUT +
                            ({8'd0, time_index} << 5) +
                            ({9'd0, attention_head} << 3) + attention_component;
                        scratch_write_data_reg <= alu_result_reg;
                        return_state <= ST_ATTN_OUT_WRITE_DONE;
                        state <= ST_SCRATCH_WRITE;
                    end else begin
                        attention_source <= attention_source + 3'd1;
                        scratch_address_reg <= compact_attention_address(
                            time_index, attention_head,
                            attention_source + 3'd1);
                        return_state <= ST_ATTN_OUT_WEIGHT_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end
                ST_ATTN_OUT_WRITE_DONE: begin
                    if (attention_component == 3'd7) begin
                        if (attention_head == 2'd3) begin
                            if (time_index + 4'd1 == run_token_count) begin
                                time_index <= 3'd0;
                                mv_parameter_base <= P_WO;
                                mv_input_base <= MEM_ATTN_OUT;
                                mv_output_base <= MEM_X_MID;
                                mv_residual_base <= MEM_X_IN;
                                mv_rows <= 8'd32;
                                mv_columns <= 8'd32;
                                mv_add_residual <= 1'b1;
                                mv_write_post <= 1'b0;
                                mv_return_state <= ST_WO_DONE;
                                state <= ST_MV_BEGIN;
                            end else begin
                                time_index <= time_index + 3'd1;
                                attention_head <= 2'd0;
                                attention_source <= 3'd0;
                                attention_component <= 3'd0;
                                attention_accumulator <= 64'd0;
                                scratch_address_reg <= MEM_Q +
                                    ({8'd0, time_index + 3'd1} << 5);
                                return_state <= ST_ATTN_SCORE_Q_DONE;
                                state <= ST_SCRATCH_READ_REQUEST;
                            end
                        end else begin
                            attention_head <= attention_head + 2'd1;
                            attention_source <= 3'd0;
                            attention_component <= 3'd0;
                            attention_accumulator <= 64'd0;
                            scratch_address_reg <= MEM_Q +
                                ({8'd0, time_index} << 5) +
                                ({9'd0, attention_head + 2'd1} << 3);
                            return_state <= ST_ATTN_SCORE_Q_DONE;
                            state <= ST_SCRATCH_READ_REQUEST;
                        end
                    end else begin
                        attention_component <= attention_component + 3'd1;
                        attention_source <= 3'd0;
                        attention_accumulator <= 64'd0;
                        scratch_address_reg <= compact_attention_address(
                            time_index, attention_head, 3'd0);
                        return_state <= ST_ATTN_OUT_WEIGHT_DONE;
                        state <= ST_SCRATCH_READ_REQUEST;
                    end
                end

                // Output projection, MLP, logits, and loss.
                ST_WO_DONE: begin
                    rms_input_base <= MEM_X_MID +
                        ({8'd0, time_index} << 5);
                    rms_output_base <= MEM_XN_MLP +
                        ({8'd0, time_index} << 5);
                    rms_scale_address <= MEM_RMS_MLP + time_index;
                    rms_ms_address <= MEM_RMS_MS_MLP + time_index;
                    rms_return_state <= ST_MLP_RMS_DONE;
                    state <= ST_RMS_BEGIN;
                end
                ST_MLP_RMS_DONE: begin
                    mv_parameter_base <= P_FC1;
                    mv_input_base <= MEM_XN_MLP +
                        ({8'd0, time_index} << 5);
                    mv_output_base <= MEM_MLP_PRE +
                        ({6'd0, time_index} << 7);
                    mv_post_base <= MEM_MLP_POST +
                        ({6'd0, time_index} << 7);
                    mv_rows <= 8'd128;
                    mv_columns <= 8'd32;
                    mv_add_residual <= 1'b0;
                    mv_write_post <= 1'b1;
                    mv_return_state <= ST_FC1_DONE;
                    state <= ST_MV_BEGIN;
                end
                ST_FC1_DONE: begin
                    mv_parameter_base <= P_FC2;
                    mv_input_base <= MEM_MLP_POST +
                        ({6'd0, time_index} << 7);
                    mv_output_base <= MEM_X_OUT +
                        ({8'd0, time_index} << 5);
                    mv_residual_base <= MEM_X_MID +
                        ({8'd0, time_index} << 5);
                    mv_rows <= 8'd32;
                    mv_columns <= 8'd128;
                    mv_add_residual <= 1'b1;
                    mv_write_post <= 1'b0;
                    mv_return_state <= ST_FC2_DONE;
                    state <= ST_MV_BEGIN;
                end
                ST_FC2_DONE: begin
                    if (time_index + 4'd1 == run_token_count) begin
                        time_index <= 3'd0;
                        total_loss <= 64'd0;
                        mv_parameter_base <= P_LM;
                        mv_input_base <= MEM_X_OUT;
                        mv_output_base <= MEM_PROBS;
                        mv_rows <= 8'd27;
                        mv_columns <= 8'd32;
                        mv_add_residual <= 1'b0;
                        mv_write_post <= 1'b0;
                        mv_return_state <= ST_LM_DONE;
                        state <= ST_MV_BEGIN;
                    end else begin
                        time_index <= time_index + 3'd1;
                        mv_parameter_base <= P_WO;
                        mv_input_base <= MEM_ATTN_OUT +
                            ({8'd0, time_index + 3'd1} << 5);
                        mv_output_base <= MEM_X_MID +
                            ({8'd0, time_index + 3'd1} << 5);
                        mv_residual_base <= MEM_X_IN +
                            ({8'd0, time_index + 3'd1} << 5);
                        mv_rows <= 8'd32;
                        mv_columns <= 8'd32;
                        mv_add_residual <= 1'b1;
                        mv_write_post <= 1'b0;
                        mv_return_state <= ST_WO_DONE;
                        state <= ST_MV_BEGIN;
                    end
                end
                ST_LM_DONE: begin
                    softmax_base <= MEM_PROBS + (time_index * 5'd27);
                    softmax_length <= 6'd27;
                    softmax_return_state <= ST_LOGIT_SOFTMAX_DONE;
                    state <= ST_SOFTMAX_BEGIN;
                end
                ST_LOGIT_SOFTMAX_DONE: begin
                    scratch_address_reg <= MEM_PROBS +
                        (time_index * 5'd27) +
                        token_at(run_tokens, time_index + 4'd1);
                    return_state <= ST_LOGIT_PROB_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_LOGIT_PROB_DONE: begin
                    probability_value <= (scratch_value < 64'd4)
                        ? 64'd4 : scratch_value;
                    log_input <= (scratch_value < 64'd4)
                        ? 64'd4 : scratch_value;
                    log_return_state <= ST_LOGIT_LOG_DONE;
                    state <= ST_LOG_BEGIN;
                end
                ST_LOGIT_LOG_DONE: begin
                    alu_a_reg <= total_loss;
                    alu_b_reg <= log_result;
                    alu_subtract_reg <= 1'b1;
                    alu_compare_reg <= 1'b0;
                    alu_return_state <= ST_LOSS_ACCUM_DONE;
                    state <= ST_ALU_REQUEST;
                end
                ST_LOSS_ACCUM_DONE: begin
                    total_loss <= alu_result_reg;
                    if (time_index + 4'd1 == run_token_count) begin
                        div_numerator_reg <= alu_result_reg;
                        div_denominator_reg <=
                            {12'd0, run_token_count, 48'd0};
                        div_return_state <= ST_LOSS_DIV_DONE;
                        state <= ST_DIV_REQUEST;
                    end else begin
                        time_index <= time_index + 3'd1;
                        mv_parameter_base <= P_LM;
                        mv_input_base <= MEM_X_OUT +
                            ({8'd0, time_index + 3'd1} << 5);
                        mv_output_base <= MEM_PROBS +
                            ((time_index + 3'd1) * 5'd27);
                        mv_rows <= 8'd27;
                        mv_columns <= 8'd32;
                        mv_add_residual <= 1'b0;
                        mv_write_post <= 1'b0;
                        mv_return_state <= ST_LM_DONE;
                        state <= ST_MV_BEGIN;
                    end
                end
                ST_LOSS_DIV_DONE: begin
                    loss <= div_rsp_result;
                    state <= ST_TOKEN_HASH_BEGIN;
                end

                // Ordered token and activation observers.
                ST_TOKEN_HASH_BEGIN: begin
                    hash_value <= FNV_OFFSET;
                    hash_source <= {60'd0, run_token_count};
                    hash_bytes_remaining <= 4'd4;
                    hash_return_state <= ST_TOKEN_HASH_COUNT_DONE;
                    state <= ST_HASH_REQUEST;
                end
                ST_TOKEN_HASH_COUNT_DONE: begin
                    token_hash_index <= 4'd0;
                    hash_source <= {56'd0, token_at(run_tokens, 4'd0)};
                    hash_bytes_remaining <= 4'd4;
                    hash_return_state <= ST_TOKEN_HASH_WORD_DONE;
                    state <= ST_HASH_REQUEST;
                end
                ST_TOKEN_HASH_WORD_DONE: begin
                    if (token_hash_index == run_token_count) begin
                        tokens_hash <= hash_value;
                        state <= ST_ACT_HASH_BEGIN;
                    end else begin
                        token_hash_index <= token_hash_index + 4'd1;
                        hash_source <= {56'd0, token_at(run_tokens,
                            token_hash_index + 4'd1)};
                        hash_bytes_remaining <= 4'd4;
                        hash_return_state <= ST_TOKEN_HASH_WORD_DONE;
                        state <= ST_HASH_REQUEST;
                    end
                end
                ST_ACT_HASH_BEGIN: begin
                    hash_value <= FNV_OFFSET;
                    activation_hash_segment <= 5'd0;
                    activation_hash_index <= 11'd0;
                    scratch_address_reg <= MEM_EMB;
                    return_state <= ST_ACT_HASH_READ_DONE;
                    state <= ST_SCRATCH_READ_REQUEST;
                end
                ST_ACT_HASH_READ_DONE: begin
                    hash_source <= scratch_value;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_ACT_HASH_WORD_DONE;
                    state <= ST_HASH_REQUEST;
                end
                ST_ACT_HASH_WORD_DONE: begin
                    if (activation_hash_index + 11'd1 ==
                        activation_segment_length) begin
                        if (activation_hash_segment == 5'd19) begin
                            activations_hash <= hash_value;
                            done <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            activation_hash_segment <=
                                activation_hash_segment + 5'd1;
                            activation_hash_index <= 11'd0;
                            scratch_address_reg <=
                                activation_next_segment_base;
                            return_state <= ST_ACT_HASH_READ_DONE;
                            state <= ST_SCRATCH_READ_REQUEST;
                        end
                    end else begin
                        activation_hash_index <=
                            activation_hash_index + 11'd1;
                        scratch_address_reg <= activation_segment_base +
                            activation_hash_index + 13'd1;
                        return_state <= ST_ACT_HASH_READ_DONE;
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
