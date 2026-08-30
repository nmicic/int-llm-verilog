// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Scheduled config-C Adam update. The first pass reads each wide parameter
// before replacing its four 16-bit words with interleaved m/v codes. Narrow
// parameters and packed gradients occupy the remaining state words exactly.
module training_fit_adam (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,
    input  wire [5:0]   zero_based_step,
    input  wire         params_narrow,
    input  wire [63:0]  beta1_pow,
    input  wire [63:0]  beta2_pow,
    input  wire [63:0]  gradient_stores,
    input  wire [63:0]  gradient_saturations,
    input  wire [63:0]  gradient_underflows,

    output logic        state_read_enable,
    output logic        state_write_enable,
    output logic [16:0] state_address,
    output logic [15:0] state_write_data,
    input  wire [15:0]  state_read_data,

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
    output logic [5:0]  div_req_fraction_bits,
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
    output logic [63:0] params_hash,
    output logic [63:0] gradients_hash,
    output logic [63:0] adam_m_hash,
    output logic [63:0] adam_v_hash,
    output logic [63:0] beta1_pow_updated,
    output logic [63:0] beta2_pow_updated,
    output logic [63:0] learning_rate,
    output logic [63:0] p_stores,
    output logic [63:0] g_stores,
    output logic [63:0] m_stores,
    output logic [63:0] v_stores,
    output logic [63:0] p_saturations,
    output logic [63:0] g_saturations,
    output logic [63:0] m_saturations,
    output logic [63:0] v_saturations,
    output logic [63:0] p_underflows,
    output logic [63:0] g_underflows,
    output logic [63:0] m_underflows,
    output logic [63:0] v_underflows,
    output logic [63:0] denom_zero
);
    localparam integer N_PARAMS = 14272;
    localparam logic [13:0] PARAM_LAST = 14'(N_PARAMS - 1);
    localparam logic [16:0] GRADIENT_WORD_BASE = 17'd57088;
    localparam logic [16:0] PARAMETER_WORD_BASE = 17'd64224;

    localparam logic signed [63:0] FP_ONE_LOCAL =
        64'sh0001_0000_0000_0000;
    localparam logic signed [63:0] FP_HALF_LOCAL =
        64'sh0000_8000_0000_0000;
    localparam logic signed [63:0] BETA1 =
        64'sh0000_e666_6666_6666;
    localparam logic signed [63:0] BETA2 =
        64'sh0000_f333_3333_3333;
    localparam logic signed [63:0] ONE_MINUS_BETA1 =
        64'sh0000_1999_9999_999a;
    localparam logic signed [63:0] ONE_MINUS_BETA2 =
        64'sh0000_0ccc_cccc_cccd;
    localparam logic signed [63:0] BASE_LEARNING_RATE =
        64'sh0000_028f_5c28_f5c2;
    localparam logic signed [63:0] EPSILON =
        64'sh0000_0000_002a_f31d;
    localparam logic signed [63:0] SCHEDULE_STEPS =
        64'sh1388_0000_0000_0000;
    // Constant-folded values of training_math_pkg::fp_compute_pi() and
    // training_math_pkg::fp_cordic_gain_value().
    localparam logic signed [63:0] FP_PI_LOCAL =
        64'sh0003_243f_6a88_85a0;
    localparam logic signed [63:0] CORDIC_GAIN =
        64'sh0000_9b74_eda8_435f;
    localparam logic [63:0] FNV_OFFSET_LOCAL =
        64'hcbf2_9ce4_8422_2325;

    localparam logic [2:0] READ_INITIAL = 3'd0;
    localparam logic [2:0] READ_PARAMETER = 3'd1;
    localparam logic [2:0] READ_M = 3'd2;
    localparam logic [2:0] READ_V = 3'd3;
    localparam logic [2:0] READ_GRADIENT = 3'd4;

    typedef enum logic [7:0] {
        ST_IDLE,
        ST_STATE_READ_REQUEST, ST_STATE_READ_CAPTURE, ST_STATE_WRITE,
        ST_MATH_REQUEST, ST_MATH_RESPONSE,
        ST_ALU_REQUEST, ST_ALU_RESPONSE,
        ST_DIV_REQUEST, ST_DIV_RESPONSE,
        ST_HASH_REQUEST, ST_HASH_RESPONSE,

        ST_BETA1_DONE, ST_BETA2_DONE,
        ST_BETA1_CORRECTION_DONE, ST_BETA1_INVERSE_DONE,
        ST_BETA2_CORRECTION_DONE, ST_BETA2_INVERSE_DONE,
        ST_ANGLE_MUL_DONE, ST_ANGLE_DIV_DONE,
        ST_CORDIC_BEGIN, ST_CORDIC_X_DONE,
        ST_CORDIC_Y_DONE, ST_CORDIC_Z_DONE,
        ST_LR_SUM_BEGIN, ST_LR_SUM_DONE,
        ST_LR_HALF_DONE, ST_LR_DONE,

        ST_PARAMETER_BEGIN, ST_PARAMETER_VALUE_DONE,
        ST_M_DONE, ST_V_DONE, ST_GRADIENT_DONE,
        ST_M_BETA_DONE, ST_M_GRADIENT_DONE,
        ST_M_ADD_DONE, ST_M_QUANTIZE,
        ST_V_BETA_DONE, ST_GRADIENT_SQUARE_DONE,
        ST_V_GRADIENT_DONE, ST_V_ADD_DONE, ST_V_QUANTIZE,
        ST_M_HAT_DONE, ST_V_HAT_DONE,
        ST_SQRT_SCAN, ST_SQRT_DIV_DONE, ST_SQRT_ADD_DONE,
        ST_DENOM_BEGIN, ST_DENOM_DONE,
        ST_UPDATE_MUL_DONE, ST_UPDATE_DIV_DONE,
        ST_UPDATE_SUB_DONE, ST_P_QUANTIZE,

        ST_WRITE_M_HIGH_SETUP, ST_WRITE_V_LOW_SETUP,
        ST_WRITE_V_HIGH_SETUP, ST_WRITE_PARAMETER_SETUP,
        ST_WRITE_GRADIENT_SETUP, ST_WRITE_COMPLETE,
        ST_HASH_PARAMETER_BEGIN, ST_HASH_PARAMETER_DONE,
        ST_HASH_GRADIENT_DONE, ST_HASH_M_DONE, ST_HASH_V_DONE,
        ST_FINISH, ST_DONE
    } state_t;

    state_t state;
    state_t memory_return_state;
    state_t math_return_state;
    state_t alu_return_state;
    state_t div_return_state;
    state_t hash_return_state;

    logic run_params_narrow;
    logic [5:0] run_step;
    logic [13:0] parameter_index;
    logic [2:0] read_target;
    logic [1:0] read_limb_index;
    logic [63:0] memory_latch;
    logic [16:0] write_address_reg;
    logic [15:0] write_data_reg;

    logic [63:0] parameter_value;
    logic [63:0] gradient_value;
    logic [15:0] gradient_word;
    logic [63:0] m_value;
    logic [63:0] v_value;
    logic [63:0] m_term;
    logic [63:0] v_term;
    logic [63:0] m_new;
    logic [63:0] v_new;
    logic [31:0] m_code;
    logic [31:0] v_code;
    logic [15:0] p_code;
    logic [63:0] m_reconstructed;
    logic [63:0] v_reconstructed;
    logic [63:0] p_reconstructed;
    logic [63:0] m_hat;
    logic [63:0] v_hat;
    logic [63:0] denominator;
    logic [63:0] update_value;

    logic [2:0] math_op_reg;
    logic [63:0] math_a_reg;
    logic [63:0] math_b_reg;
    logic [63:0] math_result_reg;
    logic [63:0] alu_a_reg;
    logic [63:0] alu_b_reg;
    logic alu_subtract_reg;
    logic [63:0] alu_result_latch;
    logic [63:0] alu_result_reg;
    logic [63:0] div_numerator_reg;
    logic [63:0] div_denominator_reg;
    logic [5:0] div_fraction_bits_reg;
    logic [63:0] div_result_reg;

    logic [63:0] new_beta1_pow;
    logic [63:0] new_beta2_pow;
    logic [63:0] inverse_beta1_correction;
    logic [63:0] inverse_beta2_correction;
    logic [63:0] angle_value;
    logic [63:0] cosine_value;
    logic [63:0] learning_rate_reg;

    logic [63:0] cordic_x;
    logic [63:0] cordic_y;
    logic [63:0] cordic_z;
    logic [63:0] cordic_x_shift;
    logic cordic_positive;
    logic [63:0] cordic_x_next;
    logic [63:0] cordic_y_next;
    logic [5:0] cordic_iteration;

    logic [5:0] sqrt_scan_index;
    logic [2:0] sqrt_iteration;
    logic [63:0] sqrt_root;
    logic [63:0] sqrt_value;

    logic [63:0] params_hash_reg;
    logic [63:0] gradients_hash_reg;
    logic [63:0] adam_m_hash_reg;
    logic [63:0] adam_v_hash_reg;
    logic [63:0] hash_value;
    logic [63:0] hash_source;
    logic [3:0] hash_bytes_remaining;

    wire [63:0] alu_completed_value =
        {alu_rsp_limb, alu_result_latch[47:0]};
    wire [7:0] selected_gradient_code = parameter_index[0]
        ? state_read_data[15:8] : state_read_data[7:0];
    wire signed [63:0] gradient_reconstructed_wire =
        $signed({{56{selected_gradient_code[7]}},
                 selected_gradient_code}) <<< 46;
    wire signed [63:0] gradient_clipped_wire =
        gradient_reconstructed_wire > $signed(FP_ONE_LOCAL)
            ? FP_ONE_LOCAL
            : (gradient_reconstructed_wire < -$signed(FP_ONE_LOCAL)
                ? -$signed(FP_ONE_LOCAL) : gradient_reconstructed_wire);

    wire signed [63:0] m_code_full =
        training_math_pkg::trs_quantize_code($signed(m_new), 24, 32);
    wire signed [63:0] m_unclamped =
        training_math_pkg::trs_round_grid($signed(m_new), 24) >>> 24;
    wire signed [63:0] v_code_full =
        training_math_pkg::trs_quantize_code($signed(v_new), 30, 32);
    wire signed [63:0] v_unclamped =
        training_math_pkg::trs_round_grid($signed(v_new), 18) >>> 18;
    wire signed [63:0] p_code_full =
        training_math_pkg::trs_quantize_code($signed(update_value), 12, 16);
    wire signed [63:0] p_unclamped =
        training_math_pkg::trs_round_grid($signed(update_value), 36) >>> 36;
    wire [63:0] sqrt_candidate = alu_result_reg >> 1;
    wire [63:0] sqrt_selected = (sqrt_candidate < sqrt_root)
        ? sqrt_candidate : sqrt_root;

    function automatic logic signed [63:0] cordic_angle(
        input logic [5:0] index
    );
        begin
            case (index)
                6'd0: cordic_angle = 64'sh0000_c90f_daa2_2168;
                6'd1: cordic_angle = 64'sh0000_76b1_9c15_86ec;
                6'd2: cordic_angle = 64'sh0000_3eb6_ebf2_5902;
                6'd3: cordic_angle = 64'sh0000_1fd5_ba9a_ac30;
                6'd4: cordic_angle = 64'sh0000_0ffa_addb_9680;
                6'd5: cordic_angle = 64'sh0000_07ff_556e_ea5d;
                6'd6: cordic_angle = 64'sh0000_03ff_eaab_776e;
                6'd7: cordic_angle = 64'sh0000_01ff_fd55_5bbc;
                6'd8: cordic_angle = 64'sh0000_00ff_ffaa_aade;
                6'd9: cordic_angle = 64'sh0000_007f_fff5_5557;
                6'd10: cordic_angle = 64'sh0000_003f_fffe_aaab;
                6'd11: cordic_angle = 64'sh0000_001f_ffff_d556;
                6'd12: cordic_angle = 64'sh0000_000f_ffff_faab;
                6'd13: cordic_angle = 64'sh0000_0007_ffff_ff56;
                6'd14: cordic_angle = 64'sh0000_0003_ffff_ffeb;
                6'd15: cordic_angle = 64'sh0000_0001_ffff_fffe;
                default: cordic_angle = $signed(FP_ONE_LOCAL) >>> index;
            endcase
        end
    endfunction

    always_comb begin
        state_read_enable = state == ST_STATE_READ_REQUEST;
        state_write_enable = state == ST_STATE_WRITE;
        state_address = write_address_reg;
        if (!state_write_enable) begin
            case (read_target)
                READ_INITIAL: state_address =
                    ({3'd0, parameter_index} << 2) + read_limb_index;
                READ_PARAMETER: state_address = PARAMETER_WORD_BASE +
                    parameter_index;
                READ_M: state_address =
                    ({3'd0, parameter_index} << 2) + read_limb_index;
                READ_V: state_address =
                    ({3'd0, parameter_index} << 2) + 17'd2 +
                    read_limb_index;
                default: state_address = GRADIENT_WORD_BASE +
                    (parameter_index >> 1);
            endcase
        end
        state_write_data = write_data_reg;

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
        div_req_fraction_bits = div_fraction_bits_reg;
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
            run_params_narrow <= 1'b0;
            run_step <= 6'd0;
            parameter_index <= 14'd0;
            read_target <= READ_INITIAL;
            read_limb_index <= 2'd0;
            memory_latch <= 64'd0;
            write_address_reg <= 17'd0;
            write_data_reg <= 16'd0;
            parameter_value <= 64'd0;
            gradient_value <= 64'd0;
            gradient_word <= 16'd0;
            m_value <= 64'd0;
            v_value <= 64'd0;
            m_term <= 64'd0;
            v_term <= 64'd0;
            m_new <= 64'd0;
            v_new <= 64'd0;
            m_code <= 32'd0;
            v_code <= 32'd0;
            p_code <= 16'd0;
            m_reconstructed <= 64'd0;
            v_reconstructed <= 64'd0;
            p_reconstructed <= 64'd0;
            m_hat <= 64'd0;
            v_hat <= 64'd0;
            denominator <= 64'd0;
            update_value <= 64'd0;
            math_op_reg <= 3'd1;
            math_a_reg <= 64'd0;
            math_b_reg <= 64'd0;
            math_result_reg <= 64'd0;
            alu_a_reg <= 64'd0;
            alu_b_reg <= 64'd0;
            alu_subtract_reg <= 1'b0;
            alu_result_latch <= 64'd0;
            alu_result_reg <= 64'd0;
            div_numerator_reg <= 64'd0;
            div_denominator_reg <= FP_ONE_LOCAL;
            div_fraction_bits_reg <= 6'd48;
            div_result_reg <= 64'd0;
            new_beta1_pow <= FP_ONE_LOCAL;
            new_beta2_pow <= FP_ONE_LOCAL;
            inverse_beta1_correction <= 64'd0;
            inverse_beta2_correction <= 64'd0;
            angle_value <= 64'd0;
            cosine_value <= 64'd0;
            learning_rate_reg <= 64'd0;
            cordic_x <= 64'd0;
            cordic_y <= 64'd0;
            cordic_z <= 64'd0;
            cordic_x_shift <= 64'd0;
            cordic_positive <= 1'b0;
            cordic_x_next <= 64'd0;
            cordic_y_next <= 64'd0;
            cordic_iteration <= 6'd0;
            sqrt_scan_index <= 6'd0;
            sqrt_iteration <= 3'd0;
            sqrt_root <= 64'd0;
            sqrt_value <= 64'd0;
            params_hash_reg <= FNV_OFFSET_LOCAL;
            gradients_hash_reg <= FNV_OFFSET_LOCAL;
            adam_m_hash_reg <= FNV_OFFSET_LOCAL;
            adam_v_hash_reg <= FNV_OFFSET_LOCAL;
            hash_value <= FNV_OFFSET_LOCAL;
            hash_source <= 64'd0;
            hash_bytes_remaining <= 4'd0;
            done <= 1'b0;
            error <= 1'b0;
            params_hash <= 64'd0;
            gradients_hash <= 64'd0;
            adam_m_hash <= 64'd0;
            adam_v_hash <= 64'd0;
            beta1_pow_updated <= FP_ONE_LOCAL;
            beta2_pow_updated <= FP_ONE_LOCAL;
            learning_rate <= 64'd0;
            p_stores <= 64'd0;
            g_stores <= 64'd0;
            m_stores <= 64'd0;
            v_stores <= 64'd0;
            p_saturations <= 64'd0;
            g_saturations <= 64'd0;
            m_saturations <= 64'd0;
            v_saturations <= 64'd0;
            p_underflows <= 64'd0;
            g_underflows <= 64'd0;
            m_underflows <= 64'd0;
            v_underflows <= 64'd0;
            denom_zero <= 64'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    done <= 1'b0;
                    if (start_valid && start_ready) begin
                        run_params_narrow <= params_narrow;
                        run_step <= zero_based_step;
                        parameter_index <= 14'd0;
                        params_hash_reg <= FNV_OFFSET_LOCAL;
                        gradients_hash_reg <= FNV_OFFSET_LOCAL;
                        adam_m_hash_reg <= FNV_OFFSET_LOCAL;
                        adam_v_hash_reg <= FNV_OFFSET_LOCAL;
                        error <= 1'b0;
                        g_stores <= gradient_stores;
                        g_saturations <= gradient_saturations;
                        g_underflows <= gradient_underflows;
                        math_op_reg <= 3'd1;
                        math_a_reg <= beta1_pow;
                        math_b_reg <= BETA1;
                        math_return_state <= ST_BETA1_DONE;
                        state <= ST_MATH_REQUEST;
                    end
                end

                ST_STATE_READ_REQUEST: state <= ST_STATE_READ_CAPTURE;
                ST_STATE_READ_CAPTURE: begin
                    case (read_target)
                        READ_INITIAL: begin
                            case (read_limb_index)
                                2'd0: memory_latch[15:0] <= state_read_data;
                                2'd1: memory_latch[31:16] <= state_read_data;
                                2'd2: memory_latch[47:32] <= state_read_data;
                                default: memory_latch[63:48] <= state_read_data;
                            endcase
                            if (read_limb_index == 2'd3) begin
                                parameter_value <= {state_read_data,
                                    memory_latch[47:0]};
                                state <= memory_return_state;
                            end else begin
                                read_limb_index <= read_limb_index + 2'd1;
                                state <= ST_STATE_READ_REQUEST;
                            end
                        end
                        READ_PARAMETER: begin
                            parameter_value <= $unsigned($signed({
                                {48{state_read_data[15]}}, state_read_data
                            }) <<< 36);
                            state <= memory_return_state;
                        end
                        READ_M: begin
                            if (read_limb_index == 2'd0) begin
                                memory_latch[15:0] <= state_read_data;
                                read_limb_index <= 2'd1;
                                state <= ST_STATE_READ_REQUEST;
                            end else begin
                                m_value <= $unsigned($signed({
                                    {32{state_read_data[15]}}, state_read_data,
                                    memory_latch[15:0]
                                }) <<< 24);
                                state <= memory_return_state;
                            end
                        end
                        READ_V: begin
                            if (read_limb_index == 2'd0) begin
                                memory_latch[15:0] <= state_read_data;
                                read_limb_index <= 2'd1;
                                state <= ST_STATE_READ_REQUEST;
                            end else begin
                                v_value <= $unsigned($signed({
                                    {32{state_read_data[15]}}, state_read_data,
                                    memory_latch[15:0]
                                }) <<< 18);
                                state <= memory_return_state;
                            end
                        end
                        default: begin
                            gradient_word <= state_read_data;
                            gradient_value <= gradient_clipped_wire;
                            state <= memory_return_state;
                        end
                    endcase
                end
                ST_STATE_WRITE: state <= memory_return_state;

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

                ST_BETA1_DONE: begin
                    new_beta1_pow <= math_result_reg;
                    math_op_reg <= 3'd1;
                    math_a_reg <= beta2_pow;
                    math_b_reg <= BETA2;
                    math_return_state <= ST_BETA2_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_BETA2_DONE: begin
                    new_beta2_pow <= math_result_reg;
                    alu_a_reg <= FP_ONE_LOCAL;
                    alu_b_reg <= new_beta1_pow;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_BETA1_CORRECTION_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_BETA1_CORRECTION_DONE: begin
                    div_numerator_reg <= FP_ONE_LOCAL;
                    div_denominator_reg <= alu_result_reg;
                    div_fraction_bits_reg <= 6'd48;
                    div_return_state <= ST_BETA1_INVERSE_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_BETA1_INVERSE_DONE: begin
                    inverse_beta1_correction <= div_result_reg;
                    alu_a_reg <= FP_ONE_LOCAL;
                    alu_b_reg <= new_beta2_pow;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_BETA2_CORRECTION_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_BETA2_CORRECTION_DONE: begin
                    div_numerator_reg <= FP_ONE_LOCAL;
                    div_denominator_reg <= alu_result_reg;
                    div_fraction_bits_reg <= 6'd48;
                    div_return_state <= ST_BETA2_INVERSE_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_BETA2_INVERSE_DONE: begin
                    inverse_beta2_correction <= div_result_reg;
                    math_op_reg <= 3'd1;
                    math_a_reg <= FP_PI_LOCAL;
                    math_b_reg <= {10'd0, run_step, 48'd0};
                    math_return_state <= ST_ANGLE_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_ANGLE_MUL_DONE: begin
                    div_numerator_reg <= math_result_reg;
                    div_denominator_reg <= SCHEDULE_STEPS;
                    div_fraction_bits_reg <= 6'd48;
                    div_return_state <= ST_ANGLE_DIV_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_ANGLE_DIV_DONE: begin
                    angle_value <= div_result_reg;
                    cordic_x <= CORDIC_GAIN;
                    cordic_y <= 64'd0;
                    cordic_z <= div_result_reg;
                    cordic_iteration <= 6'd0;
                    state <= ST_CORDIC_BEGIN;
                end

                ST_CORDIC_BEGIN: begin
                    cordic_x_shift <= $signed(cordic_x) >>>
                        cordic_iteration;
                    cordic_positive <= !cordic_z[63];
                    alu_a_reg <= cordic_x;
                    alu_b_reg <= $signed(cordic_y) >>> cordic_iteration;
                    alu_subtract_reg <= !cordic_z[63];
                    alu_return_state <= ST_CORDIC_X_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_CORDIC_X_DONE: begin
                    cordic_x_next <= alu_result_reg;
                    alu_a_reg <= cordic_y;
                    alu_b_reg <= cordic_x_shift;
                    alu_subtract_reg <= !cordic_positive;
                    alu_return_state <= ST_CORDIC_Y_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_CORDIC_Y_DONE: begin
                    cordic_y_next <= alu_result_reg;
                    alu_a_reg <= cordic_z;
                    alu_b_reg <= cordic_angle(cordic_iteration);
                    alu_subtract_reg <= cordic_positive;
                    alu_return_state <= ST_CORDIC_Z_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_CORDIC_Z_DONE: begin
                    cordic_x <= cordic_x_next;
                    cordic_y <= cordic_y_next;
                    cordic_z <= alu_result_reg;
                    if (cordic_iteration == 6'd47) begin
                        cosine_value <= cordic_x_next;
                        state <= ST_LR_SUM_BEGIN;
                    end else begin
                        cordic_iteration <= cordic_iteration + 6'd1;
                        state <= ST_CORDIC_BEGIN;
                    end
                end

                ST_LR_SUM_BEGIN: begin
                    alu_a_reg <= FP_ONE_LOCAL;
                    alu_b_reg <= cosine_value;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_LR_SUM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_LR_SUM_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= FP_HALF_LOCAL;
                    math_b_reg <= alu_result_reg;
                    math_return_state <= ST_LR_HALF_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_LR_HALF_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= BASE_LEARNING_RATE;
                    math_b_reg <= math_result_reg;
                    math_return_state <= ST_LR_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_LR_DONE: begin
                    learning_rate_reg <= math_result_reg;
                    parameter_index <= 14'd0;
                    state <= ST_PARAMETER_BEGIN;
                end

                ST_PARAMETER_BEGIN: begin
                    parameter_value <= 64'd0;
                    gradient_value <= 64'd0;
                    m_value <= 64'd0;
                    v_value <= 64'd0;
                    memory_latch <= 64'd0;
                    read_limb_index <= 2'd0;
                    read_target <= run_params_narrow
                        ? READ_PARAMETER : READ_INITIAL;
                    memory_return_state <= ST_PARAMETER_VALUE_DONE;
                    state <= ST_STATE_READ_REQUEST;
                end

                ST_PARAMETER_VALUE_DONE: begin
                    memory_latch <= 64'd0;
                    read_limb_index <= 2'd0;
                    if (run_params_narrow) begin
                        read_target <= READ_M;
                        memory_return_state <= ST_M_DONE;
                    end else begin
                        read_target <= READ_GRADIENT;
                        memory_return_state <= ST_GRADIENT_DONE;
                    end
                    state <= ST_STATE_READ_REQUEST;
                end

                ST_M_DONE: begin
                    memory_latch <= 64'd0;
                    read_limb_index <= 2'd0;
                    read_target <= READ_V;
                    memory_return_state <= ST_V_DONE;
                    state <= ST_STATE_READ_REQUEST;
                end

                ST_V_DONE: begin
                    read_limb_index <= 2'd0;
                    read_target <= READ_GRADIENT;
                    memory_return_state <= ST_GRADIENT_DONE;
                    state <= ST_STATE_READ_REQUEST;
                end

                ST_GRADIENT_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= BETA1;
                    math_b_reg <= m_value;
                    math_return_state <= ST_M_BETA_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_M_BETA_DONE: begin
                    m_term <= math_result_reg;
                    math_op_reg <= 3'd1;
                    math_a_reg <= ONE_MINUS_BETA1;
                    math_b_reg <= gradient_value;
                    math_return_state <= ST_M_GRADIENT_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_M_GRADIENT_DONE: begin
                    alu_a_reg <= m_term;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_M_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_M_ADD_DONE: begin
                    m_new <= alu_result_reg;
                    state <= ST_M_QUANTIZE;
                end

                ST_M_QUANTIZE: begin
                    m_code <= m_code_full[31:0];
                    m_reconstructed <= $unsigned(m_code_full <<< 24);
                    m_stores <= m_stores + 64'd1;
                    if (m_code_full != m_unclamped)
                        m_saturations <= m_saturations + 64'd1;
                    if ((m_code_full == 64'sd0) && (m_new != 64'd0))
                        m_underflows <= m_underflows + 64'd1;
                    math_op_reg <= 3'd1;
                    math_a_reg <= BETA2;
                    math_b_reg <= v_value;
                    math_return_state <= ST_V_BETA_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_V_BETA_DONE: begin
                    v_term <= math_result_reg;
                    math_op_reg <= 3'd1;
                    math_a_reg <= gradient_value;
                    math_b_reg <= gradient_value;
                    math_return_state <= ST_GRADIENT_SQUARE_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_GRADIENT_SQUARE_DONE: begin
                    math_op_reg <= 3'd1;
                    math_a_reg <= ONE_MINUS_BETA2;
                    math_b_reg <= math_result_reg;
                    math_return_state <= ST_V_GRADIENT_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_V_GRADIENT_DONE: begin
                    alu_a_reg <= v_term;
                    alu_b_reg <= math_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_V_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_V_ADD_DONE: begin
                    v_new <= alu_result_reg;
                    state <= ST_V_QUANTIZE;
                end

                ST_V_QUANTIZE: begin
                    v_code <= v_code_full[31:0];
                    v_reconstructed <= $unsigned(v_code_full <<< 18);
                    v_stores <= v_stores + 64'd1;
                    if (v_code_full != v_unclamped)
                        v_saturations <= v_saturations + 64'd1;
                    if ((v_code_full == 64'sd0) && (v_new != 64'd0))
                        v_underflows <= v_underflows + 64'd1;
                    math_op_reg <= 3'd1;
                    math_a_reg <= m_code_full <<< 24;
                    math_b_reg <= inverse_beta1_correction;
                    math_return_state <= ST_M_HAT_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_M_HAT_DONE: begin
                    m_hat <= math_result_reg;
                    math_op_reg <= 3'd1;
                    math_a_reg <= v_reconstructed;
                    math_b_reg <= inverse_beta2_correction;
                    math_return_state <= ST_V_HAT_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_V_HAT_DONE: begin
                    v_hat <= math_result_reg;
                    if ($signed(math_result_reg) <= 0) begin
                        sqrt_value <= 64'd0;
                        state <= ST_DENOM_BEGIN;
                    end else begin
                        sqrt_scan_index <= 6'd63;
                        state <= ST_SQRT_SCAN;
                    end
                end

                ST_SQRT_SCAN: begin
                    if (v_hat[sqrt_scan_index]) begin
                        sqrt_root <= 64'd1 <<
                            (({1'b0, sqrt_scan_index} + 7'd2) >> 1);
                        sqrt_iteration <= 3'd0;
                        div_numerator_reg <= v_hat;
                        div_denominator_reg <= 64'd1 <<
                            (({1'b0, sqrt_scan_index} + 7'd2) >> 1);
                        div_fraction_bits_reg <= 6'd0;
                        div_return_state <= ST_SQRT_DIV_DONE;
                        state <= ST_DIV_REQUEST;
                    end else if (sqrt_scan_index == 6'd0) begin
                        sqrt_value <= 64'd0;
                        state <= ST_DENOM_BEGIN;
                    end else begin
                        sqrt_scan_index <= sqrt_scan_index - 6'd1;
                    end
                end

                ST_SQRT_DIV_DONE: begin
                    alu_a_reg <= sqrt_root;
                    alu_b_reg <= div_result_reg;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_SQRT_ADD_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_SQRT_ADD_DONE: begin
                    if (sqrt_iteration == 3'd4) begin
                        sqrt_value <= sqrt_selected << 24;
                        state <= ST_DENOM_BEGIN;
                    end else begin
                        sqrt_root <= sqrt_selected;
                        sqrt_iteration <= sqrt_iteration + 3'd1;
                        div_numerator_reg <= v_hat;
                        div_denominator_reg <= sqrt_selected;
                        div_fraction_bits_reg <= 6'd0;
                        div_return_state <= ST_SQRT_DIV_DONE;
                        state <= ST_DIV_REQUEST;
                    end
                end

                ST_DENOM_BEGIN: begin
                    alu_a_reg <= sqrt_value;
                    alu_b_reg <= EPSILON;
                    alu_subtract_reg <= 1'b0;
                    alu_return_state <= ST_DENOM_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_DENOM_DONE: begin
                    if (alu_result_reg == 64'd0) begin
                        denominator <= 64'd1;
                        denom_zero <= denom_zero + 64'd1;
                    end else begin
                        denominator <= alu_result_reg;
                    end
                    math_op_reg <= 3'd1;
                    math_a_reg <= learning_rate_reg;
                    math_b_reg <= m_hat;
                    math_return_state <= ST_UPDATE_MUL_DONE;
                    state <= ST_MATH_REQUEST;
                end

                ST_UPDATE_MUL_DONE: begin
                    div_numerator_reg <= math_result_reg;
                    div_denominator_reg <= denominator;
                    div_fraction_bits_reg <= 6'd48;
                    div_return_state <= ST_UPDATE_DIV_DONE;
                    state <= ST_DIV_REQUEST;
                end

                ST_UPDATE_DIV_DONE: begin
                    alu_a_reg <= parameter_value;
                    alu_b_reg <= div_result_reg;
                    alu_subtract_reg <= 1'b1;
                    alu_return_state <= ST_UPDATE_SUB_DONE;
                    state <= ST_ALU_REQUEST;
                end

                ST_UPDATE_SUB_DONE: begin
                    update_value <= alu_result_reg;
                    state <= ST_P_QUANTIZE;
                end

                ST_P_QUANTIZE: begin
                    p_code <= p_code_full[15:0];
                    p_reconstructed <= $unsigned(p_code_full <<< 36);
                    p_stores <= p_stores + 64'd1;
                    if (p_code_full != p_unclamped)
                        p_saturations <= p_saturations + 64'd1;
                    if ((p_code_full == 64'sd0) &&
                        (update_value != 64'd0))
                        p_underflows <= p_underflows + 64'd1;
                    write_address_reg <=
                        ({3'd0, parameter_index} << 2);
                    write_data_reg <= m_code[15:0];
                    memory_return_state <= ST_WRITE_M_HIGH_SETUP;
                    state <= ST_STATE_WRITE;
                end

                ST_WRITE_M_HIGH_SETUP: begin
                    write_address_reg <=
                        ({3'd0, parameter_index} << 2) + 17'd1;
                    write_data_reg <= m_code[31:16];
                    memory_return_state <= ST_WRITE_V_LOW_SETUP;
                    state <= ST_STATE_WRITE;
                end

                ST_WRITE_V_LOW_SETUP: begin
                    write_address_reg <=
                        ({3'd0, parameter_index} << 2) + 17'd2;
                    write_data_reg <= v_code[15:0];
                    memory_return_state <= ST_WRITE_V_HIGH_SETUP;
                    state <= ST_STATE_WRITE;
                end

                ST_WRITE_V_HIGH_SETUP: begin
                    write_address_reg <=
                        ({3'd0, parameter_index} << 2) + 17'd3;
                    write_data_reg <= v_code[31:16];
                    memory_return_state <= ST_WRITE_PARAMETER_SETUP;
                    state <= ST_STATE_WRITE;
                end

                ST_WRITE_PARAMETER_SETUP: begin
                    write_address_reg <= PARAMETER_WORD_BASE +
                        parameter_index;
                    write_data_reg <= p_code;
                    memory_return_state <= ST_WRITE_GRADIENT_SETUP;
                    state <= ST_STATE_WRITE;
                end

                ST_WRITE_GRADIENT_SETUP: begin
                    write_address_reg <= GRADIENT_WORD_BASE +
                        (parameter_index >> 1);
                    write_data_reg <= parameter_index[0]
                        ? {8'd0, gradient_word[7:0]}
                        : {gradient_word[15:8], 8'd0};
                    memory_return_state <= ST_WRITE_COMPLETE;
                    state <= ST_STATE_WRITE;
                end

                ST_WRITE_COMPLETE: state <= ST_HASH_PARAMETER_BEGIN;

                ST_HASH_PARAMETER_BEGIN: begin
                    hash_value <= params_hash_reg;
                    hash_source <= p_reconstructed;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_HASH_PARAMETER_DONE;
                    state <= ST_HASH_REQUEST;
                end

                ST_HASH_PARAMETER_DONE: begin
                    params_hash_reg <= hash_value;
                    hash_value <= gradients_hash_reg;
                    hash_source <= 64'd0;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_HASH_GRADIENT_DONE;
                    state <= ST_HASH_REQUEST;
                end

                ST_HASH_GRADIENT_DONE: begin
                    gradients_hash_reg <= hash_value;
                    hash_value <= adam_m_hash_reg;
                    hash_source <= m_reconstructed;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_HASH_M_DONE;
                    state <= ST_HASH_REQUEST;
                end

                ST_HASH_M_DONE: begin
                    adam_m_hash_reg <= hash_value;
                    hash_value <= adam_v_hash_reg;
                    hash_source <= v_reconstructed;
                    hash_bytes_remaining <= 4'd8;
                    hash_return_state <= ST_HASH_V_DONE;
                    state <= ST_HASH_REQUEST;
                end

                ST_HASH_V_DONE: begin
                    adam_v_hash_reg <= hash_value;
                    if (parameter_index == PARAM_LAST) begin
                        state <= ST_FINISH;
                    end else begin
                        parameter_index <= parameter_index + 14'd1;
                        state <= ST_PARAMETER_BEGIN;
                    end
                end

                ST_FINISH: begin
                    params_hash <= params_hash_reg;
                    gradients_hash <= gradients_hash_reg;
                    adam_m_hash <= adam_m_hash_reg;
                    adam_v_hash <= adam_v_hash_reg;
                    beta1_pow_updated <= new_beta1_pow;
                    beta2_pow_updated <= new_beta2_pow;
                    learning_rate <= learning_rate_reg;
                    state <= ST_DONE;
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
