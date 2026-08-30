// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Synthesizable config-C training scheduler. The explicit FSM implements the
// complete memory shell and a bounded parse, shuffle, initialization,
// teacher-forced forward/backward, Adam, and completion schedule. All steps
// reuse the same shared ports and narrowed state representation.
module training_fit_core (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,
    input  wire [5:0]   stop_after,

    output wire         corpus_req_valid,
    input  wire         corpus_req_ready,
    output wire [17:0]  corpus_req_addr,
    input  wire         corpus_rsp_valid,
    output wire         corpus_rsp_ready,
    input  wire [7:0]   corpus_rsp_data,

    output logic        event_valid,
    input  wire         event_ready,
    output logic [2:0]  event_stage,
    output logic [6:0]  event_ordinal,
    output logic [5:0]  event_step,
    output logic [63:0] event_hash,
    output logic [63:0] event_state_hash,
    output logic [63:0] event_dataset_hash,
    output logic [63:0] event_tokenizer_hash,
    output logic [63:0] event_tokens_hash,
    output logic [63:0] event_params_hash,
    output logic [63:0] event_gradients_hash,
    output logic [63:0] event_adam_m_hash,
    output logic [63:0] event_adam_v_hash,
    output logic [63:0] event_activations_hash,
    output logic [63:0] event_backward_hash,
    output logic [63:0] event_rng_state,
    output logic [63:0] event_beta1_pow,
    output logic [63:0] event_beta2_pow,
    output logic [63:0] event_loss,
    output logic [63:0] event_learning_rate,
    output logic [63:0] event_p_stores,
    output logic [63:0] event_g_stores,
    output logic [63:0] event_m_stores,
    output logic [63:0] event_v_stores,
    output logic [63:0] event_p_saturations,
    output logic [63:0] event_g_saturations,
    output logic [63:0] event_m_saturations,
    output logic [63:0] event_v_saturations,
    output logic [63:0] event_p_underflows,
    output logic [63:0] event_g_underflows,
    output logic [63:0] event_m_underflows,
    output logic [63:0] event_v_underflows,
    output logic [63:0] event_denom_zero,

    output logic        busy,
    output logic        done,
    output logic        error,
    output logic [31:0] cycle_count
);
    localparam integer STATE_WORDS = 78496;
    localparam integer SCRATCH_WORDS = 6144;
    localparam integer N_PARAMS = 14272;
    localparam logic [13:0] PARAM_LAST = 14'(N_PARAMS - 1);
    localparam logic [16:0] STATE_LAST = 17'(STATE_WORDS - 1);
    localparam logic [12:0] SCRATCH_LAST = 13'(SCRATCH_WORDS - 1);
    localparam logic [63:0] FNV_OFFSET = 64'hcbf2_9ce4_8422_2325;
    localparam logic [63:0] FP_ONE = 64'h0001_0000_0000_0000;
    localparam logic [63:0] FP_SIX = 64'h0006_0000_0000_0000;
    localparam logic [63:0] FP_EIGHT = 64'h0008_0000_0000_0000;
    localparam logic [63:0] FP_STDDEV = 64'h0000_051e_b851_eb85;

    localparam logic [13:0] P_WO = 14'd5056;
    localparam logic [13:0] P_FC1 = 14'd6080;
    localparam logic [13:0] P_FC2 = 14'd10176;

    localparam logic [2:0] EVENT_DATASET_PARSED = 3'd0;
    localparam logic [2:0] EVENT_DATASET_SHUFFLED = 3'd1;
    localparam logic [2:0] EVENT_INITIALIZED = 3'd2;
    localparam logic [2:0] EVENT_FORWARD = 3'd3;
    localparam logic [2:0] EVENT_BACKWARD = 3'd4;
    localparam logic [2:0] EVENT_ADAM = 3'd5;
    localparam logic [2:0] EVENT_COMPLETE = 3'd6;

    typedef enum logic [5:0] {
        ST_IDLE,
        ST_MATH_REQUEST,
        ST_MATH_RESPONSE,
        ST_ALU_REQUEST,
        ST_ALU_RESPONSE,
        ST_CLEAR_STATE,
        ST_CLEAR_SCRATCH,
        ST_MEMORY_READ_REQUEST,
        ST_MEMORY_READ_CAPTURE,
        ST_DATASET_START,
        ST_DATASET_WAIT,
        ST_OBSERVER_SELECT,
        ST_OBSERVER_REQUEST,
        ST_OBSERVER_RESPONSE,
        ST_OBSERVER_WORD_DONE,
        ST_EVENT_EMIT,
        ST_INIT_BEGIN,
        ST_INIT_RNG_REQUEST,
        ST_INIT_RNG_RESPONSE,
        ST_INIT_SUM_ALU_REQUEST,
        ST_INIT_SUM_ALU_RESPONSE,
        ST_INIT_Z_ALU_REQUEST,
        ST_INIT_Z_ALU_RESPONSE,
        ST_INIT_MATH_REQUEST,
        ST_INIT_MATH_RESPONSE,
        ST_INIT_STORE,
        ST_INIT_ATTN_REQUEST,
        ST_INIT_ATTN_RESPONSE,
        ST_INIT_HASH_READ_REQUEST,
        ST_INIT_HASH_READ_CAPTURE,
        ST_INIT_HASH_REQUEST,
        ST_INIT_HASH_RESPONSE,
        ST_INIT_EVENT_SETUP,
        ST_DOC_LOOKUP,
        ST_DOC_CORPUS_REQUEST,
        ST_DOC_CORPUS_RESPONSE,
        ST_CHAR_LOOKUP,
        ST_FORWARD_START,
        ST_FORWARD_WAIT,
        ST_FORWARD_EVENT_SETUP,
        ST_BACKWARD_START,
        ST_BACKWARD_WAIT,
        ST_BACKWARD_EVENT_SETUP,
        ST_ADAM_START,
        ST_ADAM_WAIT,
        ST_ADAM_EVENT_SETUP,
        ST_COMPLETE_EVENT_SETUP,
        ST_DONE
    } state_t;

    state_t state;
    logic [5:0] stop_after_latched;
    logic [5:0] step_index;
    wire [6:0] step_ordinal_offset = {step_index, 1'b0} +
        {1'b0, step_index};
    logic [63:0] math_operand;
    logic [16:0] state_cursor;
    logic [12:0] scratch_cursor;
    logic params_narrow;

    logic [13:0] init_param_index;
    logic [3:0] init_draw_index;
    logic [1:0] init_limb_index;
    logic [13:0] init_hash_word_index;
    logic init_hash_zeros;
    logic [63:0] gaussian_sum;
    logic [63:0] generated_parameter;
    logic [63:0] parameter_read_latch;
    logic [63:0] attn_scale;
    logic [63:0] beta1_pow_reg;
    logic [63:0] beta2_pow_reg;
    logic [63:0] last_loss_reg;
    logic [63:0] last_learning_rate_reg;
    logic [63:0] dataset_hash_reg;
    logic [63:0] tokenizer_hash_reg;
    logic [63:0] rng_state_reg;

    logic [7:0] tokens [0:8];
    logic [3:0] token_count;
    logic [17:0] document_offset;
    logic [7:0] document_length;
    logic [7:0] document_bytes_to_read;
    logic [7:0] document_byte_index;
    logic [7:0] document_char_latch;
    integer reset_token_index;
    wire [71:0] tokens_flat = {
        tokens[8], tokens[7], tokens[6], tokens[5], tokens[4],
        tokens[3], tokens[2], tokens[1], tokens[0]
    };

    logic state_read_enable;
    logic [16:0] state_address;
    logic [15:0] state_read_data;
    logic state_write_enable;
    logic [15:0] state_write_data;
    logic scratch_read_enable;
    logic [63:0] scratch_read_data;
    logic scratch_write_enable;
    wire forward_owner = (state == ST_FORWARD_START) ||
        (state == ST_FORWARD_WAIT);
    wire backward_owner = (state == ST_BACKWARD_START) ||
        (state == ST_BACKWARD_WAIT);
    wire adam_owner = (state == ST_ADAM_START) ||
        (state == ST_ADAM_WAIT);
    wire forward_state_read_enable;
    wire [16:0] forward_state_read_address;
    wire forward_scratch_read_enable;
    wire [12:0] forward_scratch_address;
    wire forward_scratch_write_enable;
    wire [63:0] forward_scratch_write_data;
    wire backward_state_read_enable;
    wire backward_state_write_enable;
    wire [16:0] backward_state_address;
    wire [15:0] backward_state_write_data;
    wire backward_scratch_read_enable;
    wire backward_scratch_write_enable;
    wire [12:0] backward_scratch_address;
    wire [63:0] backward_scratch_write_data;
    wire adam_state_read_enable;
    wire adam_state_write_enable;
    wire [16:0] adam_state_address;
    wire [15:0] adam_state_write_data;

    training_fit_sdp_ram #(
        .WIDTH(16),
        .DEPTH(STATE_WORDS),
        .ADDR_WIDTH(17)
    ) state_store (
        .clk(clk),
        .read_enable(forward_owner ? forward_state_read_enable
            : (backward_owner ? backward_state_read_enable
                : (adam_owner ? adam_state_read_enable
                              : state_read_enable))),
        .read_address(forward_owner ? forward_state_read_address
            : (backward_owner ? backward_state_address
                : (adam_owner ? adam_state_address : state_address))),
        .read_data(state_read_data),
        .write_enable(backward_owner ? backward_state_write_enable
            : (adam_owner ? adam_state_write_enable : state_write_enable)),
        .write_address(backward_owner ? backward_state_address
            : (adam_owner ? adam_state_address : state_address)),
        .write_data(backward_owner ? backward_state_write_data
            : (adam_owner ? adam_state_write_data : state_write_data))
    );

    training_fit_wide_sdp_ram #(
        .DEPTH(SCRATCH_WORDS),
        .ADDR_WIDTH(13)
    ) scratch_store (
        .clk(clk),
        .read_enable(forward_owner ? forward_scratch_read_enable
            : (backward_owner ? backward_scratch_read_enable
                              : scratch_read_enable)),
        .read_address(forward_owner ? forward_scratch_address
            : (backward_owner ? backward_scratch_address
                              : scratch_cursor)),
        .read_data(scratch_read_data),
        .write_enable(forward_owner ? forward_scratch_write_enable
            : (backward_owner ? backward_scratch_write_enable
                              : scratch_write_enable)),
        .write_address(forward_owner ? forward_scratch_address
            : (backward_owner ? backward_scratch_address
                              : scratch_cursor)),
        .write_data(forward_owner ? forward_scratch_write_data
            : (backward_owner ? backward_scratch_write_data : 64'd0))
    );

    logic math_req_valid;
    wire math_req_ready;
    wire math_rsp_valid;
    wire [63:0] math_rsp_result;
    logic [2:0] math_req_op;
    logic [63:0] math_req_a;
    logic [63:0] math_req_b;
    wire forward_math_req_valid;
    wire [2:0] forward_math_req_op;
    wire [63:0] forward_math_req_a;
    wire [63:0] forward_math_req_b;
    wire backward_math_req_valid;
    wire [2:0] backward_math_req_op;
    wire [63:0] backward_math_req_a;
    wire [63:0] backward_math_req_b;
    wire adam_math_req_valid;
    wire [2:0] adam_math_req_op;
    wire [63:0] adam_math_req_a;
    wire [63:0] adam_math_req_b;

    fixed_math_engine math_lane (
        .clk(clk),
        .rst_n(rst_n),
        .req_valid(forward_owner ? forward_math_req_valid
            : (backward_owner ? backward_math_req_valid
                : (adam_owner ? adam_math_req_valid : math_req_valid))),
        .req_ready(math_req_ready),
        .req_op(forward_owner ? forward_math_req_op
            : (backward_owner ? backward_math_req_op
                : (adam_owner ? adam_math_req_op : math_req_op))),
        .req_a(forward_owner ? forward_math_req_a
            : (backward_owner ? backward_math_req_a
                : (adam_owner ? adam_math_req_a : math_req_a))),
        .req_b(forward_owner ? forward_math_req_b
            : (backward_owner ? backward_math_req_b
                : (adam_owner ? adam_math_req_b : math_req_b))),
        .rsp_valid(math_rsp_valid),
        .rsp_ready(1'b1),
        .rsp_result(math_rsp_result)
    );

    logic alu_req_valid;
    wire alu_req_ready;
    wire alu_rsp_valid;
    wire [15:0] alu_rsp_limb;
    wire [1:0] alu_rsp_limb_index;
    wire alu_rsp_last;
    wire alu_rsp_greater;
    logic [15:0] expected_alu_limb;
    logic [63:0] alu_req_a;
    logic [63:0] alu_req_b;
    logic alu_req_subtract;
    logic [63:0] alu_result_latch;
    wire forward_alu_req_valid;
    wire [63:0] forward_alu_req_a;
    wire [63:0] forward_alu_req_b;
    wire forward_alu_req_subtract;
    wire forward_alu_req_compare;
    wire [63:0] forward_alu_req_compare_value;
    wire backward_alu_req_valid;
    wire [63:0] backward_alu_req_a;
    wire [63:0] backward_alu_req_b;
    wire backward_alu_req_subtract;
    wire adam_alu_req_valid;
    wire [63:0] adam_alu_req_a;
    wire [63:0] adam_alu_req_b;
    wire adam_alu_req_subtract;
    wire [63:0] alu_completed_value =
        {alu_rsp_limb, alu_result_latch[47:0]};

    wide_alu_serial alu_lane (
        .clk(clk),
        .rst_n(rst_n),
        .req_valid(forward_owner ? forward_alu_req_valid
            : (backward_owner ? backward_alu_req_valid
                : (adam_owner ? adam_alu_req_valid : alu_req_valid))),
        .req_ready(alu_req_ready),
        .req_a(forward_owner ? forward_alu_req_a
            : (backward_owner ? backward_alu_req_a
                : (adam_owner ? adam_alu_req_a : alu_req_a))),
        .req_b(forward_owner ? forward_alu_req_b
            : (backward_owner ? backward_alu_req_b
                : (adam_owner ? adam_alu_req_b : alu_req_b))),
        .req_subtract(forward_owner ? forward_alu_req_subtract
            : (backward_owner ? backward_alu_req_subtract
                : (adam_owner ? adam_alu_req_subtract
                              : alu_req_subtract))),
        .req_compare(forward_owner ? forward_alu_req_compare : 1'b0),
        .req_compare_value(forward_owner
            ? forward_alu_req_compare_value : 64'd0),
        .rsp_valid(alu_rsp_valid),
        .rsp_ready(1'b1),
        .rsp_limb(alu_rsp_limb),
        .rsp_limb_index(alu_rsp_limb_index),
        .rsp_last(alu_rsp_last),
        .rsp_greater(alu_rsp_greater)
    );

    wire forward_div_req_valid;
    wire forward_div_req_ready;
    wire [63:0] forward_div_req_numerator;
    wire [63:0] forward_div_req_denominator;
    wire forward_div_rsp_valid;
    wire forward_div_rsp_ready;
    wire backward_div_req_valid;
    wire backward_div_req_ready;
    wire [63:0] backward_div_req_numerator;
    wire [63:0] backward_div_req_denominator;
    wire backward_div_rsp_valid;
    wire backward_div_rsp_ready;
    wire adam_div_req_valid;
    wire adam_div_req_ready;
    wire [63:0] adam_div_req_numerator;
    wire [63:0] adam_div_req_denominator;
    wire [5:0] adam_div_req_fraction_bits;
    wire adam_div_rsp_valid;
    wire adam_div_rsp_ready;
    wire divider_req_ready;
    wire divider_rsp_valid;
    wire [63:0] divider_rsp_result;

    assign forward_div_req_ready = forward_owner && divider_req_ready;
    assign backward_div_req_ready = backward_owner && divider_req_ready;
    assign adam_div_req_ready = adam_owner && divider_req_ready;
    assign forward_div_rsp_valid = forward_owner && divider_rsp_valid;
    assign backward_div_rsp_valid = backward_owner && divider_rsp_valid;
    assign adam_div_rsp_valid = adam_owner && divider_rsp_valid;

    training_signed_divider training_divider (
        .clk(clk),
        .rst_n(rst_n),
        .req_valid(forward_owner ? forward_div_req_valid
            : (backward_owner ? backward_div_req_valid
                : (adam_owner ? adam_div_req_valid : 1'b0))),
        .req_ready(divider_req_ready),
        .req_numerator(forward_owner ? forward_div_req_numerator
            : (backward_owner ? backward_div_req_numerator
                              : adam_div_req_numerator)),
        .req_denominator(forward_owner ? forward_div_req_denominator
            : (backward_owner ? backward_div_req_denominator
                              : adam_div_req_denominator)),
        .req_fraction_bits(adam_owner
            ? adam_div_req_fraction_bits : 6'd48),
        .rsp_valid(divider_rsp_valid),
        .rsp_ready(forward_owner ? forward_div_rsp_ready
            : (backward_owner ? backward_div_rsp_ready
                : (adam_owner ? adam_div_rsp_ready : 1'b1))),
        .rsp_result(divider_rsp_result)
    );

    logic rng_req_valid;
    wire rng_req_ready;
    wire rng_rsp_valid;
    wire [63:0] rng_rsp_result;
    wire [63:0] rng_rsp_aux;

    integer_primitives rng_lane (
        .clk(clk),
        .rst_n(rst_n),
        .req_valid(rng_req_valid),
        .req_ready(rng_req_ready),
        .req_op(3'd5),
        .req_a(rng_state_reg),
        .req_b(64'd0),
        .req_shift(6'd0),
        .rsp_valid(rng_rsp_valid),
        .rsp_ready(1'b1),
        .rsp_result(rng_rsp_result),
        .rsp_aux(rng_rsp_aux)
    );

    logic dataset_start_valid;
    wire dataset_start_ready;
    wire dataset_event_valid;
    logic dataset_event_ready;
    wire dataset_event_shuffled;
    wire [63:0] dataset_event_dataset_hash;
    wire [63:0] dataset_event_tokenizer_hash;
    wire [63:0] dataset_event_rng_state;
    wire dataset_done;
    wire dataset_error;
    wire [15:0] dataset_document_count;
    wire [7:0] dataset_tokenizer_count;
    wire [7:0] dataset_bos_token;
    wire dataset_lookup_ready;
    wire [17:0] dataset_lookup_offset;
    wire [7:0] dataset_lookup_length;
    wire [7:0] dataset_char_token;
    wire dataset_fnv_req_valid;
    wire dataset_fnv_req_ready;
    wire [63:0] dataset_fnv_req_hash;
    wire [7:0] dataset_fnv_req_byte;
    wire dataset_fnv_rsp_valid;
    wire dataset_fnv_rsp_ready;
    wire dataset_corpus_req_valid;
    wire dataset_corpus_req_ready;
    wire [17:0] dataset_corpus_req_addr;
    wire dataset_corpus_rsp_valid;
    wire dataset_corpus_rsp_ready;
    logic dataset_lookup_valid;
    logic [7:0] dataset_lookup_char;

    training_fit_dataset_frontend dataset (
        .clk(clk),
        .rst_n(rst_n),
        .start_valid(dataset_start_valid),
        .start_ready(dataset_start_ready),
        .corpus_req_valid(dataset_corpus_req_valid),
        .corpus_req_ready(dataset_corpus_req_ready),
        .corpus_req_addr(dataset_corpus_req_addr),
        .corpus_rsp_valid(dataset_corpus_rsp_valid),
        .corpus_rsp_ready(dataset_corpus_rsp_ready),
        .corpus_rsp_data(corpus_rsp_data),
        .fnv_req_valid(dataset_fnv_req_valid),
        .fnv_req_ready(dataset_fnv_req_ready),
        .fnv_req_hash(dataset_fnv_req_hash),
        .fnv_req_byte(dataset_fnv_req_byte),
        .fnv_rsp_valid(dataset_fnv_rsp_valid),
        .fnv_rsp_ready(dataset_fnv_rsp_ready),
        .fnv_rsp_limb(observer_rsp_limb),
        .fnv_rsp_limb_index(observer_rsp_limb_index),
        .fnv_rsp_last(observer_rsp_last),
        .event_valid(dataset_event_valid),
        .event_ready(dataset_event_ready),
        .event_shuffled(dataset_event_shuffled),
        .event_dataset_hash(dataset_event_dataset_hash),
        .event_tokenizer_hash(dataset_event_tokenizer_hash),
        .event_rng_state(dataset_event_rng_state),
        .lookup_valid(dataset_lookup_valid),
        .lookup_ready(dataset_lookup_ready),
        .lookup_position({10'd0, step_index}),
        .lookup_offset(dataset_lookup_offset),
        .lookup_length(dataset_lookup_length),
        .char_lookup(dataset_lookup_char),
        .char_token(dataset_char_token),
        .done(dataset_done),
        .error(dataset_error),
        .document_count(dataset_document_count),
        .tokenizer_count(dataset_tokenizer_count),
        .bos_token(dataset_bos_token)
    );

    logic observer_req_valid;
    wire observer_req_ready;
    wire observer_rsp_valid;
    wire [15:0] observer_rsp_limb;
    wire [1:0] observer_rsp_limb_index;
    wire observer_rsp_last;
    wire hash_engine_req_ready;
    wire hash_engine_rsp_valid;
    wire hash_engine_rsp_ready;
    wire dataset_hash_owner = state == ST_DATASET_WAIT;
    wire forward_fnv_req_valid;
    wire forward_fnv_req_ready;
    wire [63:0] forward_fnv_req_hash;
    wire [7:0] forward_fnv_req_byte;
    wire forward_fnv_rsp_valid;
    wire forward_fnv_rsp_ready;
    wire backward_fnv_req_valid;
    wire backward_fnv_req_ready;
    wire [63:0] backward_fnv_req_hash;
    wire [7:0] backward_fnv_req_byte;
    wire backward_fnv_rsp_valid;
    wire backward_fnv_rsp_ready;
    wire adam_fnv_req_valid;
    wire adam_fnv_req_ready;
    wire [63:0] adam_fnv_req_hash;
    wire [7:0] adam_fnv_req_byte;
    wire adam_fnv_rsp_valid;
    wire adam_fnv_rsp_ready;
    logic [63:0] observer_hash;
    logic [63:0] observer_source;
    logic [3:0] observer_bytes_remaining;
    logic observer_event_phase;
    logic [3:0] observer_word_index;
    logic [63:0] selected_observer_word;
    wire [63:0] observer_completed_hash =
        {observer_rsp_limb, observer_hash[47:0]};

    assign dataset_fnv_req_ready = dataset_hash_owner &&
        hash_engine_req_ready;
    assign forward_fnv_req_ready = forward_owner &&
        hash_engine_req_ready;
    assign backward_fnv_req_ready = backward_owner &&
        hash_engine_req_ready;
    assign adam_fnv_req_ready = adam_owner && hash_engine_req_ready;
    assign observer_req_ready = !dataset_hash_owner && !forward_owner &&
        !backward_owner && !adam_owner && hash_engine_req_ready;
    assign dataset_fnv_rsp_valid = dataset_hash_owner &&
        hash_engine_rsp_valid;
    assign forward_fnv_rsp_valid = forward_owner &&
        hash_engine_rsp_valid;
    assign backward_fnv_rsp_valid = backward_owner &&
        hash_engine_rsp_valid;
    assign adam_fnv_rsp_valid = adam_owner && hash_engine_rsp_valid;
    assign observer_rsp_valid = !dataset_hash_owner && !forward_owner &&
        !backward_owner && !adam_owner && hash_engine_rsp_valid;
    assign hash_engine_rsp_ready = dataset_hash_owner
        ? dataset_fnv_rsp_ready
        : (forward_owner ? forward_fnv_rsp_ready
            : (backward_owner ? backward_fnv_rsp_ready
                : (adam_owner ? adam_fnv_rsp_ready : 1'b1)));

    fnv1a_byte observer (
        .clk(clk),
        .rst_n(rst_n),
        .req_valid(dataset_hash_owner ? dataset_fnv_req_valid
            : (forward_owner ? forward_fnv_req_valid
                : (backward_owner ? backward_fnv_req_valid
                    : (adam_owner ? adam_fnv_req_valid
                                  : observer_req_valid)))),
        .req_ready(hash_engine_req_ready),
        .req_hash(dataset_hash_owner ? dataset_fnv_req_hash
            : (forward_owner ? forward_fnv_req_hash
                : (backward_owner ? backward_fnv_req_hash
                    : (adam_owner ? adam_fnv_req_hash
                                  : observer_hash)))),
        .req_byte(dataset_hash_owner ? dataset_fnv_req_byte
            : (forward_owner ? forward_fnv_req_byte
                : (backward_owner ? backward_fnv_req_byte
                    : (adam_owner ? adam_fnv_req_byte
                                  : observer_source[7:0])))),
        .rsp_valid(hash_engine_rsp_valid),
        .rsp_ready(hash_engine_rsp_ready),
        .rsp_limb(observer_rsp_limb),
        .rsp_limb_index(observer_rsp_limb_index),
        .rsp_last(observer_rsp_last)
    );

    wire forward_start_ready;
    wire forward_done;
    wire forward_error;
    wire [63:0] forward_loss;
    wire [63:0] forward_tokens_hash;
    wire [63:0] forward_activations_hash;

    training_fit_forward forward_scheduler (
        .clk(clk),
        .rst_n(rst_n),
        .start_valid(state == ST_FORWARD_START),
        .start_ready(forward_start_ready),
        .token_count(token_count),
        .tokens_flat(tokens_flat),
        .params_narrow(params_narrow),
        .attn_scale(attn_scale),
        .state_read_enable(forward_state_read_enable),
        .state_read_address(forward_state_read_address),
        .state_read_data(state_read_data),
        .scratch_read_enable(forward_scratch_read_enable),
        .scratch_address(forward_scratch_address),
        .scratch_read_data(scratch_read_data),
        .scratch_write_enable(forward_scratch_write_enable),
        .scratch_write_data(forward_scratch_write_data),
        .math_req_valid(forward_math_req_valid),
        .math_req_ready(forward_owner && math_req_ready),
        .math_req_op(forward_math_req_op),
        .math_req_a(forward_math_req_a),
        .math_req_b(forward_math_req_b),
        .math_rsp_valid(forward_owner && math_rsp_valid),
        .math_rsp_result(math_rsp_result),
        .alu_req_valid(forward_alu_req_valid),
        .alu_req_ready(forward_owner && alu_req_ready),
        .alu_req_a(forward_alu_req_a),
        .alu_req_b(forward_alu_req_b),
        .alu_req_subtract(forward_alu_req_subtract),
        .alu_req_compare(forward_alu_req_compare),
        .alu_req_compare_value(forward_alu_req_compare_value),
        .alu_rsp_valid(forward_owner && alu_rsp_valid),
        .alu_rsp_limb(alu_rsp_limb),
        .alu_rsp_limb_index(alu_rsp_limb_index),
        .alu_rsp_last(alu_rsp_last),
        .alu_rsp_greater(alu_rsp_greater),
        .div_req_valid(forward_div_req_valid),
        .div_req_ready(forward_div_req_ready),
        .div_req_numerator(forward_div_req_numerator),
        .div_req_denominator(forward_div_req_denominator),
        .div_rsp_valid(forward_div_rsp_valid),
        .div_rsp_ready(forward_div_rsp_ready),
        .div_rsp_result(divider_rsp_result),
        .fnv_req_valid(forward_fnv_req_valid),
        .fnv_req_ready(forward_fnv_req_ready),
        .fnv_req_hash(forward_fnv_req_hash),
        .fnv_req_byte(forward_fnv_req_byte),
        .fnv_rsp_valid(forward_fnv_rsp_valid),
        .fnv_rsp_ready(forward_fnv_rsp_ready),
        .fnv_rsp_limb(observer_rsp_limb),
        .fnv_rsp_limb_index(observer_rsp_limb_index),
        .fnv_rsp_last(observer_rsp_last),
        .done(forward_done),
        .error(forward_error),
        .loss(forward_loss),
        .tokens_hash(forward_tokens_hash),
        .activations_hash(forward_activations_hash)
    );

    wire backward_start_ready;
    wire backward_done;
    wire backward_error;
    wire [63:0] backward_gradients_hash;
    wire [63:0] backward_state_hash_value;
    wire [63:0] backward_gradient_stores_shadow;
    wire [63:0] backward_gradient_saturations_shadow;
    wire [63:0] backward_gradient_underflows_shadow;

    training_fit_backward backward_scheduler (
        .clk(clk),
        .rst_n(rst_n),
        .start_valid(state == ST_BACKWARD_START),
        .start_ready(backward_start_ready),
        .token_count(token_count),
        .tokens_flat(tokens_flat),
        .params_narrow(params_narrow),
        .attn_scale(attn_scale),
        .state_read_enable(backward_state_read_enable),
        .state_write_enable(backward_state_write_enable),
        .state_address(backward_state_address),
        .state_write_data(backward_state_write_data),
        .state_read_data(state_read_data),
        .scratch_read_enable(backward_scratch_read_enable),
        .scratch_write_enable(backward_scratch_write_enable),
        .scratch_address(backward_scratch_address),
        .scratch_write_data(backward_scratch_write_data),
        .scratch_read_data(scratch_read_data),
        .math_req_valid(backward_math_req_valid),
        .math_req_ready(backward_owner && math_req_ready),
        .math_req_op(backward_math_req_op),
        .math_req_a(backward_math_req_a),
        .math_req_b(backward_math_req_b),
        .math_rsp_valid(backward_owner && math_rsp_valid),
        .math_rsp_result(math_rsp_result),
        .alu_req_valid(backward_alu_req_valid),
        .alu_req_ready(backward_owner && alu_req_ready),
        .alu_req_a(backward_alu_req_a),
        .alu_req_b(backward_alu_req_b),
        .alu_req_subtract(backward_alu_req_subtract),
        .alu_rsp_valid(backward_owner && alu_rsp_valid),
        .alu_rsp_limb(alu_rsp_limb),
        .alu_rsp_limb_index(alu_rsp_limb_index),
        .alu_rsp_last(alu_rsp_last),
        .div_req_valid(backward_div_req_valid),
        .div_req_ready(backward_div_req_ready),
        .div_req_numerator(backward_div_req_numerator),
        .div_req_denominator(backward_div_req_denominator),
        .div_rsp_valid(backward_div_rsp_valid),
        .div_rsp_ready(backward_div_rsp_ready),
        .div_rsp_result(divider_rsp_result),
        .fnv_req_valid(backward_fnv_req_valid),
        .fnv_req_ready(backward_fnv_req_ready),
        .fnv_req_hash(backward_fnv_req_hash),
        .fnv_req_byte(backward_fnv_req_byte),
        .fnv_rsp_valid(backward_fnv_rsp_valid),
        .fnv_rsp_ready(backward_fnv_rsp_ready),
        .fnv_rsp_limb(observer_rsp_limb),
        .fnv_rsp_limb_index(observer_rsp_limb_index),
        .fnv_rsp_last(observer_rsp_last),
        .done(backward_done),
        .error(backward_error),
        .gradients_hash(backward_gradients_hash),
        .backward_hash(backward_state_hash_value),
        .gradient_stores_shadow(backward_gradient_stores_shadow),
        .gradient_saturations_shadow(
            backward_gradient_saturations_shadow),
        .gradient_underflows_shadow(
            backward_gradient_underflows_shadow)
    );

    wire adam_start_ready;
    wire adam_done;
    wire adam_error;
    wire [63:0] adam_params_hash;
    wire [63:0] adam_gradients_hash;
    wire [63:0] adam_m_hash_value;
    wire [63:0] adam_v_hash_value;
    wire [63:0] adam_beta1_pow;
    wire [63:0] adam_beta2_pow;
    wire [63:0] adam_learning_rate;
    wire [63:0] adam_p_stores;
    wire [63:0] adam_g_stores;
    wire [63:0] adam_m_stores;
    wire [63:0] adam_v_stores;
    wire [63:0] adam_p_saturations;
    wire [63:0] adam_g_saturations;
    wire [63:0] adam_m_saturations;
    wire [63:0] adam_v_saturations;
    wire [63:0] adam_p_underflows;
    wire [63:0] adam_g_underflows;
    wire [63:0] adam_m_underflows;
    wire [63:0] adam_v_underflows;
    wire [63:0] adam_denom_zero;

    training_fit_adam adam_scheduler (
        .clk(clk),
        .rst_n(rst_n),
        .start_valid(state == ST_ADAM_START),
        .start_ready(adam_start_ready),
        .zero_based_step(step_index),
        .params_narrow(params_narrow),
        .beta1_pow(beta1_pow_reg),
        .beta2_pow(beta2_pow_reg),
        .gradient_stores(backward_gradient_stores_shadow),
        .gradient_saturations(backward_gradient_saturations_shadow),
        .gradient_underflows(backward_gradient_underflows_shadow),
        .state_read_enable(adam_state_read_enable),
        .state_write_enable(adam_state_write_enable),
        .state_address(adam_state_address),
        .state_write_data(adam_state_write_data),
        .state_read_data(state_read_data),
        .math_req_valid(adam_math_req_valid),
        .math_req_ready(adam_owner && math_req_ready),
        .math_req_op(adam_math_req_op),
        .math_req_a(adam_math_req_a),
        .math_req_b(adam_math_req_b),
        .math_rsp_valid(adam_owner && math_rsp_valid),
        .math_rsp_result(math_rsp_result),
        .alu_req_valid(adam_alu_req_valid),
        .alu_req_ready(adam_owner && alu_req_ready),
        .alu_req_a(adam_alu_req_a),
        .alu_req_b(adam_alu_req_b),
        .alu_req_subtract(adam_alu_req_subtract),
        .alu_rsp_valid(adam_owner && alu_rsp_valid),
        .alu_rsp_limb(alu_rsp_limb),
        .alu_rsp_limb_index(alu_rsp_limb_index),
        .alu_rsp_last(alu_rsp_last),
        .div_req_valid(adam_div_req_valid),
        .div_req_ready(adam_div_req_ready),
        .div_req_numerator(adam_div_req_numerator),
        .div_req_denominator(adam_div_req_denominator),
        .div_req_fraction_bits(adam_div_req_fraction_bits),
        .div_rsp_valid(adam_div_rsp_valid),
        .div_rsp_ready(adam_div_rsp_ready),
        .div_rsp_result(divider_rsp_result),
        .fnv_req_valid(adam_fnv_req_valid),
        .fnv_req_ready(adam_fnv_req_ready),
        .fnv_req_hash(adam_fnv_req_hash),
        .fnv_req_byte(adam_fnv_req_byte),
        .fnv_rsp_valid(adam_fnv_rsp_valid),
        .fnv_rsp_ready(adam_fnv_rsp_ready),
        .fnv_rsp_limb(observer_rsp_limb),
        .fnv_rsp_limb_index(observer_rsp_limb_index),
        .fnv_rsp_last(observer_rsp_last),
        .done(adam_done),
        .error(adam_error),
        .params_hash(adam_params_hash),
        .gradients_hash(adam_gradients_hash),
        .adam_m_hash(adam_m_hash_value),
        .adam_v_hash(adam_v_hash_value),
        .beta1_pow_updated(adam_beta1_pow),
        .beta2_pow_updated(adam_beta2_pow),
        .learning_rate(adam_learning_rate),
        .p_stores(adam_p_stores),
        .g_stores(adam_g_stores),
        .m_stores(adam_m_stores),
        .v_stores(adam_v_stores),
        .p_saturations(adam_p_saturations),
        .g_saturations(adam_g_saturations),
        .m_saturations(adam_m_saturations),
        .v_saturations(adam_v_saturations),
        .p_underflows(adam_p_underflows),
        .g_underflows(adam_g_underflows),
        .m_underflows(adam_m_underflows),
        .v_underflows(adam_v_underflows),
        .denom_zero(adam_denom_zero)
    );

    wire document_corpus_owner = (state == ST_DOC_CORPUS_REQUEST) ||
        (state == ST_DOC_CORPUS_RESPONSE);
    assign dataset_corpus_req_ready = !document_corpus_owner &&
        corpus_req_ready;
    assign dataset_corpus_rsp_valid = !document_corpus_owner &&
        corpus_rsp_valid;
    assign corpus_req_valid = document_corpus_owner
        ? (state == ST_DOC_CORPUS_REQUEST) : dataset_corpus_req_valid;
    assign corpus_req_addr = document_corpus_owner
        ? document_offset + document_byte_index : dataset_corpus_req_addr;
    assign corpus_rsp_ready = document_corpus_owner
        ? (state == ST_DOC_CORPUS_RESPONSE) : dataset_corpus_rsp_ready;

    assign start_ready = (state == ST_IDLE) && dataset_start_ready;

    always_comb begin
        state_address = state_cursor;
        state_write_data = 16'd0;
        state_read_enable = (state == ST_MEMORY_READ_REQUEST) ||
            (state == ST_INIT_HASH_READ_REQUEST);
        state_write_enable = (state == ST_CLEAR_STATE) ||
            (state == ST_INIT_STORE);
        if ((state == ST_INIT_STORE) ||
            (state == ST_INIT_HASH_READ_REQUEST)) begin
            state_address = {1'b0, init_param_index, init_limb_index};
        end
        if (state == ST_INIT_STORE) begin
            case (init_limb_index)
                2'd0: state_write_data = generated_parameter[15:0];
                2'd1: state_write_data = generated_parameter[31:16];
                2'd2: state_write_data = generated_parameter[47:32];
                default: state_write_data = generated_parameter[63:48];
            endcase
        end
        scratch_read_enable = state == ST_MEMORY_READ_REQUEST;
        scratch_write_enable = state == ST_CLEAR_SCRATCH;

        math_req_valid = (state == ST_MATH_REQUEST) ||
            (state == ST_INIT_MATH_REQUEST) ||
            (state == ST_INIT_ATTN_REQUEST);
        alu_req_valid = (state == ST_ALU_REQUEST) ||
            (state == ST_INIT_SUM_ALU_REQUEST) ||
            (state == ST_INIT_Z_ALU_REQUEST);
        rng_req_valid = state == ST_INIT_RNG_REQUEST;
        dataset_start_valid = state == ST_DATASET_START;
        dataset_event_ready = state == ST_DATASET_WAIT;
        dataset_lookup_valid = (state == ST_DOC_LOOKUP) ||
            (state == ST_CHAR_LOOKUP);
        dataset_lookup_char = document_char_latch;
        observer_req_valid = (state == ST_OBSERVER_REQUEST) ||
            (state == ST_INIT_HASH_REQUEST);

        case (alu_rsp_limb_index)
            2'd0: expected_alu_limb = alu_req_a[15:0];
            2'd1: expected_alu_limb = alu_req_a[31:16];
            2'd2: expected_alu_limb = alu_req_a[47:32];
            default: expected_alu_limb = alu_req_a[63:48];
        endcase

        selected_observer_word = 64'd0;
        if (!observer_event_phase) begin
            case (observer_word_index)
                4'd0: selected_observer_word = event_params_hash;
                4'd1: selected_observer_word = event_gradients_hash;
                4'd2: selected_observer_word = event_adam_m_hash;
                4'd3: selected_observer_word = event_adam_v_hash;
                4'd4: selected_observer_word = event_rng_state;
                4'd5: selected_observer_word = event_beta1_pow;
                4'd6: selected_observer_word = event_beta2_pow;
                4'd7: selected_observer_word = event_loss;
                default: selected_observer_word = event_learning_rate;
            endcase
        end else begin
            case (observer_word_index)
                4'd0: selected_observer_word = event_state_hash;
                4'd1: selected_observer_word = event_dataset_hash;
                4'd2: selected_observer_word = event_tokenizer_hash;
                4'd3: selected_observer_word = event_tokens_hash;
                4'd4: selected_observer_word = event_activations_hash;
                default: selected_observer_word = event_backward_hash;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            stop_after_latched <= 6'd0;
            step_index <= 6'd0;
            math_operand <= 64'd0;
            state_cursor <= 17'd0;
            scratch_cursor <= 13'd0;
            params_narrow <= 1'b0;
            init_param_index <= 14'd0;
            init_draw_index <= 4'd0;
            init_limb_index <= 2'd0;
            init_hash_word_index <= 14'd0;
            init_hash_zeros <= 1'b0;
            gaussian_sum <= 64'd0;
            generated_parameter <= 64'd0;
            parameter_read_latch <= 64'd0;
            attn_scale <= 64'd0;
            beta1_pow_reg <= FP_ONE;
            beta2_pow_reg <= FP_ONE;
            last_loss_reg <= 64'd0;
            last_learning_rate_reg <= 64'd0;
            dataset_hash_reg <= 64'd0;
            tokenizer_hash_reg <= 64'd0;
            rng_state_reg <= 64'd42;
            token_count <= 4'd0;
            document_offset <= 18'd0;
            document_length <= 8'd0;
            document_bytes_to_read <= 8'd0;
            document_byte_index <= 8'd0;
            document_char_latch <= 8'd0;
            for (reset_token_index = 0; reset_token_index < 9;
                 reset_token_index = reset_token_index + 1)
                tokens[reset_token_index] <= 8'd0;
            math_req_op <= 3'd1;
            math_req_a <= 64'd0;
            math_req_b <= FP_ONE;
            alu_req_a <= 64'd0;
            alu_req_b <= 64'd0;
            alu_req_subtract <= 1'b0;
            alu_result_latch <= 64'd0;
            observer_hash <= FNV_OFFSET;
            observer_source <= 64'd0;
            observer_bytes_remaining <= 4'd0;
            observer_event_phase <= 1'b0;
            observer_word_index <= 4'd0;
            event_valid <= 1'b0;
            event_stage <= EVENT_DATASET_PARSED;
            event_ordinal <= 7'd0;
            event_step <= 6'd0;
            event_hash <= 64'd0;
            event_state_hash <= 64'd0;
            event_dataset_hash <= 64'd0;
            event_tokenizer_hash <= 64'd0;
            event_tokens_hash <= 64'd0;
            event_params_hash <= 64'd0;
            event_gradients_hash <= 64'd0;
            event_adam_m_hash <= 64'd0;
            event_adam_v_hash <= 64'd0;
            event_activations_hash <= 64'd0;
            event_backward_hash <= 64'd0;
            event_rng_state <= 64'd0;
            event_beta1_pow <= 64'd0;
            event_beta2_pow <= 64'd0;
            event_loss <= 64'd0;
            event_learning_rate <= 64'd0;
            event_p_stores <= 64'd0;
            event_g_stores <= 64'd0;
            event_m_stores <= 64'd0;
            event_v_stores <= 64'd0;
            event_p_saturations <= 64'd0;
            event_g_saturations <= 64'd0;
            event_m_saturations <= 64'd0;
            event_v_saturations <= 64'd0;
            event_p_underflows <= 64'd0;
            event_g_underflows <= 64'd0;
            event_m_underflows <= 64'd0;
            event_v_underflows <= 64'd0;
            event_denom_zero <= 64'd0;
            busy <= 1'b0;
            done <= 1'b0;
            error <= 1'b0;
            cycle_count <= 32'd0;
        end else begin
            if (busy)
                cycle_count <= cycle_count + 32'd1;
            if (dataset_error)
                error <= 1'b1;

            case (state)
                ST_IDLE: begin
                    event_valid <= 1'b0;
                    busy <= 1'b0;
                    done <= 1'b0;
                    if (start_valid && start_ready) begin
                        if ((stop_after == 6'd0) ||
                            (stop_after > 6'd32)) begin
                            error <= 1'b1;
                        end else begin
                            stop_after_latched <= stop_after;
                            step_index <= 6'd0;
                            math_operand <= {10'd0, stop_after, 48'd0};
                            math_req_op <= 3'd1;
                            math_req_a <= {10'd0, stop_after, 48'd0};
                            math_req_b <= FP_ONE;
                            busy <= 1'b1;
                            error <= 1'b0;
                            cycle_count <= 32'd0;
                            state <= ST_MATH_REQUEST;
                        end
                    end
                end

                ST_MATH_REQUEST: begin
                    if (math_req_valid && math_req_ready)
                        state <= ST_MATH_RESPONSE;
                end

                ST_MATH_RESPONSE: begin
                    if (math_rsp_valid) begin
                        if (math_rsp_result != math_operand)
                            error <= 1'b1;
                        alu_req_a <= math_operand;
                        alu_req_b <= 64'd0;
                        alu_req_subtract <= 1'b0;
                        state <= ST_ALU_REQUEST;
                    end
                end

                ST_ALU_REQUEST: begin
                    if (alu_req_valid && alu_req_ready)
                        state <= ST_ALU_RESPONSE;
                end

                ST_ALU_RESPONSE: begin
                    if (alu_rsp_valid) begin
                        if ((alu_rsp_limb != expected_alu_limb) ||
                            alu_rsp_greater)
                            error <= 1'b1;
                        if (alu_rsp_last) begin
                            state_cursor <= 17'd0;
                            state <= ST_CLEAR_STATE;
                        end
                    end
                end

                ST_CLEAR_STATE: begin
                    if (state_cursor == STATE_LAST) begin
                        scratch_cursor <= 13'd0;
                        state <= ST_CLEAR_SCRATCH;
                    end else begin
                        state_cursor <= state_cursor + 17'd1;
                    end
                end

                ST_CLEAR_SCRATCH: begin
                    if (scratch_cursor == SCRATCH_LAST) begin
                        state_cursor <= 17'd0;
                        scratch_cursor <= 13'd0;
                        state <= ST_MEMORY_READ_REQUEST;
                    end else begin
                        scratch_cursor <= scratch_cursor + 13'd1;
                    end
                end

                ST_MEMORY_READ_REQUEST:
                    state <= ST_MEMORY_READ_CAPTURE;

                ST_MEMORY_READ_CAPTURE: begin
                    if ((state_read_data != 16'd0) ||
                        (scratch_read_data != 64'd0))
                        error <= 1'b1;
                    state <= ST_DATASET_START;
                end

                ST_DATASET_START: begin
                    if (dataset_start_valid && dataset_start_ready)
                        state <= ST_DATASET_WAIT;
                end

                ST_DATASET_WAIT: begin
                    if (dataset_event_valid && dataset_event_ready) begin
                        event_stage <= dataset_event_shuffled
                            ? EVENT_DATASET_SHUFFLED : EVENT_DATASET_PARSED;
                        event_ordinal <= dataset_event_shuffled ? 7'd1 : 7'd0;
                        event_step <= 6'd0;
                        event_dataset_hash <= dataset_event_dataset_hash;
                        event_tokenizer_hash <= dataset_event_tokenizer_hash;
                        event_rng_state <= dataset_event_rng_state;
                        event_tokens_hash <= 64'd0;
                        event_params_hash <= 64'd0;
                        event_gradients_hash <= 64'd0;
                        event_adam_m_hash <= 64'd0;
                        event_adam_v_hash <= 64'd0;
                        event_activations_hash <= 64'd0;
                        event_backward_hash <= 64'd0;
                        event_beta1_pow <= 64'd0;
                        event_beta2_pow <= 64'd0;
                        event_loss <= 64'd0;
                        event_learning_rate <= 64'd0;
                        observer_hash <= FNV_OFFSET;
                        observer_event_phase <= 1'b0;
                        observer_word_index <= 4'd0;
                        state <= ST_OBSERVER_SELECT;
                    end
                end

                ST_OBSERVER_SELECT: begin
                    observer_source <= selected_observer_word;
                    observer_bytes_remaining <= 4'd8;
                    state <= ST_OBSERVER_REQUEST;
                end

                ST_OBSERVER_REQUEST: begin
                    if (observer_req_valid && observer_req_ready)
                        state <= ST_OBSERVER_RESPONSE;
                end

                ST_OBSERVER_RESPONSE: begin
                    if (observer_rsp_valid) begin
                        case (observer_rsp_limb_index)
                            2'd0: observer_hash[15:0] <= observer_rsp_limb;
                            2'd1: observer_hash[31:16] <= observer_rsp_limb;
                            2'd2: observer_hash[47:32] <= observer_rsp_limb;
                            default: observer_hash[63:48] <= observer_rsp_limb;
                        endcase
                        if (observer_rsp_last) begin
                            if (observer_bytes_remaining > 4'd1) begin
                                observer_source <= observer_source >> 8;
                                observer_bytes_remaining <=
                                    observer_bytes_remaining - 4'd1;
                                state <= ST_OBSERVER_REQUEST;
                            end else begin
                                observer_bytes_remaining <= 4'd0;
                                state <= ST_OBSERVER_WORD_DONE;
                            end
                        end
                    end
                end

                ST_OBSERVER_WORD_DONE: begin
                    if (!observer_event_phase) begin
                        if (observer_word_index == 4'd8) begin
                            event_state_hash <= observer_hash;
                            observer_hash <= FNV_OFFSET;
                            observer_event_phase <= 1'b1;
                            observer_word_index <= 4'd0;
                        end else begin
                            observer_word_index <= observer_word_index + 4'd1;
                        end
                        state <= ST_OBSERVER_SELECT;
                    end else if (observer_word_index == 4'd5) begin
                        event_hash <= observer_hash;
                        event_valid <= 1'b1;
                        state <= ST_EVENT_EMIT;
                    end else begin
                        observer_word_index <= observer_word_index + 4'd1;
                        state <= ST_OBSERVER_SELECT;
                    end
                end

                ST_EVENT_EMIT: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        if (event_stage == EVENT_DATASET_SHUFFLED) begin
                            dataset_hash_reg <= event_dataset_hash;
                            tokenizer_hash_reg <= event_tokenizer_hash;
                            rng_state_reg <= event_rng_state;
                            state <= ST_INIT_BEGIN;
                        end else if (event_stage == EVENT_INITIALIZED) begin
                            document_char_latch <= 8'd0;
                            step_index <= 6'd0;
                            state <= ST_DOC_LOOKUP;
                        end else if (event_stage == EVENT_FORWARD) begin
                            state <= ST_BACKWARD_START;
                        end else if (event_stage == EVENT_BACKWARD) begin
                            state <= ST_ADAM_START;
                        end else if (event_stage == EVENT_ADAM) begin
                            step_index <= step_index + 6'd1;
                            if (step_index + 6'd1 == stop_after_latched)
                                state <= ST_COMPLETE_EVENT_SETUP;
                            else begin
                                document_char_latch <= 8'd0;
                                state <= ST_DOC_LOOKUP;
                            end
                        end else if (event_stage == EVENT_COMPLETE) begin
                            busy <= 1'b0;
                            done <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            state <= ST_DATASET_WAIT;
                        end
                    end
                end

                ST_INIT_BEGIN: begin
                    params_narrow <= 1'b0;
                    init_param_index <= 14'd0;
                    init_draw_index <= 4'd0;
                    init_limb_index <= 2'd0;
                    gaussian_sum <= 64'd0;
                    beta1_pow_reg <= FP_ONE;
                    beta2_pow_reg <= FP_ONE;
                    last_loss_reg <= 64'd0;
                    last_learning_rate_reg <= 64'd0;
                    state <= ST_INIT_RNG_REQUEST;
                end

                ST_INIT_RNG_REQUEST: begin
                    if (rng_req_valid && rng_req_ready)
                        state <= ST_INIT_RNG_RESPONSE;
                end

                ST_INIT_RNG_RESPONSE: begin
                    if (rng_rsp_valid) begin
                        rng_state_reg <= rng_rsp_result;
                        alu_req_a <= gaussian_sum;
                        alu_req_b <= rng_rsp_aux;
                        alu_req_subtract <= 1'b0;
                        alu_result_latch <= 64'd0;
                        state <= ST_INIT_SUM_ALU_REQUEST;
                    end
                end

                ST_INIT_SUM_ALU_REQUEST: begin
                    if (alu_req_valid && alu_req_ready)
                        state <= ST_INIT_SUM_ALU_RESPONSE;
                end

                ST_INIT_SUM_ALU_RESPONSE: begin
                    if (alu_rsp_valid) begin
                        case (alu_rsp_limb_index)
                            2'd0: alu_result_latch[15:0] <= alu_rsp_limb;
                            2'd1: alu_result_latch[31:16] <= alu_rsp_limb;
                            2'd2: alu_result_latch[47:32] <= alu_rsp_limb;
                            default: alu_result_latch[63:48] <= alu_rsp_limb;
                        endcase
                        if (alu_rsp_last) begin
                            if (init_draw_index == 4'd11) begin
                                gaussian_sum <= alu_completed_value;
                                alu_req_a <= alu_completed_value;
                                alu_req_b <= FP_SIX;
                                alu_req_subtract <= 1'b1;
                                alu_result_latch <= 64'd0;
                                state <= ST_INIT_Z_ALU_REQUEST;
                            end else begin
                                gaussian_sum <= alu_completed_value;
                                init_draw_index <= init_draw_index + 4'd1;
                                state <= ST_INIT_RNG_REQUEST;
                            end
                        end
                    end
                end

                ST_INIT_Z_ALU_REQUEST: begin
                    if (alu_req_valid && alu_req_ready)
                        state <= ST_INIT_Z_ALU_RESPONSE;
                end

                ST_INIT_Z_ALU_RESPONSE: begin
                    if (alu_rsp_valid) begin
                        case (alu_rsp_limb_index)
                            2'd0: alu_result_latch[15:0] <= alu_rsp_limb;
                            2'd1: alu_result_latch[31:16] <= alu_rsp_limb;
                            2'd2: alu_result_latch[47:32] <= alu_rsp_limb;
                            default: alu_result_latch[63:48] <= alu_rsp_limb;
                        endcase
                        if (alu_rsp_last) begin
                            if (((init_param_index >= P_WO) &&
                                 (init_param_index < P_FC1)) ||
                                (init_param_index >= P_FC2)) begin
                                generated_parameter <= 64'd0;
                                init_limb_index <= 2'd0;
                                state <= ST_INIT_STORE;
                            end else begin
                                math_req_op <= 3'd1;
                                math_req_a <= FP_STDDEV;
                                math_req_b <= alu_completed_value;
                                state <= ST_INIT_MATH_REQUEST;
                            end
                        end
                    end
                end

                ST_INIT_MATH_REQUEST: begin
                    if (math_req_valid && math_req_ready)
                        state <= ST_INIT_MATH_RESPONSE;
                end

                ST_INIT_MATH_RESPONSE: begin
                    if (math_rsp_valid) begin
                        generated_parameter <= math_rsp_result;
                        init_limb_index <= 2'd0;
                        state <= ST_INIT_STORE;
                    end
                end

                ST_INIT_STORE: begin
                    if (init_limb_index == 2'd3) begin
                        if (init_param_index == PARAM_LAST) begin
                            math_req_op <= 3'd4;
                            math_req_a <= FP_EIGHT;
                            math_req_b <= 64'd0;
                            state <= ST_INIT_ATTN_REQUEST;
                        end else begin
                            init_param_index <= init_param_index + 14'd1;
                            init_draw_index <= 4'd0;
                            gaussian_sum <= 64'd0;
                            state <= ST_INIT_RNG_REQUEST;
                        end
                    end else begin
                        init_limb_index <= init_limb_index + 2'd1;
                    end
                end

                ST_INIT_ATTN_REQUEST: begin
                    if (math_req_valid && math_req_ready)
                        state <= ST_INIT_ATTN_RESPONSE;
                end

                ST_INIT_ATTN_RESPONSE: begin
                    if (math_rsp_valid) begin
                        attn_scale <= math_rsp_result;
                        init_param_index <= 14'd0;
                        init_limb_index <= 2'd0;
                        parameter_read_latch <= 64'd0;
                        observer_hash <= FNV_OFFSET;
                        init_hash_zeros <= 1'b0;
                        state <= ST_INIT_HASH_READ_REQUEST;
                    end
                end

                ST_INIT_HASH_READ_REQUEST:
                    state <= ST_INIT_HASH_READ_CAPTURE;

                ST_INIT_HASH_READ_CAPTURE: begin
                    case (init_limb_index)
                        2'd0: parameter_read_latch[15:0] <= state_read_data;
                        2'd1: parameter_read_latch[31:16] <= state_read_data;
                        2'd2: parameter_read_latch[47:32] <= state_read_data;
                        default: parameter_read_latch[63:48] <= state_read_data;
                    endcase
                    if (init_limb_index == 2'd3) begin
                        observer_source <=
                            {state_read_data, parameter_read_latch[47:0]};
                        observer_bytes_remaining <= 4'd8;
                        state <= ST_INIT_HASH_REQUEST;
                    end else begin
                        init_limb_index <= init_limb_index + 2'd1;
                        state <= ST_INIT_HASH_READ_REQUEST;
                    end
                end

                ST_INIT_HASH_REQUEST: begin
                    if (observer_req_valid && observer_req_ready)
                        state <= ST_INIT_HASH_RESPONSE;
                end

                ST_INIT_HASH_RESPONSE: begin
                    if (observer_rsp_valid) begin
                        case (observer_rsp_limb_index)
                            2'd0: observer_hash[15:0] <= observer_rsp_limb;
                            2'd1: observer_hash[31:16] <= observer_rsp_limb;
                            2'd2: observer_hash[47:32] <= observer_rsp_limb;
                            default: observer_hash[63:48] <= observer_rsp_limb;
                        endcase
                        if (observer_rsp_last) begin
                            if (observer_bytes_remaining > 4'd1) begin
                                observer_source <= observer_source >> 8;
                                observer_bytes_remaining <=
                                    observer_bytes_remaining - 4'd1;
                                state <= ST_INIT_HASH_REQUEST;
                            end else if (!init_hash_zeros) begin
                                if (init_param_index == PARAM_LAST) begin
                                    event_params_hash <=
                                        observer_completed_hash;
                                    init_hash_zeros <= 1'b1;
                                    init_hash_word_index <= 14'd0;
                                    observer_hash <= FNV_OFFSET;
                                    observer_source <= 64'd0;
                                    observer_bytes_remaining <= 4'd8;
                                    state <= ST_INIT_HASH_REQUEST;
                                end else begin
                                    init_param_index <=
                                        init_param_index + 14'd1;
                                    init_limb_index <= 2'd0;
                                    parameter_read_latch <= 64'd0;
                                    state <= ST_INIT_HASH_READ_REQUEST;
                                end
                            end else if (init_hash_word_index == PARAM_LAST) begin
                                event_gradients_hash <=
                                    observer_completed_hash;
                                event_adam_m_hash <= observer_completed_hash;
                                event_adam_v_hash <= observer_completed_hash;
                                state <= ST_INIT_EVENT_SETUP;
                            end else begin
                                init_hash_word_index <=
                                    init_hash_word_index + 14'd1;
                                observer_source <= 64'd0;
                                observer_bytes_remaining <= 4'd8;
                                state <= ST_INIT_HASH_REQUEST;
                            end
                        end
                    end
                end

                ST_INIT_EVENT_SETUP: begin
                    event_stage <= EVENT_INITIALIZED;
                    event_ordinal <= 7'd2;
                    event_step <= 6'd0;
                    event_dataset_hash <= dataset_hash_reg;
                    event_tokenizer_hash <= tokenizer_hash_reg;
                    event_tokens_hash <= 64'd0;
                    event_activations_hash <= 64'd0;
                    event_backward_hash <= 64'd0;
                    event_rng_state <= rng_state_reg;
                    event_beta1_pow <= beta1_pow_reg;
                    event_beta2_pow <= beta2_pow_reg;
                    event_loss <= last_loss_reg;
                    event_learning_rate <= last_learning_rate_reg;
                    observer_hash <= FNV_OFFSET;
                    observer_event_phase <= 1'b0;
                    observer_word_index <= 4'd0;
                    state <= ST_OBSERVER_SELECT;
                end

                ST_DOC_LOOKUP: begin
                    if (dataset_error) begin
                        error <= 1'b1;
                        state <= ST_DONE;
                    end else if (dataset_lookup_valid &&
                                 dataset_lookup_ready) begin
                        document_offset <= dataset_lookup_offset;
                        document_length <= dataset_lookup_length;
                        document_bytes_to_read <=
                            (dataset_lookup_length < 8'd8)
                                ? dataset_lookup_length : 8'd8;
                        document_byte_index <= 8'd0;
                        tokens[0] <= dataset_bos_token;
                        token_count <= (dataset_lookup_length < 8'd7)
                            ? 4'(dataset_lookup_length + 8'd1) : 4'd8;
                        if (dataset_lookup_length == 8'd0) begin
                            tokens[1] <= dataset_bos_token;
                            state <= ST_FORWARD_START;
                        end else begin
                            state <= ST_DOC_CORPUS_REQUEST;
                        end
                    end
                end

                ST_DOC_CORPUS_REQUEST: begin
                    if (corpus_req_valid && corpus_req_ready)
                        state <= ST_DOC_CORPUS_RESPONSE;
                end

                ST_DOC_CORPUS_RESPONSE: begin
                    if (corpus_rsp_valid && corpus_rsp_ready) begin
                        document_char_latch <= corpus_rsp_data;
                        state <= ST_CHAR_LOOKUP;
                    end
                end

                ST_CHAR_LOOKUP: begin
                    if (dataset_error) begin
                        error <= 1'b1;
                        state <= ST_DONE;
                    end else if (dataset_lookup_valid &&
                                 dataset_lookup_ready) begin
                        if (dataset_char_token == 8'hff) begin
                            error <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            tokens[document_byte_index + 8'd1] <=
                                dataset_char_token;
                            if (document_byte_index + 8'd1 ==
                                document_bytes_to_read) begin
                                if (document_length < 8'd8)
                                    tokens[document_length + 8'd1] <=
                                        dataset_bos_token;
                                state <= ST_FORWARD_START;
                            end else begin
                                document_byte_index <=
                                    document_byte_index + 8'd1;
                                state <= ST_DOC_CORPUS_REQUEST;
                            end
                        end
                    end
                end

                ST_FORWARD_START: begin
                    if (forward_start_ready)
                        state <= ST_FORWARD_WAIT;
                end

                ST_FORWARD_WAIT: begin
                    if (forward_error)
                        error <= 1'b1;
                    if (forward_done) begin
                        if (forward_error)
                            state <= ST_DONE;
                        else begin
                            last_loss_reg <= forward_loss;
                            state <= ST_FORWARD_EVENT_SETUP;
                        end
                    end
                end

                ST_FORWARD_EVENT_SETUP: begin
                    event_stage <= EVENT_FORWARD;
                    event_ordinal <= 7'd3 + step_ordinal_offset;
                    event_step <= step_index + 6'd1;
                    event_dataset_hash <= dataset_hash_reg;
                    event_tokenizer_hash <= tokenizer_hash_reg;
                    event_tokens_hash <= forward_tokens_hash;
                    event_activations_hash <= forward_activations_hash;
                    event_backward_hash <= 64'd0;
                    event_rng_state <= rng_state_reg;
                    event_beta1_pow <= beta1_pow_reg;
                    event_beta2_pow <= beta2_pow_reg;
                    event_loss <= forward_loss;
                    event_learning_rate <= 64'd0;
                    observer_hash <= FNV_OFFSET;
                    observer_event_phase <= 1'b0;
                    observer_word_index <= 4'd0;
                    state <= ST_OBSERVER_SELECT;
                end

                ST_BACKWARD_START: begin
                    if (backward_start_ready)
                        state <= ST_BACKWARD_WAIT;
                end

                ST_BACKWARD_WAIT: begin
                    if (backward_error)
                        error <= 1'b1;
                    if (backward_done) begin
                        if (backward_error)
                            state <= ST_DONE;
                        else
                            state <= ST_BACKWARD_EVENT_SETUP;
                    end
                end

                ST_BACKWARD_EVENT_SETUP: begin
                    event_stage <= EVENT_BACKWARD;
                    event_ordinal <= 7'd4 + step_ordinal_offset;
                    event_step <= step_index + 6'd1;
                    event_dataset_hash <= dataset_hash_reg;
                    event_tokenizer_hash <= tokenizer_hash_reg;
                    event_tokens_hash <= forward_tokens_hash;
                    event_gradients_hash <= backward_gradients_hash;
                    event_activations_hash <= forward_activations_hash;
                    event_backward_hash <= backward_state_hash_value;
                    event_rng_state <= rng_state_reg;
                    event_beta1_pow <= beta1_pow_reg;
                    event_beta2_pow <= beta2_pow_reg;
                    event_loss <= last_loss_reg;
                    event_learning_rate <= 64'd0;
                    observer_hash <= FNV_OFFSET;
                    observer_event_phase <= 1'b0;
                    observer_word_index <= 4'd0;
                    state <= ST_OBSERVER_SELECT;
                end

                ST_ADAM_START: begin
                    if (adam_start_ready)
                        state <= ST_ADAM_WAIT;
                end

                ST_ADAM_WAIT: begin
                    if (adam_error)
                        error <= 1'b1;
                    if (adam_done) begin
                        if (adam_error) begin
                            state <= ST_DONE;
                        end else begin
                            params_narrow <= 1'b1;
                            beta1_pow_reg <= adam_beta1_pow;
                            beta2_pow_reg <= adam_beta2_pow;
                            last_learning_rate_reg <= adam_learning_rate;
                            state <= ST_ADAM_EVENT_SETUP;
                        end
                    end
                end

                ST_ADAM_EVENT_SETUP: begin
                    event_stage <= EVENT_ADAM;
                    event_ordinal <= 7'd5 + step_ordinal_offset;
                    event_step <= step_index + 6'd1;
                    event_dataset_hash <= dataset_hash_reg;
                    event_tokenizer_hash <= tokenizer_hash_reg;
                    event_tokens_hash <= forward_tokens_hash;
                    event_params_hash <= adam_params_hash;
                    event_gradients_hash <= adam_gradients_hash;
                    event_adam_m_hash <= adam_m_hash_value;
                    event_adam_v_hash <= adam_v_hash_value;
                    event_activations_hash <= 64'd0;
                    event_backward_hash <= 64'd0;
                    event_rng_state <= rng_state_reg;
                    event_beta1_pow <= adam_beta1_pow;
                    event_beta2_pow <= adam_beta2_pow;
                    event_loss <= last_loss_reg;
                    event_learning_rate <= adam_learning_rate;
                    event_p_stores <= adam_p_stores;
                    event_g_stores <= adam_g_stores;
                    event_m_stores <= adam_m_stores;
                    event_v_stores <= adam_v_stores;
                    event_p_saturations <= adam_p_saturations;
                    event_g_saturations <= adam_g_saturations;
                    event_m_saturations <= adam_m_saturations;
                    event_v_saturations <= adam_v_saturations;
                    event_p_underflows <= adam_p_underflows;
                    event_g_underflows <= adam_g_underflows;
                    event_m_underflows <= adam_m_underflows;
                    event_v_underflows <= adam_v_underflows;
                    event_denom_zero <= adam_denom_zero;
                    observer_hash <= FNV_OFFSET;
                    observer_event_phase <= 1'b0;
                    observer_word_index <= 4'd0;
                    state <= ST_OBSERVER_SELECT;
                end

                ST_COMPLETE_EVENT_SETUP: begin
                    event_stage <= EVENT_COMPLETE;
                    event_ordinal <= 7'd3 + step_ordinal_offset;
                    event_step <= step_index;
                    event_dataset_hash <= dataset_hash_reg;
                    event_tokenizer_hash <= tokenizer_hash_reg;
                    event_tokens_hash <= 64'd0;
                    event_params_hash <= adam_params_hash;
                    event_gradients_hash <= adam_gradients_hash;
                    event_adam_m_hash <= adam_m_hash_value;
                    event_adam_v_hash <= adam_v_hash_value;
                    event_activations_hash <= 64'd0;
                    event_backward_hash <= 64'd0;
                    event_rng_state <= rng_state_reg;
                    event_beta1_pow <= adam_beta1_pow;
                    event_beta2_pow <= adam_beta2_pow;
                    event_loss <= last_loss_reg;
                    event_learning_rate <= adam_learning_rate;
                    event_p_stores <= adam_p_stores;
                    event_g_stores <= adam_g_stores;
                    event_m_stores <= adam_m_stores;
                    event_v_stores <= adam_v_stores;
                    event_p_saturations <= adam_p_saturations;
                    event_g_saturations <= adam_g_saturations;
                    event_m_saturations <= adam_m_saturations;
                    event_v_saturations <= adam_v_saturations;
                    event_p_underflows <= adam_p_underflows;
                    event_g_underflows <= adam_g_underflows;
                    event_m_underflows <= adam_m_underflows;
                    event_v_underflows <= adam_v_underflows;
                    event_denom_zero <= adam_denom_zero;
                    observer_hash <= FNV_OFFSET;
                    observer_event_phase <= 1'b0;
                    observer_word_index <= 4'd0;
                    state <= ST_OBSERVER_SELECT;
                end

                ST_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
