// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Phase 2B reduced-precision training simulation core.
//
// The external service is deliberately byte-only. This module owns corpus
// parsing, shuffle, tokenization, initialization, every forward/backward
// operation, config-C storage quantization, Adam, and ordered observers.
// Arithmetic-heavy loop bodies are expressed as clocked SystemVerilog tasks:
// this is the accepted simulation architecture, not an ECP5 timing/fit claim.
module training_core (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,
    input  wire [5:0]   stop_after,

    output logic        corpus_req_valid,
    input  wire         corpus_req_ready,
    output logic [17:0] corpus_req_addr,
    input  wire         corpus_rsp_valid,
    output logic        corpus_rsp_ready,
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
    import training_math_pkg::*;

    localparam integer N_EMBD = 32;
    localparam integer N_HEAD = 4;
    localparam integer HEAD_DIM = 8;
    localparam integer BLOCK_SIZE = 8;
    localparam integer MLP_DIM = 128;
    localparam integer VOCAB_SIZE = 27;
    localparam integer PROB_STRIDE = 129;
    localparam integer N_PARAMS = 14272;

    localparam integer P_WTE = 0;
    localparam integer P_WPE = 864;
    localparam integer P_LM = 1120;
    localparam integer P_WQ = 1984;
    localparam integer P_WK = 3008;
    localparam integer P_WV = 4032;
    localparam integer P_WO = 5056;
    localparam integer P_FC1 = 6080;
    localparam integer P_FC2 = 10176;

    localparam logic [2:0] EVENT_DATASET_PARSED = 3'd0;
    localparam logic [2:0] EVENT_DATASET_SHUFFLED = 3'd1;
    localparam logic [2:0] EVENT_INITIALIZED = 3'd2;
    localparam logic [2:0] EVENT_FORWARD = 3'd3;
    localparam logic [2:0] EVENT_BACKWARD = 3'd4;
    localparam logic [2:0] EVENT_ADAM = 3'd5;
    localparam logic [2:0] EVENT_COMPLETE = 3'd6;

    typedef enum logic [4:0] {
        ST_IDLE,
        ST_DATA_WAIT,
        ST_DATA_EVENT,
        ST_INITIALIZE,
        ST_INITIALIZED_EVENT,
        ST_DOC_SETUP,
        ST_DOC_REQ,
        ST_DOC_RSP,
        ST_FORWARD,
        ST_FORWARD_EVENT,
        ST_BACKWARD,
        ST_BACKWARD_EVENT,
        ST_ADAM,
        ST_ADAM_EVENT,
        ST_COMPLETE,
        ST_COMPLETE_EVENT,
        ST_DONE
    } state_t;
    state_t state;

    // The initial Gaussian parameters remain wide through step 1 because that
    // is what the oracle hashes and consumes. Adam then writes the actual
    // config-C 16-bit container for every subsequent access.
    logic signed [63:0] params_initial [0:N_PARAMS-1];
    logic signed [15:0] params_code [0:N_PARAMS-1];
    logic params_narrow;
    logic signed [63:0] gradients [0:N_PARAMS-1];
    logic signed [31:0] adam_m_code [0:N_PARAMS-1];
    logic signed [31:0] adam_v_code [0:N_PARAMS-1];

    logic signed [63:0] fwd_emb [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_rms_init [0:BLOCK_SIZE-1];
    logic signed [63:0] fwd_rms_ms_init [0:BLOCK_SIZE-1];
    logic signed [63:0] fwd_x_in [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_rms_attn [0:BLOCK_SIZE-1];
    logic signed [63:0] fwd_rms_ms_attn [0:BLOCK_SIZE-1];
    logic signed [63:0] fwd_xn_attn [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_q [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_k [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_v [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_attn_w [0:BLOCK_SIZE*N_HEAD*BLOCK_SIZE-1];
    logic signed [63:0] fwd_attn_out [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_x_mid [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_rms_mlp [0:BLOCK_SIZE-1];
    logic signed [63:0] fwd_rms_ms_mlp [0:BLOCK_SIZE-1];
    logic signed [63:0] fwd_xn_mlp [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_mlp_pre [0:BLOCK_SIZE*MLP_DIM-1];
    logic signed [63:0] fwd_mlp_post [0:BLOCK_SIZE*MLP_DIM-1];
    logic signed [63:0] fwd_x_out [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] fwd_probs [0:BLOCK_SIZE*PROB_STRIDE-1];

    logic signed [63:0] bwd_dk [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] bwd_dv [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] bwd_dq [0:BLOCK_SIZE*N_EMBD-1];
    logic signed [63:0] bwd_d_res [0:BLOCK_SIZE*N_EMBD-1];

    logic signed [63:0] work32a [0:N_EMBD-1];
    logic signed [63:0] work32b [0:N_EMBD-1];
    logic signed [63:0] work128a [0:MLP_DIM-1];
    logic signed [63:0] work128b [0:MLP_DIM-1];
    logic signed [63:0] work_vocab [0:PROB_STRIDE-1];
    logic signed [63:0] work_attn_a [0:BLOCK_SIZE-1];
    logic signed [63:0] work_attn_b [0:BLOCK_SIZE-1];

    logic [7:0] tokens [0:BLOCK_SIZE+1];
    logic [5:0] token_count;
    logic [7:0] current_doc_length;
    logic [7:0] doc_bytes_to_read;
    logic [7:0] doc_byte_index;
    logic [17:0] current_doc_offset;
    logic [5:0] run_stop_after;
    logic [5:0] step_index;

    logic [63:0] rng_state;
    logic signed [63:0] attn_scale;
    logic signed [63:0] beta1_pow;
    logic signed [63:0] beta2_pow;
    logic signed [63:0] last_loss;
    logic signed [63:0] last_learning_rate;
    logic [6:0] next_ordinal;
    logic [63:0] dataset_hash;
    logic [63:0] tokenizer_hash;

    logic [63:0] stores [0:3];
    logic [63:0] saturations [0:3];
    logic [63:0] underflows [0:3];
    logic [63:0] denom_zero;

    wire dataset_start_ready;
    logic dataset_start_valid;
    wire dataset_req_valid;
    wire dataset_req_ready;
    wire [17:0] dataset_req_addr;
    wire dataset_rsp_valid;
    wire dataset_rsp_ready;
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
    logic [15:0] dataset_lookup_position;
    wire dataset_lookup_ready;
    wire [17:0] dataset_lookup_offset;
    wire [7:0] dataset_lookup_length;
    logic [7:0] dataset_char_lookup;
    wire [7:0] dataset_char_token;

    training_dataset_frontend dataset (
        .clk(clk), .rst_n(rst_n),
        .start_valid(dataset_start_valid), .start_ready(dataset_start_ready),
        .corpus_req_valid(dataset_req_valid),
        .corpus_req_ready(dataset_req_ready),
        .corpus_req_addr(dataset_req_addr),
        .corpus_rsp_valid(dataset_rsp_valid),
        .corpus_rsp_ready(dataset_rsp_ready),
        .corpus_rsp_data(corpus_rsp_data),
        .event_valid(dataset_event_valid),
        .event_ready(dataset_event_ready),
        .event_shuffled(dataset_event_shuffled),
        .event_dataset_hash(dataset_event_dataset_hash),
        .event_tokenizer_hash(dataset_event_tokenizer_hash),
        .event_rng_state(dataset_event_rng_state),
        .lookup_valid(1'b1), .lookup_ready(dataset_lookup_ready),
        .lookup_position(dataset_lookup_position),
        .lookup_offset(dataset_lookup_offset),
        .lookup_length(dataset_lookup_length),
        .char_lookup(dataset_char_lookup), .char_token(dataset_char_token),
        .done(dataset_done), .error(dataset_error),
        .document_count(dataset_document_count),
        .tokenizer_count(dataset_tokenizer_count),
        .bos_token(dataset_bos_token)
    );

    wire training_corpus_active = state == ST_DOC_REQ || state == ST_DOC_RSP;
    assign dataset_req_ready = !training_corpus_active && corpus_req_ready;
    assign dataset_rsp_valid = !training_corpus_active && corpus_rsp_valid;
    assign start_ready = state == ST_IDLE && dataset_start_ready;

    always_comb begin
        dataset_start_valid = state == ST_IDLE && start_valid;
        dataset_event_ready = state == ST_DATA_WAIT && !event_valid;
        dataset_lookup_position = step_index;
        dataset_char_lookup = corpus_rsp_data;

        if (training_corpus_active) begin
            corpus_req_valid = state == ST_DOC_REQ;
            corpus_req_addr = current_doc_offset + doc_byte_index;
            corpus_rsp_ready = state == ST_DOC_RSP;
        end else begin
            corpus_req_valid = dataset_req_valid;
            corpus_req_addr = dataset_req_addr;
            corpus_rsp_ready = dataset_rsp_ready;
        end
    end

    function automatic logic signed [63:0] parameter_value(input integer index);
        begin
            if (params_narrow)
                parameter_value = $signed(
                    {{48{params_code[index][15]}}, params_code[index]}) <<< 36;
            else
                parameter_value = params_initial[index];
        end
    endfunction

    function automatic logic signed [63:0] adam_m_value(input integer index);
        begin
            adam_m_value = $signed(
                {{32{adam_m_code[index][31]}}, adam_m_code[index]}) <<< 24;
        end
    endfunction

    function automatic logic signed [63:0] adam_v_value(input integer index);
        begin
            adam_v_value = $signed(
                {{32{adam_v_code[index][31]}}, adam_v_code[index]}) <<< 18;
        end
    endfunction

    task automatic rng_next(output logic [63:0] value);
        begin
            rng_state = rng_state ^ (rng_state << 13);
            rng_state = rng_state ^ (rng_state >> 7);
            rng_state = rng_state ^ (rng_state << 17);
            value = rng_state;
        end
    endtask

    task automatic gaussian(
        input logic signed [63:0] standard_deviation,
        output logic signed [63:0] value
    );
        logic signed [63:0] sum;
        logic signed [63:0] z;
        logic [63:0] random_value;
        integer draw;
        begin
            sum = 64'sd0;
            for (draw = 0; draw < 12; draw = draw + 1) begin
                rng_next(random_value);
                sum = sum + $signed(random_value >> 16);
            end
            z = sum - (6 * FP_ONE);
            value = fp_mul(standard_deviation, z);
        end
    endtask

    task automatic initialize_model;
        logic signed [63:0] standard_deviation;
        logic signed [63:0] generated;
        integer i;
        begin
            rng_state = dataset_event_rng_state;
            params_narrow = 1'b0;
            for (i = 0; i < N_PARAMS; i = i + 1) begin
                if ((i >= P_WO && i < P_FC1) || i >= P_FC2)
                    standard_deviation = 64'sd0;
                else
                    standard_deviation = FP_ONE / 50;
                gaussian(standard_deviation, generated);
                params_initial[i] = generated;
                params_code[i] = 16'sd0;
                gradients[i] = 64'sd0;
                adam_m_code[i] = 32'sd0;
                adam_v_code[i] = 32'sd0;
            end
            attn_scale = fp_inv_sqrt(fp_from_int(HEAD_DIM));
            beta1_pow = FP_ONE;
            beta2_pow = FP_ONE;
            last_loss = 64'sd0;
            last_learning_rate = 64'sd0;
            for (i = 0; i < 4; i = i + 1) begin
                stores[i] = 64'd0;
                saturations[i] = 64'd0;
                underflows[i] = 64'd0;
            end
            denom_zero = 64'd0;
        end
    endtask

    task automatic run_forward(
        input integer n,
        output logic signed [63:0] loss
    );
        logic signed [63:0] accumulator;
        logic signed [63:0] mean_square;
        logic signed [63:0] mean_square_epsilon;
        logic signed [63:0] scale;
        logic signed [63:0] maximum;
        logic signed [63:0] sum;
        logic signed [63:0] inverse_sum;
        logic signed [63:0] probability;
        logic signed [63:0] total_loss;
        integer t;
        integer i;
        integer r;
        integer c;
        integer h;
        integer s;
        integer hs;
        begin
            for (t = 0; t < n; t = t + 1) begin
                mean_square = 64'sd0;
                for (i = 0; i < N_EMBD; i = i + 1) begin
                    fwd_emb[t*N_EMBD+i] =
                        parameter_value(P_WTE + tokens[t]*N_EMBD + i) +
                        parameter_value(P_WPE + t*N_EMBD + i);
                    mean_square = mean_square + fp_mul(
                        fwd_emb[t*N_EMBD+i], fwd_emb[t*N_EMBD+i]);
                end
                mean_square = mean_square / N_EMBD;
                mean_square_epsilon = mean_square + (FP_ONE / 100000);
                scale = fp_inv_sqrt(mean_square_epsilon);
                fwd_rms_init[t] = scale;
                fwd_rms_ms_init[t] = mean_square_epsilon;
                for (i = 0; i < N_EMBD; i = i + 1)
                    fwd_x_in[t*N_EMBD+i] = fp_mul(
                        fwd_emb[t*N_EMBD+i], scale);
            end

            for (t = 0; t < n; t = t + 1) begin
                mean_square = 64'sd0;
                for (i = 0; i < N_EMBD; i = i + 1)
                    mean_square = mean_square + fp_mul(
                        fwd_x_in[t*N_EMBD+i], fwd_x_in[t*N_EMBD+i]);
                mean_square = mean_square / N_EMBD;
                mean_square_epsilon = mean_square + (FP_ONE / 100000);
                scale = fp_inv_sqrt(mean_square_epsilon);
                fwd_rms_attn[t] = scale;
                fwd_rms_ms_attn[t] = mean_square_epsilon;
                for (i = 0; i < N_EMBD; i = i + 1)
                    fwd_xn_attn[t*N_EMBD+i] = fp_mul(
                        fwd_x_in[t*N_EMBD+i], scale);

                for (r = 0; r < N_EMBD; r = r + 1) begin
                    accumulator = 64'sd0;
                    for (c = 0; c < N_EMBD; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_WQ+r*N_EMBD+c),
                            fwd_xn_attn[t*N_EMBD+c]);
                    fwd_q[t*N_EMBD+r] = accumulator;
                    accumulator = 64'sd0;
                    for (c = 0; c < N_EMBD; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_WK+r*N_EMBD+c),
                            fwd_xn_attn[t*N_EMBD+c]);
                    fwd_k[t*N_EMBD+r] = accumulator;
                    accumulator = 64'sd0;
                    for (c = 0; c < N_EMBD; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_WV+r*N_EMBD+c),
                            fwd_xn_attn[t*N_EMBD+c]);
                    fwd_v[t*N_EMBD+r] = accumulator;
                end
            end

            for (t = 0; t < n; t = t + 1) begin
                for (h = 0; h < N_HEAD; h = h + 1) begin
                    hs = h * HEAD_DIM;
                    for (s = 0; s <= t; s = s + 1) begin
                        accumulator = 64'sd0;
                        for (i = 0; i < HEAD_DIM; i = i + 1)
                            accumulator = accumulator + fp_mul(
                                fwd_q[t*N_EMBD+hs+i],
                                fwd_k[s*N_EMBD+hs+i]);
                        work_attn_a[s] = fp_mul(accumulator, attn_scale);
                    end
                    maximum = work_attn_a[0];
                    for (s = 1; s <= t; s = s + 1)
                        if (work_attn_a[s] > maximum)
                            maximum = work_attn_a[s];
                    sum = 64'sd0;
                    for (s = 0; s <= t; s = s + 1) begin
                        work_attn_a[s] = fp_safe_exp(work_attn_a[s] - maximum);
                        sum = sum + work_attn_a[s];
                    end
                    if (sum == 0)
                        sum = 64'sd1;
                    inverse_sum = fp_div(FP_ONE, sum);
                    for (s = 0; s <= t; s = s + 1) begin
                        work_attn_a[s] = fp_mul(work_attn_a[s], inverse_sum);
                        fwd_attn_w[(t*N_HEAD+h)*BLOCK_SIZE+s] = work_attn_a[s];
                    end
                    for (i = 0; i < HEAD_DIM; i = i + 1) begin
                        accumulator = 64'sd0;
                        for (s = 0; s <= t; s = s + 1)
                            accumulator = accumulator + fp_mul(
                                work_attn_a[s], fwd_v[s*N_EMBD+hs+i]);
                        fwd_attn_out[t*N_EMBD+hs+i] = accumulator;
                    end
                end
            end

            for (t = 0; t < n; t = t + 1) begin
                for (r = 0; r < N_EMBD; r = r + 1) begin
                    accumulator = 64'sd0;
                    for (c = 0; c < N_EMBD; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_WO+r*N_EMBD+c),
                            fwd_attn_out[t*N_EMBD+c]);
                    fwd_x_mid[t*N_EMBD+r] = accumulator +
                        fwd_x_in[t*N_EMBD+r];
                end

                mean_square = 64'sd0;
                for (i = 0; i < N_EMBD; i = i + 1)
                    mean_square = mean_square + fp_mul(
                        fwd_x_mid[t*N_EMBD+i], fwd_x_mid[t*N_EMBD+i]);
                mean_square = mean_square / N_EMBD;
                mean_square_epsilon = mean_square + (FP_ONE / 100000);
                scale = fp_inv_sqrt(mean_square_epsilon);
                fwd_rms_mlp[t] = scale;
                fwd_rms_ms_mlp[t] = mean_square_epsilon;
                for (i = 0; i < N_EMBD; i = i + 1)
                    fwd_xn_mlp[t*N_EMBD+i] = fp_mul(
                        fwd_x_mid[t*N_EMBD+i], scale);

                for (r = 0; r < MLP_DIM; r = r + 1) begin
                    accumulator = 64'sd0;
                    for (c = 0; c < N_EMBD; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_FC1+r*N_EMBD+c),
                            fwd_xn_mlp[t*N_EMBD+c]);
                    fwd_mlp_pre[t*MLP_DIM+r] = accumulator;
                    fwd_mlp_post[t*MLP_DIM+r] =
                        accumulator > 0 ? accumulator : 64'sd0;
                end
                for (r = 0; r < N_EMBD; r = r + 1) begin
                    accumulator = 64'sd0;
                    for (c = 0; c < MLP_DIM; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_FC2+r*MLP_DIM+c),
                            fwd_mlp_post[t*MLP_DIM+c]);
                    fwd_x_out[t*N_EMBD+r] = accumulator +
                        fwd_x_mid[t*N_EMBD+r];
                end
            end

            total_loss = 64'sd0;
            for (t = 0; t < n; t = t + 1) begin
                for (r = 0; r < VOCAB_SIZE; r = r + 1) begin
                    accumulator = 64'sd0;
                    for (c = 0; c < N_EMBD; c = c + 1)
                        accumulator = accumulator + fp_mul(
                            parameter_value(P_LM+r*N_EMBD+c),
                            fwd_x_out[t*N_EMBD+c]);
                    work_vocab[r] = accumulator;
                end
                maximum = work_vocab[0];
                for (i = 1; i < VOCAB_SIZE; i = i + 1)
                    if (work_vocab[i] > maximum)
                        maximum = work_vocab[i];
                sum = 64'sd0;
                for (i = 0; i < VOCAB_SIZE; i = i + 1) begin
                    fwd_probs[t*PROB_STRIDE+i] =
                        fp_safe_exp(work_vocab[i] - maximum);
                    sum = sum + fwd_probs[t*PROB_STRIDE+i];
                end
                if (sum == 0)
                    sum = 64'sd1;
                inverse_sum = fp_div(FP_ONE, sum);
                for (i = 0; i < VOCAB_SIZE; i = i + 1)
                    fwd_probs[t*PROB_STRIDE+i] = fp_mul(
                        fwd_probs[t*PROB_STRIDE+i], inverse_sum);
                probability = fwd_probs[t*PROB_STRIDE+tokens[t+1]];
                if (probability < 4)
                    probability = 64'sd4;
                total_loss = total_loss - fp_safe_log(probability);
            end
            loss = fp_div(total_loss, fp_from_int(n));
        end
    endtask

    task automatic run_backward(input integer n);
        logic signed [63:0] inverse_n;
        logic signed [63:0] accumulator;
        logic signed [63:0] dot;
        logic signed [63:0] nms;
        logic signed [63:0] inverse_nms;
        logic signed [63:0] term;
        integer t;
        integer i;
        integer r;
        integer c;
        integer h;
        integer s;
        integer hs;
        integer target;
        begin
            inverse_n = fp_div(FP_ONE, fp_from_int(n));
            for (i = 0; i < BLOCK_SIZE*N_EMBD; i = i + 1) begin
                bwd_dk[i] = 64'sd0;
                bwd_dv[i] = 64'sd0;
            end

            for (t = n - 1; t >= 0; t = t - 1) begin
                target = tokens[t+1];
                for (i = 0; i < VOCAB_SIZE; i = i + 1)
                    work_vocab[i] = fp_mul(
                        fwd_probs[t*PROB_STRIDE+i] -
                            (i == target ? FP_ONE : 64'sd0), inverse_n);

                for (c = 0; c < N_EMBD; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < VOCAB_SIZE; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            work_vocab[r], parameter_value(P_LM+r*N_EMBD+c));
                    work32a[c] = accumulator;
                end
                for (r = 0; r < VOCAB_SIZE; r = r + 1)
                    for (c = 0; c < N_EMBD; c = c + 1)
                        gradients[P_LM+r*N_EMBD+c] =
                            gradients[P_LM+r*N_EMBD+c] + fp_mul(
                                work_vocab[r], fwd_x_out[t*N_EMBD+c]);

                for (c = 0; c < MLP_DIM; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < N_EMBD; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            work32a[r], parameter_value(P_FC2+r*MLP_DIM+c));
                    work128a[c] = accumulator;
                end
                for (r = 0; r < N_EMBD; r = r + 1)
                    for (c = 0; c < MLP_DIM; c = c + 1)
                        gradients[P_FC2+r*MLP_DIM+c] =
                            gradients[P_FC2+r*MLP_DIM+c] + fp_mul(
                                work32a[r], fwd_mlp_post[t*MLP_DIM+c]);

                for (i = 0; i < MLP_DIM; i = i + 1)
                    work128b[i] = fwd_mlp_pre[t*MLP_DIM+i] > 0
                        ? work128a[i] : 64'sd0;

                for (c = 0; c < N_EMBD; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < MLP_DIM; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            work128b[r], parameter_value(P_FC1+r*N_EMBD+c));
                    work32b[c] = accumulator;
                end
                for (r = 0; r < MLP_DIM; r = r + 1)
                    for (c = 0; c < N_EMBD; c = c + 1)
                        gradients[P_FC1+r*N_EMBD+c] =
                            gradients[P_FC1+r*N_EMBD+c] + fp_mul(
                                work128b[r], fwd_xn_mlp[t*N_EMBD+c]);

                dot = 64'sd0;
                for (i = 0; i < N_EMBD; i = i + 1)
                    dot = dot + fp_mul(work32b[i], fwd_x_mid[t*N_EMBD+i]);
                nms = fp_mul(fp_from_int(N_EMBD), fwd_rms_ms_mlp[t]);
                inverse_nms = fp_div(FP_ONE, nms);
                for (i = 0; i < N_EMBD; i = i + 1) begin
                    term = fp_mul(inverse_nms,
                        fp_mul(fwd_x_mid[t*N_EMBD+i], dot));
                    work32a[i] = work32a[i] +
                        fp_mul(fwd_rms_mlp[t], work32b[i]) - term;
                end

                for (c = 0; c < N_EMBD; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < N_EMBD; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            work32a[r], parameter_value(P_WO+r*N_EMBD+c));
                    work32b[c] = accumulator;
                end
                for (r = 0; r < N_EMBD; r = r + 1)
                    for (c = 0; c < N_EMBD; c = c + 1)
                        gradients[P_WO+r*N_EMBD+c] =
                            gradients[P_WO+r*N_EMBD+c] + fp_mul(
                                work32a[r], fwd_attn_out[t*N_EMBD+c]);

                for (i = 0; i < N_EMBD; i = i + 1)
                    bwd_dq[t*N_EMBD+i] = 64'sd0;
                for (h = 0; h < N_HEAD; h = h + 1) begin
                    hs = h * HEAD_DIM;
                    for (s = 0; s <= t; s = s + 1)
                        work_attn_a[s] = 64'sd0;
                    for (i = 0; i < HEAD_DIM; i = i + 1) begin
                        for (s = 0; s <= t; s = s + 1) begin
                            work_attn_a[s] = work_attn_a[s] + fp_mul(
                                work32b[hs+i], fwd_v[s*N_EMBD+hs+i]);
                            bwd_dv[s*N_EMBD+hs+i] =
                                bwd_dv[s*N_EMBD+hs+i] + fp_mul(
                                    fwd_attn_w[(t*N_HEAD+h)*BLOCK_SIZE+s],
                                    work32b[hs+i]);
                        end
                    end
                    dot = 64'sd0;
                    for (s = 0; s <= t; s = s + 1)
                        dot = dot + fp_mul(work_attn_a[s],
                            fwd_attn_w[(t*N_HEAD+h)*BLOCK_SIZE+s]);
                    for (s = 0; s <= t; s = s + 1)
                        work_attn_b[s] = fp_mul(
                            fwd_attn_w[(t*N_HEAD+h)*BLOCK_SIZE+s],
                            work_attn_a[s] - dot);
                    for (s = 0; s <= t; s = s + 1) begin
                        for (i = 0; i < HEAD_DIM; i = i + 1) begin
                            bwd_dq[t*N_EMBD+hs+i] =
                                bwd_dq[t*N_EMBD+hs+i] + fp_mul(fp_mul(
                                    work_attn_b[s], fwd_k[s*N_EMBD+hs+i]),
                                    attn_scale);
                            bwd_dk[s*N_EMBD+hs+i] =
                                bwd_dk[s*N_EMBD+hs+i] + fp_mul(fp_mul(
                                    work_attn_b[s], fwd_q[t*N_EMBD+hs+i]),
                                    attn_scale);
                        end
                    end
                end
                for (i = 0; i < N_EMBD; i = i + 1)
                    bwd_d_res[t*N_EMBD+i] = work32a[i];
            end

            for (t = 0; t < n; t = t + 1) begin
                for (i = 0; i < N_EMBD; i = i + 1)
                    work32a[i] = 64'sd0;

                for (c = 0; c < N_EMBD; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < N_EMBD; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            bwd_dq[t*N_EMBD+r], parameter_value(P_WQ+r*N_EMBD+c));
                    work32a[c] = work32a[c] + accumulator;
                end
                for (r = 0; r < N_EMBD; r = r + 1)
                    for (c = 0; c < N_EMBD; c = c + 1)
                        gradients[P_WQ+r*N_EMBD+c] =
                            gradients[P_WQ+r*N_EMBD+c] + fp_mul(
                                bwd_dq[t*N_EMBD+r], fwd_xn_attn[t*N_EMBD+c]);

                for (c = 0; c < N_EMBD; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < N_EMBD; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            bwd_dk[t*N_EMBD+r], parameter_value(P_WK+r*N_EMBD+c));
                    work32a[c] = work32a[c] + accumulator;
                end
                for (r = 0; r < N_EMBD; r = r + 1)
                    for (c = 0; c < N_EMBD; c = c + 1)
                        gradients[P_WK+r*N_EMBD+c] =
                            gradients[P_WK+r*N_EMBD+c] + fp_mul(
                                bwd_dk[t*N_EMBD+r], fwd_xn_attn[t*N_EMBD+c]);

                for (c = 0; c < N_EMBD; c = c + 1) begin
                    accumulator = 64'sd0;
                    for (r = 0; r < N_EMBD; r = r + 1)
                        accumulator = accumulator + fp_mul(
                            bwd_dv[t*N_EMBD+r], parameter_value(P_WV+r*N_EMBD+c));
                    work32a[c] = work32a[c] + accumulator;
                end
                for (r = 0; r < N_EMBD; r = r + 1)
                    for (c = 0; c < N_EMBD; c = c + 1)
                        gradients[P_WV+r*N_EMBD+c] =
                            gradients[P_WV+r*N_EMBD+c] + fp_mul(
                                bwd_dv[t*N_EMBD+r], fwd_xn_attn[t*N_EMBD+c]);

                dot = 64'sd0;
                for (i = 0; i < N_EMBD; i = i + 1)
                    dot = dot + fp_mul(work32a[i], fwd_x_in[t*N_EMBD+i]);
                nms = fp_mul(fp_from_int(N_EMBD), fwd_rms_ms_attn[t]);
                inverse_nms = fp_div(FP_ONE, nms);
                for (i = 0; i < N_EMBD; i = i + 1) begin
                    term = fp_mul(inverse_nms,
                        fp_mul(fwd_x_in[t*N_EMBD+i], dot));
                    work32b[i] = fp_mul(fwd_rms_attn[t], work32a[i]) - term;
                    work32b[i] = work32b[i] + bwd_d_res[t*N_EMBD+i];
                end

                dot = 64'sd0;
                for (i = 0; i < N_EMBD; i = i + 1)
                    dot = dot + fp_mul(work32b[i], fwd_emb[t*N_EMBD+i]);
                nms = fp_mul(fp_from_int(N_EMBD), fwd_rms_ms_init[t]);
                inverse_nms = fp_div(FP_ONE, nms);
                for (i = 0; i < N_EMBD; i = i + 1) begin
                    term = fp_mul(inverse_nms,
                        fp_mul(fwd_emb[t*N_EMBD+i], dot));
                    work32a[i] = fp_mul(fwd_rms_init[t], work32b[i]) - term;
                end
                for (i = 0; i < N_EMBD; i = i + 1) begin
                    gradients[P_WTE+tokens[t]*N_EMBD+i] =
                        gradients[P_WTE+tokens[t]*N_EMBD+i] + work32a[i];
                    gradients[P_WPE+t*N_EMBD+i] =
                        gradients[P_WPE+t*N_EMBD+i] + work32a[i];
                end
            end
        end
    endtask

    task automatic quantize_value(
        input integer which,
        input logic signed [63:0] value,
        input integer fraction_bits,
        input integer container_bits,
        output logic signed [63:0] code,
        output logic signed [63:0] reconstructed
    );
        logic signed [63:0] unclamped;
        integer dropped;
        begin
            dropped = 48 - fraction_bits;
            unclamped = trs_round_grid(value, dropped) >>> dropped;
            code = trs_quantize_code(value, fraction_bits, container_bits);
            stores[which] = stores[which] + 1'b1;
            if (code != unclamped)
                saturations[which] = saturations[which] + 1'b1;
            if ((code == 0) && (value != 0))
                underflows[which] = underflows[which] + 1'b1;
            reconstructed = code <<< dropped;
        end
    endtask

    task automatic run_adam(input integer zero_based_step);
        logic signed [63:0] learning_rate;
        logic signed [63:0] b1;
        logic signed [63:0] b2;
        logic signed [63:0] epsilon;
        logic signed [63:0] b1_correction;
        logic signed [63:0] b2_correction;
        logic signed [63:0] inverse_b1;
        logic signed [63:0] inverse_b2;
        logic signed [63:0] angle;
        logic signed [63:0] cosine;
        logic signed [63:0] lr_t;
        logic signed [63:0] gradient_value;
        logic signed [63:0] m_value;
        logic signed [63:0] v_value;
        logic signed [63:0] m_new;
        logic signed [63:0] v_new;
        logic signed [63:0] m_hat;
        logic signed [63:0] v_hat;
        logic signed [63:0] denominator;
        logic signed [63:0] update_value;
        logic signed [63:0] code;
        logic signed [63:0] reconstructed;
        integer i;
        begin
            learning_rate = FP_ONE / 100;
            b1 = FP_ONE * 9 / 10;
            b2 = FP_ONE * 95 / 100;
            epsilon = FP_ONE / 100000000;
            beta1_pow = fp_mul(beta1_pow, b1);
            beta2_pow = fp_mul(beta2_pow, b2);
            b1_correction = FP_ONE - beta1_pow;
            b2_correction = FP_ONE - beta2_pow;
            inverse_b1 = fp_div(FP_ONE, b1_correction);
            inverse_b2 = fp_div(FP_ONE, b2_correction);
            angle = fp_div(fp_mul(fp_compute_pi(),
                fp_from_int(zero_based_step)), fp_from_int(5000));
            cosine = fp_cosine(angle);
            lr_t = fp_mul(learning_rate,
                fp_mul(FP_HALF, FP_ONE + cosine));

            for (i = 0; i < N_PARAMS; i = i + 1) begin
                quantize_value(1, gradients[i], 2, 8, code, gradient_value);
                if (gradient_value > FP_ONE)
                    gradient_value = FP_ONE;
                if (gradient_value < -FP_ONE)
                    gradient_value = -FP_ONE;

                m_value = adam_m_value(i);
                v_value = adam_v_value(i);
                m_new = fp_mul(b1, m_value) +
                    fp_mul(FP_ONE - b1, gradient_value);
                quantize_value(2, m_new, 24, 32, code, reconstructed);
                adam_m_code[i] = code[31:0];
                m_new = reconstructed;

                v_new = fp_mul(b2, v_value) + fp_mul(FP_ONE - b2,
                    fp_mul(gradient_value, gradient_value));
                quantize_value(3, v_new, 30, 32, code, reconstructed);
                adam_v_code[i] = code[31:0];
                v_new = reconstructed;

                m_hat = fp_mul(m_new, inverse_b1);
                v_hat = fp_mul(v_new, inverse_b2);
                denominator = fp_sqrt_fast(v_hat) + epsilon;
                if (denominator == 0) begin
                    denom_zero = denom_zero + 1'b1;
                    denominator = 64'sd1;
                end
                update_value = parameter_value(i) - fp_div(
                    fp_mul(lr_t, m_hat), denominator);
                quantize_value(0, update_value, 12, 16, code, reconstructed);
                params_code[i] = code[15:0];
                gradients[i] = 64'sd0;
            end
            params_narrow = 1'b1;
            last_learning_rate = lr_t;
        end
    endtask

    function automatic logic [63:0] hash_params();
        logic [63:0] hash;
        integer i;
        begin
            hash = FNV_OFFSET;
            for (i = 0; i < N_PARAMS; i = i + 1)
                hash = fnv_u64(hash, parameter_value(i));
            hash_params = hash;
        end
    endfunction

    function automatic logic [63:0] hash_gradients();
        logic [63:0] hash;
        integer i;
        begin
            hash = FNV_OFFSET;
            for (i = 0; i < N_PARAMS; i = i + 1)
                hash = fnv_u64(hash, gradients[i]);
            hash_gradients = hash;
        end
    endfunction

    function automatic logic [63:0] hash_adam_m();
        logic [63:0] hash;
        integer i;
        begin
            hash = FNV_OFFSET;
            for (i = 0; i < N_PARAMS; i = i + 1)
                hash = fnv_u64(hash, adam_m_value(i));
            hash_adam_m = hash;
        end
    endfunction

    function automatic logic [63:0] hash_adam_v();
        logic [63:0] hash;
        integer i;
        begin
            hash = FNV_OFFSET;
            for (i = 0; i < N_PARAMS; i = i + 1)
                hash = fnv_u64(hash, adam_v_value(i));
            hash_adam_v = hash;
        end
    endfunction

    function automatic logic [63:0] hash_tokens(input integer n);
        logic [63:0] hash;
        integer i;
        begin
            hash = fnv_u32(FNV_OFFSET, n);
            for (i = 0; i <= n; i = i + 1)
                hash = fnv_u32(hash, tokens[i]);
            hash_tokens = hash;
        end
    endfunction

    function automatic logic [63:0] hash_activations(input integer n);
        logic [63:0] hash;
        integer i;
        integer t;
        integer h;
        integer s;
        begin
            hash = FNV_OFFSET;
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_emb[i]);
            for (i = 0; i < n; i = i + 1)
                hash = fnv_u64(hash, fwd_rms_init[i]);
            for (i = 0; i < n; i = i + 1)
                hash = fnv_u64(hash, fwd_rms_ms_init[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_x_in[i]);
            for (i = 0; i < n; i = i + 1)
                hash = fnv_u64(hash, fwd_rms_attn[i]);
            for (i = 0; i < n; i = i + 1)
                hash = fnv_u64(hash, fwd_rms_ms_attn[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_xn_attn[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_q[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_k[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_v[i]);
            for (t = 0; t < n; t = t + 1)
                for (h = 0; h < N_HEAD; h = h + 1)
                    for (s = 0; s <= t; s = s + 1)
                        hash = fnv_u64(hash,
                            fwd_attn_w[(t*N_HEAD+h)*BLOCK_SIZE+s]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_attn_out[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_x_mid[i]);
            for (i = 0; i < n; i = i + 1)
                hash = fnv_u64(hash, fwd_rms_mlp[i]);
            for (i = 0; i < n; i = i + 1)
                hash = fnv_u64(hash, fwd_rms_ms_mlp[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_xn_mlp[i]);
            for (i = 0; i < n*MLP_DIM; i = i + 1)
                hash = fnv_u64(hash, fwd_mlp_pre[i]);
            for (i = 0; i < n*MLP_DIM; i = i + 1)
                hash = fnv_u64(hash, fwd_mlp_post[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, fwd_x_out[i]);
            for (t = 0; t < n; t = t + 1)
                for (i = 0; i < VOCAB_SIZE; i = i + 1)
                    hash = fnv_u64(hash, fwd_probs[t*PROB_STRIDE+i]);
            hash_activations = hash;
        end
    endfunction

    function automatic logic [63:0] hash_backward(input integer n);
        logic [63:0] hash;
        integer i;
        begin
            hash = FNV_OFFSET;
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, bwd_dk[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, bwd_dv[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, bwd_dq[i]);
            for (i = 0; i < n*N_EMBD; i = i + 1)
                hash = fnv_u64(hash, bwd_d_res[i]);
            hash_backward = hash;
        end
    endfunction

    task automatic compose_event_hashes;
        logic [63:0] hash;
        begin
            hash = FNV_OFFSET;
            hash = fnv_u64(hash, event_params_hash);
            hash = fnv_u64(hash, event_gradients_hash);
            hash = fnv_u64(hash, event_adam_m_hash);
            hash = fnv_u64(hash, event_adam_v_hash);
            hash = fnv_u64(hash, event_rng_state);
            hash = fnv_u64(hash, event_beta1_pow);
            hash = fnv_u64(hash, event_beta2_pow);
            hash = fnv_u64(hash, event_loss);
            hash = fnv_u64(hash, event_learning_rate);
            event_state_hash = hash;
            hash = FNV_OFFSET;
            hash = fnv_u64(hash, event_state_hash);
            hash = fnv_u64(hash, event_dataset_hash);
            hash = fnv_u64(hash, event_tokenizer_hash);
            hash = fnv_u64(hash, event_tokens_hash);
            hash = fnv_u64(hash, event_activations_hash);
            hash = fnv_u64(hash, event_backward_hash);
            event_hash = hash;
        end
    endtask

    task automatic copy_counters;
        begin
            event_p_stores = stores[0];
            event_g_stores = stores[1];
            event_m_stores = stores[2];
            event_v_stores = stores[3];
            event_p_saturations = saturations[0];
            event_g_saturations = saturations[1];
            event_m_saturations = saturations[2];
            event_v_saturations = saturations[3];
            event_p_underflows = underflows[0];
            event_g_underflows = underflows[1];
            event_m_underflows = underflows[2];
            event_v_underflows = underflows[3];
            event_denom_zero = denom_zero;
        end
    endtask

    task automatic prepare_dataset_event(input logic shuffled);
        begin
            event_stage = shuffled ? EVENT_DATASET_SHUFFLED : EVENT_DATASET_PARSED;
            event_ordinal = next_ordinal;
            next_ordinal = next_ordinal + 1'b1;
            event_step = 6'd0;
            event_dataset_hash = dataset_event_dataset_hash;
            event_tokenizer_hash = dataset_event_tokenizer_hash;
            event_tokens_hash = 64'd0;
            event_params_hash = 64'd0;
            event_gradients_hash = 64'd0;
            event_adam_m_hash = 64'd0;
            event_adam_v_hash = 64'd0;
            event_activations_hash = 64'd0;
            event_backward_hash = 64'd0;
            event_rng_state = dataset_event_rng_state;
            event_beta1_pow = 64'd0;
            event_beta2_pow = 64'd0;
            event_loss = 64'd0;
            event_learning_rate = 64'd0;
            copy_counters();
            compose_event_hashes();
        end
    endtask

    task automatic prepare_training_event(
        input logic [2:0] stage_value,
        input integer step_value,
        input logic include_tokens,
        input logic include_activations,
        input logic include_backward
    );
        begin
            event_stage = stage_value;
            event_ordinal = next_ordinal;
            next_ordinal = next_ordinal + 1'b1;
            event_step = step_value;
            event_dataset_hash = dataset_hash;
            event_tokenizer_hash = tokenizer_hash;
            event_tokens_hash = include_tokens ? hash_tokens(token_count) : 64'd0;
            event_params_hash = hash_params();
            event_gradients_hash = hash_gradients();
            event_adam_m_hash = hash_adam_m();
            event_adam_v_hash = hash_adam_v();
            event_activations_hash = include_activations
                ? hash_activations(token_count) : 64'd0;
            event_backward_hash = include_backward
                ? hash_backward(token_count) : 64'd0;
            event_rng_state = rng_state;
            event_beta1_pow = beta1_pow;
            event_beta2_pow = beta2_pow;
            event_loss = (stage_value == EVENT_INITIALIZED) ? 64'd0 : last_loss;
            event_learning_rate = (stage_value == EVENT_ADAM ||
                stage_value == EVENT_COMPLETE) ? last_learning_rate : 64'd0;
            copy_counters();
            compose_event_hashes();
        end
    endtask

    integer reset_index;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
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
            event_rng_state <= 64'd42;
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
            run_stop_after <= 6'd1;
            step_index <= 6'd0;
            next_ordinal <= 7'd0;
            rng_state <= 64'd42;
            params_narrow <= 1'b0;
            beta1_pow <= FP_ONE;
            beta2_pow <= FP_ONE;
            last_loss <= 64'sd0;
            last_learning_rate <= 64'sd0;
            dataset_hash <= 64'd0;
            tokenizer_hash <= 64'd0;
            current_doc_offset <= 18'd0;
            current_doc_length <= 8'd0;
            doc_bytes_to_read <= 8'd0;
            doc_byte_index <= 8'd0;
            token_count <= 6'd0;
            denom_zero <= 64'd0;
            for (reset_index = 0; reset_index < 4; reset_index = reset_index + 1) begin
                stores[reset_index] <= 64'd0;
                saturations[reset_index] <= 64'd0;
                underflows[reset_index] <= 64'd0;
            end
        end else begin
            if (busy)
                cycle_count <= cycle_count + 1'b1;
            case (state)
                ST_IDLE: begin
                    event_valid <= 1'b0;
                    done <= 1'b0;
                    busy <= 1'b0;
                    error <= 1'b0;
                    cycle_count <= 32'd0;
                    if (start_valid && start_ready) begin
                        if (stop_after == 0 || stop_after > 32) begin
                            error <= 1'b1;
                            done <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            run_stop_after <= stop_after;
                            next_ordinal <= 7'd0;
                            busy <= 1'b1;
                            state <= ST_DATA_WAIT;
                        end
                    end
                end

                ST_DATA_WAIT: begin
                    if (dataset_error) begin
                        error <= 1'b1;
                        state <= ST_DONE;
                    end else if (dataset_event_valid && dataset_event_ready) begin
                        prepare_dataset_event(dataset_event_shuffled);
                        event_valid <= 1'b1;
                        state <= ST_DATA_EVENT;
                    end
                end

                ST_DATA_EVENT: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        if (event_stage == EVENT_DATASET_SHUFFLED) begin
                            dataset_hash <= event_dataset_hash;
                            tokenizer_hash <= event_tokenizer_hash;
                            rng_state <= event_rng_state;
                            state <= ST_INITIALIZE;
                        end else begin
                            state <= ST_DATA_WAIT;
                        end
                    end
                end

                ST_INITIALIZE: begin
                    initialize_model();
                    prepare_training_event(EVENT_INITIALIZED, 0, 1'b0, 1'b0, 1'b0);
                    event_valid <= 1'b1;
                    state <= ST_INITIALIZED_EVENT;
                end

                ST_INITIALIZED_EVENT: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        step_index <= 6'd0;
                        state <= ST_DOC_SETUP;
                    end
                end

                ST_DOC_SETUP: begin
                    if (!dataset_done || !dataset_lookup_ready) begin
                        if (dataset_error) begin
                            error <= 1'b1;
                            state <= ST_DONE;
                        end
                    end else begin
                        current_doc_offset <= dataset_lookup_offset;
                        current_doc_length <= dataset_lookup_length;
                        doc_bytes_to_read <= dataset_lookup_length < BLOCK_SIZE
                            ? dataset_lookup_length : BLOCK_SIZE;
                        doc_byte_index <= 8'd0;
                        tokens[0] <= dataset_bos_token;
                        token_count <= (dataset_lookup_length + 1 < BLOCK_SIZE)
                            ? dataset_lookup_length + 1'b1 : BLOCK_SIZE;
                        if (dataset_lookup_length == 0) begin
                            tokens[1] <= dataset_bos_token;
                            state <= ST_FORWARD;
                        end else begin
                            state <= ST_DOC_REQ;
                        end
                    end
                end

                ST_DOC_REQ: begin
                    if (corpus_req_valid && corpus_req_ready)
                        state <= ST_DOC_RSP;
                end

                ST_DOC_RSP: begin
                    if (corpus_rsp_valid && corpus_rsp_ready) begin
                        if (dataset_char_token == 8'hff) begin
                            error <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            tokens[doc_byte_index+1] <= dataset_char_token;
                            if (doc_byte_index + 1'b1 == doc_bytes_to_read) begin
                                if (current_doc_length < BLOCK_SIZE)
                                    tokens[current_doc_length+1] <= dataset_bos_token;
                                state <= ST_FORWARD;
                            end else begin
                                doc_byte_index <= doc_byte_index + 1'b1;
                                state <= ST_DOC_REQ;
                            end
                        end
                    end
                end

                ST_FORWARD: begin
                    run_forward(token_count, last_loss);
                    state <= ST_FORWARD_EVENT;
                end

                ST_FORWARD_EVENT: begin
                    prepare_training_event(EVENT_FORWARD, step_index + 1'b1,
                        1'b1, 1'b1, 1'b0);
                    event_valid <= 1'b1;
                    state <= ST_BACKWARD;
                end

                ST_BACKWARD: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        run_backward(token_count);
                        state <= ST_BACKWARD_EVENT;
                    end
                end

                ST_BACKWARD_EVENT: begin
                    prepare_training_event(EVENT_BACKWARD, step_index + 1'b1,
                        1'b1, 1'b1, 1'b1);
                    event_valid <= 1'b1;
                    state <= ST_ADAM;
                end

                ST_ADAM: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        run_adam(step_index);
                        state <= ST_ADAM_EVENT;
                    end
                end

                ST_ADAM_EVENT: begin
                    prepare_training_event(EVENT_ADAM, step_index + 1'b1,
                        1'b1, 1'b0, 1'b0);
                    event_valid <= 1'b1;
                    state <= ST_COMPLETE;
                end

                ST_COMPLETE: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        if (step_index + 1'b1 == run_stop_after) begin
                            step_index <= step_index + 1'b1;
                            state <= ST_COMPLETE_EVENT;
                        end else begin
                            step_index <= step_index + 1'b1;
                            state <= ST_DOC_SETUP;
                        end
                    end
                end

                ST_COMPLETE_EVENT: begin
                    prepare_training_event(EVENT_COMPLETE, step_index,
                        1'b0, 1'b0, 1'b0);
                    event_valid <= 1'b1;
                    state <= ST_DONE;
                end

                ST_DONE: begin
                    if (event_valid && event_ready)
                        event_valid <= 1'b0;
                    if (!event_valid) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
