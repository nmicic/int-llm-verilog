// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Scheduled dataset parser, Fisher-Yates shuffle, tokenizer, and lookup path.
// Document lengths/tokenizer bytes and shuffled order occupy independent
// simple-dual-port EBR regions. Document offsets are reconstructed from the
// accepted non-empty-line dataset contract.
module training_fit_dataset_frontend #(
    parameter integer CORPUS_BYTES = 228145,
    parameter integer EXPECTED_DOCUMENTS = 32033
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,

    output logic        corpus_req_valid,
    input  wire         corpus_req_ready,
    output logic [17:0] corpus_req_addr,
    input  wire         corpus_rsp_valid,
    output logic        corpus_rsp_ready,
    input  wire [7:0]   corpus_rsp_data,

    output wire         fnv_req_valid,
    input  wire         fnv_req_ready,
    output wire [63:0]  fnv_req_hash,
    output wire [7:0]   fnv_req_byte,
    input  wire         fnv_rsp_valid,
    output wire         fnv_rsp_ready,
    input  wire [15:0]  fnv_rsp_limb,
    input  wire [1:0]   fnv_rsp_limb_index,
    input  wire         fnv_rsp_last,

    output logic        event_valid,
    input  wire         event_ready,
    output logic        event_shuffled,
    output logic [63:0] event_dataset_hash,
    output logic [63:0] event_tokenizer_hash,
    output logic [63:0] event_rng_state,

    input  wire         lookup_valid,
    output wire         lookup_ready,
    input  wire [15:0]  lookup_position,
    output logic [17:0] lookup_offset,
    output logic [7:0]  lookup_length,
    input  wire [7:0]   char_lookup,
    output logic [7:0]  char_token,

    output logic        done,
    output logic        error,
    output logic [15:0] document_count,
    output logic [7:0]  tokenizer_count,
    output logic [7:0]  bos_token
);
    localparam integer LENGTH_CHAR_ENTRIES = EXPECTED_DOCUMENTS + 128;
    localparam logic [17:0] CORPUS_LAST = 18'(CORPUS_BYTES - 1);
    localparam logic [15:0] DOCUMENT_LAST = 16'(EXPECTED_DOCUMENTS - 1);
    localparam logic [15:0] EXPECTED_LF = 16'(EXPECTED_DOCUMENTS - 1);
    localparam logic [14:0] TOKENIZER_BASE = 15'(EXPECTED_DOCUMENTS);
    localparam logic [63:0] FNV_OFFSET = 64'hcbf2_9ce4_8422_2325;

    typedef enum logic [5:0] {
        ST_IDLE,
        ST_PARSE_REQ,
        ST_PARSE_RSP,
        ST_PARSE_FINISH,
        ST_HASH_BYTE_REQUEST,
        ST_HASH_BYTE_RESPONSE,
        ST_PARSED_DOC_SELECT,
        ST_PARSED_LENGTH_REQ,
        ST_PARSED_LENGTH_CAPTURE,
        ST_PARSED_CORPUS_REQ,
        ST_PARSED_CORPUS_RSP,
        ST_EMIT_PARSED,
        ST_SHUFFLE_RNG,
        ST_SHUFFLE_MODULO,
        ST_SHUFFLE_I_REQ,
        ST_SHUFFLE_I_CAPTURE,
        ST_SHUFFLE_J_REQ,
        ST_SHUFFLE_J_CAPTURE,
        ST_SHUFFLE_WRITE_I,
        ST_SHUFFLE_WRITE_J,
        ST_TOKENIZER_SCAN,
        ST_TOKENIZER_HASH_INIT,
        ST_TOKENIZER_CHAR_REQ,
        ST_TOKENIZER_CHAR_CAPTURE,
        ST_TOKENIZER_BOS_INIT,
        ST_TOKENIZER_COUNT_INIT,
        ST_SHUFFLED_HASH_INIT,
        ST_SHUFFLED_DOC_SELECT,
        ST_SHUFFLED_ORDER_REQ,
        ST_SHUFFLED_ORDER_CAPTURE,
        ST_SHUFFLED_LENGTH_REQ,
        ST_SHUFFLED_LENGTH_CAPTURE,
        ST_SHUFFLED_OFFSET_REQ,
        ST_SHUFFLED_OFFSET_CAPTURE,
        ST_SHUFFLED_LENGTH_HASH_INIT,
        ST_SHUFFLED_CORPUS_REQ,
        ST_SHUFFLED_CORPUS_RSP,
        ST_EMIT_SHUFFLED,
        ST_DONE,
        ST_LOOKUP_ORDER_REQ,
        ST_LOOKUP_ORDER_CAPTURE,
        ST_LOOKUP_LENGTH_REQ,
        ST_LOOKUP_LENGTH_CAPTURE,
        ST_LOOKUP_OFFSET_REQ,
        ST_LOOKUP_OFFSET_CAPTURE,
        ST_LOOKUP_CHAR_SELECT,
        ST_LOOKUP_CHAR_REQ,
        ST_LOOKUP_CHAR_CAPTURE,
        ST_LOOKUP_RESULT
    } state_t;

    typedef enum logic [2:0] {
        HASH_PARSED_COUNT,
        HASH_PARSED_LENGTH,
        HASH_TOKENIZER_COUNT,
        HASH_TOKENIZER_BOS,
        HASH_TOKENIZER_FINAL_COUNT,
        HASH_SHUFFLED_COUNT,
        HASH_SHUFFLED_LENGTH
    } hash_context_t;

    typedef enum logic [1:0] {
        HASH_BYTE_U32,
        HASH_BYTE_PARSED_CORPUS,
        HASH_BYTE_TOKENIZER_CHAR,
        HASH_BYTE_SHUFFLED_CORPUS
    } hash_byte_context_t;

    state_t state;
    hash_context_t hash_context;
    hash_byte_context_t hash_byte_context;

    logic d_read_enable;
    logic [14:0] d_read_address;
    logic [7:0] d_read_data;
    logic d_write_enable;
    logic [14:0] d_write_address;
    logic [7:0] d_write_data;

    logic o_read_enable;
    logic [14:0] o_read_address;
    logic [15:0] o_read_data;
    logic o_write_enable;
    logic [14:0] o_write_address;
    logic [15:0] o_write_data;

    training_fit_sdp_ram #(
        .WIDTH(8),
        .DEPTH(LENGTH_CHAR_ENTRIES),
        .ADDR_WIDTH(15)
    ) length_tokenizer_store (
        .clk(clk),
        .read_enable(d_read_enable),
        .read_address(d_read_address),
        .read_data(d_read_data),
        .write_enable(d_write_enable),
        .write_address(d_write_address),
        .write_data(d_write_data)
    );

    training_fit_sdp_ram #(
        .WIDTH(16),
        .DEPTH(EXPECTED_DOCUMENTS),
        .ADDR_WIDTH(15)
    ) order_store (
        .clk(clk),
        .read_enable(o_read_enable),
        .read_address(o_read_address),
        .read_data(o_read_data),
        .write_enable(o_write_enable),
        .write_address(o_write_address),
        .write_data(o_write_data)
    );

    logic [17:0] parse_address;
    logic [7:0] current_doc_length;
    logic [15:0] lf_count;
    logic [255:0] seen_chars;

    logic [63:0] hash_value;
    logic [63:0] hash_shift;
    logic [3:0] hash_bytes_remaining;
    wire [63:0] fnv_completed_hash = {fnv_rsp_limb, hash_value[47:0]};

    logic [15:0] hash_doc_position;
    logic [15:0] hash_doc_id;
    logic [7:0] hash_doc_length;
    logic [7:0] hash_byte_index;
    logic [17:0] hash_doc_offset;
    logic [15:0] offset_scan_index;
    logic [17:0] offset_accumulator;

    logic [15:0] shuffle_index;
    logic [15:0] shuffle_swap_index;
    logic [15:0] shuffle_saved_i;
    logic [15:0] shuffle_saved_j;
    logic [63:0] rng_state;
    logic [15:0] modulo_divisor;
    logic [15:0] modulo_remainder;
    logic [5:0] modulo_bit_index;

    logic [8:0] tokenizer_scan;
    logic [7:0] tokenizer_hash_index;
    logic [63:0] tokenizer_hash_reg;

    logic [15:0] lookup_position_latched;
    logic [7:0] lookup_char_latched;
    logic [15:0] lookup_doc_id;
    logic [15:0] lookup_scan_index;
    logic [17:0] lookup_offset_accumulator;
    logic [7:0] lookup_char_index;

    function automatic logic [63:0] xorshift64(
        input logic [63:0] value
    );
        logic [63:0] next;
        begin
            next = value ^ (value << 13);
            next = next ^ (next >> 7);
            next = next ^ (next << 17);
            xorshift64 = next;
        end
    endfunction

    wire [16:0] modulo_candidate =
        {modulo_remainder, rng_state[modulo_bit_index]};
    wire [16:0] modulo_reduced =
        (modulo_candidate >= {1'b0, modulo_divisor})
            ? modulo_candidate - {1'b0, modulo_divisor}
            : modulo_candidate;

    wire parse_transfer = (state == ST_PARSE_RSP) &&
        corpus_rsp_valid && corpus_rsp_ready;
    wire parse_line_end = parse_transfer && (corpus_rsp_data == 8'h0a) &&
        (current_doc_length != 8'd0);
    wire parse_final_doc = parse_transfer && (parse_address == CORPUS_LAST) &&
        (corpus_rsp_data != 8'h0a);

    assign start_ready = state == ST_IDLE;
    assign lookup_ready = state == ST_LOOKUP_RESULT;
    assign fnv_req_valid = state == ST_HASH_BYTE_REQUEST;
    assign fnv_req_hash = hash_value;
    assign fnv_req_byte = hash_shift[7:0];
    assign fnv_rsp_ready = state == ST_HASH_BYTE_RESPONSE;

    always_comb begin
        corpus_req_valid = (state == ST_PARSE_REQ) ||
                           (state == ST_PARSED_CORPUS_REQ) ||
                           (state == ST_SHUFFLED_CORPUS_REQ);
        case (state)
            ST_PARSED_CORPUS_REQ, ST_PARSED_CORPUS_RSP,
            ST_SHUFFLED_CORPUS_REQ, ST_SHUFFLED_CORPUS_RSP:
                corpus_req_addr = hash_doc_offset +
                    {10'd0, hash_byte_index};
            default: corpus_req_addr = parse_address;
        endcase
        corpus_rsp_ready = (state == ST_PARSE_RSP) ||
                           (state == ST_PARSED_CORPUS_RSP) ||
                           (state == ST_SHUFFLED_CORPUS_RSP);

        d_read_enable = 1'b0;
        d_read_address = 15'd0;
        case (state)
            ST_PARSED_LENGTH_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = hash_doc_position[14:0];
            end
            ST_TOKENIZER_CHAR_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = TOKENIZER_BASE +
                    {7'd0, tokenizer_hash_index};
            end
            ST_SHUFFLED_LENGTH_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = hash_doc_id[14:0];
            end
            ST_SHUFFLED_OFFSET_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = offset_scan_index[14:0];
            end
            ST_LOOKUP_LENGTH_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = lookup_doc_id[14:0];
            end
            ST_LOOKUP_OFFSET_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = lookup_scan_index[14:0];
            end
            ST_LOOKUP_CHAR_REQ: begin
                d_read_enable = 1'b1;
                d_read_address = TOKENIZER_BASE +
                    {7'd0, lookup_char_index};
            end
            default: begin end
        endcase

        d_write_enable = parse_line_end || parse_final_doc ||
            ((state == ST_TOKENIZER_SCAN) &&
             (tokenizer_scan < 9'd256) &&
             seen_chars[tokenizer_scan[7:0]]);
        d_write_address = document_count[14:0];
        d_write_data = current_doc_length;
        if (parse_final_doc)
            d_write_data = current_doc_length + 8'd1;
        if (state == ST_TOKENIZER_SCAN) begin
            d_write_address = TOKENIZER_BASE + {7'd0, tokenizer_count};
            d_write_data = tokenizer_scan[7:0];
        end

        o_read_enable = 1'b0;
        o_read_address = 15'd0;
        case (state)
            ST_SHUFFLE_I_REQ: begin
                o_read_enable = 1'b1;
                o_read_address = shuffle_index[14:0];
            end
            ST_SHUFFLE_J_REQ: begin
                o_read_enable = 1'b1;
                o_read_address = shuffle_swap_index[14:0];
            end
            ST_SHUFFLED_ORDER_REQ: begin
                o_read_enable = 1'b1;
                o_read_address = hash_doc_position[14:0];
            end
            ST_LOOKUP_ORDER_REQ: begin
                o_read_enable = 1'b1;
                o_read_address = lookup_position_latched[14:0];
            end
            default: begin end
        endcase

        o_write_enable = parse_line_end || parse_final_doc ||
                         (state == ST_SHUFFLE_WRITE_I) ||
                         (state == ST_SHUFFLE_WRITE_J);
        o_write_address = document_count[14:0];
        o_write_data = document_count;
        if (state == ST_SHUFFLE_WRITE_I) begin
            o_write_address = shuffle_index[14:0];
            o_write_data = shuffle_saved_j;
        end else if (state == ST_SHUFFLE_WRITE_J) begin
            o_write_address = shuffle_swap_index[14:0];
            o_write_data = shuffle_saved_i;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            hash_context <= HASH_PARSED_COUNT;
            hash_byte_context <= HASH_BYTE_U32;
            parse_address <= 18'd0;
            current_doc_length <= 8'd0;
            lf_count <= 16'd0;
            seen_chars <= 256'd0;
            document_count <= 16'd0;
            tokenizer_count <= 8'd0;
            bos_token <= 8'd0;
            hash_value <= FNV_OFFSET;
            hash_shift <= 64'd0;
            hash_bytes_remaining <= 4'd0;
            hash_doc_position <= 16'd0;
            hash_doc_id <= 16'd0;
            hash_doc_length <= 8'd0;
            hash_byte_index <= 8'd0;
            hash_doc_offset <= 18'd0;
            offset_scan_index <= 16'd0;
            offset_accumulator <= 18'd0;
            shuffle_index <= 16'd0;
            shuffle_swap_index <= 16'd0;
            shuffle_saved_i <= 16'd0;
            shuffle_saved_j <= 16'd0;
            rng_state <= 64'd42;
            modulo_divisor <= 16'd1;
            modulo_remainder <= 16'd0;
            modulo_bit_index <= 6'd0;
            tokenizer_scan <= 9'd0;
            tokenizer_hash_index <= 8'd0;
            tokenizer_hash_reg <= 64'd0;
            lookup_position_latched <= 16'd0;
            lookup_char_latched <= 8'd0;
            lookup_doc_id <= 16'd0;
            lookup_scan_index <= 16'd0;
            lookup_offset_accumulator <= 18'd0;
            lookup_char_index <= 8'd0;
            lookup_offset <= 18'd0;
            lookup_length <= 8'd0;
            char_token <= 8'hff;
            event_valid <= 1'b0;
            event_shuffled <= 1'b0;
            event_dataset_hash <= 64'd0;
            event_tokenizer_hash <= 64'd0;
            event_rng_state <= 64'd42;
            done <= 1'b0;
            error <= 1'b0;
        end else begin
            case (state)
                ST_IDLE: begin
                    event_valid <= 1'b0;
                    done <= 1'b0;
                    error <= 1'b0;
                    if (start_valid) begin
                        parse_address <= 18'd0;
                        current_doc_length <= 8'd0;
                        lf_count <= 16'd0;
                        seen_chars <= 256'd0;
                        document_count <= 16'd0;
                        tokenizer_count <= 8'd0;
                        bos_token <= 8'd0;
                        rng_state <= 64'd42;
                        tokenizer_hash_reg <= 64'd0;
                        state <= ST_PARSE_REQ;
                    end
                end

                ST_PARSE_REQ: begin
                    if (corpus_req_valid && corpus_req_ready)
                        state <= ST_PARSE_RSP;
                end

                ST_PARSE_RSP: begin
                    if (corpus_rsp_valid && corpus_rsp_ready) begin
                        if (corpus_rsp_data == 8'h0a) begin
                            lf_count <= lf_count + 16'd1;
                            if (current_doc_length != 8'd0)
                                document_count <= document_count + 16'd1;
                            current_doc_length <= 8'd0;
                        end else begin
                            seen_chars[corpus_rsp_data] <= 1'b1;
                            if (current_doc_length == 8'hff)
                                error <= 1'b1;
                            else
                                current_doc_length <= current_doc_length + 8'd1;
                        end

                        if (parse_address == CORPUS_LAST) begin
                            if (corpus_rsp_data != 8'h0a)
                                document_count <= document_count + 16'd1;
                            state <= ST_PARSE_FINISH;
                        end else begin
                            parse_address <= parse_address + 18'd1;
                            state <= ST_PARSE_REQ;
                        end
                    end
                end

                ST_PARSE_FINISH: begin
                    if ((document_count != 16'(EXPECTED_DOCUMENTS)) ||
                        (lf_count != EXPECTED_LF))
                        error <= 1'b1;
                    hash_value <= FNV_OFFSET;
                    hash_shift <= {48'd0, document_count};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_PARSED_COUNT;
                    hash_byte_context <= HASH_BYTE_U32;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_HASH_BYTE_REQUEST: begin
                    if (fnv_req_valid && fnv_req_ready)
                        state <= ST_HASH_BYTE_RESPONSE;
                end

                ST_HASH_BYTE_RESPONSE: begin
                    if (fnv_rsp_valid && fnv_rsp_ready) begin
                        case (fnv_rsp_limb_index)
                            2'd0: hash_value[15:0] <= fnv_rsp_limb;
                            2'd1: hash_value[31:16] <= fnv_rsp_limb;
                            2'd2: hash_value[47:32] <= fnv_rsp_limb;
                            default: hash_value[63:48] <= fnv_rsp_limb;
                        endcase
                        if (fnv_rsp_last) begin
                            case (hash_byte_context)
                                HASH_BYTE_U32: begin
                                    hash_shift <= hash_shift >> 8;
                                    if (hash_bytes_remaining > 4'd1) begin
                                        hash_bytes_remaining <=
                                            hash_bytes_remaining - 4'd1;
                                        state <= ST_HASH_BYTE_REQUEST;
                                    end else begin
                                        hash_bytes_remaining <= 4'd0;
                                        case (hash_context)
                                            HASH_PARSED_COUNT: begin
                                                hash_doc_position <= 16'd0;
                                                hash_doc_offset <= 18'd0;
                                                state <= ST_PARSED_DOC_SELECT;
                                            end
                                            HASH_PARSED_LENGTH: begin
                                                hash_byte_index <= 8'd0;
                                                state <= ST_PARSED_CORPUS_REQ;
                                            end
                                            HASH_TOKENIZER_COUNT: begin
                                                tokenizer_hash_index <= 8'd0;
                                                if (tokenizer_count == 8'd0)
                                                    state <=
                                                        ST_TOKENIZER_BOS_INIT;
                                                else
                                                    state <=
                                                        ST_TOKENIZER_CHAR_REQ;
                                            end
                                            HASH_TOKENIZER_BOS:
                                                state <=
                                                    ST_TOKENIZER_COUNT_INIT;
                                            HASH_TOKENIZER_FINAL_COUNT: begin
                                                tokenizer_hash_reg <=
                                                    fnv_completed_hash;
                                                state <=
                                                    ST_SHUFFLED_HASH_INIT;
                                            end
                                            HASH_SHUFFLED_COUNT: begin
                                                hash_doc_position <= 16'd0;
                                                state <=
                                                    ST_SHUFFLED_DOC_SELECT;
                                            end
                                            default: begin
                                                hash_byte_index <= 8'd0;
                                                state <=
                                                    ST_SHUFFLED_CORPUS_REQ;
                                            end
                                        endcase
                                    end
                                end
                                HASH_BYTE_PARSED_CORPUS: begin
                                    if (hash_byte_index + 8'd1 ==
                                        hash_doc_length) begin
                                        hash_doc_offset <= hash_doc_offset +
                                            {10'd0, hash_doc_length} + 18'd1;
                                        hash_doc_position <=
                                            hash_doc_position + 16'd1;
                                        state <= ST_PARSED_DOC_SELECT;
                                    end else begin
                                        hash_byte_index <=
                                            hash_byte_index + 8'd1;
                                        state <= ST_PARSED_CORPUS_REQ;
                                    end
                                end
                                HASH_BYTE_TOKENIZER_CHAR: begin
                                    if (tokenizer_hash_index + 8'd1 ==
                                        tokenizer_count) begin
                                        state <= ST_TOKENIZER_BOS_INIT;
                                    end else begin
                                        tokenizer_hash_index <=
                                            tokenizer_hash_index + 8'd1;
                                        state <= ST_TOKENIZER_CHAR_REQ;
                                    end
                                end
                                default: begin
                                    if (hash_byte_index + 8'd1 ==
                                        hash_doc_length) begin
                                        hash_doc_position <=
                                            hash_doc_position + 16'd1;
                                        state <= ST_SHUFFLED_DOC_SELECT;
                                    end else begin
                                        hash_byte_index <=
                                            hash_byte_index + 8'd1;
                                        state <= ST_SHUFFLED_CORPUS_REQ;
                                    end
                                end
                            endcase
                        end
                    end
                end

                ST_PARSED_DOC_SELECT: begin
                    if (hash_doc_position == document_count) begin
                        event_dataset_hash <= hash_value;
                        event_tokenizer_hash <= 64'd0;
                        event_rng_state <= rng_state;
                        event_shuffled <= 1'b0;
                        event_valid <= 1'b1;
                        state <= ST_EMIT_PARSED;
                    end else begin
                        state <= ST_PARSED_LENGTH_REQ;
                    end
                end

                ST_PARSED_LENGTH_REQ:
                    state <= ST_PARSED_LENGTH_CAPTURE;

                ST_PARSED_LENGTH_CAPTURE: begin
                    hash_doc_length <= d_read_data;
                    hash_shift <= {56'd0, d_read_data};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_PARSED_LENGTH;
                    hash_byte_context <= HASH_BYTE_U32;
                    if (d_read_data == 8'd0)
                        error <= 1'b1;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_PARSED_CORPUS_REQ: begin
                    if (corpus_req_valid && corpus_req_ready)
                        state <= ST_PARSED_CORPUS_RSP;
                end

                ST_PARSED_CORPUS_RSP: begin
                    if (corpus_rsp_valid && corpus_rsp_ready) begin
                        hash_shift <= {56'd0, corpus_rsp_data};
                        hash_byte_context <= HASH_BYTE_PARSED_CORPUS;
                        state <= ST_HASH_BYTE_REQUEST;
                    end
                end

                ST_EMIT_PARSED: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        shuffle_index <= document_count - 16'd1;
                        state <= ST_SHUFFLE_RNG;
                    end
                end

                ST_SHUFFLE_RNG: begin
                    rng_state <= xorshift64(rng_state);
                    modulo_divisor <= shuffle_index + 16'd1;
                    modulo_remainder <= 16'd0;
                    modulo_bit_index <= 6'd63;
                    state <= ST_SHUFFLE_MODULO;
                end

                ST_SHUFFLE_MODULO: begin
                    modulo_remainder <= modulo_reduced[15:0];
                    if (modulo_bit_index == 6'd0) begin
                        shuffle_swap_index <= modulo_reduced[15:0];
                        state <= ST_SHUFFLE_I_REQ;
                    end else begin
                        modulo_bit_index <= modulo_bit_index - 6'd1;
                    end
                end

                ST_SHUFFLE_I_REQ:
                    state <= ST_SHUFFLE_I_CAPTURE;

                ST_SHUFFLE_I_CAPTURE: begin
                    shuffle_saved_i <= o_read_data;
                    state <= ST_SHUFFLE_J_REQ;
                end

                ST_SHUFFLE_J_REQ:
                    state <= ST_SHUFFLE_J_CAPTURE;

                ST_SHUFFLE_J_CAPTURE: begin
                    shuffle_saved_j <= o_read_data;
                    state <= ST_SHUFFLE_WRITE_I;
                end

                ST_SHUFFLE_WRITE_I:
                    state <= ST_SHUFFLE_WRITE_J;

                ST_SHUFFLE_WRITE_J: begin
                    if (shuffle_index == 16'd1) begin
                        tokenizer_scan <= 9'd0;
                        tokenizer_count <= 8'd0;
                        state <= ST_TOKENIZER_SCAN;
                    end else begin
                        shuffle_index <= shuffle_index - 16'd1;
                        state <= ST_SHUFFLE_RNG;
                    end
                end

                ST_TOKENIZER_SCAN: begin
                    if (seen_chars[tokenizer_scan[7:0]])
                        tokenizer_count <= tokenizer_count + 8'd1;
                    if (tokenizer_scan == 9'd255) begin
                        bos_token <= tokenizer_count +
                            (seen_chars[tokenizer_scan[7:0]] ? 8'd1 : 8'd0);
                        state <= ST_TOKENIZER_HASH_INIT;
                    end else begin
                        tokenizer_scan <= tokenizer_scan + 9'd1;
                    end
                end

                ST_TOKENIZER_HASH_INIT: begin
                    hash_value <= FNV_OFFSET;
                    hash_shift <= {56'd0, tokenizer_count};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_TOKENIZER_COUNT;
                    hash_byte_context <= HASH_BYTE_U32;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_TOKENIZER_CHAR_REQ:
                    state <= ST_TOKENIZER_CHAR_CAPTURE;

                ST_TOKENIZER_CHAR_CAPTURE: begin
                    hash_shift <= {56'd0, d_read_data};
                    hash_byte_context <= HASH_BYTE_TOKENIZER_CHAR;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_TOKENIZER_BOS_INIT: begin
                    hash_shift <= {56'd0, tokenizer_count + 8'd1};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_TOKENIZER_BOS;
                    hash_byte_context <= HASH_BYTE_U32;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_TOKENIZER_COUNT_INIT: begin
                    hash_shift <= {56'd0, tokenizer_count};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_TOKENIZER_FINAL_COUNT;
                    hash_byte_context <= HASH_BYTE_U32;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_SHUFFLED_HASH_INIT: begin
                    hash_value <= FNV_OFFSET;
                    hash_shift <= {48'd0, document_count};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_SHUFFLED_COUNT;
                    hash_byte_context <= HASH_BYTE_U32;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_SHUFFLED_DOC_SELECT: begin
                    if (hash_doc_position == document_count) begin
                        event_dataset_hash <= hash_value;
                        event_tokenizer_hash <= tokenizer_hash_reg;
                        event_rng_state <= rng_state;
                        event_shuffled <= 1'b1;
                        event_valid <= 1'b1;
                        state <= ST_EMIT_SHUFFLED;
                    end else begin
                        state <= ST_SHUFFLED_ORDER_REQ;
                    end
                end

                ST_SHUFFLED_ORDER_REQ:
                    state <= ST_SHUFFLED_ORDER_CAPTURE;

                ST_SHUFFLED_ORDER_CAPTURE: begin
                    hash_doc_id <= o_read_data;
                    state <= ST_SHUFFLED_LENGTH_REQ;
                end

                ST_SHUFFLED_LENGTH_REQ:
                    state <= ST_SHUFFLED_LENGTH_CAPTURE;

                ST_SHUFFLED_LENGTH_CAPTURE: begin
                    hash_doc_length <= d_read_data;
                    offset_scan_index <= 16'd0;
                    offset_accumulator <= 18'd0;
                    if (d_read_data == 8'd0)
                        error <= 1'b1;
                    if (hash_doc_id == 16'd0) begin
                        hash_doc_offset <= 18'd0;
                        state <= ST_SHUFFLED_LENGTH_HASH_INIT;
                    end else begin
                        state <= ST_SHUFFLED_OFFSET_REQ;
                    end
                end

                ST_SHUFFLED_OFFSET_REQ:
                    state <= ST_SHUFFLED_OFFSET_CAPTURE;

                ST_SHUFFLED_OFFSET_CAPTURE: begin
                    offset_accumulator <= offset_accumulator +
                        {10'd0, d_read_data} + 18'd1;
                    if (offset_scan_index + 16'd1 == hash_doc_id) begin
                        hash_doc_offset <= offset_accumulator +
                            {10'd0, d_read_data} + 18'd1;
                        state <= ST_SHUFFLED_LENGTH_HASH_INIT;
                    end else begin
                        offset_scan_index <= offset_scan_index + 16'd1;
                        state <= ST_SHUFFLED_OFFSET_REQ;
                    end
                end

                ST_SHUFFLED_LENGTH_HASH_INIT: begin
                    hash_shift <= {56'd0, hash_doc_length};
                    hash_bytes_remaining <= 4'd4;
                    hash_context <= HASH_SHUFFLED_LENGTH;
                    hash_byte_context <= HASH_BYTE_U32;
                    state <= ST_HASH_BYTE_REQUEST;
                end

                ST_SHUFFLED_CORPUS_REQ: begin
                    if (corpus_req_valid && corpus_req_ready)
                        state <= ST_SHUFFLED_CORPUS_RSP;
                end

                ST_SHUFFLED_CORPUS_RSP: begin
                    if (corpus_rsp_valid && corpus_rsp_ready) begin
                        hash_shift <= {56'd0, corpus_rsp_data};
                        hash_byte_context <= HASH_BYTE_SHUFFLED_CORPUS;
                        state <= ST_HASH_BYTE_REQUEST;
                    end
                end

                ST_EMIT_SHUFFLED: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        done <= 1'b1;
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    done <= 1'b1;
                    if (lookup_valid) begin
                        lookup_position_latched <= lookup_position;
                        lookup_char_latched <= char_lookup;
                        char_token <= 8'hff;
                        if (lookup_position < document_count)
                            state <= ST_LOOKUP_ORDER_REQ;
                        else begin
                            lookup_offset <= 18'd0;
                            lookup_length <= 8'd0;
                            state <= ST_LOOKUP_CHAR_SELECT;
                        end
                    end
                end

                ST_LOOKUP_ORDER_REQ:
                    state <= ST_LOOKUP_ORDER_CAPTURE;

                ST_LOOKUP_ORDER_CAPTURE: begin
                    lookup_doc_id <= o_read_data;
                    state <= ST_LOOKUP_LENGTH_REQ;
                end

                ST_LOOKUP_LENGTH_REQ:
                    state <= ST_LOOKUP_LENGTH_CAPTURE;

                ST_LOOKUP_LENGTH_CAPTURE: begin
                    lookup_length <= d_read_data;
                    lookup_scan_index <= 16'd0;
                    lookup_offset_accumulator <= 18'd0;
                    if (lookup_doc_id == 16'd0) begin
                        lookup_offset <= 18'd0;
                        lookup_char_index <= 8'd0;
                        state <= ST_LOOKUP_CHAR_SELECT;
                    end else begin
                        state <= ST_LOOKUP_OFFSET_REQ;
                    end
                end

                ST_LOOKUP_OFFSET_REQ:
                    state <= ST_LOOKUP_OFFSET_CAPTURE;

                ST_LOOKUP_OFFSET_CAPTURE: begin
                    lookup_offset_accumulator <= lookup_offset_accumulator +
                        {10'd0, d_read_data} + 18'd1;
                    if (lookup_scan_index + 16'd1 == lookup_doc_id) begin
                        lookup_offset <= lookup_offset_accumulator +
                            {10'd0, d_read_data} + 18'd1;
                        lookup_char_index <= 8'd0;
                        state <= ST_LOOKUP_CHAR_SELECT;
                    end else begin
                        lookup_scan_index <= lookup_scan_index + 16'd1;
                        state <= ST_LOOKUP_OFFSET_REQ;
                    end
                end

                ST_LOOKUP_CHAR_SELECT: begin
                    if (lookup_char_index == tokenizer_count) begin
                        state <= ST_LOOKUP_RESULT;
                    end else begin
                        state <= ST_LOOKUP_CHAR_REQ;
                    end
                end

                ST_LOOKUP_CHAR_REQ:
                    state <= ST_LOOKUP_CHAR_CAPTURE;

                ST_LOOKUP_CHAR_CAPTURE: begin
                    if (d_read_data == lookup_char_latched) begin
                        char_token <= lookup_char_index;
                        state <= ST_LOOKUP_RESULT;
                    end else begin
                        lookup_char_index <= lookup_char_index + 8'd1;
                        state <= ST_LOOKUP_CHAR_SELECT;
                    end
                end

                ST_LOOKUP_RESULT: begin
                    if (lookup_valid && lookup_ready)
                        state <= ST_DONE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
