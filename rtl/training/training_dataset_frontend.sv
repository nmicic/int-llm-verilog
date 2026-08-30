// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// RTL-owned parser and raw-xorshift Fisher-Yates shuffle for the pinned
// makemore corpus. The external service supplies only addressed bytes and may
// stall either channel arbitrarily. Document boundaries, order, tokenizer,
// hashes, and RNG advancement are all computed here.
module training_dataset_frontend #(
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
    import training_math_pkg::*;

    typedef enum logic [4:0] {
        ST_IDLE,
        ST_PARSE_REQ,
        ST_PARSE_RSP,
        ST_HASH_DOC,
        ST_HASH_REQ,
        ST_HASH_RSP,
        ST_EMIT_PARSED,
        ST_SHUFFLE,
        ST_TOKENIZER,
        ST_HASH_SHUFFLED_INIT,
        ST_EMIT_SHUFFLED,
        ST_DONE
    } state_t;

    state_t state;
    logic [17:0] parse_address;
    logic [17:0] current_doc_offset;
    logic [7:0] current_doc_length;
    logic [15:0] lf_count;
    logic [255:0] seen_chars;

    logic [17:0] doc_offsets [0:EXPECTED_DOCUMENTS-1];
    logic [7:0] doc_lengths [0:EXPECTED_DOCUMENTS-1];
    logic [15:0] doc_order [0:EXPECTED_DOCUMENTS-1];
    logic [7:0] tokenizer_chars [0:127];

    logic hash_shuffled;
    logic [63:0] hash_value;
    logic [15:0] hash_doc_position;
    logic [7:0] hash_byte_index;
    logic [7:0] hash_doc_length;
    logic [17:0] hash_doc_offset;

    logic [15:0] shuffle_index;
    logic [63:0] rng_state;
    logic [8:0] tokenizer_scan;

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

    function automatic logic [63:0] tokenizer_hash_value();
        logic [63:0] hash;
        integer i;
        begin
            hash = fnv_u32(FNV_OFFSET, tokenizer_count);
            for (i = 0; i < tokenizer_count; i = i + 1)
                hash = fnv_byte(hash, tokenizer_chars[i]);
            hash = fnv_u32(hash, tokenizer_count + 1'b1);
            hash = fnv_u32(hash, tokenizer_count);
            tokenizer_hash_value = hash;
        end
    endfunction

    assign start_ready = state == ST_IDLE;
    assign lookup_ready = state == ST_DONE;

    always_comb begin
        corpus_req_valid = state == ST_PARSE_REQ || state == ST_HASH_REQ;
        corpus_req_addr = state == ST_PARSE_REQ
            ? parse_address : (hash_doc_offset + hash_byte_index);
        corpus_rsp_ready = state == ST_PARSE_RSP || state == ST_HASH_RSP;

        if (lookup_valid && (lookup_position < document_count)) begin
            lookup_offset = doc_offsets[doc_order[lookup_position]];
            lookup_length = doc_lengths[doc_order[lookup_position]];
        end else begin
            lookup_offset = 18'd0;
            lookup_length = 8'd0;
        end

        char_token = 8'hff;
        for (integer char_index = 0; char_index < 128;
             char_index = char_index + 1) begin
            if ((char_index < tokenizer_count) &&
                (tokenizer_chars[char_index] == char_lookup))
                char_token = char_index[7:0];
        end
    end

    logic [63:0] shuffle_next_rng;
    logic [15:0] shuffle_swap_index;
    logic [15:0] shuffle_saved;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            parse_address <= 18'd0;
            current_doc_offset <= 18'd0;
            current_doc_length <= 8'd0;
            lf_count <= 16'd0;
            seen_chars <= 256'd0;
            document_count <= 16'd0;
            tokenizer_count <= 8'd0;
            bos_token <= 8'd0;
            hash_shuffled <= 1'b0;
            hash_value <= FNV_OFFSET;
            hash_doc_position <= 16'd0;
            hash_byte_index <= 8'd0;
            hash_doc_length <= 8'd0;
            hash_doc_offset <= 18'd0;
            shuffle_index <= 16'd0;
            rng_state <= 64'd42;
            tokenizer_scan <= 9'd0;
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
                        current_doc_offset <= 18'd0;
                        current_doc_length <= 8'd0;
                        lf_count <= 16'd0;
                        seen_chars <= 256'd0;
                        document_count <= 16'd0;
                        tokenizer_count <= 8'd0;
                        rng_state <= 64'd42;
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
                            lf_count <= lf_count + 1'b1;
                            if (current_doc_length != 0) begin
                                doc_offsets[document_count] <= current_doc_offset;
                                doc_lengths[document_count] <= current_doc_length;
                                doc_order[document_count] <= document_count;
                                document_count <= document_count + 1'b1;
                            end
                            current_doc_offset <= parse_address + 1'b1;
                            current_doc_length <= 8'd0;
                        end else begin
                            seen_chars[corpus_rsp_data] <= 1'b1;
                            current_doc_length <= current_doc_length + 1'b1;
                        end

                        if (parse_address == CORPUS_BYTES - 1) begin
                            if (corpus_rsp_data != 8'h0a &&
                                current_doc_length != 8'hff) begin
                                doc_offsets[document_count] <= current_doc_offset;
                                doc_lengths[document_count] <=
                                    current_doc_length + 1'b1;
                                doc_order[document_count] <= document_count;
                                document_count <= document_count + 1'b1;
                            end
                            hash_value <= fnv_u32(
                                FNV_OFFSET,
                                document_count +
                                    ((corpus_rsp_data != 8'h0a) ? 1'b1 : 1'b0));
                            hash_doc_position <= 16'd0;
                            hash_shuffled <= 1'b0;
                            if ((document_count +
                                 ((corpus_rsp_data != 8'h0a) ? 1'b1 : 1'b0)) !=
                                    EXPECTED_DOCUMENTS ||
                                lf_count != EXPECTED_DOCUMENTS - 1)
                                error <= 1'b1;
                            state <= ST_HASH_DOC;
                        end else begin
                            parse_address <= parse_address + 1'b1;
                            state <= ST_PARSE_REQ;
                        end
                    end
                end

                ST_HASH_DOC: begin
                    if (hash_doc_position == document_count) begin
                        event_dataset_hash <= hash_value;
                        event_tokenizer_hash <= 64'd0;
                        event_rng_state <= rng_state;
                        event_shuffled <= 1'b0;
                        event_valid <= 1'b1;
                        state <= ST_EMIT_PARSED;
                    end else begin
                        hash_doc_offset <= doc_offsets[hash_shuffled
                            ? doc_order[hash_doc_position]
                            : hash_doc_position];
                        hash_doc_length <= doc_lengths[hash_shuffled
                            ? doc_order[hash_doc_position]
                            : hash_doc_position];
                        hash_value <= fnv_u32(hash_value,
                            doc_lengths[hash_shuffled
                                ? doc_order[hash_doc_position]
                                : hash_doc_position]);
                        hash_byte_index <= 8'd0;
                        if (doc_lengths[hash_shuffled
                                ? doc_order[hash_doc_position]
                                : hash_doc_position] == 0) begin
                            hash_doc_position <= hash_doc_position + 1'b1;
                        end else begin
                            state <= ST_HASH_REQ;
                        end
                    end
                end

                ST_HASH_REQ: begin
                    if (corpus_req_valid && corpus_req_ready)
                        state <= ST_HASH_RSP;
                end

                ST_HASH_RSP: begin
                    if (corpus_rsp_valid && corpus_rsp_ready) begin
                        hash_value <= fnv_byte(hash_value, corpus_rsp_data);
                        if (hash_byte_index + 1'b1 == hash_doc_length) begin
                            hash_doc_position <= hash_doc_position + 1'b1;
                            state <= ST_HASH_DOC;
                        end else begin
                            hash_byte_index <= hash_byte_index + 1'b1;
                            state <= ST_HASH_REQ;
                        end
                    end
                end

                ST_EMIT_PARSED: begin
                    if (event_valid && event_ready) begin
                        event_valid <= 1'b0;
                        shuffle_index <= document_count - 1'b1;
                        state <= ST_SHUFFLE;
                    end
                end

                ST_SHUFFLE: begin
                    if (shuffle_index > 0) begin
                        shuffle_next_rng = xorshift64(rng_state);
                        shuffle_swap_index = shuffle_next_rng %
                            (shuffle_index + 1'b1);
                        shuffle_saved = doc_order[shuffle_index];
                        doc_order[shuffle_index] = doc_order[shuffle_swap_index];
                        doc_order[shuffle_swap_index] = shuffle_saved;
                        rng_state <= shuffle_next_rng;
                        shuffle_index <= shuffle_index - 1'b1;
                    end else begin
                        tokenizer_scan <= 9'd0;
                        tokenizer_count <= 8'd0;
                        state <= ST_TOKENIZER;
                    end
                end

                ST_TOKENIZER: begin
                    if (tokenizer_scan < 256) begin
                        if (seen_chars[tokenizer_scan[7:0]]) begin
                            tokenizer_chars[tokenizer_count] <=
                                tokenizer_scan[7:0];
                            tokenizer_count <= tokenizer_count + 1'b1;
                        end
                        tokenizer_scan <= tokenizer_scan + 1'b1;
                    end else begin
                        bos_token <= tokenizer_count;
                        hash_value <= fnv_u32(FNV_OFFSET, document_count);
                        hash_doc_position <= 16'd0;
                        hash_shuffled <= 1'b1;
                        state <= ST_HASH_SHUFFLED_INIT;
                    end
                end

                ST_HASH_SHUFFLED_INIT: begin
                    state <= ST_HASH_DOC;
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
                end

                default: state <= ST_IDLE;
            endcase

            if ((state == ST_HASH_DOC) &&
                (hash_doc_position == document_count) && hash_shuffled) begin
                event_dataset_hash <= hash_value;
                event_tokenizer_hash <= tokenizer_hash_value();
                event_rng_state <= rng_state;
                event_shuffled <= 1'b1;
                event_valid <= 1'b1;
                state <= ST_EMIT_SHUFFLED;
            end
        end
    end
endmodule

`default_nettype wire
