// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

module training_dataset_top (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start_valid,
    output wire         start_ready,
    output wire         corpus_req_valid,
    input  wire         corpus_req_ready,
    output wire [17:0]  corpus_req_addr,
    input  wire         corpus_rsp_valid,
    output wire         corpus_rsp_ready,
    input  wire [7:0]   corpus_rsp_data,
    output wire         event_valid,
    input  wire         event_ready,
    output wire         event_shuffled,
    output wire [63:0]  event_dataset_hash,
    output wire [63:0]  event_tokenizer_hash,
    output wire [63:0]  event_rng_state,
    output wire         done,
    output wire         error,
    output wire [15:0]  document_count,
    output wire [7:0]   tokenizer_count,
    output wire [7:0]   bos_token
);
    wire lookup_ready;
    wire [17:0] lookup_offset;
    wire [7:0] lookup_length;
    wire [7:0] unused_char_token;

    training_dataset_frontend frontend (
        .clk(clk), .rst_n(rst_n),
        .start_valid(start_valid), .start_ready(start_ready),
        .corpus_req_valid(corpus_req_valid),
        .corpus_req_ready(corpus_req_ready),
        .corpus_req_addr(corpus_req_addr),
        .corpus_rsp_valid(corpus_rsp_valid),
        .corpus_rsp_ready(corpus_rsp_ready),
        .corpus_rsp_data(corpus_rsp_data),
        .event_valid(event_valid), .event_ready(event_ready),
        .event_shuffled(event_shuffled),
        .event_dataset_hash(event_dataset_hash),
        .event_tokenizer_hash(event_tokenizer_hash),
        .event_rng_state(event_rng_state),
        .lookup_valid(1'b0), .lookup_ready(lookup_ready),
        .lookup_position(16'd0), .lookup_offset(lookup_offset),
        .lookup_length(lookup_length),
        .char_lookup(8'd0), .char_token(unused_char_token),
        .done(done), .error(error), .document_count(document_count),
        .tokenizer_count(tokenizer_count), .bos_token(bos_token)
    );
endmodule

`default_nettype wire
