// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Byte-level transport integration using the ECP5 memory and multiplier
// adapters. The module name deliberately matches the existing C++ harness.
module transport_core_top #(
    parameter integer MEMORY_STALL_MODE = 0
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         rx_valid,
    output wire         rx_ready,
    input  wire [7:0]   rx_data,
    input  wire         rx_overflow,
    output wire         tx_valid,
    input  wire         tx_ready,
    output wire [7:0]   tx_data,
    output wire [7:0]   transport_error,
    output wire         final_acknowledged,
    output wire         core_busy,
    output wire         core_done,
    output wire [7:0]   core_error,
    output wire         model_loaded,
    output wire [31:0]  inference_cycles,
    output wire [63:0]  observed_sample_hash,
    output wire [63:0]  observed_logits_hash,
    output wire [15:0]  observed_steps
);
    wire model_valid;
    wire model_ready;
    wire [7:0] model_data;
    wire model_last;
    wire run_valid;
    wire run_ready;
    wire result_valid;
    wire result_ready;
    wire [7:0] result_data;
    wire result_last;

    framed_uart_transport transport (
        .clk(clk), .rst_n(rst_n),
        .rx_valid(rx_valid), .rx_ready(rx_ready),
        .rx_data(rx_data), .rx_overflow(rx_overflow),
        .tx_valid(tx_valid), .tx_ready(tx_ready), .tx_data(tx_data),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .run_valid(run_valid), .run_ready(run_ready),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .transport_error(transport_error),
        .final_acknowledged(final_acknowledged)
    );

    /* verilator lint_off PINCONNECTEMPTY */
    ecp5_core_system #(
        .TRACE_ENABLE(1'b0),
        .MEMORY_STALL_MODE(MEMORY_STALL_MODE)
    ) system (
        .clk(clk), .rst_n(rst_n),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .run_valid(run_valid), .run_ready(run_ready),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .trace_valid(), .trace_ready(1'b1), .trace_kind(),
        .trace_sample(), .trace_pos(), .trace_stage(),
        .trace_index0(), .trace_index1(), .trace_value0(),
        .trace_value1(), .trace_value2(), .trace_value3(),
        .trace_name_length(), .busy(core_busy), .done(core_done),
        .error(core_error), .model_loaded(model_loaded),
        .inference_cycles(inference_cycles),
        .observed_sample_hash(observed_sample_hash),
        .observed_logits_hash(observed_logits_hash),
        .observed_steps(observed_steps)
    );
    /* verilator lint_on PINCONNECTEMPTY */
endmodule

`default_nettype wire
