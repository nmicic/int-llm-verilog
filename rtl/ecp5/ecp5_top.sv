// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Declared Phase 2A synthesis top. Its CABGA381 pinout is synthetic and no
// physical ECP5 board claim is made.
module ecp5_top (
    input  wire clk_25mhz,
    input  wire reset_n,
    input  wire uart_rx,
    output wire uart_tx,
    output wire status_busy,
    output wire status_error
);
    wire rst_n;
    ecp5_reset_synchronizer reset_sync (
        .clk(clk_25mhz), .reset_n_async(reset_n), .reset_n_sync(rst_n)
    );

    wire rx_byte_valid;
    wire rx_byte_ready;
    wire [7:0] rx_byte_data;
    wire rx_overflow;
    ecp5_uart_rx_8n1 uart_receiver (
        .clk(clk_25mhz), .rst_n(rst_n), .uart_rx(uart_rx),
        .byte_valid(rx_byte_valid), .byte_ready(rx_byte_ready),
        .byte_data(rx_byte_data), .overflow(rx_overflow)
    );

    wire tx_byte_valid;
    wire tx_byte_ready;
    wire [7:0] tx_byte_data;
    ecp5_uart_tx_8n1 uart_transmitter (
        .clk(clk_25mhz), .rst_n(rst_n),
        .byte_valid(tx_byte_valid), .byte_ready(tx_byte_ready),
        .byte_data(tx_byte_data), .uart_tx(uart_tx)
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
    wire [7:0] transport_error;

    /* verilator lint_off PINCONNECTEMPTY */
    framed_uart_transport transport (
        .clk(clk_25mhz), .rst_n(rst_n),
        .rx_valid(rx_byte_valid), .rx_ready(rx_byte_ready),
        .rx_data(rx_byte_data), .rx_overflow(rx_overflow),
        .tx_valid(tx_byte_valid), .tx_ready(tx_byte_ready),
        .tx_data(tx_byte_data),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .run_valid(run_valid), .run_ready(run_ready),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .transport_error(transport_error), .final_acknowledged()
    );

    wire core_busy;
    wire [7:0] core_error;
    ecp5_core_system #(
        .TRACE_ENABLE(1'b0), .MEMORY_STALL_MODE(0)
    ) system (
        .clk(clk_25mhz), .rst_n(rst_n),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .run_valid(run_valid), .run_ready(run_ready),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .trace_valid(), .trace_ready(1'b1), .trace_kind(),
        .trace_sample(), .trace_pos(), .trace_stage(),
        .trace_index0(), .trace_index1(), .trace_value0(),
        .trace_value1(), .trace_value2(), .trace_value3(),
        .trace_name_length(), .busy(core_busy), .done(),
        .error(core_error), .model_loaded(), .inference_cycles(),
        .observed_sample_hash(), .observed_logits_hash(), .observed_steps()
    );
    /* verilator lint_on PINCONNECTEMPTY */

    assign status_busy = core_busy;
    assign status_error = (core_error != 8'd0) ||
                          (transport_error != 8'd0);
endmodule

`default_nettype wire
