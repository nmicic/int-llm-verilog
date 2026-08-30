// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Complete Phase 1A iCEBreaker v1.1a top: physical UART, framed transport,
// runtime model/scratch SPRAM, and the target-neutral inference core.
module icebreaker_top (
    input  wire clk_12mhz,
    input  wire reset_n,
    input  wire uart_rx,
    output wire uart_tx,
    output wire led_red_n,
    output wire led_green_n
);

    wire rst_n;
    reset_synchronizer reset_sync (
        .clk(clk_12mhz),
        .reset_n_async(reset_n),
        .reset_n_sync(rst_n)
    );

    wire rx_byte_valid;
    wire rx_byte_ready;
    wire [7:0] rx_byte_data;
    wire rx_overflow;
    uart_rx_8n1 uart_receiver (
        .clk(clk_12mhz), .rst_n(rst_n), .uart_rx(uart_rx),
        .byte_valid(rx_byte_valid), .byte_ready(rx_byte_ready),
        .byte_data(rx_byte_data), .overflow(rx_overflow)
    );

    wire tx_byte_valid;
    wire tx_byte_ready;
    wire [7:0] tx_byte_data;
    uart_tx_8n1 uart_transmitter (
        .clk(clk_12mhz), .rst_n(rst_n),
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

    framed_uart_transport transport (
        .clk(clk_12mhz), .rst_n(rst_n),
        .rx_valid(rx_byte_valid), .rx_ready(rx_byte_ready),
        .rx_data(rx_byte_data), .rx_overflow(rx_overflow),
        .tx_valid(tx_byte_valid), .tx_ready(tx_byte_ready),
        .tx_data(tx_byte_data),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .run_valid(run_valid), .run_ready(run_ready),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .transport_error(transport_error),
        .final_acknowledged()
    );

    wire model_mem_req_valid;
    wire model_mem_req_ready;
    wire model_mem_req_write;
    wire [13:0] model_mem_req_addr;
    wire [15:0] model_mem_req_wdata;
    wire [3:0] model_mem_req_wmask;
    wire model_mem_rsp_valid;
    wire model_mem_rsp_ready;
    wire [15:0] model_mem_rsp_rdata;

    spram16_adapter model_memory (
        .clk(clk_12mhz), .rst_n(rst_n),
        .req_valid(model_mem_req_valid),
        .req_ready(model_mem_req_ready),
        .req_write(model_mem_req_write),
        .req_addr(model_mem_req_addr),
        .req_wdata(model_mem_req_wdata),
        .req_wmask(model_mem_req_wmask),
        .rsp_valid(model_mem_rsp_valid),
        .rsp_ready(model_mem_rsp_ready),
        .rsp_rdata(model_mem_rsp_rdata)
    );

    wire scratch_mem_req_valid;
    wire scratch_mem_req_ready;
    wire scratch_mem_req_write;
    wire [13:0] scratch_mem_req_addr;
    wire [15:0] scratch_mem_req_wdata;
    wire [3:0] scratch_mem_req_wmask;
    wire scratch_mem_rsp_valid;
    wire scratch_mem_rsp_ready;
    wire [15:0] scratch_mem_rsp_rdata;

    spram16_adapter scratch_memory (
        .clk(clk_12mhz), .rst_n(rst_n),
        .req_valid(scratch_mem_req_valid),
        .req_ready(scratch_mem_req_ready),
        .req_write(scratch_mem_req_write),
        .req_addr(scratch_mem_req_addr),
        .req_wdata(scratch_mem_req_wdata),
        .req_wmask(scratch_mem_req_wmask),
        .rsp_valid(scratch_mem_rsp_valid),
        .rsp_ready(scratch_mem_rsp_ready),
        .rsp_rdata(scratch_mem_rsp_rdata)
    );

    wire core_busy;
    wire core_done;
    wire [7:0] core_error;
    microgpt_core #(
        .TRACE_ENABLE(1'b0)
    ) core (
        .clk(clk_12mhz), .rst_n(rst_n),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .run_valid(run_valid), .run_ready(run_ready),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .model_mem_req_valid(model_mem_req_valid),
        .model_mem_req_ready(model_mem_req_ready),
        .model_mem_req_write(model_mem_req_write),
        .model_mem_req_addr(model_mem_req_addr),
        .model_mem_req_wdata(model_mem_req_wdata),
        .model_mem_req_wmask(model_mem_req_wmask),
        .model_mem_rsp_valid(model_mem_rsp_valid),
        .model_mem_rsp_ready(model_mem_rsp_ready),
        .model_mem_rsp_rdata(model_mem_rsp_rdata),
        .scratch_mem_req_valid(scratch_mem_req_valid),
        .scratch_mem_req_ready(scratch_mem_req_ready),
        .scratch_mem_req_write(scratch_mem_req_write),
        .scratch_mem_req_addr(scratch_mem_req_addr),
        .scratch_mem_req_wdata(scratch_mem_req_wdata),
        .scratch_mem_req_wmask(scratch_mem_req_wmask),
        .scratch_mem_rsp_valid(scratch_mem_rsp_valid),
        .scratch_mem_rsp_ready(scratch_mem_rsp_ready),
        .scratch_mem_rsp_rdata(scratch_mem_rsp_rdata),
        .trace_valid(), .trace_ready(1'b1), .trace_kind(),
        .trace_sample(), .trace_pos(), .trace_stage(),
        .trace_index0(), .trace_index1(), .trace_value0(),
        .trace_value1(), .trace_value2(), .trace_value3(),
        .trace_name_length(), .busy(core_busy), .done(core_done),
        .error(core_error), .model_loaded(), .inference_cycles(),
        .observed_sample_hash(), .observed_logits_hash(),
        .observed_steps()
    );

    assign led_green_n = !core_busy;
    assign led_red_n = !((core_error != 8'd0) ||
                         (transport_error != 8'd0));

endmodule

`default_nettype wire
