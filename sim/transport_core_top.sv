// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Byte-level framed-transport integration top.  Physical UART timing is
// tested separately; this top exercises the exact board transport, loader,
// core, and registered memory contracts without spending 104 clocks per bit.
module transport_core_top (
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

    wire model_mem_req_valid;
    wire model_mem_req_ready;
    wire model_mem_req_write;
    wire [13:0] model_mem_req_addr;
    wire [15:0] model_mem_req_wdata;
    wire [3:0] model_mem_req_wmask;
    wire model_mem_rsp_valid;
    wire model_mem_rsp_ready;
    wire [15:0] model_mem_rsp_rdata;

    rv_mem16_model #(.DELAY(1)) model_memory (
        .clk(clk), .rst_n(rst_n),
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

    rv_mem16_model #(.DELAY(2)) scratch_memory (
        .clk(clk), .rst_n(rst_n),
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

    microgpt_core #(
        .TRACE_ENABLE(1'b0)
    ) core (
        .clk(clk), .rst_n(rst_n),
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
        /* verilator lint_off PINCONNECTEMPTY */
        .trace_valid(), .trace_ready(1'b1), .trace_kind(),
        .trace_sample(), .trace_pos(), .trace_stage(),
        .trace_index0(), .trace_index1(), .trace_value0(),
        .trace_value1(), .trace_value2(), .trace_value3(),
        .trace_name_length(), .busy(core_busy), .done(core_done),
        /* verilator lint_on PINCONNECTEMPTY */
        .error(core_error), .model_loaded(model_loaded),
        .inference_cycles(inference_cycles),
        .observed_sample_hash(observed_sample_hash),
        .observed_logits_hash(observed_logits_hash),
        .observed_steps(observed_steps)
    );

endmodule

`default_nettype wire
