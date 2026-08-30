// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Post-scheduler architectural fit top. This exposes the target-neutral byte
// streams directly and exists only to measure the complete common core plus
// its two real SPRAM adapters before UART transport is added.
module core_fit_top (
    input  wire       clk_12mhz,
    input  wire       reset_n,
    input  wire       model_valid,
    output wire       model_ready,
    input  wire [7:0] model_data,
    input  wire       model_last,
    input  wire       run_valid,
    output wire       run_ready,
    output wire       result_valid,
    input  wire       result_ready,
    output wire [7:0] result_data,
    output wire       result_last,
    output wire       busy,
    output wire       done,
    output wire [7:0] error
);

    wire rst_n;
    reset_synchronizer reset_sync (
        .clk(clk_12mhz), .reset_n_async(reset_n), .reset_n_sync(rst_n)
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
        .req_valid(model_mem_req_valid), .req_ready(model_mem_req_ready),
        .req_write(model_mem_req_write), .req_addr(model_mem_req_addr),
        .req_wdata(model_mem_req_wdata), .req_wmask(model_mem_req_wmask),
        .rsp_valid(model_mem_rsp_valid), .rsp_ready(model_mem_rsp_ready),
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
        .trace_name_length(), .busy(busy), .done(done), .error(error),
        .model_loaded(), .inference_cycles(), .observed_sample_hash(),
        .observed_logits_hash(), .observed_steps()
    );

endmodule

`default_nettype wire
