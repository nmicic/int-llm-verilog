// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Staged ECP5 scheduler top. Direct word preload is confined to this unit
// test; full-system tests always stream the MGWI image through the RTL loader.
module scheduler_top #(
    parameter integer MEMORY_STALL_MODE = 0
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         preload_valid,
    output wire         preload_ready,
    input  wire [13:0]  preload_addr,
    input  wire [15:0]  preload_data,
    input  wire         run_valid,
    output wire         run_ready,
    output wire         result_valid,
    input  wire         result_ready,
    output wire [7:0]   result_data,
    output wire         result_last,
    output wire         trace_valid,
    input  wire         trace_ready,
    output wire [2:0]   trace_kind,
    output wire [4:0]   trace_sample,
    output wire [2:0]   trace_pos,
    output wire [4:0]   trace_stage,
    output wire [8:0]   trace_index0,
    output wire [4:0]   trace_index1,
    output wire [63:0]  trace_value0,
    output wire [63:0]  trace_value1,
    output wire [63:0]  trace_value2,
    output wire [63:0]  trace_value3,
    output wire [3:0]   trace_name_length,
    output wire         busy,
    output wire         done,
    output wire [31:0]  cycle_count,
    output wire [63:0]  observed_sample_hash,
    output wire [63:0]  observed_logits_hash,
    output wire [15:0]  observed_steps
);
    wire scheduler_model_req_valid;
    wire scheduler_model_req_ready;
    wire [13:0] scheduler_model_req_addr;
    wire scheduler_model_rsp_valid;
    wire scheduler_model_rsp_ready;
    wire [15:0] scheduler_model_rsp_rdata;
    wire unused_error_start_ready;

    wire model_mem_req_valid = busy ? scheduler_model_req_valid : preload_valid;
    wire model_mem_req_ready;
    wire model_mem_req_write = !busy;
    wire [13:0] model_mem_req_addr = busy ? scheduler_model_req_addr : preload_addr;
    wire [15:0] model_mem_req_wdata = preload_data;
    wire model_mem_rsp_valid;
    wire model_mem_rsp_ready = busy ? scheduler_model_rsp_ready : 1'b1;
    wire [15:0] model_mem_rsp_rdata;

    assign preload_ready = !busy && model_mem_req_ready;
    assign scheduler_model_req_ready = busy && model_mem_req_ready;
    assign scheduler_model_rsp_valid = busy && model_mem_rsp_valid;
    assign scheduler_model_rsp_rdata = model_mem_rsp_rdata;

    ecp5_ebr16_adapter #(
        .STALL_MODE(MEMORY_STALL_MODE), .STALL_SEED(32'h6d2b79f5)
    ) model_memory (
        .clk(clk), .rst_n(rst_n),
        .req_valid(model_mem_req_valid), .req_ready(model_mem_req_ready),
        .req_write(model_mem_req_write), .req_addr(model_mem_req_addr),
        .req_wdata(model_mem_req_wdata), .req_wmask(4'b1111),
        .rsp_valid(model_mem_rsp_valid), .rsp_ready(model_mem_rsp_ready),
        .rsp_rdata(model_mem_rsp_rdata)
    );

    wire scratch_req_valid;
    wire scratch_req_ready;
    wire scratch_req_write;
    wire [13:0] scratch_req_addr;
    wire [15:0] scratch_req_wdata;
    wire [3:0] scratch_req_wmask;
    wire scratch_rsp_valid;
    wire scratch_rsp_ready;
    wire [15:0] scratch_rsp_rdata;

    ecp5_ebr16_adapter #(
        .STALL_MODE(MEMORY_STALL_MODE), .STALL_SEED(32'h1b873593)
    ) scratch_memory (
        .clk(clk), .rst_n(rst_n),
        .req_valid(scratch_req_valid), .req_ready(scratch_req_ready),
        .req_write(scratch_req_write), .req_addr(scratch_req_addr),
        .req_wdata(scratch_req_wdata), .req_wmask(scratch_req_wmask),
        .rsp_valid(scratch_rsp_valid), .rsp_ready(scratch_rsp_ready),
        .rsp_rdata(scratch_rsp_rdata)
    );

    transformer_scheduler scheduler (
        .clk(clk), .rst_n(rst_n),
        .run_valid(run_valid), .run_ready(run_ready),
        .error_start(1'b0), .error_code(8'd0),
        .error_start_ready(unused_error_start_ready),
        .model_req_valid(scheduler_model_req_valid),
        .model_req_ready(scheduler_model_req_ready),
        .model_req_addr(scheduler_model_req_addr),
        .model_rsp_valid(scheduler_model_rsp_valid),
        .model_rsp_ready(scheduler_model_rsp_ready),
        .model_rsp_rdata(scheduler_model_rsp_rdata),
        .scratch_req_valid(scratch_req_valid),
        .scratch_req_ready(scratch_req_ready),
        .scratch_req_write(scratch_req_write),
        .scratch_req_addr(scratch_req_addr),
        .scratch_req_wdata(scratch_req_wdata),
        .scratch_req_wmask(scratch_req_wmask),
        .scratch_rsp_valid(scratch_rsp_valid),
        .scratch_rsp_ready(scratch_rsp_ready),
        .scratch_rsp_rdata(scratch_rsp_rdata),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .trace_valid(trace_valid), .trace_ready(trace_ready),
        .trace_kind(trace_kind), .trace_sample(trace_sample),
        .trace_pos(trace_pos), .trace_stage(trace_stage),
        .trace_index0(trace_index0), .trace_index1(trace_index1),
        .trace_value0(trace_value0), .trace_value1(trace_value1),
        .trace_value2(trace_value2), .trace_value3(trace_value3),
        .trace_name_length(trace_name_length),
        .busy(busy), .done(done), .cycle_count(cycle_count),
        .observed_sample_hash(observed_sample_hash),
        .observed_logits_hash(observed_logits_hash),
        .observed_steps(observed_steps)
    );
endmodule

`default_nettype wire
