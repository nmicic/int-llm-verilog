// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// ECP5 adapter shell around the unchanged common inference core. Both stores
// use the same explicit ready/valid contract as the iCE40 SPRAM adapters.
module ecp5_core_system #(
    parameter logic TRACE_ENABLE = 1'b0,
    parameter integer MEMORY_STALL_MODE = 0
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         model_valid,
    output wire         model_ready,
    input  wire [7:0]   model_data,
    input  wire         model_last,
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
    output wire [7:0]   error,
    output wire         model_loaded,
    output wire [31:0]  inference_cycles,
    output wire [63:0]  observed_sample_hash,
    output wire [63:0]  observed_logits_hash,
    output wire [15:0]  observed_steps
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

    ecp5_ebr16_adapter #(
        .STALL_MODE(MEMORY_STALL_MODE),
        .STALL_SEED(32'h6d2b79f5)
    ) model_memory (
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

    ecp5_ebr16_adapter #(
        .STALL_MODE(MEMORY_STALL_MODE),
        .STALL_SEED(32'h1b873593),
        .ADDR_BITS(12)
    ) scratch_memory (
        .clk(clk), .rst_n(rst_n),
        .req_valid(scratch_mem_req_valid),
        .req_ready(scratch_mem_req_ready),
        .req_write(scratch_mem_req_write),
        // All 20 names and their lengths fit below scratch word 3792.
        // A 4K-word scratch bank saves twelve DP16KD blocks on the 12F.
        .req_addr(scratch_mem_req_addr[11:0]),
        .req_wdata(scratch_mem_req_wdata),
        .req_wmask(scratch_mem_req_wmask),
        .rsp_valid(scratch_mem_rsp_valid),
        .rsp_ready(scratch_mem_rsp_ready),
        .rsp_rdata(scratch_mem_rsp_rdata)
    );

    microgpt_core #(.TRACE_ENABLE(TRACE_ENABLE)) core (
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
        .trace_valid(trace_valid), .trace_ready(trace_ready),
        .trace_kind(trace_kind), .trace_sample(trace_sample),
        .trace_pos(trace_pos), .trace_stage(trace_stage),
        .trace_index0(trace_index0), .trace_index1(trace_index1),
        .trace_value0(trace_value0), .trace_value1(trace_value1),
        .trace_value2(trace_value2), .trace_value3(trace_value3),
        .trace_name_length(trace_name_length),
        .busy(busy), .done(done), .error(error),
        .model_loaded(model_loaded), .inference_cycles(inference_cycles),
        .observed_sample_hash(observed_sample_hash),
        .observed_logits_hash(observed_logits_hash),
        .observed_steps(observed_steps)
    );

endmodule

`default_nettype wire
