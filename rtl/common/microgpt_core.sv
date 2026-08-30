// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Target-neutral Phase 1A core: strict streamed loader, serialized inference,
// observers, and result formatting. Target memories remain behind explicit
// acknowledged 16-bit ports.
module microgpt_core #(
    parameter logic TRACE_ENABLE = 1'b1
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

    output wire         model_mem_req_valid,
    input  wire         model_mem_req_ready,
    output wire         model_mem_req_write,
    output wire [13:0]  model_mem_req_addr,
    output wire [15:0]  model_mem_req_wdata,
    output wire [3:0]   model_mem_req_wmask,
    input  wire         model_mem_rsp_valid,
    output wire         model_mem_rsp_ready,
    input  wire [15:0]  model_mem_rsp_rdata,

    output wire         scratch_mem_req_valid,
    input  wire         scratch_mem_req_ready,
    output wire         scratch_mem_req_write,
    output wire [13:0]  scratch_mem_req_addr,
    output wire [15:0]  scratch_mem_req_wdata,
    output wire [3:0]   scratch_mem_req_wmask,
    input  wire         scratch_mem_rsp_valid,
    output wire         scratch_mem_rsp_ready,
    input  wire [15:0]  scratch_mem_rsp_rdata,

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

    wire loader_mem_req_valid;
    wire loader_mem_req_ready;
    wire loader_mem_req_write;
    wire [13:0] loader_mem_req_addr;
    wire [15:0] loader_mem_req_wdata;
    wire [3:0] loader_mem_req_wmask;
    wire loader_mem_rsp_valid;
    wire loader_mem_rsp_ready;
    wire loader_busy;
    wire loader_done;
    wire loader_loaded;
    wire [7:0] loader_error;

    mgwi_loader loader (
        .clk(clk), .rst_n(rst_n),
        .model_valid(model_valid), .model_ready(model_ready),
        .model_data(model_data), .model_last(model_last),
        .mem_req_valid(loader_mem_req_valid),
        .mem_req_ready(loader_mem_req_ready),
        .mem_req_write(loader_mem_req_write),
        .mem_req_addr(loader_mem_req_addr),
        .mem_req_wdata(loader_mem_req_wdata),
        .mem_req_wmask(loader_mem_req_wmask),
        .mem_rsp_valid(loader_mem_rsp_valid),
        .mem_rsp_ready(loader_mem_rsp_ready),
        .mem_rsp_rdata(model_mem_rsp_rdata),
        .busy(loader_busy), .load_done(loader_done),
        .model_loaded(loader_loaded), .error(loader_error)
    );

    wire scheduler_model_req_valid;
    wire scheduler_model_req_ready;
    wire [13:0] scheduler_model_req_addr;
    wire scheduler_model_rsp_valid;
    wire scheduler_model_rsp_ready;
    wire scheduler_run_ready;
    wire scheduler_result_valid;
    wire scheduler_result_ready;
    wire [7:0] scheduler_result_data;
    wire scheduler_result_last;
    wire scheduler_busy;
    wire scheduler_done;

    transformer_scheduler #(
        .TRACE_ENABLE(TRACE_ENABLE)
    ) scheduler (
        .clk(clk), .rst_n(rst_n),
        .run_valid(run_valid && loader_loaded),
        .run_ready(scheduler_run_ready),
        .error_start(error_start), .error_code(loader_error),
        .error_start_ready(error_start_ready),
        .model_req_valid(scheduler_model_req_valid),
        .model_req_ready(scheduler_model_req_ready),
        .model_req_addr(scheduler_model_req_addr),
        .model_rsp_valid(scheduler_model_rsp_valid),
        .model_rsp_ready(scheduler_model_rsp_ready),
        .model_rsp_rdata(model_mem_rsp_rdata),
        .scratch_req_valid(scratch_mem_req_valid),
        .scratch_req_ready(scratch_mem_req_ready),
        .scratch_req_write(scratch_mem_req_write),
        .scratch_req_addr(scratch_mem_req_addr),
        .scratch_req_wdata(scratch_mem_req_wdata),
        .scratch_req_wmask(scratch_mem_req_wmask),
        .scratch_rsp_valid(scratch_mem_rsp_valid),
        .scratch_rsp_ready(scratch_mem_rsp_ready),
        .scratch_rsp_rdata(scratch_mem_rsp_rdata),
        .result_valid(scheduler_result_valid),
        .result_ready(scheduler_result_ready),
        .result_data(scheduler_result_data),
        .result_last(scheduler_result_last),
        .trace_valid(trace_valid), .trace_ready(trace_ready),
        .trace_kind(trace_kind), .trace_sample(trace_sample),
        .trace_pos(trace_pos), .trace_stage(trace_stage),
        .trace_index0(trace_index0), .trace_index1(trace_index1),
        .trace_value0(trace_value0), .trace_value1(trace_value1),
        .trace_value2(trace_value2), .trace_value3(trace_value3),
        .trace_name_length(trace_name_length),
        .busy(scheduler_busy), .done(scheduler_done),
        .cycle_count(inference_cycles),
        .observed_sample_hash(observed_sample_hash),
        .observed_logits_hash(observed_logits_hash),
        .observed_steps(observed_steps)
    );

    wire error_start_ready;
    wire error_start = loader_done && (loader_error != 8'd0) &&
                       error_start_ready;

    wire scheduler_owns_model = scheduler_busy;
    assign model_mem_req_valid = scheduler_owns_model
        ? scheduler_model_req_valid : loader_mem_req_valid;
    assign model_mem_req_write = scheduler_owns_model
        ? 1'b0 : loader_mem_req_write;
    assign model_mem_req_addr = scheduler_owns_model
        ? scheduler_model_req_addr : loader_mem_req_addr;
    assign model_mem_req_wdata = scheduler_owns_model
        ? 16'd0 : loader_mem_req_wdata;
    assign model_mem_req_wmask = scheduler_owns_model
        ? 4'd0 : loader_mem_req_wmask;
    assign scheduler_model_req_ready = scheduler_owns_model &&
                                       model_mem_req_ready;
    assign loader_mem_req_ready = !scheduler_owns_model &&
                                  model_mem_req_ready;
    assign scheduler_model_rsp_valid = scheduler_owns_model &&
                                       model_mem_rsp_valid;
    assign loader_mem_rsp_valid = !scheduler_owns_model &&
                                  model_mem_rsp_valid;
    assign model_mem_rsp_ready = scheduler_owns_model
        ? scheduler_model_rsp_ready : loader_mem_rsp_ready;

    assign run_ready = loader_loaded && scheduler_run_ready;
    assign result_valid = scheduler_result_valid;
    assign result_data = scheduler_result_data;
    assign result_last = scheduler_result_last;
    assign scheduler_result_ready = result_ready;

    assign busy = loader_busy || scheduler_busy;
    assign done = scheduler_done;
    assign error = loader_error;
    assign model_loaded = loader_loaded;

endmodule

`default_nettype wire
