// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Full ECP5-adapter simulation top. Keeping the established core_top module
// name lets the bit-exact C++ harness exercise this target without a fork.
module core_top #(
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
    ecp5_core_system #(
        .TRACE_ENABLE(1'b1),
        .MEMORY_STALL_MODE(MEMORY_STALL_MODE)
    ) system (.*);
endmodule

`default_nettype wire
