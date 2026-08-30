// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Stage-1 integration used to verify that a rejected streamed image starts
// the synthesized RTL error result without a RUN request.
module loader_stage_top (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         model_valid,
    output wire         model_ready,
    input  wire [7:0]   model_data,
    input  wire         model_last,
    output wire         mem_req_valid,
    input  wire         mem_req_ready,
    output wire         mem_req_write,
    output wire [13:0]  mem_req_addr,
    output wire [15:0]  mem_req_wdata,
    output wire [3:0]   mem_req_wmask,
    input  wire         mem_rsp_valid,
    output wire         mem_rsp_ready,
    input  wire [15:0]  mem_rsp_rdata,
    output wire         result_valid,
    input  wire         result_ready,
    output wire [7:0]   result_data,
    output wire         result_last,
    output wire         busy,
    output wire         load_done,
    output wire         result_done,
    output wire         model_loaded,
    output wire [7:0]   error
);

    wire loader_busy;
    wire formatter_busy;
    wire formatter_start_ready;
    wire formatter_start = load_done && (error != 8'd0) &&
                           formatter_start_ready;

    mgwi_loader loader (
        .clk(clk),
        .rst_n(rst_n),
        .model_valid(model_valid),
        .model_ready(model_ready),
        .model_data(model_data),
        .model_last(model_last),
        .mem_req_valid(mem_req_valid),
        .mem_req_ready(mem_req_ready),
        .mem_req_write(mem_req_write),
        .mem_req_addr(mem_req_addr),
        .mem_req_wdata(mem_req_wdata),
        .mem_req_wmask(mem_req_wmask),
        .mem_rsp_valid(mem_rsp_valid),
        .mem_rsp_ready(mem_rsp_ready),
        .mem_rsp_rdata(mem_rsp_rdata),
        .busy(loader_busy),
        .load_done(load_done),
        .model_loaded(model_loaded),
        .error(error)
    );

    rtl_error_formatter formatter (
        .clk(clk),
        .rst_n(rst_n),
        .start(formatter_start),
        .error_code(error),
        .start_ready(formatter_start_ready),
        .result_valid(result_valid),
        .result_ready(result_ready),
        .result_data(result_data),
        .result_last(result_last),
        .busy(formatter_busy),
        .done(result_done)
    );

    assign busy = loader_busy || formatter_busy;

endmodule

`default_nettype wire
