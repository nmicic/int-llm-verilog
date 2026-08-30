// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Early architectural fit probe required before the transformer scheduler.
// It instantiates the real strict loader, model and scratch SPRAM adapters,
// limb multiplier, reciprocal/fixed-math engine, and FNV observer path.  This
// is not a UART transport or an inference implementation.
module fit_probe_top (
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

    logic [63:0] probe_state;
    logic [14:0] probe_model_count;

    wire loader_model_valid = uart_rx;
    wire loader_model_ready;
    wire [7:0] loader_model_data = probe_state[7:0] ^ {8{uart_rx}};
    wire loader_model_last = uart_rx && (probe_model_count == 15'd29943);
    wire loader_busy;
    wire loader_done;
    wire loader_loaded;
    wire [7:0] loader_error;

    wire model_req_valid;
    wire model_req_ready;
    wire model_req_write;
    wire [13:0] model_req_addr;
    wire [15:0] model_req_wdata;
    wire [3:0] model_req_wmask;
    wire model_rsp_valid;
    wire model_rsp_ready;
    wire [15:0] model_rsp_rdata;

    mgwi_loader loader (
        .clk(clk_12mhz), .rst_n(rst_n),
        .model_valid(loader_model_valid), .model_ready(loader_model_ready),
        .model_data(loader_model_data), .model_last(loader_model_last),
        .mem_req_valid(model_req_valid), .mem_req_ready(model_req_ready),
        .mem_req_write(model_req_write), .mem_req_addr(model_req_addr),
        .mem_req_wdata(model_req_wdata), .mem_req_wmask(model_req_wmask),
        .mem_rsp_valid(model_rsp_valid), .mem_rsp_ready(model_rsp_ready),
        .mem_rsp_rdata(model_rsp_rdata), .busy(loader_busy),
        .load_done(loader_done), .model_loaded(loader_loaded),
        .error(loader_error)
    );

    spram16_adapter model_memory (
        .clk(clk_12mhz), .rst_n(rst_n),
        .req_valid(model_req_valid), .req_ready(model_req_ready),
        .req_write(model_req_write), .req_addr(model_req_addr),
        .req_wdata(model_req_wdata), .req_wmask(model_req_wmask),
        .rsp_valid(model_rsp_valid), .rsp_ready(model_rsp_ready),
        .rsp_rdata(model_rsp_rdata)
    );

    logic scratch_write;
    wire scratch_req_ready;
    wire scratch_rsp_valid;
    wire [15:0] scratch_rsp_rdata;
    spram16_adapter scratch_memory (
        .clk(clk_12mhz), .rst_n(rst_n),
        .req_valid(1'b1), .req_ready(scratch_req_ready),
        .req_write(scratch_write), .req_addr(probe_state[13:0]),
        .req_wdata(probe_state[31:16] ^ probe_state[63:48]),
        .req_wmask(4'b1111), .rsp_valid(scratch_rsp_valid),
        .rsp_ready(1'b1), .rsp_rdata(scratch_rsp_rdata)
    );

    logic math_req_valid;
    wire math_req_ready;
    logic [2:0] math_op;
    wire math_rsp_valid;
    logic math_rsp_ready;
    wire [63:0] math_rsp_result;
    logic [63:0] held_math_result;

    fixed_math_engine math (
        .clk(clk_12mhz), .rst_n(rst_n),
        .req_valid(math_req_valid), .req_ready(math_req_ready),
        .req_op(math_op),
        .req_a(probe_state | 64'd1),
        .req_b(probe_state ^ {scratch_rsp_rdata, 48'd0}),
        .rsp_valid(math_rsp_valid), .rsp_ready(math_rsp_ready),
        .rsp_result(math_rsp_result)
    );

    logic fnv_req_valid;
    wire fnv_req_ready;
    wire fnv_rsp_valid;
    logic fnv_rsp_ready;
    wire [15:0] fnv_rsp_limb;
    wire [1:0] fnv_rsp_limb_index;
    wire fnv_rsp_last;
    logic [63:0] held_fnv_hash;

    fnv1a_byte observer (
        .clk(clk_12mhz), .rst_n(rst_n),
        .req_valid(fnv_req_valid), .req_ready(fnv_req_ready),
        .req_hash(held_fnv_hash), .req_byte(probe_state[7:0]),
        .rsp_valid(fnv_rsp_valid), .rsp_ready(fnv_rsp_ready),
        .rsp_limb(fnv_rsp_limb), .rsp_limb_index(fnv_rsp_limb_index),
        .rsp_last(fnv_rsp_last)
    );

    always_ff @(posedge clk_12mhz or negedge rst_n) begin
        if (!rst_n) begin
            probe_state <= 64'h9e37_79b9_7f4a_7c15;
            probe_model_count <= 15'd0;
            scratch_write <= 1'b1;
            math_req_valid <= 1'b0;
            math_op <= 3'd0;
            math_rsp_ready <= 1'b0;
            held_math_result <= 64'd0;
            fnv_req_valid <= 1'b0;
            fnv_rsp_ready <= 1'b0;
            held_fnv_hash <= 64'hcbf2_9ce4_8422_2325;
        end else begin
            probe_state <= probe_state ^ (probe_state << 13);
            scratch_write <= scratch_req_ready ? ~scratch_write : scratch_write;
            if (loader_model_valid && loader_model_ready)
                probe_model_count <= probe_model_count + 15'd1;

            if (!math_req_valid && !math_rsp_ready) begin
                math_req_valid <= 1'b1;
                math_op <= (math_op == 3'd4) ? 3'd0 : math_op + 3'd1;
            end
            if (math_req_valid && math_req_ready) begin
                math_req_valid <= 1'b0;
                math_rsp_ready <= 1'b1;
            end
            if (math_rsp_valid && math_rsp_ready) begin
                held_math_result <= math_rsp_result;
                math_rsp_ready <= 1'b0;
            end

            if (!fnv_req_valid && !fnv_rsp_ready)
                fnv_req_valid <= 1'b1;
            if (fnv_req_valid && fnv_req_ready) begin
                fnv_req_valid <= 1'b0;
                fnv_rsp_ready <= 1'b1;
            end
            if (fnv_rsp_valid && fnv_rsp_ready) begin
                case (fnv_rsp_limb_index)
                    2'd0: held_fnv_hash[15:0] <= fnv_rsp_limb;
                    2'd1: held_fnv_hash[31:16] <= fnv_rsp_limb;
                    2'd2: held_fnv_hash[47:32] <= fnv_rsp_limb;
                    default: held_fnv_hash[63:48] <= fnv_rsp_limb;
                endcase
                if (fnv_rsp_last)
                    fnv_rsp_ready <= 1'b0;
            end
        end
    end

    wire [5:0] observe_index = probe_state[5:0];
    assign uart_tx = held_math_result[observe_index] ^
                     held_fnv_hash[observe_index] ^
                     scratch_rsp_rdata[observe_index[3:0]] ^
                     model_rsp_rdata[observe_index[3:0]] ^ loader_done ^
                     loader_loaded;
    assign led_red_n = ~loader_error[probe_state[2:0]];
    assign led_green_n = ~(loader_busy || math_req_valid || math_rsp_ready ||
                           fnv_req_valid || fnv_rsp_ready);

endmodule

`default_nettype wire
