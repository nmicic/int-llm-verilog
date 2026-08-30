// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Six-pin device-fit wrapper for the separate training core. The byte service
// is intentionally synthetic; this top establishes only device capacity and
// timing and makes no dataset or silicon claim.
module training_fit_top (
    input  wire clk_25mhz,
    input  wire reset_n,
    input  wire uart_rx,
    output wire uart_tx,
    output wire status_busy,
    output wire status_error
);
    wire rst_n;
    ecp5_reset_synchronizer reset_sync (
        .clk(clk_25mhz),
        .reset_n_async(reset_n),
        .reset_n_sync(rst_n)
    );

    logic started;
    wire core_start_ready;
    wire core_start_valid = !started;

    wire corpus_req_valid;
    wire corpus_req_ready;
    wire [17:0] corpus_req_addr;
    logic corpus_rsp_valid;
    wire corpus_rsp_ready;
    logic [7:0] corpus_rsp_data;

    wire event_valid;
    wire [63:0] event_hash;
    wire [63:0] event_state_hash;
    wire core_busy;
    wire core_done;
    wire core_error;
    wire [31:0] core_cycle_count;

    assign corpus_req_ready = !corpus_rsp_valid;

    always_ff @(posedge clk_25mhz or negedge rst_n) begin
        if (!rst_n) begin
            started <= 1'b0;
            corpus_rsp_valid <= 1'b0;
            corpus_rsp_data <= 8'd0;
        end else begin
            if (core_start_valid && core_start_ready)
                started <= 1'b1;
            if (corpus_rsp_valid && corpus_rsp_ready)
                corpus_rsp_valid <= 1'b0;
            if (corpus_req_valid && corpus_req_ready) begin
                corpus_rsp_valid <= 1'b1;
                corpus_rsp_data <= corpus_req_addr[7:0] ^
                    {8{uart_rx}};
            end
        end
    end

    /* verilator lint_off PINCONNECTEMPTY */
    training_fit_core core (
        .clk(clk_25mhz),
        .rst_n(rst_n),
        .start_valid(core_start_valid),
        .start_ready(core_start_ready),
        .stop_after(6'd1 + {5'd0, uart_rx}),
        .corpus_req_valid(corpus_req_valid),
        .corpus_req_ready(corpus_req_ready),
        .corpus_req_addr(corpus_req_addr),
        .corpus_rsp_valid(corpus_rsp_valid),
        .corpus_rsp_ready(corpus_rsp_ready),
        .corpus_rsp_data(corpus_rsp_data),
        .event_valid(event_valid),
        .event_ready(1'b1),
        .event_stage(),
        .event_ordinal(),
        .event_step(),
        .event_hash(event_hash),
        .event_state_hash(event_state_hash),
        .event_dataset_hash(),
        .event_tokenizer_hash(),
        .event_tokens_hash(),
        .event_params_hash(),
        .event_gradients_hash(),
        .event_adam_m_hash(),
        .event_adam_v_hash(),
        .event_activations_hash(),
        .event_backward_hash(),
        .event_rng_state(),
        .event_beta1_pow(),
        .event_beta2_pow(),
        .event_loss(),
        .event_learning_rate(),
        .event_p_stores(),
        .event_g_stores(),
        .event_m_stores(),
        .event_v_stores(),
        .event_p_saturations(),
        .event_g_saturations(),
        .event_m_saturations(),
        .event_v_saturations(),
        .event_p_underflows(),
        .event_g_underflows(),
        .event_m_underflows(),
        .event_v_underflows(),
        .event_denom_zero(),
        .busy(core_busy),
        .done(core_done),
        .error(core_error),
        .cycle_count(core_cycle_count)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    assign uart_tx = event_hash[core_cycle_count[5:0]] ^
                     event_state_hash[core_cycle_count[11:6]] ^
                     event_valid ^ core_done;
    assign status_busy = core_busy;
    assign status_error = core_error;
endmodule

`default_nettype wire
