// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Fixed 115200-baud, 8N1 transmitter for a 12 MHz clock.
module uart_tx_8n1 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       byte_valid,
    output logic      byte_ready,
    input  wire [7:0] byte_data,
    output logic      uart_tx
);

    localparam logic [6:0] BIT_RELOAD = 7'd103;

    logic busy;
    logic [6:0] baud_count;
    logic [3:0] bit_index;
    logic [9:0] shift_register;

    always_comb begin
        byte_ready = !busy;
        uart_tx = busy ? shift_register[0] : 1'b1;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0;
            baud_count <= 7'd0;
            bit_index <= 4'd0;
            shift_register <= 10'h3ff;
        end else begin
            if (!busy) begin
                if (byte_valid && byte_ready) begin
                    // start, eight data bits LSB first, stop
                    shift_register <= {1'b1, byte_data, 1'b0};
                    baud_count <= BIT_RELOAD;
                    bit_index <= 4'd0;
                    busy <= 1'b1;
                end
            end else if (baud_count != 7'd0) begin
                baud_count <= baud_count - 7'd1;
            end else if (bit_index == 4'd9) begin
                busy <= 1'b0;
                shift_register <= 10'h3ff;
            end else begin
                shift_register <= {1'b1, shift_register[9:1]};
                baud_count <= BIT_RELOAD;
                bit_index <= bit_index + 4'd1;
            end
        end
    end

endmodule

`default_nettype wire
