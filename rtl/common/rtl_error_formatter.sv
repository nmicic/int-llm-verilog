// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Streams the exact rejected-load grammar: "RTL_ERROR=%02x\n".
module rtl_error_formatter (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,
    input  wire [7:0] error_code,
    output logic      start_ready,
    output logic      result_valid,
    input  wire       result_ready,
    output logic [7:0] result_data,
    output logic      result_last,
    output logic      busy,
    output logic      done
);

    logic [3:0] index;
    logic [7:0] captured_error;

    function automatic logic [7:0] hex_digit(input logic [3:0] value);
        begin
            hex_digit = (value < 4'd10) ? (8'h30 + {4'd0, value})
                                        : (8'h61 + {4'd0, value - 4'd10});
        end
    endfunction

    always_comb begin
        start_ready = !busy;
        result_valid = busy;
        result_last = busy && (index == 4'd12);
        case (index)
            4'd0: result_data = "R";
            4'd1: result_data = "T";
            4'd2: result_data = "L";
            4'd3: result_data = "_";
            4'd4: result_data = "E";
            4'd5: result_data = "R";
            4'd6: result_data = "R";
            4'd7: result_data = "O";
            4'd8: result_data = "R";
            4'd9: result_data = "=";
            4'd10: result_data = hex_digit(captured_error[7:4]);
            4'd11: result_data = hex_digit(captured_error[3:0]);
            default: result_data = 8'h0a;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            index <= 4'd0;
            captured_error <= 8'd0;
            busy <= 1'b0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start && start_ready) begin
                index <= 4'd0;
                captured_error <= error_code;
                busy <= 1'b1;
            end else if (result_valid && result_ready) begin
                if (result_last) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end else begin
                    index <= index + 4'd1;
                end
            end
        end
    end

endmodule

`default_nettype wire
