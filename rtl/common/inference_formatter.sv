// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Streams the exact successful-inference transcript. Fixed protocol text is
// held in a small synchronous ROM so it consumes one otherwise-idle EBR rather
// than a collection of distributed decode trees.
module inference_formatter (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    output logic        start_ready,
    input  wire         error_start,
    output logic        error_start_ready,
    input  wire [7:0]   error_code,
    input  wire [63:0]  sample_hash,
    input  wire [63:0]  logits_hash,
    input  wire [15:0]  steps,
    input  wire         gate_pass,

    output logic        name_req_valid,
    input  wire         name_req_ready,
    output logic [4:0]  name_req_index,
    input  wire         name_rsp_valid,
    output logic        name_rsp_ready,
    input  wire [63:0]  name_rsp_word,
    input  wire [3:0]   name_rsp_length,

    output logic        result_valid,
    input  wire         result_ready,
    output logic [7:0]  result_data,
    output logic        result_last,
    output logic        busy,
    output logic        done
);

    localparam logic [6:0] ROM_HEADER_FIRST = 7'd0;
    localparam logic [6:0] ROM_HEADER_LAST = 7'd24;
    localparam logic [6:0] ROM_MIDDLE_FIRST = 7'd25;
    localparam logic [6:0] ROM_MIDDLE_LAST = 7'd37;
    localparam logic [6:0] ROM_STEPS_FIRST = 7'd38;
    localparam logic [6:0] ROM_STEPS_LAST = 7'd44;
    localparam logic [6:0] ROM_SAMPLE_FIRST = 7'd45;
    localparam logic [6:0] ROM_SAMPLE_LAST = 7'd51;
    localparam logic [6:0] ROM_GATE_FIRST = 7'd52;
    localparam logic [6:0] ROM_GATE_LAST = 7'd60;
    localparam logic [6:0] ROM_PASS_FIRST = 7'd61;
    localparam logic [6:0] ROM_PASS_LAST = 7'd64;
    localparam logic [6:0] ROM_FAIL_FIRST = 7'd65;
    localparam logic [6:0] ROM_FAIL_LAST = 7'd68;
    localparam logic [6:0] ROM_ERROR_FIRST = 7'd69;
    localparam logic [6:0] ROM_ERROR_LAST = 7'd78;

    typedef enum logic [4:0] {
        ST_IDLE,
        ST_ROM_REQ,
        ST_ROM_OUT,
        ST_SAMPLE_HASH,
        ST_LOGITS_HASH,
        ST_STEP_BEGIN,
        ST_STEP_DIGIT,
        ST_HEADER_LF,
        ST_NAME_REQ,
        ST_NAME_RSP,
        ST_SAMPLE_TENS,
        ST_SAMPLE_ONES,
        ST_SAMPLE_SPACE,
        ST_NAME_BYTES,
        ST_SAMPLE_LF,
        ST_GATE_WORD_BEGIN,
        ST_FINAL_LF,
        ST_ERROR_HIGH,
        ST_ERROR_LOW,
        ST_ERROR_LF
    } state_t;

    state_t state;
    state_t rom_return_state;
    logic [6:0] rom_address;
    logic [6:0] rom_last;
    logic rom_read_enable;
    logic [7:0] rom_read_data;

    logic [4:0] index;
    logic [4:0] sample_index;
    logic [3:0] name_length;
    logic [3:0] name_byte_index;
    logic [3:0] name_source_index;
    logic [7:0] name_byte;

    logic decimal_busy;
    logic decimal_hundreds_phase;
    logic [15:0] decimal_remainder;
    logic [15:0] decimal_subtrahend;
    logic [16:0] decimal_difference;
    logic [3:0] step_hundreds;
    logic [3:0] step_tens;
    logic [3:0] step_ones;
    logic [1:0] step_digit_phase;
    logic [3:0] selected_step_digit;
    logic [3:0] selected_hash_nibble;

    function automatic logic [7:0] hex_digit(input logic [3:0] value);
        begin
            hex_digit = (value < 4'd10) ? (8'h30 + {4'd0, value})
                                        : (8'h57 + {4'd0, value});
        end
    endfunction

    format_string_rom fixed_text (
        .clk(clk),
        .read_enable(rom_read_enable),
        .read_address(rom_address),
        .read_data(rom_read_data)
    );

    always_comb begin
        start_ready = (state == ST_IDLE);
        error_start_ready = (state == ST_IDLE);
        busy = (state != ST_IDLE);
        name_req_valid = (state == ST_NAME_REQ);
        name_req_index = sample_index;
        name_rsp_ready = name_rsp_valid && result_ready &&
            (((state == ST_SAMPLE_SPACE) && (name_length == 4'd0)) ||
             ((state == ST_NAME_BYTES) &&
              (name_byte_index == (name_length - 4'd1))));
        rom_read_enable = (state == ST_ROM_REQ);
        name_source_index = name_length - 4'd1 - name_byte_index;
        case (name_source_index)
            4'd0: name_byte = name_rsp_word[7:0];
            4'd1: name_byte = name_rsp_word[15:8];
            4'd2: name_byte = name_rsp_word[23:16];
            4'd3: name_byte = name_rsp_word[31:24];
            4'd4: name_byte = name_rsp_word[39:32];
            4'd5: name_byte = name_rsp_word[47:40];
            4'd6: name_byte = name_rsp_word[55:48];
            4'd7: name_byte = name_rsp_word[63:56];
            default: name_byte = 8'd0;
        endcase

        decimal_subtrahend = decimal_hundreds_phase ? 16'd100 : 16'd10;
        decimal_difference = {1'b0, decimal_remainder} -
                             {1'b0, decimal_subtrahend};

        case (step_digit_phase)
            2'd2: selected_step_digit = step_hundreds;
            2'd1: selected_step_digit = step_tens;
            default: selected_step_digit = step_ones;
        endcase

        // One nibble selector is shared by both observer hashes.
        case (index[3:0])
            4'd0: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[63:60] : logits_hash[63:60];
            4'd1: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[59:56] : logits_hash[59:56];
            4'd2: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[55:52] : logits_hash[55:52];
            4'd3: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[51:48] : logits_hash[51:48];
            4'd4: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[47:44] : logits_hash[47:44];
            4'd5: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[43:40] : logits_hash[43:40];
            4'd6: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[39:36] : logits_hash[39:36];
            4'd7: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[35:32] : logits_hash[35:32];
            4'd8: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[31:28] : logits_hash[31:28];
            4'd9: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[27:24] : logits_hash[27:24];
            4'd10: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[23:20] : logits_hash[23:20];
            4'd11: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[19:16] : logits_hash[19:16];
            4'd12: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[15:12] : logits_hash[15:12];
            4'd13: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[11:8] : logits_hash[11:8];
            4'd14: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[7:4] : logits_hash[7:4];
            default: selected_hash_nibble = (state == ST_SAMPLE_HASH)
                ? sample_hash[3:0] : logits_hash[3:0];
        endcase

        result_valid = 1'b0;
        result_data = 8'd0;
        result_last = 1'b0;
        case (state)
            ST_ROM_OUT: begin
                result_valid = 1'b1;
                result_data = rom_read_data;
            end
            ST_SAMPLE_HASH, ST_LOGITS_HASH: begin
                result_valid = 1'b1;
                result_data = hex_digit(selected_hash_nibble);
            end
            ST_STEP_DIGIT: begin
                result_valid = 1'b1;
                result_data = 8'h30 + {4'd0, selected_step_digit};
            end
            ST_HEADER_LF, ST_SAMPLE_LF, ST_FINAL_LF, ST_ERROR_LF: begin
                result_valid = 1'b1;
                result_data = 8'h0a;
                result_last = (state == ST_FINAL_LF) ||
                              (state == ST_ERROR_LF);
            end
            ST_SAMPLE_TENS: begin
                result_valid = 1'b1;
                if (sample_index == 5'd19)
                    result_data = "2";
                else if (sample_index >= 5'd9)
                    result_data = "1";
                else
                    result_data = "0";
            end
            ST_SAMPLE_ONES: begin
                result_valid = 1'b1;
                if (sample_index == 5'd19)
                    result_data = "0";
                else if (sample_index >= 5'd9)
                    result_data = 8'h30 + {3'd0, sample_index - 5'd9};
                else
                    result_data = 8'h31 + {3'd0, sample_index};
            end
            ST_SAMPLE_SPACE: begin
                result_valid = 1'b1;
                result_data = " ";
            end
            ST_NAME_BYTES: begin
                result_valid = 1'b1;
                result_data = name_byte;
            end
            ST_ERROR_HIGH: begin
                result_valid = 1'b1;
                result_data = hex_digit(error_code[7:4]);
            end
            ST_ERROR_LOW: begin
                result_valid = 1'b1;
                result_data = hex_digit(error_code[3:0]);
            end
            default: begin end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            rom_return_state <= ST_IDLE;
            rom_address <= ROM_HEADER_FIRST;
            rom_last <= ROM_HEADER_LAST;
            index <= 5'd0;
            sample_index <= 5'd0;
            name_length <= 4'd0;
            name_byte_index <= 4'd0;
            decimal_busy <= 1'b0;
            decimal_hundreds_phase <= 1'b1;
            decimal_remainder <= 16'd0;
            step_hundreds <= 4'd0;
            step_tens <= 4'd0;
            step_ones <= 4'd0;
            step_digit_phase <= 2'd0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;

            if ((state == ST_IDLE) && start && start_ready) begin
                decimal_busy <= 1'b1;
                decimal_hundreds_phase <= 1'b1;
                decimal_remainder <= steps;
                step_hundreds <= 4'd0;
                step_tens <= 4'd0;
                step_ones <= 4'd0;
            end else if (decimal_busy) begin
                if (!decimal_difference[16]) begin
                    decimal_remainder <= decimal_difference[15:0];
                    if (decimal_hundreds_phase)
                        step_hundreds <= step_hundreds + 4'd1;
                    else
                        step_tens <= step_tens + 4'd1;
                end else if (decimal_hundreds_phase) begin
                    decimal_hundreds_phase <= 1'b0;
                end else begin
                    step_ones <= decimal_remainder[3:0];
                    decimal_busy <= 1'b0;
                end
            end

            case (state)
                ST_IDLE: begin
                    if (error_start && error_start_ready) begin
                        rom_address <= ROM_ERROR_FIRST;
                        rom_last <= ROM_ERROR_LAST;
                        rom_return_state <= ST_ERROR_HIGH;
                        state <= ST_ROM_REQ;
                    end else if (start && start_ready) begin
                        sample_index <= 5'd0;
                        index <= 5'd0;
                        rom_address <= ROM_HEADER_FIRST;
                        rom_last <= ROM_HEADER_LAST;
                        rom_return_state <= ST_SAMPLE_HASH;
                        state <= ST_ROM_REQ;
                    end
                end

                ST_ROM_REQ: state <= ST_ROM_OUT;

                ST_ROM_OUT: if (result_valid && result_ready) begin
                    if (rom_address == rom_last) begin
                        index <= 5'd0;
                        state <= rom_return_state;
                    end else begin
                        rom_address <= rom_address + 7'd1;
                        state <= ST_ROM_REQ;
                    end
                end

                ST_SAMPLE_HASH: if (result_valid && result_ready) begin
                    if (index == 5'd15) begin
                        rom_address <= ROM_MIDDLE_FIRST;
                        rom_last <= ROM_MIDDLE_LAST;
                        rom_return_state <= ST_LOGITS_HASH;
                        state <= ST_ROM_REQ;
                    end else index <= index + 5'd1;
                end

                ST_LOGITS_HASH: if (result_valid && result_ready) begin
                    if (index == 5'd15) begin
                        rom_address <= ROM_STEPS_FIRST;
                        rom_last <= ROM_STEPS_LAST;
                        rom_return_state <= ST_STEP_BEGIN;
                        state <= ST_ROM_REQ;
                    end else index <= index + 5'd1;
                end

                ST_STEP_BEGIN: begin
                    if (!decimal_busy) begin
                        if (step_hundreds != 4'd0)
                            step_digit_phase <= 2'd2;
                        else if (step_tens != 4'd0)
                            step_digit_phase <= 2'd1;
                        else
                            step_digit_phase <= 2'd0;
                        state <= ST_STEP_DIGIT;
                    end
                end

                ST_STEP_DIGIT: if (result_valid && result_ready) begin
                    if (step_digit_phase == 2'd0)
                        state <= ST_HEADER_LF;
                    else
                        step_digit_phase <= step_digit_phase - 2'd1;
                end

                ST_HEADER_LF: if (result_valid && result_ready)
                    state <= ST_NAME_REQ;

                ST_NAME_REQ: if (name_req_valid && name_req_ready)
                    state <= ST_NAME_RSP;

                ST_NAME_RSP: begin
                    if (name_rsp_valid) begin
                        name_length <= name_rsp_length;
                        name_byte_index <= 4'd0;
                        rom_address <= ROM_SAMPLE_FIRST;
                        rom_last <= ROM_SAMPLE_LAST;
                        rom_return_state <= ST_SAMPLE_TENS;
                        state <= ST_ROM_REQ;
                    end
                end

                ST_SAMPLE_TENS: if (result_valid && result_ready)
                    state <= ST_SAMPLE_ONES;
                ST_SAMPLE_ONES: if (result_valid && result_ready)
                    state <= ST_SAMPLE_SPACE;
                ST_SAMPLE_SPACE: if (result_valid && result_ready) begin
                    if (name_length == 4'd0)
                        state <= ST_SAMPLE_LF;
                    else begin
                        name_byte_index <= 4'd0;
                        state <= ST_NAME_BYTES;
                    end
                end

                ST_NAME_BYTES: if (result_valid && result_ready) begin
                    if (name_byte_index == (name_length - 4'd1))
                        state <= ST_SAMPLE_LF;
                    else begin
                        name_byte_index <= name_byte_index + 4'd1;
                    end
                end

                ST_SAMPLE_LF: if (result_valid && result_ready) begin
                    if (sample_index == 5'd19) begin
                        rom_address <= ROM_GATE_FIRST;
                        rom_last <= ROM_GATE_LAST;
                        rom_return_state <= ST_GATE_WORD_BEGIN;
                        state <= ST_ROM_REQ;
                    end else begin
                        sample_index <= sample_index + 5'd1;
                        state <= ST_NAME_REQ;
                    end
                end

                ST_GATE_WORD_BEGIN: begin
                    rom_address <= gate_pass ? ROM_PASS_FIRST : ROM_FAIL_FIRST;
                    rom_last <= gate_pass ? ROM_PASS_LAST : ROM_FAIL_LAST;
                    rom_return_state <= ST_FINAL_LF;
                    state <= ST_ROM_REQ;
                end

                ST_FINAL_LF: if (result_valid && result_ready) begin
                    state <= ST_IDLE;
                    done <= 1'b1;
                end

                ST_ERROR_HIGH: if (result_valid && result_ready)
                    state <= ST_ERROR_LOW;
                ST_ERROR_LOW: if (result_valid && result_ready)
                    state <= ST_ERROR_LF;
                ST_ERROR_LF: if (result_valid && result_ready) begin
                    state <= ST_IDLE;
                    done <= 1'b1;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
