// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// One raw byte of FNV-1a. The term and accumulator live as 16-bit limbs in
// one EBR. This retains the exact seven shifted additions for
// 0x100000001b3 while avoiding two distributed 64-bit work registers.
module fnv1a_byte (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        req_valid,
    output logic       req_ready,
    input  wire [63:0] req_hash,
    input  wire [7:0]  req_byte,
    output logic        rsp_valid,
    input  wire         rsp_ready,
    output logic [15:0] rsp_limb,
    output logic [1:0]  rsp_limb_index,
    output logic        rsp_last
);

    localparam logic [7:0] TERM_BASE = 8'd0;
    localparam logic [7:0] ACC_BASE = 8'd4;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_LOAD,
        ST_FIRST_REQ,
        ST_FIRST_WRITE,
        ST_ACC_REQ,
        ST_ACC_CAPTURE,
        ST_TERM_READY,
        ST_SHIFT_REQ,
        ST_SHIFT_WRITE,
        ST_RESULT_REQ,
        ST_RESULT_CAPTURE
    } state_t;

    state_t state;
    logic [1:0] limb_index;
    logic [2:0] term_index;
    logic [5:0] shift_remaining;
    logic [15:0] accumulator_limb;
    logic add_carry;
    logic shift_carry;

    logic memory_read_enable;
    logic [7:0] memory_read_address;
    logic [15:0] memory_read_data;
    logic memory_write_enable;
    logic [7:0] memory_write_address;
    logic [15:0] memory_write_data;
    logic [15:0] request_limb;
    logic [16:0] sum_next;

    function automatic logic [5:0] next_shift(input logic [2:0] term);
        begin
            case (term)
                3'd0: next_shift = 6'd1;
                3'd1: next_shift = 6'd3;
                3'd2: next_shift = 6'd1;
                3'd3: next_shift = 6'd2;
                3'd4: next_shift = 6'd1;
                default: next_shift = 6'd32;
            endcase
        end
    endfunction

    limb_scratch_ram work_ram (
        .clk(clk),
        .read_enable(memory_read_enable),
        .read_address(memory_read_address),
        .read_data(memory_read_data),
        .write_enable(memory_write_enable),
        .write_address(memory_write_address),
        .write_data(memory_write_data)
    );

    always_comb begin
        req_ready = (state == ST_LOAD) && (limb_index == 2'd3);
        rsp_valid = (state == ST_RESULT_CAPTURE);
        rsp_limb = memory_read_data;
        rsp_limb_index = limb_index;
        rsp_last = limb_index == 2'd3;

        case (limb_index)
            2'd0: request_limb = req_hash[15:0] ^ {8'd0, req_byte};
            2'd1: request_limb = req_hash[31:16];
            2'd2: request_limb = req_hash[47:32];
            default: request_limb = req_hash[63:48];
        endcase

        sum_next = {1'b0, accumulator_limb} +
                   {1'b0, memory_read_data} +
                   {{16{1'b0}}, add_carry};

        memory_read_enable = 1'b0;
        memory_read_address = TERM_BASE + {6'd0, limb_index};
        case (state)
            ST_FIRST_REQ, ST_SHIFT_REQ:
                memory_read_enable = 1'b1;
            ST_ACC_REQ: begin
                memory_read_enable = 1'b1;
                memory_read_address = ACC_BASE + {6'd0, limb_index};
            end
            ST_ACC_CAPTURE:
                memory_read_enable = 1'b1;
            ST_RESULT_REQ: begin
                memory_read_enable = 1'b1;
                memory_read_address = ACC_BASE + {6'd0, limb_index};
            end
            default: begin end
        endcase

        memory_write_enable = 1'b0;
        memory_write_address = TERM_BASE + {6'd0, limb_index};
        memory_write_data = 16'd0;
        case (state)
            ST_LOAD: begin
                memory_write_enable = req_valid;
                memory_write_data = request_limb;
            end
            ST_FIRST_WRITE: begin
                memory_write_enable = 1'b1;
                memory_write_address = ACC_BASE + {6'd0, limb_index};
                memory_write_data = memory_read_data;
            end
            ST_TERM_READY: begin
                memory_write_enable = 1'b1;
                memory_write_address = ACC_BASE + {6'd0, limb_index};
                memory_write_data = sum_next[15:0];
            end
            ST_SHIFT_WRITE: begin
                memory_write_enable = 1'b1;
                memory_write_data = {memory_read_data[14:0], shift_carry};
            end
            default: begin end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            limb_index <= 2'd0;
            term_index <= 3'd0;
            shift_remaining <= 6'd0;
            accumulator_limb <= 16'd0;
            add_carry <= 1'b0;
            shift_carry <= 1'b0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid) begin
                        limb_index <= 2'd0;
                        state <= ST_LOAD;
                    end
                end

                ST_LOAD: begin
                    if (req_valid) begin
                        if (limb_index == 2'd3) begin
                            limb_index <= 2'd0;
                            term_index <= 3'd0;
                            add_carry <= 1'b0;
                            state <= ST_FIRST_REQ;
                        end else begin
                            limb_index <= limb_index + 2'd1;
                        end
                    end
                end

                ST_FIRST_REQ: state <= ST_FIRST_WRITE;

                ST_FIRST_WRITE: begin
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        term_index <= 3'd1;
                        shift_remaining <= next_shift(3'd0);
                        shift_carry <= 1'b0;
                        state <= ST_SHIFT_REQ;
                    end else begin
                        limb_index <= limb_index + 2'd1;
                        state <= ST_FIRST_REQ;
                    end
                end

                ST_ACC_REQ: state <= ST_ACC_CAPTURE;

                ST_ACC_CAPTURE: begin
                    accumulator_limb <= memory_read_data;
                    state <= ST_TERM_READY;
                end

                ST_TERM_READY: begin
                    add_carry <= sum_next[16];
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        add_carry <= 1'b0;
                        if (term_index == 3'd6) begin
                            state <= ST_RESULT_REQ;
                        end else begin
                            shift_remaining <= next_shift(term_index);
                            term_index <= term_index + 3'd1;
                            shift_carry <= 1'b0;
                            state <= ST_SHIFT_REQ;
                        end
                    end else begin
                        limb_index <= limb_index + 2'd1;
                        state <= ST_ACC_REQ;
                    end
                end

                ST_SHIFT_REQ: state <= ST_SHIFT_WRITE;

                ST_SHIFT_WRITE: begin
                    shift_carry <= memory_read_data[15];
                    if (limb_index == 2'd3) begin
                        limb_index <= 2'd0;
                        shift_carry <= 1'b0;
                        if (shift_remaining == 6'd1) begin
                            add_carry <= 1'b0;
                            state <= ST_ACC_REQ;
                        end else begin
                            shift_remaining <= shift_remaining - 6'd1;
                            state <= ST_SHIFT_REQ;
                        end
                    end else begin
                        limb_index <= limb_index + 2'd1;
                        state <= ST_SHIFT_REQ;
                    end
                end

                ST_RESULT_REQ: state <= ST_RESULT_CAPTURE;

                ST_RESULT_CAPTURE: begin
                    if (rsp_valid && rsp_ready) begin
                        if (limb_index == 2'd3) begin
                            state <= ST_IDLE;
                        end else begin
                            limb_index <= limb_index + 2'd1;
                            state <= ST_RESULT_REQ;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
