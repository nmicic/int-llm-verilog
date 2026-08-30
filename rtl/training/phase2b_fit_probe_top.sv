// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Structural capacity model for the scheduled config-C training architecture.
// It contains the complete resident memory shapes, one shared exact arithmetic
// lane, one serial wide ALU, one streamed observer, and narrow traversal state.
// It deliberately contains no training semantics.
module phase2b_fit_sdp_ram #(
    parameter integer WIDTH = 16,
    parameter integer DEPTH = 1024,
    parameter integer ADDR_WIDTH = 10
) (
    input  wire                  clk,
    input  wire                  read_enable,
    input  wire [ADDR_WIDTH-1:0] read_address,
    output logic [WIDTH-1:0]     read_data,
    input  wire                  write_enable,
    input  wire [ADDR_WIDTH-1:0] write_address,
    input  wire [WIDTH-1:0]      write_data
);
    (* ram_style = "block", no_rw_check *)
    logic [WIDTH-1:0] storage [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (read_enable)
            read_data <= storage[read_address];
        if (write_enable)
            storage[write_address] <= write_data;
    end
endmodule

module phase2b_fit_wide_sdp_ram #(
    parameter integer DEPTH = 6144,
    parameter integer ADDR_WIDTH = 13
) (
    input  wire                  clk,
    input  wire                  read_enable,
    input  wire [ADDR_WIDTH-1:0] read_address,
    output logic [63:0]          read_data,
    input  wire                  write_enable,
    input  wire [ADDR_WIDTH-1:0] write_address,
    input  wire [63:0]           write_data
);
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane0 [0:DEPTH-1];
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane1 [0:DEPTH-1];
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane2 [0:DEPTH-1];
    (* ram_style = "block", no_rw_check *)
    logic [15:0] lane3 [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (read_enable) begin
            read_data[15:0] <= lane0[read_address];
            read_data[31:16] <= lane1[read_address];
            read_data[47:32] <= lane2[read_address];
            read_data[63:48] <= lane3[read_address];
        end
        if (write_enable) begin
            lane0[write_address] <= write_data[15:0];
            lane1[write_address] <= write_data[31:16];
            lane2[write_address] <= write_data[47:32];
            lane3[write_address] <= write_data[63:48];
        end
    end
endmodule

module phase2b_fit_probe_top (
    input  wire clk_25mhz,
    input  wire reset_n,
    input  wire uart_rx,
    output wire uart_tx,
    output wire status_busy,
    output wire status_error
);
    localparam integer STATE_WORDS = 78496;
    localparam integer SCRATCH_WORDS = 6144;
    localparam integer LENGTH_CHAR_BYTES = 32161;
    localparam integer ORDER_WORDS = 32033;
    localparam logic [16:0] STATE_LAST = 17'(STATE_WORDS - 1);
    localparam logic [12:0] SCRATCH_LAST = 13'(SCRATCH_WORDS - 1);
    localparam logic [14:0] LENGTH_LAST = 15'(LENGTH_CHAR_BYTES - 1);
    localparam logic [14:0] ORDER_LAST = 15'(ORDER_WORDS - 1);

    typedef enum logic [3:0] {
        ST_STATE_FILL,
        ST_SCRATCH_FILL,
        ST_LENGTH_FILL,
        ST_ORDER_FILL,
        ST_MEMORY_SCAN,
        ST_MATH_REQUEST,
        ST_MATH_RESPONSE,
        ST_ALU_REQUEST,
        ST_ALU_RESPONSE,
        ST_HASH_REQUEST,
        ST_HASH_RESPONSE
    } state_t;

    wire rst_n;
    ecp5_reset_synchronizer reset_sync (
        .clk(clk_25mhz),
        .reset_n_async(reset_n),
        .reset_n_sync(rst_n)
    );

    state_t state;
    logic [16:0] state_address;
    logic [12:0] scratch_address;
    logic [14:0] length_address;
    logic [14:0] order_address;
    logic [63:0] signature;
    logic [63:0] operand_a;
    logic [63:0] operand_b;

    logic state_read_enable;
    logic state_write_enable;
    logic [15:0] state_read_data;
    logic [15:0] state_write_data;
    logic scratch_read_enable;
    logic scratch_write_enable;
    logic [63:0] scratch_read_data;
    logic [63:0] scratch_write_data;
    logic length_read_enable;
    logic length_write_enable;
    logic [7:0] length_read_data;
    logic [7:0] length_write_data;
    logic order_read_enable;
    logic order_write_enable;
    logic [15:0] order_read_data;
    logic [15:0] order_write_data;

    phase2b_fit_sdp_ram #(
        .WIDTH(16), .DEPTH(STATE_WORDS), .ADDR_WIDTH(17)
    ) state_store (
        .clk(clk_25mhz),
        .read_enable(state_read_enable), .read_address(state_address),
        .read_data(state_read_data),
        .write_enable(state_write_enable), .write_address(state_address),
        .write_data(state_write_data)
    );

    phase2b_fit_wide_sdp_ram #(
        .DEPTH(SCRATCH_WORDS), .ADDR_WIDTH(13)
    ) scratch_store (
        .clk(clk_25mhz),
        .read_enable(scratch_read_enable), .read_address(scratch_address),
        .read_data(scratch_read_data),
        .write_enable(scratch_write_enable), .write_address(scratch_address),
        .write_data(scratch_write_data)
    );

    phase2b_fit_sdp_ram #(
        .WIDTH(8), .DEPTH(LENGTH_CHAR_BYTES), .ADDR_WIDTH(15)
    ) length_char_store (
        .clk(clk_25mhz),
        .read_enable(length_read_enable), .read_address(length_address),
        .read_data(length_read_data),
        .write_enable(length_write_enable), .write_address(length_address),
        .write_data(length_write_data)
    );

    phase2b_fit_sdp_ram #(
        .WIDTH(16), .DEPTH(ORDER_WORDS), .ADDR_WIDTH(15)
    ) order_store (
        .clk(clk_25mhz),
        .read_enable(order_read_enable), .read_address(order_address),
        .read_data(order_read_data),
        .write_enable(order_write_enable), .write_address(order_address),
        .write_data(order_write_data)
    );

    logic math_req_valid;
    logic math_req_ready;
    logic math_rsp_valid;
    logic [63:0] math_rsp_result;
    fixed_math_engine math_lane (
        .clk(clk_25mhz), .rst_n(rst_n),
        .req_valid(math_req_valid), .req_ready(math_req_ready),
        .req_op(3'd1), .req_a(operand_a), .req_b(operand_b),
        .rsp_valid(math_rsp_valid), .rsp_ready(1'b1),
        .rsp_result(math_rsp_result)
    );

    logic alu_req_valid;
    logic alu_req_ready;
    logic alu_rsp_valid;
    logic [15:0] alu_rsp_limb;
    logic [1:0] alu_rsp_limb_index;
    logic alu_rsp_last;
    logic alu_rsp_greater;
    wide_alu_serial alu_lane (
        .clk(clk_25mhz), .rst_n(rst_n),
        .req_valid(alu_req_valid), .req_ready(alu_req_ready),
        .req_a(operand_a), .req_b(operand_b),
        .req_subtract(signature[0]), .req_compare(1'b1),
        .req_compare_value(signature),
        .rsp_valid(alu_rsp_valid), .rsp_ready(1'b1),
        .rsp_limb(alu_rsp_limb), .rsp_limb_index(alu_rsp_limb_index),
        .rsp_last(alu_rsp_last), .rsp_greater(alu_rsp_greater)
    );

    logic hash_req_valid;
    logic hash_req_ready;
    logic hash_rsp_valid;
    logic [15:0] hash_rsp_limb;
    logic [1:0] hash_rsp_limb_index;
    logic hash_rsp_last;
    fnv1a_byte observer (
        .clk(clk_25mhz), .rst_n(rst_n),
        .req_valid(hash_req_valid), .req_ready(hash_req_ready),
        .req_hash(signature), .req_byte(length_read_data),
        .rsp_valid(hash_rsp_valid), .rsp_ready(1'b1),
        .rsp_limb(hash_rsp_limb), .rsp_limb_index(hash_rsp_limb_index),
        .rsp_last(hash_rsp_last)
    );

    always_comb begin
        state_read_enable = state == ST_MEMORY_SCAN;
        state_write_enable = state == ST_STATE_FILL || state == ST_MEMORY_SCAN;
        state_write_data = state == ST_STATE_FILL
            ? ({15'd0, uart_rx} ^ state_address[15:0])
            : (state_read_data ^ signature[15:0]);

        scratch_read_enable = state == ST_MEMORY_SCAN;
        scratch_write_enable = state == ST_SCRATCH_FILL ||
                               state == ST_MEMORY_SCAN;
        scratch_write_data = state == ST_SCRATCH_FILL
            ? ({64{uart_rx}} ^ {51'd0, scratch_address})
            : (scratch_read_data ^ signature);

        length_read_enable = state == ST_MEMORY_SCAN;
        length_write_enable = state == ST_LENGTH_FILL ||
                              state == ST_MEMORY_SCAN;
        length_write_data = state == ST_LENGTH_FILL
            ? ({7'd0, uart_rx} ^ length_address[7:0])
            : (length_read_data ^ signature[7:0]);

        order_read_enable = state == ST_MEMORY_SCAN;
        order_write_enable = state == ST_ORDER_FILL ||
                             state == ST_MEMORY_SCAN;
        order_write_data = state == ST_ORDER_FILL
            ? ({15'd0, uart_rx} ^ {1'b0, order_address})
            : (order_read_data ^ signature[31:16]);

        math_req_valid = state == ST_MATH_REQUEST;
        alu_req_valid = state == ST_ALU_REQUEST;
        hash_req_valid = state == ST_HASH_REQUEST;
    end

    always_ff @(posedge clk_25mhz or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_STATE_FILL;
            state_address <= 17'd0;
            scratch_address <= 13'd0;
            length_address <= 15'd0;
            order_address <= 15'd0;
            signature <= 64'hcbf2_9ce4_8422_2325;
            operand_a <= 64'd0;
            operand_b <= 64'd0;
        end else begin
            case (state)
                ST_STATE_FILL: begin
                    if (state_address == STATE_LAST) begin
                        state_address <= 17'd0;
                        state <= ST_SCRATCH_FILL;
                    end else begin
                        state_address <= state_address + 1'b1;
                    end
                end

                ST_SCRATCH_FILL: begin
                    if (scratch_address == SCRATCH_LAST) begin
                        scratch_address <= 13'd0;
                        state <= ST_LENGTH_FILL;
                    end else begin
                        scratch_address <= scratch_address + 1'b1;
                    end
                end

                ST_LENGTH_FILL: begin
                    if (length_address == LENGTH_LAST) begin
                        length_address <= 15'd0;
                        state <= ST_ORDER_FILL;
                    end else begin
                        length_address <= length_address + 1'b1;
                    end
                end

                ST_ORDER_FILL: begin
                    if (order_address == ORDER_LAST) begin
                        order_address <= 15'd0;
                        state <= ST_MEMORY_SCAN;
                    end else begin
                        order_address <= order_address + 1'b1;
                    end
                end

                ST_MEMORY_SCAN: begin
                    signature <= signature ^ scratch_read_data ^
                        {32'd0, order_read_data, state_read_data} ^
                        {56'd0, length_read_data};
                    if (state_address == STATE_LAST) begin
                        state_address <= 17'd0;
                        scratch_address <= 13'd0;
                        length_address <= 15'd0;
                        order_address <= 15'd0;
                        operand_a <= scratch_read_data;
                        operand_b <= {48'd0, state_read_data};
                        state <= ST_MATH_REQUEST;
                    end else begin
                        state_address <= state_address + 1'b1;
                        scratch_address <= scratch_address == SCRATCH_LAST
                            ? 13'd0 : scratch_address + 1'b1;
                        length_address <= length_address == LENGTH_LAST
                            ? 15'd0 : length_address + 1'b1;
                        order_address <= order_address == ORDER_LAST
                            ? 15'd0 : order_address + 1'b1;
                    end
                end

                ST_MATH_REQUEST: begin
                    if (math_req_ready)
                        state <= ST_MATH_RESPONSE;
                end

                ST_MATH_RESPONSE: begin
                    if (math_rsp_valid) begin
                        signature <= signature ^ math_rsp_result;
                        operand_a <= math_rsp_result;
                        operand_b <= signature;
                        state <= ST_ALU_REQUEST;
                    end
                end

                ST_ALU_REQUEST: begin
                    if (alu_req_ready)
                        state <= ST_ALU_RESPONSE;
                end

                ST_ALU_RESPONSE: begin
                    if (alu_rsp_valid) begin
                        case (alu_rsp_limb_index)
                            2'd0: signature[15:0] <= alu_rsp_limb;
                            2'd1: signature[31:16] <= alu_rsp_limb;
                            2'd2: signature[47:32] <= alu_rsp_limb;
                            default: signature[63:48] <= alu_rsp_limb;
                        endcase
                        if (alu_rsp_last) begin
                            signature[0] <= signature[0] ^ alu_rsp_greater;
                            state <= ST_HASH_REQUEST;
                        end
                    end
                end

                ST_HASH_REQUEST: begin
                    if (hash_req_ready)
                        state <= ST_HASH_RESPONSE;
                end

                ST_HASH_RESPONSE: begin
                    if (hash_rsp_valid) begin
                        case (hash_rsp_limb_index)
                            2'd0: signature[15:0] <= hash_rsp_limb;
                            2'd1: signature[31:16] <= hash_rsp_limb;
                            2'd2: signature[47:32] <= hash_rsp_limb;
                            default: signature[63:48] <= hash_rsp_limb;
                        endcase
                        if (hash_rsp_last)
                            state <= ST_MEMORY_SCAN;
                    end
                end

                default: state <= ST_STATE_FILL;
            endcase
        end
    end

    assign uart_tx = signature[state_address[5:0]] ^ uart_rx;
    assign status_busy = state != ST_HASH_RESPONSE;
    assign status_error = state_read_data[state_address[3:0]] ^
                          order_read_data[order_address[3:0]] ^
                          length_read_data[length_address[2:0]];
endmodule

`default_nettype wire
