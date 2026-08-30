// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Strict MGWI v1 streaming loader.  The input is checked in byte order while
// the complete image is written to a 16-bit request/response memory port.
// Writes are acknowledged before another input byte is accepted, so arbitrary
// memory latency cannot lose or reorder model data.
module mgwi_loader (
    input  wire         clk,
    input  wire         rst_n,

    input  wire         model_valid,
    output logic        model_ready,
    input  wire [7:0]   model_data,
    input  wire         model_last,

    output logic        mem_req_valid,
    input  wire         mem_req_ready,
    output logic        mem_req_write,
    output logic [13:0] mem_req_addr,
    output logic [15:0] mem_req_wdata,
    output logic [3:0]  mem_req_wmask,
    input  wire         mem_rsp_valid,
    output logic        mem_rsp_ready,
    // Write acknowledgements carry no meaningful read data.
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [15:0]  mem_rsp_rdata,
    /* verilator lint_on UNUSEDSIGNAL */

    output logic        busy,
    output logic        load_done,
    output logic        model_loaded,
    output logic [7:0]  error
);

    localparam logic [14:0] LAST_BYTE = 15'd29943;

    localparam logic [7:0] ERR_NONE            = 8'h00;
    localparam logic [7:0] ERR_LAST_EARLY      = 8'h01;
    localparam logic [7:0] ERR_LAST_LATE       = 8'h02;
    localparam logic [7:0] ERR_MAGIC           = 8'h03;
    localparam logic [7:0] ERR_VERSION         = 8'h04;
    localparam logic [7:0] ERR_ENDIAN          = 8'h05;
    localparam logic [7:0] ERR_HEADER_RESERVED = 8'h06;
    localparam logic [7:0] ERR_TENSOR_COUNT    = 8'h07;
    localparam logic [7:0] ERR_INDEX_OFFSET    = 8'h08;
    localparam logic [7:0] ERR_DATA_OFFSET     = 8'h09;
    localparam logic [7:0] ERR_CONFIG          = 8'h0a;
    localparam logic [7:0] ERR_CONFIG_RESERVED = 8'h0b;
    localparam logic [7:0] ERR_INDEX_NAME      = 8'h0c;
    localparam logic [7:0] ERR_INDEX_ELEMENTS  = 8'h0d;
    localparam logic [7:0] ERR_INDEX_SHAPE     = 8'h0e;
    localparam logic [7:0] ERR_INDEX_TAG       = 8'h0f;
    localparam logic [7:0] ERR_INDEX_OFFSET_D  = 8'h10;

    typedef enum logic [2:0] {
        ST_PREFETCH,
        ST_LOAD,
        ST_WRITE_REQ,
        ST_WRITE_RSP,
        ST_DONE
    } state_t;

    state_t state;
    logic [14:0] byte_index;
    logic [7:0]  low_byte;
    logic [13:0] pending_addr;
    logic [15:0] pending_data;
    logic        finish_after_write;

    logic [7:0] semantic_error;
    logic [7:0] transfer_error;
    logic       transfer_finishes;

    // Return one byte of a little-endian 64-bit constant without relying on
    // expression-width or signed-shift rules.
    function automatic logic [7:0] u64_byte(
        input logic [63:0] value,
        input logic [2:0]  index
    );
        begin
            case (index)
                3'd0: u64_byte = value[7:0];
                3'd1: u64_byte = value[15:8];
                3'd2: u64_byte = value[23:16];
                3'd3: u64_byte = value[31:24];
                3'd4: u64_byte = value[39:32];
                3'd5: u64_byte = value[47:40];
                3'd6: u64_byte = value[55:48];
                default: u64_byte = value[63:56];
            endcase
        end
    endfunction

    function automatic logic [7:0] u32_byte(
        input logic [31:0] value,
        input logic [1:0]  index
    );
        begin
            case (index)
                2'd0: u32_byte = value[7:0];
                2'd1: u32_byte = value[15:8];
                2'd2: u32_byte = value[23:16];
                default: u32_byte = value[31:24];
            endcase
        end
    endfunction

    function automatic logic [31:0] config_word(input logic [3:0] word_index);
        begin
            case (word_index)
                4'd0: config_word = 32'd32;
                4'd1: config_word = 32'd4;
                4'd2: config_word = 32'd4;
                4'd3: config_word = 32'd8;
                4'd4: config_word = 32'd1;
                4'd5: config_word = 32'd128;
                4'd6: config_word = 32'd27;
                4'd7: config_word = 32'd8;
                default: config_word = 32'd0;
            endcase
        end
    endfunction

    function automatic logic [63:0] tensor_elements(input logic [3:0] entry);
        begin
            case (entry)
                4'd0: tensor_elements = 64'd864;
                4'd1: tensor_elements = 64'd256;
                4'd2: tensor_elements = 64'd864;
                4'd3, 4'd4, 4'd5, 4'd6: tensor_elements = 64'd1024;
                4'd7, 4'd8: tensor_elements = 64'd4096;
                4'd9: tensor_elements = 64'd26;
                default: tensor_elements = 64'd1;
            endcase
        end
    endfunction

    function automatic logic [63:0] tensor_offset(input logic [3:0] entry);
        begin
            case (entry)
                4'd0: tensor_offset = 64'd1184;
                4'd1: tensor_offset = 64'd2912;
                4'd2: tensor_offset = 64'd3424;
                4'd3: tensor_offset = 64'd5152;
                4'd4: tensor_offset = 64'd7200;
                4'd5: tensor_offset = 64'd9248;
                4'd6: tensor_offset = 64'd11296;
                4'd7: tensor_offset = 64'd13344;
                4'd8: tensor_offset = 64'd21536;
                4'd9: tensor_offset = 64'd29728;
                default: tensor_offset = 64'd29936;
            endcase
        end
    endfunction

    function automatic logic [31:0] tensor_ndims(input logic [3:0] entry);
        begin
            tensor_ndims = (entry < 4'd9) ? 32'd2 : 32'd1;
        end
    endfunction

    function automatic logic [31:0] tensor_shape0(input logic [3:0] entry);
        begin
            case (entry)
                4'd0, 4'd2: tensor_shape0 = 32'd27;
                4'd1: tensor_shape0 = 32'd8;
                4'd3, 4'd4, 4'd5, 4'd6, 4'd8: tensor_shape0 = 32'd32;
                4'd7: tensor_shape0 = 32'd128;
                4'd9: tensor_shape0 = 32'd26;
                default: tensor_shape0 = 32'd1;
            endcase
        end
    endfunction

    function automatic logic [31:0] tensor_shape1(input logic [3:0] entry);
        begin
            case (entry)
                4'd0, 4'd1, 4'd2, 4'd3, 4'd4, 4'd5, 4'd6, 4'd7:
                    tensor_shape1 = 32'd32;
                4'd8: tensor_shape1 = 32'd128;
                default: tensor_shape1 = 32'd0;
            endcase
        end
    endfunction

    function automatic logic [31:0] tensor_tag(input logic [3:0] entry);
        begin
            tensor_tag = (entry < 4'd9) ? 32'd12 : 32'hffffffff;
        end
    endfunction

    // Exact tensor name followed by one NUL and zero padding.  Unlisted
    // positions intentionally return zero.
    function automatic logic [7:0] tensor_name_byte(
        input logic [3:0] entry,
        input logic [5:0] position
    );
        begin
            tensor_name_byte = 8'h00;
            case (entry)
                4'd0: case (position)
                    0: tensor_name_byte = "w"; 1: tensor_name_byte = "t";
                    2: tensor_name_byte = "e"; default: tensor_name_byte = 0;
                endcase
                4'd1: case (position)
                    0: tensor_name_byte = "w"; 1: tensor_name_byte = "p";
                    2: tensor_name_byte = "e"; default: tensor_name_byte = 0;
                endcase
                4'd2: case (position)
                    0: tensor_name_byte = "l"; 1: tensor_name_byte = "m";
                    2: tensor_name_byte = "_"; 3: tensor_name_byte = "h";
                    4: tensor_name_byte = "e"; 5: tensor_name_byte = "a";
                    6: tensor_name_byte = "d"; default: tensor_name_byte = 0;
                endcase
                4'd3, 4'd4, 4'd5, 4'd6: case (position)
                    0: tensor_name_byte = "l";  1: tensor_name_byte = "a";
                    2: tensor_name_byte = "y";  3: tensor_name_byte = "e";
                    4: tensor_name_byte = "r";  5: tensor_name_byte = "s";
                    6: tensor_name_byte = ".";  7: tensor_name_byte = "0";
                    8: tensor_name_byte = ".";  9: tensor_name_byte = "a";
                    10: tensor_name_byte = "t"; 11: tensor_name_byte = "t";
                    12: tensor_name_byte = "n"; 13: tensor_name_byte = "_";
                    14: tensor_name_byte = "w";
                    15: case (entry)
                        4'd3: tensor_name_byte = "q";
                        4'd4: tensor_name_byte = "k";
                        4'd5: tensor_name_byte = "v";
                        default: tensor_name_byte = "o";
                    endcase
                    default: tensor_name_byte = 0;
                endcase
                4'd7, 4'd8: case (position)
                    0: tensor_name_byte = "l";  1: tensor_name_byte = "a";
                    2: tensor_name_byte = "y";  3: tensor_name_byte = "e";
                    4: tensor_name_byte = "r";  5: tensor_name_byte = "s";
                    6: tensor_name_byte = ".";  7: tensor_name_byte = "0";
                    8: tensor_name_byte = ".";  9: tensor_name_byte = "m";
                    10: tensor_name_byte = "l"; 11: tensor_name_byte = "p";
                    12: tensor_name_byte = "_"; 13: tensor_name_byte = "f";
                    14: tensor_name_byte = "c";
                    15: tensor_name_byte = (entry == 4'd7) ? "1" : "2";
                    default: tensor_name_byte = 0;
                endcase
                4'd9: case (position)
                    0: tensor_name_byte = "t";  1: tensor_name_byte = "o";
                    2: tensor_name_byte = "k";  3: tensor_name_byte = "e";
                    4: tensor_name_byte = "n";  5: tensor_name_byte = "i";
                    6: tensor_name_byte = "z";  7: tensor_name_byte = "e";
                    8: tensor_name_byte = "r";  9: tensor_name_byte = ".";
                    10: tensor_name_byte = "u"; 11: tensor_name_byte = "c";
                    12: tensor_name_byte = "h"; 13: tensor_name_byte = "a";
                    14: tensor_name_byte = "r"; 15: tensor_name_byte = "s";
                    default: tensor_name_byte = 0;
                endcase
                default: case (position)
                    0: tensor_name_byte = "r"; 1: tensor_name_byte = "n";
                    2: tensor_name_byte = "g"; 3: tensor_name_byte = ".";
                    4: tensor_name_byte = "s"; 5: tensor_name_byte = "t";
                    6: tensor_name_byte = "a"; 7: tensor_name_byte = "t";
                    8: tensor_name_byte = "e"; default: tensor_name_byte = 0;
                endcase
            endcase
        end
    endfunction

    // The first 1,184 bytes are the fixed MGWI schema: header, config, and
    // tensor index.  Keeping the byte and its precise error class together in
    // EBR removes a large runtime decoder.  No model payload byte is stored
    // here; all weights still arrive through model_data after reset.
    function automatic logic [15:0] validation_constant(
        input integer address
    );
        /* verilator lint_off UNUSEDSIGNAL */
        integer entry;
        /* verilator lint_on UNUSEDSIGNAL */
        integer relative;
        logic [7:0] expected;
        logic [7:0] error_code;
        begin
            entry = 0;
            relative = 0;
            expected = 8'd0;
            error_code = ERR_NONE;
            if (address < 4) begin
                error_code = ERR_MAGIC;
                case (address)
                    0: expected = "M";
                    1: expected = "G";
                    2: expected = "W";
                    default: expected = "I";
                endcase
            end else if (address < 8) begin
                error_code = ERR_VERSION;
                expected = u32_byte(32'd1, address[1:0]);
            end else if (address < 12) begin
                error_code = ERR_ENDIAN;
                expected = u32_byte(32'h01020304, address[1:0]);
            end else if (address < 16) begin
                error_code = ERR_TENSOR_COUNT;
                expected = u32_byte(32'd11, address[1:0]);
            end else if (address < 24) begin
                error_code = ERR_INDEX_OFFSET;
                expected = u64_byte(64'd128, address[2:0]);
            end else if (address < 32) begin
                error_code = ERR_DATA_OFFSET;
                expected = u64_byte(64'd1184, address[2:0]);
            end else if (address < 64) begin
                error_code = ERR_HEADER_RESERVED;
            end else if (address < 104) begin
                error_code = ERR_CONFIG;
                expected = u32_byte(config_word(address[5:2]),
                                    address[1:0]);
            end else if (address < 128) begin
                error_code = ERR_CONFIG_RESERVED;
            end else if (address < 1184) begin
                entry = (address - 128) / 96;
                relative = (address - 128) % 96;
                if (relative < 64) begin
                    error_code = ERR_INDEX_NAME;
                    expected = tensor_name_byte(entry[3:0], relative[5:0]);
                end else if (relative < 72) begin
                    error_code = ERR_INDEX_ELEMENTS;
                    expected = u64_byte(tensor_elements(entry[3:0]),
                                        relative[2:0]);
                end else if (relative < 80) begin
                    error_code = ERR_INDEX_OFFSET_D;
                    expected = u64_byte(tensor_offset(entry[3:0]),
                                        relative[2:0]);
                end else if (relative < 84) begin
                    error_code = ERR_INDEX_SHAPE;
                    expected = u32_byte(tensor_ndims(entry[3:0]),
                                        relative[1:0]);
                end else if (relative < 88) begin
                    error_code = ERR_INDEX_SHAPE;
                    expected = u32_byte(tensor_shape0(entry[3:0]),
                                        relative[1:0]);
                end else if (relative < 92) begin
                    error_code = ERR_INDEX_SHAPE;
                    expected = u32_byte(tensor_shape1(entry[3:0]),
                                        relative[1:0]);
                end else begin
                    error_code = ERR_INDEX_TAG;
                    expected = u32_byte(tensor_tag(entry[3:0]),
                                        relative[1:0]);
                end
            end
            validation_constant = {error_code, expected};
        end
    endfunction

    (* ram_style = "block" *)
    logic [15:0] validation_rom [0:2047];
    logic [15:0] validation_word;
    integer validation_init_index;

    initial begin
        for (validation_init_index = 0;
             validation_init_index < 2048;
             validation_init_index = validation_init_index + 1)
            validation_rom[validation_init_index] =
                validation_constant(validation_init_index);
    end

    always_ff @(posedge clk) begin
        if (byte_index < 15'd1184)
            validation_word <= validation_rom[byte_index[10:0]];
    end

    always_comb begin
        semantic_error = ERR_NONE;
        if ((byte_index < 15'd1184) &&
            (model_data != validation_word[7:0]))
            semantic_error = validation_word[15:8];
    end

    always_comb begin
        transfer_finishes = model_last || (byte_index == LAST_BYTE);
        if (error != ERR_NONE) begin
            transfer_error = error;
        end else if (semantic_error != ERR_NONE) begin
            transfer_error = semantic_error;
        end else if (model_last && (byte_index != LAST_BYTE)) begin
            transfer_error = ERR_LAST_EARLY;
        end else if ((byte_index == LAST_BYTE) && !model_last) begin
            transfer_error = ERR_LAST_LATE;
        end else begin
            transfer_error = ERR_NONE;
        end
    end

    always_comb begin
        model_ready = (state == ST_LOAD);
        mem_req_valid = (state == ST_WRITE_REQ);
        mem_req_write = 1'b1;
        mem_req_addr = pending_addr;
        mem_req_wdata = pending_data;
        mem_req_wmask = 4'b1111;
        mem_rsp_ready = (state == ST_WRITE_RSP);
        busy = (state != ST_DONE);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_PREFETCH;
            byte_index <= 15'd0;
            low_byte <= 8'd0;
            pending_addr <= 14'd0;
            pending_data <= 16'd0;
            finish_after_write <= 1'b0;
            load_done <= 1'b0;
            model_loaded <= 1'b0;
            error <= ERR_NONE;
        end else begin
            load_done <= 1'b0;
            case (state)
                ST_PREFETCH: state <= ST_LOAD;

                ST_LOAD: begin
                    if (model_valid && model_ready) begin
                        if (transfer_error != ERR_NONE)
                            error <= transfer_error;

                        if (!byte_index[0]) begin
                            low_byte <= model_data;
                            if (transfer_finishes) begin
                                model_loaded <= 1'b0;
                                load_done <= 1'b1;
                                state <= ST_DONE;
                            end else begin
                                byte_index <= byte_index + 15'd1;
                                state <= ST_PREFETCH;
                            end
                        end else begin
                            pending_addr <= byte_index[14:1];
                            pending_data <= {model_data, low_byte};
                            finish_after_write <= transfer_finishes;
                            byte_index <= byte_index + 15'd1;
                            state <= ST_WRITE_REQ;
                        end
                    end
                end

                ST_WRITE_REQ: begin
                    if (mem_req_valid && mem_req_ready)
                        state <= ST_WRITE_RSP;
                end

                ST_WRITE_RSP: begin
                    if (mem_rsp_valid && mem_rsp_ready) begin
                        if (finish_after_write) begin
                            model_loaded <= (error == ERR_NONE);
                            load_done <= 1'b1;
                            state <= ST_DONE;
                        end else begin
                            state <= ST_LOAD;
                        end
                    end
                end

                default: state <= ST_DONE;
            endcase
        end
    end

endmodule

`default_nettype wire
