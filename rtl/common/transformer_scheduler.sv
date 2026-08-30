// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Serialized, memory-backed implementation of the pinned one-layer
// MicroGPT inference loop. All model values are fetched as F12 codes from the
// runtime-loaded MGWI image; every activation and KV value is stored in the
// external scratch-memory port as four little-endian 16-bit words.
module transformer_scheduler #(
    parameter logic TRACE_ENABLE = 1'b1
) (
    input  wire         clk,
    input  wire         rst_n,

    input  wire         run_valid,
    output logic        run_ready,

    input  wire         error_start,
    input  wire [7:0]   error_code,
    output wire         error_start_ready,

    output logic        model_req_valid,
    input  wire         model_req_ready,
    output logic [13:0] model_req_addr,
    input  wire         model_rsp_valid,
    output logic        model_rsp_ready,
    input  wire [15:0]  model_rsp_rdata,

    output logic        scratch_req_valid,
    input  wire         scratch_req_ready,
    output logic        scratch_req_write,
    output logic [13:0] scratch_req_addr,
    output logic [15:0] scratch_req_wdata,
    output logic [3:0]  scratch_req_wmask,
    input  wire         scratch_rsp_valid,
    output logic        scratch_rsp_ready,
    input  wire [15:0]  scratch_rsp_rdata,

    output wire         result_valid,
    input  wire         result_ready,
    output wire [7:0]   result_data,
    output wire         result_last,

    output logic        trace_valid,
    input  wire         trace_ready,
    output logic [2:0]  trace_kind,
    output logic [4:0]  trace_sample,
    output logic [2:0]  trace_pos,
    output logic [4:0]  trace_stage,
    output logic [8:0]  trace_index0,
    output logic [4:0]  trace_index1,
    output logic [63:0] trace_value0,
    output logic [63:0] trace_value1,
    output logic [63:0] trace_value2,
    output logic [63:0] trace_value3,
    output logic [3:0]  trace_name_length,

    output logic        busy,
    output logic        done,
    output logic [31:0] cycle_count,
    output logic [63:0] observed_sample_hash,
    output logic [63:0] observed_logits_hash,
    output logic [15:0] observed_steps
);

    localparam logic [63:0] FP_TWO = 64'h0002_0000_0000_0000;
    localparam logic [63:0] FP_EPSILON = 64'd2814749767;
    localparam logic [63:0] FNV_OFFSET = 64'hcbf2_9ce4_8422_2325;

    localparam logic [2:0] MATH_PACKED_MUL = 3'd0;
    localparam logic [2:0] MATH_FP_MUL = 3'd1;
    localparam logic [2:0] MATH_DIV1 = 3'd2;
    localparam logic [2:0] MATH_SAFE_EXP = 3'd3;
    localparam logic [2:0] MATH_INV_SQRT = 3'd4;
    localparam logic [2:0] MATH_DIV32 = 3'd5;

    localparam logic [2:0] TRACE_C = 3'd0;
    localparam logic [2:0] TRACE_T = 3'd1;
    localparam logic [2:0] TRACE_L = 3'd2;
    localparam logic [2:0] TRACE_P = 3'd3;
    localparam logic [2:0] TRACE_S = 3'd4;
    localparam logic [2:0] TRACE_NAME = 3'd5;

    localparam logic [2:0] WD_ZERO = 3'd0;
    localparam logic [2:0] WD_EMBED = 3'd1;
    localparam logic [2:0] WD_MATH = 3'd2;
    localparam logic [2:0] WD_MEMORY = 3'd3;
    localparam logic [2:0] WD_ALU = 3'd4;
    localparam logic [2:0] WD_NAME = 3'd5;
    localparam logic [2:0] WD_NAME_LENGTH = 3'd6;
    localparam logic [2:0] WD_RELU = 3'd7;

    localparam logic [3:0] MC_ATTN_ISQ = 4'd0;
    localparam logic [3:0] MC_RMS_SQUARE = 4'd1;
    localparam logic [3:0] MC_RMS_DIV32 = 4'd2;
    localparam logic [3:0] MC_RMS_ISQ = 4'd3;
    localparam logic [3:0] MC_RMS_SCALE = 4'd4;
    localparam logic [3:0] MC_MV_PACK = 4'd5;
    localparam logic [3:0] MC_ATTN_QK = 4'd6;
    localparam logic [3:0] MC_ATTN_SCALE = 4'd7;
    localparam logic [3:0] MC_ATTN_EXP = 4'd8;
    localparam logic [3:0] MC_DIV_SUM = 4'd9;
    localparam logic [3:0] MC_ATTN_AW = 4'd10;
    localparam logic [3:0] MC_ATTN_AV = 4'd11;
    localparam logic [3:0] MC_LOGIT_SCALE = 4'd12;
    localparam logic [3:0] MC_SOFT_EXP = 4'd13;
    localparam logic [3:0] MC_SOFT_NORM = 4'd14;
    localparam logic [3:0] MC_SAMPLE_THRESHOLD = 4'd15;

    localparam logic [3:0] BUS_ZERO = 4'd0;
    localparam logic [3:0] BUS_MATH = 4'd1;
    localparam logic [3:0] BUS_MEMORY = 4'd2;
    localparam logic [3:0] BUS_ALU = 4'd3;
    localparam logic [3:0] BUS_ALU_LATCH = 4'd4;
    localparam logic [3:0] BUS_EMBED = 4'd5;
    localparam logic [3:0] BUS_MODEL_SIGNED = 4'd6;
    localparam logic [3:0] BUS_NAME = 4'd7;
    localparam logic [3:0] BUS_NAME_LENGTH = 4'd8;
    localparam logic [3:0] BUS_RELU = 4'd9;
    localparam logic [3:0] BUS_RNG_UNIFORM = 4'd10;
    localparam logic [3:0] BUS_RF = 4'd11;
    localparam logic [3:0] BUS_FP_TWO = 4'd12;
    localparam logic [3:0] BUS_ATTN_ARG = 4'd13;
    localparam logic [3:0] BUS_EPSILON = 4'd14;
    localparam logic [3:0] BUS_NAME_APPEND = 4'd15;

    localparam logic [1:0] HASH_MEMORY = 2'd0;
    localparam logic [1:0] HASH_MODEL_BYTE = 2'd1;
    localparam logic [1:0] HASH_LINE_FEED = 2'd2;

    localparam logic [7:0] RF_WORK0 = 8'd0;
    localparam logic [7:0] RF_WORK1 = 8'd1;
    localparam logic [7:0] RF_WORK2 = 8'd2;
    localparam logic [7:0] RF_WORK3 = 8'd3;
    localparam logic [7:0] RF_WORK4 = 8'd4;
    localparam logic [7:0] RF_WORK5 = 8'd5;
    localparam logic [7:0] RF_ATTN_SCALE = 8'd6;
    localparam logic [7:0] RF_EPSILON = 8'd7;
    localparam logic [7:0] RF_ALU_RESULT = 8'd8;
    localparam logic [7:0] RF_NAME = 8'd9;
    localparam logic [7:0] RF_SAMPLE_HASH = 8'd10;
    localparam logic [7:0] RF_LOGITS_HASH = 8'd11;

    localparam logic [4:0] STAGE_X0PRE = 5'd0;
    localparam logic [4:0] STAGE_X0 = 5'd1;
    localparam logic [4:0] STAGE_XN = 5'd2;
    localparam logic [4:0] STAGE_Q = 5'd3;
    localparam logic [4:0] STAGE_K = 5'd4;
    localparam logic [4:0] STAGE_V = 5'd5;
    localparam logic [4:0] STAGE_DOT = 5'd6;
    localparam logic [4:0] STAGE_AL = 5'd7;
    localparam logic [4:0] STAGE_AMX = 5'd8;
    localparam logic [4:0] STAGE_AEXP = 5'd9;
    localparam logic [4:0] STAGE_ASM = 5'd10;
    localparam logic [4:0] STAGE_AINV = 5'd11;
    localparam logic [4:0] STAGE_AW = 5'd12;
    localparam logic [4:0] STAGE_AO = 5'd13;
    localparam logic [4:0] STAGE_XMID = 5'd14;
    localparam logic [4:0] STAGE_XNM = 5'd15;
    localparam logic [4:0] STAGE_H1PRE = 5'd16;
    localparam logic [4:0] STAGE_XOUT = 5'd17;

    // Model word addresses (MGWI byte offsets divided by two).
    localparam logic [13:0] MODEL_WTE = 14'd592;
    localparam logic [13:0] MODEL_WPE = 14'd1456;
    localparam logic [13:0] MODEL_LM = 14'd1712;
    localparam logic [13:0] MODEL_WQ = 14'd2576;
    localparam logic [13:0] MODEL_WK = 14'd3600;
    localparam logic [13:0] MODEL_WV = 14'd4624;
    localparam logic [13:0] MODEL_WO = 14'd5648;
    localparam logic [13:0] MODEL_FC1 = 14'd6672;
    localparam logic [13:0] MODEL_FC2 = 14'd10768;
    localparam logic [13:0] MODEL_UCHARS = 14'd14864;
    localparam logic [13:0] MODEL_RNG = 14'd14968;

    // Scratch addresses are 64-bit slots; word64_memory_port multiplies by 4.
    localparam logic [11:0] MEM_X = 12'd0;
    localparam logic [11:0] MEM_XR = 12'd32;
    localparam logic [11:0] MEM_XN = 12'd64;
    localparam logic [11:0] MEM_Q = 12'd96;
    localparam logic [11:0] MEM_AO = 12'd128;
    localparam logic [11:0] MEM_H1 = 12'd160;
    localparam logic [11:0] MEM_LOGITS = 12'd288;
    localparam logic [11:0] MEM_PROBS = 12'd320;
    localparam logic [11:0] MEM_AL = 12'd352;
    localparam logic [11:0] MEM_KEYS = 12'd384;
    localparam logic [11:0] MEM_VALUES = 12'd640;
    localparam logic [11:0] MEM_NAMES = 12'd896;
    localparam logic [11:0] MEM_NAME_LENGTHS = 12'd928;

    typedef enum logic [7:0] {
        ST_IDLE,
        ST_MEM_REQ,
        ST_MODEL_REQ, ST_MODEL_RSP,
        ST_MATH_A_READ, ST_MATH_A_CAPTURE, ST_MATH_B_READ,
        ST_MATH_REQ, ST_MATH_RSP, ST_ALU_PREP, ST_ALU_REQ, ST_ALU_RSP,
        ST_FNV_REQ, ST_FNV_RSP,
        ST_TRACE_WAIT,
        ST_HASH_BEGIN, ST_HASH_NEXT,

        ST_BOOT_HASH_LOGITS, ST_BOOT_ATTN, ST_BOOT_ATTN_DONE,
        ST_BOOT_C_ATTN_DONE,
        ST_BOOT_C_INV_DONE, ST_BOOT_RNG_INIT, ST_BOOT_RNG_READ,
        ST_BOOT_RNG_WORD, ST_BOOT_C_RNG_DONE,
        ST_SAMPLE_INIT,

        ST_EMBED_WTE, ST_EMBED_WTE_DONE, ST_EMBED_WPE,
        ST_EMBED_WPE_DONE, ST_EMBED_WRITE_DONE,

        ST_AFTER_EMBED, ST_AFTER_X0PRE, ST_AFTER_RMS0, ST_AFTER_X0,
        ST_AFTER_COPY_ATTN, ST_AFTER_RMS_ATTN, ST_AFTER_XN,
        ST_AFTER_WQ, ST_AFTER_WK, ST_AFTER_WV, ST_AFTER_QKV,
        ST_AFTER_ATTN, ST_AFTER_AO, ST_AFTER_WO, ST_AFTER_XMID,
        ST_AFTER_COPY_MLP, ST_AFTER_RMS_MLP, ST_AFTER_XNM,
        ST_AFTER_FC1, ST_AFTER_H1PRE, ST_AFTER_RELU,
        ST_AFTER_FC2, ST_AFTER_XOUT, ST_AFTER_LM,

        ST_RMS_INIT, ST_RMS_READ, ST_RMS_SQUARE,
        ST_RMS_ACCUM, ST_RMS_MEAN_DONE, ST_RMS_ISQ_DONE,
        ST_RMS_SCALE_READ, ST_RMS_SCALE_MUL, ST_RMS_SCALE_WRITE_DONE,

        ST_COPY_INIT, ST_COPY_READ, ST_COPY_WRITE_DONE,
        ST_CLEAR_INIT, ST_CLEAR_WRITE_DONE,
        ST_RELU_INIT, ST_RELU_READ, ST_RELU_WRITE_DONE,

        ST_MV_INIT, ST_MV_INPUT_READ, ST_MV_MODEL_READ,
        ST_MV_PRODUCT_DONE, ST_MV_ACCUM, ST_MV_RESIDUAL_READ,
        ST_MV_RESIDUAL_ADD, ST_MV_WRITE_DONE,

        ST_TV_INIT, ST_TV_READ, ST_TV_EMIT_DONE,
        ST_QKV_INIT, ST_QKV_Q_READ, ST_QKV_Q_EMIT_DONE,
        ST_QKV_K_READ, ST_QKV_K_EMIT_DONE, ST_QKV_V_READ,
        ST_QKV_V_EMIT_DONE,

        ST_ATTN_HEAD_INIT, ST_ATTN_DOT_INIT, ST_ATTN_DOT_Q_READ,
        ST_ATTN_DOT_Q_DONE, ST_ATTN_DOT_K_READ,
        ST_ATTN_DOT_K_DONE, ST_ATTN_DOT_MUL_DONE,
        ST_ATTN_DOT_ACCUM, ST_ATTN_DOT_TRACE_DONE,
        ST_ATTN_AL_MUL_DONE, ST_ATTN_AL_WRITE_DONE,
        ST_ATTN_AL_TRACE_DONE, ST_ATTN_MAX_INIT,
        ST_ATTN_MAX_FIRST_DONE, ST_ATTN_MAX_READ,
        ST_ATTN_MAX_READ_DONE, ST_ATTN_AMX_TRACE_DONE,
        ST_ATTN_EXP_INIT, ST_ATTN_EXP_READ,
        ST_ATTN_EXP_READ_DONE, ST_ATTN_EXP_SUB,
        ST_ATTN_EXP_MATH_DONE, ST_ATTN_EXP_ACCUM,
        ST_ATTN_EXP_WRITE_DONE, ST_ATTN_AEXP_TRACE_DONE,
        ST_ATTN_ASM_CAPTURE, ST_ATTN_ASM_TRACE_DONE, ST_ATTN_DIV_DONE,
        ST_ATTN_AINV_TRACE_DONE, ST_ATTN_AW_INIT,
        ST_ATTN_AW_READ, ST_ATTN_AW_READ_DONE,
        ST_ATTN_AW_MUL_DONE, ST_ATTN_AW_WRITE_DONE,
        ST_ATTN_AW_TRACE_DONE, ST_ATTN_AO_J_INIT,
        ST_ATTN_AO_S_INIT, ST_ATTN_AO_AL_READ,
        ST_ATTN_AO_AL_DONE, ST_ATTN_AO_V_READ,
        ST_ATTN_AO_V_DONE, ST_ATTN_AO_MUL_DONE,
        ST_ATTN_AO_ACCUM, ST_ATTN_AO_WRITE_DONE,

        ST_LOGIT_INIT, ST_LOGIT_READ, ST_LOGIT_L_DONE,
        ST_LOGIT_HASH_DONE, ST_LOGIT_SCALE_DONE,
        ST_LOGIT_WRITE_DONE,

        ST_SOFTMAX_MAX_INIT, ST_SOFTMAX_MAX_FIRST_DONE,
        ST_SOFTMAX_MAX_READ, ST_SOFTMAX_MAX_READ_DONE,
        ST_SOFTMAX_EXP_INIT, ST_SOFTMAX_EXP_READ,
        ST_SOFTMAX_EXP_READ_DONE, ST_SOFTMAX_EXP_SUB,
        ST_SOFTMAX_EXP_DONE, ST_SOFTMAX_EXP_ACCUM,
        ST_SOFTMAX_EXP_WRITE_DONE, ST_SOFTMAX_DIV_DONE,
        ST_SOFTMAX_NORM_INIT, ST_SOFTMAX_NORM_READ,
        ST_SOFTMAX_NORM_READ_DONE, ST_SOFTMAX_NORM_MUL_DONE,
        ST_SOFTMAX_NORM_WRITE_DONE, ST_AFTER_PROBS,

        ST_SAMPLE_TOTAL_INIT, ST_SAMPLE_TOTAL_READ,
        ST_SAMPLE_TOTAL_ACCUM, ST_SAMPLE_TOTAL_DONE,
        ST_SAMPLE_RNG_X1, ST_SAMPLE_RNG_X2, ST_SAMPLE_RNG_X3,
        ST_SAMPLE_THRESHOLD_DONE, ST_SAMPLE_CUM_INIT,
        ST_SAMPLE_CUM_READ, ST_SAMPLE_CUM_ACCUM,
        ST_SAMPLE_TOTAL_TRACE_CAPTURE, ST_SAMPLE_UNIFORM_TRACE_CAPTURE,
        ST_SAMPLE_S_TRACE_DONE, ST_SAMPLE_CHOICE,
        ST_SAMPLE_CHAR_DONE, ST_SAMPLE_CHAR_STORE,
        ST_SAMPLE_CHAR_HASH_DONE,
        ST_SAMPLE_END, ST_SAMPLE_LF_HASH_DONE,
        ST_SAMPLE_NAME_WRITE_DONE, ST_SAMPLE_LENGTH_WRITE_DONE,
        ST_SAMPLE_CLEAR_DONE, ST_SAMPLE_NAME_TRACE_DONE,

        ST_FORMAT_HASH_SAMPLE_READ, ST_FORMAT_HASH_SAMPLE_CAPTURE,
        ST_FORMAT_HASH_LOGITS_CAPTURE, ST_FORMAT_START,
        ST_FORMAT_SERVE, ST_FORMAT_NAME_WORD,
        ST_FORMAT_NAME_LENGTH, ST_FORMAT_NAME_RSP
    } state_t;

    state_t state;
    state_t resume_state;
    state_t operation_return_state;
    state_t hash_return_state;
    state_t alu_return_state;

    logic mem_hold_write;
    logic [11:0] mem_hold_slot;
    logic [63:0] mem_hold_wdata;
    logic [2:0] mem_write_source;
    logic [63:0] mem_read_value;
    logic mem64_req_valid;
    logic mem64_req_ready;
    logic mem64_rsp_valid;
    logic mem64_rsp_ready;
    logic [15:0] mem64_rsp_limb;
    logic [1:0] mem64_rsp_limb_index;
    logic mem64_rsp_last;

    logic [13:0] model_hold_addr;
    logic [15:0] model_read_value;

    logic [3:0] math_command;
    logic [2:0] math_request_op;
    logic [63:0] math_request_a;
    logic [63:0] math_request_b;
    logic math_req_valid;
    logic math_req_ready;
    logic math_rsp_valid;
    logic math_rsp_ready;
    logic [63:0] math_rsp_result;
    logic [63:0] math_operand_latch;

    logic rf_read_enable;
    logic [7:0] rf_read_address;
    logic [63:0] rf_read_data;
    logic rf_write_enable;
    logic [7:0] rf_write_address;
    logic [3:0] rf_write_mask;
    logic [63:0] rf_write_data;
    logic math_a_uses_rf;
    logic [7:0] math_a_rf_address;
    logic math_b_uses_rf;
    logic [7:0] math_b_rf_address;
    logic [3:0] shared_bus_select;
    logic [63:0] shared_wide_bus;

    logic fnv_req_valid;
    logic fnv_req_ready;
    logic fnv_rsp_valid;
    logic fnv_rsp_ready;
    logic [15:0] fnv_rsp_limb;
    logic [1:0] fnv_rsp_limb_index;
    logic fnv_rsp_last;
    logic hash_target_sample;
    logic [1:0] hash_source;
    logic [3:0] hash_byte_index;
    logic [3:0] hash_last_byte;

    logic [63:0] rng_state;
    logic format_gate_pass;
    logic [15:0] step_count;

    logic [4:0] sample_number;
    logic [2:0] position;
    logic [4:0] token_id;
    logic [4:0] selected_token;
    logic [15:0] embedding_code;
    logic [5:0] vector_index;

    logic [3:0] name_length;

    logic [11:0] rms_input_base;
    logic [11:0] rms_output_base;
    logic [5:0] rms_index;

    logic [11:0] copy_source_base;
    logic [11:0] copy_dest_base;
    logic [7:0] copy_index;
    logic [7:0] copy_last;

    logic [11:0] clear_base;
    logic [11:0] clear_index;
    logic [11:0] clear_last;

    logic [11:0] relu_base;
    logic [7:0] relu_index;
    logic [7:0] relu_last;

    logic [11:0] mv_input_base;
    logic [11:0] mv_output_base;
    logic [11:0] mv_residual_base;
    logic [13:0] mv_row_model_addr;
    logic mv_nin_128;
    logic mv_use_residual;
    logic [7:0] mv_row;
    logic [7:0] mv_col;
    logic [7:0] mv_last_row;


    logic [11:0] tv_base;
    logic [7:0] tv_index;
    logic [7:0] tv_last;
    logic [2:0] tv_kind;
    logic [4:0] tv_stage;

    logic [1:0] attn_head;
    logic [2:0] attn_source;
    logic [2:0] attn_j;
    logic [4:0] logit_index;
    logic [4:0] sample_scan_index;

    logic [1:0] rng_limb;

    logic formatter_start;
    logic formatter_start_ready;
    logic formatter_name_req_valid;
    logic formatter_name_req_ready;
    logic [4:0] formatter_name_req_index;
    logic formatter_name_rsp_valid;
    logic formatter_name_rsp_ready;
    logic [3:0] formatter_name_length;
    logic formatter_busy;
    logic formatter_done;

    logic alu_req_valid;
    logic alu_req_ready;
    logic [63:0] alu_req_a;
    logic [63:0] alu_req_b;
    logic alu_req_subtract;
    logic alu_req_compare;
    logic [63:0] alu_req_compare_value;
    logic alu_rsp_valid;
    logic alu_rsp_ready;
    logic [15:0] alu_rsp_limb;
    logic [1:0] alu_rsp_limb_index;
    logic alu_rsp_last;
    logic alu_rsp_greater;
    logic alu_result_pending;
    wire alu_compare_latch = alu_rsp_greater;
    logic [63:0] rng_shift_operand;
    logic [63:0] rng_xor_result;
    logic [16:0] embedding_sum;
    logic [63:0] embedding_value;

    wire [11:0] position_key_base = MEM_KEYS + {4'd0, position, 5'd0};
    wire [11:0] position_value_base = MEM_VALUES + {4'd0, position, 5'd0};
    wire [7:0] attn_vector_offset = {3'd0, attn_head, attn_j};
    wire [7:0] attn_cache_offset = {attn_source, 5'd0} +
                                   {3'd0, attn_head, attn_j};
    wire [13:0] mv_model_addr = mv_row_model_addr + {6'd0, mv_col};
    wire [63:0] signed_model_code = {{48{model_read_value[15]}},
                                      model_read_value};
    logic [7:0] hash_byte;
    word64_memory_port scratch_words (
        .clk(clk), .rst_n(rst_n),
        .req_valid(mem64_req_valid), .req_ready(mem64_req_ready),
        .req_write(mem_hold_write), .req_slot(mem_hold_slot),
        .req_wdata(mem_hold_wdata), .rsp_valid(mem64_rsp_valid),
        .rsp_ready(mem64_rsp_ready), .rsp_limb(mem64_rsp_limb),
        .rsp_limb_index(mem64_rsp_limb_index),
        .rsp_last(mem64_rsp_last),
        .mem_req_valid(scratch_req_valid),
        .mem_req_ready(scratch_req_ready),
        .mem_req_write(scratch_req_write),
        .mem_req_addr(scratch_req_addr),
        .mem_req_wdata(scratch_req_wdata),
        .mem_req_wmask(scratch_req_wmask),
        .mem_rsp_valid(scratch_rsp_valid),
        .mem_rsp_ready(scratch_rsp_ready),
        .mem_rsp_rdata(scratch_rsp_rdata)
    );

    wide_register_file working_state (
        .clk(clk),
        .read_enable(rf_read_enable),
        .read_address(rf_read_address),
        .read_data(rf_read_data),
        .write_enable(rf_write_enable),
        .write_address(rf_write_address),
        .write_mask(rf_write_mask),
        .write_data(rf_write_data)
    );

    fixed_math_engine math (
        .clk(clk), .rst_n(rst_n),
        .req_valid(math_req_valid), .req_ready(math_req_ready),
        .req_op(math_request_op), .req_a(math_request_a),
        .req_b(math_request_b),
        .rsp_valid(math_rsp_valid), .rsp_ready(math_rsp_ready),
        .rsp_result(math_rsp_result)
    );

    fnv1a_byte fnv (
        .clk(clk), .rst_n(rst_n),
        .req_valid(fnv_req_valid), .req_ready(fnv_req_ready),
        .req_hash(rf_read_data),
        .req_byte(hash_byte),
        .rsp_valid(fnv_rsp_valid), .rsp_ready(fnv_rsp_ready),
        .rsp_limb(fnv_rsp_limb),
        .rsp_limb_index(fnv_rsp_limb_index),
        .rsp_last(fnv_rsp_last)
    );

    inference_formatter formatter (
        .clk(clk), .rst_n(rst_n),
        .start(formatter_start), .start_ready(formatter_start_ready),
        .error_start(error_start),
        .error_start_ready(error_start_ready),
        .error_code(error_code),
        .sample_hash(rng_state), .logits_hash(math_operand_latch),
        .steps(step_count), .gate_pass(format_gate_pass),
        .name_req_valid(formatter_name_req_valid),
        .name_req_ready(formatter_name_req_ready),
        .name_req_index(formatter_name_req_index),
        .name_rsp_valid(formatter_name_rsp_valid),
        .name_rsp_ready(formatter_name_rsp_ready),
        .name_rsp_word(mem_read_value),
        .name_rsp_length(formatter_name_length),
        .result_valid(result_valid), .result_ready(result_ready),
        .result_data(result_data), .result_last(result_last),
        .busy(formatter_busy), .done(formatter_done)
    );

    wide_alu_serial wide_alu (
        .clk(clk), .rst_n(rst_n),
        .req_valid(alu_req_valid), .req_ready(alu_req_ready),
        .req_a(alu_req_a), .req_b(alu_req_b),
        .req_subtract(alu_req_subtract),
        .req_compare(alu_req_compare),
        .req_compare_value(alu_req_compare_value),
        .rsp_valid(alu_rsp_valid), .rsp_ready(alu_rsp_ready),
        .rsp_limb(alu_rsp_limb),
        .rsp_limb_index(alu_rsp_limb_index),
        .rsp_last(alu_rsp_last), .rsp_greater(alu_rsp_greater)
    );

    always_comb begin
        case (hash_source)
            HASH_MODEL_BYTE: hash_byte = model_read_value[7:0];
            HASH_LINE_FEED: hash_byte = 8'h0a;
            default: begin
                case (hash_byte_index[2:0])
                    3'd0: hash_byte = mem_read_value[7:0];
                    3'd1: hash_byte = mem_read_value[15:8];
                    3'd2: hash_byte = mem_read_value[23:16];
                    3'd3: hash_byte = mem_read_value[31:24];
                    3'd4: hash_byte = mem_read_value[39:32];
                    3'd5: hash_byte = mem_read_value[47:40];
                    3'd6: hash_byte = mem_read_value[55:48];
                    default: hash_byte = mem_read_value[63:56];
                endcase
            end
        endcase
    end

    always_comb begin
        run_ready = (state == ST_IDLE) && !formatter_busy;
        busy = (state != ST_IDLE) || formatter_busy;

        mem64_req_valid = (state == ST_MEM_REQ);
        mem64_rsp_ready = (state == ST_MEM_REQ);
        model_req_valid = (state == ST_MODEL_REQ);
        model_req_addr = model_hold_addr;
        model_rsp_ready = (state == ST_MODEL_RSP);
        math_req_valid = (state == ST_MATH_REQ);
        math_rsp_ready = (state == ST_MATH_RSP);
        alu_req_valid = (state == ST_ALU_REQ);
        alu_rsp_ready = (state == ST_ALU_RSP);
        fnv_req_valid = (state == ST_FNV_REQ);
        fnv_rsp_ready = (state == ST_FNV_RSP);
        trace_valid = TRACE_ENABLE && (state == ST_TRACE_WAIT);

        formatter_start = (state == ST_FORMAT_START);
        formatter_name_req_ready = (state == ST_FORMAT_SERVE);
        formatter_name_rsp_valid = (state == ST_FORMAT_NAME_RSP);

        math_request_op = MATH_FP_MUL;
        math_request_a = math_operand_latch;
        math_a_uses_rf = 1'b0;
        math_a_rf_address = RF_WORK0;
        math_b_uses_rf = 1'b0;
        math_b_rf_address = RF_WORK0;
        case (math_command)
            MC_ATTN_ISQ: begin
                math_request_op = MATH_INV_SQRT;
            end
            MC_RMS_SQUARE: begin end
            MC_RMS_DIV32: begin
                math_request_op = MATH_DIV32;
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK0;
            end
            MC_RMS_ISQ: begin
                math_request_op = MATH_INV_SQRT;
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK1;
            end
            MC_RMS_SCALE: begin
                math_b_uses_rf = 1'b1;
                math_b_rf_address = RF_WORK2;
            end
            MC_MV_PACK: begin
                math_request_op = MATH_PACKED_MUL;
            end
            MC_ATTN_QK, MC_ATTN_AV: begin
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK1;
            end
            MC_ATTN_SCALE: begin
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK1;
                math_b_uses_rf = 1'b1;
                math_b_rf_address = RF_ATTN_SCALE;
            end
            MC_ATTN_EXP, MC_SOFT_EXP: begin
                math_request_op = MATH_SAFE_EXP;
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK1;
            end
            MC_DIV_SUM: begin
                math_request_op = MATH_DIV1;
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK3;
            end
            MC_ATTN_AW, MC_SOFT_NORM: begin
                math_b_uses_rf = 1'b1;
                math_b_rf_address = RF_WORK4;
            end
            MC_LOGIT_SCALE: begin
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK1;
            end
            default: begin
                math_a_uses_rf = 1'b1;
                math_a_rf_address = RF_WORK3;
                math_b_uses_rf = 1'b1;
                math_b_rf_address = RF_WORK2;
            end
        endcase
        alu_req_a = math_rsp_result;
        alu_req_b = rf_read_data;
        alu_req_subtract = 1'b0;
        alu_req_compare = 1'b0;
        alu_req_compare_value = 64'd0;
        case (alu_return_state)
            ST_ATTN_EXP_SUB, ST_SOFTMAX_EXP_SUB: begin
                alu_req_a = mem_read_value;
                alu_req_subtract = 1'b1;
            end
            ST_MV_RESIDUAL_ADD,
            ST_SAMPLE_TOTAL_ACCUM: alu_req_a = mem_read_value;
            ST_ATTN_MAX_READ_DONE, ST_SOFTMAX_MAX_READ_DONE: begin
                alu_req_a = mem_read_value;
                alu_req_b = 64'd0;
                alu_req_compare = 1'b1;
                alu_req_compare_value = rf_read_data;
            end
            ST_SAMPLE_CUM_ACCUM: begin
                alu_req_a = mem_read_value;
                alu_req_compare = 1'b1;
                alu_req_compare_value = math_rsp_result;
            end
            default: begin end
        endcase

        if (state == ST_SAMPLE_RNG_X1)
            rng_shift_operand = rng_state << 13;
        else if (state == ST_SAMPLE_RNG_X2)
            rng_shift_operand = rng_state >> 7;
        else
            rng_shift_operand = rng_state << 17;
        rng_xor_result = rng_state ^ rng_shift_operand;

        rf_read_enable = 1'b0;
        rf_read_address = RF_WORK0;
        if (state == ST_MATH_A_READ) begin
            rf_read_enable = math_a_uses_rf;
            rf_read_address = math_a_rf_address;
        end else if (state == ST_MATH_B_READ) begin
            rf_read_enable = math_b_uses_rf;
            rf_read_address = math_b_rf_address;
        end else if (state == ST_ALU_PREP) begin
            rf_read_enable = 1'b1;
            if (alu_result_pending) begin
                // Max-reduction ALU requests use the datapath only for the
                // signed comparison. Preserve the previous maximum for the
                // no-update branch; every arithmetic request consumes the
                // newly streamed result instead.
                case (alu_return_state)
                    ST_ATTN_MAX_READ_DONE, ST_SOFTMAX_MAX_READ_DONE:
                        rf_read_address = RF_WORK2;
                    default: rf_read_address = RF_ALU_RESULT;
                endcase
            end else begin
                case (alu_return_state)
                    ST_RMS_ACCUM, ST_MV_ACCUM, ST_MV_RESIDUAL_ADD,
                    ST_ATTN_DOT_ACCUM, ST_ATTN_AO_ACCUM:
                        rf_read_address = RF_WORK0;
                    ST_RMS_MEAN_DONE:
                        rf_read_address = RF_EPSILON;
                    ST_ATTN_EXP_SUB, ST_SOFTMAX_EXP_SUB:
                        rf_read_address = RF_WORK2;
                    ST_ATTN_EXP_ACCUM, ST_SOFTMAX_EXP_ACCUM:
                        rf_read_address = RF_WORK3;
                    ST_ATTN_MAX_READ_DONE, ST_SOFTMAX_MAX_READ_DONE,
                    ST_SAMPLE_TOTAL_TRACE_CAPTURE:
                        rf_read_address = RF_WORK2;
                    ST_ATTN_ASM_CAPTURE, ST_SAMPLE_UNIFORM_TRACE_CAPTURE:
                        rf_read_address = RF_WORK3;
                    ST_SAMPLE_TOTAL_ACCUM: rf_read_address = RF_WORK2;
                    ST_SAMPLE_CUM_ACCUM: rf_read_address = RF_WORK5;
                    default: rf_read_address = RF_WORK0;
                endcase
            end
        end else if ((state == ST_SAMPLE_CHAR_DONE) ||
                     (state == ST_SAMPLE_LF_HASH_DONE)) begin
            rf_read_enable = 1'b1;
            rf_read_address = RF_NAME;
        end else if (state == ST_HASH_BEGIN) begin
            rf_read_enable = 1'b1;
            rf_read_address = hash_target_sample
                ? RF_SAMPLE_HASH : RF_LOGITS_HASH;
        end else if (state == ST_FORMAT_HASH_SAMPLE_READ) begin
            rf_read_enable = 1'b1;
            rf_read_address = RF_SAMPLE_HASH;
        end else if (state == ST_FORMAT_HASH_SAMPLE_CAPTURE) begin
            rf_read_enable = 1'b1;
            rf_read_address = RF_LOGITS_HASH;
        end

        rf_write_enable = 1'b0;
        rf_write_address = RF_WORK0;
        rf_write_mask = 4'b1111;
        if ((state == ST_IDLE) && run_valid && run_ready) begin
            rf_write_enable = 1'b1;
            rf_write_address = RF_SAMPLE_HASH;
        end else if (state == ST_BOOT_HASH_LOGITS) begin
            rf_write_enable = 1'b1;
            rf_write_address = RF_LOGITS_HASH;
        end else if ((state == ST_FNV_RSP) &&
                     fnv_rsp_valid && fnv_rsp_ready) begin
            rf_write_enable = 1'b1;
            rf_write_address = hash_target_sample
                ? RF_SAMPLE_HASH : RF_LOGITS_HASH;
            rf_write_mask = 4'b0001 << fnv_rsp_limb_index;
        end else if ((state == ST_ALU_RSP) &&
                     alu_rsp_valid && alu_rsp_ready) begin
            rf_write_enable = 1'b1;
            rf_write_address = RF_ALU_RESULT;
            rf_write_mask = 4'b0001 << alu_rsp_limb_index;
            rf_write_data = {4{alu_rsp_limb}};
        end else case (state)
            ST_BOOT_ATTN_DONE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_ATTN_SCALE;
            end
            ST_BOOT_C_ATTN_DONE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_EPSILON;
            end
            ST_RMS_INIT, ST_MV_INIT, ST_ATTN_DOT_INIT,
            ST_ATTN_AO_S_INIT: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK0;
            end
            ST_RMS_ACCUM, ST_MV_ACCUM, ST_MV_RESIDUAL_ADD,
            ST_ATTN_AO_ACCUM: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK0;
            end
            ST_MV_WRITE_DONE: if (mv_row != mv_last_row) begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK0;
            end
            ST_ATTN_DOT_ACCUM: begin
                rf_write_enable = 1'b1;
                rf_write_address = (attn_j == 3'd7) ? RF_WORK1 : RF_WORK0;
            end
            ST_RMS_MEAN_DONE, ST_ATTN_EXP_SUB,
            ST_SOFTMAX_EXP_SUB: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK1;
            end
            ST_ATTN_DOT_Q_DONE, ST_ATTN_AO_AL_DONE,
            ST_LOGIT_L_DONE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK1;
            end
            ST_ATTN_AL_MUL_DONE, ST_ATTN_EXP_MATH_DONE,
            ST_ATTN_AW_MUL_DONE, ST_SOFTMAX_EXP_DONE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK1;
            end
            ST_RMS_ISQ_DONE, ST_ATTN_MAX_FIRST_DONE,
            ST_SOFTMAX_MAX_FIRST_DONE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK2;
            end
            ST_ATTN_MAX_READ_DONE, ST_SOFTMAX_MAX_READ_DONE:
                if (alu_compare_latch) begin
                    rf_write_enable = 1'b1;
                    rf_write_address = RF_WORK2;
                end
            ST_SAMPLE_TOTAL_INIT: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK2;
            end
            ST_SAMPLE_TOTAL_ACCUM: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK2;
            end
            ST_ATTN_EXP_INIT, ST_SOFTMAX_EXP_INIT: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK3;
            end
            ST_ATTN_EXP_ACCUM, ST_SOFTMAX_EXP_ACCUM: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK3;
            end
            ST_SAMPLE_RNG_X3: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK3;
            end
            ST_ATTN_DIV_DONE, ST_SOFTMAX_DIV_DONE,
            ST_SAMPLE_THRESHOLD_DONE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK4;
            end
            ST_SAMPLE_CUM_INIT: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK5;
            end
            ST_SAMPLE_CUM_ACCUM: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_WORK5;
            end
            ST_SAMPLE_INIT, ST_SAMPLE_CHAR_STORE: begin
                rf_write_enable = 1'b1;
                rf_write_address = RF_NAME;
            end
            default: begin end
        endcase

        embedding_sum = {embedding_code[15], embedding_code} +
                        {model_read_value[15], model_read_value};
        embedding_value = {{11{embedding_sum[16]}}, embedding_sum, 36'd0};

        // One physical source mux feeds every mutually-exclusive wide sink:
        // math operand collection, the EBR write port, and scratch writes.
        shared_bus_select = BUS_ZERO;
        case (state)
            ST_MATH_A_CAPTURE: begin
                if (math_a_uses_rf)
                    shared_bus_select = BUS_RF;
                else if (math_command == MC_ATTN_ISQ)
                    shared_bus_select = BUS_ATTN_ARG;
                else
                    shared_bus_select = BUS_MEMORY;
            end
            ST_MATH_REQ: begin
                if (math_b_uses_rf)
                    shared_bus_select = BUS_RF;
                else begin
                    case (math_command)
                        MC_RMS_SQUARE, MC_ATTN_QK, MC_ATTN_AV:
                            shared_bus_select = BUS_MEMORY;
                        MC_MV_PACK:
                            shared_bus_select = BUS_MODEL_SIGNED;
                        MC_LOGIT_SCALE:
                            shared_bus_select = BUS_FP_TWO;
                        default: shared_bus_select = BUS_ZERO;
                    endcase
                end
            end
            ST_MEM_REQ: begin
                case (mem_write_source)
                    WD_EMBED: shared_bus_select = BUS_EMBED;
                    WD_MATH: shared_bus_select = BUS_MATH;
                    WD_MEMORY: shared_bus_select = BUS_MEMORY;
                    WD_ALU: shared_bus_select = BUS_ALU_LATCH;
                    WD_NAME: shared_bus_select = BUS_NAME;
                    WD_NAME_LENGTH: shared_bus_select = BUS_NAME_LENGTH;
                    WD_RELU: shared_bus_select = BUS_RELU;
                    default: shared_bus_select = BUS_ZERO;
                endcase
            end
            ST_BOOT_ATTN_DONE, ST_ATTN_AL_MUL_DONE,
            ST_ATTN_EXP_MATH_DONE, ST_ATTN_AW_MUL_DONE,
            ST_SOFTMAX_EXP_DONE, ST_RMS_ISQ_DONE,
            ST_ATTN_DIV_DONE, ST_SOFTMAX_DIV_DONE,
            ST_SAMPLE_THRESHOLD_DONE:
                shared_bus_select = BUS_MATH;
            ST_RMS_ACCUM, ST_MV_ACCUM, ST_MV_RESIDUAL_ADD,
            ST_ATTN_AO_ACCUM, ST_ATTN_DOT_ACCUM,
            ST_RMS_MEAN_DONE, ST_ATTN_EXP_SUB,
            ST_SOFTMAX_EXP_SUB, ST_SAMPLE_TOTAL_ACCUM,
            ST_ATTN_EXP_ACCUM, ST_SOFTMAX_EXP_ACCUM,
            ST_SAMPLE_CUM_ACCUM:
                shared_bus_select = BUS_ALU;
            ST_ATTN_DOT_Q_DONE, ST_ATTN_AO_AL_DONE,
            ST_LOGIT_L_DONE, ST_ATTN_MAX_FIRST_DONE,
            ST_SOFTMAX_MAX_FIRST_DONE, ST_ATTN_MAX_READ_DONE,
            ST_SOFTMAX_MAX_READ_DONE:
                shared_bus_select = BUS_MEMORY;
            ST_SAMPLE_RNG_X3:
                shared_bus_select = BUS_RNG_UNIFORM;
            ST_SAMPLE_CHAR_STORE:
                shared_bus_select = BUS_NAME_APPEND;
            ST_BOOT_C_ATTN_DONE:
                shared_bus_select = BUS_EPSILON;
            default: shared_bus_select = BUS_ZERO;
        endcase

        case (shared_bus_select)
            BUS_MATH: shared_wide_bus = math_rsp_result;
            BUS_MEMORY: shared_wide_bus = mem_read_value;
            BUS_ALU, BUS_ALU_LATCH: shared_wide_bus = rf_read_data;
            BUS_EMBED: shared_wide_bus = embedding_value;
            BUS_MODEL_SIGNED: shared_wide_bus = signed_model_code;
            BUS_NAME: shared_wide_bus = rf_read_data;
            BUS_NAME_LENGTH: shared_wide_bus = {60'd0, name_length};
            BUS_RELU: shared_wide_bus = mem_read_value[63]
                ? 64'd0 : mem_read_value;
            BUS_RNG_UNIFORM:
                shared_wide_bus = {16'd0, rng_xor_result[63:16]};
            BUS_RF: shared_wide_bus = rf_read_data;
            BUS_FP_TWO: shared_wide_bus = FP_TWO;
            BUS_ATTN_ARG: shared_wide_bus = 64'h0008_0000_0000_0000;
            BUS_EPSILON: shared_wide_bus = FP_EPSILON;
            BUS_NAME_APPEND:
                shared_wide_bus = {rf_read_data[55:0],
                                   model_read_value[7:0]};
            default: shared_wide_bus = 64'd0;
        endcase
        if (((state == ST_IDLE) && run_valid && run_ready) ||
            (state == ST_BOOT_HASH_LOGITS))
            rf_write_data = FNV_OFFSET;
        else if ((state == ST_FNV_RSP) &&
                 fnv_rsp_valid && fnv_rsp_ready)
            rf_write_data = {4{fnv_rsp_limb}};
        else if ((state == ST_ALU_RSP) && alu_rsp_valid && alu_rsp_ready)
            rf_write_data = {4{alu_rsp_limb}};
        else
            rf_write_data = shared_wide_bus;
        mem_hold_wdata = shared_wide_bus;
        math_request_b = shared_wide_bus;

        observed_sample_hash = rng_state;
        observed_logits_hash = math_operand_latch;
        observed_steps = step_count;
    end

    // A scratch read overwrites all four limbs before any consumer can run.
    // Keeping this datapath latch out of the reset tree lets iCE40 pack its
    // flip-flops with the surrounding read logic instead of spending LCs on
    // an architecturally unobservable reset value.
    always_ff @(posedge clk) begin
        if (mem64_rsp_valid && mem64_rsp_ready) begin
            case (mem64_rsp_limb_index)
                2'd0: mem_read_value[15:0] <= mem64_rsp_limb;
                2'd1: mem_read_value[31:16] <= mem64_rsp_limb;
                2'd2: mem_read_value[47:32] <= mem64_rsp_limb;
                default: mem_read_value[63:48] <= mem64_rsp_limb;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            resume_state <= ST_IDLE;
            operation_return_state <= ST_IDLE;
            hash_return_state <= ST_IDLE;
            alu_return_state <= ST_IDLE;
            alu_result_pending <= 1'b0;
            mem_hold_write <= 1'b0;
            mem_hold_slot <= 12'd0;
            mem_write_source <= WD_ZERO;
            model_hold_addr <= 14'd0;
            model_read_value <= 16'd0;
            math_command <= MC_ATTN_ISQ;
            math_operand_latch <= 64'd0;
            hash_target_sample <= 1'b0;
            hash_source <= HASH_MEMORY;
            hash_byte_index <= 4'd0;
            hash_last_byte <= 4'd0;
            rng_state <= 64'd0;
            format_gate_pass <= 1'b0;
            step_count <= 16'd0;
            sample_number <= 5'd0;
            position <= 3'd0;
            token_id <= 5'd26;
            selected_token <= 5'd0;
            embedding_code <= 16'd0;
            vector_index <= 6'd0;
            name_length <= 4'd0;
            rms_input_base <= 12'd0;
            rms_output_base <= 12'd0;
            rms_index <= 6'd0;
            copy_source_base <= 12'd0;
            copy_dest_base <= 12'd0;
            copy_index <= 8'd0;
            copy_last <= 8'd0;
            clear_base <= 12'd0;
            clear_index <= 12'd0;
            clear_last <= 12'd0;
            relu_base <= 12'd0;
            relu_index <= 8'd0;
            relu_last <= 8'd0;
            mv_input_base <= 12'd0;
            mv_output_base <= 12'd0;
            mv_residual_base <= 12'd0;
            mv_row_model_addr <= 14'd0;
            mv_nin_128 <= 1'b0;
            mv_use_residual <= 1'b0;
            mv_row <= 8'd0;
            mv_col <= 8'd0;
            mv_last_row <= 8'd0;
            tv_base <= 12'd0;
            tv_index <= 8'd0;
            tv_last <= 8'd0;
            tv_kind <= TRACE_T;
            tv_stage <= 5'd0;
            attn_head <= 2'd0;
            attn_source <= 3'd0;
            attn_j <= 3'd0;
            logit_index <= 5'd0;
            sample_scan_index <= 5'd0;
            rng_limb <= 2'd0;
            formatter_name_length <= 4'd0;
            trace_kind <= TRACE_C;
            trace_sample <= 5'd0;
            trace_pos <= 3'd0;
            trace_stage <= 5'd0;
            trace_index0 <= 9'd0;
            trace_index1 <= 5'd0;
            trace_value0 <= 64'd0;
            trace_value1 <= 64'd0;
            trace_value2 <= 64'd0;
            trace_value3 <= 64'd0;
            trace_name_length <= 4'd0;
            done <= 1'b0;
            cycle_count <= 32'd0;
        end else begin
            done <= formatter_done;
            if (state == ST_IDLE)
                cycle_count <= 32'd0;
            else
                cycle_count <= cycle_count + 32'd1;

            case (state)
                ST_IDLE: begin
                    if (run_valid && run_ready) begin
                        format_gate_pass <= 1'b0;
                        step_count <= 16'd0;
                        sample_number <= 5'd0;
                        cycle_count <= 32'd0;
                        state <= ST_BOOT_HASH_LOGITS;
                    end
                end

                ST_BOOT_HASH_LOGITS: state <= ST_BOOT_ATTN;

                // Generic acknowledged 64-bit scratch transaction.
                ST_MEM_REQ: begin
                    if (mem64_req_valid && mem64_req_ready && mem64_rsp_last)
                        state <= resume_state;
                end
                // Generic model-word read.
                ST_MODEL_REQ: if (model_req_valid && model_req_ready)
                    state <= ST_MODEL_RSP;
                ST_MODEL_RSP: if (model_rsp_valid && model_rsp_ready) begin
                    model_read_value <= model_rsp_rdata;
                    state <= resume_state;
                end

                // Generic fixed-math request. RF operands are collected over
                // registered EBR reads before presenting the stable request.
                ST_MATH_A_READ: state <= ST_MATH_A_CAPTURE;
                ST_MATH_A_CAPTURE: begin
                    if (math_a_uses_rf && (math_command == MC_DIV_SUM) &&
                        (shared_wide_bus == 64'd0))
                        math_operand_latch <= 64'd1;
                    else
                        math_operand_latch <= shared_wide_bus;
                    state <= ST_MATH_B_READ;
                end
                ST_MATH_B_READ: state <= ST_MATH_REQ;
                ST_MATH_REQ: if (math_req_valid && math_req_ready)
                    state <= ST_MATH_RSP;
                ST_MATH_RSP: if (math_rsp_valid && math_rsp_ready)
                    state <= resume_state;

                ST_ALU_PREP: begin
                    if (alu_result_pending) begin
                        alu_result_pending <= 1'b0;
                        state <= alu_return_state;
                    end else begin
                        case (alu_return_state)
                            ST_ATTN_ASM_CAPTURE,
                            ST_SAMPLE_TOTAL_TRACE_CAPTURE,
                            ST_SAMPLE_UNIFORM_TRACE_CAPTURE:
                                state <= alu_return_state;
                            default: state <= ST_ALU_REQ;
                        endcase
                    end
                end
                ST_ALU_REQ: begin
                    if (alu_req_valid && alu_req_ready)
                        state <= ST_ALU_RSP;
                end
                ST_ALU_RSP: begin
                    if (alu_rsp_valid && alu_rsp_ready) begin
                        if (alu_rsp_last) begin
                            alu_result_pending <= 1'b1;
                            state <= ST_ALU_PREP;
                        end
                    end
                end

                // One FNV byte. The selected architectural observer is
                // updated only after the response transfer.
                ST_FNV_REQ: if (fnv_req_valid && fnv_req_ready)
                    state <= ST_FNV_RSP;
                ST_FNV_RSP: if (fnv_rsp_valid && fnv_rsp_ready) begin
                    if (fnv_rsp_last)
                        state <= resume_state;
                end

                ST_TRACE_WAIT: begin
                    if (!TRACE_ENABLE || (trace_valid && trace_ready))
                        state <= resume_state;
                end

                ST_HASH_BEGIN: begin
                    resume_state <= ST_HASH_NEXT;
                    state <= ST_FNV_REQ;
                end
                ST_HASH_NEXT: begin
                    if (hash_byte_index == hash_last_byte) begin
                        state <= hash_return_state;
                    end else begin
                        hash_byte_index <= hash_byte_index + 4'd1;
                        state <= ST_HASH_BEGIN;
                    end
                end

                // Compute and expose the three leading C records in oracle
                // order, then load the raw RNG state from MGWI.
                ST_BOOT_ATTN: begin
                    math_command <= MC_ATTN_ISQ;
                    resume_state <= ST_BOOT_ATTN_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_BOOT_ATTN_DONE: begin
                    trace_kind <= TRACE_C;
                    trace_stage <= 5'd0;
                    trace_value0 <= math_rsp_result;
                    resume_state <= ST_BOOT_C_ATTN_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_BOOT_C_ATTN_DONE: begin
                    trace_kind <= TRACE_C;
                    trace_stage <= 5'd1;
                    trace_value0 <= FP_TWO;
                    resume_state <= ST_BOOT_C_INV_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_BOOT_C_INV_DONE: state <= ST_BOOT_RNG_INIT;
                ST_BOOT_RNG_INIT: begin
                    rng_limb <= 2'd0;
                    rng_state <= 64'd0;
                    state <= ST_BOOT_RNG_READ;
                end
                ST_BOOT_RNG_READ: begin
                    model_hold_addr <= MODEL_RNG + {12'd0, rng_limb};
                    resume_state <= ST_BOOT_RNG_WORD;
                    state <= ST_MODEL_REQ;
                end
                ST_BOOT_RNG_WORD: begin
                    case (rng_limb)
                        2'd0: rng_state[15:0] <= model_read_value;
                        2'd1: rng_state[31:16] <= model_read_value;
                        2'd2: rng_state[47:32] <= model_read_value;
                        default: rng_state[63:48] <= model_read_value;
                    endcase
                    if (rng_limb == 2'd3) begin
                        trace_kind <= TRACE_C;
                        trace_stage <= 5'd2;
                        trace_value0 <= {model_read_value,
                                         rng_state[47:0]};
                        resume_state <= ST_BOOT_C_RNG_DONE;
                        state <= ST_TRACE_WAIT;
                    end else begin
                        rng_limb <= rng_limb + 2'd1;
                        state <= ST_BOOT_RNG_READ;
                    end
                end
                ST_BOOT_C_RNG_DONE: state <= ST_SAMPLE_INIT;

                ST_SAMPLE_INIT: begin
                    position <= 3'd0;
                    token_id <= 5'd26;
                    name_length <= 4'd0;
                    vector_index <= 6'd0;
                    state <= ST_EMBED_WTE;
                end

                // x[i] = sign_extend(wte_code + wpe_code) << 36.
                ST_EMBED_WTE: begin
                    model_hold_addr <= MODEL_WTE +
                        {4'd0, token_id, 5'd0} + {8'd0, vector_index};
                    resume_state <= ST_EMBED_WTE_DONE;
                    state <= ST_MODEL_REQ;
                end
                ST_EMBED_WTE_DONE: begin
                    embedding_code <= model_read_value;
                    state <= ST_EMBED_WPE;
                end
                ST_EMBED_WPE: begin
                    model_hold_addr <= MODEL_WPE +
                        {6'd0, position, 5'd0} + {8'd0, vector_index};
                    resume_state <= ST_EMBED_WPE_DONE;
                    state <= ST_MODEL_REQ;
                end
                ST_EMBED_WPE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_X + {6'd0, vector_index};
                    mem_write_source <= WD_EMBED;
                    resume_state <= ST_EMBED_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_EMBED_WRITE_DONE: begin
                    if (vector_index == 6'd31) begin
                        state <= ST_AFTER_EMBED;
                    end else begin
                        vector_index <= vector_index + 6'd1;
                        state <= ST_EMBED_WTE;
                    end
                end

                // High-level forward chain. Each block below launches one
                // reusable serialized subroutine.
                ST_AFTER_EMBED: begin
                    tv_base <= MEM_X; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_X0PRE;
                    operation_return_state <= ST_AFTER_X0PRE;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_X0PRE: begin
                    rms_input_base <= MEM_X; rms_output_base <= MEM_X;
                    operation_return_state <= ST_AFTER_RMS0;
                    state <= ST_RMS_INIT;
                end
                ST_AFTER_RMS0: begin
                    tv_base <= MEM_X; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_X0;
                    operation_return_state <= ST_AFTER_X0;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_X0: begin
                    copy_source_base <= MEM_X; copy_dest_base <= MEM_XR;
                    copy_last <= 8'd31;
                    operation_return_state <= ST_AFTER_COPY_ATTN;
                    state <= ST_COPY_INIT;
                end
                ST_AFTER_COPY_ATTN: begin
                    rms_input_base <= MEM_X; rms_output_base <= MEM_XN;
                    operation_return_state <= ST_AFTER_RMS_ATTN;
                    state <= ST_RMS_INIT;
                end
                ST_AFTER_RMS_ATTN: begin
                    tv_base <= MEM_XN; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_XN;
                    operation_return_state <= ST_AFTER_XN;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_XN: begin
                    mv_input_base <= MEM_XN; mv_output_base <= MEM_Q;
                    mv_row_model_addr <= MODEL_WQ; mv_nin_128 <= 1'b0;
                    mv_use_residual <= 1'b0; mv_last_row <= 8'd31;
                    operation_return_state <= ST_AFTER_WQ;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_WQ: begin
                    mv_input_base <= MEM_XN; mv_output_base <= position_key_base;
                    mv_row_model_addr <= MODEL_WK; mv_nin_128 <= 1'b0;
                    mv_use_residual <= 1'b0; mv_last_row <= 8'd31;
                    operation_return_state <= ST_AFTER_WK;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_WK: begin
                    mv_input_base <= MEM_XN;
                    mv_output_base <= position_value_base;
                    mv_row_model_addr <= MODEL_WV; mv_nin_128 <= 1'b0;
                    mv_use_residual <= 1'b0; mv_last_row <= 8'd31;
                    operation_return_state <= ST_AFTER_WV;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_WV: begin
                    operation_return_state <= ST_AFTER_QKV;
                    state <= ST_QKV_INIT;
                end
                ST_AFTER_QKV: begin
                    operation_return_state <= ST_AFTER_ATTN;
                    state <= ST_ATTN_HEAD_INIT;
                end
                ST_AFTER_ATTN: begin
                    tv_base <= MEM_AO; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_AO;
                    operation_return_state <= ST_AFTER_AO;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_AO: begin
                    mv_input_base <= MEM_AO; mv_output_base <= MEM_X;
                    mv_residual_base <= MEM_XR;
                    mv_row_model_addr <= MODEL_WO; mv_nin_128 <= 1'b0;
                    mv_use_residual <= 1'b1; mv_last_row <= 8'd31;
                    operation_return_state <= ST_AFTER_WO;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_WO: begin
                    tv_base <= MEM_X; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_XMID;
                    operation_return_state <= ST_AFTER_XMID;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_XMID: begin
                    copy_source_base <= MEM_X; copy_dest_base <= MEM_XR;
                    copy_last <= 8'd31;
                    operation_return_state <= ST_AFTER_COPY_MLP;
                    state <= ST_COPY_INIT;
                end
                ST_AFTER_COPY_MLP: begin
                    rms_input_base <= MEM_X; rms_output_base <= MEM_XN;
                    operation_return_state <= ST_AFTER_RMS_MLP;
                    state <= ST_RMS_INIT;
                end
                ST_AFTER_RMS_MLP: begin
                    tv_base <= MEM_XN; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_XNM;
                    operation_return_state <= ST_AFTER_XNM;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_XNM: begin
                    mv_input_base <= MEM_XN; mv_output_base <= MEM_H1;
                    mv_row_model_addr <= MODEL_FC1; mv_nin_128 <= 1'b0;
                    mv_use_residual <= 1'b0; mv_last_row <= 8'd127;
                    operation_return_state <= ST_AFTER_FC1;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_FC1: begin
                    tv_base <= MEM_H1; tv_last <= 8'd127;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_H1PRE;
                    operation_return_state <= ST_AFTER_H1PRE;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_H1PRE: begin
                    relu_base <= MEM_H1; relu_last <= 8'd127;
                    operation_return_state <= ST_AFTER_RELU;
                    state <= ST_RELU_INIT;
                end
                ST_AFTER_RELU: begin
                    mv_input_base <= MEM_H1; mv_output_base <= MEM_X;
                    mv_residual_base <= MEM_XR;
                    mv_row_model_addr <= MODEL_FC2; mv_nin_128 <= 1'b1;
                    mv_use_residual <= 1'b1; mv_last_row <= 8'd31;
                    operation_return_state <= ST_AFTER_FC2;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_FC2: begin
                    tv_base <= MEM_X; tv_last <= 8'd31;
                    tv_kind <= TRACE_T; tv_stage <= STAGE_XOUT;
                    operation_return_state <= ST_AFTER_XOUT;
                    state <= ST_TV_INIT;
                end
                ST_AFTER_XOUT: begin
                    mv_input_base <= MEM_X; mv_output_base <= MEM_LOGITS;
                    mv_row_model_addr <= MODEL_LM; mv_nin_128 <= 1'b0;
                    mv_use_residual <= 1'b0; mv_last_row <= 8'd26;
                    operation_return_state <= ST_AFTER_LM;
                    state <= ST_MV_INIT;
                end
                ST_AFTER_LM: state <= ST_LOGIT_INIT;

                // RMSNorm over 32 slots.
                ST_RMS_INIT: begin
                    rms_index <= 6'd0;
                    state <= ST_RMS_READ;
                end
                ST_RMS_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= rms_input_base + {6'd0, rms_index};
                    resume_state <= ST_RMS_SQUARE;
                    state <= ST_MEM_REQ;
                end
                ST_RMS_SQUARE: begin
                    math_command <= MC_RMS_SQUARE;
                    alu_return_state <= ST_RMS_ACCUM;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MATH_A_READ;
                end
                ST_RMS_ACCUM: begin
                    if (rms_index == 6'd31) begin
                        math_command <= MC_RMS_DIV32;
                        alu_return_state <= ST_RMS_MEAN_DONE;
                        resume_state <= ST_ALU_PREP;
                        state <= ST_MATH_A_READ;
                    end else begin
                        rms_index <= rms_index + 6'd1;
                        state <= ST_RMS_READ;
                    end
                end
                ST_RMS_MEAN_DONE: begin
                    math_command <= MC_RMS_ISQ;
                    resume_state <= ST_RMS_ISQ_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_RMS_ISQ_DONE: begin
                    rms_index <= 6'd0;
                    state <= ST_RMS_SCALE_READ;
                end
                ST_RMS_SCALE_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= rms_input_base + {6'd0, rms_index};
                    resume_state <= ST_RMS_SCALE_MUL;
                    state <= ST_MEM_REQ;
                end
                ST_RMS_SCALE_MUL: begin
                    math_command <= MC_RMS_SCALE;
                    resume_state <= ST_RMS_SCALE_WRITE_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_RMS_SCALE_WRITE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= rms_output_base + {6'd0, rms_index};
                    mem_write_source <= WD_MATH;
                    if (rms_index == 6'd31)
                        resume_state <= operation_return_state;
                    else
                        resume_state <= ST_RMS_SCALE_READ;
                    if (rms_index != 6'd31)
                        rms_index <= rms_index + 6'd1;
                    state <= ST_MEM_REQ;
                end

                // Generic slot copy, clear, and ReLU passes.
                ST_COPY_INIT: begin copy_index <= 8'd0; state <= ST_COPY_READ; end
                ST_COPY_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= copy_source_base + {4'd0, copy_index};
                    resume_state <= ST_COPY_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_COPY_WRITE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= copy_dest_base + {4'd0, copy_index};
                    mem_write_source <= WD_MEMORY;
                    if (copy_index == copy_last)
                        resume_state <= operation_return_state;
                    else begin
                        copy_index <= copy_index + 8'd1;
                        resume_state <= ST_COPY_READ;
                    end
                    state <= ST_MEM_REQ;
                end

                ST_CLEAR_INIT: begin clear_index <= clear_base; state <= ST_CLEAR_WRITE_DONE; end
                ST_CLEAR_WRITE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= clear_index;
                    mem_write_source <= WD_ZERO;
                    if (clear_index == clear_last)
                        resume_state <= operation_return_state;
                    else begin
                        clear_index <= clear_index + 12'd1;
                        resume_state <= ST_CLEAR_WRITE_DONE;
                    end
                    state <= ST_MEM_REQ;
                end

                ST_RELU_INIT: begin relu_index <= 8'd0; state <= ST_RELU_READ; end
                ST_RELU_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= relu_base + {4'd0, relu_index};
                    resume_state <= ST_RELU_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_RELU_WRITE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= relu_base + {4'd0, relu_index};
                    mem_write_source <= WD_RELU;
                    if (relu_index == relu_last)
                        resume_state <= operation_return_state;
                    else begin
                        relu_index <= relu_index + 8'd1;
                        resume_state <= ST_RELU_READ;
                    end
                    state <= ST_MEM_REQ;
                end

                // Generic packed-F12 matrix-vector product.
                ST_MV_INIT: begin
                    mv_row <= 8'd0; mv_col <= 8'd0;
                    state <= ST_MV_INPUT_READ;
                end
                ST_MV_INPUT_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= mv_input_base + {4'd0, mv_col};
                    resume_state <= ST_MV_MODEL_READ;
                    state <= ST_MEM_REQ;
                end
                ST_MV_MODEL_READ: begin
                    model_hold_addr <= mv_model_addr;
                    resume_state <= ST_MV_PRODUCT_DONE;
                    state <= ST_MODEL_REQ;
                end
                ST_MV_PRODUCT_DONE: begin
                    math_command <= MC_MV_PACK;
                    alu_return_state <= ST_MV_ACCUM;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MATH_A_READ;
                end
                ST_MV_ACCUM: begin
                    if (mv_col == (mv_nin_128 ? 8'd127 : 8'd31)) begin
                        if (mv_use_residual)
                            state <= ST_MV_RESIDUAL_READ;
                        else begin
                            mem_hold_write <= 1'b1;
                            mem_hold_slot <= mv_output_base + {4'd0, mv_row};
                            mem_write_source <= WD_ALU;
                            resume_state <= ST_MV_WRITE_DONE;
                            state <= ST_MEM_REQ;
                        end
                    end else begin
                        mv_col <= mv_col + 8'd1;
                        state <= ST_MV_INPUT_READ;
                    end
                end
                ST_MV_RESIDUAL_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= mv_residual_base + {4'd0, mv_row};
                    alu_return_state <= ST_MV_RESIDUAL_ADD;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MEM_REQ;
                end
                ST_MV_RESIDUAL_ADD: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= mv_output_base + {4'd0, mv_row};
                    mem_write_source <= WD_ALU;
                    resume_state <= ST_MV_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_MV_WRITE_DONE: begin
                    if (mv_row == mv_last_row) begin
                        state <= operation_return_state;
                    end else begin
                        mv_row <= mv_row + 8'd1;
                        mv_col <= 8'd0;
                        mv_row_model_addr <= mv_row_model_addr +
                            (mv_nin_128 ? 14'd128 : 14'd32);
                        state <= ST_MV_INPUT_READ;
                    end
                end

                // Generic vector trace (T or P).
                ST_TV_INIT: begin tv_index <= 8'd0; state <= ST_TV_READ; end
                ST_TV_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= tv_base + {4'd0, tv_index};
                    resume_state <= ST_TV_EMIT_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_TV_EMIT_DONE: begin
                    trace_kind <= tv_kind;
                    trace_sample <= sample_number;
                    trace_pos <= position;
                    trace_stage <= tv_stage;
                    trace_index0 <= {1'b0, tv_index};
                    trace_index1 <= 5'h1f;
                    trace_value0 <= mem_read_value;
                    if (tv_index == tv_last)
                        resume_state <= operation_return_state;
                    else begin
                        tv_index <= tv_index + 8'd1;
                        resume_state <= ST_TV_READ;
                    end
                    state <= ST_TRACE_WAIT;
                end

                // q/k/v are emitted interleaved exactly as the oracle.
                ST_QKV_INIT: begin vector_index <= 6'd0; state <= ST_QKV_Q_READ; end
                ST_QKV_Q_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_Q + {6'd0, vector_index};
                    resume_state <= ST_QKV_Q_EMIT_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_QKV_Q_EMIT_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_Q;
                    trace_index0 <= {3'd0, vector_index};
                    trace_index1 <= 5'h1f; trace_value0 <= mem_read_value;
                    resume_state <= ST_QKV_K_READ; state <= ST_TRACE_WAIT;
                end
                ST_QKV_K_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= position_key_base + {6'd0, vector_index};
                    resume_state <= ST_QKV_K_EMIT_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_QKV_K_EMIT_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_K;
                    trace_index0 <= {3'd0, vector_index};
                    trace_index1 <= 5'h1f; trace_value0 <= mem_read_value;
                    resume_state <= ST_QKV_V_READ; state <= ST_TRACE_WAIT;
                end
                ST_QKV_V_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= position_value_base + {6'd0, vector_index};
                    resume_state <= ST_QKV_V_EMIT_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_QKV_V_EMIT_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_V;
                    trace_index0 <= {3'd0, vector_index};
                    trace_index1 <= 5'h1f; trace_value0 <= mem_read_value;
                    if (vector_index == 6'd31)
                        resume_state <= operation_return_state;
                    else begin
                        vector_index <= vector_index + 6'd1;
                        resume_state <= ST_QKV_Q_READ;
                    end
                    state <= ST_TRACE_WAIT;
                end

                // Causal attention, preserving source/head/j traversal.
                ST_ATTN_HEAD_INIT: begin
                    attn_head <= 2'd0; attn_source <= 3'd0;
                    state <= ST_ATTN_DOT_INIT;
                end
                ST_ATTN_DOT_INIT: begin
                    attn_j <= 3'd0;
                    state <= ST_ATTN_DOT_Q_READ;
                end
                ST_ATTN_DOT_Q_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_Q + {4'd0, attn_vector_offset};
                    resume_state <= ST_ATTN_DOT_Q_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_DOT_Q_DONE: begin
                    state <= ST_ATTN_DOT_K_READ;
                end
                ST_ATTN_DOT_K_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_KEYS + {4'd0, attn_cache_offset};
                    resume_state <= ST_ATTN_DOT_K_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_DOT_K_DONE: begin
                    math_command <= MC_ATTN_QK;
                    resume_state <= ST_ATTN_DOT_MUL_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_ATTN_DOT_MUL_DONE: begin
                    alu_return_state <= ST_ATTN_DOT_ACCUM;
                    state <= ST_ALU_PREP;
                end
                ST_ATTN_DOT_ACCUM: begin
                    if (attn_j == 3'd7) begin
                        trace_kind <= TRACE_T; trace_sample <= sample_number;
                        trace_pos <= position; trace_stage <= STAGE_DOT;
                        trace_index0 <= {7'd0, attn_head};
                        trace_index1 <= {2'd0, attn_source};
                        trace_value0 <= rf_read_data;
                        resume_state <= ST_ATTN_DOT_TRACE_DONE;
                        state <= ST_TRACE_WAIT;
                    end else begin
                        attn_j <= attn_j + 3'd1;
                        state <= ST_ATTN_DOT_Q_READ;
                    end
                end
                ST_ATTN_DOT_TRACE_DONE: begin
                    math_command <= MC_ATTN_SCALE;
                    resume_state <= ST_ATTN_AL_MUL_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_ATTN_AL_MUL_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    mem_write_source <= WD_MATH;
                    resume_state <= ST_ATTN_AL_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_AL_WRITE_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_AL;
                    trace_index0 <= {7'd0, attn_head};
                    trace_index1 <= {2'd0, attn_source};
                    trace_value0 <= math_rsp_result;
                    resume_state <= ST_ATTN_AL_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_ATTN_AL_TRACE_DONE: begin
                    if (attn_source == position)
                        state <= ST_ATTN_MAX_INIT;
                    else begin
                        attn_source <= attn_source + 3'd1;
                        state <= ST_ATTN_DOT_INIT;
                    end
                end
                ST_ATTN_MAX_INIT: begin
                    attn_source <= 3'd0;
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_AL;
                    resume_state <= ST_ATTN_MAX_FIRST_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_MAX_FIRST_DONE: begin
                    if (position == 3'd0) begin
                        trace_kind <= TRACE_T; trace_sample <= sample_number;
                        trace_pos <= position; trace_stage <= STAGE_AMX;
                        trace_index0 <= {7'd0, attn_head};
                        trace_index1 <= 5'h1f; trace_value0 <= mem_read_value;
                        resume_state <= ST_ATTN_AMX_TRACE_DONE;
                        state <= ST_TRACE_WAIT;
                    end else begin
                        attn_source <= 3'd1;
                        state <= ST_ATTN_MAX_READ;
                    end
                end
                ST_ATTN_MAX_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    alu_return_state <= ST_ATTN_MAX_READ_DONE;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_MAX_READ_DONE: begin
                    if (attn_source == position) begin
                        trace_kind <= TRACE_T; trace_sample <= sample_number;
                        trace_pos <= position; trace_stage <= STAGE_AMX;
                        trace_index0 <= {7'd0, attn_head};
                        trace_index1 <= 5'h1f;
                        trace_value0 <= alu_compare_latch
                            ? mem_read_value : rf_read_data;
                        resume_state <= ST_ATTN_AMX_TRACE_DONE;
                        state <= ST_TRACE_WAIT;
                    end else begin
                        attn_source <= attn_source + 3'd1;
                        state <= ST_ATTN_MAX_READ;
                    end
                end
                ST_ATTN_AMX_TRACE_DONE: state <= ST_ATTN_EXP_INIT;
                ST_ATTN_EXP_INIT: begin
                    attn_source <= 3'd0;
                    state <= ST_ATTN_EXP_READ;
                end
                ST_ATTN_EXP_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    resume_state <= ST_ATTN_EXP_READ_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_EXP_READ_DONE: begin
                    alu_return_state <= ST_ATTN_EXP_SUB;
                    state <= ST_ALU_PREP;
                end
                ST_ATTN_EXP_SUB: begin
                    math_command <= MC_ATTN_EXP;
                    resume_state <= ST_ATTN_EXP_MATH_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_ATTN_EXP_MATH_DONE: begin
                    alu_return_state <= ST_ATTN_EXP_ACCUM;
                    state <= ST_ALU_PREP;
                end
                ST_ATTN_EXP_ACCUM: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    mem_write_source <= WD_MATH;
                    resume_state <= ST_ATTN_EXP_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_EXP_WRITE_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_AEXP;
                    trace_index0 <= {7'd0, attn_head};
                    trace_index1 <= {2'd0, attn_source};
                    trace_value0 <= math_rsp_result;
                    resume_state <= ST_ATTN_AEXP_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_ATTN_AEXP_TRACE_DONE: begin
                    if (attn_source == position) begin
                        alu_return_state <= ST_ATTN_ASM_CAPTURE;
                        state <= ST_ALU_PREP;
                    end else begin
                        attn_source <= attn_source + 3'd1;
                        state <= ST_ATTN_EXP_READ;
                    end
                end
                ST_ATTN_ASM_CAPTURE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_ASM;
                    trace_index0 <= {7'd0, attn_head};
                    trace_index1 <= 5'h1f; trace_value0 <= rf_read_data;
                    resume_state <= ST_ATTN_ASM_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_ATTN_ASM_TRACE_DONE: begin
                    math_command <= MC_DIV_SUM;
                    resume_state <= ST_ATTN_DIV_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_ATTN_DIV_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_AINV;
                    trace_index0 <= {7'd0, attn_head};
                    trace_index1 <= 5'h1f; trace_value0 <= math_rsp_result;
                    resume_state <= ST_ATTN_AINV_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_ATTN_AINV_TRACE_DONE: state <= ST_ATTN_AW_INIT;
                ST_ATTN_AW_INIT: begin attn_source <= 3'd0; state <= ST_ATTN_AW_READ; end
                ST_ATTN_AW_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    resume_state <= ST_ATTN_AW_READ_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_AW_READ_DONE: begin
                    math_command <= MC_ATTN_AW;
                    resume_state <= ST_ATTN_AW_MUL_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_ATTN_AW_MUL_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    mem_write_source <= WD_MATH;
                    resume_state <= ST_ATTN_AW_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_AW_WRITE_DONE: begin
                    trace_kind <= TRACE_T; trace_sample <= sample_number;
                    trace_pos <= position; trace_stage <= STAGE_AW;
                    trace_index0 <= {7'd0, attn_head};
                    trace_index1 <= {2'd0, attn_source};
                    trace_value0 <= math_rsp_result;
                    resume_state <= ST_ATTN_AW_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_ATTN_AW_TRACE_DONE: begin
                    if (attn_source == position)
                        state <= ST_ATTN_AO_J_INIT;
                    else begin
                        attn_source <= attn_source + 3'd1;
                        state <= ST_ATTN_AW_READ;
                    end
                end
                ST_ATTN_AO_J_INIT: begin attn_j <= 3'd0; state <= ST_ATTN_AO_S_INIT; end
                ST_ATTN_AO_S_INIT: begin
                    attn_source <= 3'd0;
                    state <= ST_ATTN_AO_AL_READ;
                end
                ST_ATTN_AO_AL_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_AL + {9'd0, attn_source};
                    resume_state <= ST_ATTN_AO_AL_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_AO_AL_DONE: state <= ST_ATTN_AO_V_READ;
                ST_ATTN_AO_V_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_VALUES + {4'd0, attn_cache_offset};
                    resume_state <= ST_ATTN_AO_V_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_ATTN_AO_V_DONE: begin
                    math_command <= MC_ATTN_AV;
                    resume_state <= ST_ATTN_AO_MUL_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_ATTN_AO_MUL_DONE: begin
                    alu_return_state <= ST_ATTN_AO_ACCUM;
                    state <= ST_ALU_PREP;
                end
                ST_ATTN_AO_ACCUM: begin
                    if (attn_source == position) begin
                        mem_hold_write <= 1'b1;
                        mem_hold_slot <= MEM_AO + {4'd0, attn_vector_offset};
                        mem_write_source <= WD_ALU;
                        resume_state <= ST_ATTN_AO_WRITE_DONE;
                        state <= ST_MEM_REQ;
                    end else begin
                        attn_source <= attn_source + 3'd1;
                        state <= ST_ATTN_AO_AL_READ;
                    end
                end
                ST_ATTN_AO_WRITE_DONE: begin
                    if (attn_j == 3'd7) begin
                        if (attn_head == 2'd3)
                            state <= operation_return_state;
                        else begin
                            attn_head <= attn_head + 2'd1;
                            attn_source <= 3'd0;
                            state <= ST_ATTN_DOT_INIT;
                        end
                    end else begin
                        attn_j <= attn_j + 3'd1;
                        state <= ST_ATTN_AO_S_INIT;
                    end
                end

                // Raw logit events and hash precede temperature scaling.
                ST_LOGIT_INIT: begin logit_index <= 5'd0; state <= ST_LOGIT_READ; end
                ST_LOGIT_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_LOGITS + {7'd0, logit_index};
                    resume_state <= ST_LOGIT_L_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_LOGIT_L_DONE: begin
                    trace_kind <= TRACE_L; trace_sample <= sample_number;
                    trace_pos <= position; trace_index0 <= {4'd0, logit_index};
                    trace_index1 <= 5'h1f; trace_value0 <= mem_read_value;
                    resume_state <= ST_LOGIT_HASH_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_LOGIT_HASH_DONE: begin
                    hash_target_sample <= 1'b0;
                    hash_source <= HASH_MEMORY;
                    hash_byte_index <= 4'd0; hash_last_byte <= 4'd7;
                    hash_return_state <= ST_LOGIT_SCALE_DONE;
                    state <= ST_HASH_BEGIN;
                end
                ST_LOGIT_SCALE_DONE: begin
                    math_command <= MC_LOGIT_SCALE;
                    resume_state <= ST_LOGIT_WRITE_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_LOGIT_WRITE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_LOGITS + {7'd0, logit_index};
                    mem_write_source <= WD_MATH;
                    if (logit_index == 5'd26) begin
                        step_count <= step_count + 16'd1;
                        resume_state <= ST_SOFTMAX_MAX_INIT;
                    end else begin
                        logit_index <= logit_index + 5'd1;
                        resume_state <= ST_LOGIT_READ;
                    end
                    state <= ST_MEM_REQ;
                end

                // Softmax over 27 scaled logits.
                ST_SOFTMAX_MAX_INIT: begin
                    logit_index <= 5'd0; mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_LOGITS;
                    resume_state <= ST_SOFTMAX_MAX_FIRST_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SOFTMAX_MAX_FIRST_DONE: begin
                    logit_index <= 5'd1;
                    state <= ST_SOFTMAX_MAX_READ;
                end
                ST_SOFTMAX_MAX_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_LOGITS + {7'd0, logit_index};
                    alu_return_state <= ST_SOFTMAX_MAX_READ_DONE;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MEM_REQ;
                end
                ST_SOFTMAX_MAX_READ_DONE: begin
                    if (logit_index == 5'd26)
                        state <= ST_SOFTMAX_EXP_INIT;
                    else begin
                        logit_index <= logit_index + 5'd1;
                        state <= ST_SOFTMAX_MAX_READ;
                    end
                end
                ST_SOFTMAX_EXP_INIT: begin
                    logit_index <= 5'd0;
                    state <= ST_SOFTMAX_EXP_READ;
                end
                ST_SOFTMAX_EXP_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_LOGITS + {7'd0, logit_index};
                    resume_state <= ST_SOFTMAX_EXP_READ_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SOFTMAX_EXP_READ_DONE: begin
                    alu_return_state <= ST_SOFTMAX_EXP_SUB;
                    state <= ST_ALU_PREP;
                end
                ST_SOFTMAX_EXP_SUB: begin
                    math_command <= MC_SOFT_EXP;
                    resume_state <= ST_SOFTMAX_EXP_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_SOFTMAX_EXP_DONE: begin
                    alu_return_state <= ST_SOFTMAX_EXP_ACCUM;
                    state <= ST_ALU_PREP;
                end
                ST_SOFTMAX_EXP_ACCUM: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_PROBS + {7'd0, logit_index};
                    mem_write_source <= WD_MATH;
                    resume_state <= ST_SOFTMAX_EXP_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SOFTMAX_EXP_WRITE_DONE: begin
                    if (logit_index == 5'd26) begin
                        math_command <= MC_DIV_SUM;
                        resume_state <= ST_SOFTMAX_DIV_DONE;
                        state <= ST_MATH_A_READ;
                    end else begin
                        logit_index <= logit_index + 5'd1;
                        state <= ST_SOFTMAX_EXP_READ;
                    end
                end
                ST_SOFTMAX_DIV_DONE: begin
                    state <= ST_SOFTMAX_NORM_INIT;
                end
                ST_SOFTMAX_NORM_INIT: begin logit_index <= 5'd0; state <= ST_SOFTMAX_NORM_READ; end
                ST_SOFTMAX_NORM_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_PROBS + {7'd0, logit_index};
                    resume_state <= ST_SOFTMAX_NORM_READ_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SOFTMAX_NORM_READ_DONE: begin
                    math_command <= MC_SOFT_NORM;
                    resume_state <= ST_SOFTMAX_NORM_MUL_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_SOFTMAX_NORM_MUL_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_PROBS + {7'd0, logit_index};
                    mem_write_source <= WD_MATH;
                    resume_state <= ST_SOFTMAX_NORM_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SOFTMAX_NORM_WRITE_DONE: begin
                    if (logit_index == 5'd26)
                        state <= ST_AFTER_PROBS;
                    else begin
                        logit_index <= logit_index + 5'd1;
                        state <= ST_SOFTMAX_NORM_READ;
                    end
                end
                ST_AFTER_PROBS: begin
                    tv_base <= MEM_PROBS; tv_last <= 8'd26;
                    tv_kind <= TRACE_P; tv_stage <= 5'd0;
                    operation_return_state <= ST_SAMPLE_TOTAL_INIT;
                    state <= ST_TV_INIT;
                end

                // Weighted choice with one exact xorshift64 consumption.
                ST_SAMPLE_TOTAL_INIT: begin
                    sample_scan_index <= 5'd0;
                    state <= ST_SAMPLE_TOTAL_READ;
                end
                ST_SAMPLE_TOTAL_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_PROBS + {7'd0, sample_scan_index};
                    alu_return_state <= ST_SAMPLE_TOTAL_ACCUM;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MEM_REQ;
                end
                ST_SAMPLE_TOTAL_ACCUM: begin
                    if (sample_scan_index == 5'd26)
                        state <= ST_SAMPLE_TOTAL_DONE;
                    else begin
                        sample_scan_index <= sample_scan_index + 5'd1;
                        state <= ST_SAMPLE_TOTAL_READ;
                    end
                end
                ST_SAMPLE_TOTAL_DONE: begin
                    if (rf_read_data == 64'd0) begin
                        selected_token <= 5'd0;
                        trace_kind <= TRACE_S; trace_sample <= sample_number;
                        trace_pos <= position; trace_index0 <= {4'd0, token_id};
                        trace_index1 <= 5'd0;
                        trace_value0 <= rf_read_data;
                        trace_value1 <= 64'd0; trace_value2 <= 64'd0;
                        trace_value3 <= rng_state;
                        resume_state <= ST_SAMPLE_S_TRACE_DONE;
                        state <= ST_TRACE_WAIT;
                    end else begin
                        state <= ST_SAMPLE_RNG_X1;
                    end
                end
                ST_SAMPLE_RNG_X1: begin
                    rng_state <= rng_xor_result;
                    state <= ST_SAMPLE_RNG_X2;
                end
                ST_SAMPLE_RNG_X2: begin
                    rng_state <= rng_xor_result;
                    state <= ST_SAMPLE_RNG_X3;
                end
                ST_SAMPLE_RNG_X3: begin
                    rng_state <= rng_xor_result;
                    math_command <= MC_SAMPLE_THRESHOLD;
                    resume_state <= ST_SAMPLE_THRESHOLD_DONE;
                    state <= ST_MATH_A_READ;
                end
                ST_SAMPLE_THRESHOLD_DONE: begin
                    state <= ST_SAMPLE_CUM_INIT;
                end
                ST_SAMPLE_CUM_INIT: begin
                    sample_scan_index <= 5'd0;
                    state <= ST_SAMPLE_CUM_READ;
                end
                ST_SAMPLE_CUM_READ: begin
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_PROBS + {7'd0, sample_scan_index};
                    alu_return_state <= ST_SAMPLE_CUM_ACCUM;
                    resume_state <= ST_ALU_PREP;
                    state <= ST_MEM_REQ;
                end
                ST_SAMPLE_CUM_ACCUM: begin
                    if (alu_compare_latch ||
                        (sample_scan_index == 5'd26)) begin
                        selected_token <= sample_scan_index;
                        trace_kind <= TRACE_S; trace_sample <= sample_number;
                        trace_pos <= position;
                        trace_index0 <= {4'd0, token_id};
                        trace_index1 <= sample_scan_index;
                        trace_value2 <= math_rsp_result;
                        trace_value3 <= rng_state;
                        alu_return_state <= ST_SAMPLE_TOTAL_TRACE_CAPTURE;
                        state <= ST_ALU_PREP;
                    end else begin
                        sample_scan_index <= sample_scan_index + 5'd1;
                        state <= ST_SAMPLE_CUM_READ;
                    end
                end
                ST_SAMPLE_TOTAL_TRACE_CAPTURE: begin
                    trace_value0 <= rf_read_data;
                    alu_return_state <= ST_SAMPLE_UNIFORM_TRACE_CAPTURE;
                    state <= ST_ALU_PREP;
                end
                ST_SAMPLE_UNIFORM_TRACE_CAPTURE: begin
                    trace_value1 <= rf_read_data;
                    resume_state <= ST_SAMPLE_S_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_SAMPLE_S_TRACE_DONE: state <= ST_SAMPLE_CHOICE;
                ST_SAMPLE_CHOICE: begin
                    token_id <= selected_token;
                    if (selected_token == 5'd26) begin
                        state <= ST_SAMPLE_END;
                    end else begin
                        model_hold_addr <= MODEL_UCHARS +
                            {7'd0, selected_token, 2'd0};
                        resume_state <= ST_SAMPLE_CHAR_DONE;
                        state <= ST_MODEL_REQ;
                    end
                end
                ST_SAMPLE_CHAR_DONE: begin
                    name_length <= name_length + 4'd1;
                    hash_target_sample <= 1'b1;
                    hash_source <= HASH_MODEL_BYTE;
                    hash_byte_index <= 4'd0; hash_last_byte <= 4'd0;
                    hash_return_state <= ST_SAMPLE_CHAR_HASH_DONE;
                    state <= ST_SAMPLE_CHAR_STORE;
                end
                ST_SAMPLE_CHAR_STORE: begin
                    state <= ST_HASH_BEGIN;
                end
                ST_SAMPLE_CHAR_HASH_DONE: begin
                    if (position == 3'd7)
                        state <= ST_SAMPLE_END;
                    else begin
                        position <= position + 3'd1;
                        vector_index <= 6'd0;
                        state <= ST_EMBED_WTE;
                    end
                end
                ST_SAMPLE_END: begin
                    hash_target_sample <= 1'b1;
                    hash_source <= HASH_LINE_FEED;
                    hash_byte_index <= 4'd0; hash_last_byte <= 4'd0;
                    hash_return_state <= ST_SAMPLE_LF_HASH_DONE;
                    state <= ST_HASH_BEGIN;
                end
                ST_SAMPLE_LF_HASH_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_NAMES + {7'd0, sample_number};
                    mem_write_source <= WD_NAME;
                    resume_state <= ST_SAMPLE_NAME_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SAMPLE_NAME_WRITE_DONE: begin
                    mem_hold_write <= 1'b1;
                    mem_hold_slot <= MEM_NAME_LENGTHS + {7'd0, sample_number};
                    mem_write_source <= WD_NAME_LENGTH;
                    resume_state <= ST_SAMPLE_LENGTH_WRITE_DONE;
                    state <= ST_MEM_REQ;
                end
                ST_SAMPLE_LENGTH_WRITE_DONE: begin
                    clear_base <= MEM_KEYS; clear_last <= MEM_VALUES + 12'd255;
                    operation_return_state <= ST_SAMPLE_CLEAR_DONE;
                    state <= ST_CLEAR_INIT;
                end
                ST_SAMPLE_CLEAR_DONE: begin
                    trace_kind <= TRACE_NAME; trace_sample <= sample_number;
                    trace_pos <= position; trace_value0 <= rf_read_data;
                    trace_name_length <= name_length;
                    resume_state <= ST_SAMPLE_NAME_TRACE_DONE;
                    state <= ST_TRACE_WAIT;
                end
                ST_SAMPLE_NAME_TRACE_DONE: begin
                    if (sample_number == 5'd19)
                        state <= ST_FORMAT_HASH_SAMPLE_READ;
                    else begin
                        sample_number <= sample_number + 5'd1;
                        state <= ST_SAMPLE_INIT;
                    end
                end

                // Formatter name-provider service.
                ST_FORMAT_HASH_SAMPLE_READ:
                    state <= ST_FORMAT_HASH_SAMPLE_CAPTURE;
                ST_FORMAT_HASH_SAMPLE_CAPTURE: begin
                    rng_state <= rf_read_data;
                    state <= ST_FORMAT_HASH_LOGITS_CAPTURE;
                end
                ST_FORMAT_HASH_LOGITS_CAPTURE: begin
                    math_operand_latch <= rf_read_data;
                    format_gate_pass <=
                        (rng_state == 64'h0f6b_22da_7c9b_715b) &&
                        (rf_read_data == 64'h0610_f72f_01c1_99cb) &&
                        (step_count == 16'd122);
                    state <= ST_FORMAT_START;
                end
                ST_FORMAT_START: if (formatter_start && formatter_start_ready)
                    state <= ST_FORMAT_SERVE;
                ST_FORMAT_SERVE: begin
                    if (formatter_done) begin
                        state <= ST_IDLE;
                    end else if (formatter_name_req_valid &&
                                 formatter_name_req_ready) begin
                        mem_hold_write <= 1'b0;
                        mem_hold_slot <= MEM_NAME_LENGTHS +
                            {7'd0, formatter_name_req_index};
                        resume_state <= ST_FORMAT_NAME_LENGTH;
                        state <= ST_MEM_REQ;
                    end
                end
                ST_FORMAT_NAME_LENGTH: begin
                    formatter_name_length <= mem_read_value[3:0];
                    mem_hold_write <= 1'b0;
                    mem_hold_slot <= MEM_NAMES +
                        {7'd0, formatter_name_req_index};
                    resume_state <= ST_FORMAT_NAME_WORD;
                    state <= ST_MEM_REQ;
                end
                ST_FORMAT_NAME_WORD: state <= ST_FORMAT_NAME_RSP;
                ST_FORMAT_NAME_RSP: begin
                    if (formatter_name_rsp_valid && formatter_name_rsp_ready) begin
                        state <= ST_FORMAT_SERVE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
