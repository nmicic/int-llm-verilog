// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Converts one 64-bit slot request into four ordered transactions on the
// target-neutral 16-bit memory boundary. A slot occupies four consecutive
// little-endian words. Request acceptance is deliberately delayed until all
// four words complete, so the producer holds the request fields stable and
// no duplicate 64-bit write-data register is required here. Read responses
// are streamed one limb at a time so this adapter also needs no 64-bit result
// register.
module word64_memory_port (
    input  wire         clk,
    input  wire         rst_n,

    input  wire         req_valid,
    output logic        req_ready,
    input  wire         req_write,
    input  wire [11:0]  req_slot,
    input  wire [63:0]  req_wdata,
    output logic        rsp_valid,
    input  wire         rsp_ready,
    output logic [15:0] rsp_limb,
    output logic [1:0]  rsp_limb_index,
    output logic        rsp_last,

    output logic        mem_req_valid,
    input  wire         mem_req_ready,
    output logic        mem_req_write,
    output logic [13:0] mem_req_addr,
    output logic [15:0] mem_req_wdata,
    output logic [3:0]  mem_req_wmask,
    input  wire         mem_rsp_valid,
    output logic        mem_rsp_ready,
    input  wire [15:0]  mem_rsp_rdata
);

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_WORD_REQ,
        ST_WORD_RSP
    } state_t;

    state_t state;
    logic [1:0] limb;

    always_comb begin
        // The final memory response acknowledges the original wide request.
        // For reads, it may only complete when its final streamed limb is
        // accepted by the producer.
        req_ready = (state == ST_WORD_RSP) && mem_rsp_valid &&
                    (limb == 2'd3) && (req_write || rsp_ready);
        rsp_valid = (state == ST_WORD_RSP) && mem_rsp_valid && !req_write;
        rsp_limb = mem_rsp_rdata;
        rsp_limb_index = limb;
        rsp_last = (limb == 2'd3);
        mem_req_valid = (state == ST_WORD_REQ);
        mem_req_write = req_write;
        mem_req_addr = {req_slot, 2'b00} + {12'd0, limb};
        case (limb)
            2'd0: mem_req_wdata = req_wdata[15:0];
            2'd1: mem_req_wdata = req_wdata[31:16];
            2'd2: mem_req_wdata = req_wdata[47:32];
            default: mem_req_wdata = req_wdata[63:48];
        endcase
        mem_req_wmask = 4'b1111;
        mem_rsp_ready = (state == ST_WORD_RSP) &&
                        (req_write || rsp_ready);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            limb <= 2'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (req_valid) begin
                        limb <= 2'd0;
                        state <= ST_WORD_REQ;
                    end
                end

                ST_WORD_REQ: begin
                    if (mem_req_valid && mem_req_ready)
                        state <= ST_WORD_RSP;
                end

                ST_WORD_RSP: begin
                    if (mem_rsp_valid && mem_rsp_ready) begin
                        if (limb == 2'd3) begin
                            state <= ST_IDLE;
                        end else begin
                            limb <= limb + 2'd1;
                            state <= ST_WORD_REQ;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
