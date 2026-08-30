// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

module training_math_top (
    input  wire [4:0]  operation,
    input  wire [63:0] operand_a,
    input  wire [63:0] operand_b,
    output logic [63:0] result
);
    import training_math_pkg::*;

    always_comb begin
        case (operation)
            5'd0: result = fp_mul($signed(operand_a), $signed(operand_b));
            5'd1: result = fp_div($signed(operand_a), $signed(operand_b));
            5'd2: result = fp_sqrt_fast($signed(operand_a));
            5'd3: result = fp_sqrt($signed(operand_a));
            5'd4: result = fp_inv_sqrt($signed(operand_a));
            5'd5: result = fp_safe_exp($signed(operand_a));
            5'd6: result = fp_safe_log($signed(operand_a));
            5'd7: result = fp_cosine($signed(operand_a));
            5'd8: result = fp_compute_pi();
            5'd9: result = fp_cordic_gain_value();
            5'd10: result = trs_round_grid($signed(operand_a), 36);
            5'd11: result = trs_quantize_linear($signed(operand_a), 12, 16);
            5'd12: result = trs_quantize_linear($signed(operand_a), 2, 8);
            5'd13: result = trs_quantize_linear($signed(operand_a), 24, 32);
            5'd14: result = trs_quantize_linear($signed(operand_a), 30, 32);
            5'd15: result = fp_abs($signed(operand_a));
            5'd16: result = fp_from_int($signed(operand_a[31:0]));
            5'd17: result = bit_width64(operand_a);
            5'd18: result = bit_width128({operand_a, operand_b});
            5'd19: result = fp_exp($signed(operand_a));
            5'd20: result = fp_log($signed(operand_a));
            5'd21: result = fp_exp_dyadic(
                $signed(operand_a), $signed(operand_b[31:0]));
            5'd22: result = fp_atan_taylor(
                $signed(operand_a), $signed(operand_b[31:0]));
            5'd23: result = fp_atan_pow2($signed(operand_a[31:0]));
            default: result = 64'd0;
        endcase
    end
endmodule

`default_nettype wire
