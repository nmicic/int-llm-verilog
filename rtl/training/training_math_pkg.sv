// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Phase 2B simulation arithmetic. These routines are direct fixed-width
// translations of reference/fp_math.h. They deliberately use only integer and
// bitwise SystemVerilog operations; no real, shortreal, DPI, or vendor math IP
// participates in the training result.
package training_math_pkg;
    localparam logic signed [63:0] FP_ZERO = 64'sd0;
    localparam logic signed [63:0] FP_ONE  = 64'sh0001_0000_0000_0000;
    localparam logic signed [63:0] FP_HALF = 64'sh0000_8000_0000_0000;
    localparam logic signed [63:0] FP_INT64_MAX = 64'sh7fff_ffff_ffff_ffff;
    localparam logic [63:0] FNV_OFFSET = 64'hcbf2_9ce4_8422_2325;
    localparam logic [63:0] FNV_PRIME  = 64'h0000_0100_0000_01b3;

    function automatic logic signed [63:0] fp_mul(
        input logic signed [63:0] a,
        input logic signed [63:0] b
    );
        logic signed [127:0] product;
        begin
            product = a * b;
            fp_mul = product >>> 48;
        end
    endfunction

    function automatic logic signed [63:0] fp_div(
        input logic signed [63:0] a,
        input logic signed [63:0] b
    );
        logic signed [127:0] numerator;
        logic signed [127:0] denominator;
        logic signed [127:0] quotient;
        begin
            if (b == 0) begin
                fp_div = 64'sd0;
            end else begin
                numerator = a;
                numerator = numerator <<< 48;
                denominator = b;
                quotient = numerator / denominator;
                fp_div = quotient[63:0];
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_abs(
        input logic signed [63:0] value
    );
        begin
            fp_abs = value >= 0 ? value : -value;
        end
    endfunction

    function automatic logic signed [63:0] fp_from_int(
        input integer value
    );
        logic signed [127:0] widened;
        begin
            widened = value;
            widened = widened <<< 48;
            fp_from_int = widened[63:0];
        end
    endfunction

    function automatic integer bit_width128(
        input logic [127:0] value
    );
        integer i;
        begin
            bit_width128 = 0;
            for (i = 127; i >= 0; i = i - 1) begin
                if ((bit_width128 == 0) && value[i])
                    bit_width128 = i + 1;
            end
        end
    endfunction

    function automatic integer bit_width64(
        input logic [63:0] value
    );
        integer i;
        begin
            bit_width64 = 0;
            for (i = 63; i >= 0; i = i - 1) begin
                if ((bit_width64 == 0) && value[i])
                    bit_width64 = i + 1;
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_sqrt_fast(
        input logic signed [63:0] x
    );
        logic [63:0] ux;
        logic [63:0] root;
        logic [63:0] next_root;
        integer width;
        integer i;
        begin
            if (x <= 0) begin
                fp_sqrt_fast = 64'sd0;
            end else begin
                ux = x;
                width = bit_width64(ux);
                root = 64'd1 << ((width + 1) / 2);
                for (i = 0; i < 5; i = i + 1) begin
                    next_root = (root + (ux / root)) >> 1;
                    if (next_root < root)
                        root = next_root;
                end
                fp_sqrt_fast = root << 24;
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_sqrt(
        input logic signed [63:0] x
    );
        logic [127:0] n;
        logic [63:0] root;
        logic [63:0] quotient;
        logic [63:0] next_root;
        logic [127:0] square;
        integer width;
        integer i;
        begin
            if (x <= 0) begin
                fp_sqrt = 64'sd0;
            end else begin
                n = {64'd0, x};
                n = n << 48;
                width = bit_width128(n);
                root = 64'd1 << ((width + 1) / 2);
                for (i = 0; i < 7; i = i + 1) begin
                    if (root != 0) begin
                        quotient = n / root;
                        next_root = (root + quotient) >> 1;
                        if (next_root < root)
                            root = next_root;
                    end
                end
                square = root * root;
                while (square > n) begin
                    root = root - 1'b1;
                    square = root * root;
                end
                fp_sqrt = root;
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_inv_sqrt(
        input logic signed [63:0] x
    );
        integer msb;
        integer k;
        integer msb_normal;
        integer i;
        logic signed [63:0] xn;
        logic signed [63:0] y;
        logic signed [63:0] y2;
        logic signed [63:0] xy2;
        logic signed [63:0] factor;
        logic signed [127:0] product;
        logic signed [127:0] scaled;
        begin
            if (x <= 0) begin
                fp_inv_sqrt = 64'sd0;
            end else begin
                msb = bit_width64(x) - 1;
                k = (msb - 48) >>> 1;
                xn = k >= 0 ? (x >>> (2 * k)) : (x <<< (-2 * k));
                msb_normal = bit_width64(xn) - 1;
                y = msb_normal == 48 ? FP_ONE : FP_HALF;
                for (i = 0; i < 8; i = i + 1) begin
                    product = y * y;
                    y2 = product >>> 48;
                    product = xn * y2;
                    xy2 = product >>> 48;
                    factor = fp_from_int(3) - xy2;
                    product = y * factor;
                    y = product >>> 49;
                    if (y <= 0)
                        y = 64'sd1;
                end
                if (k >= 0) begin
                    fp_inv_sqrt = y >>> k;
                end else begin
                    scaled = y;
                    scaled = scaled <<< (-k);
                    if (scaled > $signed({64'd0, FP_INT64_MAX}))
                        fp_inv_sqrt = FP_INT64_MAX;
                    else if (scaled < 0)
                        fp_inv_sqrt = 64'sd0;
                    else
                        fp_inv_sqrt = scaled[63:0];
                end
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_exp_dyadic(
        input logic signed [63:0] x,
        input integer k
    );
        logic signed [63:0] value;
        integer i;
        begin
            value = FP_ONE + (x >>> k);
            for (i = 0; i < k; i = i + 1)
                value = fp_mul(value, value);
            fp_exp_dyadic = value;
        end
    endfunction

    function automatic logic signed [63:0] fp_exp(
        input logic signed [63:0] x
    );
        logic signed [63:0] positive;
        begin
            if (x >= 0)
                fp_exp = fp_exp_dyadic(x, 14);
            else begin
                positive = fp_exp_dyadic(-x, 14);
                fp_exp = positive == 0 ? 64'sd0 : fp_div(FP_ONE, positive);
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_safe_exp(
        input logic signed [63:0] x
    );
        logic signed [63:0] bounded;
        logic signed [63:0] ten;
        begin
            ten = fp_from_int(10);
            bounded = x;
            if (bounded > ten)
                bounded = ten;
            if (bounded < -ten)
                fp_safe_exp = 64'sd0;
            else
                fp_safe_exp = fp_exp(bounded);
        end
    endfunction

    function automatic logic signed [63:0] fp_log(
        input logic signed [63:0] x
    );
        localparam logic signed [63:0] LN2 = 64'sd195103586505167;
        integer log2_approx;
        integer i;
        logic signed [63:0] y;
        logic signed [63:0] y_new;
        logic signed [63:0] exponent;
        logic signed [63:0] difference;
        begin
            if (x <= 0) begin
                fp_log = -fp_from_int(50);
            end else begin
                log2_approx = (bit_width64(x) - 1) - 48;
                y = log2_approx * LN2;
                for (i = 0; i < 10; i = i + 1) begin
                    exponent = fp_exp(y);
                    if (exponent != 0) begin
                        y_new = y - FP_ONE + fp_div(x, exponent);
                        difference = fp_abs(y_new - y);
                        if (difference >= 2)
                            y = y_new;
                    end
                end
                fp_log = y;
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_safe_log(
        input logic signed [63:0] x
    );
        logic signed [63:0] bounded;
        begin
            if (x <= 0)
                fp_safe_log = -fp_from_int(50);
            else begin
                bounded = x < 4 ? 64'sd4 : x;
                fp_safe_log = fp_log(bounded);
            end
        end
    endfunction

    function automatic logic signed [63:0] fp_atan_taylor(
        input logic signed [63:0] x,
        input integer max_terms
    );
        logic signed [63:0] x_square;
        logic signed [63:0] term;
        logic signed [63:0] sum;
        logic signed [63:0] contribution;
        integer n;
        begin
            x_square = fp_mul(x, x);
            term = x;
            sum = x;
            for (n = 1; n <= max_terms; n = n + 1) begin
                term = -fp_mul(term, x_square);
                contribution = term / (2 * n + 1);
                if (contribution != 0)
                    sum = sum + contribution;
            end
            fp_atan_taylor = sum;
        end
    endfunction

    function automatic logic signed [63:0] fp_compute_pi();
        logic signed [63:0] atan5;
        logic signed [63:0] atan239;
        begin
            atan5 = fp_atan_taylor(FP_ONE / 5, 40);
            atan239 = fp_atan_taylor(FP_ONE / 239, 15);
            fp_compute_pi = (atan5 <<< 4) - (atan239 <<< 2);
        end
    endfunction

    function automatic logic signed [63:0] fp_atan_pow2(
        input integer index
    );
        begin
            if (index >= 25)
                fp_atan_pow2 = FP_ONE >>> index;
            else
                fp_atan_pow2 = fp_atan_taylor(FP_ONE >>> index, 40);
        end
    endfunction

    function automatic logic signed [63:0] fp_cordic_gain_value();
        logic signed [63:0] k_square;
        logic signed [63:0] factor;
        logic signed [63:0] k_value;
        integer i;
        begin
            k_square = FP_ONE;
            for (i = 0; i < 48; i = i + 1) begin
                factor = FP_ONE + ((2 * i < 63) ?
                    (FP_ONE >>> (2 * i)) : 64'sd0);
                k_square = fp_mul(k_square, factor);
            end
            k_value = fp_sqrt(k_square);
            fp_cordic_gain_value = fp_div(FP_ONE, k_value);
        end
    endfunction

    function automatic logic signed [63:0] fp_cosine(
        input logic signed [63:0] requested_angle
    );
        logic signed [63:0] pi;
        logic signed [63:0] two_pi;
        logic signed [63:0] pi_half;
        logic signed [63:0] angle;
        logic signed [63:0] x;
        logic signed [63:0] y;
        logic signed [63:0] z;
        logic signed [63:0] x_shift;
        logic signed [63:0] y_shift;
        logic signed [63:0] x_next;
        logic signed [63:0] y_next;
        logic signed [63:0] cordic_angle;
        logic negate_cos;
        integer i;
        begin
            pi = fp_compute_pi();
            two_pi = pi <<< 1;
            pi_half = pi >>> 1;
            angle = requested_angle;
            while (angle > pi)
                angle = angle - two_pi;
            while (angle < -pi)
                angle = angle + two_pi;
            negate_cos = 1'b0;
            if (angle > pi_half) begin
                angle = pi - angle;
                negate_cos = 1'b1;
            end else if (angle < -pi_half) begin
                angle = -pi - angle;
                negate_cos = 1'b1;
            end
            x = fp_cordic_gain_value();
            y = 64'sd0;
            z = angle;
            for (i = 0; i < 48; i = i + 1) begin
                x_shift = x >>> i;
                y_shift = y >>> i;
                cordic_angle = i == 0 ? (pi >>> 2) : fp_atan_pow2(i);
                if (z >= 0) begin
                    x_next = x - y_shift;
                    y_next = y + x_shift;
                    z = z - cordic_angle;
                end else begin
                    x_next = x + y_shift;
                    y_next = y - x_shift;
                    z = z + cordic_angle;
                end
                x = x_next;
                y = y_next;
            end
            fp_cosine = negate_cos ? -x : x;
        end
    endfunction

    function automatic logic signed [63:0] trs_round_grid(
        input logic signed [63:0] value,
        input integer dropped
    );
        logic [63:0] quantum;
        logic [63:0] half;
        logic [63:0] magnitude;
        logic [63:0] rounded;
        logic negative;
        begin
            if (dropped <= 0) begin
                trs_round_grid = value;
            end else if (dropped >= 63) begin
                trs_round_grid = 64'sd0;
            end else begin
                quantum = 64'd1 << dropped;
                half = quantum >> 1;
                negative = value < 0;
                magnitude = negative ? (~$unsigned(value) + 1'b1)
                                     : $unsigned(value);
                rounded = ((magnitude + half) / quantum) * quantum;
                if (rounded > 64'h7fff_ffff_ffff_ffff)
                    rounded = 64'h7fff_ffff_ffff_ffff -
                        (64'h7fff_ffff_ffff_ffff % quantum);
                trs_round_grid = negative ? -$signed(rounded)
                                          : $signed(rounded);
            end
        end
    endfunction

    function automatic logic signed [63:0] trs_quantize_code(
        input logic signed [63:0] value,
        input integer fraction_bits,
        input integer container_bits
    );
        integer dropped;
        logic signed [63:0] rounded;
        logic signed [63:0] code;
        logic signed [63:0] upper_limit;
        logic signed [63:0] lower_limit;
        begin
            dropped = 48 - fraction_bits;
            rounded = trs_round_grid(value, dropped);
            code = dropped >= 63 ? 64'sd0 : (rounded >>> dropped);
            if (container_bits < 64) begin
                upper_limit = (64'sd1 <<< (container_bits - 1)) - 1'b1;
                lower_limit = -upper_limit - 1'b1;
                if (code > upper_limit)
                    code = upper_limit;
                if (code < lower_limit)
                    code = lower_limit;
            end
            trs_quantize_code = code;
        end
    endfunction

    function automatic logic signed [63:0] trs_quantize_linear(
        input logic signed [63:0] value,
        input integer fraction_bits,
        input integer container_bits
    );
        integer dropped;
        logic signed [63:0] code;
        begin
            dropped = 48 - fraction_bits;
            code = trs_quantize_code(value, fraction_bits, container_bits);
            trs_quantize_linear = dropped >= 63 ? 64'sd0
                                                : (code <<< dropped);
        end
    endfunction

    function automatic logic [63:0] fnv_byte(
        input logic [63:0] hash,
        input logic [7:0] value
    );
        begin
            fnv_byte = (hash ^ value) * FNV_PRIME;
        end
    endfunction

    function automatic logic [63:0] fnv_u32(
        input logic [63:0] initial_hash,
        input logic [31:0] value
    );
        logic [63:0] hash;
        logic [31:0] remaining;
        integer byte_index;
        begin
            hash = initial_hash;
            remaining = value;
            for (byte_index = 0; byte_index < 4; byte_index = byte_index + 1) begin
                hash = fnv_byte(hash, remaining[7:0]);
                remaining = remaining >> 8;
            end
            fnv_u32 = hash;
        end
    endfunction

    function automatic logic [63:0] fnv_u64(
        input logic [63:0] initial_hash,
        input logic [63:0] value
    );
        logic [63:0] hash;
        logic [63:0] remaining;
        integer byte_index;
        begin
            hash = initial_hash;
            remaining = value;
            for (byte_index = 0; byte_index < 8; byte_index = byte_index + 1) begin
                hash = fnv_byte(hash, remaining[7:0]);
                remaining = remaining >> 8;
            end
            fnv_u64 = hash;
        end
    endfunction
endpackage

`default_nettype wire
