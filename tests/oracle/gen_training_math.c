// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define FP_MATH_INT128_ALIASES
#include "../../reference/fp_math.h"
#define MGPT_TRAIN_STATE
#include "../../reference/training/src/train_state.h"

static FILE *output_stream;

#define ARRAY_COUNT(values) (sizeof(values) / sizeof((values)[0]))

static void emit_binary(const char *op, int64_t a, int64_t b, int64_t value) {
    fprintf(output_stream,
            "%s\t%016" PRIx64 "\t%016" PRIx64 "\t%016" PRIx64 "\n",
            op, (uint64_t)a, (uint64_t)b, (uint64_t)value);
}

static void emit_unary(const char *op, int64_t a, int64_t value) {
    emit_binary(op, a, 0, value);
}

static int64_t reference_bit_width64(uint64_t value) {
    return fp_w_bits(fp_w_from_u64(value));
}

static int64_t reference_bit_width128(uint64_t high, uint64_t low) {
    fp_w128 value = fp_w_shl(fp_w_from_u64(high), 64);
    value = fp_w_add(value, fp_w_from_u64(low));
    return fp_w_bits(value);
}

static int64_t quantize_reference(int which, int64_t value) {
    if (trs_configure("p=12/16,g=2/8,m=24/32,v=30/32") != 0) {
        fprintf(stderr, "internal error: fixed training-state configuration failed\n");
        exit(1);
    }
    return trs_store(which, value);
}

static void emit_quantizer_boundaries(void) {
    struct quantizer {
        const char *operation;
        int which;
        int fraction_bits;
        int container_bits;
    };
    static const struct quantizer quantizers[] = {
        {"quant_g", TRS_ARRAY_G, 2, 8},
        {"quant_m", TRS_ARRAY_M, 24, 32},
        {"quant_v", TRS_ARRAY_V, 30, 32},
        {"quant_p", TRS_ARRAY_P, 12, 16},
    };

    for (size_t i = 0; i < ARRAY_COUNT(quantizers); i++) {
        const struct quantizer *quantizer = &quantizers[i];
        const int dropped = 48 - quantizer->fraction_bits;
        const int64_t quantum = INT64_C(1) << dropped;
        const int64_t half = quantum >> 1;
        const int64_t maximum_code =
            (INT64_C(1) << (quantizer->container_bits - 1)) - 1;
        const int64_t minimum_code =
            -(INT64_C(1) << (quantizer->container_bits - 1));
        const int64_t maximum = maximum_code * quantum;
        const int64_t minimum = minimum_code * quantum;
        const int64_t positive_saturation = maximum + half;
        const int64_t negative_saturation = minimum - half;
        const int64_t values[] = {
            INT64_C(0), INT64_C(1), -INT64_C(1),
            half - 1, half, half + 1,
            -(half - 1), -half, -(half + 1),
            quantum - 1, quantum, quantum + 1,
            -quantum - 1, -quantum, -quantum + 1,
            quantum + half - 1, quantum + half, quantum + half + 1,
            -(quantum + half - 1), -(quantum + half),
            -(quantum + half + 1),
            maximum - 1, maximum, maximum + 1,
            minimum - 1, minimum, minimum + 1,
            positive_saturation - 1, positive_saturation,
            positive_saturation + 1,
            negative_saturation - 1, negative_saturation,
            negative_saturation + 1,
            INT64_MAX, INT64_MIN,
        };

        for (size_t j = 0; j < ARRAY_COUNT(values); j++) {
            const int64_t value = values[j];
            emit_unary(quantizer->operation, value,
                       quantize_reference(quantizer->which, value));
        }
    }
}

static void emit_direct_function_vectors(void) {
    static const int64_t abs_values[] = {
        INT64_MIN, -FP_ONE, -INT64_C(1), INT64_C(0), INT64_C(1),
        FP_ONE, INT64_MAX,
    };
    static const int from_int_values[] = {
        INT32_MIN, -32769, -32768, -32767, -1, 0, 1,
        32766, 32767, 32768, INT32_MAX,
    };
    static const uint64_t width64_values[] = {
        UINT64_C(0), UINT64_C(1), UINT64_C(2), UINT64_C(3), UINT64_C(4),
        (UINT64_C(1) << 47) - 1, UINT64_C(1) << 47,
        (UINT64_C(1) << 47) + 1,
        (UINT64_C(1) << 48) - 1, UINT64_C(1) << 48,
        (UINT64_C(1) << 48) + 1,
        (UINT64_C(1) << 62) - 1, UINT64_C(1) << 62,
        (UINT64_C(1) << 62) + 1,
        (UINT64_C(1) << 63) - 1, UINT64_C(1) << 63,
        (UINT64_C(1) << 63) + 1, UINT64_MAX,
    };
    struct wide_value {
        uint64_t high;
        uint64_t low;
    };
    static const struct wide_value width128_values[] = {
        {UINT64_C(0), UINT64_C(0)},
        {UINT64_C(0), UINT64_C(1)},
        {UINT64_C(0), UINT64_C(2)},
        {UINT64_C(0), UINT64_C(3)},
        {UINT64_C(0), (UINT64_C(1) << 47) - 1},
        {UINT64_C(0), UINT64_C(1) << 47},
        {UINT64_C(0), (UINT64_C(1) << 47) + 1},
        {UINT64_C(0), (UINT64_C(1) << 63) - 1},
        {UINT64_C(0), UINT64_C(1) << 63},
        {UINT64_C(0), (UINT64_C(1) << 63) + 1},
        {UINT64_C(0), UINT64_MAX},
        {UINT64_C(1), UINT64_C(0)},
        {UINT64_C(1), UINT64_MAX},
        {UINT64_C(2), UINT64_C(0)},
        {(UINT64_C(1) << 47) - 1, UINT64_MAX},
        {UINT64_C(1) << 47, UINT64_C(0)},
        {(UINT64_C(1) << 63) - 1, UINT64_MAX},
        {UINT64_C(1) << 63, UINT64_C(0)},
        {UINT64_MAX, UINT64_MAX},
    };
    static const int64_t exp_values[] = {
        INT64_MIN, -FP_ONE * 10, -FP_ONE - 1, -FP_ONE,
        -INT64_C(1), INT64_C(0), INT64_C(1), FP_ONE,
        FP_ONE + 1, FP_ONE * 10, INT64_MAX,
    };
    static const int64_t log_values[] = {
        INT64_MIN, -FP_ONE, -INT64_C(1), INT64_C(0), INT64_C(1),
        INT64_C(2), INT64_C(3), INT64_C(4), INT64_C(5),
        FP_HALF - 1, FP_HALF, FP_HALF + 1,
        FP_ONE - 1, FP_ONE, FP_ONE + 1,
        FP_ONE * 2 - 1, FP_ONE * 2, FP_ONE * 2 + 1, INT64_MAX,
    };
    static const int64_t dyadic_values[] = {
        INT64_MIN, -FP_ONE, -FP_HALF, -INT64_C(1), INT64_C(0),
        INT64_C(1), FP_HALF, FP_ONE, INT64_MAX,
    };
    static const int dyadic_rounds[] = {0, 1, 2, 14, 24, 25};
    struct atan_case {
        int64_t value;
        int terms;
    };
    static const struct atan_case atan_cases[] = {
        {INT64_C(0), 0}, {INT64_C(1), 0}, {-INT64_C(1), 0},
        {INT64_C(1), 1}, {-INT64_C(1), 1},
        {FP_ONE / 239, 15}, {-(FP_ONE / 239), 15},
        {FP_ONE / 5, 40}, {-(FP_ONE / 5), 40},
        {FP_HALF - 1, 40}, {FP_HALF, 40}, {FP_HALF + 1, 40},
        {-FP_HALF + 1, 40}, {-FP_HALF, 40}, {-FP_HALF - 1, 40},
        {FP_ONE, 40}, {-FP_ONE, 40},
    };
    static const int atan_pow2_indices[] = {
        0, 1, 2, 23, 24, 25, 26, 47, 48, 49, 62,
    };

    for (size_t i = 0; i < ARRAY_COUNT(abs_values); i++)
        emit_unary("abs", abs_values[i], fp_abs(abs_values[i]));

    for (size_t i = 0; i < ARRAY_COUNT(from_int_values); i++) {
        const int value = from_int_values[i];
        emit_unary("from_int", value, fp_from_int(value));
    }

    for (size_t i = 0; i < ARRAY_COUNT(width64_values); i++) {
        const uint64_t value = width64_values[i];
        emit_unary("bit_width64", (int64_t)value,
                   reference_bit_width64(value));
    }

    for (size_t i = 0; i < ARRAY_COUNT(width128_values); i++) {
        const uint64_t high = width128_values[i].high;
        const uint64_t low = width128_values[i].low;
        emit_binary("bit_width128", (int64_t)high, (int64_t)low,
                    reference_bit_width128(high, low));
    }

    for (size_t i = 0; i < ARRAY_COUNT(exp_values); i++)
        emit_unary("exp", exp_values[i], fp_exp(exp_values[i]));

    for (size_t i = 0; i < ARRAY_COUNT(log_values); i++)
        emit_unary("log", log_values[i], fp_log(log_values[i]));

    for (size_t i = 0; i < ARRAY_COUNT(dyadic_rounds); i++) {
        const int rounds = dyadic_rounds[i];
        for (size_t j = 0; j < ARRAY_COUNT(dyadic_values); j++) {
            const int64_t value = dyadic_values[j];
            emit_binary("exp_dyadic", value, rounds,
                        fp_exp_dyadic(value, rounds));
        }
    }

    for (size_t i = 0; i < ARRAY_COUNT(atan_cases); i++) {
        emit_binary("atan_taylor", atan_cases[i].value, atan_cases[i].terms,
                    fp_atan_taylor(atan_cases[i].value,
                                   atan_cases[i].terms));
    }

    for (size_t i = 0; i < ARRAY_COUNT(atan_pow2_indices); i++) {
        const int index = atan_pow2_indices[i];
        emit_unary("atan_pow2", index, fp_atan_pow2(index));
    }
}

static void emit_rounding_boundaries(void) {
    const int64_t quantum = INT64_C(1) << 36;
    const int64_t half = quantum >> 1;
    const int64_t maximum =
        INT64_MAX - (INT64_MAX % quantum);
    const int64_t values[] = {
        INT64_C(0), INT64_C(1), -INT64_C(1),
        half - 1, half, half + 1,
        -(half - 1), -half, -(half + 1),
        quantum - 1, quantum, quantum + 1,
        -quantum - 1, -quantum, -quantum + 1,
        quantum + half - 1, quantum + half, quantum + half + 1,
        -(quantum + half - 1), -(quantum + half),
        -(quantum + half + 1),
        maximum - 1, maximum, maximum + 1,
        -maximum - 1, -maximum, -maximum + 1,
        INT64_MAX, INT64_MIN,
    };

    for (size_t i = 0; i < ARRAY_COUNT(values); i++)
        emit_unary("round_p", values[i], trs_round_grid(values[i], 36));
}

static void emit_remaining_boundaries(void) {
    struct binary_case {
        int64_t a;
        int64_t b;
    };
    static const struct binary_case multiply_cases[] = {
        {INT64_C(0), INT64_C(0)},
        {INT64_C(0), INT64_MAX},
        {INT64_C(1), INT64_C(1)},
        {INT64_C(1), -INT64_C(1)},
        {-INT64_C(1), -INT64_C(1)},
        {INT64_C(1), FP_HALF},
        {-INT64_C(1), FP_HALF},
        {FP_ONE, FP_ONE},
        {FP_ONE, -FP_ONE},
        {-FP_ONE, -FP_ONE},
        {FP_ONE - 1, FP_ONE + 1},
        {INT64_MAX, FP_ONE},
        {INT64_MIN, FP_ONE},
        {INT64_MIN, -FP_ONE},
        {INT64_MAX, FP_ONE + 1},
    };
    static const int64_t root_values[] = {
        INT64_MIN, -FP_ONE, -INT64_C(1), INT64_C(0), INT64_C(1),
        INT64_C(2), INT64_C(3), INT64_C(4),
        (INT64_C(1) << 18) - 1, INT64_C(1) << 18,
        (INT64_C(1) << 18) + 1,
        FP_ONE / 16, FP_ONE / 4, FP_ONE,
        FP_ONE * 4, FP_ONE * 9, FP_ONE * 16,
        FP_ONE * INT64_C(32761), INT64_MAX - 1, INT64_MAX,
    };
    const int64_t ten = fp_from_int(10);
    const int64_t safe_exp_values[] = {
        INT64_MIN, -ten - 1, -ten, -ten + 1,
        -INT64_C(1), INT64_C(0), INT64_C(1),
        ten - 1, ten, ten + 1, INT64_MAX,
    };
    static const int64_t safe_log_values[] = {
        INT64_MIN, -FP_ONE, -INT64_C(1), INT64_C(0),
        INT64_C(1), INT64_C(2), INT64_C(3), INT64_C(4), INT64_C(5),
        FP_ONE - 1, FP_ONE, FP_ONE + 1, INT64_MAX,
    };
    const int64_t pi_half = FP_PI >> 1;
    const int64_t two_pi = FP_PI << 1;
    const int64_t cosine_values[] = {
        -two_pi - 1, -two_pi, -two_pi + 1,
        -FP_PI - 1, -FP_PI, -FP_PI + 1,
        -pi_half - 1, -pi_half, -pi_half + 1,
        -INT64_C(1), INT64_C(0), INT64_C(1),
        pi_half - 1, pi_half, pi_half + 1,
        FP_PI - 1, FP_PI, FP_PI + 1,
        two_pi - 1, two_pi, two_pi + 1,
    };

    for (size_t i = 0; i < ARRAY_COUNT(multiply_cases); i++) {
        emit_binary("mul", multiply_cases[i].a, multiply_cases[i].b,
                    fp_mul(multiply_cases[i].a, multiply_cases[i].b));
    }

    for (size_t i = 0; i < ARRAY_COUNT(root_values); i++) {
        const int64_t value = root_values[i];
        emit_unary("sqrt_fast", value, fp_sqrt_fast(value));
        emit_unary("sqrt", value, fp_sqrt(value));
        emit_unary("inv_sqrt", value, fp_inv_sqrt(value));
    }

    for (size_t i = 0; i < ARRAY_COUNT(safe_exp_values); i++)
        emit_unary("safe_exp", safe_exp_values[i],
                   fp_safe_exp(safe_exp_values[i]));

    for (size_t i = 0; i < ARRAY_COUNT(safe_log_values); i++)
        emit_unary("safe_log", safe_log_values[i],
                   fp_safe_log(safe_log_values[i]));

    for (size_t i = 0; i < ARRAY_COUNT(cosine_values); i++) {
        int64_t cosine;
        int64_t sine;
        fp_sincos(cosine_values[i], &cosine, &sine);
        emit_unary("cosine", cosine_values[i], cosine);
    }
}

int main(int argc, char **argv) {
    static const int64_t values[] = {
        INT64_C(0), INT64_C(1), INT64_C(4), FP_ONE / 100000000,
        FP_ONE / 100000, FP_ONE / 2, FP_ONE, FP_ONE * 2,
        FP_ONE * 8, FP_ONE * 10, -FP_ONE / 2, -FP_ONE * 10,
        INT64_C(0x0000123456789abc), -INT64_C(0x0000123456789abc)
    };
    static const int64_t divisors[] = {
        FP_ONE, FP_ONE / 3, -FP_ONE / 7, INT64_C(2814749)
    };

    if (argc > 2) {
        fprintf(stderr, "usage: %s [output.txt]\n", argv[0]);
        return 2;
    }
    output_stream = stdout;
    if (argc == 2) {
        output_stream = fopen(argv[1], "wb");
        if (output_stream == NULL) {
            perror(argv[1]);
            return 1;
        }
    }

    fp_math_init();
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        int64_t a = values[i];
        emit_binary("mul", a, divisors[i % 4],
                    fp_mul(a, divisors[i % 4]));
        if (divisors[i % 4] != 0)
            emit_binary("div", a, divisors[i % 4],
                        fp_div(a, divisors[i % 4]));
        emit_unary("sqrt_fast", a, fp_sqrt_fast(a));
        emit_unary("sqrt", a, fp_sqrt(a));
        emit_unary("inv_sqrt", a, fp_inv_sqrt(a));
        emit_unary("safe_exp", a, fp_safe_exp(a));
        emit_unary("safe_log", a, fp_safe_log(a));
        int64_t cosine, sine;
        fp_sincos(a, &cosine, &sine);
        emit_unary("cosine", a, cosine);
        emit_unary("round_p", a, trs_round_grid(a, 36));
        trs_configure("p=12/16,g=2/8,m=24/32,v=30/32");
        emit_unary("quant_p", a, trs_store(TRS_ARRAY_P, a));
        trs_configure("p=12/16,g=2/8,m=24/32,v=30/32");
        emit_unary("quant_g", a, trs_store(TRS_ARRAY_G, a));
        trs_configure("p=12/16,g=2/8,m=24/32,v=30/32");
        emit_unary("quant_m", a, trs_store(TRS_ARRAY_M, a));
        trs_configure("p=12/16,g=2/8,m=24/32,v=30/32");
        emit_unary("quant_v", a, trs_store(TRS_ARRAY_V, a));
    }
    emit_unary("pi", 0, FP_PI);
    emit_unary("cordic_gain", 0, fp_cordic_gain);
    static const int64_t halfway[] = {
        (INT64_C(1) << 35) - 1, INT64_C(1) << 35,
        (INT64_C(1) << 35) + 1,
        -((INT64_C(1) << 35) - 1), -(INT64_C(1) << 35),
        -((INT64_C(1) << 35) + 1),
        INT64_MAX, INT64_MIN
    };
    for (size_t i = 0; i < sizeof(halfway) / sizeof(halfway[0]); i++) {
        int64_t a = halfway[i];
        emit_unary("round_p", a, trs_round_grid(a, 36));
        trs_configure("p=12/16");
        emit_unary("quant_p", a, trs_store(TRS_ARRAY_P, a));
    }
    emit_quantizer_boundaries();
    emit_direct_function_vectors();
    emit_rounding_boundaries();
    emit_remaining_boundaries();
    if (output_stream != stdout && fclose(output_stream) != 0) {
        perror(argv[1]);
        return 1;
    }
    return 0;
}
