// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#define FNV_OFFSET UINT64_C(14695981039346656037)
#define FNV_PRIME UINT64_C(1099511628211)

static uint64_t state = UINT64_C(0x94d049bb133111eb);

static uint64_t next_u64(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static int64_t bits_to_i64(uint64_t value) {
    union { uint64_t u; int64_t s; } converted = { .u = value };
    return converted.s;
}

static uint64_t fnv_byte(uint64_t hash, uint8_t byte) {
    return (hash ^ byte) * FNV_PRIME;
}

static uint64_t fnv_word(uint64_t hash, uint64_t word) {
    for (int byte = 0; byte < 8; ++byte) {
        hash = fnv_byte(hash, (uint8_t)word);
        word >>= 8;
    }
    return hash;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s OUTPUT\n", argv[0]);
        return 2;
    }
    FILE *stream = fopen(argv[1], "wb");
    if (!stream) return 1;
    static const int64_t edge[] = {
        INT64_MIN, INT64_MIN + 1, -INT64_C(281474976710657), -4097,
        -4096, -33, -32, -31, -1, 0, 1, 31, 32, 33, 4095, 4096,
        INT64_C(281474976710655), INT64_MAX - 1, INT64_MAX,
    };
    const size_t count = sizeof edge / sizeof edge[0];
    for (size_t i = 0; i < count; ++i) {
        const uint64_t a = (uint64_t)edge[i];
        fprintf(stream, "NEG %" PRId64 " %" PRId64 "\n",
                edge[i], bits_to_i64(UINT64_C(0) - a));
        fprintf(stream, "D32 %" PRId64 " %" PRId64 "\n",
                edge[i], edge[i] / 32);
        for (unsigned shift = 0; shift < 64; shift += 7) {
            fprintf(stream, "SHL %" PRId64 " %u %" PRId64 "\n",
                    edge[i], shift, bits_to_i64(a << shift));
            fprintf(stream, "ASR %" PRId64 " %u %" PRId64 "\n",
                    edge[i], shift, edge[i] >> shift);
        }
        for (size_t j = 0; j < count; ++j) {
            const uint64_t b = (uint64_t)edge[j];
            fprintf(stream, "ADD %" PRId64 " %" PRId64 " %" PRId64 "\n",
                    edge[i], edge[j], bits_to_i64(a + b));
            fprintf(stream, "SUB %" PRId64 " %" PRId64 " %" PRId64 "\n",
                    edge[i], edge[j], bits_to_i64(a - b));
        }
    }
    for (int i = 0; i < 1024; ++i) {
        const uint64_t a = next_u64();
        const uint64_t b = next_u64();
        const unsigned shift = (unsigned)(next_u64() & 63U);
        const int64_t sa = bits_to_i64(a);
        const int64_t sb = bits_to_i64(b);
        fprintf(stream, "ADD %" PRId64 " %" PRId64 " %" PRId64 "\n",
                sa, sb, bits_to_i64(a + b));
        fprintf(stream, "SUB %" PRId64 " %" PRId64 " %" PRId64 "\n",
                sa, sb, bits_to_i64(a - b));
        fprintf(stream, "NEG %" PRId64 " %" PRId64 "\n",
                sa, bits_to_i64(UINT64_C(0) - a));
        fprintf(stream, "SHL %" PRId64 " %u %" PRId64 "\n",
                sa, shift, bits_to_i64(a << shift));
        fprintf(stream, "ASR %" PRId64 " %u %" PRId64 "\n",
                sa, shift, sa >> shift);
        fprintf(stream, "D32 %" PRId64 " %" PRId64 "\n", sa, sa / 32);
        fprintf(stream, "FNV %" PRIu64 " %u %" PRIu64 "\n",
                b, (unsigned)(uint8_t)a, fnv_byte(b, (uint8_t)a));
        fprintf(stream, "FWORD %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                FNV_OFFSET, a, fnv_word(FNV_OFFSET, a));
    }
    return fclose(stream) == 0 ? 0 : 1;
}
