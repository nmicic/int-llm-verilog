// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t state = UINT64_C(0xd1b54a32d192ed03);

static uint64_t next_u64(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static int64_t packed_mul(int64_t activation, int16_t code) {
    __int128 product = (__int128)activation * (__int128)code;
    return (int64_t)(uint64_t)(product >> 12);
}

static void emit(FILE *stream, int64_t activation, int16_t code) {
    fprintf(stream, "PMUL %" PRId64 " %" PRId16 " %" PRId64 "\n",
            activation, code, packed_mul(activation, code));
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s OUTPUT\n", argv[0]);
        return 2;
    }
    FILE *stream = fopen(argv[1], "wb");
    if (!stream) {
        perror(argv[1]);
        return 1;
    }
    static const int64_t activations[] = {
        INT64_MIN, INT64_MIN + 1, -INT64_C(0x4000000000000001),
        -INT64_C(281474976710657), -INT64_C(281474976710656),
        -INT64_C(281474976710655), -4097, -4096, -4095, -1, 0, 1,
        4095, 4096, 4097, INT64_C(281474976710655),
        INT64_C(281474976710656), INT64_C(281474976710657),
        INT64_C(0x4000000000000001), INT64_MAX,
    };
    static const int16_t codes[] = {
        INT16_MIN, -4097, -4096, -4095, -1, 0, 1, 4095, 4096, 4097,
        INT16_MAX,
    };
    for (size_t i = 0; i < sizeof activations / sizeof activations[0]; ++i)
        for (size_t j = 0; j < sizeof codes / sizeof codes[0]; ++j)
            emit(stream, activations[i], codes[j]);
    for (int i = 0; i < 2048; ++i)
        emit(stream, (int64_t)next_u64(), (int16_t)next_u64());
    if (fclose(stream) != 0) return 1;
    return 0;
}
