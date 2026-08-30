// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vtraining_signed_divider.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

static uint64_t parse_hex(const std::string &text) {
    return std::stoull(text, nullptr, 16);
}

static void tick(Vtraining_signed_divider &top) {
    top.clk = 0;
    top.eval();
    top.clk = 1;
    top.eval();
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s training_math_vectors.txt\n", argv[0]);
        return 2;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("cannot open vector file");
        Vtraining_signed_divider top;
        top.clk = 0;
        top.rst_n = 0;
        top.req_valid = 0;
        top.req_fraction_bits = 48;
        top.rsp_ready = 1;
        tick(top);
        tick(top);
        top.rst_n = 1;

        std::string line;
        uint64_t count = 0;
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            std::istringstream fields(line);
            std::string name, a, b, expected;
            fields >> name >> a >> b >> expected;
            if (name != "div") continue;

            top.req_numerator = parse_hex(a);
            top.req_denominator = parse_hex(b);
            top.req_valid = 1;
            while (!top.req_ready) tick(top);
            tick(top);
            top.req_valid = 0;
            uint64_t cycles = 0;
            while (!top.rsp_valid && cycles++ < 200) tick(top);
            if (!top.rsp_valid)
                throw std::runtime_error("divider response timeout");
            const uint64_t wanted = parse_hex(expected);
            if (top.rsp_result != wanted) {
                std::fprintf(stderr,
                    "TRAINING_DIVIDER=FAIL vector=%llu a=%s b=%s "
                    "expected=%016llx actual=%016llx\n",
                    static_cast<unsigned long long>(count), a.c_str(), b.c_str(),
                    static_cast<unsigned long long>(wanted),
                    static_cast<unsigned long long>(top.rsp_result));
                return 1;
            }
            tick(top);
            ++count;
        }
        std::printf("TRAINING_DIVIDER=PASS vectors=%llu\n",
            static_cast<unsigned long long>(count));
        return count == 0 ? 1 : 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "TRAINING_DIVIDER=FAIL %s\n", error.what());
        return 1;
    }
}
