// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vtraining_math_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

static uint64_t parse_hex(const std::string &text) {
    if (text.size() != 16)
        throw std::runtime_error("expected a 16-digit hexadecimal field");
    std::size_t consumed = 0;
    const uint64_t value = std::stoull(text, &consumed, 16);
    if (consumed != text.size())
        throw std::runtime_error("invalid hexadecimal field " + text);
    return value;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s training_math_vectors.txt\n", argv[0]);
        return 2;
    }
    const std::unordered_map<std::string, unsigned> operations = {
        {"mul", 0}, {"div", 1}, {"sqrt_fast", 2}, {"sqrt", 3},
        {"inv_sqrt", 4}, {"safe_exp", 5}, {"safe_log", 6},
        {"cosine", 7}, {"pi", 8}, {"cordic_gain", 9},
        {"round_p", 10}, {"quant_p", 11}, {"quant_g", 12},
        {"quant_m", 13}, {"quant_v", 14},
        {"abs", 15}, {"from_int", 16}, {"bit_width64", 17},
        {"bit_width128", 18}, {"exp", 19}, {"log", 20},
        {"exp_dyadic", 21}, {"atan_taylor", 22}, {"atan_pow2", 23},
    };
    try {
        std::ifstream file;
        std::istream *input = &std::cin;
        if (std::string(argv[1]) != "-") {
            file.open(argv[1]);
            if (!file) throw std::runtime_error("cannot open vector file");
            input = &file;
        }
        Vtraining_math_top top;
        std::string line;
        uint64_t count = 0;
        uint64_t line_number = 0;
        while (std::getline(*input, line)) {
            ++line_number;
            if (line.empty()) continue;
            std::istringstream fields(line);
            std::string name, a, b, expected;
            std::string trailing;
            if (!(fields >> name >> a >> b >> expected) ||
                (fields >> trailing)) {
                throw std::runtime_error(
                    "malformed vector line " + std::to_string(line_number));
            }
            const auto found = operations.find(name);
            if (found == operations.end())
                throw std::runtime_error("unknown operation " + name);
            top.operation = found->second;
            top.operand_a = parse_hex(a);
            top.operand_b = parse_hex(b);
            top.eval();
            const uint64_t wanted = parse_hex(expected);
            if (top.result != wanted) {
                std::fprintf(stderr,
                    "TRAINING_MATH=FAIL vector=%llu op=%s a=%s b=%s "
                    "expected=%016llx actual=%016llx\n",
                    static_cast<unsigned long long>(count), name.c_str(),
                    a.c_str(), b.c_str(),
                    static_cast<unsigned long long>(wanted),
                    static_cast<unsigned long long>(top.result));
                return 1;
            }
            ++count;
        }
        std::printf("TRAINING_MATH=PASS vectors=%llu\n",
                    static_cast<unsigned long long>(count));
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "TRAINING_MATH=FAIL %s\n", error.what());
        return 1;
    }
}
