// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vprimitives_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr std::uint8_t kMath = 0;
constexpr std::uint8_t kInteger = 1;
constexpr std::uint8_t kFnv = 2;

std::uint64_t bits(std::int64_t value) {
    return static_cast<std::uint64_t>(value);
}

class PrimitiveHarness {
  public:
    PrimitiveHarness() {
        dut_.clk = 0;
        dut_.rst_n = 0;
        dut_.req_valid = 0;
        dut_.req_unit = 0;
        dut_.req_op = 0;
        dut_.req_a = 0;
        dut_.req_b = 0;
        dut_.req_shift = 0;
        dut_.req_byte = 0;
        dut_.rsp_ready = 0;
        for (int i = 0; i < 4; ++i) tick();
        dut_.rst_n = 1;
        for (int i = 0; i < 2; ++i) tick();
    }

    std::pair<std::uint64_t, std::uint64_t> transact(
        std::uint8_t unit, std::uint8_t operation, std::uint64_t a,
        std::uint64_t b = 0, std::uint8_t shift = 0,
        std::uint8_t byte = 0) {
        dut_.req_valid = 1;
        dut_.req_unit = unit;
        dut_.req_op = operation;
        dut_.req_a = a;
        dut_.req_b = b;
        dut_.req_shift = shift;
        dut_.req_byte = byte;
        bool accepted = false;
        const std::uint64_t start_cycle = cycles_;
        for (;;) {
            const Observation observation = tick();
            if (observation.request_transfer) {
                if (accepted) fail("request transferred twice");
                accepted = true;
                dut_.req_valid = 0;
            }
            if (observation.response_transfer) {
                if (!accepted) fail("response preceded request acceptance");
                return {observation.result, observation.aux};
            }
            if (cycles_ - start_cycle > 20000) fail("primitive transaction timed out");
        }
    }

    std::uint64_t cycles() const { return cycles_; }

  private:
    struct Observation {
        bool request_transfer;
        bool response_transfer;
        std::uint64_t result;
        std::uint64_t aux;
    };

    Observation tick() {
        dut_.rsp_ready = (next_random() & 3U) != 0U;
        dut_.clk = 0;
        dut_.eval();
        const bool request_transfer = dut_.req_valid && dut_.req_ready;
        const bool response_transfer = dut_.rsp_valid && dut_.rsp_ready;
        const std::uint64_t result = dut_.rsp_result;
        const std::uint64_t aux = dut_.rsp_aux;
        if (dut_.rsp_valid && !dut_.rsp_ready) {
            if (response_stalled_ &&
                (result != stalled_result_ || aux != stalled_aux_))
                fail("primitive response changed while stalled");
            response_stalled_ = true;
            stalled_result_ = result;
            stalled_aux_ = aux;
        } else {
            response_stalled_ = false;
        }
        dut_.clk = 1;
        dut_.eval();
        ++cycles_;
        return {request_transfer, response_transfer, result, aux};
    }

    std::uint64_t next_random() {
        random_ ^= random_ << 13;
        random_ ^= random_ >> 7;
        random_ ^= random_ << 17;
        return random_;
    }

    [[noreturn]] static void fail(const std::string& message) {
        throw std::runtime_error(message);
    }

    Vprimitives_top dut_;
    std::uint64_t random_ = UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t cycles_ = 0;
    bool response_stalled_ = false;
    std::uint64_t stalled_result_ = 0;
    std::uint64_t stalled_aux_ = 0;
};

[[noreturn]] void mismatch(const std::string& source, std::uint64_t record,
                           std::uint64_t actual, std::uint64_t expected) {
    std::fprintf(stderr,
                 "%s record %llu: actual=%016llx expected=%016llx\n",
                 source.c_str(), static_cast<unsigned long long>(record),
                 static_cast<unsigned long long>(actual),
                 static_cast<unsigned long long>(expected));
    std::exit(1);
}

std::uint64_t run_reference_vectors(PrimitiveHarness& harness,
                                    const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open " + path);
    std::string tag;
    std::uint64_t records = 0;
    while (stream >> tag) {
        ++records;
        if (tag == "MUL") {
            std::int64_t a, b, expected;
            stream >> a >> b >> expected;
            const auto actual = harness.transact(kMath, 1, bits(a), bits(b)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "DIV1") {
            std::int64_t denominator, expected;
            stream >> denominator >> expected;
            const auto actual = harness.transact(kMath, 2, bits(denominator)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "EXP") {
            std::int64_t value, expected;
            stream >> value >> expected;
            const auto actual = harness.transact(kMath, 3, bits(value)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "ISQ") {
            std::int64_t value, expected;
            stream >> value >> expected;
            const auto actual = harness.transact(kMath, 4, bits(value)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "RNG") {
            std::uint64_t before, expected_next;
            std::int64_t expected_uniform;
            stream >> before >> expected_next >> expected_uniform;
            const auto actual = harness.transact(kInteger, 5, before);
            if (actual.first != expected_next)
                mismatch(path, records, actual.first, expected_next);
            if (actual.second != bits(expected_uniform))
                mismatch(path + " uniform", records, actual.second,
                         bits(expected_uniform));
        } else {
            throw std::runtime_error("unknown vector tag " + tag);
        }
        if (!stream) throw std::runtime_error("malformed record in " + path);
    }
    return records;
}

std::uint64_t run_packed_vectors(PrimitiveHarness& harness,
                                 const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open " + path);
    std::uint64_t records = 0;
    std::string tag;
    std::int64_t activation, code, expected;
    while (stream >> tag >> activation >> code >> expected) {
        ++records;
        if (tag != "PMUL") throw std::runtime_error("bad packed vector tag");
        const auto actual = harness.transact(kMath, 0, bits(activation), bits(code)).first;
        if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
    }
    if (!stream.eof()) throw std::runtime_error("malformed record in " + path);
    return records;
}

std::uint64_t run_integer_vectors(PrimitiveHarness& harness,
                                  const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open " + path);
    std::string tag;
    std::uint64_t records = 0;
    while (stream >> tag) {
        ++records;
        if (tag == "ADD" || tag == "SUB") {
            std::int64_t a, b, expected;
            stream >> a >> b >> expected;
            const std::uint8_t operation = tag == "ADD" ? 0 : 1;
            const auto actual = harness.transact(kInteger, operation,
                                                 bits(a), bits(b)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "NEG" || tag == "D32") {
            std::int64_t a, expected;
            stream >> a >> expected;
            const std::uint8_t operation = tag == "NEG" ? 2 : 5;
            const std::uint8_t unit = tag == "NEG" ? kInteger : kMath;
            const auto actual = harness.transact(unit, operation, bits(a)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "SHL" || tag == "ASR") {
            std::int64_t a, expected;
            unsigned shift;
            stream >> a >> shift >> expected;
            const std::uint8_t operation = tag == "SHL" ? 3 : 4;
            const auto actual = harness.transact(kInteger, operation, bits(a), 0,
                                                 static_cast<std::uint8_t>(shift)).first;
            if (actual != bits(expected)) mismatch(path, records, actual, bits(expected));
        } else if (tag == "FNV") {
            std::uint64_t hash, expected;
            unsigned byte;
            stream >> hash >> byte >> expected;
            const auto actual = harness.transact(kFnv, 0, hash, 0, 0,
                                                 static_cast<std::uint8_t>(byte)).first;
            if (actual != expected) mismatch(path, records, actual, expected);
        } else if (tag == "FWORD") {
            std::uint64_t hash, word, expected;
            stream >> hash >> word >> expected;
            for (unsigned byte = 0; byte < 8; ++byte) {
                hash = harness.transact(kFnv, 0, hash, 0, 0,
                    static_cast<std::uint8_t>(word)).first;
                word >>= 8;
            }
            if (hash != expected) mismatch(path, records, hash, expected);
        } else {
            throw std::runtime_error("unknown integer vector tag " + tag);
        }
        if (!stream) throw std::runtime_error("malformed record in " + path);
    }
    return records;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc != 4) {
        std::fprintf(stderr,
            "usage: %s reference/vectors.txt packed_mul.txt integer_ops.txt\n",
            argv[0]);
        return 2;
    }
    try {
        PrimitiveHarness harness;
        const auto reference_count = run_reference_vectors(harness, argv[1]);
        const auto packed_count = run_packed_vectors(harness, argv[2]);
        const auto integer_count = run_integer_vectors(harness, argv[3]);
        std::printf(
            "SIM_PRIMITIVES=PASS reference=%llu packed=%llu integer=%llu cycles=%llu\n",
            static_cast<unsigned long long>(reference_count),
            static_cast<unsigned long long>(packed_count),
            static_cast<unsigned long long>(integer_count),
            static_cast<unsigned long long>(harness.cycles()));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SIM_PRIMITIVES=FAIL %s\n", error.what());
        return 1;
    }
}
