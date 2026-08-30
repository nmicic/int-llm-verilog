// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vcore_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<uint8_t> read_bytes(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
}

struct Harness {
    Vcore_top top;
    uint64_t clocks = 0;
    uint64_t trace_events = 0;
    uint64_t lfsr = UINT64_C(0x6a09e667f3bcc909);
    std::vector<uint8_t> output;
    bool saw_last = false;

    void advance_random() {
        lfsr ^= lfsr << 13;
        lfsr ^= lfsr >> 7;
        lfsr ^= lfsr << 17;
    }

    void tick(bool random_result_stall = true) {
        advance_random();
        top.result_ready = random_result_stall ? ((lfsr & 7) != 0) : 1;
        top.trace_ready = ((lfsr >> 3) & 15) != 0;
        top.clk = 0;
        top.eval();
        const bool result_transfer = top.result_valid && top.result_ready;
        const bool trace_transfer = top.trace_valid && top.trace_ready;
        const uint8_t byte = top.result_data;
        const bool last = top.result_last;
        top.clk = 1;
        top.eval();
        if (result_transfer) {
            if (saw_last) throw std::runtime_error("byte after result_last");
            output.push_back(byte);
            saw_last = last;
        }
        if (trace_transfer) ++trace_events;
        if (++clocks > UINT64_C(350000000))
            throw std::runtime_error("full-core timeout");
    }
};

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr,
            "usage: %s model.mgwi expected.txt run|no-run\n", argv[0]);
        return 2;
    }
    try {
        const auto model = read_bytes(argv[1]);
        const auto expected = read_bytes(argv[2]);
        const bool request_run = std::string(argv[3]) == "run";
        if (!request_run && std::string(argv[3]) != "no-run")
            throw std::runtime_error("mode must be run or no-run");
        if (model.size() != 29944)
            throw std::runtime_error("unexpected MGWI size");

        Verilated::commandArgs(argc, argv);
        Harness harness;
        harness.top.rst_n = 0;
        harness.top.model_valid = 0;
        harness.top.model_data = 0;
        harness.top.model_last = 0;
        harness.top.run_valid = 0;
        for (int i = 0; i < 8; ++i) harness.tick(false);
        harness.top.rst_n = 1;

        size_t offset = 0;
        bool presenting = false;
        while (offset < model.size()) {
            harness.advance_random();
            if (!presenting && (harness.lfsr & 3) != 0) {
                harness.top.model_data = model[offset];
                harness.top.model_last = (offset + 1 == model.size());
                harness.top.model_valid = 1;
                presenting = true;
            }
            harness.top.clk = 0;
            harness.top.eval();
            const bool accepted = presenting && harness.top.model_ready;
            harness.tick();
            if (accepted) {
                ++offset;
                presenting = false;
                harness.top.model_valid = 0;
                harness.top.model_last = 0;
            }
        }

        if (request_run) {
            while (!harness.top.run_ready) harness.tick();
            if (!harness.top.model_loaded || harness.top.error != 0)
                throw std::runtime_error("valid model did not load");
            harness.top.run_valid = 1;
            harness.top.clk = 0;
            harness.top.eval();
            const bool accepted = harness.top.run_ready;
            harness.tick();
            if (!accepted) throw std::runtime_error("RUN was not accepted");
            harness.top.run_valid = 0;
        }

        while (!harness.top.done) harness.tick();
        if (!harness.saw_last)
            throw std::runtime_error("missing result_last");
        if (harness.output != expected)
            throw std::runtime_error("result payload mismatch");
        if (request_run && harness.trace_events != 69893)
            throw std::runtime_error("unexpected trace event count");
        if (!request_run && harness.top.error != 0x0a)
            throw std::runtime_error("malformed error code mismatch");

        std::printf(
            "SIM_CORE=PASS mode=%s bytes=%zu trace=%llu cycles=%u "
            "error=%02x sample_hash=%016llx logits_hash=%016llx steps=%u\n",
            request_run ? "run" : "no-run", harness.output.size(),
            static_cast<unsigned long long>(harness.trace_events),
            harness.top.inference_cycles, harness.top.error,
            static_cast<unsigned long long>(harness.top.observed_sample_hash),
            static_cast<unsigned long long>(harness.top.observed_logits_hash),
            harness.top.observed_steps);
        harness.top.final();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "SIM_CORE=FAIL %s\n", error.what());
        return 1;
    }
}
