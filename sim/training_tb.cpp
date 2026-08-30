// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vtraining_core.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<uint8_t> read_bytes(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
}

static uint32_t stall_state = 0x243f6a88u;
static uint32_t random_word() {
    stall_state ^= stall_state << 13;
    stall_state ^= stall_state >> 17;
    stall_state ^= stall_state << 5;
    return stall_state;
}

static void write_hex(std::ostream &output, uint64_t value) {
    output << std::hex << std::setw(16) << std::setfill('0') << value
           << std::dec;
}

static void write_event(std::ostream &output, const Vtraining_core &top) {
    output << static_cast<unsigned>(top.event_ordinal) << '\t'
           << static_cast<unsigned>(top.event_stage) << '\t'
           << static_cast<unsigned>(top.event_step);
    const uint64_t hashes[] = {
        top.event_hash, top.event_state_hash, top.event_dataset_hash,
        top.event_tokenizer_hash, top.event_tokens_hash,
        top.event_params_hash, top.event_gradients_hash,
        top.event_adam_m_hash, top.event_adam_v_hash,
        top.event_activations_hash, top.event_backward_hash,
        top.event_rng_state, top.event_beta1_pow, top.event_beta2_pow,
        top.event_loss, top.event_learning_rate,
    };
    for (uint64_t value : hashes) {
        output << '\t';
        write_hex(output, value);
    }
    const uint64_t counters[] = {
        top.event_p_stores, top.event_g_stores,
        top.event_m_stores, top.event_v_stores,
        top.event_p_saturations, top.event_g_saturations,
        top.event_m_saturations, top.event_v_saturations,
        top.event_p_underflows, top.event_g_underflows,
        top.event_m_underflows, top.event_v_underflows,
        top.event_denom_zero,
    };
    for (uint64_t value : counters)
        output << '\t' << value;
    output << '\n';
}

int main(int argc, char **argv) {
    if (argc != 5) {
        std::fprintf(stderr,
            "usage: %s input.txt stop_after deterministic|randomized actual.tsv\n",
            argv[0]);
        return 2;
    }
    try {
        const auto corpus = read_bytes(argv[1]);
        if (corpus.size() != 228145)
            throw std::runtime_error("wrong corpus size");
        const unsigned stop_after = std::stoul(argv[2]);
        if (stop_after == 0 || stop_after > 32)
            throw std::runtime_error("stop_after outside [1,32]");
        const bool randomized = std::string(argv[3]) == "randomized";
        if (!randomized && std::string(argv[3]) != "deterministic")
            throw std::runtime_error("bad stall mode");
        std::ofstream output(argv[4]);
        if (!output) throw std::runtime_error("cannot create output trace");

        Vtraining_core top;
        top.clk = 0;
        top.rst_n = 0;
        top.start_valid = 0;
        top.stop_after = stop_after;
        top.event_ready = 0;
        top.corpus_req_ready = 0;
        top.corpus_rsp_valid = 0;
        top.corpus_rsp_data = 0;

        bool response_pending = false;
        uint8_t response_data = 0;
        bool start_sent = false;
        uint64_t cycles = 0;
        unsigned events = 0;
        while (cycles < 10000000) {
            if (cycles == 4) top.rst_n = 1;
            const bool allow_request = !randomized || ((random_word() & 7u) != 0);
            const bool allow_response = !randomized || ((random_word() & 3u) != 0);
            const bool allow_event = !randomized || ((random_word() & 3u) != 0);
            top.corpus_req_ready = !response_pending && allow_request;
            top.corpus_rsp_valid = response_pending && allow_response;
            top.corpus_rsp_data = response_data;
            top.event_ready = allow_event;
            top.start_valid = top.rst_n && !start_sent;

            top.clk = 0;
            top.eval();
            const bool start_fire = top.start_valid && top.start_ready;
            const bool request_fire = top.corpus_req_valid && top.corpus_req_ready;
            const uint32_t request_address = top.corpus_req_addr;
            const bool response_fire = top.corpus_rsp_valid && top.corpus_rsp_ready;
            const bool event_fire = top.event_valid && top.event_ready;
            if (event_fire) {
                write_event(output, top);
                ++events;
            }

            top.clk = 1;
            top.eval();
            if (start_fire) start_sent = true;
            if (response_fire) response_pending = false;
            if (request_fire) {
                if (request_address >= corpus.size())
                    throw std::runtime_error("corpus request out of range");
                response_pending = true;
                response_data = corpus[request_address];
            }
            if (top.done) break;
            ++cycles;
        }
        output.close();
        const unsigned expected_events = 4 + 3 * stop_after;
        if (!top.done || top.error || events != expected_events) {
            std::fprintf(stderr,
                "TRAINING_RTL=FAIL done=%u error=%u events=%u expected=%u "
                "cycles=%llu\n",
                static_cast<unsigned>(top.done),
                static_cast<unsigned>(top.error), events, expected_events,
                static_cast<unsigned long long>(cycles));
            return 1;
        }
        std::printf(
            "TRAINING_RTL=PASS mode=%s stop_after=%u events=%u cycles=%llu\n",
            argv[3], stop_after, events,
            static_cast<unsigned long long>(cycles));
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "TRAINING_RTL=FAIL %s\n", error.what());
        return 1;
    }
}
