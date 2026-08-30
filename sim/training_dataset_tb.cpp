// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vtraining_dataset_top.h"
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

static uint32_t stall_state = 0x9e3779b9u;
static uint32_t random_word() {
    stall_state ^= stall_state << 13;
    stall_state ^= stall_state >> 17;
    stall_state ^= stall_state << 5;
    return stall_state;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s input.txt deterministic|randomized\n",
                     argv[0]);
        return 2;
    }
    try {
        const auto corpus = read_bytes(argv[1]);
        if (corpus.size() != 228145)
            throw std::runtime_error("wrong corpus size");
        const bool randomized = std::string(argv[2]) == "randomized";
        if (!randomized && std::string(argv[2]) != "deterministic")
            throw std::runtime_error("bad stall mode");

        Vtraining_dataset_top top;
        top.clk = 0;
        top.rst_n = 0;
        top.start_valid = 0;
        top.event_ready = 1;
        top.corpus_req_ready = 0;
        top.corpus_rsp_valid = 0;
        top.corpus_rsp_data = 0;

        bool response_pending = false;
        uint8_t response_data = 0;
        uint64_t cycles = 0;
        unsigned events = 0;
        while (cycles < 10000000) {
            const bool allow_request = !randomized || ((random_word() & 7u) != 0);
            const bool allow_response = !randomized || ((random_word() & 3u) != 0);
            top.corpus_req_ready = !response_pending && allow_request;
            top.corpus_rsp_valid = response_pending && allow_response;
            top.corpus_rsp_data = response_data;
            top.start_valid = top.rst_n && events == 0 && cycles < 20;

            top.clk = 0;
            top.eval();
            const bool request_fire = top.corpus_req_valid && top.corpus_req_ready;
            const uint32_t request_address = top.corpus_req_addr;
            const bool response_fire = top.corpus_rsp_valid && top.corpus_rsp_ready;
            const bool event_fire = top.event_valid && top.event_ready;

            top.clk = 1;
            top.eval();
            if (cycles == 3) top.rst_n = 1;
            if (response_fire) response_pending = false;
            if (request_fire) {
                if (request_address >= corpus.size())
                    throw std::runtime_error("request out of range");
                response_pending = true;
                response_data = corpus[request_address];
            }
            if (event_fire) {
                const uint64_t expected_dataset = events == 0
                    ? UINT64_C(0x1874669850659630)
                    : UINT64_C(0x2a25284a37bfa6f0);
                const uint64_t expected_tokenizer = events == 0
                    ? UINT64_C(0) : UINT64_C(0x64c92fd279643699);
                const uint64_t expected_rng = events == 0
                    ? UINT64_C(42) : UINT64_C(0xdd60bcb132da1db7);
                if (top.event_shuffled != (events == 1) ||
                    top.event_dataset_hash != expected_dataset ||
                    top.event_tokenizer_hash != expected_tokenizer ||
                    top.event_rng_state != expected_rng) {
                    std::fprintf(stderr,
                        "TRAINING_DATASET=FAIL event=%u shuffled=%u "
                        "dataset=%016llx tokenizer=%016llx rng=%016llx\n",
                        events, static_cast<unsigned>(top.event_shuffled),
                        static_cast<unsigned long long>(top.event_dataset_hash),
                        static_cast<unsigned long long>(top.event_tokenizer_hash),
                        static_cast<unsigned long long>(top.event_rng_state));
                    return 1;
                }
                ++events;
            }
            if (top.done) break;
            ++cycles;
        }
        if (!top.done || top.error || events != 2 ||
            top.document_count != 32033 || top.tokenizer_count != 26 ||
            top.bos_token != 26) {
            std::fprintf(stderr,
                "TRAINING_DATASET=FAIL done=%u error=%u events=%u docs=%u "
                "tokenizer=%u bos=%u cycles=%llu\n",
                static_cast<unsigned>(top.done),
                static_cast<unsigned>(top.error), events,
                static_cast<unsigned>(top.document_count),
                static_cast<unsigned>(top.tokenizer_count),
                static_cast<unsigned>(top.bos_token),
                static_cast<unsigned long long>(cycles));
            return 1;
        }
        std::printf("TRAINING_DATASET=PASS mode=%s cycles=%llu events=%u\n",
                    argv[2], static_cast<unsigned long long>(cycles), events);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "TRAINING_DATASET=FAIL %s\n", error.what());
        return 1;
    }
}
