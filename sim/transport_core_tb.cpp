// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vtransport_core_top.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint8_t kEnd = 0xc0;
constexpr uint8_t kEsc = 0xdb;
constexpr uint8_t kEscEnd = 0xdc;
constexpr uint8_t kEscEsc = 0xdd;
constexpr std::size_t kModelBytes = 29944;

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(input),
                                std::istreambuf_iterator<char>());
}

std::vector<uint8_t> encode_frame(
    uint8_t type, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> encoded{kEnd};
    auto append = [&encoded](uint8_t value) {
        if (value == kEnd) {
            encoded.push_back(kEsc);
            encoded.push_back(kEscEnd);
        } else if (value == kEsc) {
            encoded.push_back(kEsc);
            encoded.push_back(kEscEsc);
        } else {
            encoded.push_back(value);
        }
    };
    append(type);
    for (uint8_t value : payload)
        append(value);
    encoded.push_back(kEnd);
    return encoded;
}

class Harness {
  public:
    Harness() {
        top_.clk = 0;
        top_.rst_n = 0;
        top_.rx_valid = 0;
        top_.rx_data = 0;
        top_.rx_overflow = 0;
        top_.tx_ready = 1;
        top_.eval();
    }

    void reset() {
        top_.rst_n = 0;
        top_.rx_valid = 0;
        top_.rx_overflow = 0;
        for (int i = 0; i < 8; ++i)
            tick(false);
        top_.rst_n = 1;
        tick(false);
    }

    void tick(bool random_tx_stall = true) {
        advance_random();
        top_.tx_ready = random_tx_stall ? ((lfsr_ & 7) != 0) : 1;
        top_.clk = 0;
        top_.eval();
        const bool tx_fire = top_.tx_valid && top_.tx_ready;
        const uint8_t tx_byte = top_.tx_data;
        top_.clk = 1;
        top_.eval();
        if (tx_fire)
            accept_tx_byte(tx_byte);
        if (top_.core_done) begin_done_capture();
        if (++clocks_ > UINT64_C(350000000))
            throw std::runtime_error("transport/core timeout");
        top_.clk = 0;
        top_.eval();
    }

    void send_byte(uint8_t value) {
        top_.rx_data = value;
        top_.rx_valid = 1;
        do {
            tick();
        } while (!top_.rx_ready);
        top_.rx_valid = 0;
        advance_random();
        const unsigned gaps = static_cast<unsigned>((lfsr_ >> 8) & 3);
        for (unsigned i = 0; i < gaps; ++i)
            tick();
    }

    void send_frame(uint8_t type, const std::vector<uint8_t>& payload) {
        for (uint8_t value : encode_frame(type, payload))
            send_byte(value);
    }

    std::vector<uint8_t> wait_frame(uint64_t limit = UINT64_C(1000000)) {
        for (uint64_t i = 0; i < limit && frames_.empty(); ++i)
            tick();
        if (frames_.empty())
            throw std::runtime_error("timed out waiting for framed response");
        auto frame = frames_.front();
        frames_.pop_front();
        return frame;
    }

    void load_model(const std::vector<uint8_t>& model) {
        std::size_t offset = 0;
        while (offset < model.size()) {
            const std::size_t length =
                std::min<std::size_t>(64, model.size() - offset);
            const bool final = offset + length == model.size();
            const std::vector<uint8_t> payload(
                model.begin() + static_cast<std::ptrdiff_t>(offset),
                model.begin() + static_cast<std::ptrdiff_t>(offset + length));
            send_frame(final ? 0x02 : 0x01, payload);
            const auto ack = wait_frame();
            const uint32_t expected_count =
                static_cast<uint32_t>(offset + length);
            const std::vector<uint8_t> expected_ack{
                0x82,
                static_cast<uint8_t>(expected_count),
                static_cast<uint8_t>(expected_count >> 8),
                static_cast<uint8_t>(expected_count >> 16),
                static_cast<uint8_t>(expected_count >> 24)};
            if (ack != expected_ack)
                throw std::runtime_error("LOAD_ACK cumulative count mismatch");
            offset += length;
        }
        if (!top_.final_acknowledged)
            throw std::runtime_error("final ACK delimiter was not a barrier");
    }

    const Vtransport_core_top& top() const { return top_; }
    bool saw_core_done() const { return saw_core_done_; }
    uint64_t clocks() const { return clocks_; }
    uint32_t completed_cycles() const { return completed_cycles_; }

  private:
    void begin_done_capture() {
        saw_core_done_ = true;
        completed_cycles_ = top_.inference_cycles;
    }

    void advance_random() {
        lfsr_ ^= lfsr_ << 13;
        lfsr_ ^= lfsr_ >> 7;
        lfsr_ ^= lfsr_ << 17;
    }

    void accept_tx_byte(uint8_t value) {
        if (value == kEnd) {
            if (in_frame_ && !current_frame_.empty())
                frames_.push_back(current_frame_);
            in_frame_ = true;
            escaped_ = false;
            current_frame_.clear();
            return;
        }
        if (!in_frame_)
            return;
        if (escaped_) {
            if (value == kEscEnd)
                current_frame_.push_back(kEnd);
            else if (value == kEscEsc)
                current_frame_.push_back(kEsc);
            else
                throw std::runtime_error("DUT emitted invalid SLIP escape");
            escaped_ = false;
        } else if (value == kEsc) {
            escaped_ = true;
        } else {
            current_frame_.push_back(value);
        }
    }

    Vtransport_core_top top_;
    uint64_t clocks_ = 0;
    uint64_t lfsr_ = UINT64_C(0x243f6a8885a308d3);
    bool saw_core_done_ = false;
    uint32_t completed_cycles_ = 0;
    bool in_frame_ = false;
    bool escaped_ = false;
    std::vector<uint8_t> current_frame_;
    std::deque<std::vector<uint8_t>> frames_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr,
            "usage: %s model.mgwi expected.txt run|no-run\n", argv[0]);
        return 2;
    }

    try {
        const auto model = read_bytes(argv[1]);
        const auto expected = read_bytes(argv[2]);
        const std::string mode = argv[3];
        const bool request_run = mode == "run";
        if (!request_run && mode != "no-run")
            throw std::runtime_error("mode must be run or no-run");
        if (model.size() != kModelBytes)
            throw std::runtime_error("unexpected MGWI size");

        Verilated::commandArgs(argc, argv);
        Harness harness;
        harness.reset();
        if (harness.wait_frame() != std::vector<uint8_t>({0x80}))
            throw std::runtime_error("missing READY frame after reset");

        harness.load_model(model);
        if (harness.top().transport_error != 0)
            throw std::runtime_error("transport rejected the MGWI stream");

        if (request_run) {
            if (!harness.top().model_loaded || harness.top().core_error != 0)
                throw std::runtime_error("valid model did not load");
            harness.send_frame(0x03, {});
        }

        const auto result = harness.wait_frame(UINT64_C(350000000));
        std::vector<uint8_t> expected_frame{0x81};
        expected_frame.insert(expected_frame.end(), expected.begin(),
                              expected.end());
        if (result != expected_frame)
            throw std::runtime_error("framed RESULT payload mismatch");
        if (!harness.saw_core_done())
            throw std::runtime_error("core did not pulse done");
        if (request_run && harness.top().core_error != 0)
            throw std::runtime_error("inference ended with core error");
        if (!request_run && harness.top().core_error != 0x0a)
            throw std::runtime_error("malformed error code mismatch");

        std::printf(
            "SIM_TRANSPORT_CORE=PASS mode=%s bytes=%zu clocks=%llu "
            "cycles=%u error=%02x sample_hash=%016llx "
            "logits_hash=%016llx steps=%u\n",
            request_run ? "run" : "no-run", expected.size(),
            static_cast<unsigned long long>(harness.clocks()),
            harness.completed_cycles(), harness.top().core_error,
            static_cast<unsigned long long>(
                harness.top().observed_sample_hash),
            static_cast<unsigned long long>(
                harness.top().observed_logits_hash),
            harness.top().observed_steps);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SIM_TRANSPORT_CORE=FAIL %s\n", error.what());
        return 1;
    }
}
