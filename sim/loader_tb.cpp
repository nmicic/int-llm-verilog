// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vloader_stage_top.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kImageBytes = 29944;
constexpr std::size_t kMemoryWords = 16384;

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open " + path);
    stream.seekg(0, std::ios::end);
    const auto length = stream.tellg();
    stream.seekg(0, std::ios::beg);
    if (length <= 0) throw std::runtime_error("empty input " + path);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(length));
    stream.read(reinterpret_cast<char*>(data.data()), length);
    if (!stream) throw std::runtime_error("cannot read " + path);
    return data;
}

class LoaderHarness {
  public:
    explicit LoaderHarness(std::uint64_t seed) : random_(seed) {
        dut_.clk = 0;
        dut_.rst_n = 0;
        dut_.model_valid = 0;
        dut_.model_data = 0;
        dut_.model_last = 0;
        dut_.mem_req_ready = 0;
        dut_.mem_rsp_valid = 0;
        dut_.mem_rsp_rdata = 0;
        dut_.result_ready = 0;
        for (int i = 0; i < 4; ++i) tick(false);
        dut_.rst_n = 1;
        for (int i = 0; i < 2; ++i) tick(false);
    }

    struct Observation {
        bool model_transfer;
        bool load_done;
    };

    Observation tick(bool allow_random_stalls = true) {
        if (response_pending_ && response_delay_ > 0) --response_delay_;

        const bool can_accept = !response_pending_;
        dut_.mem_req_ready = can_accept &&
            (!allow_random_stalls || ((next_random() & 3U) != 0U));
        dut_.mem_rsp_valid = response_pending_ && response_delay_ == 0;
        dut_.mem_rsp_rdata = static_cast<std::uint16_t>(next_random());
        dut_.result_ready = !allow_random_stalls || ((next_random() & 3U) != 0U);

        dut_.clk = 0;
        dut_.eval();

        const bool model_transfer = dut_.model_valid && dut_.model_ready;
        const bool request_transfer = dut_.mem_req_valid && dut_.mem_req_ready;
        const bool response_transfer = dut_.mem_rsp_valid && dut_.mem_rsp_ready;
        const bool result_transfer = dut_.result_valid && dut_.result_ready;
        const bool request_write = dut_.mem_req_write;
        const auto request_addr = static_cast<std::uint16_t>(dut_.mem_req_addr);
        const auto request_wdata = static_cast<std::uint16_t>(dut_.mem_req_wdata);
        const auto request_wmask = static_cast<std::uint8_t>(dut_.mem_req_wmask);
        const auto result_data = static_cast<std::uint8_t>(dut_.result_data);
        const bool result_last = dut_.result_last;

        if (dut_.result_valid && !dut_.result_ready) {
            const std::array<std::uint32_t, 2> now = {
                static_cast<std::uint32_t>(dut_.result_data),
                static_cast<std::uint32_t>(dut_.result_last),
            };
            if (result_stalled_ && now != stalled_result_)
                fail("result changed while stalled");
            result_stalled_ = true;
            stalled_result_ = now;
        } else {
            result_stalled_ = false;
        }

        if (dut_.mem_req_valid && !dut_.mem_req_ready) {
            const std::array<std::uint32_t, 4> now = {
                static_cast<std::uint32_t>(dut_.mem_req_write),
                static_cast<std::uint32_t>(dut_.mem_req_addr),
                static_cast<std::uint32_t>(dut_.mem_req_wdata),
                static_cast<std::uint32_t>(dut_.mem_req_wmask),
            };
            if (request_stalled_ && now != stalled_request_)
                fail("memory request changed while stalled");
            request_stalled_ = true;
            stalled_request_ = now;
        } else {
            request_stalled_ = false;
        }

        dut_.clk = 1;
        dut_.eval();
        ++cycles_;

        if (result_transfer) {
            result_.push_back(static_cast<char>(result_data));
            if (result_last) result_last_seen_ = true;
        }
        if (dut_.result_done) result_done_seen_ = true;

        if (response_transfer) response_pending_ = false;
        if (request_transfer) {
            if (response_pending_) fail("more than one memory request outstanding");
            if (!request_write) fail("loader issued a read request");
            const auto address = static_cast<std::size_t>(request_addr);
            if (address >= memory_.size()) fail("memory address out of bounds");
            std::uint16_t value = memory_[address];
            const auto incoming = request_wdata;
            const auto mask = request_wmask;
            for (unsigned nibble = 0; nibble < 4; ++nibble) {
                if ((mask & (1U << nibble)) == 0) continue;
                const std::uint16_t nibble_mask =
                    static_cast<std::uint16_t>(0xFU << (4U * nibble));
                value = static_cast<std::uint16_t>(
                    (value & ~nibble_mask) | (incoming & nibble_mask));
            }
            memory_[address] = value;
            ++writes_;
            response_pending_ = true;
            response_delay_ = allow_random_stalls
                ? static_cast<unsigned>(next_random() % 5U)
                : 0U;
        }

        return {model_transfer, static_cast<bool>(dut_.load_done)};
    }

    void load(const std::vector<std::uint8_t>& image,
              std::size_t bytes_to_send,
              bool assert_last,
              bool random_stalls = true) {
        if (bytes_to_send > image.size()) fail("test requested too many bytes");
        std::size_t index = 0;
        bool done = false;
        while (index < bytes_to_send) {
            const bool present = !random_stalls || ((next_random() & 7U) != 0U);
            dut_.model_valid = present;
            dut_.model_data = image[index];
            dut_.model_last = assert_last && (index + 1 == bytes_to_send);
            const Observation observation = tick(random_stalls);
            if (observation.model_transfer) ++index;
            done = done || observation.load_done;
            if (cycles_ > 2000000) fail("load timed out");
        }
        dut_.model_valid = 0;
        dut_.model_last = 0;
        while (!done) {
            const Observation observation = tick(random_stalls);
            done = observation.load_done;
            if (cycles_ > 2000000) fail("completion timed out");
        }
    }

    void expect(std::uint8_t expected_error, bool expected_loaded,
                const std::string& label) const {
        if (dut_.error != expected_error) {
            std::fprintf(stderr, "%s: error=%02x expected=%02x\n", label.c_str(),
                         static_cast<unsigned>(dut_.error),
                         static_cast<unsigned>(expected_error));
            std::exit(1);
        }
        if (static_cast<bool>(dut_.model_loaded) != expected_loaded) {
            std::fprintf(stderr, "%s: model_loaded=%u expected=%u\n", label.c_str(),
                         static_cast<unsigned>(dut_.model_loaded),
                         static_cast<unsigned>(expected_loaded));
            std::exit(1);
        }
        if (dut_.busy) fail(label + ": busy remained asserted");
    }

    void expect_memory(const std::vector<std::uint8_t>& image,
                       const std::string& label) const {
        if (writes_ != kImageBytes / 2)
            fail(label + ": unexpected write count");
        for (std::size_t i = 0; i < kImageBytes; ++i) {
            const auto word = memory_[i / 2];
            const std::uint8_t actual = static_cast<std::uint8_t>(
                (i & 1U) ? (word >> 8) : word);
            if (actual != image[i]) {
                std::fprintf(stderr,
                             "%s: memory byte %zu=%02x expected=%02x\n",
                             label.c_str(), i, static_cast<unsigned>(actual),
                             static_cast<unsigned>(image[i]));
                std::exit(1);
            }
        }
    }

    void expect_error_result(std::uint8_t expected_error,
                             const std::string& label) {
        while (!result_done_seen_) {
            tick(true);
            if (cycles_ > 2000000) fail(label + ": result timed out");
        }
        const char hex[] = "0123456789abcdef";
        std::string expected = "RTL_ERROR=00\n";
        expected[10] = hex[expected_error >> 4];
        expected[11] = hex[expected_error & 0x0f];
        if (!result_last_seen_) fail(label + ": result_last was not observed");
        if (result_ != expected) {
            std::fprintf(stderr, "%s: result=%s expected=%s", label.c_str(),
                         result_.c_str(), expected.c_str());
            std::exit(1);
        }
    }

  private:
    [[noreturn]] static void fail(const std::string& message) {
        throw std::runtime_error(message);
    }

    std::uint64_t next_random() {
        random_ ^= random_ << 13;
        random_ ^= random_ >> 7;
        random_ ^= random_ << 17;
        return random_;
    }

    Vloader_stage_top dut_;
    std::array<std::uint16_t, kMemoryWords> memory_{};
    std::uint64_t random_;
    std::uint64_t cycles_ = 0;
    std::size_t writes_ = 0;
    bool response_pending_ = false;
    unsigned response_delay_ = 0;
    bool request_stalled_ = false;
    std::array<std::uint32_t, 4> stalled_request_{};
    bool result_stalled_ = false;
    std::array<std::uint32_t, 2> stalled_result_{};
    bool result_done_seen_ = false;
    bool result_last_seen_ = false;
    std::string result_;
};

void run_valid(const std::vector<std::uint8_t>& image,
               std::uint64_t seed,
               const std::string& label) {
    LoaderHarness harness(seed);
    harness.load(image, image.size(), true);
    harness.expect(0x00, true, label);
    harness.expect_memory(image, label);
}

void run_error(const std::vector<std::uint8_t>& image,
               std::size_t bytes_to_send,
               bool assert_last,
               std::uint8_t expected_error,
               std::uint64_t seed,
               const std::string& label) {
    LoaderHarness harness(seed);
    harness.load(image, bytes_to_send, assert_last);
    harness.expect_error_result(expected_error, label);
    harness.expect(expected_error, false, label);
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s CANONICAL.mgwi CORRUPT.mgwi MALFORMED.mgwi\n",
                     argv[0]);
        return 2;
    }
    try {
        const auto canonical = read_file(argv[1]);
        const auto corrupt = read_file(argv[2]);
        const auto malformed = read_file(argv[3]);
        if (canonical.size() != kImageBytes || corrupt.size() != kImageBytes ||
            malformed.size() != kImageBytes)
            throw std::runtime_error("fixture size mismatch");

        run_valid(canonical, 1, "canonical-stalled");
        run_valid(canonical, 0x123456789abcdef0ULL, "canonical-alt-stalls");
        run_valid(corrupt, 2, "corrupt-accepted");
        run_error(malformed, malformed.size(), true, 0x0a, 3, "malformed-config");

        const std::array<std::pair<std::size_t, std::uint8_t>, 14> mutations = {{
            {0, 0x03},    {4, 0x04},    {8, 0x05},    {12, 0x07},
            {16, 0x08},   {24, 0x09},   {32, 0x06},   {64, 0x0a},
            {104, 0x0b},  {128, 0x0c},  {192, 0x0d},  {200, 0x10},
            {208, 0x0e},  {220, 0x0f},
        }};
        std::uint64_t seed = 10;
        for (const auto& [offset, expected] : mutations) {
            auto changed = canonical;
            changed[offset] ^= 1U;
            run_error(changed, changed.size(), true, expected, seed++,
                      "field-mutation-" + std::to_string(offset));
        }

        run_error(canonical, 101, true, 0x01, 30, "last-early-even-byte");
        run_error(canonical, 102, true, 0x01, 31, "last-early-odd-byte");
        run_error(canonical, canonical.size(), false, 0x02, 32, "last-late");

        auto two_errors = canonical;
        two_errors[0] ^= 1U;
        two_errors[64] ^= 1U;
        run_error(two_errors, two_errors.size(), true, 0x03, 33,
                  "first-error-wins");

        std::puts("SIM_LOADER=PASS cases=22 random_stalls=PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SIM_LOADER=FAIL %s\n", error.what());
        return 1;
    }
}
