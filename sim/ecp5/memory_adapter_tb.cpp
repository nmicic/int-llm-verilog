// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vmemory_adapter_top.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {

class Harness {
  public:
    Harness() {
        top_.clk = 0;
        top_.rst_n = 0;
        top_.req_valid = 0;
        top_.req_write = 0;
        top_.req_addr = 0;
        top_.req_wdata = 0;
        top_.req_wmask = 0;
        top_.rsp_ready = 1;
        for (int i = 0; i < 5; ++i) tick();
        top_.rst_n = 1;
        tick();
    }

    void tick() {
        top_.clk = 0;
        top_.eval();
        top_.clk = 1;
        top_.eval();
        top_.clk = 0;
        top_.eval();
        if (++cycles_ > 100000)
            throw std::runtime_error("adapter timeout");
    }

    void transact(bool write, std::uint16_t address, std::uint16_t data,
                  std::uint8_t mask, std::uint16_t expected = 0) {
        top_.req_write = write;
        top_.req_addr = address;
        top_.req_wdata = data;
        top_.req_wmask = mask;
        top_.req_valid = 1;
        do {
            top_.clk = 0;
            top_.eval();
            if (top_.req_ready) break;
            tick();
            ++request_stalls_;
        } while (true);
        tick();
        top_.req_valid = 0;

        if (!write && ((transactions_ & 3U) == 1U)) {
            top_.rsp_ready = 0;
            for (int i = 0; i < 3; ++i) {
                if (!top_.rsp_valid)
                    throw std::runtime_error("response vanished under backpressure");
                const auto held = top_.rsp_rdata;
                tick();
                if (!top_.rsp_valid || top_.rsp_rdata != held)
                    throw std::runtime_error("response changed under backpressure");
                ++response_stalls_;
            }
            top_.rsp_ready = 1;
        }

        while (!top_.rsp_valid) tick();
        if (!write && top_.rsp_rdata != expected)
            throw std::runtime_error("read data mismatch");
        tick();
        ++transactions_;
    }

    std::uint64_t cycles() const { return cycles_; }
    std::uint64_t transactions() const { return transactions_; }
    std::uint64_t request_stalls() const { return request_stalls_; }
    std::uint64_t response_stalls() const { return response_stalls_; }

  private:
    Vmemory_adapter_top top_;
    std::uint64_t cycles_ = 0;
    std::uint64_t transactions_ = 0;
    std::uint64_t request_stalls_ = 0;
    std::uint64_t response_stalls_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        Verilated::commandArgs(argc, argv);
        Harness harness;

        for (std::uint16_t address = 0; address < 64; ++address) {
            const auto word = static_cast<std::uint16_t>(
                (address * UINT16_C(0x9e37)) ^ UINT16_C(0xa5c3));
            harness.transact(true, address, word, 0x0f);
        }
        for (std::uint16_t address = 0; address < 64; ++address) {
            const auto expected = static_cast<std::uint16_t>(
                (address * UINT16_C(0x9e37)) ^ UINT16_C(0xa5c3));
            harness.transact(false, address, 0, 0, expected);
        }

        harness.transact(true, 0x123, 0x1357, 0x0f);
        harness.transact(true, 0x123, 0x2468, 0x05);
        harness.transact(false, 0x123, 0, 0, 0x1458);
        harness.transact(true, 0x123, 0xabcd, 0x0a);
        harness.transact(false, 0x123, 0, 0, 0xa4c8);

        std::printf(
            "SIM_ECP5_MEMORY=PASS transactions=%llu cycles=%llu "
            "request_stalls=%llu response_stalls=%llu\n",
            static_cast<unsigned long long>(harness.transactions()),
            static_cast<unsigned long long>(harness.cycles()),
            static_cast<unsigned long long>(harness.request_stalls()),
            static_cast<unsigned long long>(harness.response_stalls()));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SIM_ECP5_MEMORY=FAIL %s\n", error.what());
        return 1;
    }
}
