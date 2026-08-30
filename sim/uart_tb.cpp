// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vuart_phy_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kDefaultBitClocks = 104;

class Harness {
  public:
    explicit Harness(int bit_clocks) : bit_clocks_(bit_clocks) {
        top_.clk = 0;
        top_.rst_n = 0;
        top_.uart_rx = 1;
        top_.rx_ready = 0;
        top_.tx_valid = 0;
        top_.tx_data = 0;
        top_.eval();
    }

    void reset() {
        saw_overflow_ = false;
        top_.rst_n = 0;
        top_.uart_rx = 1;
        top_.rx_ready = 0;
        top_.tx_valid = 0;
        run(8);
        top_.rst_n = 1;
        run(8);
    }

    void tick() {
        top_.clk = 0;
        top_.eval();
        top_.clk = 1;
        top_.eval();
        if (top_.rx_overflow)
            saw_overflow_ = true;
        top_.clk = 0;
        top_.eval();
    }

    void run(int clocks) {
        for (int i = 0; i < clocks; ++i)
            tick();
    }

    void drive_rx(bool level, int clocks) {
        top_.uart_rx = level;
        run(clocks);
    }

    void send_rx_byte(uint8_t value, bool valid_stop = true) {
        drive_rx(true, 16);
        drive_rx(false, bit_clocks_);
        for (unsigned bit = 0; bit < 8; ++bit)
            drive_rx((value >> bit) & 1, bit_clocks_);
        drive_rx(valid_stop, bit_clocks_);
        drive_rx(true, 16);
    }

    void accept_tx_byte(uint8_t value) {
        while (!top_.tx_ready)
            tick();
        top_.tx_data = value;
        top_.tx_valid = 1;
        tick();
        top_.tx_valid = 0;
    }

    bool tx_level() {
        top_.clk = 0;
        top_.eval();
        return top_.uart_tx;
    }

    Vuart_phy_top& top() { return top_; }
    bool saw_overflow() const { return saw_overflow_; }

  private:
    Vuart_phy_top top_;
    int bit_clocks_;
    bool saw_overflow_ = false;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        if (argc > 2)
            fail("usage: uart_tb [bit_clocks]");
        const int bit_clocks = argc == 2 ? std::stoi(argv[1])
                                         : kDefaultBitClocks;
        if (bit_clocks < 8 || bit_clocks > 10000)
            fail("invalid UART bit-clock count");
        Harness harness(bit_clocks);

        // Receiver sampling and holding-register handshake.
        harness.reset();
        harness.send_rx_byte(0xa6);
        if (!harness.top().rx_valid || harness.top().rx_data != 0xa6)
            fail("RX did not hold the decoded byte");
        harness.top().rx_ready = 1;
        harness.tick();
        harness.top().rx_ready = 0;
        if (harness.top().rx_valid)
            fail("RX valid did not clear after transfer");

        // A low stop bit is discarded rather than becoming a byte.
        harness.send_rx_byte(0x3c, false);
        if (harness.top().rx_valid)
            fail("RX accepted a byte with an invalid stop bit");

        // A second completed byte while the holding register is stalled
        // raises the one-cycle overflow indication without replacing data.
        harness.send_rx_byte(0x5a);
        if (!harness.top().rx_valid || harness.top().rx_data != 0x5a)
            fail("RX overflow setup byte was not retained");
        harness.send_rx_byte(0xc3);
        if (!harness.saw_overflow())
            fail("RX did not report holding-register overflow");
        if (harness.top().rx_data != 0x5a)
            fail("RX overflow replaced the retained byte");

        // Transmitter emits start, eight LSB-first data bits, and stop, each
        // for exactly the configured 104-clock interval.
        harness.reset();
        constexpr uint8_t kTxByte = 0xa6;
        harness.accept_tx_byte(kTxByte);
        if (harness.top().tx_ready)
            fail("TX remained ready while serializing a byte");
        std::vector<bool> expected{false};
        for (unsigned bit = 0; bit < 8; ++bit)
            expected.push_back((kTxByte >> bit) & 1);
        expected.push_back(true);
        harness.run(bit_clocks / 2);
        for (std::size_t bit = 0; bit < expected.size(); ++bit) {
            if (harness.tx_level() != expected[bit])
                fail("TX bit value or interval mismatch");
            if (bit + 1 != expected.size())
                harness.run(bit_clocks);
        }
        harness.run(bit_clocks / 2 + 2);
        if (!harness.top().tx_ready || !harness.tx_level())
            fail("TX did not return to idle after the stop bit");

        std::printf("SIM_UART=PASS baud_divisor=%d rx_cases=3 tx_bytes=1\n",
                    bit_clocks);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SIM_UART=FAIL %s\n", error.what());
        return 1;
    }
}
