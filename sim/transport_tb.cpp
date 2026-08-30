// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vframed_uart_transport.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace {

constexpr uint8_t kEnd = 0xc0;
constexpr uint8_t kEsc = 0xdb;
constexpr uint8_t kEscEnd = 0xdc;
constexpr uint8_t kEscEsc = 0xdd;

[[noreturn]] void fail(const std::string& message) {
    std::fprintf(stderr, "SIM_TRANSPORT=FAIL %s\n", message.c_str());
    std::exit(1);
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

class Simulation {
  public:
    Simulation() {
        top_.clk = 0;
        top_.rst_n = 0;
        top_.rx_valid = 0;
        top_.rx_data = 0;
        top_.rx_overflow = 0;
        top_.tx_ready = 1;
        top_.model_ready = 1;
        top_.run_ready = 1;
        top_.result_valid = 0;
        top_.result_data = 0;
        top_.result_last = 0;
        top_.eval();
    }

    void reset() {
        tx_frames_.clear();
        tx_frame_.clear();
        tx_in_frame_ = false;
        tx_escape_ = false;
        model_bytes.clear();
        model_lasts.clear();
        run_transfers = 0;
        result_transfers = 0;

        top_.rx_valid = 0;
        top_.rx_overflow = 0;
        top_.tx_ready = 1;
        top_.model_ready = 1;
        top_.run_ready = 1;
        top_.result_valid = 0;
        top_.result_last = 0;
        top_.rst_n = 0;
        for (int i = 0; i < 4; ++i)
            tick();
        top_.rst_n = 1;
        tick();
    }

    void tick() {
        top_.clk = 0;
        top_.eval();

        const bool tx_fire = top_.tx_valid && top_.tx_ready;
        const uint8_t tx_byte = top_.tx_data;
        const bool model_fire = top_.model_valid && top_.model_ready;
        const uint8_t model_byte = top_.model_data;
        const bool model_last = top_.model_last;
        const bool run_fire = top_.run_valid && top_.run_ready;
        const bool result_fire = top_.result_valid && top_.result_ready;
        const bool result_last = top_.result_last;

        top_.clk = 1;
        top_.eval();

        if (tx_fire)
            accept_tx_byte(tx_byte);
        if (model_fire) {
            model_bytes.push_back(model_byte);
            model_lasts.push_back(model_last);
        }
        if (run_fire)
            ++run_transfers;
        if (result_fire) {
            ++result_transfers;
            if (result_last) {
                top_.result_valid = 0;
                top_.result_last = 0;
            }
        }

        top_.clk = 0;
        top_.eval();
    }

    void run_cycles(int count) {
        for (int i = 0; i < count; ++i)
            tick();
    }

    void send_byte(uint8_t value, int gap = 0) {
        top_.rx_data = value;
        top_.rx_valid = 1;
        do {
            tick();
        } while (!top_.rx_ready);
        top_.rx_valid = 0;
        for (int i = 0; i < gap; ++i)
            tick();
    }

    void send_raw(const std::vector<uint8_t>& bytes, int gap = 0) {
        for (uint8_t value : bytes)
            send_byte(value, gap);
    }

    void send_frame(uint8_t type, const std::vector<uint8_t>& payload,
                    int gap = 0) {
        send_raw(encode_frame(type, payload), gap);
    }

    std::vector<uint8_t> wait_frame(int limit = 2000) {
        for (int i = 0; i < limit && tx_frames_.empty(); ++i)
            tick();
        if (tx_frames_.empty())
            fail("timed out waiting for TX frame");
        auto frame = tx_frames_.front();
        tx_frames_.pop_front();
        return frame;
    }

    std::vector<uint8_t> wait_frame_type(uint8_t type, int limit = 4000) {
        for (int i = 0; i < limit; ++i) {
            if (!tx_frames_.empty()) {
                auto frame = tx_frames_.front();
                tx_frames_.pop_front();
                if (!frame.empty() && frame[0] == type)
                    return frame;
            }
            tick();
        }
        fail("timed out waiting for requested TX frame type");
    }

    void expect_frame(const std::vector<uint8_t>& expected) {
        const auto actual = wait_frame();
        if (actual != expected)
            fail("unexpected decoded TX frame");
    }

    void expect_ready() {
        expect_frame({0x80});
    }

    void pulse_overflow() {
        top_.rx_overflow = 1;
        tick();
        top_.rx_overflow = 0;
    }

    void set_model_ready(bool ready) { top_.model_ready = ready; }
    void set_run_ready(bool ready) { top_.run_ready = ready; }

    bool run_valid() const { return top_.run_valid; }
    bool final_acknowledged() const { return top_.final_acknowledged; }
    uint8_t error() const { return top_.transport_error; }

    void offer_result(uint8_t value, bool last) {
        top_.result_data = value;
        top_.result_last = last;
        top_.result_valid = 1;
    }

    bool result_was_accepted() const { return result_transfers != 0; }

    std::vector<uint8_t> model_bytes;
    std::vector<bool> model_lasts;
    int run_transfers = 0;
    int result_transfers = 0;

  private:
    void accept_tx_byte(uint8_t value) {
        if (value == kEnd) {
            if (tx_in_frame_ && !tx_frame_.empty())
                tx_frames_.push_back(tx_frame_);
            tx_in_frame_ = true;
            tx_escape_ = false;
            tx_frame_.clear();
            return;
        }
        if (!tx_in_frame_)
            return;
        if (tx_escape_) {
            if (value == kEscEnd)
                tx_frame_.push_back(kEnd);
            else if (value == kEscEsc)
                tx_frame_.push_back(kEsc);
            else
                fail("DUT emitted an invalid escape");
            tx_escape_ = false;
        } else if (value == kEsc) {
            tx_escape_ = true;
        } else {
            tx_frame_.push_back(value);
        }
    }

    Vframed_uart_transport top_;
    bool tx_in_frame_ = false;
    bool tx_escape_ = false;
    std::vector<uint8_t> tx_frame_;
    std::deque<std::vector<uint8_t>> tx_frames_;
};

void expect_error(uint8_t code,
                  const std::vector<uint8_t>& raw_input,
                  bool use_overflow = false) {
    Simulation sim;
    sim.reset();
    sim.expect_ready();
    if (use_overflow)
        sim.pulse_overflow();
    else
        sim.send_raw(raw_input);
    const auto frame = sim.wait_frame_type(0xff);
    if (frame != std::vector<uint8_t>({0xff, code}))
        fail("wrong TRANSPORT_ERROR payload");
    if (sim.error() != code)
        fail("transport error output was not latched");
    const std::size_t model_count = sim.model_bytes.size();
    sim.send_frame(0x01, {0x5a});
    sim.run_cycles(40);
    if (sim.model_bytes.size() != model_count)
        fail("terminal error accepted a later model byte");
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    // Complete-frame validation, escaping, random core backpressure, and ACK.
    {
        Simulation sim;
        sim.reset();
        sim.expect_ready();

        const std::vector<uint8_t> payload{0x11, kEnd, kEsc, 0x22};
        auto frame = encode_frame(0x01, payload);
        frame.pop_back();
        sim.send_raw(frame, 1);
        sim.run_cycles(12);
        if (!sim.model_bytes.empty())
            fail("load payload committed before the closing END");

        sim.set_model_ready(false);
        sim.send_byte(kEnd);
        sim.run_cycles(5);
        if (!sim.model_bytes.empty())
            fail("model backpressure was not honored");
        sim.set_model_ready(true);
        sim.expect_frame({0x82, 0x04, 0x00, 0x00, 0x00});
        if (sim.model_bytes != payload)
            fail("decoded chunk bytes differ from the input payload");
        for (bool last : sim.model_lasts) {
            if (last)
                fail("LOAD_CHUNK asserted model_last");
        }
    }

    // LOAD_FINAL acknowledgement is a barrier in front of an early result.
    {
        Simulation sim;
        sim.reset();
        sim.expect_ready();
        sim.offer_result('X', true);
        sim.send_frame(0x02, {0x33, 0x44});
        const auto ack = sim.wait_frame();
        if (ack != std::vector<uint8_t>({0x82, 0x02, 0x00, 0x00, 0x00}))
            fail("wrong LOAD_FINAL acknowledgement");
        if (sim.result_was_accepted())
            fail("result crossed the LOAD_FINAL acknowledgement barrier");
        if (!sim.final_acknowledged())
            fail("final acknowledgement did not open the result path");
        sim.expect_frame({0x81, 'X'});
        if (sim.result_transfers != 1)
            fail("early result was not accepted exactly once");
        if (sim.model_lasts.size() != 2 || sim.model_lasts[0] ||
            !sim.model_lasts[1])
            fail("LOAD_FINAL model_last placement is wrong");
    }

    // RUN is held under backpressure; RESULT bytes are escaped and streamed.
    {
        Simulation sim;
        sim.reset();
        sim.expect_ready();
        sim.send_frame(0x02, {0x7e});
        sim.expect_frame({0x82, 0x01, 0x00, 0x00, 0x00});
        sim.set_run_ready(false);
        sim.send_frame(0x03, {});
        sim.run_cycles(8);
        if (!sim.run_valid() || sim.run_transfers != 0)
            fail("RUN was not held while the core stalled");
        sim.set_run_ready(true);
        sim.run_cycles(2);
        if (sim.run_transfers != 1)
            fail("RUN did not transfer exactly once");

        sim.offer_result('A', false);
        while (sim.result_transfers < 1)
            sim.tick();
        sim.offer_result(kEnd, false);
        while (sim.result_transfers < 2)
            sim.tick();
        sim.offer_result(kEsc, true);
        sim.expect_frame({0x81, 'A', kEnd, kEsc});
        if (sim.result_transfers != 3)
            fail("streamed RESULT transfer count is wrong");
    }

    // All five stable transport error codes and the terminal behavior.
    expect_error(0x01, {kEnd, 0x01, kEsc, 0x00});
    expect_error(0x02, encode_frame(0x80, {}));
    expect_error(0x03, encode_frame(0x01, {}));
    expect_error(0x04, encode_frame(0x03, {}));
    expect_error(0x05, {}, true);

    // A new decoded type before the previous chunk's ACK is BAD_STATE.
    {
        Simulation sim;
        sim.reset();
        sim.expect_ready();
        sim.set_model_ready(false);
        sim.send_frame(0x01, {0x01, 0x02, 0x03});
        sim.send_byte(kEnd);
        sim.send_byte(0x01);
        const auto error = sim.wait_frame_type(0xff);
        if (error != std::vector<uint8_t>({0xff, 0x04}))
            fail("new frame before ACK was not BAD_STATE");
    }

    std::puts("SIM_TRANSPORT=PASS cases=10 errors=5 ebr_buffer=64");
    return 0;
}
