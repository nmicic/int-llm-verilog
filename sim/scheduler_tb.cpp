// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

#include "Vscheduler_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Event {
    int kind = -1;
    int sample = 0;
    int pos = 0;
    int stage = 0;
    int index0 = -1;
    int index1 = -1;
    uint64_t value[4] = {};
    std::string name;
};

static std::vector<uint8_t> read_bytes(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
}

static int stage_id(const std::string &name) {
    static const std::unordered_map<std::string, int> stages = {
        {"x0pre", 0}, {"x0", 1}, {"xn", 2}, {"q", 3}, {"k", 4},
        {"v", 5}, {"dot", 6}, {"al", 7}, {"amx", 8}, {"aexp", 9},
        {"asm", 10}, {"ainv", 11}, {"aw", 12}, {"ao", 13},
        {"xmid", 14}, {"xnm", 15}, {"h1pre", 16}, {"xout", 17},
    };
    auto found = stages.find(name);
    if (found == stages.end()) throw std::runtime_error("unknown stage " + name);
    return found->second;
}

static uint64_t signed_bits(const std::string &text) {
    return static_cast<uint64_t>(std::stoll(text));
}

static std::vector<Event> read_trace(const std::string &path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open " + path);
    std::vector<Event> events;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream stream(line);
        std::string tag;
        stream >> tag;
        if (tag == "C") {
            std::string name, value;
            stream >> name >> value;
            Event event;
            event.kind = 0;
            if (name == "attn_scale") event.stage = 0;
            else if (name == "inv_t") event.stage = 1;
            else if (name == "rng0") event.stage = 2;
            else throw std::runtime_error("bad C record");
            event.value[0] = (name == "rng0") ? std::stoull(value)
                                                : signed_bits(value);
            events.push_back(event);
        } else if (tag == "T") {
            Event event;
            std::string stage, value;
            event.kind = 1;
            stream >> event.sample >> event.pos >> stage >> event.index0
                   >> event.index1 >> value;
            event.stage = stage_id(stage);
            event.value[0] = signed_bits(value);
            events.push_back(event);
        } else if (tag == "L" || tag == "P") {
            Event event;
            std::string value;
            event.kind = tag == "L" ? 2 : 3;
            stream >> event.sample >> event.pos >> event.index0 >> value;
            event.index1 = -1;
            event.value[0] = signed_bits(value);
            events.push_back(event);
        } else if (tag == "S") {
            Event event;
            std::string total, uniform, threshold, rng;
            event.kind = 4;
            stream >> event.sample >> event.pos >> event.index0 >> event.index1
                   >> total >> uniform >> threshold >> rng;
            event.value[0] = signed_bits(total);
            event.value[1] = signed_bits(uniform);
            event.value[2] = signed_bits(threshold);
            event.value[3] = std::stoull(rng);
            events.push_back(event);
        } else if (tag == "NAME") {
            Event event;
            int one_based = 0;
            event.kind = 5;
            stream >> one_based >> event.name;
            event.sample = one_based - 1;
            events.push_back(event);
        } else if (tag == "TRACECHECK") {
            continue;
        } else {
            throw std::runtime_error("unknown trace record: " + line);
        }
    }
    return events;
}

static int signed_field(uint32_t value, unsigned bits) {
    const uint32_t sign = 1u << (bits - 1);
    const uint32_t mask = (1u << bits) - 1;
    value &= mask;
    return (value & sign) ? static_cast<int>(value | ~mask)
                          : static_cast<int>(value);
}

static std::string unpack_name(uint64_t word, unsigned length) {
    std::string name;
    for (unsigned i = 0; i < length; ++i) {
        const unsigned shift = 8 * (length - 1 - i);
        name.push_back(static_cast<char>((word >> shift) & 0xff));
    }
    return name;
}

static void compare_event(const Event &expected, const Vscheduler_top &top,
                          uint64_t event_number) {
    auto fail = [&](const std::string &field) {
        std::ostringstream message;
        message << "trace mismatch at event " << event_number
                << " field=" << field << " kind=" << expected.kind
                << " sample=" << expected.sample << " pos=" << expected.pos
                << " actual_sample=" << static_cast<unsigned>(top.trace_sample)
                << " actual_pos=" << static_cast<unsigned>(top.trace_pos)
                << " actual_i0=" << signed_field(top.trace_index0, 9)
                << " actual_i1=" << signed_field(top.trace_index1, 5)
                << " actual_v0=" << static_cast<int64_t>(top.trace_value0)
                << " actual_v1=" << static_cast<int64_t>(top.trace_value1)
                << " actual_v2=" << static_cast<int64_t>(top.trace_value2)
                << " actual_v3=" << top.trace_value3;
        throw std::runtime_error(message.str());
    };
    if (top.trace_kind != expected.kind) fail("kind");
    if (expected.kind == 0) {
        if (top.trace_stage != expected.stage) fail("C.stage");
        if (top.trace_value0 != expected.value[0]) fail("C.value");
    } else if (expected.kind == 1) {
        if (top.trace_sample != expected.sample) fail("T.sample");
        if (top.trace_pos != expected.pos) fail("T.pos");
        if (top.trace_stage != expected.stage) fail("T.stage");
        if (signed_field(top.trace_index0, 9) != expected.index0) fail("T.i0");
        if (signed_field(top.trace_index1, 5) != expected.index1) fail("T.i1");
        if (top.trace_value0 != expected.value[0]) fail("T.value");
    } else if (expected.kind == 2 || expected.kind == 3) {
        if (top.trace_sample != expected.sample) fail("LP.sample");
        if (top.trace_pos != expected.pos) fail("LP.pos");
        if (signed_field(top.trace_index0, 9) != expected.index0) fail("LP.i");
        if (top.trace_value0 != expected.value[0]) fail("LP.value");
    } else if (expected.kind == 4) {
        if (top.trace_sample != expected.sample) fail("S.sample");
        if (top.trace_pos != expected.pos) fail("S.pos");
        if (static_cast<int>(top.trace_index0) != expected.index0) fail("S.in");
        if (static_cast<int>(top.trace_index1) != expected.index1) fail("S.out");
        const uint64_t actual_values[4] = {
            top.trace_value0, top.trace_value1,
            top.trace_value2, top.trace_value3,
        };
        for (int i = 0; i < 4; ++i)
            if (actual_values[i] != expected.value[i])
                fail("S.value" + std::to_string(i));
    } else if (expected.kind == 5) {
        if (top.trace_sample != expected.sample) fail("NAME.sample");
        const std::string actual = unpack_name(top.trace_value0,
                                               top.trace_name_length);
        if (actual != expected.name) fail("NAME.value");
    }
}

// Serialize only the semantically valid fields for each observer event. The
// format deliberately omits cycle numbers so traces from adapters with
// different latency remain directly byte-comparable.
static void write_actual_event(std::ostream &output,
                               const Vscheduler_top &top) {
    output << static_cast<unsigned>(top.trace_kind);
    switch (top.trace_kind) {
        case 0:
            output << ' ' << static_cast<unsigned>(top.trace_stage)
                   << ' ' << std::hex << std::setw(16) << std::setfill('0')
                   << static_cast<uint64_t>(top.trace_value0) << std::dec;
            break;
        case 1:
            output << ' ' << static_cast<unsigned>(top.trace_sample)
                   << ' ' << static_cast<unsigned>(top.trace_pos)
                   << ' ' << static_cast<unsigned>(top.trace_stage)
                   << ' ' << signed_field(top.trace_index0, 9)
                   << ' ' << signed_field(top.trace_index1, 5)
                   << ' ' << std::hex << std::setw(16) << std::setfill('0')
                   << static_cast<uint64_t>(top.trace_value0) << std::dec;
            break;
        case 2:
        case 3:
            output << ' ' << static_cast<unsigned>(top.trace_sample)
                   << ' ' << static_cast<unsigned>(top.trace_pos)
                   << ' ' << signed_field(top.trace_index0, 9)
                   << ' ' << std::hex << std::setw(16) << std::setfill('0')
                   << static_cast<uint64_t>(top.trace_value0) << std::dec;
            break;
        case 4:
            output << ' ' << static_cast<unsigned>(top.trace_sample)
                   << ' ' << static_cast<unsigned>(top.trace_pos)
                   << ' ' << static_cast<unsigned>(top.trace_index0)
                   << ' ' << static_cast<unsigned>(top.trace_index1)
                   << std::hex << std::setfill('0')
                   << ' ' << std::setw(16)
                   << static_cast<uint64_t>(top.trace_value0)
                   << ' ' << std::setw(16)
                   << static_cast<uint64_t>(top.trace_value1)
                   << ' ' << std::setw(16)
                   << static_cast<uint64_t>(top.trace_value2)
                   << ' ' << std::setw(16)
                   << static_cast<uint64_t>(top.trace_value3) << std::dec;
            break;
        case 5:
            output << ' ' << static_cast<unsigned>(top.trace_sample)
                   << ' ' << static_cast<unsigned>(top.trace_name_length)
                   << ' ' << std::hex << std::setw(16) << std::setfill('0')
                   << static_cast<uint64_t>(top.trace_value0) << std::dec;
            break;
        default:
            throw std::runtime_error("RTL emitted unknown trace kind");
    }
    output << '\n';
}

static void half_cycle(Vscheduler_top &top, int clock) {
    top.clk = clock;
    top.eval();
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr,
            "usage: %s model.mgwi reference/trace.txt expected_output.txt "
            "[actual_trace.txt]\n",
            argv[0]);
        return 2;
    }
    try {
        const auto model = read_bytes(argv[1]);
        const bool compare_trace = std::string(argv[2]) != "-";
        const auto expected_trace = compare_trace
            ? read_trace(argv[2]) : std::vector<Event>{};
        const auto expected_output = read_bytes(argv[3]);
        std::ofstream trace_output;
        if (argc == 5) {
            trace_output.open(argv[4], std::ios::binary | std::ios::trunc);
            if (!trace_output)
                throw std::runtime_error("cannot create " +
                                         std::string(argv[4]));
        }
        if (model.size() != 29944 || (model.size() & 1))
            throw std::runtime_error("unexpected MGWI size");

        Verilated::commandArgs(argc, argv);
        Vscheduler_top top;
        top.clk = 0;
        top.rst_n = 0;
        top.preload_valid = 0;
        top.run_valid = 0;
        top.result_ready = 1;
        top.trace_ready = 1;
        for (int i = 0; i < 6; ++i) {
            half_cycle(top, 0);
            half_cycle(top, 1);
        }
        top.rst_n = 1;

        for (size_t word = 0; word < model.size() / 2; ++word) {
            top.preload_addr = static_cast<uint16_t>(word);
            top.preload_data = static_cast<uint16_t>(model[2 * word]) |
                               (static_cast<uint16_t>(model[2 * word + 1]) << 8);
            top.preload_valid = 1;
            bool transferred = false;
            while (!transferred) {
                half_cycle(top, 0);
                transferred = top.preload_ready;
                half_cycle(top, 1);
            }
            top.preload_valid = 0;
        }
        do {
            half_cycle(top, 0);
            half_cycle(top, 1);
        } while (!top.preload_ready);

        top.run_valid = 1;
        do {
            half_cycle(top, 0);
            const bool accepted = top.run_ready;
            half_cycle(top, 1);
            if (accepted) top.run_valid = 0;
        } while (top.run_valid);

        uint64_t trace_index = 0;
        uint64_t clocks = 0;
        std::vector<uint8_t> output;
        bool saw_last = false;
        while (!top.done) {
            half_cycle(top, 0);
            const bool trace_transfer = top.trace_valid && top.trace_ready;
            const bool result_transfer = top.result_valid && top.result_ready;
            if (trace_transfer) {
                if (compare_trace) {
                    if (trace_index >= expected_trace.size())
                        throw std::runtime_error("RTL emitted extra trace event");
                    compare_event(expected_trace[trace_index], top, trace_index);
                }
                if (trace_output)
                    write_actual_event(trace_output, top);
                ++trace_index;
            }
            if (result_transfer) {
                if (saw_last) throw std::runtime_error("byte after result_last");
                output.push_back(top.result_data);
                saw_last = top.result_last;
            }
            half_cycle(top, 1);
            if (++clocks > UINT64_C(350000000)) {
                std::ostringstream message;
                message << "scheduler timeout trace=" << trace_index
                        << " cycle_count=" << top.cycle_count;
                throw std::runtime_error(message.str());
            }
        }

        if (compare_trace && trace_index != expected_trace.size())
            throw std::runtime_error("trace ended early");
        if (trace_output) {
            trace_output.flush();
            if (!trace_output)
                throw std::runtime_error("cannot finish actual trace output");
        }
        if (!saw_last) throw std::runtime_error("missing result_last");
        if (output != expected_output) {
            std::size_t mismatch = 0;
            while (mismatch < output.size() &&
                   mismatch < expected_output.size() &&
                   output[mismatch] == expected_output[mismatch]) {
                ++mismatch;
            }
            std::ostringstream message;
            message << "formatted result mismatch at byte " << mismatch
                    << " actual_size=" << output.size()
                    << " expected_size=" << expected_output.size();
            if (mismatch < output.size())
                message << " actual=0x" << std::hex
                        << static_cast<unsigned>(output[mismatch]);
            if (mismatch < expected_output.size())
                message << " expected=0x" << std::hex
                        << static_cast<unsigned>(expected_output[mismatch]);
            throw std::runtime_error(message.str());
        }

        std::printf(
            "SIM_SCHEDULER=PASS events=%llu bytes=%zu cycles=%u "
            "sample_hash=%016llx logits_hash=%016llx steps=%u\n",
            static_cast<unsigned long long>(trace_index), output.size(),
            top.cycle_count,
            static_cast<unsigned long long>(top.observed_sample_hash),
            static_cast<unsigned long long>(top.observed_logits_hash),
            top.observed_steps);
        top.final();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "SIM_SCHEDULER=FAIL %s\n", error.what());
        return 1;
    }
}
