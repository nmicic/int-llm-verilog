# Simulation harnesses

The Verilator harnesses cover primitive vectors, strict loader behavior,
physical UART timing, framed transport/error handling, the complete ordered
inference trace, and full canonical/corrupt/malformed runs through the streamed
transport-to-core boundary. They drive bytes, handshakes, reset, and randomized
stalls and compare captured RTL output; they do not compute model results.

Run all implemented development gates with `make phase1a-development`, or one
gate with `python3 tools/phase1a_gate.py --development GATE`. Release records
require a clean committed tree and are produced separately.

The Phase 2B harnesses exercise arithmetic primitives, the byte-only corpus
service, and full config-C training through one and 32 steps. Randomized memory
and event stalls may change cycle counts but must not change any ordered event.
The harness returns corpus bytes and serializes RTL outputs; all dataset and
training semantics remain in SystemVerilog. Run `make phase2b-development`, or
record the accepted clean-commit simulation leaf with `make phase2b-record`.
