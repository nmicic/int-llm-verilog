# Phase 2A ECP5 development target

This target definition is committed before Phase 2A validation work, as
required by SPEC §10. Recording evidence for this synthetic 85F inference
target depends on the three Phase 1A physical-board checks. Inference on the
physical ULX3S ECP5-12F is documented separately.
[ULX3S board captures](../hardware/ulx3s-12f/README.md)

## Declared target

- final target top module: `ecp5_top`
- device: `LFE5U-85F`
- package: `CABGA381`
- speed grade: `6`
- direct input clock: 25 MHz
- nextpnr seed: `1`
- constraints: `constraints/ecp5-85f-cabga381-synthetic.lpf`
- programming method for this synthetic target: none

Speed grade 6 is the conservative, commonly available 85F/CABGA381 grade.
The 25 MHz clock is a modest declared design target above the Phase 1A 12 MHz
clock and matches a common direct ECP5 board oscillator without requiring a
PLL. Neither choice is a board measurement.

The LPF constrains six package-valid pins for clock, reset, UART, and two
status outputs. The pin set is synthetic. It is sufficient to prevent
unconstrained-I/O place-and-route results, but it must be replaced or reviewed
against schematics before any future physical use.

## Toolchain pin

`toolchain/ecp5-source-arm64.lock.json` records the exact local tool profile.
`nextpnr-ecp5` is built from the official `nextpnr-0.11.1` source archive,
SHA-256 `2af682d94abf3f3e116f2fad36dc7db314fa93bfbb185e63619f2ec4f5fe40dc`,
for only the required 85K database. It is compiled against Homebrew Project
Trellis `1.4_9`; `ecppack` comes from the same Trellis installation.

`make smoke-ecp5` exercises Yosys `synth_ecp5`, strict nextpnr placement and
routing, and `ecppack` against the synthetic LPF. That target proves toolchain
operation only. It is not a MicroGPT gate and cannot create Phase 2A PASS
evidence.

## Development implementation

`rtl/ecp5/` now supplies runtime-loaded DP16KD memory adapters, the selected
single 16 x 16 multiply boundary, reset synchronization, 25 MHz UART PHY, and
`ecp5_top`. `tools/phase2a_gate.py --development` repeats the exact simulation
ladder, compares Phase 1A and ECP5 ordered event traces, asserts hard-block
inference from the synthesized JSON netlist, and runs strict P&R and packing.
Its recording mode is independently locked on the three Phase 1A physical
evidence leaves.

One local dirty-tree development probe measured 43 DP16KD blocks, exactly one
MULT18X18D, 5,610 of 83,640 routed TRELLIS_COMB cells, and 56.38 MHz against
the 25 MHz constraint. These numbers are a local development measurement, not
clean-commit release evidence and not a physical-board result.
