# Phase 1A early iCE40 fit probe

Date: 2026-08-27

This is the refreshed mandatory pre-scheduler architecture checkpoint. It is a
local, uncommitted development measurement, not clean-commit release evidence
and not a physical-board result. The probe contains the strict MGWI loader,
the model and scratch `SB_SPRAM256KA` adapters, the single-DSP limb multiplier,
the serialized wide multiplier, reciprocal divider, inference fixed math, and
the streamed FNV observer path. It deliberately does not contain UART
transport or the transformer scheduler.

The original 2026-08-26 probe measured 2,837 LCs and triggered the required
2,112-LC stop-and-review. It was later stale because the FNV response became a
limb stream and schema validation moved into EBR. The current command and
result below supersede its resource table; the original architectural review
was still performed before scheduler work continued.

## Reproduction

The last committed source before the uncommitted implementation is
`30d3e4202beb9fb99ae58f4bd0655528ea217695`. The tools are Yosys `0.68+post`
(`c12172fbae8af5e20f6fb52e3d4e92d56ed587b6`) and the locally installed
nextpnr-ice40 build reported by the tracked toolchain profile.

```sh
yosys -l build/phase1a/fit-probe/yosys.log -p \
  'read_verilog -sv rtl/common/mgwi_loader.sv rtl/common/limb_mul16.sv rtl/common/limb_scratch_ram.sv rtl/common/wide_mul_serial.sv rtl/common/reciprocal_divider.sv rtl/common/wide_register_file.sv rtl/common/fixed_math_engine.sv rtl/common/fnv1a_byte.sv rtl/ice40/reset_synchronizer.sv rtl/ice40/spram16_adapter.sv rtl/ice40/fit_probe_top.sv; synth_ice40 -device u -spram -dsp -abc2 -dffe_min_ce_use 2 -top fit_probe_top -json build/phase1a/fit-probe/design.json; check; stat'

nextpnr-ice40 --up5k --package sg48 --seed 1 --freq 12 \
  --json build/phase1a/fit-probe/design.json \
  --pcf constraints/icebreaker-v1.1a.pcf \
  --asc build/phase1a/fit-probe/design.asc \
  --report build/phase1a/fit-probe/report.json \
  --log build/phase1a/fit-probe/nextpnr.log
```

No timing-failure override was used.

## Result

| Resource or metric | Result |
|---|---:|
| Placed logic cells | 1,833 / 5,280 (34%) |
| Yosys LUT4 cells | 1,494 |
| Yosys flip-flops | 563 |
| Yosys carry cells | 232 |
| EBR | 14 / 30 |
| SPRAM | 2 / 4 |
| DSP | 1 / 8 |
| I/O | 6 / 39 |
| Global buffers | 4 / 8 |
| Requested clock | 12.00 MHz |
| Routed maximum frequency | 31.53 MHz |

Synthesis completed without structural check failures, placement and routing
completed normally, and timing passed. The refreshed probe is 279 LCs below
the 2,112-LC (40%) warning threshold.

## Architecture decision

The stop-and-review decision was to continue Phase 1A with a strictly
serialized, memory-backed scheduler. The refreshed probe leaves 3,447 logic
cells, two SPRAMs, 16 EBRs, and seven DSPs while already accounting for the
complete arithmetic path and both intended SPRAM adapters. The implementation
constraints remain:

- retain one 16 x 16 DSP lane and one fixed-math engine; do not replicate
  arithmetic for Q/K/V, attention heads, logits, or observers;
- retain one 16-bit model SPRAM port and one 16-bit scratch/KV SPRAM port;
  assemble 64-bit values over four explicitly acknowledged memory transfers;
- place activations, KV, MLP, logits, probabilities, and formatting scratch
  in the scratch memory, never in wide distributed register arrays;
- implement traversal with narrow counters and explicit FSM states, and
  stream trace/result events with backpressure rather than buffering them;
- rerun synthesis and deterministic place-and-route as soon as the scheduler
  and again when UART transport are integrated. A successful early probe is
  not a waiver of the final 5,280-cell and 12-MHz requirements.

The final board top now routes at 5,256 / 5,280 LCs and 20.77 MHz. The probe's
purpose is therefore historical architecture control plus a reproducible
release leaf; it is not used to infer an unmeasured UART reserve.
