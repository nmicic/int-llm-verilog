# Phase 1A area review and the three disproven cuts

Date: 2026-08-26; final measurements added 2026-08-27

Local diagnostic record, not release evidence. Baseline measured from
`build/core-fit-ice40/report-post-review-restore.json`: **5,214 / 5,280 packed
LCs**, 4,537 LUT4, 574 carry, 12 EBR, 2 SPRAM, 1 DSP, 21.03 MHz at a 12 MHz
target. Exact scheduler PASS, 69,893 events, 417 bytes, 208,755,129 cycles.

## 1. Three proposed cuts were implemented and all three lost area

| Experiment | Packed LCs | Delta |
|---|---:|---:|
| Accepted baseline | 5,214 | — |
| Shared slot-address adder | 5,244 | **+30** |
| Extractable one-hot FSM | 5,389 | **+175** |
| Upstream scratch limb mux | 5,280 | **+66** |

All three were derived from a per-cone LUT census over the netlist. **That
method does not support subtraction on this design, and the cuts are withdrawn.**

### Why the method was wrong

Yosys flattens before ABC, and ABC optimizes across the whole combinational
netlist. A LUT is *named* after the net its cone eventually terminates at, so
when two cones share logic, the shared LUTs are attributed to whichever name
won. Cone totals like "DATAIN 585 LUT" and "ADDRESS 427 LUT" are therefore
**terminal attributions, not independently removable costs.** Removing a cone
re-partitions the naming; it does not remove the shared logic. Worse, each
proposed replacement introduced explicit structure — dedicated registers, a
dedicated adder, per-source limb muxes — that ABC could no longer share, so a
shared implementation was traded for an unshared one.

Per experiment:

- **Shared address adder (+30).** The 23 `base + offset` expressions were never
  23 adders. ABC had folded them into the single 27-way selection tree, and
  constant bases with aligned low bits (`MEM_AL = 352 + attn_source`) were
  already concatenations, not adds. Splitting into `mem_base`/`mem_offset`
  registers added ~21 flip-flops and forced one real 12-bit adder into a path
  where the arithmetic had previously been absorbed into the mux select.

- **Extractable one-hot FSM (+175).** 191 one-hot flip-flops against 8 binary
  ones is +183 FFs, each burning an LC unless it pairs with a LUT. The decode
  saving never appeared because ABC already shares the binary decode across the
  234 case arms. One-hot wins where flip-flops are abundant relative to LUTs;
  on iCE40 an LC *is* a LUT plus a flip-flop, so at 98% LC utilization that
  trade is backwards. The other FSMs Yosys one-hot encoded have 3–18 states,
  where the trade is nearly free — generalizing from them to a 191-state
  register was the error.

- **Upstream limb mux (+66).** Narrowing `shared_wide_bus` to 16 bits needs a
  4:1 limb mux on *every* source. Fifteen sources at 16 bits costs more than
  the 48 bits by 15 ways that it saves, and the zero-compare accumulator added
  state on top.

**Standing conclusion: the area effect of any cut on this design must be sized
by synthesis, not by reading a netlist census.** The implement-measure-revert
loop used here is the correct and cheap way to do it.

## 2. The transport budget is now measured

The earlier version of this review correctly stopped optimization until the
real wrapper existed. That work is now complete. The board top has only the six
committed pins, a 115200-8N1 UART, the exact byte-stuffed frame protocol, all
five terminal transport errors, a streamed RESULT encoder, and a 64-byte chunk
buffer mapped into one EBR.

The first full wrapper measured **5,709 LCs**, 495 above the 5,214-LC core
probe. Removing redundant transport state brought the default synthesis to
5,644 and `-dffe_min_ce_use 4` to 5,604. Those numbers replaced the speculative
200–300-LC table; there is no longer a transport reserve estimate in the fit
decision.

The final comparison is **5,214 LCs for the core-only probe versus 5,256 LCs
for the complete six-pin board top: +42 LCs net**. This is a whole-design delta,
not a separable UART cell count. The 34 probe-facing I/O signals collapsed to
six real pins, allowing ABC to optimize result/error/busy/done logic across the
former output barriers, while seven EBRs replaced the loader's schema decode.
Those two effects paid for almost all of the UART, framing, acknowledgement,
and chunk-control logic.

Transport simulation covers ten protocol cases, every transport error, the
LOAD_FINAL acknowledgement barrier, and randomized receive/transmit stalls.
The physical UART test covers the divisor-104 receiver and transmitter.
Full-system simulation sends each 29,944-byte fixture as 468 acknowledged load
frames before observing the result.

## 3. The cut that closed the device

The strict loader originally decoded the fixed 1,184-byte MGWI header, config,
and tensor index with logic and counters. Those bytes are a format/schema
constant, not model payload. `mgwi_loader.sv` now compares each incoming schema
byte with a synchronous initialized EBR ROM and reads the expected error class
from the same table. All weights and raw tensor payload bytes are still loaded
at runtime into SPRAM; no checkpoint data, result data, or scratch state is
initialized by the bitstream.

This was an implement–measure cut, not a cone-cost forecast:

| Measurement | Before schema ROM | After schema ROM |
|---|---:|---:|
| Board-top Yosys LUT4 | 4,879 | 4,679 |
| Board-top carry cells | 643 | 528 |
| EBR | 13 | 20 |
| SPRAM | 2 | 2 |
| DSP | 1 | 1 |

Yosys drops constant unused ROM lanes, so the 2-Kbyte declaration occupies
seven additional physical EBRs rather than eight. The synchronous read adds a
prefetch state; loader behavior remains exact over all 22 cases and randomized
stalls.

After the ROM cut, the packing sweep changed. The measured
`dffe_min_ce_use` results were 5,275 (default/1), 5,256 (2), 5,279 (3), 5,269
(4), 5,257 (5), and 5,300 (6). The release flow therefore pins
`-dffe_min_ce_use 2`.

## 4. Final placed-and-routed result

The deterministic seed-1 board build now completes without a timing override:

| Resource or metric | Final result |
|---|---:|
| Logic cells | **5,256 / 5,280 (99%)** |
| Free logic cells | **24** |
| Yosys LUT4 | 4,656 |
| Yosys flip-flops | 1,180 |
| Yosys carry cells | 529 |
| EBR | 20 / 30 |
| SPRAM | 2 / 4 |
| DSP | 1 / 8 |
| I/O | 6 / 39 |
| Global buffers | 5 / 8 |
| Target clock | 12.00 MHz |
| Routed maximum frequency | **20.77 MHz** |

Two complete synth→place-and-route→pack builds produced byte-identical
bitstreams with SHA-256
`92c9c86f39f4acc3b183f5a209ec0a6595cf37e7e27c4e125a2bf38c63bce169`.
This is simulation/device-fit evidence, not a physical-board claim. The
24-cell margin is real but small; board validation must use this exact flow and
cannot absorb optional debug logic.

The refreshed pre-scheduler fit probe also reflects the schema ROM and current
streamed FNV interface: 1,833 LCs, 14 EBR, 2 SPRAM, 1 DSP, 6 I/O, and 31.53 MHz.
It is now below the original 2,112-LC warning threshold.

## 5. Further negative probes

Four smaller experiments were also synthesized and reverted:

| Experiment | Packed delta |
|---|---:|
| Deduplicate transport response metadata | +52 LCs |
| Encode internal frame kind in two bits | +34 LCs |
| Remove the `error_sent` latch | +79 LCs |
| Move FNV multiply toward the DSP path | +31 LCs |

The FNV experiment passed every reference vector before its area result was
rejected. Together with the earlier address/FSM/bus experiments, these results
reinforce the standing rule: retain a change only after exact simulation and a
full packed-LC measurement.

The xorshift path remains unchanged. Horizontal microcode was not attempted;
the measured loader-ROM cut closed the device without risking a rewrite of the
passing 191-state scheduler.
