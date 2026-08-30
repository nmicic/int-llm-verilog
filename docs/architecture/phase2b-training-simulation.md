# Phase 2B-num config-C numeric conformance

Phase 2B-num is the accepted **simulation-only** numeric deliverable. It compares
SystemVerilog-owned training semantics with the vendored, identically quantized
C oracle. It is not an ECP5 synthesis, place-and-route, timing, bitstream, or
silicon result.

## Acceptance boundary

`training_core` owns all semantic work:

- corpus parsing, document offsets, tokenizer construction, and the raw
  xorshift64 Fisher-Yates shuffle;
- RNG consumption and Gaussian initialization, including the nominally
  zero-standard-deviation WO and FC2 draws;
- forward loss, backward gradients, config-C rounding and saturation, Adam
  bias correction, and the 5,000-step cosine schedule denominator;
- all ordered observer hashes and quantizer counters.

The C++ harness owns only clock/reset, ready/valid driving, corpus-byte lookup,
randomized latency/backpressure, and TSV serialization of RTL outputs. It does
not parse the corpus or compute tokens, RNG, model arithmetic, gradients,
optimizer state, or expected hashes.

The accepted leaf, `train-num-ecp5`, runs:

1. 656 direct C-versus-SystemVerilog arithmetic and container vectors;
2. the full 228,145-byte dataset parse/shuffle in deterministic and randomized
   wait-state modes;
3. `stop_after=1` in both wait-state modes, comparing all seven ordered events;
4. the pinned 32-step run in both modes, comparing all 100 ordered events;
5. byte equality between the deterministic and randomized event traces.

Random stalls deliberately change cycle counts while every event field remains
identical. This distinguishes a real latency-insensitivity check from two
accidentally identical executions.

This leaf builds and executes `training_core.sv`, the behavioral numeric
implementation. It does not execute `training_fit_core.sv`. The scheduled fit
implementation has four separate leaves; the pinned one-step and 32-step state
hashes are the cross-implementation invariant.

## State representation

The oracle's store points are more subtle than the four persistent container
widths suggest:

- Gaussian initialization produces Q16.48 parameters. They remain Q16.48 for
  initialization, the first forward/backward pass, and its observers. The first
  Adam update stores all parameters into the signed p=12/16 container.
- Backward accumulation is Q16.48. The g=2/8 store occurs once per parameter at
  the optimizer boundary; rounding every accumulation would be a different
  algorithm. The backward-gradient observer therefore sees the full Q16.48
  gradient array.
- Adam m=24/32 and v=30/32 use signed linear containers; config C does not use
  the alternative square-root representation.

The simulation keeps the oracle-visible transient Q16.48 parameter and gradient
values explicitly, then uses the real narrow p/m/v codes after their defined
stores.

## Behavioral implementation and scheduled device-fit progress

The current behavioral implementation is a numeric oracle port, not a storage
or scheduling model. Its five flat state arrays are:

| Array | Declared storage | Bytes |
|---|---:|---:|
| `params_initial` | 64 × 14,272 | 114,176 |
| `params_code` | 16 × 14,272 | 28,544 |
| `gradients` | 64 × 14,272 | 114,176 |
| `adam_m_code` | 32 × 14,272 | 57,088 |
| `adam_v_code` | 32 × 14,272 | 57,088 |
| **State subtotal** | | **371,072** |

The config-C storage contract is 14,272 × (2 + 1 + 4 + 4) = **156,992
bytes**. The implementation therefore declares 2.36 times that state storage.
Including its `fwd_*`, `bwd_*`, and `work_*` arrays, the current bulk-array
declaration is **430,536 bytes**, versus the SPEC target of 156,992 state +
55,744 activation/scratch = **212,736 bytes**. Including 105 bytes of
array-shaped registers makes the behavioral source census 430,641 bytes. This
comparison is diagnostic: it does not change any target in SPEC §11.

The wide initial parameter live range is semantically required through the
first update. The separate Phase 2B-fit implementation overlays that
representation with the later packed parameter-and-moment layout under
`params_narrow`; it does not delete the required wide values. The behavioral
module's clocked tasks still sweep whole model phases without a memory-port
schedule, so Phase 2B-num itself makes no claim that `training_core.sv` maps to
EBR, synthesizes, routes, or meets a hardware clock.

The scheduled fit top implements the complete 32-step short run. Its
seven-event `stop_after=1` and 100-event `stop_after=32` traces are exact under
deterministic and randomized stalls, including every config-C Adam update,
gradient clear, and the final state hashes `4f248e34782a6160` and
`da975cbecc95c003`. Its state and scratch arrays retain the documented EBR
regions. The final netlist uses 26,179 placed logic sites, 12,205 FFs, 157
EBRs, and five DSPs, and routes at 44.01 MHz for the 25 MHz target. The route
uses seed 1 and converges in 542,142 iterations. Detailed memory and CAD
measurements are in
`docs/architecture/phase2b-fit-memory-plan.md`.

## Phase 2B-fit gate definition

Phase 2B-fit is represented by four implemented evidence leaves:

1. `train-fit-lint-ecp5` checks the synthesis-safe subset and rejects the
   Phase 2B-num behavioral exception.
2. `train-fit-sim-ecp5` runs the fit-oriented RTL against the same one-step and
   32-step oracle contract under deterministic and randomized stalls.
3. `train-fit-synth-ecp5` runs Yosys, proves the declared narrow containers and
   ported state infer into EBR, and reports all resources.
4. `train-fit-pnr-ecp5` runs strict nextpnr-ecp5 for LFE5U-85F/CABGA381 speed
   grade 6 at 25 MHz and seed 1 against the pinned synthetic LPF.

The implementation uses an explicit FSM with narrow traversal counters and a
declared EBR port count; it has no zero-time 14,272-element sweep. It uses real
16-bit parameter, 8-bit gradient, and 32-bit Adam m/v storage and overlays the
initial/widened parameter lifetime. Synthesis and routing use
`toolchain/ecp5-source-arm64.lock.json` and
`constraints/ecp5-85f-cabga381-synthetic.lpf` with strict timing and
clean-commit evidence. The six-pin constraints are synthetic; no ECP5 board or
silicon behavior is claimed.

The numeric invariant is binding: state hashes `4f248e34782a6160` and
`da975cbecc95c003` must remain unchanged. The measured state plus scheduled
activation/work allocation is 206,144 bytes against the unchanged 212,736-byte
bound. The original enumeration omitted the 96,227-byte dataset index; with
105 bytes of array-shaped registers, the separately reported logical grand
total is 302,476 bytes. This is a correction of the original census, not a
change to the accepted bound.

## Measured exact results

The independently checkable contract is
`reference/phase2b_config_c_oracle.json`, SHA-256
`013e8b4ef7f291a1fa570603fe3d727475192ee9c810f817bd07d1445e970adc`.
The behavioral `training_core.sv` runs produce:

| Run | Events | Final state hash | Deterministic cycles | Randomized cycles |
|---|---:|---|---:|---:|
| stop_after=1 | 7 | `4f248e34782a6160` | 1,337,133 | 1,632,496 |
| stop_after=32 | 100 | `da975cbecc95c003` | 1,337,767 | 1,633,243 |

The deterministic and randomized TSV files are byte-identical for each run.
Their SHA-256 values are:

- stop_after=1: `7f218a0c62ac1b597c6cbfc7a97e3e926de2996dba767f2ca7a5052776c56cac`;
- stop_after=32: `3015a5f39517988d350f119a0496bb0ab940ae453eee33f32d6744ec380a4d62`.

These values are re-measured by the producer rather than accepted from this
document. The five-seed, 5,000-step C convergence evidence remains a separate
statistical claim in `reference/training/results/replication-int8.json`.

The scheduled `training_fit_core.sv` runs produce the same event counts and
hashes at a hardware schedule:

| Run | Deterministic cycles | Randomized cycles |
|---|---:|---:|
| stop_after=1 | 1,712,930,298 | 1,713,225,311 |
| stop_after=32 | 11,545,964,464 | 11,546,259,605 |

For each stop count, its deterministic and randomized TSV files are
byte-identical even though their total cycle counts differ. The fit core also
rejects `stop_after` values outside `[1,32]` before starting.

## Commands and evidence

`make phase2b-development` exercises the behavioral numeric leaf and
`make phase2b-fit-development` exercises all four scheduled-fit leaves in
isolated development directories without touching PASS evidence. Their record
targets require a clean commit and atomically record commands, pinned tool
identities, inputs, outputs, hashes, counters, resources, timing, and cycle
measurements. `make verify-train-num-ecp5` and
`make verify-train-fit-ecp5` assert the separate coverage sets;
`make verify-train-ecp5` asserts all five leaves.

Full-model iCE40 training remains retired: it does not fit the UP5K, and the
technically viable T3 partial-training alternative was not accepted.
