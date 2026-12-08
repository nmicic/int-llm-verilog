# int-llm-verilog

Bit-exact Q16.48 MicroGPT inference in synthesizable Verilog, with uniform-F12
stored weights, canonical MGW checkpoints, and open-source FPGA flows.

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md)

> **Status:** Phase 1A RTL, exact simulation, synthesis, deterministic
> place-and-route, and bitstream packing are implemented. The current board top
> routes at **5,256 / 5,280 LCs** and **20.77 MHz** for the 12 MHz target; two
> complete builds reproduce bitstream SHA-256 `92c9c86f39f4acc3b183f5a209ec0a6595cf37e7e27c4e125a2bf38c63bce169`.
> Physical iCEBreaker runs are still pending, so this remains a
> simulation/device-fit result, not a Phase 1A hardware claim.
> Phase 2A adapter RTL and its real ECP5 simulation/CAD producer now exist in
> development mode. Recording is hard-locked until the three iCE40 hardware
> leaves pass; no Phase 2A PASS, release, or silicon claim is made here.
> Phase 2B-num config-C numeric conformance is implemented: arithmetic,
> dataset, one-step, and 32-step RTL comparisons pass exactly under
> deterministic and randomized stalls. Phase 2B-fit is complete: its scheduled
> core reproduces the same seven-event `stop_after=1` and 100-event
> `stop_after=32` traces under both stall modes, ending at state hashes
> `4f248e34782a6160` and `da975cbecc95c003`. The strict seed-1 route uses
> 26,179 logic sites, 12,205 FFs, 157 EBRs, and five DSPs, and reaches
> **44.01 MHz** for the 25 MHz target. This is simulation, synthesis, and
> place-and-route against a synthetic LPF, not an ECP5 silicon claim.

## Target order

| Order | Phase | Target | Goal | Current state |
|---:|---|---|---|---|
| 1 | 1A | nextpnr-ice40, UP5K-SG48 | Bit-exact inference | Simulation/P&R complete; physical blocked |
| 2 | 2A | nextpnr-ecp5, LFE5U-85F | Bit-exact inference port, no silicon claim | Development implementation exists; validation blocked on 1A |
| 3 | 2B-num | ECP5 RTL simulation | Reduced-precision numeric conformance | Exact 1/32-step simulation implemented |
| 4 | 2B-fit | nextpnr-ecp5, LFE5U-85F | Scheduled config-C training device fit | Exact simulation and strict synthetic P&R complete |
| — | 1B | iCE40 training | Retired from accepted scope | T3 partial training is viable but unaccepted |

The accepted closing plan is recorded in `archive/SCOPE_DECISION.md`: finish
bit-exact inference on real iCE40 silicon, port inference through the complete
ECP5 simulation/synthesis/P&R/packing flow without a silicon claim, then
demonstrate reduced-precision training of all 14,272 parameters first as exact
ECP5 RTL numeric conformance and then as a synthesizable scheduled design that
fits and routes on LFE5U-85F. Full-model iCE40 training does not fit; partial
T3 training fits but is not accepted scope.

The Phase 1 reference board is iCEBreaker v1.1a:

- Lattice iCE40UP5K-SG48;
- direct 12 MHz board clock, without a PLL;
- active-low user reset on pin 10 with synchronized release;
- UART RX/TX at 115200 8N1 for runtime model loading and result output;
- active-low status LEDs: red pin 11 for core or transport errors, and green
  pin 37 for core busy;
- Yosys synth_ice40 with device u, SPRAM, and DSP inference;
- nextpnr UP5K/SG48 at 12 MHz with seed 1;
- strict timing, with no timing-failure override.

The Phase 2 simulation resource reference is LFE5U-85F/CABGA381. Its package,
speed grade 6, 25 MHz clock, `ecp5_top`, synthetic LPF, and complete pinned
Trellis flow are recorded in `docs/architecture/phase2a-target.md`. No ECP5
board is owned or planned, so Phase 2 makes no silicon claim.

## Bootstrap

The default target validates every immutable artifact in `MANIFEST.sha256`,
the MGWI layout, the packed-to-wide round trip, deterministic fixture
regeneration, the repository tooling tests, all 9 vendored training-oracle
tests, and the two-binary 5,000-step baseline gate. If `input.txt` is absent,
that baseline fetches it through the pinned size-and-hash-checking fetcher.
`IMMUTABLE.md` defines the reference-regeneration policy; implementation tools
are deliberately reviewed and tested rather than self-pinned in the manifest.

    make bootstrap
    make input          # fetch and verify the training corpus when needed
    make doctor
    make doctor-json    # ignored machine-readable identity under build/
    make smoke-ice40
    make smoke-ecp5     # pinned synthetic-target toolchain smoke only
    make phase1a-development  # run implemented leaves; never records evidence
    make phase2a-development  # real ECP5 work; never records evidence yet
    make phase2b-development  # exact config-C training simulation; no evidence
    make phase2b-fit-development  # scheduled fit simulation/CAD; no evidence
    make phase2b-all-development  # both Phase 2B implementations; no evidence

`make smoke-ice40` builds a tiny, fully constrained iCEBreaker bitstream. It
proves the local Yosys/nextpnr/IceStorm path only; it does not claim MicroGPT
inference. `make phase1a-development` runs the real Phase 1A simulation and CAD
commands on the current tree but deliberately cannot create release evidence.
After the implementation is reviewed, committed, and clean,
`make phase1a-record` produces commit-bound evidence and `make verify-ice40`
asserts it. `make phase2a-development` runs the ECP5 adapter, exactness,
cross-trace, synthesis, routing, and reproducible-packing ladder but cannot
write release evidence. `make phase2a-record` refuses to start until all three
iCE40 hardware leaves pass. The Phase 2B producer is independent of that
physical prerequisite. `make phase2b-record` records the behavioral numeric
leaf, `make phase2b-fit-record` records the four scheduled-fit leaves, and
`make phase2b-all-record` runs both producers from a clean commit.
`make verify-train-ecp5` asserts all five leaves. Physical-board and Phase 2A
release aggregates remain red.

`make doctor` reports tools without changing the system. Phase 1 requires
Yosys, Verilator, nextpnr-ice40, and IceStorm. Phase 2 additionally requires
nextpnr-ecp5 and Project Trellis/ecppack; having the packer alone is not a
usable ECP5 flow.

Release gates use `release-gates.json` and clean-commit evidence under ignored
`build/evidence/`. `tools/phase_gate.py` only asserts evidence; it never
performs a gate. `tools/phase1a_gate.py` is the tracked producer for the ten
implemented simulation/synthesis leaves; its default mode refuses a dirty tree,
removes stale PASS records, runs exact commands, measures their outputs, and
records source/tool/input/output identities. `tools/hw_gate.py` separately
produces the three physical leaves because it must coordinate an already-open
UART endpoint with SRAM programming and record FTDI/board identity. Its PTY
loopback is development-only; no physical PASS exists yet. Phase 1 evidence is
bound to the tracked `toolchain/ice40-homebrew-arm64.lock.json` profile. The
lock identifies one environment; it is not a hermetic-build claim.

`tools/phase2a_gate.py` is the corresponding producer for ten decomposed ECP5
leaves. Its development mode cannot write JSON evidence, while recording mode
checks the three Phase 1A physical leaves before it runs any Phase 2A gate.
The ECP5 profile is pinned by `toolchain/ecp5-source-arm64.lock.json`.
`tools/phase2b_gate.py` records the config-C primitive, corpus, one-step, and
32-step comparisons for the behavioral `training_core.sv` as the single
`train-num-ecp5` leaf. `tools/phase2b_fit_gate.py` separately records lint,
exact simulation, synthesis, and place-and-route for the scheduled
`training_fit_core.sv`. The two implementations are tied by the same pinned
one-step and 32-step state hashes; passing the numeric leaf does not imply that
the fit top ran.
Full-model iCE40 training and its former placeholder gate are retired.

The accepted device-fit result is:

| Check | Measured result |
|---|---:|
| Primitive vectors | 11,750 reference + 2,268 packed + 9,332 integer |
| Ordered trace | 69,893 / 69,893 records |
| Canonical output | 417 bytes, both observer hashes exact, 122 steps |
| Corrupt output | 417 bytes, expected `b10c3a08150e95c6` logit hash |
| Malformed output | 13 bytes, `RTL_ERROR=0a`, zero inference cycles |
| Board resources | 5,256 LCs, 20 EBR, 2 SPRAM, 1 DSP, 6 I/O |
| Routed clock | 20.77 MHz at a strict 12 MHz constraint |

The final chunk buffer and loader schema tables use EBR. The schema ROM holds
only fixed MGWI layout/error constants; all weight and raw tensor payload bytes
still arrive at runtime and reside in SPRAM. See
[`docs/architecture/phase1a-area-review.md`](docs/architecture/phase1a-area-review.md)
for the measured area history and rejected experiments.

The SHA-pinned GitHub Actions workflow runs `make bootstrap` on pushes and
pull requests. A full CAD workflow is added only when a checksum-pinned tool
bundle and real RTL gates exist; physical-board evidence remains separate.

The default artifact bootstrap and MGWI inspection use the Python standard
library. NumPy is needed only for the pack, unpack, and width-analysis
subcommands in tools/mgwi_pack.py.

## Exact model contract

Inference consumes the packed image directly. F12 changes checkpoint storage
only; activations, accumulators, fixed-point functions, RNG, observers, and
sampling remain bit-exact signed Q16.48.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| model/model-wide.mgw (Q16.48 training reference) | 115,576 | 466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb |
| model/uniform-f12.mgw (wide inference oracle) | 115,576 | 742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4 |
| model/uniform-f12.mgwi (RTL inference input) | 29,944 | 6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51 |
| tests/fixtures/uniform-f12-corrupt.mgwi | 29,944 | 2058ea8e2383bbf795306ebeb2bde80c903945b837269446d6adb0591bd9c6a4 |
| tests/fixtures/uniform-f12-malformed.mgwi | 29,944 | 7e5f3073c42dac6a16f54ce2099a9ce7644d406e72a64f60b7710b02195a801e |

The packed multiply is
`low64(arithmetic_shift_right(signed64_activation * signed16_weight, 12))`.
The general fixed-point multiply is
`low64(arithmetic_shift_right(signed64_a * signed64_b, 48))`.
Both use the full signed product before truncation. All additions, operation
order, the inference reciprocal, inverse square root, exponential, xorshift64,
and FNV-1a behavior follow the vendored C oracle exactly. Phase 1A does not
synthesize training-only logarithm, square root, CORDIC, Gaussian, shuffle, or
general signed-division machinery.

The canonical inference result is:

- sample hash 0f6b22da7c9b715b;
- raw-logit hash 0610f72f01c199cb;
- 122 sampled positions and the 20 names in expected_output.txt.

The final `RTL_GATE` is computed in RTL from those three computed observers;
it is not emitted by the C oracle. Exact output and loader-error grammars,
including the malformed fixture's `RTL_ERROR=0a` record, are defined in
[SPEC.md](SPEC.md).

The corrupt fixture has the same valid MGWI structure and must reach inference.
It preserves the names and sample hash but changes the raw-logit hash to
b10c3a08150e95c6, making the negative gate fail as intended. RTL must validate
the container, not reject a model merely because its whole-file SHA differs
from the canonical image.

## Hardware boundary

The board wrapper or simulation harness may move bytes, provide clock/reset,
apply backpressure, capture bytes, and compare captured output. It may not
parse the model on behalf of RTL, perform fixed-point or model arithmetic,
advance RNG state, compute observer hashes, precompute names, or format
computed results.

The same synthesized loader receives all three packed images through a
ready/valid byte stream: canonical and corrupt are accepted, while malformed
is rejected exactly as specified. The iCE40 release path loads MGWI into
runtime SPRAM; using a preinitialized ROM for the full-system acceptance gate
is nonconforming.

The physical UART cannot carry ready/valid sidebands. Its board wrapper uses
the byte-stuffed, `0xc0`-delimited frames defined in SPEC.md. The host sends
1..64-byte LOAD_CHUNK/LOAD_FINAL frames and waits for a cumulative-count
LOAD_ACK after every chunk before sending more; RUN is a separate empty frame.
This bounded stop-and-wait flow prevents UART RX overrun while the wrapper
drains each buffered chunk through core ready/valid. The wrapper holds core
result backpressure through the closing delimiter of the final LOAD_ACK, so
even an autonomous malformed-image RESULT follows that acknowledgement.
RESULT remains streamed.
Only its decoded payload is compared with an expected output file; READY,
LOAD_ACK, and terminal transport errors are status and never enter that file.

`tools/uart_host.py` implements that transport using only the Python standard
library. Start it first, then program or press reset so its open serial port
observes the one-shot READY frame. A physical gate uses a fresh reset and a
separate session for each fixture, for example:

    python3 tools/uart_host.py --port /dev/cu.usbserial-... \
      --model model/uniform-f12.mgwi --expected expected_output.txt \
      --output build/hardware/canonical.txt --mode run

Corrupt uses its fixture and `reference/expected_corrupt_output.txt` with
`--mode run`; malformed uses its fixture and
`reference/expected_malformed_output.txt` with `--mode no-run`. No such run is
claimed in the repository yet. The release producer, exact macOS port-discovery
and bench commands, persisted-byte layout, and dry-run boundary are documented
in [`docs/hardware/icebreaker-evidence.md`](docs/hardware/icebreaker-evidence.md).

See [SPEC.md](SPEC.md) for the normative contract and staged gates.

## Training stretch

Bit-exact Q16.48 remains the inference contract, not the accepted training
storage contract. The Phase 2B-fit target uses T1/config C:
`p=12/16,g=2/8,m=24/32,v=30/32`. Its four full-model state arrays occupy
156,992 bytes. The scheduled layout allocates 49,152 activation/scratch bytes,
for a measured 206,144-byte subtotal within the unchanged 212,736-byte
acceptance bound. The separately accounted dataset index is 96,227 bytes, and
the logical grand total is 302,476 bytes. The final scheduled top retains the
157/208-EBR allocation, uses 5/156 DSPs and 26,179/83,640 logic sites, and
routes at 44.01 MHz for the strict 25 MHz target. Seed 1 converges in 542,142
router iterations under a fixed 600,000-iteration budget. These measurements
use the synthetic six-pin LPF and make no physical-board claim.

The training gate compares RTL state word-for-word with the identically
quantized C oracle over `stop_after=1` and a pinned 32-step run. Both produce
exact 7-event and 100-event traces under deterministic and randomized stalls,
ending at state hashes `4f248e34782a6160` and `da975cbecc95c003`.
Five-seed C experiments separately establish convergence. The oracle is
vendored at
[`reference/training/src/microgpt_int.c`](reference/training/src/microgpt_int.c),
its provenance and inert-instrumentation gate live beside it, and the immutable
ordered contract is
[`reference/phase2b_config_c_oracle.json`](reference/phase2b_config_c_oracle.json).
It is not expected to reproduce the unquantized `model/model-wide.mgw`
checkpoint.

The current Phase 2B-num implementation is behavioral, clocked SystemVerilog.
It declares 371,072 bytes of flat training state and 430,536 bytes across its
state, activation, backward, and work arrays. That behavioral module itself
makes no ECP5 mapping or clock-feasibility claim. The separate scheduled fit
top reaches the exact 32-step completion boundary and passes synthesis and
strict place-and-route; its memory schedule and measured results are recorded in
[`docs/architecture/phase2b-fit-memory-plan.md`](docs/architecture/phase2b-fit-memory-plan.md),
and the numeric conformance boundary remains documented in
[`docs/architecture/phase2b-training-simulation.md`](docs/architecture/phase2b-training-simulation.md).

For completeness, full-model iCE40 training needs at least 198,464 bytes
(135.5% of its 146,432-byte on-chip memory) and is impossible on the board in
hand. T3 partial training of 1,984 embedding/head parameters with a frozen body
does fit at 100,160 bytes (68.4%), but Plan B was never accepted and is not a
remaining Phase 1A blocker. The measurements, caveats, and scope decision are
preserved in `archive/TRAINING_OPTIONS.md` and `archive/SCOPE_DECISION.md`.

## Provenance

The integer model and arithmetic are pinned to int-llm commit
0b4b6d04eb3e9e969d125804a154309eed3be9de. The uniform-F12 checkpoint is
pinned to int-llm-precision-ladder commit
7cc4b9400185b9774a59c3228ab4c8af60ee770b. The differential corpus comes
from the int-llm-sql reference lane at
6353817f5cdaa295cb7a8d2cc89eb4b0d4992e5d.
The reduced-precision training oracle and its measurement evidence are vendored
under [`reference/training/`](reference/training/); its historical lineage and
checkable file identities are recorded once in
[`PROVENANCE.md`](reference/training/PROVENANCE.md).

The inference corpus was generated from `model/uniform-f12.mgw`, the F12-grid
checkpoint stored as int64 words, and its packed MGWI equivalent. It was not
generated from the unrounded `model/model-wide.mgw`; that file remains the
Q16.48 training reference, while scoped reduced-precision training uses its own
quantized oracle/state gate. Exact generator builds and commands are in
[reference/README.md](reference/README.md).

Training uses Karpathy's public
[makemore names dataset](https://github.com/karpathy/makemore/blob/988aa59e4d8fefa526d06f3b453ad116258398d4/names.txt)
at pinned commit `988aa59e4d8fefa526d06f3b453ad116258398d4`, after verifying SHA-256
`0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d`.

Hardware-flow references:

- [nextpnr](https://github.com/YosysHQ/nextpnr)
- [nextpnr constraints](https://github.com/YosysHQ/nextpnr/blob/main/docs/constraints.md)
- [Project IceStorm iCEBreaker pins](https://github.com/YosysHQ/icestorm/blob/main/examples/icebreaker/icebreaker.pcf)
- [iCE40 UltraPlus data sheet](https://www.latticesemi.com/-/media/LatticeSemi/Documents/DataSheets/iCE/FPGA-DS-02008-2-4-iCE40-UltraPlus-Family-Data-Sheet.ashx?document_id=51968)
- [iCE40 SPRAM guide](https://www.latticesemi.com/-/media/LatticeSemi/Documents/ApplicationNotes/IK2/FPGA-TN-02022-1-4-iCE40-SPRAM-User-Guide.ashx?document_id=51966)
- [ECP5 data sheet](https://www.latticesemi.com/-/media/LatticeSemi/Documents/DataSheets/ECP5/FPGA-DS-02012-3-4-ECP5-ECP5G-Family-Data-Sheet.ashx?document_id=50461)

## Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Apache-2.0. See [LICENSE](LICENSE).
