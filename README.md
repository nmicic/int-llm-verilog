# int-llm-verilog

Bit-exact MicroGPT training and inference in synthesizable SystemVerilog, with
Q16.48 inference arithmetic, packed uniform-F12 weights, and an open-source
FPGA toolchain.

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017312)

## Completed results

- **Inference on a physical ULX3S.** At 25 MHz, the ECP5-12F generated 20 names
  across 122 sampled positions in 8.02 seconds from the run command to the
  result. All 417 output bytes matched the reference. The corrupt and malformed
  checkpoints also produced their expected responses. [Board captures and timing](docs/hardware/ulx3s-12f/README.md)
- **Training in RTL simulation.** The scheduled core ran forward propagation,
  backpropagation, and Adam updates for all 14,272 parameters over 32 steps.
  Its 100-event trace matched the quantized C reference under deterministic
  and randomized stalls. On the ECP5-85F, post-route timing analysis placed
  the core's maximum clock at 44.01 MHz against a 25 MHz target. [Training results](docs/architecture/phase2b-fit-memory-plan.md)

## Bootstrap

The default target validates every immutable artifact in `MANIFEST.sha256`,
the MGWI layout, the packed-to-wide round trip, deterministic fixture
regeneration, the repository tooling tests, all 9 vendored training-oracle
tests, and the two-binary 5,000-step baseline gate. If `input.txt` is absent,
that baseline fetches it through the pinned size-and-hash-checking fetcher.
[IMMUTABLE.md](IMMUTABLE.md) defines the reference-regeneration policy.

    make bootstrap
    make input                   # fetch and verify the training corpus
    make doctor                  # report local tool versions
    make doctor-json             # save tool identity under build/
    make phase1a-development     # inference simulation and device fit for UP5K
    make phase2a-development     # ECP5 inference, cross-trace comparison, and device fit
    make phase2b-development     # behavioral config-C training simulation
    make phase2b-fit-development # scheduled training simulation, synthesis, and routing
    make phase2b-all-development # both training implementations

The development targets run against the current tree. The ECP5 flow uses
Verilator, Yosys, nextpnr-ecp5, and Project Trellis/ecppack. The toolchain
profile and the synthetic ECP5 inference target are documented in
[Toolchains](toolchain/README.md) and [ECP5 target](docs/architecture/phase2a-target.md).

From a clean commit, `make phase2b-all-record` runs both training producers
and writes evidence to `build/evidence/`. The behavioral producer checks
primitives, corpus processing, and the one-step and 32-step comparisons for
`training_core.sv`. The scheduled-core producer runs lint, exact simulation,
synthesis, and place-and-route for `training_fit_core.sv`. Both cores use the
same pinned state hashes. `make verify-train-ecp5` checks all five records
against the definitions in [release-gates.json](release-gates.json).

The GitHub Actions workflow runs `make bootstrap` on pushes and pull requests.

The default artifact bootstrap and MGWI inspection use the Python standard
library. NumPy is needed only for the pack, unpack, and width-analysis
subcommands in tools/mgwi_pack.py.

## Inference verification

The simulation compares intermediate RTL values against the C reference. The
ULX3S UART capture checks the bytes emitted by the FPGA for each fixture.

| Check | Measured result |
|---|---:|
| Primitive vectors | 11,750 reference + 2,268 packed + 9,332 integer |
| Ordered trace | 69,893 / 69,893 records |
| Canonical output | 417 bytes, both observer hashes exact, 122 steps |
| Corrupt output | 417 bytes, expected `b10c3a08150e95c6` logit hash |
| Malformed output | 13 bytes, `RTL_ERROR=0a`, zero inference cycles in simulation |

A separate UP5K synthesis and place-and-route build used 5,256 of 5,280
logic cells, 20 EBRs, two SPRAMs, one DSP, and six I/O pins. It reached
20.77 MHz against a 12 MHz constraint. Two builds produced the same bitstream
SHA-256, `92c9c86f39f4acc3b183f5a209ec0a6595cf37e7e27c4e125a2bf38c63bce169`.
The chunk buffer and loader schema tables occupy EBR, and the model weights
arrive at runtime in SPRAM. [Inference area measurements](docs/architecture/phase1a-area-review.md)

## Exact model contract

Inference consumes the packed image directly. F12 changes checkpoint storage
only. Activations, accumulators, fixed-point functions, RNG, observers, and
sampling follow the signed Q16.48 reference.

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
and FNV-1a behavior follow the vendored C oracle exactly.

The canonical checkpoint produces these observers and output.

- Sample hash `0f6b22da7c9b715b`
- Raw-logit hash `0610f72f01c199cb`
- 122 sampled positions and the 20 names in [expected_output.txt](expected_output.txt)

RTL computes the final `RTL_GATE` from the sample hash, raw-logit hash, and
step count. The corrupt fixture has a valid MGWI structure and reaches
inference. It preserves the names and sample hash while changing the raw-logit
hash to `b10c3a08150e95c6`, which produces the expected `RTL_GATE=FAIL`.
The malformed fixture produces the 13-byte loader response `RTL_ERROR=0a\n`
before inference begins. [Output and loader-error formats](SPEC.md)

## Hardware boundary

The host sends checkpoint bytes, receives status frames, and compares the
captured result with the reference. The FPGA parses the model, performs
fixed-point arithmetic, advances the RNG, computes both hashes, samples the
names, and formats the result.

The ULX3S v3.0.8 bench build used the ECP5 inference scheduler with a
4,096-word scratch RAM and a UART BREAK reset. Each fixture started a fresh
session. The host sent the 29,944-byte image in 468 chunks over 115200-baud
8N1 UART.

The board wrapper uses byte-stuffed, `0xc0`-delimited frames. The host sends
1–64 bytes per `LOAD_CHUNK` or `LOAD_FINAL` frame and waits for a
`LOAD_ACK` with the cumulative byte count. The wrapper holds the result
stream until the closing delimiter of the final acknowledgement. A valid
image takes a separate, empty `RUN` frame. The malformed image returns its
error immediately after acknowledgement.

The Python standard-library host compares the decoded `RESULT` payload with
the expected file and logs `READY` and `LOAD_ACK` separately.
[UART host](tools/uart_host.py) · [Wire protocol](SPEC.md)

## Training implementation and device fit

The Phase 2B-fit training design uses T1/config C with
`p=12/16,g=2/8,m=24/32,v=30/32`. Its four full-model state arrays occupy
156,992 bytes. The scheduled layout allocates 49,152 activation/scratch bytes,
for a measured 206,144-byte subtotal within the 212,736-byte acceptance bound.
The 96,227-byte dataset index and 105 bytes of array-shaped registers bring
the logical grand total to 302,476 bytes.

The scheduled core uses 157 of 208 EBRs, 5 of 156 DSPs, 12,205 flip-flops,
and 26,179 of 83,640 logic sites on the ECP5-85F. With synthetic six-pin
constraints, seed 1 converged in 542,142 router iterations under a fixed
600,000-iteration budget. Post-route timing analysis reported 44.01 MHz
against the 25 MHz target.

| RTL simulation | Ordered events | Final state hash |
|---|---:|---|
| One training step | 7 | `4f248e34782a6160` |
| 32 training steps | 100 | `da975cbecc95c003` |

The two stall modes took different cycle counts and produced byte-identical
traces for both runs. Five-seed C experiments separately measured convergence
for this quantization. [Ordered state hashes](reference/phase2b_config_c_oracle.json) · [C convergence measurements](reference/training/results/replication-int8.json)

The behavioral training model declares 371,072 bytes of flat training state
and 430,536 bytes across its state, activation, backward, and work arrays.
The scheduled core maps its model state and work arrays to FPGA memory.
[Numeric conformance](docs/architecture/phase2b-training-simulation.md) · [Memory schedule and fit](docs/architecture/phase2b-fit-memory-plan.md)

## Provenance

The integer model and arithmetic are pinned to int-llm commit
0b4b6d04eb3e9e969d125804a154309eed3be9de. The uniform-F12 checkpoint is
pinned to int-llm-precision-ladder commit
7cc4b9400185b9774a59c3228ab4c8af60ee770b. The differential corpus comes
from the int-llm-sql reference lane at
6353817f5cdaa295cb7a8d2cc89eb4b0d4992e5d.

The vendored quantized training oracle includes its source, tests, and
measurement evidence. [Training oracle](reference/training/) · [Provenance](reference/training/PROVENANCE.md)

The inference corpus comes from `model/uniform-f12.mgw`, the F12-grid
checkpoint stored as int64 words, and its packed MGWI equivalent.
`model/model-wide.mgw` is the unrounded Q16.48 training reference.
Reduced-precision training uses the config-C reference and its ordered state
hashes. [Reference builds and regeneration commands](reference/README.md)

Training uses Karpathy's public
[makemore names dataset](https://github.com/karpathy/makemore/blob/988aa59e4d8fefa526d06f3b453ad116258398d4/names.txt)
at pinned commit `988aa59e4d8fefa526d06f3b453ad116258398d4`, after verifying SHA-256
`0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d`.

## Hardware-flow references

- [nextpnr](https://github.com/YosysHQ/nextpnr)
- [nextpnr constraints](https://github.com/YosysHQ/nextpnr/blob/main/docs/constraints.md)
- [ULX3S board constraints](https://github.com/emard/ulx3s/blob/master/doc/constraints/ulx3s_v20.lpf)
- [ECP5 data sheet](https://www.latticesemi.com/-/media/LatticeSemi/Documents/DataSheets/ECP5/FPGA-DS-02012-3-4-ECP5-ECP5G-Family-Data-Sheet.ashx?document_id=50461)

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Licensed under [Apache-2.0](LICENSE).
