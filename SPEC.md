# Bit-exact MicroGPT RTL specification

This document is normative. MUST, MUST NOT, SHOULD, and MAY have their usual
requirements-language meanings.

## 1. Scope and status

The repository implements pinned one-layer MicroGPT inference as synthesizable
RTL. Stored weights are signed-int16 F12 codes in MGWI v1. Runtime inference
arithmetic remains signed Q16.48 with exact two's-complement behavior. The
inference source language is a synthesis-safe SystemVerilog subset accepted by
Yosys and Verilator; portability takes precedence over simulator-only syntax.
The scoped Phase 2B-num simulation-only exception is defined in §11.

Phase 1A inference RTL, exact simulation, deterministic iCE40 place-and-route,
and bitstream packing are implemented. Physical iCEBreaker validation remains
pending. Phase 2A ECP5 adapter RTL and a
development-only simulation/CAD producer exist, but the producer MUST NOT
record PASS until all three Phase 1A physical leaves pass. Phase 2B-num
config-C numeric conformance and its clean-commit simulation producer are
implemented and complete. Phase 2B-fit is defined in §11; its staged scheduled
implementation reproduces both the exact seven-event `stop_after=1` trace and
the 100-event `stop_after=32` trace through Adam and completion under both
stall modes. Its final seed-1 netlist uses 26,179 logic sites, 12,205 FFs,
157 EBRs, and five DSPs, and routes at 44.01 MHz for the 25 MHz target. The
four fit leaves and the five-leaf training aggregate are implemented. This is
a synthetic-constraint device-fit result and makes no ECP5 silicon claim.

## 2. Required phase order

1. Phase 1A: exact iCE40UP5K inference in simulation, synthesis, place and
   route, bitstream packing, then physical iCEBreaker validation.
2. Phase 2A: exact ECP5 inference through simulation, synthesis, place and
   route, timing, and bitstream packing, begun only after Phase 1A passes. No
   ECP5 silicon claim is in scope.
3. Phase 2B-num: reduced-precision full-model training in ECP5 RTL simulation,
   bit-exact against its identically quantized oracle over the pinned short
   gate.
4. Phase 2B-fit: the same config-C numerics in synthesizable scheduled RTL,
   demonstrated to fit and route on LFE5U-85F without a silicon claim.

Phase 1B iCE40 training is retired from the accepted scope. Full-model training
does not fit the UP5K; the technically viable T3 partial-training alternative
was not accepted. Phase 2A reuses the verified common core and is not
permission to create a second implementation of model mathematics.

## 3. Conformance boundary

The synthesized RTL MUST:

- receive the full MGWI byte stream;
- validate and parse its header, config, tensor index, offsets, shapes, tags,
  metadata, and byte order;
- perform all model and fixed-point arithmetic;
- advance the model RNG;
- calculate raw-logit and sample FNV-1a observers;
- sample tokens and format the complete lane result.

The simulation harness, UART utility, or storage service MAY:

- move uninterpreted bytes;
- drive clock and reset;
- insert arbitrary ready/valid stalls;
- capture output bytes and compare them to committed expected files;
- verify the SHA-256 of a fixture before transport.

It MUST NOT parse weights for RTL, calculate any expected intermediate,
perform a model operation, advance or precompute RNG state, precompute names
or logits, calculate observer hashes, or format computed output. Reference C
files are test oracles, not synthesis or runtime dependencies.

A simulation-only trace sink MAY serialize an RTL-emitted debug-event tuple to
the text grammar in reference/README.md. It MUST copy the event kind, indices,
and value without calculating, completing, reordering, or suppressing events.
This narrow serialization allowance does not permit the testbench to derive a
model value or to format the inference result stream.

The canonical and corrupt images MUST traverse the same synthesized loader and
core in fresh sessions. Whole-file SHA-256 is a host fixture identity check,
not an RTL acceptance rule: the structurally valid corrupt image must reach
inference.

## 4. Common-core streaming interface

The target-neutral top-level contract is synchronous to clk and uses an
active-low reset. Signal names may be wrapped at the board boundary, but the
semantics MUST remain:

| Signal | Direction | Meaning |
|---|---|---|
| clk | input | Common rising-edge clock |
| rst_n | input | Asynchronous assertion, synchronized release |
| model_valid | input | model_data and model_last are valid |
| model_ready | output | Core can accept one model byte |
| model_data[7:0] | input | Next MGWI byte, in file order |
| model_last | input | High with the final byte only |
| run_valid | input | Request inference after a valid model load |
| run_ready | output | Request can be accepted |
| result_valid | output | result_data and result_last are valid |
| result_ready | input | Receiver accepts one result byte |
| result_data[7:0] | output | Next formatted result byte |
| result_last | output | High with the final result byte only |
| busy | output | Load, validation, or inference is active |
| done | output | One-cycle completion pulse after final transfer |
| error[7:0] | output | Stable nonzero failure code until reset |

A transfer occurs only when valid and ready are both high. A producer MUST
hold data and last stable while stalled. The core MUST tolerate arbitrary
gaps and output backpressure without changing results. Exactly 29,944 bytes
with model_last on byte 29,943 form the current canonical image.

Reset MUST invalidate the loaded model, restore controller state, clear every
scratch location before its first read, and prevent unknown FPGA SRAM contents
from influencing output. Positive and corrupt hardware gates use separate
reset/load/run sessions.

The iCEBreaker wrapper SHOULD use its USB UART at 115200 8N1. A transport
program waits for readiness, sends bounded chunks with acknowledged flow
control, requests a run, and captures the result. UART uses the following
byte-stuffed envelope; bare text status lines MUST NOT be mixed with the
result:

- `END=0xc0`, `ESC=0xdb`, `ESC_END=0xdc`, and `ESC_ESC=0xdd`;
- a frame is `END`, one decoded type byte, zero or more decoded payload bytes,
  then `END`;
- an encoded payload byte `END` is sent as `ESC ESC_END`, and `ESC` is sent as
  `ESC ESC_ESC`; all other bytes are sent unchanged;
- consecutive `END` bytes outside a frame are ignored;
- host-to-board `0x01` is LOAD_CHUNK with 1..64 uninterpreted model bytes;
  `0x02` is LOAD_FINAL with 1..64 model bytes; `0x03` is RUN with no payload;
- board-to-host `0x80` is READY with no payload; `0x81` is RESULT and carries
  exactly the common-core result stream; `0x82` is LOAD_ACK and carries the
  cumulative number of model bytes accepted by the common core as u32
  little-endian; `0xff` is TRANSPORT_ERROR and carries one error-code byte.

After reset the wrapper emits READY. For each LOAD_CHUNK or LOAD_FINAL frame,
it MUST decode and validate the complete frame into a local buffer before
offering any payload byte to the common core. The buffer holds at most 64 raw
bytes. It then drains that buffer through `model_valid/model_ready`, asserting
`model_last` only on the last LOAD_FINAL byte. After, and only after, every
byte in that frame transfers, it emits LOAD_ACK with the new cumulative byte
count. A LOAD_CHUNK MUST leave the cumulative count below 29,944; LOAD_FINAL
MUST NOT take it above 29,944. A shorter LOAD_FINAL is deliberately passed to
the core and exercises LAST_EARLY.

The LOAD_FINAL acknowledgement is an ordering barrier. The wrapper MUST hold
the common-core `result_ready` low from the LOAD_FINAL transfer through the
complete LOAD_ACK frame, including its closing `END`. Only after that frame
closes may it accept a core result byte and open a RESULT frame. Consequently,
an autonomous malformed-image result may become valid while LOAD_ACK is being
sent, but it remains backpressured: the host always receives and verifies the
final cumulative-count acknowledgement before receiving that RESULT.

The host MUST wait for and verify each LOAD_ACK before transmitting another
load frame. It sends RUN only after the LOAD_FINAL acknowledgement. The
wrapper may hold that RUN request until `run_ready`; if the loader instead
starts an RTL error result, the result takes precedence and the pending RUN is
discarded. This bounded stop-and-wait protocol is the physical replacement
for ready/valid backpressure on the UART receive wire.

The RESULT encoder starts a `0x81` frame, streams and escapes bytes as
`result_valid/result_ready` transfers occur, and emits the closing `END` after
the `result_last` transfer. No full-result buffer is required. The host writes
only decoded RESULT payload bytes to the comparison file. READY, LOAD_ACK,
and TRANSPORT_ERROR frames are status and go to stderr or an equivalent status
channel. An RTL loader error is a RESULT payload, not a TRANSPORT_ERROR.

Transport errors are stable and distinct from `error[7:0]` in the common core:

| Code | Name | Condition |
|---:|---|---|
| `0x01` | BAD_ESCAPE | `ESC` is not followed by `ESC_END` or `ESC_ESC` |
| `0x02` | BAD_TYPE | A decoded frame type is unknown or has the wrong direction |
| `0x03` | BAD_LENGTH | A load payload is outside 1..64 bytes, RUN is nonempty, or a chunk exceeds the 29,944-byte bound |
| `0x04` | BAD_STATE | RUN precedes LOAD_FINAL acknowledgement, a load follows it, or a new frame arrives before the required acknowledgement |
| `0x05` | RX_OVERFLOW | A UART byte cannot be retained by the receiver/FIFO |

The wrapper latches the first transport error, discards the uncommitted chunk,
emits exactly one `0xff` frame containing its code, and enters a terminal state
until board reset. It MUST NOT emit another READY or accept more host bytes in
that state. Because a load chunk is not forwarded until its complete frame is
validated, a bad escape, type, or length cannot partially commit that chunk.

## 5. MGWI v1 layout and loader errors

All integer fields and payload elements are little-endian.


The 64-byte header has this absolute byte layout:

| Bytes | Type | Required value |
|---:|---|---|
| 0..3 | byte[4] | `MGWI` |
| 4..7 | u32 | version 1 |
| 8..11 | u32 | endian tag `0x01020304` |
| 12..15 | u32 | tensor count 11 |
| 16..23 | u64 | index offset 128 |
| 24..31 | u64 | data offset 1184 |
| 32..63 | byte[32] | all zero |

The 64-byte config starts at byte 64. Its sixteen signed-i32 words are:

| Relative byte | Field | Required value |
|---:|---|---:|
| 0 | hidden_dim | 32 |
| 4 | num_heads | 4 |
| 8 | num_kv_heads | 4 |
| 12 | head_dim | 8 |
| 16 | num_layers | 1 |
| 20 | intermediate_dim | 128 |
| 24 | vocab_size | 27 |
| 28 | max_seq_len | 8 |
| 32 | rope_theta | 0 |
| 36 | lm_head_tied | 0 |
| 40..63 | reserved[6] | all zero |

Eleven 96-byte index entries start at byte 128. Entry `i` starts at
`128 + 96*i` and has this relative layout:

| Relative bytes | Type | Meaning |
|---:|---|---|
| 0..63 | byte[64] | exact ASCII tensor name, one NUL, then zero padding |
| 64..71 | u64 | element count |
| 72..79 | u64 | absolute payload offset |
| 80..83 | u32 | dimension count, 1 or 2 |
| 84..87 | u32 | shape[0] |
| 88..91 | u32 | shape[1], zero for a 1-D tensor |
| 92..95 | u32 | MGWI tag |

The entries MUST occur in the following order and use these exact values:

| Tensor | Shape | Elements | Payload offset | Tag |
|---|---:|---:|---:|---:|
| wte | 27 x 32 | 864 | 1184 | 12 |
| wpe | 8 x 32 | 256 | 2912 | 12 |
| lm_head | 27 x 32 | 864 | 3424 | 12 |
| layers.0.attn_wq | 32 x 32 | 1,024 | 5152 | 12 |
| layers.0.attn_wk | 32 x 32 | 1,024 | 7200 | 12 |
| layers.0.attn_wv | 32 x 32 | 1,024 | 9248 | 12 |
| layers.0.attn_wo | 32 x 32 | 1,024 | 11296 | 12 |
| layers.0.mlp_fc1 | 128 x 32 | 4,096 | 13344 | 12 |
| layers.0.mlp_fc2 | 32 x 128 | 4,096 | 21536 | 12 |
| tokenizer.uchars | 26 | 26 | 29728 | `0xffffffff` |
| rng.state | 1 | 1 | 29936 | `0xffffffff` |

The nine weight payloads contain signed-i16 F12 codes. The two raw metadata
payloads contain signed-i64 words; `tokenizer.uchars` occupies bytes
29728..29935 and `rng.state` occupies bytes 29936..29943. The file ends at
byte 29944, with no padding or trailing byte. The word at index-entry offset
92 is reserved and MUST be zero in MGW v1; MGWI v1 deliberately repurposes it
as the tag above.

Tags 0 through 48 are format headroom for signed-int16 codes with that many
fractional bits. This release MUST reject every weight tag except 12.
Tag `0xffffffff` identifies raw signed-int64 metadata and is required for the
two metadata entries.

The loader MUST reject truncated, overlong, noncanonical, overlapping, or
out-of-range layouts. It MUST accept the canonical and structurally valid
corrupt 29,944-byte fixtures. This strict rejection set is defined here and is
intentionally a superset of the checks in `reference/microgpt_int.c`; the C
loader is an arithmetic oracle, not the negative-loader oracle.

The stable loader error codes are:

| Code | Name | Condition |
|---:|---|---|
| `0x00` | NONE | No loader error |
| `0x01` | LAST_EARLY | `model_last` transferred before byte 29,943 |
| `0x02` | LAST_LATE | Byte 29,943 transferred without `model_last`; no later byte is accepted |
| `0x03` | MAGIC | Magic is not `MGWI` |
| `0x04` | VERSION | Version is not 1 |
| `0x05` | ENDIAN | Endian tag is not `0x01020304` |
| `0x06` | HEADER_RESERVED | A reserved header byte is nonzero |
| `0x07` | TENSOR_COUNT | Tensor count is not 11 |
| `0x08` | INDEX_OFFSET | Header index offset is not 128 |
| `0x09` | DATA_OFFSET | Header data offset is not 1184 |
| `0x0a` | CONFIG | A named config field has the wrong value |
| `0x0b` | CONFIG_RESERVED | A reserved config word is nonzero |
| `0x0c` | INDEX_NAME_ORDER | A tensor name, NUL padding, or entry order is wrong |
| `0x0d` | INDEX_ELEMENTS | An element count is wrong |
| `0x0e` | INDEX_SHAPE | `ndims`, shape[0], or shape[1] is wrong |
| `0x0f` | INDEX_TAG | A tensor tag is wrong |
| `0x10` | INDEX_DATA_OFFSET | A payload offset is noncanonical or overlapping |
| `0x11` | PAYLOAD_RANGE_LENGTH | A payload range or exact final length is wrong |

The first error detected in byte order is latched and remains on `error[7:0]`
until reset. For a semantic error the loader continues accepting and
discarding through the closing `model_last`, so a framed sender cannot
deadlock. LAST_EARLY terminates on that transfer; LAST_LATE terminates on byte
29,943. A rejected load invalidates the model, does not accept RUN, and emits
one result record without a RUN request:

    RTL_ERROR=%02x\n

Hex digits are lowercase and exactly two characters. `result_last` is high on
the LF, and `done` pulses after that LF transfer. The malformed fixture changes
only `hidden_dim` from 32 to 31, so
`reference/expected_malformed_output.txt` MUST contain exactly the 13 bytes
`RTL_ERROR=0a\n` and nothing else. Its SHA-256 is
`81281fdc97682fe47dfb562aea8e3d41e86e9854daf89c21627cc5995a100ef2`.

## 6. Integer semantics

Q16.48 values are signed 64-bit two's-complement words. RTL MUST make every
width and signed conversion explicit. Verilog expression sizing or unsigned
promotion MUST NOT define behavior accidentally.

Addition, subtraction, negation, and accumulation wrap modulo 2^64 exactly as
the reference. Accumulations MUST wrap after each source-level operation and
MUST NOT be reassociated.

For a Q16.48 value x and an F12 code q:

    packed_mul(x, q) = low64(asr(signed_product_64x16(x, q), 12))

For general Q16.48 multiplication:

    fp_mul(a, b) = low64(asr(signed_product_64x64(a, b), 48))

The arithmetic shift is applied to the complete signed 80-bit or 128-bit
product. Taking low limbs before shifting is wrong. INT64_MIN, negative
products with discarded nonzero bits, and overflowing final results are
mandatory differential cases.

The initial iCE40 architecture SHOULD use a 16-bit limb-serial datapath and one
registered unsigned 16 x 16 limb engine mapped to one DSP. Magnitudes are
multiplied with four partial products for 64 x 16 and sixteen for 64 x 64,
then sign is restored in the full-width product. Wide temporaries SHOULD be
held as 16-bit limbs and activations/scratch SHOULD use inferred RAM rather
than banks of 64- or 128-bit registers. A different architecture MAY be used
only if it fits and every ordered event remains identical.

Phase 1A implements only the inference-reachable primitive set: modulo-2^64
add/subtract/negate and accumulation, explicit shifts and comparisons,
`packed_mul`, `fp_mul`, `fp_from_int`, `fp_inv_sqrt`, `fp_exp_dyadic`,
`fp_exp`, `fp_safe_exp`, `fp_rng_next`, `fp_rng_uniform`, and FNV-1a. It also
implements the native signed `ms / 32` in `rmsnorm_fwd` and the positive
reciprocal form `fp_div(FP_ONE, b)`.

Every inference-reachable `fp_div` call has numerator `FP_ONE` and a positive
divisor. Phase 1A therefore MAY implement the exact unsigned `2^96 / b`
quotient instead of a general signed 112-by-64 divider, and MUST pass every
`DIV1` vector. This does not change the separate C truncation in
`rmsnorm_fwd`: because wrapped `ms` can be negative, division by 32 is
`(ms < 0 ? ms + 31 : ms) >>> 5`; an unadjusted arithmetic shift is wrong.

The FNV-1a prime is `0x100000001b3 = 2^40 + 435`, with popcount seven, so its
modulo-2^64 multiplication MAY be seven shifted additions and need not
arbitrate for the model DSP.

Square root and fast square root, logarithm, safe logarithm, CORDIC/pi
initialization and sin/cos, Gaussian generation, Fisher-Yates shuffle, and
general signed `fp_div(a,b)` are training-only. They MUST be added
operation-for-operation against the pinned quantized oracle in Phase 2B, but
MUST NOT block or consume Phase 1A resources. The training arithmetic guide is
the portable two-limb backend in `reference/fp_math.h`; approximate vendor IP
or floating-point operators remain nonconforming in every phase.

## 7. Inference order and observers

Tensor traversal, row/column order, residual additions, RMS normalization,
attention score accumulation, causal loop bounds, softmax, MLP, and sampling
MUST match reference/microgpt_int.c operation for operation. Parallel
execution is allowed only when it preserves the exact serial event order and
wrap points.

The RNG starts from the raw rng.state in MGWI. Sampling consumes precisely the
same xorshift64 sequence as the oracle. No target- or cycle-dependent RNG call
is allowed.

The RTL computes:

- FNV-1a over raw little-endian logit words at the oracle observer points;
- FNV-1a over generated name characters, followed by one LF byte after each
  name; lane headers, SAMPLE prefixes, indices, spaces, and the final gate
  record are not part of the sample hash;
- total sampled-position count.

The result stream for the canonical image MUST be byte-identical to
expected_output.txt. The corrupt fixture MUST be byte-identical to
reference/expected_corrupt_output.txt. The canonical pins are:

| Observer | Canonical | Corrupt |
|---|---:|---:|
| sample hash | 0f6b22da7c9b715b | 0f6b22da7c9b715b |
| raw-logit hash | 0610f72f01c199cb | b10c3a08150e95c6 |
| sampled positions | 122 | 122 |
| final gate | PASS | FAIL |

The corrupt run is a successful negative-control test only when RTL processes
it and emits the expected FAIL transcript. Rejecting it in the loader is a
test failure.

For a successfully loaded model the output grammar is exact ASCII with one
space between fields, lowercase hexadecimal, LF line endings, no CR or NUL,
and no byte after the final LF:

    LANE verilog sample_hash=%016x logits_hash=%016x steps=%u\n
    SAMPLE %02u <name>\n
    ... exactly 20 SAMPLE records numbered 01 through 20 ...
    RTL_GATE=PASS\n

The final record is `RTL_GATE=PASS\n` if and only if the RTL-computed sample
hash is `0f6b22da7c9b715b`, its computed raw-logit hash is
`0610f72f01c199cb`, and its computed step count is 122. Otherwise it is
`RTL_GATE=FAIL\n`. Those three are the only precomputed expected-output values
that may be compared inside synthesized RTL, and they may feed only this final
predicate. They MUST NOT affect loading, model arithmetic, RNG, sampling,
observers, names, or any earlier output byte. Layout, fixed-math, and formatter
constants required by this specification are not expected-output answers.

Both committed inference transcripts are 417 bytes and end in LF.
`result_last` is high only on that final LF. A structurally valid corrupt run
has `error == 0`; `RTL_GATE=FAIL` is an arithmetic negative-control result, not
a loader or transport error.

## 8. Memory and portability architecture

Common synthesizable RTL MUST be isolated from target primitives behind:

- a byte-stream model/result boundary;
- a request/response memory boundary with explicit latency and backpressure;
- a registered narrow-multiplier request/response boundary.

No SB_*, DP16KD, MULT18X18D, PLL, UART pin, or board constraint belongs in the
common model core. Memory tests MUST insert deterministic and randomized wait
states; latency may change, event order may not.

The iCE40 `SB_SPRAM256KA` adapter has a 16K x 16 single-port store. It samples
address and controls on a rising edge and returns registered read data one
cycle later. A write makes `DATAOUT` undefined for that cycle; the common core
MUST NOT rely on old-data, new-data, or write forwarding. `MASKWREN[3:0]`
enables four 4-bit nibbles. SPRAM has no reset or bitstream initialization and
all contents are unknown until written.

MGWI byte `2*n` maps to SPRAM word `n` bits 7:0 and byte `2*n+1` maps to bits
15:8. A loader MAY pair bytes into a full-word write or use nibble masks
`0011`/`1100`; it MUST preserve the byte stream across stalls. All current
fields start at even offsets, multibyte fields span consecutive 16-bit words,
the payload begins at even byte 1184, and each F12 code occupies one word.
Model-valid state MUST remain false until every byte has been overwritten and
the entire layout validated.

The physical release path MUST load the model at runtime. A readmemh image or
testbench preload may be used for isolated unit tests, but not for the
full-system simulation or hardware claim.

## 9. Phase 1A: iCE40 inference

The reference board is iCEBreaker v1.1a:

- iCE40UP5K-SG48;
- 5,280 logic cells, thirty 4-kbit EBRs, four 256-kbit SPRAM blocks, and
  eight 16 x 16 DSP blocks;
- clock pin 35 at 12 MHz;
- active-low user reset pin 10;
- UART RX pin 6 and TX pin 9;
- active-low red status LED pin 11 and green status LED pin 37.

The board wrapper SHOULD light green while the common core is busy. It SHOULD
light red while common-core `error != 0` or while any wrapper transport error
is latched, including BAD_ESCAPE and RX_OVERFLOW. The one-cycle `done`
indication is carried by the framed RESULT and need not be exposed as a pulse
to a human-visible pin. The official PCF aliases the optional LED/button wing
on PMOD2, not P1A, so no PMOD status pin is part of Phase 1A without a
separately pinned add-on board.

One 256-kbit SPRAM is 16K x 16 and holds the entire 29,944-byte MGWI image.
SPRAM cannot be initialized by device configuration, so successful runtime
loading is mandatory. The baseline SHOULD put KV cache and wide scratch behind
a second SPRAM adapter, leaving EBR for FIFOs and formatting; a different map
is allowed only when synthesis proves it does not become distributed
registers. Every scratch location MUST be written or marked valid by controller
action before read. A bitstream-initialized model, payload, KV, activation, or
scratch image is not release evidence, even where the primitive supports it.
Inferred ROM containing only the fixed layout, error, fixed-math, or formatter
constants permitted by this specification is allowed; it MUST NOT contain
checkpoint payload or a precomputed result. Simulation SHOULD randomize or
retain X values in unused writable memory to expose uninitialized reads. KV
state is cleared between samples exactly as in C.

The synthesis path is Yosys synth_ice40 with device u, SPRAM, and DSP
inference. Place and route uses nextpnr-ice40 with UP5K, SG48, 12 MHz,
deterministic seed 1, and the committed PCF. Packing uses icepack.

The release gate MUST include:

1. artifact/layout bootstrap;
2. Verilator lint with warnings treated as errors;
3. arithmetic and RNG vectors, plus small formal proofs where tools permit;
4. loader and UART-wrapper tests for gaps, stalls, malformed lengths/fields,
   chunk/ACK flow, all transport errors, and every committed fixture;
5. a mandatory packed-multiply unit gate and staged first-position comparison;
6. a mandatory full trace comparison covering all 63,160 `T`, 3,294 `L`,
   3,294 `P`, 122 `S`, and 20 `NAME` records in order;
7. full canonical, corrupt, and malformed simulations through the streamed
   loader;
8. an early fit probe, before the transformer scheduler, containing the real
   loader, model SPRAM adapter, scratch-memory adapter, limb engine, reciprocal
   divider, fixed math, and observer path;
9. synthesis checks proving intended DSP and memory mapping;
10. nextpnr resource and timing reports, with no timing-failure override;
11. icepack bitstream generation;
12. fresh-board canonical, corrupt, and malformed UART runs.

The early fit probe MUST synthesize and place-and-route at 12 MHz with seed 1,
record logic-cell/register/EBR/SPRAM/DSP use and achieved timing, and use the
same adapters intended for the full core. Exceeding 2,112 logic cells (40% of
UP5K) is a mandatory stop-and-review point, not by itself a conformance
failure: the threshold is an early architectural warning, not a proven final
budget. Work on the complete scheduler MUST NOT continue until the report and
any resulting architecture decision are recorded.

A simulation/synthesis release and a physical-board validation MUST be labeled
separately. Toolchain smoke alone is neither.

## 10. Phase 2A: ECP5 inference

Phase 2 begins only after all Phase 1A exactness, fit, timing, and physical
measurements are recorded. LFE5U-85F/CABGA381 is the simulation, synthesis,
and place-and-route target. The target top, speed grade, clock, LPF, and pinned
nextpnr/Trellis toolchain MUST be committed before Phase 2A validation. The
85F target uses synthetic pin constraints. A separate physical inference
test on the ULX3S ECP5-12F has its own bitstream and UART captures.
[ULX3S bench record](docs/hardware/ulx3s-12f/README.md)

The port starts with one multiply lane and the same common scheduler. ECP5
adapters MAY use DP16KD memory and MULT18X18D multipliers. The synthesized
netlist MUST demonstrate that large memories did not fall back to registers
and that intended multiplies did not become large soft multipliers.

Phase 2 repeats the complete loader, primitive, trace, canonical, corrupt,
synthesis, timing, and packing ladder, but not a board ladder. It additionally
compares cross-target ordered event traces. Cycle counts may differ; values and
event order may not. nextpnr-ecp5 plus Project Trellis and ecppack are all
required; having only ecppack is insufficient. Reports and README claims MUST
identify the 85F result as simulation and device fit.

## 11. Phase 2B reduced-precision training

Bit-exact Q16.48 remains the inference contract. The accepted training target
is T1/config C over all 14,272 parameters, with signed stored containers:

    parameters p = 16 bits, 12 fractional bits
    gradients  g =  8 bits,  2 fractional bits
    Adam m       = 32 bits, 24 fractional bits
    Adam v       = 32 bits, 30 fractional bits

Those four arrays occupy 156,992 bytes. The measured activation and scratch
upper bound is 55,744 bytes, for a 212,736-byte working set: 44.4% of the
LFE5U-85F's 479,232 EBR bytes. The 228,145-byte corpus is streamed as
uninterpreted bytes. No external DRAM or physical ECP5 board is required for
the accepted simulation-only training claim.

The Phase 2B-fit memory schedule confirms that enumerated target: state is
156,992 bytes and scheduled activation/work scratch is 49,152 bytes, for a
206,144-byte measured subtotal, 6,592 bytes below the 212,736-byte bound. The
original enumeration omitted the dataset index required by the training loop.
With document offsets derived from lengths, the separately accounted resident
length/tokenizer and shuffled-order regions occupy 96,227 bytes. Including 105
bytes of array-shaped registers, the logical grand total is 302,476 bytes.
Block packing plus the shared arithmetic and observer memories uses 157 of 208
DP16KD blocks. The 212,736-byte target remains the acceptance bound for its
enumerated state and activation/work terms; the dataset index and logical grand
total MUST be reported separately in every Phase 2B-fit result.

Full-model iCE40 training is out of scope and does not fit: the narrowest
replicated full-model configuration plus activations needs 198,464 bytes,
135.5% of the UP5K's 146,432 on-chip bytes. T3 partial training of 1,984
embedding/head parameters with a frozen transformer body fits at 100,160 bytes
(68.4%), but is not an accepted deliverable.

A simulation storage service MAY return corpus bytes with arbitrary latency.
It MUST NOT parse documents for the core, pre-shuffle, perform RNG, model math,
backward math, optimizer work, formatting, or serialization. RTL owns every
semantic operation and every quantized training-state update.

The canonical dataset contract is:

- input.txt size 228,145 bytes;
- SHA-256 0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d;
- 32,033 documents and 32,032 LF bytes;
- the final document is not LF-terminated.

The dataset is Karpathy's makemore `names.txt` pinned at commit
`988aa59e4d8fefa526d06f3b453ad116258398d4`:
`https://raw.githubusercontent.com/karpathy/makemore/988aa59e4d8fefa526d06f3b453ad116258398d4/names.txt`.
The repository does not vendor it; a training setup MUST download that exact
revision and verify the size and SHA-256 before use.

A compact byte store plus offsets and shuffled 16-bit indices is allowed only
when RTL performs the exact parsing and raw-xorshift Fisher-Yates shuffle.

Phase 2B MUST retain:

- seed and RNG consumption order, including Gaussian draws for zero-standard-
  deviation WO and FC2 initialization;
- the exact config-C container rounding/wrapping points, clipping, bias
  correction, cosine schedule, and update order of the pinned quantized oracle;
- schedule denominator 5,000 even in stop_after short gates;
- the exact probability floor, print rounding, sampling, and model-save RNG
  point.

Before Phase 2B implementation begins, the quantized C oracle, its provenance,
the exact short-run length in the 20–100-step range, and expected ordered state
hashes MUST be committed. The RTL gate compares training state word-for-word
against that oracle after staged memory-stall, dataset parse/shuffle,
initialization, forward/loss, backward-gradient, Adam-update, stop_after=1, and
the pinned short run. The existing five-seed C measurements establish
5,000-step convergence separately; a day-scale 5,000-step serialized RTL
simulation is not part of the accepted closing gate.

The accepted Phase 2B-num numeric-conformance implementation MAY express
bounded model phases as clocked SystemVerilog tasks for Verilator. That
exception does not apply to Phase 2B-fit, whose synthesis and device-fit
requirements are defined below. The Phase 2B-num implementation MUST still
expose and honor reset, ready/valid corpus traffic, arbitrary corpus-response
latency, event backpressure, and ordered RTL-computed observers; the harness
boundary above remains unchanged.

The `train-num-ecp5` leaf covers the behavioral `training_core.sv`. The four
Phase 2B-fit leaves cover the separately scheduled `training_fit_core.sv`.
Neither coverage set substitutes for the other. Their common one-step and
32-step state hashes bind both implementations to the same quantized oracle.

That prerequisite is satisfied by the vendored oracle at
`reference/training/src/microgpt_int.c`, with checkable lineage and baseline
discipline in `reference/training/PROVENANCE.md`. The short run is exactly 32
steps while the cosine schedule denominator remains 5,000. The expected
ordered records are `reference/phase2b_config_c_oracle.json`, SHA-256
`013e8b4ef7f291a1fa570603fe3d727475192ee9c810f817bd07d1445e970adc`.
They contain seven one-step events and 100 short-run events under schema
`int-llm-verilog/phase2b-oracle-contract/v1`.

### Phase 2B-fit acceptance gate

`verify-train-fit-ecp5` is the separate scheduled device-fit gate. It contains
lint, numeric simulation, synthesis, and place-and-route leaves.
`verify-train-ecp5` is the aggregate of Phase 2B-num and all four Phase 2B-fit
leaves; it passes only when all five leaves have clean-commit PASS evidence.

The fit implementation MUST satisfy all of the following:

- store parameter codes in signed 16-bit containers, gradient codes in signed
  8-bit containers, and Adam m and v codes in signed 32-bit containers, rather
  than retaining those codes in 64-bit words;
- preserve the oracle-required Q16.48 parameter values through the first
  update, then overlay `params_initial` and `params_code` storage under the
  existing `params_narrow` representation state instead of keeping two
  full-lifetime arrays;
- infer training state into EBR with an explicitly documented port count and
  measured port schedule; distributed-register fallback for the full-model
  arrays is a hard failure;
- traverse the 14,272 parameters with an explicit clocked FSM and narrow
  counters. A task or loop that sweeps the model in zero simulated time is not
  an accepted hardware schedule;
- reproduce final state hashes `4f248e34782a6160` at `stop_after=1` and
  `da975cbecc95c003` at `stop_after=32`, including under the existing randomized
  latency and backpressure test. Either hash changing is a hard numeric failure,
  never permission to establish a new baseline;
- reject a `stop_after` value outside `[1,32]` in RTL without starting
  training;
- pass Yosys synthesis and strict nextpnr-ecp5 place-and-route for
  LFE5U-85F/CABGA381 speed grade 6 at 25 MHz, seed 1, against
  `constraints/ecp5-85f-cabga381-synthetic.lpf`, using the tool identities in
  `toolchain/ecp5-source-arm64.lock.json` and without a timing-failure override;
- report actual container, activation, scratch, EBR, logic, register, DSP, and
  timing use. The fit result MUST confirm the 212,736-byte / 44.4% working-set
  target for its enumerated state and activation/work terms or report the
  measured discrepancy as a failed finding. It MUST separately report the
  dataset-index region and logical grand total, and MUST NOT edit the target to
  match an implementation after the fact.

The accepted fit measurement uses LFE5U-85F/CABGA381 speed grade 6, seed 1,
and the six-pin synthetic LPF. It measures 25,349 LUT4 before packing, 26,179
placed logic sites, 12,205 FFs, 157/208 DP16KD blocks, 5/156 MULT18X18D blocks,
and 6 I/O. Router1 converges in 542,142 iterations under a fixed budget of
600,000 iterations and reaches 44.01 MHz for the strict 25 MHz constraint. No
physical ECP5 board was used.

`model/model-wide.mgw` remains the unquantized Q16.48 training reference, not
an expected Phase 2B output. Config-C live state is deliberately quantized at
the oracle-defined store points, so byte equality to that checkpoint or to
`model/uniform-f12.mgw` MUST NOT be claimed.

## 12. Reproducibility and release evidence

Every release report MUST record:

- source commit and clean-tree state;
- Yosys, simulator, nextpnr, IceStorm or Trellis, and packer versions;
- device, package, speed grade, constraints, target frequency, and
  place-and-route seed, plus board revision for any physical claim;
- logic, register, EBR/SPRAM, DSP, and I/O utilization;
- achieved timing, inference cycles, model-load time, and wall time;
- canonical/corrupt/malformed output comparisons and applicable checkpoint or
  training-state SHA-256 values.

`MANIFEST.sha256` is the immutable-data inventory; `IMMUTABLE.md` defines its
regeneration policy. Release leaves and fixed aggregates are declared in
`release-gates.json`. Each implemented leaf MUST have a tracked producer and
MUST record, under ignored `build/evidence/`, its source commit and tree,
clean-before/after state, producer identity, exact command argv and exit
status, invoked tool identities, input and nonempty output SHA-256 maps,
start/finish times, wall time, and gate metrics. The producer MUST remove stale
PASS evidence before running, derive PASS from the real comparisons, detect
input or tree changes, and replace its JSON record atomically.

`tools/phase_gate.py` is assertion-only. It MUST fail for no HEAD, a dirty or
different tree, a null/untracked producer, missing or stale evidence, missing
required inputs/outputs, an uninvolved required tool, a changed tool/lock, a
failed command, or any hash mismatch. An unimplemented leaf remains
unrecordable with `producer: null`; hand-written JSON is not release evidence.
`make bootstrap` is the ordinary development check. `make gate-bootstrap` and
the aggregate release targets require a clean committed tree.

Machine identity comes from `tools/toolchain_doctor.py` and includes reported
version status, provider/package, resolved executable, and executable SHA-256.
The initial tracked iCE40 profile is
`toolchain/ice40-homebrew-arm64.lock.json`. It identifies the validated local
environment but is not hermetic; a checksum-pinned tool bundle or container is
required for a cross-machine reproducibility claim.

Every recorded iCE40 nextpnr invocation, including the early fit probe, MUST
contain `--up5k`, `--package sg48`, `--seed 1`, and `--freq 12`, and MUST select
the committed PCF with `--pcf constraints/icebreaker-v1.1a.pcf`. It MUST NOT
contain `--timing-allow-fail` or `--ignore-loops`; the evidence asserter checks
the recorded argv structurally. No gate prints PASS for skipped work. A
bitstream hash is pinned only after two clean builds with one pinned tool
profile reproduce it.
