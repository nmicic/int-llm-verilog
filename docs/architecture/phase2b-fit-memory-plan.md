# Phase 2B-fit memory plan and structural capacity result

Date: 2026-08-29

## Decision summary

Phase 2B training is a separate LFE5U-85F top. It does not coexist with the
Phase 2A inference top. The selected config-C memory architecture fits and
routes at 25 MHz, and confirms the working-set number pinned in SPEC section
11. The complete 32-step top is oracle-exact under deterministic and
randomized stalls. Its final seed-1 route reaches 44.01 MHz for the 25 MHz
target and converges in 542,142 router iterations under a fixed budget of
600,000 iterations.

State is exactly 156,992 bytes and scheduled activation/work scratch is 49,152
bytes, producing a 206,144-byte measured subtotal against the 212,736-byte
bound. The separately accounted dataset index is 96,227 bytes. With 105 bytes
of array-shaped registers, the logical grand total is 302,476 bytes. The
physical memory map plus one shared arithmetic lane and one observer occupies
157 of 208 DP16KD blocks, leaving 51 blocks.

The original SPEC enumeration omitted the dataset index; the target itself is
unchanged and confirmed. The four scheduled-fit leaves cover lint, exact RTL
simulation, synthesis, and strict place-and-route against a synthetic six-pin
LPF. No physical ECP5 board result is claimed.

## Configuration and memory regions

The configuration is the accepted full-model config C:

| Quantity | Value |
|---|---:|
| Parameters | 14,272 |
| Parameter container | signed 16-bit, 12 fractional bits |
| Gradient container | signed 8-bit, 2 fractional bits |
| Adam m container | signed 32-bit, 24 fractional bits |
| Adam v container | signed 32-bit, 30 fractional bits |
| Context length | 8 |
| Embedding width | 32 |
| Attention heads | 4 |
| MLP width | 128 |
| Vocabulary size | 27 |
| Dataset documents | 32,033 |

Arrays are packed and overlaid inside shared regions. Assigning independent
blocks and independent tail waste to every logical array would double count
that sharing. The region table is therefore the authoritative block and waste
accounting; every logical-array row below identifies its region.

| Region | Logical allocation | Ports and arbitration | DP16KD mode | Used or allocated bits | Blocks | Physical bits | Waste bits |
|---|---|---|---|---:|---:|---:|---:|
| S: training state | 78,496 x 16-bit words | 1 read + 1 write; all clients are sequenced by the training FSM | 1024x18 | 1,255,936 | 80 | 1,474,560 | 218,624 |
| X: activation/work scratch | 6,144 x 64-bit words in four 16-bit lanes | 1 x 64-bit read + 1 x 64-bit write; second operands use extra cycles | four banks of 1024x18 | 393,216 | 24 | 442,368 | 49,152 |
| D: lengths and tokenizer | 32,161 x 8-bit entries | 1 read + 1 write; parse, prefix scan, lookup, and tokenizer phases are mutually exclusive | 2048x9 | 257,288 | 16 | 294,912 | 37,624 |
| O: shuffled order | 32,033 x 16-bit entries | 1 read + 1 write; a swap is two registered reads followed by two writes | 1024x18 | 512,528 | 32 | 589,824 | 77,296 |
| **Application-memory subtotal** | | | | **2,418,968** | **152** | **2,801,664** | **382,696** |
| Shared fixed-math lane | existing internal work memories | existing registered ports | mixed | n/a | 4 | 73,728 | n/a |
| Ordered byte observer | existing internal work memory | existing registered ports | 1024x18 | n/a | 1 | 18,432 | n/a |
| **Placed total** | | | | | **157 / 208** | **2,893,824** | |

The state region's mathematical minimum is 77 blocks, but the complete
78,496-word inferred shape maps to 80 blocks. The measured 80-block result,
not the mathematical minimum, is used throughout this document.

Bulk arrays have no distributed-register fallback. State and dataset accesses
are narrow and registered. Scratch is four physical 16-bit banks addressed in
parallel for one logical 64-bit word. If an operation needs two values from the
same region, the FSM reads them on successive cycles into the arithmetic
operand latches. Ordered hashing consumes one reconstructed 64-bit value at a
time and backpressures the owner until the observer accepts it.

## Training-state arrays

Region S has two representations selected by `params_narrow`. The logical
array widths below are the config-C containers; `params_initial` is the
required wide pre-update exception.

| Array | Stored width | Elements | Logical bits | Mapping | Port resolution |
|---|---:|---:|---:|---|---|
| `params_initial` | 64 | 14,272 | 913,408 | S initial view; shares S with the later packed records | four sequential 16-bit reads |
| `params_code` | 16 | 14,272 | 228,352 | S words 64,224..78,495 after the first update | one 16-bit read or write |
| `gradients` | 8 | 14,272 | 114,176 | S words 57,088..64,223, two codes per word; the full Q16.48 value is streamed before quantization | byte read-modify-write when required |
| `adam_m_code` | 32 | 14,272 | 456,704 | S words `4*i` and `4*i+1`, overlaid on `params_initial[i]` | two aligned sequential 16-bit accesses |
| `adam_v_code` | 32 | 14,272 | 456,704 | S words `4*i+2` and `4*i+3`, overlaid on `params_initial[i]` | two aligned sequential 16-bit accesses |
| **Narrowed state** | | | **1,255,936** | **S: 80 blocks** | **one read + one write** |

### Initial-to-narrow overlay

Before the first Adam update, words `4*i` through `4*i+3` hold the wide Q16.48
parameter for index `i`, least-significant limb first. Gradients are
accumulated one parameter at a time in the oracle's per-parameter arithmetic
order. Each full 64-bit gradient is sent to the canonical observer before its
8-bit code is retained. Saturation and underflow totals are accumulated in
shadow counters and become visible only at the Adam stage, preserving the
event boundary at which the behavioral oracle performs the quantization.

The realized narrowed layout consumes all 78,496 state words exactly:

| State words | Value |
|---|---|
| `4*i`, `4*i+1` | signed 32-bit Adam m code, low word first |
| `4*i+2`, `4*i+3` | signed 32-bit Adam v code, low word first |
| `57,088 + (i >> 1)` | two signed 8-bit gradient codes, even index in the low byte |
| `64,224 + i` | signed 16-bit parameter code |

The first Adam conversion walks indices upward from zero. For each index it
reads all four initial-parameter words before replacing those same four words
with that parameter's m and v codes. This interleaving cannot overwrite any
other unread parameter. Adam m and v are implicit zero before the conversion;
the packed gradients remain in their state tail throughout and require no
scratch relocation. Each update writes the narrow parameter to the final tail
and clears only its gradient byte with a read-modify-write, preserving the
neighboring code until that index is consumed. After all 14,272 updates,
`params_narrow` changes the parameter and moment reconstruction rules to the
narrowed layout.

Later backward passes reuse the same packed gradient words. The full gradient
hash is still produced from the Q16.48 accumulator before the 8-bit store.
Adam reconstructs the value from that stored code, then clears the gradient
byte after updating p, m, and v.

## Activation, backward, and work arrays

All arrays in this section contain signed Q16.48 values. They share region X,
whose authoritative allocation is 6,144 x 64 bits, 24 blocks, with 49,152 bits
of block-tail waste. The `Stored elements` column reflects safe compaction;
the declared behavioral depth remains shown where it differs.

| Array | Width | Declared elements | Stored elements | Stored bits | Mapping or lifetime |
|---|---:|---:|---:|---:|---|
| `fwd_emb` | 64 | 256 | 256 | 16,384 | X, forward through backward RMS input |
| `fwd_rms_init` | 64 | 8 | 8 | 512 | X, through backward RMS input |
| `fwd_rms_ms_init` | 64 | 8 | 8 | 512 | X, through backward RMS input |
| `fwd_x_in` | 64 | 256 | 256 | 16,384 | X, through attention RMS backward |
| `fwd_rms_attn` | 64 | 8 | 8 | 512 | X, through attention RMS backward |
| `fwd_rms_ms_attn` | 64 | 8 | 8 | 512 | X, through attention RMS backward |
| `fwd_xn_attn` | 64 | 256 | 256 | 16,384 | X, through Q/K/V gradient generation |
| `fwd_q` | 64 | 256 | 256 | 16,384 | X, through attention backward |
| `fwd_k` | 64 | 256 | 256 | 16,384 | X, through attention backward |
| `fwd_v` | 64 | 256 | 256 | 16,384 | X, through attention backward |
| `fwd_attn_w` | 64 | 256 | 144 | 9,216 | X, compact causal triangle |
| `fwd_attn_out` | 64 | 256 | 256 | 16,384 | X, through output-projection gradient |
| `fwd_x_mid` | 64 | 256 | 256 | 16,384 | X, through MLP RMS backward |
| `fwd_rms_mlp` | 64 | 8 | 8 | 512 | X, through MLP RMS backward |
| `fwd_rms_ms_mlp` | 64 | 8 | 8 | 512 | X, through MLP RMS backward |
| `fwd_xn_mlp` | 64 | 256 | 256 | 16,384 | X, through first MLP projection gradient |
| `fwd_mlp_pre` | 64 | 1,024 | 1,024 | 65,536 | X, through ReLU backward |
| `fwd_mlp_post` | 64 | 1,024 | 1,024 | 65,536 | X, through second MLP projection gradient |
| `fwd_x_out` | 64 | 256 | 256 | 16,384 | X, through language-head gradient |
| `fwd_probs` | 64 | 1,032 | 216 | 13,824 | X, 8 x 27 live values; stride padding is not read or hashed |
| `bwd_dk` | 64 | 256 | 256 | 16,384 | X, resident through the backward observer |
| `bwd_dv` | 64 | 256 | 256 | 16,384 | X, resident through the backward observer |
| `bwd_dq` | 64 | 256 | 256 | 16,384 | X, resident through the backward observer |
| `bwd_d_res` | 64 | 256 | 256 | 16,384 | X, resident through the backward observer |
| `work32a` | 64 | 32 | 32 | 2,048 | X, two distinct 32-word work windows |
| `work32b` | 64 | 32 | 32 | 2,048 | X, two distinct 32-word work windows |
| `work128a` | 64 | 128 | 128 | 8,192 | X, one in-place 128-word window shared with `work128b` |
| `work128b` | 64 | 128 | 128 | 8,192 | X, overwrites `work128a` after its last read |
| `work_vocab` | 64 | 129 | 27 | 1,728 | X, vocabulary padding is not read |
| `work_attn_a` | 64 | 8 | 8 | 512 | X, one in-place 8-word attention window |
| `work_attn_b` | 64 | 8 | 8 | 512 | X, overwrites `work_attn_a` after the dot product |

The compact causal-attention address for `(t,h,s)` is
`2*t*(t+1) + h*(t+1) + s`, for `0 <= s <= t`. Iteration remains in the same
`t,h,s` order used by the observer, so compaction does not change the hash.
Likewise, probability address `t*27+i` preserves the existing `t,i` order.

The compact forward and backward arrays occupy 6,040 words. The remaining 104
words are sufficient when combined with current-timestep values whose last
use has passed:

- `work_vocab` plus `work32a` needs 59 words before the language-head gradient
  releases the current 27 probabilities and 32 `fwd_x_out` values;
- the in-place 128-word MLP window plus `work32a` then needs 160 words, covered
  by the 104-word tail plus those 59 released values;
- after the second-projection gradient, the current 128 `fwd_mlp_post` values
  are free before `work32b` is created;
- attention needs two 32-word vectors and one in-place 8-word vector, which
  fits entirely in the 104-word tail.

These conditions already hold on the first reverse timestep. Later timesteps
only add released activation space. No bulk work array is implemented in
flip-flops.

## Small arrays

These arrays remain registers because their combined size is 105 bytes and
their independent access patterns would waste whole blocks.

| Array | Width | Elements | Bits | Blocks | Ports |
|---|---:|---:|---:|---:|---|
| `tokens` | 8 | 9 | 72 | 0 | indexed by the token and timestep counters |
| `stores` | 64 | 4 | 256 | 0 | one selected counter update per quantized store |
| `saturations` | 64 | 4 | 256 | 0 | one selected counter update per quantized store |
| `underflows` | 64 | 4 | 256 | 0 | one selected counter update per quantized store |
| **Total** | | | **840** | **0** | |

## Dataset arrays

| Array | Width | Elements | Logical bits | Mapping | Port resolution |
|---|---:|---:|---:|---|---|
| `doc_offsets` | 18 | 32,033 | 576,594 | derived; 0 blocks and 0 packing waste | prefix scan over D |
| `doc_lengths` | 8 | 32,033 | 256,264 | D; shared 16 blocks and 37,624-bit region waste | one registered read or write |
| `doc_order` | 16 | 32,033 | 512,528 | O; 32 blocks and 77,296-bit waste | one registered read and one registered write |
| `tokenizer_chars` | 8 | 128 | 1,024 | tail of D | accessed after document parsing |
| **Resident dataset index** | | | **769,816 = 96,227 bytes** | **48 blocks** | |

An accepted dataset has 32,033 non-empty documents and exactly 32,032 line
feeds. Therefore the byte offset of document `d` is exactly

```text
offset(d) = sum for j=0..d-1 of (doc_lengths[j] + 1)
```

The parser maintains this prefix directly. Sequential hashing carries the
prefix forward. A shuffled hash or random lookup first reads `doc_order`, then
reconstructs the selected offset by scanning lengths zero through `d-1`.
This costs at most 32,032 registered length reads for one lookup and exactly
513,040,528 length reads for a complete permutation, independent of the
permutation. It changes latency but not the requested corpus addresses, RNG
state, document order, or hashes.

Keeping `doc_order` is deliberate. Eliminating it would require replaying the
invertible shuffle for every random lookup or storing equivalent swap state.
The measured design has 51 free blocks, so that latency expansion has no
capacity justification.

The order store performs Fisher-Yates swaps over explicit cycles: read and
latch `i`, read and latch `j`, write the saved `i` value at `j`, then write the
saved `j` value at `i`. Read-during-write behavior is never used. The D store
is written during parsing and tokenizer construction and read during hashes,
prefix reconstruction, and lookup; those phases do not contend.

## Working-set reconciliation

| Term | Bytes |
|---|---:|
| Config-C p/g/m/v state | 156,992 |
| Scheduled activation and work allocation | 49,152 |
| **SPEC-enumerated measured subtotal** | **206,144** |
| SPEC section 11 bound | 212,736 |
| **Headroom against the bound** | **6,592** |
| Retained dataset index | 96,227 |
| Array-shaped registers | 105 |
| **Logical grand total** | **302,476** |

The SPEC-enumerated state and activation/work terms measure 206,144 bytes and
therefore confirm the 212,736-byte bound. The complete logical allocation,
including the separately enumerated dataset index, is 63.1% of the device's
479,232 EBR bytes. DP16KD shape and tail waste raise the application-memory
allocation to 152 blocks, or 350,208 physical bytes. The shared arithmetic and
observer consume five more blocks, producing the measured 157-block total and
leaving 51 blocks, or 117,504 physical bytes.

The original SPEC arithmetic counted 156,992 bytes of state plus a 55,744-byte
activation/scratch bound. This schedule improves the latter term by 6,592
bytes. Its original enumeration did not include the required 96,227-byte
resident dataset index, which is now reported separately rather than rebasing
the accepted bound.

There is a second census correction. The behavioral core currently declares
371,072 bytes of state, 47,552 bytes of `fwd_*`, 8,192 bytes of `bwd_*`, and
3,720 bytes of `work_*`, for 430,536 bytes of those flat arrays. The published
423,552-byte diagnostic is not the sum of the current declarations. Including
the 105 bytes of array-shaped registers makes the source declaration census
430,641 bytes. This finding does not alter the fit target or the numeric
oracle.

## Structural capacity result

The structural top instantiates all four memory regions at their selected
depths, the shared fixed-math lane, the serial wide ALU, the ordered byte
observer, registered reset, narrow traversal counters, and an explicit control
FSM. It has no training semantics and makes no numeric-conformance claim.

Target conditions were LFE5U-85F, CABGA381, speed grade 6, seed 1, and a strict
25 MHz clock with no timing-failure override.

| Resource or metric | Result |
|---|---:|
| Logic LUT4 before packing | 2,397 / 83,640 |
| Placed logic sites | 2,471 / 83,640 |
| Flip-flops | 674 / 83,640 |
| DP16KD | 157 / 208 |
| MULT18X18D | 1 / 156 |
| I/O | 6 / 365 |
| Requested clock | 25.00 MHz |
| Routed maximum frequency | 46.36 MHz |

The memory decomposition is 80 state blocks, 24 scratch blocks, 16
length/tokenizer blocks, 32 order blocks, four fixed-math internal blocks, and
one observer block. No application array mapped to distributed memory. The
design placed, routed, and passed timing normally.

## Realized dataset result

The dataset implementation retains the approved memory decomposition and adds
the explicit scheduler, counted memory clears and reads, scheduled parser and
shuffle, derived-offset scans, one shared arithmetic lane, and the streamed
32-field observer. Both accepted dataset events match the numeric contract:

| Event | Event hash | State hash |
|---|---|---|
| Dataset parsed | `f355dcfdceb3310a` | `9d62727b796a74ef` |
| Dataset shuffled | `fae87a8daaf2e0d7` | `9761f0cd3584dc1b` |

The shuffled event also produces dataset hash `2a25284a37bfa6f0`, tokenizer
hash `64c92fd279643699`, and RNG state `dd60bcb132da1db7`. Deterministic and
randomized request, response, and event backpressure produce byte-identical
608-byte traces with SHA-256
`09e8927e8ec5b7f07b9c4852ca0122ac2d1f9e5ef98dea90e84655d42067e997`.
All dataset and event hashing is serialized through the same verified FNV byte
lane. The deterministic run takes 1,297,864,431 harness cycles; randomized
stalls raise that to 1,298,159,442 without changing any emitted field.

The realized top routes at the same target, package, speed grade, seed, and
six-pin constraint set as the structural probe:

| Resource or metric | Realized result |
|---|---:|
| LUT4 before packing | 3,931 / 83,640 |
| Logic LUT4 | 3,423 / 83,640 |
| Carry LUT4 | 508 / 83,640 |
| Placed logic sites | 4,093 / 83,640 |
| Flip-flops | 1,891 / 83,640 |
| DP16KD | 157 / 208 |
| MULT18X18D | 1 / 156 |
| I/O | 6 / 365 |
| Requested clock | 25.00 MHz |
| Routed maximum frequency | 51.53 MHz |

No application array maps to distributed memory. The existing complete
numeric-training development regression also remains passing.

## Realized initialization result

Model initialization advances the dataset RNG through twelve scheduled draws
for each of 14,272 parameters. Gaussian accumulation and centering use the
serial wide ALU, nonzero standard deviations use the shared fixed-math lane,
and all 57,088 parameter limbs are written to the initial 64-bit view of region
S. `params_narrow` remains false, so no second live parameter array exists.
The parameter observer then rereads the stored values through the registered
16-bit memory port. One streamed zero-array hash supplies the identical initial
gradient and Adam hashes without allocating those zero-filled arrays.

The initialized event matches every ordered field in the numeric contract:

| Field | Result |
|---|---|
| Event hash | `c27700bd979b3d1d` |
| State hash | `473fd4a1e5aae29b` |
| Parameter hash | `ce39ca089da1f1ce` |
| Gradient, Adam m, and Adam v hash | `6c23fd891741fb25` |
| RNG state | `db298e860ad2bf4c` |
| Beta1 and beta2 raw | `0001000000000000` |

Stages 0 through 2 produce byte-identical 912-byte traces under deterministic
and randomized stalls, with SHA-256
`a8a1b7d2af3733482064f16e14ae12a5d3ef6cc7831b541ae6418897aede38a2`.
The deterministic run takes 1,395,618,115 harness cycles; randomized stalls
raise that to 1,395,913,126 without changing any emitted field. The existing
complete numeric-training development regression remains passing.

The initialized top routes under the same target, package, speed grade, seed,
and six-pin constraints:

| Resource or metric | Initialized result | Delta from dataset result |
|---|---:|---:|
| LUT4 before packing | 5,534 / 83,640 | +1,603 |
| Logic LUT4 | 4,962 / 83,640 | +1,539 |
| Carry LUT4 | 572 / 83,640 | +64 |
| Placed logic sites | 5,716 / 83,640 | +1,623 |
| Flip-flops | 2,735 / 83,640 | +844 |
| DP16KD | 157 / 208 | 0 |
| MULT18X18D | 1 / 156 | 0 |
| I/O | 6 / 365 | 0 |
| Requested clock | 25.00 MHz | 0 |
| Routed maximum frequency | 44.29 MHz | -7.24 MHz |

No application array maps to distributed memory, the physical state overlay
does not increase the 157-block allocation, and strict routing passes without a
timing override. This phase does not implement or claim forward, backward, or
Adam semantics.

## Realized forward result

The scheduled training forward pass now covers embeddings, all three RMS
normalizations, Q/K/V projections, causal multi-head attention, the output
projection and residual, the two MLP projections and ReLU, language-head
logits, softmax, and mean cross-entropy loss. It retains the exact values
required by backward in region X and emits the ordered token and activation
observers from that memory.

The Phase 2A inference scheduler is the scheduling reference, but it cannot be
instantiated directly for this phase. Its parameter interface reads immutable
packed F12 MGWI weights, whereas the first training forward pass consumes the
live Q16.48 Gaussian parameters in region S and later passes consume config-C
parameter codes. It is also autoregressive and reuses scratch values that the
teacher-forced training pass must retain for backward. The fit implementation
therefore shares the same serialized `fixed_math_engine`, `wide_alu_serial`,
single state-memory read port, single scratch read/write pair, and `fnv1a_byte`
observer while using a training-owned explicit FSM and activation addresses.
No common-core source is forked or changed.

General signed Q16.48 division is training-only and is implemented as a
112-cycle restoring divider. Its 14 signed division vectors match the existing
training arithmetic corpus. The logarithm follows the oracle's raw exponential
and ten-step Newton schedule through the shared arithmetic lanes. Model
mathematics is not replicated per head, layer, or observer.

Region X remains 6,144 x 64-bit words. The forward implementation uses the
stored-element layout in the table above: 5,016 forward words, including 144
compact causal-attention values and 216 compact probabilities. The complete
forward-plus-backward allocation remains 6,040 words, leaving the documented
104-word transient tail. Runtime-length observer segments advance through
explicit region bases, so unused maximum-shape gaps are neither hashed nor
mistaken for live elements.

Stages 0 through 3 match the accepted numeric trace byte-for-byte. The forward
event is:

| Field | Result |
|---|---|
| Event hash | `5f32020405610fa0` |
| State hash | `234ccf893ccd8e29` |
| Token hash | `1e001c1a94e6f3bd` |
| Activation hash | `cac9c30d4de95a14` |
| Loss raw | `00034233221b9ebf` |

Deterministic and randomized source/response/event stalls produce
byte-identical 1,216-byte four-event traces with SHA-256
`139783d40758bb5790bd5b1c4d34b2a887351cab495877c27745bb1d17a35314`.
The deterministic run takes 1,426,644,913 harness cycles; randomized stalls
raise that to 1,426,939,926 without changing an emitted byte. The complete
numeric-training development producer also remains passing.

The forward top routes under the same strict target conditions:

| Resource or metric | Forward result | Delta from initialization |
|---|---:|---:|
| LUT4 before packing | 13,125 / 83,640 | +7,591 |
| Logic LUT4 | 11,591 / 83,640 | +6,629 |
| Carry LUT4 | 1,534 / 83,640 | +962 |
| Placed logic sites | 13,559 / 83,640 | +7,843 |
| Flip-flops | 6,319 / 83,640 | +3,584 |
| DP16KD | 157 / 208 | 0 |
| MULT18X18D | 5 / 156 | +4 |
| I/O | 6 / 365 | 0 |
| Requested clock | 25.00 MHz | 0 |
| Routed maximum frequency | 44.57 MHz | +0.28 MHz |

The additional DSPs implement variable address products in the generic
matrix-vector and compact-attention schedulers; all Q16.48 model
multiplications still pass through the single shared fixed-math lane. The
placed design uses 16% of logic sites, 7% of flip-flops, 75% of EBR, and 3% of
DSPs, and passes timing without an override. Adam, multi-step execution, and
the fit evidence leaves remain outside this result.

## Realized backward result

The scheduled backward pass now covers the language-head derivative, both MLP
projections and RMS derivative, the output projection, causal multi-head
attention, all Q/K/V projections, attention RMS, the input residual, and the
initial RMS derivative. It then accumulates every one of the 14,272 parameter
gradients in the oracle's parameter and timestep order and emits the backward
observer.

The implementation exercises the complete region-X liveness schedule without
growing its 6,144-word allocation. Each current-timestep probability is
replaced in place by its `dlogit`; each MLP pre-activation is replaced by its
gated derivative; the released `fwd_x_mid` window retains the language-head
derivative while `bwd_d_res` carries the residual sum; and the final initial
RMS derivative replaces the released embedding window. The four 256-word
backward arrays begin at words 5,016, 5,272, 5,528, and 5,784. Two 32-word
work vectors and the in-place eight-word attention vector occupy only the
104-word tail beginning at words 6,040, 6,072, and 6,104. Every overwrite is
scheduled after the last read of the value it replaces.

Gradient accumulation remains signed Q16.48. The full 64-bit value reaches the
ordered FNV observer before `trs_quantize_code` and `trs_round_grid` produce
the signed g=2/8 code. Packed gradient codes use the cleared state tail at word
57,088 pending the first Adam conversion; the quantizer counters remain in
shadow until the Adam event, as required by the event boundary. No gradient
array is retained as 64-bit state.

Stages 0 through 4 match the accepted numeric trace byte-for-byte. The backward
event is:

| Field | Result |
|---|---|
| Event hash | `c46dc5c9be47222a` |
| State hash | `a76974ec2d088ed9` |
| Gradients hash | `d4e25f71e3c18d70` |
| Backward hash | `6bffd55c81679848` |
| Activation hash | `cac9c30d4de95a14` |
| Public stores/saturations/underflows | `0 / 0 / 0` |

Deterministic and randomized source/response/event stalls produce
byte-identical 1,520-byte five-event traces with SHA-256
`00137ae37316dbaeeaa5a3adf95e4e52107fe2f70718460778bba17bda41dae8`.
The deterministic run takes 1,506,255,157 harness cycles; randomized stalls
raise that to 1,506,550,170 without changing an emitted byte. The independent
numeric-training development producer remains passing.

The backward top routes under the same strict target conditions:

| Resource or metric | Backward result | Delta from forward |
|---|---:|---:|
| LUT4 before packing | 18,507 / 83,640 | +5,382 |
| Logic LUT4 | 16,149 / 83,640 | +4,558 |
| Carry LUT4 | 2,358 / 83,640 | +824 |
| Placed logic sites | 19,225 / 83,640 | +5,666 |
| Flip-flops | 8,471 / 83,640 | +2,152 |
| DP16KD | 157 / 208 | 0 |
| MULT18X18D | 5 / 156 | 0 |
| I/O | 6 / 365 | 0 |
| Requested clock | 25.00 MHz | 0 |
| Routed maximum frequency | 43.54 MHz | -1.03 MHz |

The implemented liveness schedule therefore preserves the projected memory
result, and backward introduces no new EBR or DSP use. The placed design
uses 22% of logic sites, 10% of flip-flops, 75% of EBR, and 3% of DSPs. It
passes strict routing without a timing override. Adam, the completed
one-step state hash, multi-step execution, and fit evidence remain outside
this result.

## Realized Adam and one-step completion result

The scheduled optimizer first updates the running beta powers and computes the
bias corrections and 5,000-step cosine learning rate through the shared
arithmetic lanes. It then visits all 14,272 parameters in increasing index
order. Each visit reads the wide initial parameter and packed gradient,
reconstructs the config-C value, clips the gradient, computes the two moment
updates and bias-corrected parameter update, and stores p=12/16, m=24/32, and
v=30/32 codes. The square-root schedule uses a leading-bit seed followed by
five integer Newton refinements through the shared signed divider. No second
math, divider, or observer lane is introduced.

At the stage-4 boundary, the hidden gradient counters hold exactly 14,272
stores, zero saturations, and 6,191 underflows. They become public only at
stage 5. During the first optimizer
pass, each four-word initial parameter is read before those same words become
its interleaved m/v codes. The parameter code is written into the final state
tail and the consumed gradient byte is cleared in place. The conversion ends
at word 78,495 with no staging storage and no unused state word.

Stages 5 and 6 match every ordered field in the numeric contract:

| Field | Adam event | Complete event |
|---|---|---|
| Event hash | `04a9f542b7de06ae` | `df99d13bbe434abc` |
| State hash | `4f248e34782a6160` | `4f248e34782a6160` |
| Parameter hash | `ac1e8012cd491eb4` | `ac1e8012cd491eb4` |
| Gradient hash | `6c23fd891741fb25` | `6c23fd891741fb25` |
| Adam m hash | `4facf83a87698a33` | `4facf83a87698a33` |
| Adam v hash | `ab37378887796389` | `ab37378887796389` |
| Beta1 / beta2 raw | `0000e66666666666` / `0000f33333333333` | same |
| Learning-rate raw | `0000028f5c28f5c2` | same |
| p/g/m/v stores | `14,272 / 14,272 / 14,272 / 14,272` | same |
| p/g/m/v saturations | `0 / 0 / 0 / 0` | same |
| p/g/m/v underflows | `44 / 6,191 / 0 / 0` | same |
| Zero denominators | `0` | same |

All seven events produce byte-identical 2,168-byte traces under deterministic
and randomized source, response, and event stalls, with SHA-256
`7f218a0c62ac1b597c6cbfc7a97e3e926de2996dba767f2ca7a5052776c56cac`.
The deterministic run takes 1,712,930,298 harness cycles; randomized stalls
raise that to 1,713,225,311 without changing an emitted byte. The separate
behavioral numeric-conformance result remains passing.

The complete one-step netlist preserves the 157-block memory allocation and
five-DSP arithmetic structure. It contains 21,977 logic LUT4s plus 3,228 carry
LUT4s before packing, places as 26,019 logic sites with 12,187 flip-flops, and
has a 37.33 MHz placement estimate against the strict 25 MHz target. Its
accepted seed-1 route completes in 463 batches at 43.24 MHz. Seeds 2, 3, and 4
also route at 44.64, 44.61, and 44.50 MHz, respectively, with identical
26,019-COMB, 12,187-FF, 157-EBR, and five-DSP utilization. The projected memory
projection therefore holds through the complete first update and routing is
not a routing blocker.

## Realized 32-step short-run result
 The multi-step scheduler re-enters forward, backward, and Adam after each
completed update, selects the next shuffled document, reconstructs the
packed p=12/16 parameters for later forward/backward passes, and retains the
accumulated quantizer counters. The sub-schedulers rearm only after their
completion handshakes. The state memory keeps the same owners, port widths,
address selects, and write-data selects as the single-update design; no
arithmetic or observer lane is added.

Both required short runs match every oracle field and every earlier per-stage
hash:

| Run | Events | Final state hash | Deterministic cycles | Randomized cycles |
|---|---:|---|---:|---:|
| `stop_after=1` | 7 | `4f248e34782a6160` | 1,712,930,298 | 1,713,225,311 |
| `stop_after=32` | 100 | `da975cbecc95c003` | 11,545,964,464 | 11,546,259,605 |

For each run, deterministic and randomized event TSVs are byte-identical even
though their cycle counts differ. The seven-event trace is 2,168 bytes with
SHA-256
`7f218a0c62ac1b597c6cbfc7a97e3e926de2996dba767f2ca7a5052776c56cac`;
the 100-event trace is 32,895 bytes with SHA-256
`3015a5f39517988d350f119a0496bb0ab940ae453eee33f32d6744ec380a4d62`.
The separate Phase 2B-num behavioral leaf reproduces its pinned hashes. It
does not execute the scheduled fit core; the shared hashes tie the two coverage
sets together.

The final synthesis and strict route, using the pinned seed 1 and 25 MHz
target, measure:

| Resource or metric | Final result |
|---|---:|
| LUT4 before packing | 25,349 / 83,640 |
| Logic LUT4 | 22,093 / 83,640 |
| Carry LUT4 | 3,256 / 83,640 |
| Placed logic sites | 26,179 / 83,640 |
| Flip-flops | 12,205 / 83,640 |
| DP16KD | 157 / 208 |
| MULT18X18D | 5 / 156 |
| I/O | 6 / 365 |
| Requested clock | 25.00 MHz |
| Routed maximum frequency | 44.01 MHz |
| Router iterations | 542,142 / 600,000 budget |

The RTL range guard rejects `stop_after` values outside `[1,32]` before
training starts. Relative to the unguarded placement it adds 111 placed
logic sites, leaves the FF count unchanged, and does not move DP16KD or DSP
use. No application array maps to distributed memory, and all runtime EBR
initialization payloads are zero.

## Accepted architecture

The architecture is device-fit viable with useful memory and timing margin.
The selected design should remain the implementation baseline: derive document
offsets, retain document order, compact only semantically unused padding, and
use the state overlay and scratch lifetimes above.

The reviewed memory disposition accepts the 206,144-byte measured subtotal as
confirmation of the unchanged 212,736-byte state-plus-scratch target. The
96,227-byte dataset index, 302,476-byte logical grand total, and 157-block
physical result remain mandatory separate report fields throughout Phase
2B-fit. The recorded result is simulation, synthesis, and place-and-route
against synthetic constraints, not a silicon measurement.
