# Vendored Phase 2B quantized training oracle

This subtree was vendored into `int-llm-verilog` after an exploration spike
asked one question: **can MicroGPT be trained end to end with training state
narrower than Q16.48, and if so, what has to change to keep it converging?**

It is the training-state counterpart to the historical
`int-llm-precision-ladder` work, which narrowed
*stored weights for inference* and deliberately left everything else in
Q16.48. Parameters, gradients, and the two Adam moment arrays were never
part of that sweep. They are the entire subject of this one.

> **Status:** config C has converged on all five measured seeds and is the
> accepted reduced-precision oracle configuration for `int-llm-verilog`
> Phase 2B. The control gate still requires the uninstrumented and inactive-
> instrumentation binaries to reproduce the full Q16.48 checkpoint exactly.

## Why it matters

The Q16.48 oracle keeps four int64 arrays over 14,272 parameters:

| Array | Bytes |
| --- | ---: |
| parameters | 114,176 |
| gradients | 114,176 |
| Adam first moment | 114,176 |
| Adam second moment | 114,176 |
| **total** | **456,704** |

That is 95% of the 468 KB of block RAM on an ECP5 LFE5U-85F before
activations, the 228,145-byte corpus, or shuffle state, which is why
on-chip training reads as blocked on both FPGA targets. If the same
training converges with narrower state, the constraint changes shape.

## Method

Arithmetic stays in Q16.48 throughout. Only the *stored width* of each
array becomes an experiment variable, applied as a quantization on every
store inside `adam_update`. Each array is described by
`(fraction_bits F, container_bits W, representation)`:

```
p=12/16      parameters: 12 fractional bits, stored as int16
g=2/8        gradients: 2 fractional bits, stored as int8
m=24/32      first moment: 24 fractional bits, stored as int32
v=30/32      second moment: 30 fractional bits, stored linearly as int32
```

Representable magnitude is `2^(W-1-F)` with a quantum of `2^-F`, so F and
W trade range against resolution. That trade is the experiment.

### The control gate

`make baseline` runs the full 5,000-step schedule twice and requires both
runs to emit a checkpoint byte-identical to the pinned upstream training
output `466cfe9d…`:

- `gpt_train_baseline`, built without `-DMGPT_TRAIN_STATE`, proves the
  edits to `microgpt_int.c` changed no arithmetic;
- `gpt_train_state`, built with the hooks live but given no rung spec,
  proves the quantizer is inert when every array stays in Q16.48.

If either fails, no result in this repository means anything.

### Phase 2B ordered-state oracle

`--stop-after N` stops execution without changing the cosine schedule's
5,000-step denominator. `--state-hashes FILE` emits an argument-gated JSONL
observer trace using canonical little-endian FNV-1a. It records parsed and
shuffled dataset state, initialization, forward/loss, backward gradients,
each Adam update, and the final state. Component hashes cover all parameter,
gradient, and moment words plus live activation/backward state and scalar RNG
and optimizer state.

The pinned short run is 32 steps: a power-of-two checkpoint that exercises 32
independently shuffled documents while keeping the eventual limb-serial RTL
gate close to the permitted 20-step minimum. `make phase2b-oracle` captures
both `stop_after=1` and 32-step traces and proves their shared prefix agrees.

### The gate is behavioural, not exact

The weight ladder could compare by hash because it rounded a frozen model.
This one cannot. Rounding training state changes the trajectory, so by
step 5,000 the result is a genuinely different model, and
`sample_sha256` comparison is meaningless. Rungs are judged on final
loss against the reference and on whether the 20 samples are still
name-shaped.

### Single runs do not count

Training is chaotic and the reference itself moves by 0.376 in final loss
across seeds. Near a precision cliff one trajectory proves nothing — in
the first sweep `m=22` passed on seed 42 and then diverged on four of five
seeds. Every published conclusion has to survive `make replicate`.

## Usage

    make -C reference/training input
    make -C reference/training baseline
    make -C reference/training sweep-state
    make -C reference/training replicate
    make -C reference/training replicate-config-c
    make -C reference/training phase2b-oracle
    make -C reference/training test

A single 5,000-step training run takes about 2.4 seconds, so the entire
sweep is cheap enough to rerun on every change.

Direct use:

    build/training-oracle/gpt_train_state \
      --train-state "p=12/16,g=2/8,m=24/32,v=30/32" \
      --stop-after 32 --state-hashes trace.jsonl

## Results

See [RESULTS.md](RESULTS.md). In short: flat Q16.16 across all four arrays
diverges on every seed tried, but config C
`p=12/16,g=2/8,m=24/32,v=30/32` converged on all five seeds. Its 156,992-byte
stored state is 34.4% of the wide Q16.48 state.

## Layout

```
src/train_state.h          quantizer, instrumentation, spec grammar
src/training_trace.h       argument-gated ordered state observers
src/microgpt_int.c         upstream oracle plus gated training hooks
../fp_math.h               shared upstream arithmetic, untouched
tools/run_state_ladder.py  ladder driver, CSV/JSON evidence
tools/replicate.py         multi-seed replication
tools/verify_baseline.py   control gate
tools/capture_phase2b_oracle.py  one-step and 32-step trace capture
../../tools/fetch_input.py shared pinned corpus fetch
rungs/state-ladder.json    the rung plan
results/                   committed evidence
```

Provenance and hashes are in [PROVENANCE.md](PROVENANCE.md).
Licensed under Apache-2.0.
