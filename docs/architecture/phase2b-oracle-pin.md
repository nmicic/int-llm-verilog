# Phase 2B quantized-oracle pin

This document records the completed prerequisite in SPEC §11. The subsequent
RTL simulation implementation and gate are documented separately in
`docs/architecture/phase2b-training-simulation.md`.

## Source and configuration

- oracle: `reference/training/src/microgpt_int.c`
- quantizer: `reference/training/src/train_state.h`
- ordered observers: `reference/training/src/training_trace.h`
- provenance and baseline gate: `reference/training/PROVENANCE.md`
- five-seed config-C evidence: `reference/training/results/replication-int8.json`
- configuration: `p=12/16,g=2/8,m=24/32,v=30/32`
- representation: linear for all four arrays; config C has no `:sqrt`
- training schedule denominator: 5,000 steps
- exact short-run length: 32 steps

The 32-step gate is a power-of-two checkpoint that covers 32 shuffled
documents and multiple cosine-schedule positions while remaining close to the
20-step lower bound for a serialized RTL simulation. `--stop-after` controls
only loop termination; the oracle continues dividing the learning-rate angle
by 5,000.

Config C is backed by the five vendored runs in
`reference/training/results/replication-int8.json`: 0/5 diverged, median final
loss 2.3931, range 2.3315–2.8695, and 20/20 name-shaped samples for every seed.
Its 0.5380 loss spread is wider than the unrounded reference's measured
0.3756; that caveat is part of the pinned provenance.

## Ordered contract

The immutable contract is `reference/phase2b_config_c_oracle.json`:

- schema: `int-llm-verilog/phase2b-oracle-contract/v1`
- oracle hash schema: `int-llm-verilog/training-state-hash/v1`
- SHA-256: `013e8b4ef7f291a1fa570603fe3d727475192ee9c810f817bd07d1445e970adc`
- `stop_after=1`: seven ordered events, final state hash `4f248e34782a6160`
- 32-step run: 100 ordered events, final state hash `da975cbecc95c003`

Each trace starts with parsed dataset, shuffled dataset/tokenizer, and
initialized model events. Every training step then records forward/loss,
backward-gradient, and Adam-update events, followed by one run-complete event.
Component hashes cover the dataset, tokenizer, tokens, parameters, gradients,
both Adam moment arrays, forward activations, backward scratch, RNG state,
beta powers, loss, learning rate, saturation counts, and underflow counts.
Raw fixed-point words use FNV-1a in canonical little-endian byte order.

The staged-memory gate supplies the pinned raw corpus bytes under
deterministic and randomized latency and reproduce the same parse/shuffle
events. The simulation storage service may delay bytes but may not parse,
shuffle, consume RNG, or perform training mathematics.

## Verification performed before pinning

- vendored oracle unit tests: 9/9 PASS;
- full 5,000-step baseline, hooks compiled out: checkpoint exact;
- full 5,000-step baseline, hooks compiled in but inactive: checkpoint exact;
- expected checkpoint SHA-256:
  `466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb`;
- AddressSanitizer 32-step trace matched the optimized trace byte-for-byte;
- two independent contract captures matched byte-for-byte.

Phase 2B RTL implementation was permitted to begin only against this config and
contract. It must not claim equality to the unquantized Q16.48 checkpoint.
