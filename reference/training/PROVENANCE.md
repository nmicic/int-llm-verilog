# Vendored Phase 2B oracle provenance

## Operative in-repository pin

The Phase 2B training oracle is committed in this repository. These paths,
rather than an external repository or commit, are the operative references:

- `src/microgpt_int.c`: instrumented integer trainer;
- `src/train_state.h`: config-C storage quantizer and counters;
- `src/training_trace.h`: ordered state-hash observers;
- `tools/capture_phase2b_oracle.py`: one-step and 32-step contract capture;
- `results/replication-int8.json`: five-seed config-C convergence evidence;
- `../phase2b_config_c_oracle.json`: immutable ordered oracle contract.

The uninstrumented Phase 1A oracle remains separately pinned at
`../microgpt_int.c`. It was deliberately not replaced or modified.

## Historical lineage

The vendored subtree derives from the local `int-llm-q16-16` repository at
commit `074f0881095fdaa30a3919e909c4de024573f696`. That work derives from
`int-llm-precision-ladder` at
`7cc4b9400185b9774a59c3228ab4c8af60ee770b`, which derives from `int-llm`
at `0b4b6d04eb3e9e969d125804a154309eed3be9de`.

That chain is historical lineage only. A reader can build and verify the
accepted oracle entirely from committed paths in this repository.

## Checkable file identities

```text
b25fc25ec2c7f0f6fd9511412f53d46473cc6a89e26d14af4d32b9ba8a0021d4  reference/microgpt_int.c
b3949fcca1864fc8e649bdbda37e32d721c6ed5ea2b1edaafdd3c089431e7fe9  reference/training/src/microgpt_int.c
a907b6dfd165e60f772aa5d1ebd5228bdde85adc2877a9fcc84dc1316e58919d  reference/training/src/train_state.h
0b9593f1c38ccedf83e6509558e029789205278a776bd225abd9a446aa03f8b6  reference/training/src/training_trace.h
cfb1ce0e41d1590afdbfeb9a3c598a7df2f49511b948743cf6de7d4f02c81d2e  reference/training/tools/capture_phase2b_oracle.py
018ac692275d0c4a10029fe505fc3b7e216ab3dd8537c320ee184256ba71d9ba  reference/training/results/replication-int8.json
21d6952213c1afcd1ad22e9b7a630cfdc619d10f7497978d00a2a9a0d9d95735  reference/fp_math.h
466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb  model/model-wide.mgw
```

The model, math header, dataset fetcher, and Apache-2.0 license were already
byte-identical in the parent repository and were not copied into this subtree.
They are reused at `model/model-wide.mgw`, `reference/fp_math.h`,
`tools/fetch_input.py`, and `LICENSE`.

## Instrumentation separation and baseline proof

The instrumented source adds compile-time or argument-gated training-state
quantization, `--stop-after`, `--state-hashes`, reporting, seed, freeze, and
initialization controls. Without `-DMGPT_TRAIN_STATE`, every training-state
wrapper is an identity macro. With the define present but no
`--train-state` argument, all four arrays remain Q16.48.

The control gate proves both claims rather than asserting them:

```sh
make -C reference/training baseline
```

It runs the complete 5,000-step schedule twice. The hooks-compiled-out binary
and the hooks-live-but-inactive binary must both reproduce checkpoint SHA-256
`466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb`
byte for byte. `make bootstrap` invokes this gate.

## Accepted config C

The accepted configuration is linear:

```text
p=12/16,g=2/8,m=24/32,v=30/32
```

In particular, `v` does not use `:sqrt`. The five independent runs in
`results/replication-int8.json` all converged: median final loss 2.3931,
range 2.3315–2.8695, and 20/20 name-shaped samples for every seed. The 0.5380
spread is wider than the unrounded reference's measured 0.3756 and is retained
as a caveat. Regenerate those five runs with
`make -C reference/training replicate-config-c`.

`trs_round_grid()` rounds to a coarser binary grid with halfway cases away
from zero, including negative inputs. `tests/test_train_state.py` compares
the C implementation with an independent Python implementation across 4,000
random values at nine fraction widths. Per-array saturation and underflow
counters are part of the observer state.

## Ordered contract regeneration

The short oracle run is exactly 32 steps; `--stop-after` changes the loop
termination point but leaves the cosine-schedule denominator at 5,000.
Regenerate the contract with:

```sh
make -C reference/training phase2b-oracle
```

Vendoring intentionally changed only the two recorded executable strings from
`gpt_train_state` to `build/training-oracle/gpt_train_state`. The ordered
events and state hashes are unchanged. The immutable contract moved from
SHA-256
`85d2f71f99367ef6cdccaa789d92ae40e27a1f8bbb7bef4bf80a1932d62aedc4`
to
`013e8b4ef7f291a1fa570603fe3d727475192ee9c810f817bd07d1445e970adc`.

The observer consumes raw fixed-point words least-significant byte first under
the established FNV-1a convention. Events cover dataset parse/shuffle,
initialization, forward/loss, backward gradients, Adam updates, and completion.

## Dataset

Training uses Karpathy's makemore names corpus at commit
`988aa59e4d8fefa526d06f3b453ad116258398d4`. It is not vendored. The shared
`tools/fetch_input.py` fetcher requires:

```text
0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d  input.txt
228,145 bytes, 32,033 documents, 32,032 LF bytes, no final LF
```

## Claim boundary

Config-C training is not byte-exact against the Q16.48 checkpoint. Quantizing
live training state changes the optimizer trajectory. The committed
five-seed measurements establish convergence; the one-step and 32-step
contract establishes the exact trajectory that future RTL must reproduce.
