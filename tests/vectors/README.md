# RTL unit vectors

`packed_mul.txt` is a frozen direct C-oracle fixture for the operation absent
from `reference/vectors.txt`:

    low64(asr(signed64_activation * signed16_weight, 12))

Regenerate it only by compiling `tests/oracle/gen_packed_mul.c`, writing a
candidate under `build/`, and comparing that candidate byte-for-byte with the
committed file. The cases include `INT64_MIN`, both signs, discarded negative
fraction bits, output wrap, signed-int16 limits, and a deterministic xorshift
sequence. The simulation gate treats both the generator and frozen fixture as
inputs.

`integer_ops.txt` is likewise emitted only by
`tests/oracle/gen_integer_ops.c`. It freezes modulo add/subtract/negate,
bit-serial logical/arithmetic shifts, C truncation for signed division by 32,
FNV-1a byte steps, and raw little-endian 64-bit FNV sequences.
