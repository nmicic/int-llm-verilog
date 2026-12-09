# MicroGPT inference on a physical ULX3S

On 9 December 2026 a ULX3S v3.0.8 with an ECP5-12F ran the canonical MicroGPT
checkpoint at 25 MHz. The host measured **8.019 seconds** from the UART
`RUN` command to the decoded `RESULT`. The FPGA returned all 20 reference
names, the sample and raw-logit hashes, and the step count of 122. The corrupt
and malformed fixtures were run in separate sessions on the same board.

| Fixture | Decoded bytes | Observed result | Board record |
| --- | ---: | --- | --- |
| Canonical | 417 | Sample hash `0f6b22da7c9b715b`, raw-logit hash `0610f72f01c199cb`, `RTL_GATE=PASS` | [Capture](canonical.bin) · [UART log](canonical.log) |
| Corrupt | 417 | Same sample hash, raw-logit hash `b10c3a08150e95c6`, expected `RTL_GATE=FAIL` | [Capture](corrupt.bin) · [UART log](corrupt.log) |
| Malformed | 13 | Loader returned `RTL_ERROR=0a` followed by a newline | [Capture](malformed.bin) · [UART log](malformed.log) |

Each UART log starts with `READY` and contains 468 acknowledgements covering
29,944 bytes at 115200 baud. The host sent `RUN` for the canonical and corrupt
fixtures. The malformed input produced its result immediately after the final
acknowledgement. The host also measured 8.019 seconds for the corrupt input.

To compare the captured bytes with their reference files, run these commands
from the repository root.

```sh
cmp docs/hardware/ulx3s-12f/canonical.bin expected_output.txt
cmp docs/hardware/ulx3s-12f/corrupt.bin reference/expected_corrupt_output.txt
cmp docs/hardware/ulx3s-12f/malformed.bin reference/expected_malformed_output.txt
```

The board reported JTAG IDCODE `0x21111043`. openFPGALoader loaded the
257,029-byte bitstream into volatile configuration memory. Its SHA-256 is
`138db22a71fb212f985908b66a0f5d1f05523da6964f5b04f62fd2f1ea859da8`.
[Tested bitstream](design/inference.bit)

The bench used the repository's ECP5 inference scheduler and model memory.
The board-specific RTL reduced scratch memory to 4,096 words and added a UART
BREAK reset so the host could start a fresh session for each fixture.
[Board top](design/ulx3s_inference.sv) · [Pin constraints](design/ulx3s.lpf) ·
[Core configuration](design/ecp5_core_system.sv) · [Memory adapter](design/ecp5_ebr16_adapter.sv)
