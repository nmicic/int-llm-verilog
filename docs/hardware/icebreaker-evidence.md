# iCEBreaker physical-evidence bench procedure

The three hardware leaves use `tools/hw_gate.py`, separate from the Phase 1A
simulation/CAD producer because a physical session has different orchestration:
the UART endpoint must be open before programming releases the FPGA, and the
record must bind a specific FTDI device identity. The ordinary assertion-only
gate remains `tools/phase_gate.py`.

The producer runs a fresh SRAM program and UART session for each of canonical,
corrupt, and malformed input. It starts `tools/uart_host.py`, waits for its
`SERIAL_OPEN=PASS` synchronization marker, invokes `iceprog -S`, then persists
the decoded RESULT payload and FTDI identity JSON. The host still knows only
transport framing and byte comparison.

## macOS bench sequence

The producer uses direct SRAM programming (`iceprog -S`). Check the
iCEBreaker's solder-jumper configuration for that mode before starting.
The board supports both flash boot and direct SRAM loading through the FTDI.
[iCEBreaker hardware guide](https://docs.icebreaker-fpga.org/hardware/icebreaker/)

Attach the iCEBreaker v1.1a, then identify its FTDI callout endpoint:

```sh
python3 -m serial.tools.list_ports -v 'usbserial'
```

Use the `/dev/cu.*` callout endpoint for the FT2232 channel-B UART, not its
`/dev/tty.*` peer or the channel-A programmer interface. If macOS exposes only
one `cu.usbserial-*` entry for the board, that is the UART endpoint. The
producer requires VID `0403`, PID `6010` or `6014`, a nonempty FTDI serial, and
a product/descriptor; it refuses a generic PTY, Bluetooth port, or missing
device. Programming remains explicitly pinned to FTDI interface A.

From a clean `main` checkout, run exactly:

```sh
git status --short
make verify-ice40
make hw-ice40-record ICE40_SERIAL_PORT=/dev/cu.usbserial-REPLACE_ME
make verify-hw-ice40
```

`git status --short` must print nothing. If `make verify-ice40` reports stale or
missing evidence after a source commit, first run `make phase1a-record`, then
repeat `make verify-ice40`. Do not manually run `iceprog` between these steps:
the producer opens UART first and programs the same pinned bitstream separately
for every leaf.

If the host times out before `UART_STATUS READY`, check the **last** `cdone`
line in the programmer log. A low value during reset is expected. If it is
still low after programming, check the board's SRAM configuration first. If
it is high, check the channel-B UART endpoint and the board reset. The first
`READY` frame precedes the model transfer.

Successful recording creates, for each leaf:

- `build/evidence/hw-*-ice40.json` and `.log`;
- `build/hardware/hw-*-ice40/*-result.bin`, the raw decoded device bytes;
- `build/hardware/hw-*-ice40/board-identity.json`.

The evidence metrics include `physical_board: true`, board revision, callout
path, USB VID/PID, FTDI serial, descriptor, manufacturer/interface/location,
and transport timings. A device that disappears or changes identity during a
leaf makes the leaf fail.

## Pre-bench dry run

The development-only command is:

```sh
make hw-ice40-loopback
```

It uses a PTY, exercises the real `uart_host.py` process, serial-open/program
ordering, all load chunks and acknowledgements, RUN versus autonomous malformed
RESULT behavior, raw-result persistence, comparisons, and isolated development
logs. It replays the three pinned expected RESULT payloads and does not execute
`iceprog`, contact USB, run RTL, or create/modify release evidence. Those are
the explicitly untested physical variables until the bench session.

`make hw-ice40-development ICE40_SERIAL_PORT=...` is available for a physical
rehearsal that deliberately records no PASS evidence.
