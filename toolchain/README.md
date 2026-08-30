# Toolchain locks

Release evidence identifies tools by reported version, package/provider, and
the SHA-256 of the resolved executable. The initial iCE40 profile records the
Homebrew tools used to validate the bootstrap machine:

- `ice40-homebrew-arm64.lock.json`: macOS on arm64, Yosys, Verilator,
  nextpnr-ice40, and IceStorm/icepack.

The lock deliberately contains no machine-local paths. `make doctor` reports
resolved paths for diagnosis, and `make doctor-json` writes the complete local
identity under ignored `build/`.

This Homebrew profile identifies one environment; it is not a hermetic build.
A checksum-pinned OSS CAD Suite or container is required before claiming
cross-machine bitstream reproducibility. No bitstream hash is pinned until the
real design reproduces twice under one locked profile.

There is no ECP5 lock yet because nextpnr-ecp5 and a physical Phase 2 board are
not selected. A Phase 2 lock is added only with that target.
