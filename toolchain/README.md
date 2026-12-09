# Toolchain locks

Release evidence identifies tools by reported version, package/provider, and
the SHA-256 of the resolved executable. The initial iCE40 profile records the
Homebrew tools used to validate the bootstrap machine:

- `ice40-homebrew-arm64.lock.json`: macOS on arm64, Yosys, Verilator,
  nextpnr-ice40, and IceStorm/icepack.

The lock deliberately contains no machine-local paths. `make doctor` reports
resolved paths for diagnosis, and `make doctor-json` writes the complete local
identity under ignored `build/`.

Two iCE40 builds under this Homebrew profile produced byte-identical
bitstreams. The build record includes the SHA-256 and the routed resources.
[iCE40 build result](../docs/architecture/phase1a-area-review.md#4-final-placed-and-routed-result)

The ECP5-85F simulation and device-fit results use the
[ECP5 toolchain profile](ecp5-source-arm64.lock.json), which records the
compiler and tool binary hashes. The physical ULX3S ECP5-12F run identifies
its programmed bitstream alongside the UART captures.
[ULX3S bench record](../docs/hardware/ulx3s-12f/README.md)
