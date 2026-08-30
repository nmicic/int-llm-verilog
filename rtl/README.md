# RTL organization

Phase 1A MicroGPT inference RTL is implemented with target-neutral logic kept
separate from the iCE40 platform wrapper:

    rtl/
      common/       loader, scheduler, arithmetic, transformer, RNG, formatter
      memory/       ready/valid target-neutral memory boundary
      ice40/        UP5K SPRAM/DSP/EBR adapters, UART transport, board top
      ecp5/         ECP5 EBR/DSP adapters and board wrapper
      training/     Phase 2B config-C simulation math, dataset, and trainer

`rtl/common` contains no vendor primitives. The iCE40 top loads all model
payload bytes into runtime SPRAM; its initialized EBR content is limited to
fixed format/formatting constants. The ECP5 adapter layer uses runtime-loaded
DP16KD model/scratch stores, a target-local single-lane multiply that is
machine-checked as one MULT18X18D, synchronized reset, a 25 MHz UART, and the
synthetic-pin `ecp5_top`. It remains development-only until Phase 1A physical
evidence unlocks Phase 2A recording.

`rtl/training` owns the Phase 2B corpus parse/shuffle, integer-only training
math, backward pass, Adam update, and ordered observers. Its accepted claim is
behavioral RTL simulation against the quantized oracle; it is not an ECP5
synthesis, timing, or silicon claim. See
`docs/architecture/phase2b-training-simulation.md` for the exact boundary.
