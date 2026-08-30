# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

PYTHON ?= python3
YOSYS ?= yosys
NEXTPNR_ICE40 ?= nextpnr-ice40
ICEPACK ?= icepack
ECP5_TOOLCHAIN_ROOT ?= $(HOME)/tools/nextpnr-ecp5-0.11.1-prjtrellis-1.4_9
NEXTPNR_ECP5 ?= $(ECP5_TOOLCHAIN_ROOT)/bin/nextpnr-ecp5
ECPPACK ?= /opt/homebrew/opt/prjtrellis/bin/ecppack

ICE40_TOP := toolchain_smoke
ICE40_PCF := constraints/icebreaker-v1.1a.pcf
ICE40_BUILD := build/toolchain/ice40
ICE40_JSON := $(ICE40_BUILD)/design.json
ICE40_PNR_STAMP := $(ICE40_BUILD)/pnr.ok
ICE40_BIN := $(ICE40_BUILD)/design.bin

ECP5_TARGET_TOP := ecp5_top
ECP5_SMOKE_TOP := ecp5_toolchain_smoke
ECP5_LPF := constraints/ecp5-85f-cabga381-synthetic.lpf
ECP5_BUILD := build/toolchain/ecp5
ECP5_JSON := $(ECP5_BUILD)/design.json
ECP5_CONFIG := $(ECP5_BUILD)/design.config
ECP5_REPORT := $(ECP5_BUILD)/report.json
ECP5_BIT := $(ECP5_BUILD)/design.bit
ECP5_PATH := $(dir $(NEXTPNR_ECP5)):$(PATH)

.DELETE_ON_ERROR:
.NOTPARALLEL:

.PHONY: all bootstrap gate-bootstrap test-tools input doctor doctor-json \
	doctor-ice40 doctor-ecp5 \
	smoke-ice40 smoke-ecp5 lint sim-primitives sim-loader fit-probe-ice40 \
	sim-trace sim-positive sim-negative sim-infer synth-ice40 pnr-ice40 \
	bitstream-ice40 hw-positive-ice40 hw-negative-ice40 \
	hw-malformed-ice40 lint-ecp5 sim-primitives-ecp5 sim-loader-ecp5 \
	sim-trace-ecp5 sim-positive-ecp5 sim-negative-ecp5 cross-trace-ecp5 \
	synth-ecp5 pnr-ecp5 bitstream-ecp5 ecp5-release \
	verify-ice40 verify-hw-ice40 verify-ecp5 \
	verify-train-num-ecp5 verify-train-fit-ecp5 verify-train-ecp5 \
	verify-train verify \
	phase1a-development phase1a-record phase2a-development phase2a-record \
	phase2b-development phase2b-record phase2b-fit-development \
	phase2b-fit-record phase2b-all-development phase2b-all-record \
	train-num-ecp5 train-fit-lint-ecp5 train-fit-sim-ecp5 \
	train-fit-synth-ecp5 train-fit-pnr-ecp5 \
	hw-ice40-loopback hw-ice40-development hw-ice40-record \
	training-oracle-baseline training-oracle-test clean

all: bootstrap

bootstrap:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/bootstrap_check.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_fixtures.py --check
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -p 'test_*.py'
	$(MAKE) training-oracle-baseline training-oracle-test

training-oracle-baseline:
	$(MAKE) -C reference/training baseline

training-oracle-test:
	$(MAKE) -C reference/training test

gate-bootstrap:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/evidence.py record-bootstrap

test-tools:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -p 'test_*.py'

input:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/fetch_input.py

doctor:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/toolchain_doctor.py

doctor-json:
	@mkdir -p build/toolchain
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/toolchain_doctor.py \
		--require ice40 --write-json build/toolchain/toolchain-identity.json

doctor-ice40:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/toolchain_doctor.py --require ice40

doctor-ecp5:
	PATH="$(ECP5_PATH)" NEXTPNR_ECP5="$(NEXTPNR_ECP5)" \
		ECPPACK="$(ECPPACK)" PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) tools/toolchain_doctor.py --require ecp5

# This proves only that the local open-source iCE40 flow can build a tiny,
# fully constrained iCEBreaker bitstream. It is not a MicroGPT inference gate.
$(ICE40_BUILD):
	@mkdir -p "$@"

$(ICE40_JSON): tests/toolchain/ice40_smoke.v | doctor-ice40 $(ICE40_BUILD)
	$(YOSYS) -q -l "$(ICE40_BUILD)/yosys.log" \
		-p 'synth_ice40 -device u -spram -dsp -top $(ICE40_TOP) -json $@' \
		tests/toolchain/ice40_smoke.v

$(ICE40_PNR_STAMP): $(ICE40_JSON) $(ICE40_PCF) | doctor-ice40
	$(NEXTPNR_ICE40) --up5k --package sg48 --seed 1 --freq 12 \
		--json "$(ICE40_JSON)" --pcf "$(ICE40_PCF)" \
		--asc "$(ICE40_BUILD)/design.asc" \
		--report "$(ICE40_BUILD)/report.json" \
		--log "$(ICE40_BUILD)/nextpnr.log"
	test -s "$(ICE40_BUILD)/design.asc"
	test -s "$(ICE40_BUILD)/report.json"
	@touch "$@"

$(ICE40_BIN): $(ICE40_PNR_STAMP)
	$(ICEPACK) "$(ICE40_BUILD)/design.asc" "$@"
	test -s "$@"

smoke-ice40: $(ICE40_BIN)
	test -s "$(ICE40_JSON)"
	test -s "$(ICE40_BUILD)/design.asc"
	test -s "$(ICE40_BUILD)/report.json"
	test -s "$(ICE40_BIN)"
	@echo "ICE40_TOOLCHAIN_SMOKE=PASS"

# This proves only that the pinned local ECP5 tools can synthesize, route, and
# pack a tiny design against the synthetic CABGA381 constraint set. It is not a
# MicroGPT gate and does not represent an owned or tested board.
$(ECP5_BUILD):
	@mkdir -p "$@"

$(ECP5_JSON): tests/toolchain/ecp5_smoke.v | doctor-ecp5 $(ECP5_BUILD)
	$(YOSYS) -q -l "$(ECP5_BUILD)/yosys.log" \
		-p 'synth_ecp5 -top $(ECP5_SMOKE_TOP) -json $@' $<

$(ECP5_CONFIG): $(ECP5_JSON) $(ECP5_LPF) | doctor-ecp5
	PATH="$(ECP5_PATH)" "$(NEXTPNR_ECP5)" \
		--85k --package CABGA381 --speed 6 --seed 1 --freq 25 \
		--json "$(ECP5_JSON)" --lpf "$(ECP5_LPF)" \
		--textcfg "$@" --report "$(ECP5_REPORT)" \
		--log "$(ECP5_BUILD)/nextpnr.log"
	test -s "$@"
	test -s "$(ECP5_REPORT)"

$(ECP5_BIT): $(ECP5_CONFIG) | doctor-ecp5
	"$(ECPPACK)" --compress "$<" "$@"
	test -s "$@"

smoke-ecp5: $(ECP5_BIT)
	test -s "$(ECP5_JSON)"
	test -s "$(ECP5_CONFIG)"
	test -s "$(ECP5_REPORT)"
	test -s "$(ECP5_BIT)"
	@echo "ECP5_TOOLCHAIN_SMOKE=PASS development_only=1"

lint sim-primitives sim-loader fit-probe-ice40 sim-trace sim-positive \
sim-negative sim-infer synth-ice40 pnr-ice40 bitstream-ice40 \
hw-positive-ice40 hw-negative-ice40 hw-malformed-ice40:
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

lint-ecp5 sim-primitives-ecp5 sim-loader-ecp5 sim-trace-ecp5 \
sim-positive-ecp5 sim-negative-ecp5 cross-trace-ecp5 synth-ecp5 \
pnr-ecp5 bitstream-ecp5 ecp5-release:
	@PATH="$(ECP5_PATH)" NEXTPNR_ECP5="$(NEXTPNR_ECP5)" \
		ECPPACK="$(ECPPACK)" PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) tools/phase_gate.py "$@"

# Producers are deliberately separate from the public assertion-only leaves.
# Development mode runs real commands but cannot create release PASS evidence.
phase1a-development:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase1a_gate.py --development all

# This requires a clean committed tree and records every implemented Phase 1A
# simulation/synthesis leaf. Physical-board leaves remain separate and red.
phase1a-record:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase1a_gate.py all

# Dry-run the real UART host and hardware producer against a PTY/recorded
# RESULT stream. This path is structurally unable to create release evidence.
hw-ice40-loopback:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/hw_gate.py \
		--development --loopback all

# Rehearse with attached silicon but keep artifacts isolated from evidence.
hw-ice40-development:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/hw_gate.py --development \
		$(if $(ICE40_SERIAL_PORT),--port $(ICE40_SERIAL_PORT),) all

# The assertion-only bitstream leaf guarantees that the programmed image is
# already bound to this clean commit before any physical record is attempted.
hw-ice40-record: bitstream-ice40
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/hw_gate.py \
		$(if $(ICE40_SERIAL_PORT),--port $(ICE40_SERIAL_PORT),) all

# Phase 2A is development-only until all three iCE40 hardware evidence leaves
# pass. The producer enforces that order; this target can never write evidence.
phase2a-development:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase2a_gate.py --development all

# This remains hard-locked by tools/phase2a_gate.py until the Phase 1A board
# prerequisites are recorded against the same clean commit.
phase2a-record:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase2a_gate.py all

# Phase 2B-num is the accepted numeric-conformance deliverable. Development
# mode uses isolated artifacts and can neither create nor remove evidence.
phase2b-development: input
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase2b_gate.py --development

# Record the exact primitive, dataset, stop-after-1, and 32-step comparisons
# against a clean commit. This makes no synthesis, timing, or silicon claim.
phase2b-record: input
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase2b_gate.py

# Exercise the scheduled fit top through lint, both exact short simulations,
# synthesis, and strict routing without creating or deleting release evidence.
phase2b-fit-development: input
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase2b_fit_gate.py \
		--development all

# Record all four scheduled-fit leaves against one clean committed tree.
phase2b-fit-record: input
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase2b_fit_gate.py all

phase2b-all-development: phase2b-development phase2b-fit-development

phase2b-all-record: phase2b-record phase2b-fit-record

verify-ice40: gate-bootstrap
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

verify-hw-ice40: gate-bootstrap
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

verify-ecp5: gate-bootstrap
	@PATH="$(ECP5_PATH)" NEXTPNR_ECP5="$(NEXTPNR_ECP5)" \
		ECPPACK="$(ECPPACK)" PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) tools/phase_gate.py "$@"

verify-train-num-ecp5: gate-bootstrap
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

verify-train-fit-ecp5 verify-train-ecp5: gate-bootstrap
	@PATH="$(ECP5_PATH)" NEXTPNR_ECP5="$(NEXTPNR_ECP5)" \
		PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

train-num-ecp5:
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

train-fit-lint-ecp5 train-fit-sim-ecp5 train-fit-synth-ecp5 \
train-fit-pnr-ecp5:
	@PATH="$(ECP5_PATH)" NEXTPNR_ECP5="$(NEXTPNR_ECP5)" \
		PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/phase_gate.py "$@"

verify-train: verify-train-ecp5

# The primary release gate asserts clean-commit simulation/P&R evidence.
verify: verify-ice40

clean:
	@rm -rf build obj_dir
