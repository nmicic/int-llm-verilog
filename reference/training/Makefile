CC     ?= cc
PYTHON ?= python3

REPO_ROOT := ../..
BUILD_DIR := $(REPO_ROOT)/build/training-oracle

# Optimization is a caller choice; the flags below define semantics and
# stay in force regardless. -fwrapv is mandatory: the oracle relies on
# defined wrapping for signed overflow.
CFLAGS          ?= -O2 -Wall -Wextra -Werror -Wno-unused-function
REQUIRED_CFLAGS := -fwrapv -std=c11
CPPFLAGS_COMMON := -Isrc -I.. -DFP_MATH_WITH_STDIO -DFP_MATH_INT128_ALIASES

BASELINE_BIN := $(BUILD_DIR)/gpt_train_baseline
STATE_BIN    := $(BUILD_DIR)/gpt_train_state
REFERENCE    := $(REPO_ROOT)/model/model-wide.mgw
INPUT        := $(REPO_ROOT)/input.txt
FP_MATH      := ../fp_math.h
BASELINE_REPORT := $(BUILD_DIR)/baseline.json
ORACLE_CONTRACT := ../phase2b_config_c_oracle.json
REFERENCE_SHA := 466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb

.PHONY: all input baseline sweep-state replicate replicate-config-c \
	phase2b-oracle test clean help

all: $(BASELINE_BIN) $(STATE_BIN)

# Built WITHOUT -DMGPT_TRAIN_STATE. Every hook macro is the identity, so
# this binary proves the source edits themselves changed no arithmetic.
$(BUILD_DIR):
	mkdir -p $@

$(BASELINE_BIN): src/microgpt_int.c $(FP_MATH) src/train_state.h src/training_trace.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CPPFLAGS_COMMON) $(CFLAGS) $(REQUIRED_CFLAGS) \
		-o $@ src/microgpt_int.c

# Built WITH the hooks live. With no --train-state spec every array stays
# in Q16.48, so this binary must also reproduce the reference checkpoint.
$(STATE_BIN): src/microgpt_int.c $(FP_MATH) src/train_state.h src/training_trace.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CPPFLAGS_COMMON) -DMGPT_TRAIN_STATE \
		$(CFLAGS) $(REQUIRED_CFLAGS) -o $@ src/microgpt_int.c

$(INPUT):
	$(PYTHON) $(REPO_ROOT)/tools/fetch_input.py

input: $(INPUT)

# Control gate. Both binaries run the full 5,000-step schedule and must
# emit a checkpoint byte-identical to the pinned upstream training
# output. If this fails, no ladder result from this repo means anything.
baseline: $(BASELINE_BIN) $(STATE_BIN) $(INPUT)
	$(PYTHON) tools/verify_baseline.py \
		--binaries ./$(BASELINE_BIN) ./$(STATE_BIN) \
		--workdir $(REPO_ROOT) \
		--expected-sha $(REFERENCE_SHA) \
		--json $(BASELINE_REPORT)

sweep-state: $(STATE_BIN) $(INPUT)
	$(PYTHON) tools/run_state_ladder.py \
		--binary ./$(STATE_BIN) \
		--workdir $(REPO_ROOT) \
		--reference $(REFERENCE) \
		--plan rungs/state-ladder.json \
		--csv results/state_ladder.csv \
		--json results/state_ladder.json

# Near a precision cliff a single trajectory proves nothing. Every
# conclusion in RESULTS.md is required to survive these five seeds.
replicate: $(STATE_BIN) $(INPUT)
	$(PYTHON) tools/replicate.py \
		--binary ./$(STATE_BIN) \
		--workdir $(REPO_ROOT) \
		--json results/replication.json \
		--specs none \
			"p=12/16,g=11/16" \
			"p=12/16,g=11/16,m=24/32,v=30/32" \
			"p=12/16,g=11/16,m=24/32,v=20/16:sqrt" \
			"m=22" "m=24" "v=30/32" "v=40" "p=16,g=16,m=16,v=16"

replicate-config-c: $(STATE_BIN) $(INPUT)
	$(PYTHON) tools/replicate.py \
		--binary ./$(STATE_BIN) \
		--workdir $(REPO_ROOT) \
		--json results/replication-int8.json \
		--specs \
			"p=12/16,g=3/8,m=24/32,v=20/16:sqrt" \
			"p=12/16,g=2/8,m=24/32,v=30/32"

phase2b-oracle: $(STATE_BIN) $(INPUT)
	$(PYTHON) tools/capture_phase2b_oracle.py \
		--binary ./$(STATE_BIN) --input $(INPUT) \
		--workdir $(REPO_ROOT) --short-steps 32 \
		--output $(ORACLE_CONTRACT)

test: $(STATE_BIN)
	MGPT_STATE_BINARY=$(abspath $(STATE_BIN)) \
		$(PYTHON) -I -B -m unittest discover -s tests -v

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "make input        fetch the pinned makemore corpus"
	@echo "make baseline     control gate: reproduce the pinned checkpoint"
	@echo "make sweep-state  run the training-state precision ladder"
	@echo "make replicate    re-run key rungs across five seeds"
	@echo "make replicate-config-c  re-run accepted config C across five seeds"
	@echo "make phase2b-oracle  capture ordered config-C state hashes"
	@echo "make test         unit tests for the quantizer"
