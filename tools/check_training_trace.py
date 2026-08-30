#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Compare a Phase 2B RTL TSV trace with the immutable oracle contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


STAGES = {
    0: "dataset-parsed",
    1: "dataset-shuffled",
    2: "initialized",
    3: "forward-loss",
    4: "backward-gradient",
    5: "adam-update",
    6: "run-complete",
}

HEX_FIELDS = (
    "event_hash",
    "state_hash",
    "dataset_hash",
    "tokenizer_hash",
    "tokens_hash",
    "params_hash",
    "gradients_hash",
    "adam_m_hash",
    "adam_v_hash",
    "activations_hash",
    "backward_hash",
    "rng_state",
    "beta1_pow_raw",
    "beta2_pow_raw",
    "loss_raw",
    "learning_rate_raw",
)


def parse_actual(path: Path) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != 32:
            raise ValueError(f"{path}:{line_number}: expected 32 fields, got {len(fields)}")
        stage_id = int(fields[1])
        if stage_id not in STAGES:
            raise ValueError(f"{path}:{line_number}: unknown stage {stage_id}")
        event: dict[str, object] = {
            "ordinal": int(fields[0]),
            "stage": STAGES[stage_id],
            "step": int(fields[2]),
        }
        for name, value in zip(HEX_FIELDS, fields[3:19], strict=True):
            event[name] = value.lower()
        event["stores"] = [int(value) for value in fields[19:23]]
        event["saturations"] = [int(value) for value in fields[23:27]]
        event["underflows"] = [int(value) for value in fields[27:31]]
        event["denom_zero"] = int(fields[31])
        events.append(event)
    return events


def select_expected_events(
    contract: dict[str, object], stop_after: int, prefix_events: int | None
) -> list[dict[str, object]]:
    run_name = "stop_after_1" if stop_after == 1 else "short_run"
    run = contract[run_name]
    if not isinstance(run, dict) or not isinstance(run.get("events"), list):
        raise ValueError(f"oracle run {run_name} has no events list")
    expected = run["events"]
    if prefix_events is not None:
        if prefix_events <= 0 or prefix_events > len(expected):
            raise ValueError("prefix_events outside oracle run")
        expected = expected[:prefix_events]
    return expected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, choices=(1, 32), required=True)
    parser.add_argument(
        "--prefix-events",
        type=int,
        help="compare only this nonzero prefix of the selected oracle run",
    )
    parser.add_argument(
        "--compare-other",
        type=Path,
        help="also require this trace to be byte-identical to --actual",
    )
    args = parser.parse_args()

    contract = json.loads(args.contract.read_text())
    try:
        expected = select_expected_events(
            contract, args.stop_after, args.prefix_events
        )
    except ValueError as error:
        raise SystemExit(f"TRAINING_TRACE=FAIL {error}") from error
    actual = parse_actual(args.actual)
    if len(actual) != len(expected):
        raise SystemExit(
            f"TRAINING_TRACE=FAIL count expected={len(expected)} actual={len(actual)}"
        )
    for index, (wanted, observed) in enumerate(zip(expected, actual, strict=True)):
        for key, wanted_value in wanted.items():
            if key == "type":
                continue
            if key not in observed:
                raise SystemExit(
                    "TRAINING_TRACE=FAIL "
                    f"event={index} stage={wanted['stage']} missing_field={key}"
                )
            if observed[key] != wanted_value:
                raise SystemExit(
                    "TRAINING_TRACE=FAIL "
                    f"event={index} stage={wanted['stage']} field={key} "
                    f"expected={wanted_value} actual={observed[key]}"
                )
    if args.compare_other is not None:
        if args.actual.read_bytes() != args.compare_other.read_bytes():
            raise SystemExit(
                "TRAINING_STALL_EQ=FAIL "
                f"left={args.actual} right={args.compare_other}"
            )
        print(
            "TRAINING_STALL_EQ=PASS "
            f"stop_after={args.stop_after} bytes={args.actual.stat().st_size}"
        )
    print(
        f"TRAINING_TRACE=PASS stop_after={args.stop_after} events={len(actual)} "
        f"final_state_hash={actual[-1]['state_hash']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
