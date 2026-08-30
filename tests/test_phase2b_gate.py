#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fast policy and regression checks for the Phase 2B producer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools import check_training_trace, evidence, phase2b_fit_gate, phase2b_gate


ROOT = Path(__file__).resolve().parents[1]


class Phase2BGateTests(unittest.TestCase):
    def test_release_policy_matches_the_producer(self) -> None:
        config = evidence.load_config(ROOT)
        policy = config["leaf_gates"][phase2b_gate.GATE]
        self.assertEqual(policy["producer"], phase2b_gate.PRODUCER)
        self.assertEqual(
            sorted(set(policy["required_inputs"])),
            phase2b_gate.unique(phase2b_gate.GATE_INPUTS),
        )
        identities = {
            name: {"path": f"/tools/{name}"}
            for name in policy["required_tools"]
        }
        plan = phase2b_gate.plan_for(identities)
        self.assertEqual(
            sorted(set(policy["required_outputs"])),
            phase2b_gate.unique(plan.outputs),
        )
        self.assertEqual(
            sum(Path(command[0]).name == "verilator" for command in plan.commands),
            6,
        )
        for command in plan.commands:
            if Path(command[0]).name == "verilator":
                self.assertNotIn("-Wno-fatal", command)
                for warning in phase2b_gate.REVIEWED_VERILATOR_WARNINGS:
                    self.assertIn(warning, command)

    def test_training_gate_classification(self) -> None:
        config = evidence.load_config(ROOT)
        self.assertNotIn("train-ice40-release", config["leaf_gates"])
        self.assertNotIn("verify-train-ice40", config["gate_sets"])
        self.assertEqual(
            config["gate_sets"]["verify-train-num-ecp5"],
            [phase2b_gate.GATE],
        )
        fit_leaves = [
            "train-fit-lint-ecp5",
            "train-fit-sim-ecp5",
            "train-fit-synth-ecp5",
            "train-fit-pnr-ecp5",
        ]
        self.assertEqual(
            config["gate_sets"]["verify-train-fit-ecp5"], fit_leaves
        )
        self.assertEqual(
            config["gate_sets"]["verify-train-ecp5"],
            [phase2b_gate.GATE, *fit_leaves],
        )
        for gate in fit_leaves:
            self.assertEqual(
                config["leaf_gates"][gate]["producer"],
                phase2b_fit_gate.PRODUCER,
            )

    def test_development_cleanup_cannot_touch_release_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            release_record = root / "release" / "train-num-ecp5.json"
            release_record.parent.mkdir(parents=True)
            original = b'{"result":"PASS"}\n'
            release_record.write_bytes(original)
            development_log = root / "development" / "evidence" / "gate.log"
            development_artifacts = root / "development" / "phase2b"
            development_artifacts.joinpath(phase2b_gate.GATE).mkdir(parents=True)
            phase2b_gate.prepare_gate_outputs(
                None,
                development_log,
                development_artifacts,
            )
            self.assertEqual(release_record.read_bytes(), original)

    def test_contract_has_the_pinned_event_ladder(self) -> None:
        contract = json.loads(
            (ROOT / phase2b_gate.CONTRACT).read_text(encoding="utf-8")
        )
        self.assertEqual(len(contract["stop_after_1"]["events"]), 7)
        self.assertEqual(len(contract["short_run"]["events"]), 100)
        self.assertEqual(contract["short_run"]["stop_after"], 32)
        self.assertEqual(
            contract["stop_after_1"]["events"][-1]["state_hash"],
            "4f248e34782a6160",
        )
        self.assertEqual(
            contract["short_run"]["events"][-1]["state_hash"],
            "da975cbecc95c003",
        )

    def test_trace_checker_accepts_an_ordered_oracle_prefix(self) -> None:
        contract = json.loads(
            (ROOT / phase2b_gate.CONTRACT).read_text(encoding="utf-8")
        )
        prefix = check_training_trace.select_expected_events(contract, 1, 2)
        self.assertEqual(
            [event["stage"] for event in prefix],
            ["dataset-parsed", "dataset-shuffled"],
        )
        with self.assertRaisesRegex(ValueError, "outside oracle run"):
            check_training_trace.select_expected_events(contract, 1, 0)
        with self.assertRaisesRegex(ValueError, "outside oracle run"):
            check_training_trace.select_expected_events(contract, 1, 8)


if __name__ == "__main__":
    unittest.main()
