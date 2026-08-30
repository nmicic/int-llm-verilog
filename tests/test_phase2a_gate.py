#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fast structural checks for the development-locked Phase 2A producer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import evidence, phase2a_gate


ROOT = Path(__file__).resolve().parents[1]


class Phase2AGateTests(unittest.TestCase):
    def test_release_policy_matches_the_producer(self) -> None:
        config = evidence.load_config(ROOT)
        fake_tools = {
            name: {"path": name}
            for name in ("verilator", "yosys", "nextpnr-ecp5", "ecppack")
        }
        for gate in phase2a_gate.GATE_ORDER:
            with self.subTest(gate=gate):
                policy = config["leaf_gates"][gate]
                plan = phase2a_gate.plan_for(gate, fake_tools)
                self.assertEqual(policy["producer"], phase2a_gate.PRODUCER)
                self.assertEqual(
                    sorted(set(policy["required_inputs"])),
                    sorted(set(phase2a_gate.GATE_INPUTS[gate])),
                )
                self.assertEqual(
                    sorted(set(policy["required_outputs"])),
                    sorted(set(plan.outputs)),
                )
        self.assertNotIn("ecp5-release", config["leaf_gates"])
        self.assertEqual(
            config["gate_sets"]["ecp5-release"], phase2a_gate.GATE_ORDER
        )

    def test_nextpnr_plans_obey_the_strict_command_policy(self) -> None:
        config = evidence.load_config(ROOT)
        fake_tools = {
            "yosys": {"path": "yosys"},
            "nextpnr-ecp5": {"path": "nextpnr-ecp5"},
            "ecppack": {"path": "ecppack"},
        }
        for gate in ("pnr-ecp5", "bitstream-ecp5"):
            with self.subTest(gate=gate):
                plan = phase2a_gate.plan_for(gate, fake_tools)
                commands = [
                    {"argv": argv, "cwd": ".", "exit_code": 0}
                    for argv in plan.commands
                ]
                evidence.validate_command_policy(
                    commands, config["leaf_gates"][gate]["command_policy"]
                )

    def test_synthesis_metrics_require_target_memories_and_one_dsp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "design.json"
            cells: dict[str, dict[str, str]] = {}
            zero_init = {f"INITVAL_{index:02X}": "0" * 320 for index in range(64)}
            for store in ("model", "scratch"):
                for index in range(16):
                    cells[f"system.{store}_memory.lane.{index}"] = {
                        "type": "DP16KD",
                        "parameters": zero_init,
                    }
            for index in range(11):
                cells[f"other_ram.{index}"] = {"type": "DP16KD"}
            cells["system.multiply"] = {"type": "MULT18X18D"}
            cells["logic"] = {"type": "LUT4"}
            path.write_text(
                json.dumps({"modules": {"ecp5_top": {"cells": cells}}}),
                encoding="utf-8",
            )
            metrics = phase2a_gate.synthesis_metrics(path)
            self.assertEqual(metrics["ebr"], 43)
            self.assertEqual(metrics["model_ebr"], 16)
            self.assertEqual(metrics["scratch_ebr"], 16)
            self.assertEqual(metrics["dsp"], 1)

            cells["soft_memory"] = {"type": "$mem_v2"}
            path.write_text(
                json.dumps({"modules": {"ecp5_top": {"cells": cells}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(phase2a_gate.GateError, "unmapped"):
                phase2a_gate.synthesis_metrics(path)

    def test_routed_metrics_enforce_target_timing_and_hard_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            utilization = {
                name: {"used": used, "available": available}
                for name, used, available in (
                    ("TRELLIS_COMB", 5610, 83640),
                    ("TRELLIS_FF", 1182, 83640),
                    ("DP16KD", 43, 208),
                    ("MULT18X18D", 1, 156),
                    ("TRELLIS_IO", 6, 365),
                )
            }
            report = {
                "utilization": utilization,
                "fmax": {"clk": {"achieved": 56.38, "constraint": 25.0}},
            }
            path.write_text(json.dumps(report), encoding="utf-8")
            metrics = phase2a_gate.routed_metrics(path)
            self.assertEqual(metrics["target_mhz"], 25.0)
            self.assertFalse(metrics["physical_board"])

            report["fmax"]["clk"]["achieved"] = 24.99
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(phase2a_gate.GateError, "timing"):
                phase2a_gate.routed_metrics(path)

    def test_recording_is_locked_by_each_hardware_prerequisite(self) -> None:
        config = json.loads(json.dumps(evidence.load_config(ROOT)))
        for gate in phase2a_gate.HARDWARE_PREREQUISITES:
            config["leaf_gates"][gate]["producer"] = "tools/fake_hardware.py"
        with mock.patch.object(
            phase2a_gate.evidence,
            "load_config",
            return_value=config,
        ), mock.patch.object(
            phase2a_gate.evidence,
            "repository_state",
            return_value=("a" * 40, "b" * 40),
        ), mock.patch.object(
            phase2a_gate.evidence,
            "assert_record",
            side_effect=evidence.EvidenceError("no physical evidence"),
        ) as assertion:
            with self.assertRaisesRegex(
                phase2a_gate.GateError,
                "recording is locked.*hw-positive-ice40",
            ):
                phase2a_gate.assert_hardware_prerequisites()
        assertion.assert_called_once()


if __name__ == "__main__":
    unittest.main()
