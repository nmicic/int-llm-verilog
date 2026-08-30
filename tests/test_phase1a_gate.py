#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fast structural tests for the Phase 1A evidence producer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from tools import evidence, hw_gate, phase1a_gate, phase2a_gate


ROOT = Path(__file__).resolve().parents[1]


class Phase1AGateTests(unittest.TestCase):
    def test_development_runs_preserve_existing_release_evidence(self) -> None:
        cases = (
            (phase1a_gate, "sim-loader"),
            (phase2a_gate, "sim-loader-ecp5"),
        )
        for producer, gate in cases:
            with self.subTest(producer=producer.PRODUCER):
                self._assert_development_run_preserves_release_files(
                    producer, gate
                )

    def test_hardware_development_cleanup_preserves_release_evidence(self) -> None:
        gate = "hw-positive-ice40"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = root / "build/evidence/hw-positive-ice40.json"
            release_log = root / "build/evidence/hw-positive-ice40.log"
            release_work = root / "build/hardware/hw-positive-ice40/result.bin"
            for path in (record, release_log, release_work):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"release-sentinel\n")
            development_log = (
                root / "build/development/evidence/hardware/hw-positive-ice40.log"
            )
            development_root = root / "build/development/hardware"
            hw_gate.prepare_gate_outputs(
                gate,
                None,
                development_log,
                development_root,
            )
            self.assertEqual(record.read_bytes(), b"release-sentinel\n")
            self.assertEqual(release_log.read_bytes(), b"release-sentinel\n")
            self.assertEqual(release_work.read_bytes(), b"release-sentinel\n")

    def test_hardware_loopback_can_never_record(self) -> None:
        with self.assertRaisesRegex(hw_gate.GateError, "development-only"):
            hw_gate.run_gate(
                "hw-positive-ice40",
                development=False,
                loopback=True,
            )

    def _assert_development_run_preserves_release_files(
        self, producer: Any, gate: str
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence_directory = root / "build" / "evidence"
            evidence_directory.mkdir(parents=True)
            record_path = evidence_directory / f"{gate}.json"
            release_log_path = evidence_directory / f"{gate}.log"
            release_work_path = (
                root / producer.RELEASE_ARTIFACT_ROOT / gate / "sentinel.bin"
            )
            release_work_path.parent.mkdir(parents=True)

            record_bytes = b'{"sentinel":"release-record"}\n'
            log_bytes = b"release log\n"
            work_bytes = b"release artifact\n"
            record_path.write_bytes(record_bytes)
            release_log_path.write_bytes(log_bytes)
            release_work_path.write_bytes(work_bytes)

            config = {
                "evidence_directory": "build/evidence",
                "leaf_gates": {
                    gate: {
                        "producer": producer.PRODUCER,
                        "required_inputs": sorted(
                            set(producer.GATE_INPUTS[gate])
                        ),
                        "required_outputs": [],
                        "required_tools": [],
                    }
                },
            }
            empty_plan = producer.GatePlan([], [], lambda _: {})
            with mock.patch.object(producer, "ROOT", root), mock.patch.object(
                producer.evidence, "load_config", return_value=config
            ), mock.patch.object(
                producer, "resolved_tools", return_value={}
            ), mock.patch.object(
                producer, "plan_for", return_value=empty_plan
            ):
                self.assertIsNone(producer.run_gate(gate, development=True))

            self.assertEqual(record_path.read_bytes(), record_bytes)
            self.assertEqual(release_log_path.read_bytes(), log_bytes)
            self.assertEqual(release_work_path.read_bytes(), work_bytes)
            self.assertTrue(
                (
                    root
                    / producer.DEVELOPMENT_LOG_ROOT
                    / f"{gate}.log"
                ).is_file()
            )

    def test_release_policy_matches_the_producer(self) -> None:
        config = evidence.load_config(ROOT)
        fake_tools = {
            name: {"path": name}
            for name in ("verilator", "yosys", "nextpnr-ice40", "icepack")
        }
        for gate in phase1a_gate.GATE_ORDER:
            with self.subTest(gate=gate):
                policy = config["leaf_gates"][gate]
                plan = phase1a_gate.plan_for(gate, fake_tools)
                self.assertEqual(policy["producer"], phase1a_gate.PRODUCER)
                self.assertEqual(
                    sorted(set(policy["required_inputs"])),
                    sorted(set(phase1a_gate.GATE_INPUTS[gate])),
                )
                self.assertEqual(
                    sorted(set(policy["required_outputs"])),
                    sorted(set(plan.outputs)),
                )

    def test_nextpnr_plans_obey_the_strict_command_policy(self) -> None:
        config = evidence.load_config(ROOT)
        fake_tools = {
            "yosys": {"path": "yosys"},
            "nextpnr-ice40": {"path": "nextpnr-ice40"},
        }
        for gate in ("fit-probe-ice40", "pnr-ice40"):
            with self.subTest(gate=gate):
                plan = phase1a_gate.plan_for(gate, fake_tools)
                commands = [
                    {"argv": argv, "cwd": ".", "exit_code": 0}
                    for argv in plan.commands
                ]
                evidence.validate_command_policy(
                    commands,
                    config["leaf_gates"][gate]["command_policy"],
                )

        bitstream_tools = {
            "yosys": {"path": "yosys"},
            "nextpnr-ice40": {"path": "nextpnr-ice40"},
            "icepack": {"path": "icepack"},
        }
        plan = phase1a_gate.plan_for("bitstream-ice40", bitstream_tools)
        commands = [
            {"argv": argv, "cwd": ".", "exit_code": 0}
            for argv in plan.commands
        ]
        evidence.validate_command_policy(
            commands,
            config["leaf_gates"]["bitstream-ice40"]["command_policy"],
        )

    def test_hardware_policies_match_plans_and_require_sram_programming(self) -> None:
        config = evidence.load_config(ROOT)
        fake_tools = {
            "python3": {"path": "python3"},
            "iceprog": {"path": "iceprog"},
        }
        identity = {
            "usb_vendor_id": 0x0403,
            "usb_product_id": 0x6010,
            "ftdi_serial": "TEST123",
        }
        for gate in hw_gate.GATE_ORDER:
            with self.subTest(gate=gate):
                policy = config["leaf_gates"][gate]
                plan = hw_gate.plan_for(
                    gate,
                    fake_tools,
                    "/dev/cu.usbserial-test",
                    identity,
                )
                self.assertEqual(policy["producer"], hw_gate.PRODUCER)
                self.assertEqual(
                    sorted(set(policy["required_inputs"])),
                    sorted(set(hw_gate.GATE_INPUTS[gate])),
                )
                self.assertEqual(
                    sorted(set(policy["required_outputs"])),
                    sorted(set(plan.outputs)),
                )
                commands = [
                    {"argv": argv, "cwd": ".", "exit_code": 0}
                    for argv in plan.commands
                ]
                evidence.validate_command_policy(
                    commands,
                    policy["command_policy"],
                )

    def test_synthesis_metrics_require_the_intended_hard_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "design.json"
            cells = {
                **{f"lut{index}": {"type": "SB_LUT4"} for index in range(8)},
                **{f"ram{index}": {"type": "SB_RAM40_4K"} for index in range(3)},
                "model": {"type": "SB_SPRAM256KA"},
                "scratch": {"type": "SB_SPRAM256KA"},
                "multiply": {"type": "SB_MAC16"},
            }
            path.write_text(
                json.dumps({"modules": {"top": {"cells": cells}}}),
                encoding="utf-8",
            )
            metrics = phase1a_gate.synthesis_metrics(path, "top", 3)
            self.assertEqual(metrics["ebr"], 3)
            self.assertEqual(metrics["spram"], 2)
            self.assertEqual(metrics["dsp"], 1)

            cells["unmapped"] = {"type": "$mem_v2"}
            path.write_text(
                json.dumps({"modules": {"top": {"cells": cells}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(phase1a_gate.GateError, "unmapped"):
                phase1a_gate.synthesis_metrics(path, "top", 3)

    def test_routed_metrics_enforce_fit_and_timing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            utilization = {
                name: {"used": used, "available": available}
                for name, used, available in (
                    ("ICESTORM_LC", 5256, 5280),
                    ("ICESTORM_RAM", 20, 30),
                    ("ICESTORM_SPRAM", 2, 4),
                    ("ICESTORM_DSP", 1, 8),
                    ("SB_IO", 6, 39),
                    ("SB_GB", 5, 8),
                )
            }
            report = {
                "utilization": utilization,
                "fmax": {"clk": {"achieved": 20.77, "constraint": 12.0}},
            }
            path.write_text(json.dumps(report), encoding="utf-8")
            metrics = phase1a_gate.routed_metrics(path, 5280)
            self.assertEqual(metrics["logic_cells_free"], 24)

            report["fmax"]["clk"]["achieved"] = 11.99
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(phase1a_gate.GateError, "timing"):
                phase1a_gate.routed_metrics(path, 5280)


if __name__ == "__main__":
    unittest.main()
