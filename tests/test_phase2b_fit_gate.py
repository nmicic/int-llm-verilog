#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fast policy and metric checks for the Phase 2B-fit producer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools import evidence, phase2b_fit_gate


ROOT = Path(__file__).resolve().parents[1]


class Phase2BFitGateTests(unittest.TestCase):
    def test_fit_assertion_targets_expose_the_pinned_ecp5_path(self) -> None:
        makefile = ROOT.joinpath("Makefile").read_text(encoding="utf-8")
        aggregate = makefile.split(
            "verify-train-fit-ecp5 verify-train-ecp5: gate-bootstrap", 1
        )[1].split("train-num-ecp5:", 1)[0]
        leaves = makefile.split(
            "train-fit-lint-ecp5 train-fit-sim-ecp5 train-fit-synth-ecp5 \\\n"
            "train-fit-pnr-ecp5:",
            1,
        )[1].split("verify-train:", 1)[0]
        for recipe in (aggregate, leaves):
            self.assertIn('PATH="$(ECP5_PATH)"', recipe)
            self.assertIn('NEXTPNR_ECP5="$(NEXTPNR_ECP5)"', recipe)

    def test_release_policy_matches_every_fit_plan(self) -> None:
        config = evidence.load_config(ROOT)
        fake_tools = {
            name: {"path": f"/tools/{name}"}
            for name in ("cc", "python3", "verilator", "yosys", "nextpnr-ecp5")
        }
        for gate in phase2b_fit_gate.GATE_ORDER:
            with self.subTest(gate=gate):
                policy = config["leaf_gates"][gate]
                plan = phase2b_fit_gate.plan_for(gate, fake_tools)
                self.assertEqual(policy["producer"], phase2b_fit_gate.PRODUCER)
                self.assertEqual(
                    sorted(set(policy["required_inputs"])),
                    phase2b_fit_gate.unique(phase2b_fit_gate.GATE_INPUTS[gate]),
                )
                self.assertEqual(
                    sorted(set(policy["required_outputs"])),
                    phase2b_fit_gate.unique(plan.outputs),
                )

    def test_simulation_plan_captures_the_complete_dependency_set(self) -> None:
        tools = {
            "cc": {"path": "/tools/cc"},
            "python3": {"path": "/tools/python3"},
            "verilator": {"path": "/tools/verilator"},
        }
        plan = phase2b_fit_gate.plan_for("train-fit-sim-ecp5", tools)
        builds = [command for command in plan.commands if "--Mdir" in command]
        self.assertEqual(len(builds), 1)
        build = builds[0]
        self.assertIn("rtl/training/training_fit_memory.sv", build)
        self.assertIn("rtl/common/integer_primitives.sv", build)
        self.assertIn("rtl/common/fnv1a_byte.sv", build)
        self.assertIn("rtl/common/wide_alu_serial.sv", build)
        self.assertIn("rtl/common/fixed_math_engine.sv", build)
        self.assertIn("sim/training_fit_tb.cpp", build)
        self.assertIn("OPT_FAST=-O3", build)
        self.assertTrue(
            any("--check-stop-after-guard" in command for command in plan.commands)
        )
        self.assertEqual(
            sum("Vtraining_fit_core" in command[0] for command in plan.commands),
            5,
        )

    def test_cycle_parser_uses_total_cycles_not_wrapped_core_cycles(self) -> None:
        lines = [
            "TRAINING_FIT=PASS mode=deterministic stop_after=1 events=7 "
            "cycles=1712930298 core_cycles=1712930294",
            "TRAINING_FIT=PASS mode=randomized stop_after=1 events=7 "
            "cycles=1713225311 core_cycles=1713225307",
            "TRAINING_FIT=PASS mode=deterministic stop_after=32 events=100 "
            "cycles=11545964464 core_cycles=2956029868",
            "TRAINING_FIT=PASS mode=randomized stop_after=32 events=100 "
            "cycles=11546259605 core_cycles=2956325009",
        ]
        self.assertEqual(
            phase2b_fit_gate.parse_cycles(lines),
            {
                "stop1_deterministic": 1_712_930_298,
                "stop1_randomized": 1_713_225_311,
                "stop32_deterministic": 11_545_964_464,
                "stop32_randomized": 11_546_259_605,
            },
        )

    def test_route_plan_is_strict_and_iteration_bounded(self) -> None:
        tools = {
            "yosys": {"path": "/tools/yosys"},
            "nextpnr-ecp5": {"path": "/tools/nextpnr-ecp5"},
        }
        plan = phase2b_fit_gate.plan_for("train-fit-pnr-ecp5", tools)
        route = next(
            command
            for command in plan.commands
            if Path(command[0]).name == "nextpnr-ecp5"
        )
        for option, expected in (
            ("--package", "CABGA381"),
            ("--speed", "6"),
            ("--seed", "1"),
            ("--freq", "25"),
            ("--router", "router1"),
            ("--lpf", phase2b_fit_gate.LPF),
        ):
            self.assertEqual(route[route.index(option) + 1], expected)
        self.assertIn("--85k", route)
        self.assertNotIn("--timing-allow-fail", route)
        self.assertNotIn("--ignore-loops", route)
        self.assertEqual(phase2b_fit_gate.ROUTER_ITERATION_BUDGET, 600_000)

    def test_development_cleanup_cannot_touch_release_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            release_record = root / "release" / "train-fit-sim-ecp5.json"
            release_record.parent.mkdir(parents=True)
            original = b'{"result":"PASS"}\n'
            release_record.write_bytes(original)
            development_log = root / "development" / "evidence" / "gate.log"
            development_artifacts = root / "development" / "phase2b-fit"
            development_artifacts.joinpath("train-fit-sim-ecp5").mkdir(
                parents=True
            )
            phase2b_fit_gate.prepare_gate_outputs(
                "train-fit-sim-ecp5",
                None,
                development_log,
                development_artifacts,
            )
            self.assertEqual(release_record.read_bytes(), original)

    @staticmethod
    def _dp16kd() -> dict[str, object]:
        parameters = {f"INITVAL_{index:02X}": "0" for index in range(64)}
        return {"type": "DP16KD", "parameters": parameters}

    def test_synthesis_metrics_enforce_the_measured_memory_map(self) -> None:
        cells: dict[str, dict[str, object]] = {}
        for index in range(80):
            cells[f"core.state_store.storage.{index}"] = self._dp16kd()
        for index in range(24):
            cells[f"core.scratch_store.lane{index}"] = self._dp16kd()
        for index in range(16):
            cells[
                f"core.dataset.length_tokenizer_store.storage.{index}"
            ] = self._dp16kd()
        for index in range(32):
            cells[f"core.dataset.order_store.storage.{index}"] = self._dp16kd()
        for index in range(5):
            cells[f"core.math_lane.shared.{index}"] = self._dp16kd()
        for index in range(5):
            cells[f"dsp.{index}"] = {"type": "MULT18X18D"}
        cells["logic"] = {"type": "LUT4"}
        cells["carry"] = {"type": "CCU2C"}
        cells["register"] = {"type": "TRELLIS_FF"}
        document = {"modules": {phase2b_fit_gate.TARGET_TOP: {"cells": cells}}}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "design.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            metrics = phase2b_fit_gate.synthesis_metrics(path)
        self.assertEqual(metrics["dp16kd"], 157)
        self.assertEqual(metrics["mult18x18d"], 5)
        self.assertEqual(metrics["ebr_regions"]["state"], 80)
        self.assertEqual(metrics["ebr_regions"]["scratch"], 24)
        self.assertEqual(metrics["ebr_regions"]["dataset"], 48)
        self.assertEqual(metrics["ebr_regions"]["shared_arithmetic_observer"], 5)
        self.assertEqual(metrics["logical_grand_total_bytes"], 302_476)

    def test_routed_metrics_require_timing_and_budget(self) -> None:
        utilization = {
            "TRELLIS_COMB": {"used": 26179, "available": 83640},
            "TRELLIS_FF": {"used": 12205, "available": 83640},
            "DP16KD": {"used": 157, "available": 208},
            "MULT18X18D": {"used": 5, "available": 156},
            "TRELLIS_IO": {"used": 6, "available": 365},
        }
        report = {
            "utilization": utilization,
            "fmax": {"clk": {"achieved": 43.24, "constraint": 25.0}},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = root / "report.json"
            log_path = root / "nextpnr.log"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            log_path.write_text(
                "Info:     463025 | 1 2 | 3 4 | 0 | 0.1 1.0|\n"
                "Info: Routing complete.\n",
                encoding="utf-8",
            )
            metrics = phase2b_fit_gate.routed_metrics(report_path, log_path)
            self.assertEqual(metrics["router_iterations"], 463025)
            self.assertEqual(metrics["placed_lut4"], 26179)
            report["fmax"]["clk"]["achieved"] = 24.99
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(phase2b_fit_gate.GateError, "timing"):
                phase2b_fit_gate.routed_metrics(report_path, log_path)

    def test_router_progress_parser_ignores_non_route_iterations(self) -> None:
        self.assertEqual(
            phase2b_fit_gate.router_progress(
                "Info:     463025 | 1 2 | 3 4 | 0 | 0.1 1.0|"
            ),
            (463025, 0),
        )
        self.assertIsNone(
            phase2b_fit_gate.router_progress(
                "Info: at iteration #25, type ALL: wirelen solved = 10"
            )
        )


if __name__ == "__main__":
    unittest.main()
