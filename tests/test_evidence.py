#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for clean-commit evidence assertions."""

from __future__ import annotations

import json
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools import evidence


ROOT = Path(__file__).resolve().parents[1]


def run_git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Evidence Test",
            "-c",
            "user.email=evidence@example.invalid",
            *arguments,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def write_config(root: Path) -> None:
    config = {
        "schema": evidence.CONFIG_SCHEMA,
        "evidence_schema": evidence.EVIDENCE_SCHEMA,
        "evidence_directory": "build/evidence",
        "leaf_gates": {
            "lint": {
                "producer": "producer.py",
                "required_inputs": ["input.txt", "producer.py"],
                "required_outputs": ["build/evidence/lint.log"],
                "required_tools": [],
                "requires_toolchain_lock": False,
            },
            "pending": {
                "producer": None,
                "required_inputs": [],
                "required_outputs": [],
                "required_tools": [],
                "requires_toolchain_lock": False,
            }
        },
        "gate_sets": {"verify": ["lint"]},
    }
    (root / evidence.CONFIG_NAME).write_text(
        json.dumps(config) + "\n",
        encoding="utf-8",
    )


def initialize_repository(root: Path, commit: bool = True) -> None:
    run_git(root, "init", "-q")
    (root / ".gitignore").write_text("/build/\n", encoding="utf-8")
    (root / "input.txt").write_text("input\n", encoding="utf-8")
    (root / "producer.py").write_text("# tracked producer\n", encoding="utf-8")
    write_config(root)
    if commit:
        run_git(root, "add", ".")
        run_git(root, "commit", "-q", "-m", "fixture")


def write_valid_record(root: Path) -> Path:
    commit, tree = evidence.repository_state(root)
    output = root / "build" / "evidence" / "lint.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("lint pass\n", encoding="utf-8")
    record = {
        "schema": evidence.EVIDENCE_SCHEMA,
        "gate": "lint",
        "producer": "producer.py",
        "result": "PASS",
        "source_commit": commit,
        "source_tree": tree,
        "tree_clean": {"before": True, "after": True},
        "started_utc": "2026-08-26T10:00:00.000Z",
        "finished_utc": "2026-08-26T10:00:01.000Z",
        "wall_time_seconds": 1.0,
        "toolchain_lock": None,
        "tool_versions": {},
        "commands": [{"argv": ["true"], "cwd": ".", "exit_code": 0}],
        "inputs_sha256": {
            "input.txt": evidence.sha256(root / "input.txt"),
            "producer.py": evidence.sha256(root / "producer.py"),
        },
        "outputs_sha256": {
            "build/evidence/lint.log": evidence.sha256(output)
        },
        "metrics": {},
    }
    path = root / "build" / "evidence" / "lint.json"
    evidence.atomic_write_record(path, record)
    return path


class EvidenceTests(unittest.TestCase):
    def test_tracked_ice40_lock_has_portable_static_shape(self) -> None:
        lock_path = ROOT / "toolchain/ice40-homebrew-arm64.lock.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["schema"], evidence.TOOLCHAIN_LOCK_SCHEMA)
        self.assertIsInstance(lock["profile"], str)
        self.assertTrue(lock["profile"])
        self.assertEqual(
            lock["platform"],
            {"system": "Darwin", "machine": "arm64"},
        )
        self.assertEqual(
            set(lock["tools"]),
            {
                "python3",
                "yosys",
                "verilator",
                "nextpnr-ice40",
                "icepack",
                "iceprog",
            },
        )
        for name, identity in lock["tools"].items():
            with self.subTest(tool=name):
                self.assertRegex(identity["binary_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(identity["provider"], "homebrew")
                self.assertIsInstance(identity["package"], str)
                self.assertTrue(identity["package"])
                self.assertIn(
                    identity["version_status"],
                    {"reported", "unreported", "unsupported"},
                )
                self.assertTrue(
                    identity["version"] is None
                    or isinstance(identity["version"], str)
                )

    def test_release_configuration_has_resolved_phase_one_gates(self) -> None:
        config = evidence.load_config(ROOT)
        leaves = config["leaf_gates"]
        phase_one = config["gate_sets"]["verify-ice40"]
        hardware = config["gate_sets"]["verify-hw-ice40"]
        self.assertNotIn("sim-matvec", leaves)
        self.assertIn("fit-probe-ice40", phase_one)
        self.assertIn("sim-trace", phase_one)
        self.assertIn("hw-positive-ice40", hardware)
        self.assertIn("hw-negative-ice40", hardware)
        self.assertIn("hw-malformed-ice40", hardware)

    def test_nextpnr_command_policy_accepts_only_release_invocation(self) -> None:
        config = evidence.load_config(ROOT)
        fit_policy = config["leaf_gates"]["fit-probe-ice40"]["command_policy"]
        pnr_policy = config["leaf_gates"]["pnr-ice40"]["command_policy"]
        self.assertEqual(fit_policy, pnr_policy)
        argv = [
            "nextpnr-ice40",
            "--up5k",
            "--package",
            "sg48",
            "--seed",
            "1",
            "--freq",
            "12",
            "--pcf",
            "constraints/icebreaker-v1.1a.pcf",
        ]
        command = [{"argv": argv, "cwd": ".", "exit_code": 0}]
        evidence.validate_command_policy(command, pnr_policy)

        for forbidden in ("--timing-allow-fail", "--ignore-loops"):
            with self.subTest(forbidden=forbidden):
                rejected = [{"argv": [*argv, forbidden], "cwd": ".", "exit_code": 0}]
                with self.assertRaisesRegex(evidence.EvidenceError, "forbidden"):
                    evidence.validate_command_policy(rejected, pnr_policy)

        missing_seed_argv = argv[:]
        seed_index = missing_seed_argv.index("--seed")
        del missing_seed_argv[seed_index : seed_index + 2]
        missing_seed = [
            {"argv": missing_seed_argv, "cwd": ".", "exit_code": 0}
        ]
        with self.assertRaisesRegex(evidence.EvidenceError, "--seed"):
            evidence.validate_command_policy(missing_seed, pnr_policy)

    def test_no_head_is_never_release_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            initialize_repository(root, commit=False)
            with self.assertRaisesRegex(evidence.EvidenceError, "no commit"):
                evidence.assert_gate(root, "lint")

    def test_valid_record_is_accepted_and_output_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            initialize_repository(root)
            record = write_valid_record(root)
            self.assertEqual(evidence.assert_gate(root, "verify"), [record])
            (root / "build" / "evidence" / "lint.log").write_text(
                "tampered\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(evidence.EvidenceError, "SHA-256"):
                evidence.assert_gate(root, "verify")

    def test_empty_outputs_cannot_satisfy_a_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            initialize_repository(root)
            record = write_valid_record(root)
            data = json.loads(record.read_text(encoding="utf-8"))
            data["outputs_sha256"] = {}
            evidence.atomic_write_record(record, data)
            with self.assertRaisesRegex(evidence.EvidenceError, "nonempty"):
                evidence.assert_gate(root, "lint")

    def test_required_tool_must_appear_in_recorded_commands(self) -> None:
        identity = evidence.toolchain_doctor.inspect_tool("python3", "common")
        tools = {"python3": identity}
        command = {
            "argv": [identity["path"], "--version"],
            "cwd": ".",
            "exit_code": 0,
        }
        evidence.validate_tool_invocations(ROOT, [command], tools, ["python3"])
        with self.assertRaisesRegex(evidence.EvidenceError, "not invoked"):
            evidence.validate_tool_invocations(
                ROOT,
                [{"argv": ["true"], "cwd": ".", "exit_code": 0}],
                tools,
                ["python3"],
            )

    def test_dirty_tree_rejects_otherwise_valid_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            initialize_repository(root)
            write_valid_record(root)
            (root / "untracked.txt").write_text("dirty\n", encoding="utf-8")
            with self.assertRaisesRegex(evidence.EvidenceError, "not clean"):
                evidence.assert_gate(root, "lint")

    def test_null_producer_keeps_unimplemented_gate_red(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            initialize_repository(root)
            with self.assertRaisesRegex(evidence.EvidenceError, "no implemented"):
                evidence.assert_gate(root, "pending")

    def test_bootstrap_producer_runs_checks_and_records_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_git(root, "init", "-q")
            (root / ".gitignore").write_text("/build/\n", encoding="utf-8")
            expected = root / "expected_output.txt"
            expected.write_text("expected\n", encoding="utf-8")
            digest = hashlib.sha256(expected.read_bytes()).hexdigest()
            (root / "MANIFEST.sha256").write_text(
                f"{digest}  expected_output.txt\n",
                encoding="ascii",
            )
            config = {
                "schema": evidence.CONFIG_SCHEMA,
                "evidence_schema": evidence.EVIDENCE_SCHEMA,
                "evidence_directory": "build/evidence",
                "leaf_gates": {
                    "bootstrap": {
                        "producer": "tools/evidence.py",
                        "required_inputs": ["tools/evidence.py"],
                        "required_outputs": ["build/evidence/bootstrap.log"],
                        "required_tools": ["python3"],
                        "requires_toolchain_lock": False,
                    }
                },
                "gate_sets": {"verify": ["bootstrap"]},
            }
            (root / evidence.CONFIG_NAME).write_text(
                json.dumps(config) + "\n",
                encoding="utf-8",
            )
            tools = root / "tools"
            tests = root / "tests"
            tools.mkdir()
            tests.mkdir()
            (tools / "bootstrap_check.py").write_text(
                "raise SystemExit(0)\n",
                encoding="utf-8",
            )
            (tools / "make_fixtures.py").write_text(
                "raise SystemExit(0)\n",
                encoding="utf-8",
            )
            (tools / "evidence.py").write_text(
                "# tracked bootstrap producer\n",
                encoding="utf-8",
            )
            (tests / "test_smoke.py").write_text(
                "import unittest\n\n"
                "class Smoke(unittest.TestCase):\n"
                "    def test_pass(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            run_git(root, "add", ".")
            run_git(root, "commit", "-q", "-m", "bootstrap fixture")

            record = evidence.record_bootstrap(root)
            self.assertEqual(record, root / "build/evidence/bootstrap.json")
            self.assertEqual(evidence.assert_gate(root, "verify"), [record])
            data = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(data["result"], "PASS")
            self.assertEqual(len(data["commands"]), 3)

    def test_toolchain_lock_schema_platform_and_package_are_checked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_git(root, "init", "-q")
            identity = {
                "binary_sha256": "a" * 64,
                "version_status": "reported",
                "version": "tool 1",
                "provider": "homebrew",
                "package": "tool@1",
            }
            lock = {
                "schema": evidence.TOOLCHAIN_LOCK_SCHEMA,
                "profile": "test-profile",
                "platform": {
                    "system": evidence.platform.system(),
                    "machine": evidence.platform.machine(),
                },
                "tools": {"tool": identity},
            }
            lock_path = root / "toolchain.lock.json"
            lock_path.write_text(json.dumps(lock) + "\n", encoding="utf-8")
            run_git(root, "add", "toolchain.lock.json")
            run_git(root, "commit", "-q", "-m", "toolchain lock")
            lock_record = {
                "path": "toolchain.lock.json",
                "sha256": evidence.sha256(lock_path),
            }
            evidence.validate_toolchain_lock(
                root,
                lock_record,
                {"tool": identity},
                required=True,
            )

            lock["schema"] = "wrong"
            lock_path.write_text(json.dumps(lock) + "\n", encoding="utf-8")
            lock_record["sha256"] = evidence.sha256(lock_path)
            with self.assertRaisesRegex(evidence.EvidenceError, "schema"):
                evidence.validate_toolchain_lock(
                    root,
                    lock_record,
                    {"tool": identity},
                    required=True,
                )


if __name__ == "__main__":
    unittest.main()
