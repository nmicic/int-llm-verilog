#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for safe, machine-readable tool identity probes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import toolchain_doctor


class ToolchainDoctorTests(unittest.TestCase):
    def test_homebrew_package_identity_comes_from_cellar_path(self) -> None:
        provider, package = toolchain_doctor.package_identity(
            Path("prefix/Cellar/yosys/0.68_1/bin/yosys")
        )
        self.assertEqual(provider, "homebrew")
        self.assertEqual(package, "yosys@0.68_1")

    def test_versioned_ecp5_source_build_has_stable_package_identity(self) -> None:
        provider, package = toolchain_doctor.package_identity(
            Path(
                "/Users/test/tools/nextpnr-ecp5-0.11.1-prjtrellis-1.4_9/"
                "bin/nextpnr-ecp5"
            )
        )
        self.assertEqual(provider, "source-build")
        self.assertEqual(package, "nextpnr-ecp5@0.11.1+prjtrellis-1.4_9")

    def test_ecp5_executable_override_is_honored(self) -> None:
        with mock.patch.dict(
            toolchain_doctor.os.environ,
            {"NEXTPNR_ECP5": sys.executable},
        ):
            identity = toolchain_doctor.inspect_tool("nextpnr-ecp5", "ecp5")
        self.assertTrue(identity["available"])
        self.assertEqual(Path(identity["path"]), Path(sys.executable).resolve())

    def test_icepack_does_not_mislabel_help_as_a_version(self) -> None:
        with mock.patch.object(
            toolchain_doctor.shutil,
            "which",
            return_value=sys.executable,
        ), mock.patch.object(toolchain_doctor.subprocess, "run") as run:
            identity = toolchain_doctor.inspect_tool("icepack", "ice40")
        run.assert_not_called()
        self.assertEqual(identity["version_status"], "unsupported")
        self.assertIsNone(identity["version"])
        self.assertIsNotNone(identity["binary_sha256"])
        self.assertIn("provider", identity)
        self.assertIn("package", identity)

    def test_blank_nextpnr_version_is_explicitly_unreported(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["nextpnr-ice40", "--version"],
            returncode=0,
            stdout='"nextpnr-ice40" -- Next Generation Place and Route (Version )\n',
            stderr="",
        )
        with mock.patch.object(
            toolchain_doctor.shutil,
            "which",
            return_value=sys.executable,
        ), mock.patch.object(
            toolchain_doctor.subprocess,
            "run",
            return_value=completed,
        ):
            identity = toolchain_doctor.inspect_tool("nextpnr-ice40", "ice40")
        self.assertEqual(identity["version_status"], "unreported")

    def test_json_report_is_written_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "doctor.json"
            report = {"schema": toolchain_doctor.SCHEMA, "tools": {}}
            toolchain_doctor.atomic_write_json(path, report)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
