#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for fail-closed bootstrap validation."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools import bootstrap_check


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "model/uniform-f12.mgwi"
WIDE = ROOT / "model/uniform-f12.mgw"


class BootstrapCheckTests(unittest.TestCase):
    def test_repository_manifest_has_complete_coverage(self) -> None:
        errors: list[str] = []
        with redirect_stdout(io.StringIO()):
            entries = bootstrap_check.verify_manifest(ROOT, errors)
        self.assertEqual(errors, [])
        self.assertIn("reference/expected_malformed_output.txt", entries)
        self.assertIn("reference/phase2b_config_c_oracle.json", entries)
        self.assertNotIn("tools/mgwi_pack.py", entries)

    def test_manifest_rejects_unlisted_eligible_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = root / "expected_output.txt"
            expected.write_bytes(b"expected\n")
            digest = hashlib.sha256(expected.read_bytes()).hexdigest()
            (root / "MANIFEST.sha256").write_text(
                f"{digest}  expected_output.txt\n",
                encoding="ascii",
            )
            reference = root / "reference"
            reference.mkdir()
            (reference / "new-oracle.txt").write_text("oracle\n", encoding="ascii")
            errors: list[str] = []
            with redirect_stdout(io.StringIO()):
                bootstrap_check.verify_manifest(root, errors)
            self.assertTrue(
                any("eligible artifact is not listed" in error for error in errors),
                errors,
            )

    def test_missing_mgwi_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            errors: list[str] = []
            self.assertFalse(
                bootstrap_check.verify_mgwi(root / "missing.mgwi", errors, root)
            )
            self.assertTrue(any("missing" in error for error in errors), errors)

    def test_bad_magic_cannot_skip_layout_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            malformed = root / "bad-magic.mgwi"
            raw = bytearray(CANONICAL.read_bytes())
            raw[:4] = b"XXXX"
            malformed.write_bytes(raw)
            errors: list[str] = []
            self.assertFalse(bootstrap_check.verify_mgwi(malformed, errors, root))
            self.assertTrue(any("non-canonical header" in error for error in errors))

    def test_truncated_roundtrip_cannot_be_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packed = root / "truncated.mgwi"
            wide = root / "wide.mgw"
            packed.write_bytes(CANONICAL.read_bytes()[:100])
            wide.write_bytes(WIDE.read_bytes())
            errors: list[str] = []
            self.assertFalse(
                bootstrap_check.verify_roundtrip(packed, wide, errors, root)
            )
            self.assertTrue(any("truncated" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
