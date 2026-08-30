#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for deterministic Phase 1 model fixtures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools import make_fixtures


class FixtureGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.canonical = make_fixtures.canonical_bytes()

    def test_corrupt_fixture_is_the_pinned_bos_embedding_change(self) -> None:
        corrupt = make_fixtures.corrupt_bytes(self.canonical)
        differences = [
            offset
            for offset, (before, after) in enumerate(
                zip(self.canonical, corrupt, strict=True)
            )
            if before != after
        ]
        self.assertEqual(len(corrupt), make_fixtures.SOURCE_SIZE)
        self.assertEqual(differences, [make_fixtures.CORRUPT_OFFSET])
        offset = make_fixtures.CORRUPT_OFFSET
        self.assertEqual(
            int.from_bytes(self.canonical[offset : offset + 2], "little", signed=True),
            57,
        )
        self.assertEqual(
            int.from_bytes(corrupt[offset : offset + 2], "little", signed=True),
            58,
        )
        self.assertEqual((offset - 1_184) // 2, 26 * 32)
        self.assertEqual(make_fixtures.digest(corrupt), make_fixtures.CORRUPT_SHA256)

    def test_malformed_fixture_is_the_pinned_hidden_dim_change(self) -> None:
        malformed = make_fixtures.malformed_bytes(self.canonical)
        differences = [
            offset
            for offset, (before, after) in enumerate(
                zip(self.canonical, malformed, strict=True)
            )
            if before != after
        ]
        self.assertEqual(len(malformed), make_fixtures.SOURCE_SIZE)
        self.assertEqual(differences, [make_fixtures.MALFORMED_OFFSET])
        offset = make_fixtures.MALFORMED_OFFSET
        self.assertEqual(
            int.from_bytes(self.canonical[offset : offset + 4], "little", signed=True),
            32,
        )
        self.assertEqual(
            int.from_bytes(malformed[offset : offset + 4], "little", signed=True),
            31,
        )
        self.assertEqual(
            make_fixtures.digest(malformed),
            make_fixtures.MALFORMED_SHA256,
        )

    def test_canonical_source_pin_rejects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mgwi"
            drifted = bytearray(self.canonical)
            drifted[-1] ^= 1
            source.write_bytes(drifted)
            with self.assertRaisesRegex(
                ValueError,
                "canonical MGWI source pin mismatch",
            ):
                make_fixtures.canonical_bytes(source)

    def test_check_mode_detects_drift_in_either_fixture(self) -> None:
        fixtures = (
            ("corrupt.mgwi", make_fixtures.corrupt_bytes(self.canonical)),
            ("malformed.mgwi", make_fixtures.malformed_bytes(self.canonical)),
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name, expected in fixtures:
                with self.subTest(fixture=name):
                    path = directory / name
                    make_fixtures.materialize_fixture(path, expected, False)
                    make_fixtures.materialize_fixture(path, expected, True)
                    drifted = bytearray(expected)
                    drifted[-1] ^= 1
                    path.write_bytes(drifted)
                    with self.assertRaisesRegex(ValueError, "fixture drift"):
                        make_fixtures.materialize_fixture(path, expected, True)


if __name__ == "__main__":
    unittest.main()
