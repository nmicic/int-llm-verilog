#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Structural coverage checks for the Phase 2B training-math vectors."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MASK64 = (1 << 64) - 1
FP_ONE = 1 << 48
LEGACY_PREFIX_SHA256 = (
    "3c8cdb1260fc53d4a0e48d83f97fdce5ae2305146441bf7a1a43c37af2ff7883"
)


class TrainingMathVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        generator = Path(temporary.name) / "gen_training_math"
        subprocess.run(
            [
                "cc",
                "-O2",
                "-std=c11",
                "-fwrapv",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(generator),
                "tests/oracle/gen_training_math.c",
            ],
            cwd=ROOT,
            check=True,
        )
        generated = subprocess.run(
            [str(generator)], cwd=ROOT, check=True, capture_output=True
        ).stdout
        cls.lines = generated.splitlines(keepends=True)
        cls.rows: list[tuple[str, int, int, int]] = []
        for raw_line in cls.lines:
            fields = raw_line.decode("ascii").rstrip("\n").split("\t")
            if len(fields) != 4:
                raise AssertionError(f"malformed generated row: {raw_line!r}")
            operation, a, b, expected = fields
            cls.rows.append(
                (operation, int(a, 16), int(b, 16), int(expected, 16))
            )

    def test_legacy_vectors_are_an_unchanged_prefix(self) -> None:
        self.assertGreater(len(self.lines), 200)
        digest = hashlib.sha256(b"".join(self.lines[:200])).hexdigest()
        self.assertEqual(digest, LEGACY_PREFIX_SHA256)

    def test_every_row_has_fixed_width_hex_fields(self) -> None:
        for raw_line in self.lines:
            fields = raw_line.decode("ascii").rstrip("\n").split("\t")
            self.assertEqual(len(fields), 4)
            for field in fields[1:]:
                self.assertEqual(len(field), 16)
                int(field, 16)

    def test_direct_operations_and_priority_depth_are_present(self) -> None:
        counts = Counter(operation for operation, _, _, _ in self.rows)
        direct_operations = {
            "abs",
            "from_int",
            "bit_width64",
            "bit_width128",
            "exp",
            "log",
            "exp_dyadic",
            "atan_taylor",
            "atan_pow2",
        }
        self.assertTrue(direct_operations.issubset(counts))
        for operation in ("quant_g", "quant_m", "quant_v"):
            self.assertGreaterEqual(counts[operation], 49)
        self.assertEqual(counts["div"], 14)

    def test_quantizers_cover_underflow_and_both_saturation_edges(self) -> None:
        inputs: dict[str, set[int]] = defaultdict(set)
        for operation, a, _, _ in self.rows:
            inputs[operation].add(a)

        specifications = {
            "quant_p": (12, 16),
            "quant_g": (2, 8),
            "quant_m": (24, 32),
            "quant_v": (30, 32),
        }
        for operation, (fraction_bits, container_bits) in specifications.items():
            dropped = 48 - fraction_bits
            quantum = 1 << dropped
            half = quantum >> 1
            maximum = ((1 << (container_bits - 1)) - 1) * quantum
            minimum = -(1 << (container_bits - 1)) * quantum
            positive_saturation = maximum + half
            negative_saturation = minimum - half
            required = {
                0,
                1,
                -1,
                half - 1,
                half,
                half + 1,
                -(half - 1),
                -half,
                -(half + 1),
                maximum - 1,
                maximum,
                maximum + 1,
                minimum - 1,
                minimum,
                minimum + 1,
                positive_saturation - 1,
                positive_saturation,
                positive_saturation + 1,
                negative_saturation - 1,
                negative_saturation,
                negative_saturation + 1,
                (1 << 63) - 1,
                -(1 << 63),
            }
            self.assertTrue(
                {value & MASK64 for value in required}.issubset(inputs[operation]),
                operation,
            )

    def test_clamp_and_root_neighborhoods_are_present(self) -> None:
        inputs: dict[str, set[int]] = defaultdict(set)
        for operation, a, _, _ in self.rows:
            inputs[operation].add(a)

        ten = 10 * FP_ONE
        safe_exp = {
            -ten - 1,
            -ten,
            -ten + 1,
            ten - 1,
            ten,
            ten + 1,
            -(1 << 63),
            (1 << 63) - 1,
        }
        self.assertTrue(
            {value & MASK64 for value in safe_exp}.issubset(inputs["safe_exp"])
        )

        safe_log = {-(1 << 63), -1, 0, 1, 2, 3, 4, 5, (1 << 63) - 1}
        self.assertTrue(
            {value & MASK64 for value in safe_log}.issubset(inputs["safe_log"])
        )

        roots = {
            -(1 << 63),
            -1,
            0,
            1,
            2,
            3,
            4,
            (1 << 18) - 1,
            1 << 18,
            (1 << 18) + 1,
            FP_ONE // 16,
            FP_ONE // 4,
            FP_ONE,
            4 * FP_ONE,
            9 * FP_ONE,
            16 * FP_ONE,
            32761 * FP_ONE,
            (1 << 63) - 1,
        }
        encoded_roots = {value & MASK64 for value in roots}
        for operation in ("sqrt_fast", "sqrt", "inv_sqrt"):
            self.assertTrue(encoded_roots.issubset(inputs[operation]), operation)


if __name__ == "__main__":
    unittest.main()
