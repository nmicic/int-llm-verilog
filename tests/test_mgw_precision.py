#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for canonical F12 endpoint verification."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from tools import mgw_precision


ROOT = Path(__file__).resolve().parents[1]


class PrecisionEndpointTests(unittest.TestCase):
    def test_rounding_endpoints_and_half_cases(self) -> None:
        quantum = 1 << (mgw_precision.FP_PRECISION - 12)
        maximum_on_grid = (mgw_precision.INT64_MAX // quantum) * quantum
        overflow_midpoint = maximum_on_grid + quantum // 2
        cases = (
            (mgw_precision.INT64_MAX, maximum_on_grid, True),
            (mgw_precision.INT64_MIN, mgw_precision.INT64_MIN, False),
            (maximum_on_grid, maximum_on_grid, False),
            (overflow_midpoint - 1, maximum_on_grid, False),
            (overflow_midpoint, maximum_on_grid, True),
            (1 << 35, 1 << 36, False),
            (-(1 << 35), -(1 << 36), False),
        )
        for source, expected, saturated in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    mgw_precision.round_q1648(source, 12),
                    (expected, saturated),
                )

    def test_every_supported_precision_returns_an_int64_grid_value(self) -> None:
        values = (
            mgw_precision.INT64_MIN,
            mgw_precision.INT64_MIN + 1,
            -(1 << 48) - 1,
            -1,
            0,
            1,
            (1 << 48) + 1,
            mgw_precision.INT64_MAX - 1,
            mgw_precision.INT64_MAX,
        )
        for fraction_bits in range(mgw_precision.FP_PRECISION + 1):
            quantum = 1 << (mgw_precision.FP_PRECISION - fraction_bits)
            for source in values:
                with self.subTest(
                    fraction_bits=fraction_bits,
                    source=source,
                ):
                    rounded, _ = mgw_precision.round_q1648(
                        source,
                        fraction_bits,
                    )
                    self.assertGreaterEqual(rounded, mgw_precision.INT64_MIN)
                    self.assertLessEqual(rounded, mgw_precision.INT64_MAX)
                    self.assertEqual(rounded % quantum, 0)

    def test_candidate_verifiers_accept_positive_saturation(self) -> None:
        original = ROOT / "model/model-wide.mgw"
        info = mgw_precision.parse_mgw(original)
        tensor = next(item for item in info.tensors if item.is_weight)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.mgw"
            candidate = directory / "candidate.mgw"
            planned = directory / "planned.mgw"

            raw = bytearray(original.read_bytes())
            struct.pack_into("<q", raw, tensor.data_offset, mgw_precision.INT64_MAX)
            source.write_bytes(raw)

            stats = mgw_precision.quantize_mgw(
                source,
                candidate,
                12,
                {tensor.name},
            )
            self.assertEqual(stats.saturations, 1)
            mgw_precision.verify_candidate(
                source,
                candidate,
                12,
                {tensor.name},
            )
            (actual,) = struct.unpack_from(
                "<q",
                candidate.read_bytes(),
                tensor.data_offset,
            )
            quantum = 1 << (mgw_precision.FP_PRECISION - 12)
            maximum_on_grid = (
                mgw_precision.INT64_MAX // quantum
            ) * quantum
            self.assertEqual(actual, maximum_on_grid)

            mgw_precision.quantize_mgw_plan(
                source,
                planned,
                48,
                {tensor.name: 12},
            )
            mgw_precision.verify_mgw_plan(
                source,
                planned,
                48,
                {tensor.name: 12},
            )

            invalid = bytearray(candidate.read_bytes())
            struct.pack_into(
                "<q",
                invalid,
                tensor.data_offset,
                maximum_on_grid + 1,
            )
            rejected = directory / "rejected.mgw"
            rejected.write_bytes(invalid)
            with self.assertRaises(mgw_precision.PrecisionError):
                mgw_precision.verify_candidate(
                    source,
                    rejected,
                    12,
                    {tensor.name},
                )


if __name__ == "__main__":
    unittest.main()
