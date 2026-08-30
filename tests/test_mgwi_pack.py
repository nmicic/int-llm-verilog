#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for strict MGWI format validation."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from tools import mgwi_pack


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "model/uniform-f12.mgwi"
CANONICAL_MGW = ROOT / "model/uniform-f12.mgw"


class MgwiFormatTests(unittest.TestCase):
    def assert_rejected(
        self,
        raw: bytes | bytearray,
        message: str,
        expected_magic: bytes = mgwi_pack.MGWI_MAGIC,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            malformed = Path(temporary) / "malformed.bin"
            malformed.write_bytes(raw)
            with self.assertRaisesRegex(mgwi_pack.FormatError, message):
                mgwi_pack.read_layout(malformed, expected_magic)

    def test_canonical_layout_is_accepted(self) -> None:
        layout = mgwi_pack.read_layout(CANONICAL, mgwi_pack.MGWI_MAGIC)
        self.assertEqual(layout.size, 29_944)
        self.assertEqual(layout.num_tensors, 11)

    def test_canonical_mgw_layout_is_accepted(self) -> None:
        layout = mgwi_pack.read_layout(CANONICAL_MGW, mgwi_pack.MGW_MAGIC)
        self.assertEqual(layout.size, 115_576)
        self.assertEqual(layout.num_tensors, 11)

    def test_header_rejections(self) -> None:
        cases = (
            ("magic", 0, "<4s", b"XXXX", "unexpected magic"),
            ("version", 4, "<I", 2, "unsupported version or byte order"),
            ("endian", 8, "<I", 0x04030201, "unsupported version or byte order"),
            ("count-zero", 12, "<I", 0, "invalid tensor count"),
            ("count-large", 12, "<I", 1_000_001, "invalid tensor count"),
            ("index-offset", 16, "<Q", 129, "non-canonical index offset"),
            ("data-offset", 24, "<Q", 1_186, "non-canonical data offset"),
        )
        for label, offset, encoding, value, message in cases:
            with self.subTest(case=label):
                raw = bytearray(CANONICAL.read_bytes())
                struct.pack_into(encoding, raw, offset, value)
                self.assert_rejected(raw, message)

        raw = bytearray(CANONICAL.read_bytes())
        raw[32] = 1
        self.assert_rejected(raw, "nonzero reserved header bytes")

    def test_truncated_header_config_and_index_are_rejected(self) -> None:
        cases = (
            ("header", 63, "truncated header"),
            ("config", 100, "truncated config"),
            ("index", 200, "truncated tensor index at 0"),
        )
        canonical = CANONICAL.read_bytes()
        for label, length, message in cases:
            with self.subTest(case=label):
                self.assert_rejected(canonical[:length], message)

    def test_invalid_names_are_rejected(self) -> None:
        canonical = CANONICAL.read_bytes()

        raw = bytearray(canonical)
        raw[128] = 0xFF
        self.assert_rejected(raw, "non-ASCII tensor name")

        raw = bytearray(canonical)
        raw[128:192] = bytes(64)
        self.assert_rejected(raw, "invalid tensor name padding")

        raw = bytearray(canonical)
        raw[128:192] = b"a" * 64
        self.assert_rejected(raw, "invalid tensor name padding")

        raw = bytearray(canonical)
        raw[132] = ord("x")
        self.assert_rejected(raw, "invalid tensor name padding")

        raw = bytearray(canonical)
        raw[224:288] = raw[128:192]
        self.assert_rejected(raw, "invalid/duplicate tensor")

    def test_invalid_shape_offset_and_tags_are_rejected(self) -> None:
        cases = (
            ("elements", 192, "<Q", 863, "invalid shape for wte"),
            ("ndims", 208, "<I", 3, "invalid shape for wte"),
            (
                "payload-offset",
                200,
                "<Q",
                1_186,
                "non-canonical payload offset for wte",
            ),
            ("tag-high", 220, "<I", 49, "invalid MGWI tag for wte"),
            (
                "tag-reserved",
                220,
                "<I",
                0xFFFFFFFE,
                "invalid MGWI tag for wte",
            ),
        )
        for label, offset, encoding, value, message in cases:
            with self.subTest(case=label):
                raw = bytearray(CANONICAL.read_bytes())
                struct.pack_into(encoding, raw, offset, value)
                self.assert_rejected(raw, message)

        raw = bytearray(CANONICAL_MGW.read_bytes())
        struct.pack_into("<I", raw, 220, 12)
        self.assert_rejected(
            raw,
            "nonzero MGW tag for wte",
            mgwi_pack.MGW_MAGIC,
        )

    def test_payload_truncation_and_trailing_bytes_are_rejected(self) -> None:
        canonical = CANONICAL.read_bytes()
        self.assert_rejected(canonical[:-1], "payload outside file for rng.state")
        self.assert_rejected(
            canonical + b"\0",
            "unexpected trailing or missing bytes",
        )


if __name__ == "__main__":
    unittest.main()
