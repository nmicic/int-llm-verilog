#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Create deterministic non-computational Phase 1 model fixtures."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "model/uniform-f12.mgwi"
CORRUPT = ROOT / "tests/fixtures/uniform-f12-corrupt.mgwi"
MALFORMED = ROOT / "tests/fixtures/uniform-f12-malformed.mgwi"
SOURCE_SIZE = 29_944
SOURCE_SHA256 = "6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51"
CORRUPT_SHA256 = "2058ea8e2383bbf795306ebeb2bde80c903945b837269446d6adb0591bd9c6a4"
MALFORMED_SHA256 = "7e5f3073c42dac6a16f54ce2099a9ce7644d406e72a64f60b7710b02195a801e"
CORRUPT_OFFSET = 2_848
MALFORMED_OFFSET = 64


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(path: Path | None = None) -> bytes:
    source = SOURCE if path is None else path
    raw = source.read_bytes()
    if len(raw) != SOURCE_SIZE or digest(raw) != SOURCE_SHA256:
        raise ValueError("canonical MGWI source pin mismatch")
    return raw


def malformed_bytes(source: bytes | None = None) -> bytes:
    raw = bytearray(canonical_bytes() if source is None else source)
    # Config.hidden_dim begins at byte 64.  Change 32 to 31 while retaining
    # the exact file length and every payload byte.
    if raw[MALFORMED_OFFSET : MALFORMED_OFFSET + 4] != (32).to_bytes(
        4,
        "little",
        signed=True,
    ):
        raise ValueError("unexpected hidden_dim encoding")
    raw[MALFORMED_OFFSET : MALFORMED_OFFSET + 4] = (31).to_bytes(
        4,
        "little",
        signed=True,
    )
    return bytes(raw)


def corrupt_bytes(source: bytes | None = None) -> bytes:
    raw = bytearray(canonical_bytes() if source is None else source)
    # Payload byte 2848 is the low byte of signed-int16 F12 code 57 at
    # wte[26][0].  Bump that code to 58 without changing the MGWI layout.
    if raw[CORRUPT_OFFSET : CORRUPT_OFFSET + 2] != (57).to_bytes(
        2,
        "little",
        signed=True,
    ):
        raise ValueError("unexpected wte[26][0] encoding")
    raw[CORRUPT_OFFSET : CORRUPT_OFFSET + 2] = (58).to_bytes(
        2,
        "little",
        signed=True,
    )
    return bytes(raw)


def expected_fixtures() -> tuple[tuple[Path, bytes, str], ...]:
    source = canonical_bytes()
    fixtures = (
        (CORRUPT, corrupt_bytes(source), CORRUPT_SHA256),
        (MALFORMED, malformed_bytes(source), MALFORMED_SHA256),
    )
    for path, expected, expected_hash in fixtures:
        actual_hash = digest(expected)
        if len(expected) != SOURCE_SIZE or actual_hash != expected_hash:
            raise ValueError(
                f"generated fixture pin mismatch for {path}: {actual_hash}"
            )
    return fixtures


def materialize_fixture(path: Path, expected: bytes, check: bool) -> None:
    if check:
        try:
            actual = path.read_bytes()
        except OSError as error:
            raise ValueError(f"missing fixture {path}: {error}") from error
        if actual != expected:
            raise ValueError(f"fixture drift: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    for path, expected, _expected_hash in expected_fixtures():
        materialize_fixture(path, expected, arguments.check)
        print(f"sha256={digest(expected)}  {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
