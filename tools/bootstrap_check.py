#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Verify immutable artifacts and the canonical packed-F12 layout."""

from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "MANIFEST.sha256"
HEADER = struct.Struct("<4sIIIQQ32s")
CONFIG = struct.Struct("<16i")
INDEX = struct.Struct("<64sQQIIII")
RAW_INT64_TAG = 0xFFFFFFFF
HASH_LINE = re.compile(r"([0-9a-f]{64})  ([^\r\n]+)")

EXPECTED_SIZES = {
    "model/model-wide.mgw": 115_576,
    "model/uniform-f12.mgw": 115_576,
    "model/uniform-f12.mgwi": 29_944,
    "tests/fixtures/uniform-f12-corrupt.mgwi": 29_944,
    "tests/fixtures/uniform-f12-malformed.mgwi": 29_944,
    "expected_output.txt": 417,
    "reference/expected_corrupt_output.txt": 417,
    "reference/expected_malformed_output.txt": 13,
    "reference/expected_train_output.txt": 155_509,
}

EXPECTED_CONFIG = (32, 4, 4, 8, 1, 128, 27, 8, 0, 0, 0, 0, 0, 0, 0, 0)
EXPECTED_TENSORS = (
    ("wte", 864, 2, 27, 32, 12),
    ("wpe", 256, 2, 8, 32, 12),
    ("lm_head", 864, 2, 27, 32, 12),
    ("layers.0.attn_wq", 1024, 2, 32, 32, 12),
    ("layers.0.attn_wk", 1024, 2, 32, 32, 12),
    ("layers.0.attn_wv", 1024, 2, 32, 32, 12),
    ("layers.0.attn_wo", 1024, 2, 32, 32, 12),
    ("layers.0.mlp_fc1", 4096, 2, 128, 32, 12),
    ("layers.0.mlp_fc2", 4096, 2, 32, 128, 12),
    ("tokenizer.uchars", 26, 1, 26, 0, RAW_INT64_TAG),
    ("rng.state", 1, 1, 1, 0, RAW_INT64_TAG),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def canonical_relative_path(text: str) -> bool:
    if "\\" in text:
        return False
    path = PurePosixPath(text)
    return (
        bool(text)
        and not path.is_absolute()
        and "." not in path.parts
        and ".." not in path.parts
    )


def immutable_candidates(root: Path) -> set[str]:
    candidates: set[str] = set()
    expected = root / "expected_output.txt"
    if expected.is_file() or expected.is_symlink():
        candidates.add("expected_output.txt")

    model = root / "model"
    if model.is_dir():
        for pattern in ("*.mgw", "*.mgwi"):
            candidates.update(
                path.relative_to(root).as_posix()
                for path in model.glob(pattern)
                if path.is_file() or path.is_symlink()
            )

    reference = root / "reference"
    if reference.is_dir():
        for pattern in ("*.c", "*.h", "*.json", "*.txt"):
            candidates.update(
                path.relative_to(root).as_posix()
                for path in reference.glob(pattern)
                if path.is_file() or path.is_symlink()
            )

    fixtures = root / "tests" / "fixtures"
    if fixtures.is_dir():
        candidates.update(
            path.relative_to(root).as_posix()
            for path in fixtures.iterdir()
            if (path.is_file() or path.is_symlink()) and path.name != "README.md"
        )
    return candidates


def parse_manifest(path: Path, errors: list[str]) -> dict[str, str]:
    if not path.is_file() or path.is_symlink():
        errors.append(f"missing or non-regular {path.name}")
        return {}
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        errors.append(f"{path.name}: cannot read as ASCII: {exc}")
        return {}
    if text and not text.endswith("\n"):
        errors.append(f"{path.name}: missing final LF")

    entries: dict[str, str] = {}
    ordered_paths: list[str] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        match = HASH_LINE.fullmatch(line)
        if match is None:
            errors.append(f"{path.name}:{line_number}: malformed SHA-256 line")
            continue
        digest, relative = match.groups()
        if not canonical_relative_path(relative):
            errors.append(f"{path.name}:{line_number}: unsafe path {relative!r}")
            continue
        if relative in entries:
            errors.append(f"{path.name}:{line_number}: duplicate path {relative}")
            continue
        entries[relative] = digest
        ordered_paths.append(relative)
    if ordered_paths != sorted(ordered_paths):
        errors.append(f"{path.name}: paths are not in lexical order")
    if not entries:
        errors.append(f"{path.name}: no immutable artifacts listed")
    return entries


def verify_manifest(root: Path, errors: list[str]) -> dict[str, str]:
    entries = parse_manifest(root / MANIFEST_NAME, errors)
    listed = set(entries)
    eligible = immutable_candidates(root)
    for relative in sorted(eligible - listed):
        errors.append(f"{MANIFEST_NAME}: eligible artifact is not listed: {relative}")
    for relative in sorted(listed - eligible):
        errors.append(f"{MANIFEST_NAME}: listed artifact is missing or ineligible: {relative}")

    for relative, expected_hash in entries.items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            errors.append(f"missing or non-regular {relative}")
            continue
        expected_size = EXPECTED_SIZES.get(relative)
        if expected_size is not None and path.stat().st_size != expected_size:
            errors.append(
                f"{relative}: size {path.stat().st_size}, expected {expected_size}"
            )
        try:
            actual_hash = sha256(path)
        except OSError as exc:
            errors.append(f"{relative}: cannot hash: {exc}")
            continue
        if actual_hash != expected_hash:
            errors.append(
                f"{relative}: SHA-256 {actual_hash}, expected {expected_hash}"
            )
        else:
            print(f"sha256={actual_hash}  {relative}")
    return entries


def verify_mgwi(path: Path, errors: list[str], root: Path = ROOT) -> bool:
    label = display_path(path, root)
    start = len(errors)
    if path.is_symlink() or not path.is_file():
        errors.append(f"{label}: missing or non-regular file")
        return False
    try:
        raw = path.read_bytes()
    except OSError as exc:
        errors.append(f"{label}: cannot read: {exc}")
        return False
    if len(raw) < HEADER.size + CONFIG.size:
        errors.append(f"{label}: truncated before config")
        return False

    magic, version, endian, count, index_offset, data_offset, reserved = (
        HEADER.unpack_from(raw)
    )
    if (magic, version, endian, count) != (b"MGWI", 1, 0x01020304, 11):
        errors.append(f"{label}: non-canonical header")
    if index_offset != 128 or data_offset != 1184 or any(reserved):
        errors.append(f"{label}: non-canonical offsets/reserved")
    if CONFIG.unpack_from(raw, HEADER.size) != EXPECTED_CONFIG:
        errors.append(f"{label}: config mismatch")

    if index_offset + len(EXPECTED_TENSORS) * INDEX.size > len(raw):
        errors.append(f"{label}: tensor index extends beyond file")
        return False
    if data_offset > len(raw):
        errors.append(f"{label}: data offset extends beyond file")
        return False

    cursor = data_offset
    for tensor_index, expected in enumerate(EXPECTED_TENSORS):
        offset = index_offset + tensor_index * INDEX.size
        name_raw, elements, payload, ndims, shape0, shape1, tag = (
            INDEX.unpack_from(raw, offset)
        )
        try:
            name = name_raw.split(b"\0", 1)[0].decode("ascii")
        except UnicodeDecodeError:
            name = "<non-ASCII>"
        actual = (name, elements, ndims, shape0, shape1, tag)
        if actual != expected:
            errors.append(
                f"{label}: tensor {tensor_index} {actual!r}, expected {expected!r}"
            )
        if payload != cursor:
            errors.append(
                f"{label}: tensor {name} offset {payload}, expected {cursor}"
            )
        element_bytes = 8 if tag == RAW_INT64_TAG else 2
        cursor += elements * element_bytes
        if cursor > len(raw):
            errors.append(f"{label}: tensor {name} payload extends beyond file")
            return False
    if cursor != len(raw):
        errors.append(f"{label}: payload ends at {cursor}, file ends at {len(raw)}")
    return len(errors) == start


def verify_roundtrip(
    packed_path: Path,
    wide_path: Path,
    errors: list[str],
    root: Path = ROOT,
) -> bool:
    start = len(errors)
    packed_label = display_path(packed_path, root)
    wide_label = display_path(wide_path, root)
    for path, label in ((packed_path, packed_label), (wide_path, wide_label)):
        if path.is_symlink() or not path.is_file():
            errors.append(f"{label}: missing or non-regular round-trip input")
    if len(errors) != start:
        return False
    try:
        packed = packed_path.read_bytes()
        wide = wide_path.read_bytes()
    except OSError as exc:
        errors.append(f"packed-to-wide round-trip: cannot read input: {exc}")
        return False
    if len(packed) < HEADER.size + CONFIG.size:
        errors.append(f"{packed_label}: truncated round-trip input")
        return False
    if len(wide) < HEADER.size + CONFIG.size:
        errors.append(f"{wide_label}: truncated round-trip input")
        return False

    packed_header = HEADER.unpack_from(packed)
    wide_header = HEADER.unpack_from(wide)
    expected_packed_header = (b"MGWI", 1, 0x01020304, 11, 128, 1184)
    expected_wide_header = (b"MGW\0", 1, 0x01020304, 11, 128, 1184)
    if packed_header[:6] != expected_packed_header or any(packed_header[6]):
        errors.append(f"{packed_label}: non-canonical round-trip header")
        return False
    if wide_header[:6] != expected_wide_header or any(wide_header[6]):
        errors.append(f"{wide_label}: non-canonical round-trip header")
        return False
    if CONFIG.unpack_from(packed, HEADER.size) != EXPECTED_CONFIG:
        errors.append(f"{packed_label}: round-trip config mismatch")
        return False
    if CONFIG.unpack_from(wide, HEADER.size) != EXPECTED_CONFIG:
        errors.append(f"{wide_label}: round-trip config mismatch")
        return False
    index_end = 128 + len(EXPECTED_TENSORS) * INDEX.size
    if index_end > len(packed) or index_end > len(wide):
        errors.append("packed-to-wide round-trip: truncated tensor index")
        return False

    packed_cursor = packed_header[5]
    wide_cursor = wide_header[5]
    if packed_cursor > len(packed) or wide_cursor > len(wide):
        errors.append("packed-to-wide round-trip: data offset beyond file")
        return False
    for tensor_index, expected in enumerate(EXPECTED_TENSORS):
        index_offset = 128 + tensor_index * INDEX.size
        packed_entry = INDEX.unpack_from(packed, index_offset)
        wide_entry = INDEX.unpack_from(wide, index_offset)
        packed_name = packed_entry[0].split(b"\0", 1)[0]
        wide_name = wide_entry[0].split(b"\0", 1)[0]
        name = expected[0].encode("ascii")
        elements = expected[1]
        tag = expected[5]
        if packed_name != name or wide_name != name:
            errors.append(f"round-trip tensor {tensor_index}: name mismatch")
            return False
        if packed_entry[1] != elements or wide_entry[1] != elements:
            errors.append(f"round-trip tensor {expected[0]}: element mismatch")
            return False
        if packed_entry[2] != packed_cursor or wide_entry[2] != wide_cursor:
            errors.append(f"round-trip tensor {expected[0]}: offset mismatch")
            return False
        if (
            packed_entry[3:6] != wide_entry[3:6]
            or packed_entry[3:6] != expected[2:5]
            or packed_entry[6] != tag
            or wide_entry[6] != 0
        ):
            errors.append(f"round-trip tensor {expected[0]}: index mismatch")
            return False

        if tag == RAW_INT64_TAG:
            payload_size = elements * 8
            if packed_cursor + payload_size > len(packed):
                errors.append(f"round-trip tensor {expected[0]}: packed payload truncated")
                return False
            if wide_cursor + payload_size > len(wide):
                errors.append(f"round-trip tensor {expected[0]}: wide payload truncated")
                return False
            if (
                packed[packed_cursor : packed_cursor + payload_size]
                != wide[wide_cursor : wide_cursor + payload_size]
            ):
                errors.append(f"round-trip tensor {expected[0]}: raw payload mismatch")
                return False
            packed_cursor += payload_size
            wide_cursor += payload_size
            continue

        packed_size = elements * 2
        wide_size = elements * 8
        if packed_cursor + packed_size > len(packed):
            errors.append(f"round-trip tensor {expected[0]}: packed payload truncated")
            return False
        if wide_cursor + wide_size > len(wide):
            errors.append(f"round-trip tensor {expected[0]}: wide payload truncated")
            return False
        for element in range(elements):
            (code,) = struct.unpack_from("<h", packed, packed_cursor + element * 2)
            (wide_value,) = struct.unpack_from("<q", wide, wide_cursor + element * 8)
            if wide_value != code << (48 - tag):
                errors.append(
                    f"round-trip tensor {expected[0]} element {element}: value mismatch"
                )
                return False
        packed_cursor += packed_size
        wide_cursor += wide_size

    if packed_cursor != len(packed) or wide_cursor != len(wide):
        errors.append("packed-to-wide round-trip: trailing or missing bytes")
        return False
    print("mgwi_roundtrip=PASS")
    return len(errors) == start


def run(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    verify_manifest(root, errors)
    verify_mgwi(root / "model/uniform-f12.mgwi", errors, root)
    verify_mgwi(root / "tests/fixtures/uniform-f12-corrupt.mgwi", errors, root)
    verify_roundtrip(
        root / "model/uniform-f12.mgwi",
        root / "model/uniform-f12.mgw",
        errors,
        root,
    )
    return errors


def main() -> int:
    errors = run()
    if errors:
        for error in errors:
            print(f"BOOTSTRAP_ERROR: {error}")
        print("BOOTSTRAP_RESULT=FAIL")
        return 1
    print("manifest_coverage=PASS")
    print("mgwi_layout=PASS")
    print("BOOTSTRAP_RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
