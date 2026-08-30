#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Assert clean-commit evidence for one release gate or gate set."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from tools import evidence
except ModuleNotFoundError:  # Direct execution as tools/phase_gate.py.
    import evidence  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        print("usage: phase_gate.py GATE", file=sys.stderr)
        return 2
    requested = arguments[0]
    try:
        paths = evidence.assert_gate(root, requested)
    except evidence.EvidenceError as exc:
        print(f"{requested}: EVIDENCE_FAIL — {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"{path.stem}: EVIDENCE=PASS")
    print(f"{requested}: GATE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
