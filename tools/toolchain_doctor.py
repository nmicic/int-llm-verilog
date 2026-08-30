#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Report machine-readable identities for synthesis and simulation tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


SCHEMA = "int-llm-verilog/toolchain/v1"
GROUPS = {
    "common": ("python3", "cc", "yosys", "verilator"),
    "ice40": ("nextpnr-ice40", "icepack", "iceprog"),
    "ecp5": ("nextpnr-ecp5", "ecppack"),
}
PROBES: dict[str, tuple[str, ...] | None] = {
    "python3": ("--version",),
    "cc": ("--version",),
    "yosys": ("--version",),
    "verilator": ("--version",),
    "nextpnr-ice40": ("--version",),
    "nextpnr-ecp5": ("--version",),
    # icepack has no version option; its help banner is not a version.
    "icepack": None,
    # iceprog has a help banner but reports no build/version identifier.
    "iceprog": None,
    "ecppack": ("--version",),
}
EMPTY_NEXTPNR_VERSION = re.compile(r"\(Version\s*\)")
SOURCE_NEXTPNR_ECP5 = re.compile(
    r"^nextpnr-ecp5-(?P<version>[0-9.]+)-prjtrellis-(?P<trellis>.+)$"
)
EXECUTABLE_ENV = {
    "nextpnr-ecp5": "NEXTPNR_ECP5",
    "ecppack": "ECPPACK",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_identity(path: Path) -> tuple[str | None, str | None]:
    """Recover stable package identity when the install layout exposes it."""
    parts = path.parts
    for part in parts:
        match = SOURCE_NEXTPNR_ECP5.fullmatch(part)
        if match is not None:
            package = (
                f"nextpnr-ecp5@{match.group('version')}+"
                f"prjtrellis-{match.group('trellis')}"
            )
            return "source-build", package
    try:
        index = parts.index("Cellar")
    except ValueError:
        return None, None
    if index + 2 >= len(parts):
        return None, None
    formula = parts[index + 1]
    version = parts[index + 2]
    if not formula or not version:
        return None, None
    return "homebrew", f"{formula}@{version}"


def probe_version(command: str, executable: str) -> dict[str, Any]:
    arguments = PROBES.get(command)
    if arguments is None:
        return {
            "version_status": "unsupported",
            "version": None,
            "version_argv": None,
            "probe_exit_code": None,
        }
    argv = [executable, *arguments]
    try:
        result = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return {
            "version_status": "timeout",
            "version": None,
            "version_argv": [command, *arguments],
            "probe_exit_code": None,
        }
    except OSError as exc:
        return {
            "version_status": "probe-error",
            "version": None,
            "version_argv": [command, *arguments],
            "probe_exit_code": None,
            "probe_error": str(exc),
        }

    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        status = "probe-failed"
    elif not output or (
        command.startswith("nextpnr-") and EMPTY_NEXTPNR_VERSION.search(output)
    ):
        status = "unreported"
    else:
        status = "reported"
    return {
        "version_status": status,
        "version": output or None,
        "version_argv": [command, *arguments],
        "probe_exit_code": result.returncode,
    }


def inspect_tool(command: str, group: str) -> dict[str, Any]:
    override = os.environ.get(EXECUTABLE_ENV.get(command, ""))
    located = shutil.which(override) if override else shutil.which(command)
    if located is None:
        return {
            "group": group,
            "available": False,
            "path": None,
            "binary_sha256": None,
            "provider": None,
            "package": None,
            "version_status": "missing",
            "version": None,
            "version_argv": None,
            "probe_exit_code": None,
        }

    resolved = Path(located).resolve()
    provider, package = package_identity(resolved)
    identity_error = None
    try:
        binary_hash = sha256(resolved)
    except OSError as exc:
        binary_hash = None
        identity_error = str(exc)
    identity = {
        "group": group,
        "available": True,
        "path": str(resolved),
        "binary_sha256": binary_hash,
        "provider": provider,
        "package": package,
        **probe_version(command, str(resolved)),
    }
    if identity_error is not None:
        identity["identity_error"] = identity_error
    return identity


def collect(require: str | None = None) -> dict[str, Any]:
    tools: dict[str, dict[str, Any]] = {}
    for group, commands in GROUPS.items():
        for command in commands:
            tools[command] = inspect_tool(command, group)

    required = list(GROUPS["common"])
    if require is not None:
        required.extend(GROUPS[require])
    missing = [command for command in required if not tools[command]["available"]]
    return {
        "schema": SCHEMA,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_implementation": platform.python_implementation(),
        },
        "groups": {name: list(commands) for name, commands in GROUPS.items()},
        "tools": tools,
        "requirement": {
            "profile": require,
            "required": required,
            "missing": missing,
            "result": "PASS" if not missing else "FAIL",
        },
    }


def atomic_write_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def print_human(report: dict[str, Any]) -> None:
    for group, commands in GROUPS.items():
        for command in commands:
            identity = report["tools"][command]
            if not identity["available"]:
                print(f"{group:6} {command:16} MISSING")
                continue
            version = identity["version"]
            if identity["version_status"] != "reported" or not version:
                version = f"present (version {identity['version_status']})"
            else:
                version = version.splitlines()[0]
            digest = identity["binary_sha256"]
            digest_text = digest[:12] if digest else "unavailable"
            print(f"{group:6} {command:16} {version} sha256={digest_text}")

    profile = report["requirement"]["profile"]
    if profile is not None:
        missing = report["requirement"]["missing"]
        if missing:
            print(f"TOOLCHAIN_{profile.upper()}=FAIL missing={','.join(missing)}")
        else:
            print(f"TOOLCHAIN_{profile.upper()}=PASS")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require", choices=("ice40", "ecp5"))
    parser.add_argument(
        "--json",
        action="store_true",
        dest="print_json",
        help="write only the machine-readable report to stdout",
    )
    parser.add_argument(
        "--write-json",
        type=Path,
        metavar="PATH",
        help="atomically write the machine-readable report",
    )
    args = parser.parse_args()

    report = collect(args.require)
    if args.write_json is not None:
        atomic_write_json(args.write_json, report)
    if args.print_json:
        json.dump(report, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print_human(report)
    return 0 if report["requirement"]["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
