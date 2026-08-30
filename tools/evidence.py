#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Produce and validate release evidence bound to a clean Git commit."""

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
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from tools import bootstrap_check, toolchain_doctor
except ModuleNotFoundError:  # Direct execution as tools/evidence.py.
    import bootstrap_check  # type: ignore[no-redef]
    import toolchain_doctor  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAME = "release-gates.json"
EVIDENCE_SCHEMA = "int-llm-verilog/evidence/v1"
CONFIG_SCHEMA = "int-llm-verilog/release-gates/v1"
TOOLCHAIN_LOCK_SCHEMA = "int-llm-verilog/toolchain-lock/v1"
HEX_HASH = re.compile(r"[0-9a-f]{64}")
GIT_OBJECT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
RECORD_KEYS = {
    "schema",
    "gate",
    "producer",
    "result",
    "source_commit",
    "source_tree",
    "tree_clean",
    "started_utc",
    "finished_utc",
    "wall_time_seconds",
    "toolchain_lock",
    "tool_versions",
    "commands",
    "inputs_sha256",
    "outputs_sha256",
    "metrics",
}


class EvidenceError(RuntimeError):
    """Evidence is absent, stale, malformed, or not reproducible."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise EvidenceError(f"missing or non-regular JSON file: {path}")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise EvidenceError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvidenceError(f"{path}: top-level JSON value must be an object")
    return value


def relative_path(text: str) -> PurePosixPath:
    if not isinstance(text, str) or not text or "\\" in text:
        raise EvidenceError(f"unsafe evidence path {text!r}")
    path = PurePosixPath(text)
    if path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise EvidenceError(f"unsafe evidence path {text!r}")
    return path


def repository_file(root: Path, relative: str) -> Path:
    parts = relative_path(relative).parts
    path = root.joinpath(*parts)
    if path.is_symlink() or not path.is_file():
        raise EvidenceError(f"missing or non-regular evidence file: {relative}")
    return path


def git(root: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvidenceError(f"cannot run git {' '.join(arguments)}: {exc}") from exc
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        raise EvidenceError(message or f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def repository_state(root: Path, require_clean: bool = True) -> tuple[str, str]:
    try:
        commit = git(root, "rev-parse", "--verify", "HEAD")
    except EvidenceError as exc:
        raise EvidenceError(
            "repository has no commit; release evidence is unavailable"
        ) from exc
    if GIT_OBJECT.fullmatch(commit) is None:
        raise EvidenceError(f"unexpected Git commit identifier {commit!r}")
    tree = git(root, "rev-parse", "HEAD^{tree}")
    if GIT_OBJECT.fullmatch(tree) is None:
        raise EvidenceError(f"unexpected Git tree identifier {tree!r}")
    status = git(root, "status", "--porcelain=v1", "--untracked-files=all")
    if require_clean and status:
        first = status.splitlines()[0]
        raise EvidenceError(f"working tree is not clean: {first}")
    return commit, tree


def load_config(root: Path = ROOT) -> dict[str, Any]:
    path = root / CONFIG_NAME
    config = read_json(path)
    if config.get("schema") != CONFIG_SCHEMA:
        raise EvidenceError(f"{CONFIG_NAME}: unsupported schema")
    if config.get("evidence_schema") != EVIDENCE_SCHEMA:
        raise EvidenceError(f"{CONFIG_NAME}: unsupported evidence schema")
    directory = config.get("evidence_directory")
    relative_path(directory)
    leaves = config.get("leaf_gates")
    sets = config.get("gate_sets")
    if not isinstance(leaves, dict) or not leaves:
        raise EvidenceError(f"{CONFIG_NAME}: leaf_gates must be a nonempty object")
    if not isinstance(sets, dict):
        raise EvidenceError(f"{CONFIG_NAME}: gate_sets must be an object")
    for name, policy in leaves.items():
        if not isinstance(name, str) or not name or not isinstance(policy, dict):
            raise EvidenceError(f"{CONFIG_NAME}: invalid leaf gate")
        tools = policy.get("required_tools")
        locked = policy.get("requires_toolchain_lock")
        producer = policy.get("producer")
        required_inputs = policy.get("required_inputs")
        required_outputs = policy.get("required_outputs")
        if producer is not None:
            relative_path(producer)
        for field, paths in (
            ("required_inputs", required_inputs),
            ("required_outputs", required_outputs),
        ):
            if not isinstance(paths, list) or not all(
                isinstance(path, str) and path for path in paths
            ):
                raise EvidenceError(f"{CONFIG_NAME}: invalid {field} for {name}")
            for path in paths:
                relative_path(path)
        if producer is not None:
            if producer not in required_inputs:
                raise EvidenceError(
                    f"{CONFIG_NAME}: producer must be a required input for {name}"
                )
            if not required_outputs:
                raise EvidenceError(
                    f"{CONFIG_NAME}: implemented gate {name} needs a required output"
                )
        if not isinstance(tools, list) or not all(
            isinstance(tool, str) and tool for tool in tools
        ):
            raise EvidenceError(f"{CONFIG_NAME}: invalid tools for {name}")
        if not isinstance(locked, bool):
            raise EvidenceError(f"{CONFIG_NAME}: invalid lock policy for {name}")
    for name, members in sets.items():
        if not isinstance(name, str) or not isinstance(members, list) or not members:
            raise EvidenceError(f"{CONFIG_NAME}: invalid gate set {name!r}")
        if len(members) != len(set(members)):
            raise EvidenceError(f"{CONFIG_NAME}: duplicate member in gate set {name}")
        unknown = [member for member in members if member not in leaves]
        if unknown:
            raise EvidenceError(
                f"{CONFIG_NAME}: gate set {name} has unknown members {unknown}"
            )
    return config


def hash_files(root: Path, relatives: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in sorted(set(relatives)):
        result[relative] = sha256(repository_file(root, relative))
    return result


def validate_hash_map(
    root: Path,
    field: str,
    value: Any,
    allow_empty: bool,
) -> list[Path]:
    if not isinstance(value, dict) or (not value and not allow_empty):
        raise EvidenceError(f"{field} must be a {'possibly empty ' if allow_empty else 'nonempty '}object")
    paths: list[Path] = []
    for relative, expected in value.items():
        if not isinstance(expected, str) or HEX_HASH.fullmatch(expected) is None:
            raise EvidenceError(f"{field}: invalid SHA-256 for {relative!r}")
        path = repository_file(root, relative)
        actual = sha256(path)
        if actual != expected:
            raise EvidenceError(
                f"{field}: {relative} SHA-256 {actual}, expected {expected}"
            )
        paths.append(path)
    return paths


def option_value(argv: list[str], option: str) -> str | None:
    for index, token in enumerate(argv):
        if token == option:
            return argv[index + 1] if index + 1 < len(argv) else None
        prefix = option + "="
        if token.startswith(prefix):
            return token[len(prefix) :]
    return None


def validate_command_policy(commands: list[dict[str, Any]], policy: dict[str, Any]) -> None:
    executable = policy.get("executable")
    expected_count = policy.get("count", 1)
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count < 1
    ):
        raise EvidenceError("command policy count must be a positive integer")
    matching = [
        command
        for command in commands
        if Path(command["argv"][0]).name == executable
    ]
    if len(matching) != expected_count:
        raise EvidenceError(
            f"command policy requires exactly {expected_count} {executable} invocation(s)"
        )
    for command in matching:
        argv = command["argv"]
        normalized_options = {
            token.split("=", 1)[0] for token in argv if token.startswith("--")
        }
        for forbidden in policy.get("forbidden_options", []):
            if forbidden in normalized_options:
                raise EvidenceError(f"forbidden command option recorded: {forbidden}")
        for flag in policy.get("required_flags", []):
            if flag not in argv:
                raise EvidenceError(f"required command flag missing: {flag}")
        for option, expected in policy.get("required_options", {}).items():
            actual = option_value(argv, option)
            if actual != expected:
                raise EvidenceError(
                    f"required command option {option}={expected!r}, recorded {actual!r}"
                )


def validate_commands(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise EvidenceError("commands must be a nonempty array")
    commands: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"argv", "cwd", "exit_code"}:
            raise EvidenceError("each command must contain argv, cwd, and exit_code")
        argv = item["argv"]
        if not isinstance(argv, list) or not argv or not all(
            isinstance(part, str) and part for part in argv
        ):
            raise EvidenceError("command argv must be a nonempty string array")
        cwd = item["cwd"]
        relative_path(cwd)
        if item["exit_code"] != 0:
            raise EvidenceError(f"recorded command failed: {argv!r}")
        commands.append(item)
    return commands


def validate_toolchain_lock(
    root: Path,
    lock_record: Any,
    tool_versions: dict[str, Any],
    required: bool,
) -> None:
    if lock_record is None:
        if required:
            raise EvidenceError("gate requires a tracked toolchain lock")
        return
    if not isinstance(lock_record, dict) or set(lock_record) != {"path", "sha256"}:
        raise EvidenceError("toolchain_lock must contain path and sha256")
    lock_relative = lock_record["path"]
    lock_path = repository_file(root, lock_relative)
    try:
        tracked = git(root, "ls-files", "--error-unmatch", "--", lock_relative)
    except EvidenceError as exc:
        raise EvidenceError("toolchain lock is not tracked") from exc
    if tracked != lock_relative:
        raise EvidenceError("toolchain lock tracking mismatch")
    if not isinstance(lock_record["sha256"], str) or not HEX_HASH.fullmatch(
        lock_record["sha256"]
    ):
        raise EvidenceError("toolchain_lock has invalid SHA-256")
    if sha256(lock_path) != lock_record["sha256"]:
        raise EvidenceError("toolchain lock SHA-256 mismatch")
    lock = read_json(lock_path)
    if lock.get("schema") != TOOLCHAIN_LOCK_SCHEMA:
        raise EvidenceError("toolchain lock has unsupported schema")
    profile = lock.get("profile")
    if not isinstance(profile, str) or not profile:
        raise EvidenceError("toolchain lock has no profile")
    locked_platform = lock.get("platform")
    if not isinstance(locked_platform, dict):
        raise EvidenceError("toolchain lock has no platform object")
    for field, actual in (
        ("system", platform.system()),
        ("machine", platform.machine()),
    ):
        expected_platform = locked_platform.get(field)
        if not isinstance(expected_platform, str) or not expected_platform:
            raise EvidenceError(f"toolchain lock has no platform.{field}")
        if expected_platform != actual:
            raise EvidenceError(
                f"toolchain lock platform mismatch for {field}: "
                f"{expected_platform!r} != {actual!r}"
            )
    locked_tools = lock.get("tools")
    if not isinstance(locked_tools, dict):
        raise EvidenceError("toolchain lock has no tools object")
    for name, actual in tool_versions.items():
        expected = locked_tools.get(name)
        if not isinstance(expected, dict):
            raise EvidenceError(f"toolchain lock does not pin {name}")
        for field in (
            "binary_sha256",
            "version_status",
            "version",
            "provider",
            "package",
        ):
            if actual.get(field) != expected.get(field):
                raise EvidenceError(f"toolchain lock mismatch for {name}.{field}")


def validate_tools(value: Any, required_tools: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError("tool_versions must be an object")
    for name in required_tools:
        identity = value.get(name)
        if not isinstance(identity, dict) or identity.get("available") is not True:
            raise EvidenceError(f"required tool identity missing: {name}")
        path_text = identity.get("path")
        digest = identity.get("binary_sha256")
        if not isinstance(path_text, str) or not path_text:
            raise EvidenceError(f"required tool has no resolved path: {name}")
        if not isinstance(digest, str) or HEX_HASH.fullmatch(digest) is None:
            raise EvidenceError(f"required tool has no binary SHA-256: {name}")
        for field in ("provider", "package"):
            if field not in identity or (
                identity[field] is not None and not isinstance(identity[field], str)
            ):
                raise EvidenceError(f"required tool has invalid {field}: {name}")
        path = Path(path_text)
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise EvidenceError(f"required tool binary identity changed: {name}")
        located = shutil.which(name)
        if located is None or Path(located).resolve() != path.resolve():
            raise EvidenceError(f"required tool no longer resolves to recorded binary: {name}")
    return value


def resolved_command_path(root: Path, command: dict[str, Any]) -> Path | None:
    argv0 = command["argv"][0]
    candidate = Path(argv0)
    if candidate.is_absolute():
        return candidate.resolve()
    if "/" in argv0:
        cwd = root.joinpath(*relative_path(command["cwd"]).parts)
        return (cwd / candidate).resolve()
    located = shutil.which(argv0)
    return Path(located).resolve() if located is not None else None


def validate_tool_invocations(
    root: Path,
    commands: list[dict[str, Any]],
    tools: dict[str, Any],
    required_tools: list[str],
) -> None:
    invoked = {
        path
        for command in commands
        if (path := resolved_command_path(root, command)) is not None
    }
    for name in required_tools:
        recorded = Path(tools[name]["path"]).resolve()
        if recorded not in invoked:
            raise EvidenceError(
                f"required tool was not invoked by a recorded command: {name}"
            )


def assert_record(
    root: Path,
    gate: str,
    config: dict[str, Any],
    commit: str,
    tree: str,
) -> Path:
    leaves = config["leaf_gates"]
    if gate not in leaves:
        raise EvidenceError(f"unknown leaf gate {gate}")
    policy = leaves[gate]
    producer = policy["producer"]
    if producer is None:
        raise EvidenceError(f"{gate}: no implemented evidence producer")
    evidence_directory = relative_path(config["evidence_directory"])
    record_path = root.joinpath(*evidence_directory.parts, f"{gate}.json")
    record = read_json(record_path)
    if set(record) != RECORD_KEYS:
        missing = sorted(RECORD_KEYS - set(record))
        extra = sorted(set(record) - RECORD_KEYS)
        raise EvidenceError(f"{gate}: evidence keys mismatch missing={missing} extra={extra}")
    if record["schema"] != EVIDENCE_SCHEMA or record["gate"] != gate:
        raise EvidenceError(f"{gate}: evidence identity mismatch")
    if record["result"] != "PASS":
        raise EvidenceError(f"{gate}: evidence result is not PASS")
    if record["source_commit"] != commit or record["source_tree"] != tree:
        raise EvidenceError(f"{gate}: evidence was not produced from current commit")
    if record["tree_clean"] != {"before": True, "after": True}:
        raise EvidenceError(f"{gate}: evidence does not record a clean tree")
    for field in ("started_utc", "finished_utc"):
        if not isinstance(record[field], str) or not record[field].endswith("Z"):
            raise EvidenceError(f"{gate}: invalid {field}")
    wall_time = record["wall_time_seconds"]
    if isinstance(wall_time, bool) or not isinstance(wall_time, (int, float)) or wall_time < 0:
        raise EvidenceError(f"{gate}: invalid wall_time_seconds")
    if not isinstance(record["metrics"], dict):
        raise EvidenceError(f"{gate}: metrics must be an object")

    commands = validate_commands(record["commands"])
    if record["producer"] != producer:
        raise EvidenceError(f"{gate}: evidence producer does not match policy")
    producer_path = repository_file(root, producer)
    try:
        tracked = git(root, "ls-files", "--error-unmatch", "--", producer)
    except EvidenceError as exc:
        raise EvidenceError(f"{gate}: evidence producer is not tracked: {producer}") from exc
    if tracked != producer:
        raise EvidenceError(f"{gate}: evidence producer tracking mismatch")
    command_policy = policy.get("command_policy")
    if command_policy is not None:
        if not isinstance(command_policy, dict):
            raise EvidenceError(f"{gate}: invalid command policy")
        validate_command_policy(commands, command_policy)

    required_tools = policy["required_tools"]
    tools = validate_tools(record["tool_versions"], required_tools)
    validate_tool_invocations(root, commands, tools, required_tools)
    validate_toolchain_lock(
        root,
        record["toolchain_lock"],
        tools,
        policy["requires_toolchain_lock"],
    )
    input_paths = validate_hash_map(
        root, "inputs_sha256", record["inputs_sha256"], False
    )
    output_paths = validate_hash_map(
        root, "outputs_sha256", record["outputs_sha256"], False
    )
    input_names = set(record["inputs_sha256"])
    output_names = set(record["outputs_sha256"])
    if producer not in input_names:
        raise EvidenceError(f"{gate}: producer is not included in inputs_sha256")
    if record["inputs_sha256"][producer] != sha256(producer_path):
        raise EvidenceError(f"{gate}: producer SHA-256 mismatch")
    missing_inputs = sorted(set(policy["required_inputs"]) - input_names)
    missing_outputs = sorted(set(policy["required_outputs"]) - output_names)
    if missing_inputs:
        raise EvidenceError(f"{gate}: required inputs omitted: {missing_inputs}")
    if missing_outputs:
        raise EvidenceError(f"{gate}: required outputs omitted: {missing_outputs}")
    paths = [*input_paths, *output_paths]
    newest = max((path.stat().st_mtime_ns for path in paths), default=0)
    if record_path.stat().st_mtime_ns < newest:
        raise EvidenceError(f"{gate}: evidence record is older than an input or output")
    return record_path


def gate_members(config: dict[str, Any], requested: str) -> list[str]:
    if requested in config["leaf_gates"]:
        return [requested]
    if requested in config["gate_sets"]:
        return config["gate_sets"][requested]
    raise EvidenceError(f"unknown gate or gate set {requested!r}")


def assert_gate(root: Path, requested: str) -> list[Path]:
    config = load_config(root)
    members = gate_members(config, requested)
    commit, tree = repository_state(root, require_clean=True)
    return [assert_record(root, member, config, commit, tree) for member in members]


def bootstrap_inputs(root: Path) -> list[str]:
    errors: list[str] = []
    manifested = bootstrap_check.parse_manifest(root / "MANIFEST.sha256", errors)
    if errors:
        raise EvidenceError("; ".join(errors))
    inputs = ["MANIFEST.sha256", CONFIG_NAME, *manifested]
    for directory in ("tools", "tests"):
        inputs.extend(
            path.relative_to(root).as_posix()
            for path in (root / directory).rglob("*.py")
            if path.is_file() and not path.is_symlink()
        )
    return sorted(set(inputs))


def atomic_write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def record_bootstrap(root: Path = ROOT) -> Path:
    config = load_config(root)
    bootstrap_policy = config["leaf_gates"]["bootstrap"]
    producer = bootstrap_policy["producer"]
    if producer is None:
        raise EvidenceError("bootstrap has no configured evidence producer")
    evidence_dir = root.joinpath(*relative_path(config["evidence_directory"]).parts)
    record_path = evidence_dir / "bootstrap.json"
    try:
        record_path.unlink()
    except FileNotFoundError:
        pass

    commit, tree = repository_state(root, require_clean=True)
    inputs_before = hash_files(root, bootstrap_inputs(root))
    python_identity = toolchain_doctor.inspect_tool("python3", "common")
    if not python_identity["available"] or not python_identity["binary_sha256"]:
        raise EvidenceError("python3 identity is unavailable")
    python = python_identity["path"]
    commands_to_run = [
        [python, "tools/bootstrap_check.py"],
        [python, "tools/make_fixtures.py", "--check"],
        [python, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
    ]

    evidence_dir.mkdir(parents=True, exist_ok=True)
    log_path = evidence_dir / "bootstrap.log"
    started_utc = utc_now()
    started = time.monotonic()
    commands: list[dict[str, Any]] = []
    result_name = "PASS"
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    with log_path.open("wb") as log:
        for argv in commands_to_run:
            completed = subprocess.run(
                argv,
                cwd=root,
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            commands.append({"argv": argv, "cwd": ".", "exit_code": completed.returncode})
            if completed.returncode != 0:
                result_name = "FAIL"
                break
    wall_time = time.monotonic() - started
    finished_utc = utc_now()

    clean_after = True
    try:
        commit_after, tree_after = repository_state(root, require_clean=True)
    except EvidenceError:
        clean_after = False
        commit_after, tree_after = "", ""
        result_name = "FAIL"
    if commit_after != commit or tree_after != tree:
        result_name = "FAIL"
    inputs_after = hash_files(root, list(inputs_before))
    if inputs_after != inputs_before:
        result_name = "FAIL"

    log_relative = log_path.relative_to(root).as_posix()
    record = {
        "schema": EVIDENCE_SCHEMA,
        "gate": "bootstrap",
        "producer": producer,
        "result": result_name,
        "source_commit": commit,
        "source_tree": tree,
        "tree_clean": {"before": True, "after": clean_after},
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_time_seconds": round(wall_time, 6),
        "toolchain_lock": None,
        "tool_versions": {"python3": python_identity},
        "commands": commands,
        "inputs_sha256": inputs_before,
        "outputs_sha256": {log_relative: sha256(log_path)},
        "metrics": {"commands_completed": len(commands)},
    }
    atomic_write_record(record_path, record)
    if result_name != "PASS":
        raise EvidenceError(f"bootstrap failed; see {log_relative}")
    # Validate the record using the same path used by aggregate release gates.
    assert_record(root, "bootstrap", config, commit, tree)
    return record_path


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "record-bootstrap",
        help="run bootstrap checks and produce clean-commit evidence",
    )
    assertion = subparsers.add_parser("assert", help="assert a gate or gate set")
    assertion.add_argument("gate")
    args = parser.parse_args()

    try:
        if args.command == "record-bootstrap":
            path = record_bootstrap()
            print(f"bootstrap: EVIDENCE=PASS path={path.relative_to(ROOT)}")
        else:
            paths = assert_gate(ROOT, args.gate)
            for path in paths:
                print(f"{path.stem}: EVIDENCE=PASS")
            print(f"{args.gate}: GATE=PASS")
    except EvidenceError as exc:
        print(f"EVIDENCE_ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
