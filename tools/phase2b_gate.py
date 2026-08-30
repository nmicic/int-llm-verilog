#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run and record the accepted Phase 2B-num config-C RTL simulation gate.

Development artifacts and logs live under ``build/development`` and cannot
touch release evidence. Recording mode requires a clean commit and binds the
primitive, dataset, one-step, and 32-step comparisons to that commit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    from tools import evidence, toolchain_doctor
except ModuleNotFoundError:  # Direct execution as tools/phase2b_gate.py.
    import evidence  # type: ignore[no-redef]
    import toolchain_doctor  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
GATE = "train-num-ecp5"
PRODUCER = "tools/phase2b_gate.py"
LOCK_PATH = "toolchain/ecp5-source-arm64.lock.json"
RELEASE_ARTIFACT_ROOT = "build/phase2b"
DEVELOPMENT_ARTIFACT_ROOT = "build/development/phase2b"
RELEASE_LOG_ROOT = "build/evidence"
DEVELOPMENT_LOG_ROOT = "build/development/evidence/phase2b"
CONTRACT = "reference/phase2b_config_c_oracle.json"
CORPUS = "input.txt"

# tests/oracle/gen_training_math.c owns the vector count. The gate pins only
# the floor, so coverage can grow without a gate edit but can never silently
# shrink, and separately requires the testbench to consume every vector the
# generator emitted.
MATH_VECTOR_FLOOR = 656

MATH_RTL = [
    "rtl/training/training_math_pkg.sv",
    "sim/training_math_top.sv",
]
DATASET_RTL = [
    "rtl/training/training_math_pkg.sv",
    "rtl/training/training_dataset_frontend.sv",
    "sim/training_dataset_top.sv",
]
CORE_RTL = [
    "rtl/training/training_math_pkg.sv",
    "rtl/training/training_dataset_frontend.sv",
    "rtl/training/training_core.sv",
]
# Width diagnostics in this behavioral simulation reflect explicit narrowing
# and sign-extension at the oracle's fixed container boundaries. The exact
# differential tests cover those paths. BLKSEQ is limited to the atomic
# in-clock Fisher-Yates swap; unused diagnostics are wrapper-facing signals.
# Every warning class not listed here remains fatal under -Wall.
REVIEWED_VERILATOR_WARNINGS = [
    "-Wno-WIDTHEXPAND",
    "-Wno-WIDTHTRUNC",
    "-Wno-BLKSEQ",
    "-Wno-UNUSEDSIGNAL",
    "-Wno-UNUSEDPARAM",
]
GATE_INPUTS = [
    "SPEC.md",
    "docs/architecture/phase2b-training-simulation.md",
    "release-gates.json",
    PRODUCER,
    "tools/evidence.py",
    "tools/toolchain_doctor.py",
    "tools/check_training_trace.py",
    LOCK_PATH,
    CONTRACT,
    CORPUS,
    "reference/fp_math.h",
    "reference/training/src/train_state.h",
    "tests/oracle/gen_training_math.c",
    *MATH_RTL,
    "sim/training_math_tb.cpp",
    *DATASET_RTL,
    "sim/training_dataset_tb.cpp",
    *CORE_RTL,
    "sim/training_tb.cpp",
]


class GateError(RuntimeError):
    """A Phase 2B command or measured comparison failed."""


@dataclass
class GatePlan:
    commands: list[list[str]]
    outputs: list[str]
    evaluate: Callable[[Path], dict[str, Any]]


def unique(paths: list[str]) -> list[str]:
    return sorted(set(paths))


def configure_pinned_tool_environment() -> None:
    lock = evidence.read_json(ROOT / LOCK_PATH)
    tools = lock.get("tools")
    if not isinstance(tools, dict):
        raise GateError("ECP5 toolchain lock has no tools object")
    directories: list[str] = []
    for name in ("python3", "cc", "verilator"):
        identity = tools.get(name)
        path = identity.get("path") if isinstance(identity, dict) else None
        if not isinstance(path, str) or not path:
            raise GateError(f"ECP5 toolchain lock has no {name} path")
        path = str(Path(path).expanduser())
        directories.append(str(Path(path).parent))
    os.environ["PATH"] = os.pathsep.join(
        [*directories, os.environ.get("PATH", "")]
    )


def resolved_tools(names: list[str]) -> dict[str, dict[str, Any]]:
    identities: dict[str, dict[str, Any]] = {}
    for name in names:
        identity = toolchain_doctor.inspect_tool(name, "common")
        if identity.get("available") is not True or not identity.get("binary_sha256"):
            raise GateError(f"required tool identity is unavailable: {name}")
        identities[name] = identity
    return identities


def verilator_lint(executable: str, top: str, sources: list[str]) -> list[str]:
    return [
        executable,
        "--lint-only",
        "--timing",
        "-Wall",
        *REVIEWED_VERILATOR_WARNINGS,
        "--top-module",
        top,
        *sources,
    ]


def verilator_build(
    executable: str,
    top: str,
    output_directory: str,
    sources: list[str],
    testbench: str,
) -> list[str]:
    return [
        executable,
        "--cc",
        "--exe",
        "--build",
        "--timing",
        "-O1",
        "-Wall",
        *REVIEWED_VERILATOR_WARNINGS,
        "--top-module",
        top,
        "--Mdir",
        output_directory,
        *sources,
        testbench,
        "-CFLAGS",
        "-O1 -std=c++17",
    ]


def required_line(log: Path, prefix: str, count: int) -> list[str]:
    lines = [line for line in log.read_text(encoding="utf-8").splitlines() if prefix in line]
    if len(lines) != count:
        raise GateError(f"expected {count} {prefix!r} lines, found {len(lines)}")
    return lines


def parse_cycles(lines: list[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    pattern = re.compile(r"mode=(deterministic|randomized).*cycles=([0-9]+)")
    for line in lines:
        match = pattern.search(line)
        if match is None:
            raise GateError(f"cannot parse cycle count from {line!r}")
        key = match.group(1)
        if "stop_after=" in line:
            stop = re.search(r"stop_after=([0-9]+)", line)
            if stop is None:
                raise GateError(f"cannot parse stop_after from {line!r}")
            key = f"stop{stop.group(1)}_{key}"
        else:
            key = f"dataset_{key}"
        result[key] = int(match.group(2))
    return result


def plan_for(
    tools: dict[str, dict[str, Any]],
    *,
    artifact_root: str = RELEASE_ARTIFACT_ROOT,
    log_root: str = RELEASE_LOG_ROOT,
) -> GatePlan:
    verilator = str(tools["verilator"]["path"])
    python = str(tools["python3"]["path"])
    compiler = str(tools["cc"]["path"])
    directory = f"{artifact_root}/{GATE}"
    math_dir = f"{directory}/math"
    dataset_dir = f"{directory}/dataset"
    core_dir = f"{directory}/core"
    generator = f"{directory}/gen_training_math"
    vectors = f"{directory}/training-math-vectors.txt"
    traces = {
        (1, "deterministic"): f"{directory}/stop1-deterministic.tsv",
        (1, "randomized"): f"{directory}/stop1-randomized.tsv",
        (32, "deterministic"): f"{directory}/stop32-deterministic.tsv",
        (32, "randomized"): f"{directory}/stop32-randomized.tsv",
    }
    log = f"{log_root}/{GATE}.log"
    checker = [python, "tools/check_training_trace.py", "--contract", CONTRACT]

    commands: list[list[str]] = [
        verilator_lint(verilator, "training_math_top", MATH_RTL),
        verilator_lint(verilator, "training_dataset_top", DATASET_RTL),
        verilator_lint(verilator, "training_core", CORE_RTL),
        [
            compiler,
            "-O2",
            "-std=c11",
            "-fwrapv",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            generator,
            "tests/oracle/gen_training_math.c",
        ],
        [generator, vectors],
        verilator_build(
            verilator,
            "training_math_top",
            math_dir,
            MATH_RTL,
            "sim/training_math_tb.cpp",
        ),
        [f"{math_dir}/Vtraining_math_top", vectors],
        verilator_build(
            verilator,
            "training_dataset_top",
            dataset_dir,
            DATASET_RTL,
            "sim/training_dataset_tb.cpp",
        ),
        [f"{dataset_dir}/Vtraining_dataset_top", CORPUS, "deterministic"],
        [f"{dataset_dir}/Vtraining_dataset_top", CORPUS, "randomized"],
        verilator_build(
            verilator,
            "training_core",
            core_dir,
            CORE_RTL,
            "sim/training_tb.cpp",
        ),
    ]
    core = f"{core_dir}/Vtraining_core"
    for stop_after in (1, 32):
        for mode in ("deterministic", "randomized"):
            trace = traces[(stop_after, mode)]
            commands.extend(
                [
                    [core, CORPUS, str(stop_after), mode, trace],
                    [
                        *checker,
                        "--actual",
                        trace,
                        "--stop-after",
                        str(stop_after),
                    ],
                ]
            )
        commands.append(
            [
                *checker,
                "--actual",
                traces[(stop_after, "deterministic")],
                "--compare-other",
                traces[(stop_after, "randomized")],
                "--stop-after",
                str(stop_after),
            ]
        )

    outputs = [log, vectors, *traces.values()]

    def evaluate(log_path: Path) -> dict[str, Any]:
        math = required_line(log_path, "TRAINING_MATH=PASS", 1)
        accepted = re.search(r"vectors=([0-9]+)", math[0])
        if accepted is None:
            raise GateError(f"unexpected primitive acceptance line: {math[0]}")
        emitted = sum(
            1
            for line in (ROOT / vectors).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if emitted < MATH_VECTOR_FLOOR:
            raise GateError(
                f"primitive vector coverage regressed: generator emitted {emitted}, "
                f"floor is {MATH_VECTOR_FLOOR}"
            )
        consumed = int(accepted.group(1))
        if consumed != emitted:
            raise GateError(
                f"testbench consumed {consumed} of {emitted} emitted vectors"
            )
        dataset = required_line(log_path, "TRAINING_DATASET=PASS", 2)
        rtl = required_line(log_path, "TRAINING_RTL=PASS", 4)
        trace = required_line(log_path, "TRAINING_TRACE=PASS", 6)
        stall = required_line(log_path, "TRAINING_STALL_EQ=PASS", 2)
        cycle_counts = parse_cycles([*dataset, *rtl])
        for stop_after in (1, 32):
            if cycle_counts[f"stop{stop_after}_deterministic"] == cycle_counts[
                f"stop{stop_after}_randomized"
            ]:
                raise GateError("randomized-stall and deterministic cycle counts match")
        final_hashes = {
            int(stop): value
            for stop, value in re.findall(
                r"stop_after=(1|32).*final_state_hash=([0-9a-f]{16})",
                "\n".join(trace),
            )
        }
        expected_hashes = {
            1: "4f248e34782a6160",
            32: "da975cbecc95c003",
        }
        if final_hashes != expected_hashes:
            raise GateError(f"final state hashes changed: {final_hashes}")
        deterministic = {
            stop: ROOT / traces[(stop, "deterministic")] for stop in (1, 32)
        }
        randomized = {
            stop: ROOT / traces[(stop, "randomized")] for stop in (1, 32)
        }
        for stop in (1, 32):
            if deterministic[stop].read_bytes() != randomized[stop].read_bytes():
                raise GateError(f"stop_after={stop} traces differ across stall modes")
        return {
            "acceptance": [*math, *dataset, *rtl, *stall],
            "primitive_vectors": emitted,
            "dataset_events_per_mode": 2,
            "stop1_events_per_mode": 7,
            "stop32_events_per_mode": 100,
            "short_run_steps": 32,
            "schedule_steps": 5000,
            "final_state_hashes": {str(key): value for key, value in final_hashes.items()},
            "trace_sha256": {
                str(stop): evidence.sha256(deterministic[stop]) for stop in (1, 32)
            },
            "contract_sha256": evidence.sha256(ROOT / CONTRACT),
            "corpus_sha256": evidence.sha256(ROOT / CORPUS),
            "cycle_counts": cycle_counts,
            "stall_modes": ["deterministic", "randomized"],
            "physical_board": False,
            "synthesis_claim": False,
            "measurement_class": "config-c-rtl-simulation",
        }

    return GatePlan(commands, outputs, evaluate)


def prepare_gate_outputs(
    record_path: Path | None,
    log_path: Path,
    artifact_root: Path,
) -> None:
    paths = [log_path]
    if record_path is not None:
        paths.append(record_path)
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    directory = artifact_root / GATE
    if directory.exists():
        shutil.rmtree(directory)


def run_commands(commands: list[list[str]], log_path: Path) -> list[dict[str, Any]]:
    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    recorded: list[dict[str, Any]] = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as stream:
        for index, argv in enumerate(commands, 1):
            stream.write(f"COMMAND[{index}]={json.dumps(argv)}\n".encode("utf-8"))
            stream.flush()
            completed = subprocess.run(
                argv,
                cwd=ROOT,
                check=False,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            recorded.append({"argv": argv, "cwd": ".", "exit_code": completed.returncode})
            if completed.returncode != 0:
                raise GateError(
                    f"command {index} failed with exit {completed.returncode}; "
                    f"see {log_path.relative_to(ROOT)}"
                )
    return recorded


def ensure_outputs(paths: list[str]) -> None:
    for relative in paths:
        path = ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise GateError(f"missing or empty gate output: {relative}")


def run_gate(development: bool) -> Path | None:
    config = evidence.load_config(ROOT)
    policy = config["leaf_gates"].get(GATE)
    if not isinstance(policy, dict) or policy.get("producer") != PRODUCER:
        raise GateError(f"{GATE}: release policy does not name {PRODUCER}")
    expected_inputs = unique(GATE_INPUTS)
    if unique(policy["required_inputs"]) != expected_inputs:
        raise GateError(f"{GATE}: producer and release policy input lists differ")

    evidence_directory = ROOT.joinpath(
        *evidence.relative_path(config["evidence_directory"]).parts
    )
    record_path = evidence_directory / f"{GATE}.json"
    artifact_root_relative = (
        DEVELOPMENT_ARTIFACT_ROOT if development else RELEASE_ARTIFACT_ROOT
    )
    log_root_relative = DEVELOPMENT_LOG_ROOT if development else RELEASE_LOG_ROOT
    artifact_root = ROOT.joinpath(*Path(artifact_root_relative).parts)
    log_path = ROOT.joinpath(*Path(log_root_relative).parts, f"{GATE}.log")
    prepare_gate_outputs(
        None if development else record_path,
        log_path,
        artifact_root,
    )

    commit = tree = ""
    inputs_before: dict[str, str] = {}
    if not development:
        commit, tree = evidence.repository_state(ROOT, require_clean=True)
        inputs_before = evidence.hash_files(ROOT, expected_inputs)

    identities = resolved_tools(policy["required_tools"])
    release_plan = plan_for(identities)
    if unique(policy["required_outputs"]) != unique(release_plan.outputs):
        raise GateError(f"{GATE}: producer and release policy output lists differ")
    plan = (
        plan_for(
            identities,
            artifact_root=artifact_root_relative,
            log_root=log_root_relative,
        )
        if development
        else release_plan
    )
    for relative in plan.outputs:
        (ROOT / relative).parent.mkdir(parents=True, exist_ok=True)
    for argv in plan.commands:
        if "--Mdir" in argv:
            (ROOT / argv[argv.index("--Mdir") + 1]).mkdir(parents=True, exist_ok=True)

    started_utc = evidence.utc_now()
    started = time.monotonic()
    commands = run_commands(plan.commands, log_path)
    ensure_outputs(plan.outputs)
    metrics = plan.evaluate(log_path)
    metrics["commands_completed"] = len(commands)
    metrics["development_only"] = development
    wall_time = time.monotonic() - started
    finished_utc = evidence.utc_now()

    if development:
        print(
            f"{GATE}: DEVELOPMENT=PASS wall={wall_time:.3f}s "
            "evidence=NOT_RECORDED physical_board=NO"
        )
        return None

    try:
        commit_after, tree_after = evidence.repository_state(ROOT, require_clean=True)
    except evidence.EvidenceError as exc:
        raise GateError(f"{GATE}: working tree changed during gate: {exc}") from exc
    if commit_after != commit or tree_after != tree:
        raise GateError(f"{GATE}: source commit or clean-tree state changed during gate")
    if evidence.hash_files(ROOT, expected_inputs) != inputs_before:
        raise GateError(f"{GATE}: a hashed input changed during gate")

    outputs = {
        relative: evidence.sha256(ROOT / relative)
        for relative in unique(plan.outputs)
    }
    record = {
        "schema": evidence.EVIDENCE_SCHEMA,
        "gate": GATE,
        "producer": PRODUCER,
        "result": "PASS",
        "source_commit": commit,
        "source_tree": tree,
        "tree_clean": {"before": True, "after": True},
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_time_seconds": round(wall_time, 6),
        "toolchain_lock": {
            "path": LOCK_PATH,
            "sha256": evidence.sha256(ROOT / LOCK_PATH),
        },
        "tool_versions": identities,
        "commands": commands,
        "inputs_sha256": inputs_before,
        "outputs_sha256": outputs,
        "metrics": metrics,
    }
    evidence.atomic_write_record(record_path, record)
    evidence.assert_record(ROOT, GATE, config, commit, tree)
    print(f"{GATE}: EVIDENCE=PASS path={record_path.relative_to(ROOT)}")
    return record_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--development",
        action="store_true",
        help="run real Phase 2B commands without creating PASS evidence",
    )
    arguments = parser.parse_args(argv)
    try:
        configure_pinned_tool_environment()
        run_gate(arguments.development)
    except (GateError, evidence.EvidenceError, OSError) as exc:
        print(f"PHASE2B_GATE_ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
