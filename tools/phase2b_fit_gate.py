#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run and record the four Phase 2B-fit ECP5 evidence leaves."""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

try:
    from tools import evidence, toolchain_doctor
except ModuleNotFoundError:  # Direct execution as tools/phase2b_fit_gate.py.
    import evidence  # type: ignore[no-redef]
    import toolchain_doctor  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
PRODUCER = "tools/phase2b_fit_gate.py"
LOCK_PATH = "toolchain/ecp5-source-arm64.lock.json"
LPF = "constraints/ecp5-85f-cabga381-synthetic.lpf"
CONTRACT = "reference/phase2b_config_c_oracle.json"
CORPUS = "input.txt"
TARGET_TOP = "training_fit_top"
SIM_TOP = "training_fit_core"
RELEASE_ARTIFACT_ROOT = "build/phase2b-fit"
DEVELOPMENT_ARTIFACT_ROOT = "build/development/phase2b-fit"
RELEASE_LOG_ROOT = "build/evidence"
DEVELOPMENT_LOG_ROOT = "build/development/evidence/phase2b-fit"
ROUTER_ITERATION_BUDGET = 600_000

GATE_ORDER = [
    "train-fit-lint-ecp5",
    "train-fit-sim-ecp5",
    "train-fit-synth-ecp5",
    "train-fit-pnr-ecp5",
]
EXPECTED_HASHES = {
    1: "4f248e34782a6160",
    32: "da975cbecc95c003",
}
EXPECTED_TRACE_SHA256 = {
    1: "7f218a0c62ac1b597c6cbfc7a97e3e926de2996dba767f2ca7a5052776c56cac",
    32: "3015a5f39517988d350f119a0496bb0ab940ae453eee33f32d6744ec380a4d62",
}

REVIEWED_VERILATOR_WARNINGS = [
    "-Wno-WIDTHEXPAND",
    "-Wno-WIDTHTRUNC",
    "-Wno-UNUSEDSIGNAL",
    "-Wno-UNUSEDPARAM",
]

FIT_CORE_RTL = [
    "rtl/training/training_math_pkg.sv",
    "rtl/training/training_fit_memory.sv",
    "rtl/ecp5/limb_mul16.sv",
    "rtl/common/limb_scratch_ram.sv",
    "rtl/common/wide_register_file.sv",
    "rtl/common/wide_mul_serial.sv",
    "rtl/common/reciprocal_divider.sv",
    "rtl/common/fixed_math_engine.sv",
    "rtl/common/wide_alu_serial.sv",
    "rtl/common/integer_primitives.sv",
    "rtl/common/fnv1a_byte.sv",
    "rtl/training/training_fit_dataset_frontend.sv",
    "rtl/training/training_signed_divider.sv",
    "rtl/training/training_fit_forward.sv",
    "rtl/training/training_fit_backward.sv",
    "rtl/training/training_fit_adam.sv",
    "rtl/training/training_fit_core.sv",
]
FIT_TOP_RTL = [
    FIT_CORE_RTL[0],
    FIT_CORE_RTL[1],
    "rtl/ecp5/ecp5_reset_synchronizer.sv",
    *FIT_CORE_RTL[2:],
    "rtl/training/training_fit_top.sv",
]

BASE_INPUTS = [
    "README.md",
    "SPEC.md",
    "docs/architecture/phase2b-fit-memory-plan.md",
    "docs/architecture/phase2b-training-simulation.md",
    "release-gates.json",
    PRODUCER,
    "tools/evidence.py",
    "tools/toolchain_doctor.py",
    LOCK_PATH,
    CONTRACT,
]
GATE_INPUTS: dict[str, list[str]] = {
    "train-fit-lint-ecp5": [*BASE_INPUTS, *FIT_TOP_RTL],
    "train-fit-sim-ecp5": [
        *BASE_INPUTS,
        CORPUS,
        "tools/check_training_trace.py",
        *FIT_CORE_RTL,
        "sim/training_fit_tb.cpp",
    ],
    "train-fit-synth-ecp5": [*BASE_INPUTS, *FIT_TOP_RTL],
    "train-fit-pnr-ecp5": [*BASE_INPUTS, LPF, *FIT_TOP_RTL],
}


class GateError(RuntimeError):
    """A Phase 2B-fit command or measured acceptance check failed."""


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
    for name in ("python3", "cc", "verilator", "yosys", "nextpnr-ecp5"):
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
    groups = {
        "cc": "common",
        "python3": "common",
        "verilator": "common",
        "yosys": "common",
        "nextpnr-ecp5": "ecp5",
    }
    identities: dict[str, dict[str, Any]] = {}
    for name in names:
        identity = toolchain_doctor.inspect_tool(name, groups[name])
        if identity.get("available") is not True or not identity.get("binary_sha256"):
            raise GateError(f"required tool identity is unavailable: {name}")
        identities[name] = identity
    return identities


def verilator_lint(executable: str) -> list[str]:
    return [
        executable,
        "--lint-only",
        "--timing",
        "-Wall",
        *REVIEWED_VERILATOR_WARNINGS,
        "--top-module",
        TARGET_TOP,
        *FIT_TOP_RTL,
    ]


def verilator_build(executable: str, output_directory: str) -> list[str]:
    return [
        executable,
        "--cc",
        "--exe",
        "--build",
        "--timing",
        "-O3",
        "-Wall",
        *REVIEWED_VERILATOR_WARNINGS,
        "--top-module",
        SIM_TOP,
        "--Mdir",
        output_directory,
        *FIT_CORE_RTL,
        "sim/training_fit_tb.cpp",
        "-CFLAGS",
        "-O3 -std=c++17",
        "-MAKEFLAGS",
        "OPT_FAST=-O3",
    ]


def yosys_synth(executable: str, design: str, log: str) -> list[str]:
    script = (
        f"read_verilog -sv {' '.join(FIT_TOP_RTL)}; "
        f"synth_ecp5 -top {TARGET_TOP} -json {design}; check; stat"
    )
    return [executable, "-l", log, "-p", script]


def nextpnr_route(
    executable: str,
    design: str,
    config: str,
    report: str,
    log: str,
) -> list[str]:
    return [
        executable,
        "--85k",
        "--package",
        "CABGA381",
        "--speed",
        "6",
        "--seed",
        "1",
        "--freq",
        "25",
        "--router",
        "router1",
        "--json",
        design,
        "--lpf",
        LPF,
        "--textcfg",
        config,
        "--report",
        report,
        "--log",
        log,
    ]


def contract_hashes() -> dict[int, str]:
    try:
        contract = evidence.read_json(ROOT / CONTRACT)
        measured = {
            1: contract["stop_after_1"]["events"][-1]["state_hash"],
            32: contract["short_run"]["events"][-1]["state_hash"],
        }
    except (KeyError, IndexError, TypeError) as exc:
        raise GateError(f"cannot read pinned training hashes: {exc}") from exc
    if measured != EXPECTED_HASHES:
        raise GateError(f"pinned training hashes changed: {measured}")
    return measured


def common_metrics(measurement_class: str) -> dict[str, Any]:
    return {
        "required_final_state_hashes": {
            str(key): value for key, value in contract_hashes().items()
        },
        "contract_sha256": evidence.sha256(ROOT / CONTRACT),
        "physical_board": False,
        "synthetic_constraints": True,
        "measurement_class": measurement_class,
    }


def working_set_metrics() -> dict[str, int]:
    return {
        "state_bytes": 156_992,
        "activation_work_bytes": 49_152,
        "enumerated_measured_bytes": 206_144,
        "enumerated_bound_bytes": 212_736,
        "enumerated_headroom_bytes": 6_592,
        "dataset_index_bytes": 96_227,
        "array_register_bytes": 105,
        "logical_grand_total_bytes": 302_476,
    }


def required_lines(log: Path, prefix: str, count: int) -> list[str]:
    lines = [
        line.strip()
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
        if prefix in line
    ]
    if len(lines) != count:
        raise GateError(f"expected {count} {prefix!r} lines, found {len(lines)}")
    return lines


def parse_cycles(lines: list[str]) -> dict[str, int]:
    values: dict[str, int] = {}
    pattern = re.compile(
        r"mode=(deterministic|randomized) stop_after=(1|32)"
        r".*?\s+cycles=([0-9]+)(?:\s|$)"
    )
    for line in lines:
        match = pattern.search(line)
        if match is None:
            raise GateError(f"cannot parse fit cycle count from {line!r}")
        values[f"stop{match.group(2)}_{match.group(1)}"] = int(match.group(3))
    if len(values) != 4:
        raise GateError(f"fit cycle counts are incomplete: {values}")
    return values


def cell_entries(path: Path) -> dict[str, dict[str, Any]]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        cells = document["modules"][TARGET_TOP]["cells"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GateError(f"cannot inspect synthesized fit netlist {path}: {exc}") from exc
    if not isinstance(cells, dict):
        raise GateError(f"{path}: synthesized cells are malformed")
    return cells


def synthesis_metrics(path: Path) -> dict[str, Any]:
    cells = cell_entries(path)
    counts = collections.Counter(cell.get("type") for cell in cells.values())
    if counts["DP16KD"] != 157 or counts["MULT18X18D"] != 5:
        raise GateError(
            "training hard-block counts changed: "
            f"DP16KD={counts['DP16KD']} MULT18X18D={counts['MULT18X18D']}"
        )

    ebr_names = [name for name, cell in cells.items() if cell.get("type") == "DP16KD"]
    regions = {
        "state": sum(name.startswith("core.state_store.") for name in ebr_names),
        "scratch": sum(name.startswith("core.scratch_store.") for name in ebr_names),
        "dataset": sum(
            name.startswith("core.dataset.length_tokenizer_store.")
            or name.startswith("core.dataset.order_store.")
            for name in ebr_names
        ),
    }
    regions["shared_arithmetic_observer"] = len(ebr_names) - sum(regions.values())
    expected_regions = {
        "state": 80,
        "scratch": 24,
        "dataset": 48,
        "shared_arithmetic_observer": 5,
    }
    if regions != expected_regions:
        raise GateError(f"training EBR region map changed: {regions}")

    for name in ebr_names:
        parameters = cells[name].get("parameters")
        init_values = (
            [value for key, value in parameters.items() if key.startswith("INITVAL_")]
            if isinstance(parameters, dict)
            else []
        )
        if len(init_values) != 64 or any(
            not isinstance(value, str) or set(value) - {"0"}
            for value in init_values
        ):
            raise GateError(f"runtime training EBR contains initialized payload: {name}")

    unwanted = {
        cell_type: count
        for cell_type, count in counts.items()
        if isinstance(cell_type, str)
        and (cell_type.startswith("$mem") or cell_type.startswith("$mul"))
    }
    if unwanted:
        raise GateError(f"unmapped training memories or multiplies remain: {unwanted}")
    if counts["DPR16X4C"] or counts["TRELLIS_DPR16X4"]:
        raise GateError("training storage fell back to distributed RAM")

    carry_lut4 = 2 * counts["CCU2C"]
    return {
        **common_metrics("scheduled-config-c-fit-synthesis"),
        **working_set_metrics(),
        "synthesized_cells": sum(counts.values()),
        "logic_lut4": counts["LUT4"],
        "carry_lut4": carry_lut4,
        "lut4_before_packing": counts["LUT4"] + carry_lut4,
        "registers": counts["TRELLIS_FF"],
        "dp16kd": counts["DP16KD"],
        "mult18x18d": counts["MULT18X18D"],
        "ebr_regions": regions,
        "runtime_ebr_initialized_payload_bits": 0,
        "distributed_ram": 0,
        "unmapped_memory_or_multiply": 0,
    }


def router_progress(line: str) -> tuple[int, int] | None:
    fields = line.split("|")
    if len(fields) < 5:
        return None
    match = re.fullmatch(r"\s*Info:\s*([0-9]+)\s*", fields[0])
    if match is None:
        return None
    try:
        return int(match.group(1)), int(fields[3].strip())
    except ValueError:
        return None


def routed_metrics(report_path: Path, log_path: Path) -> dict[str, Any]:
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        utilization = report["utilization"]
        fmax_entries = report["fmax"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GateError(f"cannot inspect fit routing report {report_path}: {exc}") from exc
    if not isinstance(fmax_entries, dict) or not fmax_entries:
        raise GateError(f"{report_path}: no constrained clock result")
    achieved = min(float(clock["achieved"]) for clock in fmax_entries.values())
    constrained = max(float(clock["constraint"]) for clock in fmax_entries.values())
    names = {
        "placed_lut4": "TRELLIS_COMB",
        "placed_ff": "TRELLIS_FF",
        "placed_dp16kd": "DP16KD",
        "placed_mult18x18d": "MULT18X18D",
        "placed_io": "TRELLIS_IO",
    }
    measured = {label: int(utilization[name]["used"]) for label, name in names.items()}
    available = int(utilization["TRELLIS_COMB"]["available"])
    if measured["placed_lut4"] > available:
        raise GateError("placed training logic exceeds device capacity")
    if measured["placed_dp16kd"] != 157 or measured["placed_mult18x18d"] != 5:
        raise GateError(f"routed training hard-block counts changed: {measured}")
    if measured["placed_io"] != 6:
        raise GateError(f"synthetic fit target must route exactly six IOs: {measured}")
    if achieved < 25.0 or constrained < 24.99:
        raise GateError(
            f"training timing failed: achieved={achieved:.2f} MHz "
            f"constraint={constrained:.2f} MHz"
        )

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    progress = [
        value
        for line in log_text.splitlines()
        if (value := router_progress(line)) is not None
    ]
    if "Routing complete." not in log_text or not progress:
        raise GateError("router did not record a completed iteration sequence")
    iterations = max(value[0] for value in progress)
    if iterations > ROUTER_ITERATION_BUDGET:
        raise GateError(
            f"router used {iterations} iterations, budget is {ROUTER_ITERATION_BUDGET}"
        )
    return {
        **measured,
        "placed_lut4_available": available,
        "placed_lut4_free": available - measured["placed_lut4"],
        "requested_frequency_mhz": 25.0,
        "routed_fmax_mhz": round(achieved, 6),
        "router": "router1",
        "router_iterations": iterations,
        "router_full_batches": iterations // 1000,
        "router_iteration_budget": ROUTER_ITERATION_BUDGET,
        "device": "LFE5U-85F",
        "package": "CABGA381",
        "speed_grade": "6",
        "seed": 1,
        "constraint_file": LPF,
        "physical_board": False,
        "synthetic_constraints": True,
        "measurement_class": "scheduled-config-c-synthetic-device-fit",
    }


def plan_for(
    gate: str,
    tools: dict[str, dict[str, Any]],
    *,
    artifact_root: str = RELEASE_ARTIFACT_ROOT,
    log_root: str = RELEASE_LOG_ROOT,
) -> GatePlan:
    verilator = str(tools.get("verilator", {}).get("path", "verilator"))
    compiler = str(tools.get("cc", {}).get("path", "cc"))
    python = str(tools.get("python3", {}).get("path", "python3"))
    yosys = str(tools.get("yosys", {}).get("path", "yosys"))
    pnr = str(tools.get("nextpnr-ecp5", {}).get("path", "nextpnr-ecp5"))
    evidence_log = f"{log_root}/{gate}.log"

    if gate == "train-fit-lint-ecp5":
        return GatePlan(
            [verilator_lint(verilator)],
            [evidence_log],
            lambda _: {
                **common_metrics("scheduled-config-c-fit-lint"),
                "top": TARGET_TOP,
                "rtl_sources": len(FIT_TOP_RTL),
            },
        )

    if gate == "train-fit-sim-ecp5":
        directory = f"{artifact_root}/{gate}"
        model_directory = f"{directory}/model"
        binary = f"{model_directory}/V{SIM_TOP}"
        traces = {
            (1, "deterministic"): f"{directory}/stop1-deterministic.tsv",
            (1, "randomized"): f"{directory}/stop1-randomized.tsv",
            (32, "deterministic"): f"{directory}/stop32-deterministic.tsv",
            (32, "randomized"): f"{directory}/stop32-randomized.tsv",
        }
        checker = [python, "tools/check_training_trace.py", "--contract", CONTRACT]
        commands: list[list[str]] = [
            [compiler, "--version"],
            verilator_build(verilator, model_directory),
            [binary, "--check-stop-after-guard"],
        ]
        for stop_after in (1, 32):
            for mode in ("deterministic", "randomized"):
                trace = traces[(stop_after, mode)]
                commands.extend(
                    [
                        [binary, CORPUS, str(stop_after), mode, trace],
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

        def simulation_metrics(log_path: Path) -> dict[str, Any]:
            guard = required_lines(log_path, "TRAINING_FIT_GUARD=PASS", 1)
            acceptance = required_lines(log_path, "TRAINING_FIT=PASS", 4)
            trace_lines = required_lines(log_path, "TRAINING_TRACE=PASS", 6)
            stall = required_lines(log_path, "TRAINING_STALL_EQ=PASS", 2)
            cycle_counts = parse_cycles(acceptance)
            for stop_after in (1, 32):
                if cycle_counts[f"stop{stop_after}_deterministic"] == cycle_counts[
                    f"stop{stop_after}_randomized"
                ]:
                    raise GateError(
                        "randomized-stall and deterministic fit cycle counts match"
                    )
            observed = {
                int(stop): value
                for stop, value in re.findall(
                    r"stop_after=(1|32).*final_state_hash=([0-9a-f]{16})",
                    "\n".join(trace_lines),
                )
            }
            if observed != EXPECTED_HASHES:
                raise GateError(f"fit final state hashes changed: {observed}")
            trace_metrics: dict[str, Any] = {}
            for stop_after in (1, 32):
                deterministic = ROOT / traces[(stop_after, "deterministic")]
                randomized = ROOT / traces[(stop_after, "randomized")]
                if deterministic.read_bytes() != randomized.read_bytes():
                    raise GateError(
                        f"stop_after={stop_after} fit traces differ across stall modes"
                    )
                digest = evidence.sha256(deterministic)
                if digest != EXPECTED_TRACE_SHA256[stop_after]:
                    raise GateError(
                        f"stop_after={stop_after} fit trace SHA changed: {digest}"
                    )
                trace_metrics[str(stop_after)] = {
                    "events": 4 + 3 * stop_after,
                    "bytes": deterministic.stat().st_size,
                    "sha256": digest,
                }
            return {
                **common_metrics("scheduled-config-c-fit-rtl-simulation"),
                "acceptance": [*guard, *acceptance, *stall],
                "observed_final_state_hashes": {
                    str(key): value for key, value in observed.items()
                },
                "cycle_counts": cycle_counts,
                "traces": trace_metrics,
                "stall_modes": ["deterministic", "randomized"],
                "stop_after_guard": {
                    "rejected": [0, 33, 63],
                    "accepted_boundary": 32,
                },
            }

        return GatePlan(
            commands,
            [evidence_log, *traces.values()],
            simulation_metrics,
        )

    if gate == "train-fit-synth-ecp5":
        directory = f"{artifact_root}/{gate}"
        design = f"{directory}/design.json"
        yosys_log = f"{directory}/yosys.log"
        return GatePlan(
            [yosys_synth(yosys, design, yosys_log)],
            [evidence_log, design, yosys_log],
            lambda _: synthesis_metrics(ROOT / design),
        )

    if gate == "train-fit-pnr-ecp5":
        directory = f"{artifact_root}/{gate}"
        design = f"{directory}/design.json"
        config = f"{directory}/design.config"
        report = f"{directory}/report.json"
        yosys_log = f"{directory}/yosys.log"
        pnr_log = f"{directory}/nextpnr.log"
        commands = [
            yosys_synth(yosys, design, yosys_log),
            nextpnr_route(pnr, design, config, report, pnr_log),
        ]

        def pnr_metrics(_: Path) -> dict[str, Any]:
            return {
                **synthesis_metrics(ROOT / design),
                **routed_metrics(ROOT / report, ROOT / pnr_log),
            }

        return GatePlan(
            commands,
            [evidence_log, design, config, report, yosys_log, pnr_log],
            pnr_metrics,
        )

    raise GateError(f"unsupported Phase 2B-fit gate: {gate}")


def prepare_gate_outputs(
    gate: str,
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
    directory = artifact_root / gate
    if directory.exists():
        shutil.rmtree(directory)


def run_router_command(
    argv: list[str],
    stream: TextIO,
    environment: dict[str, str],
) -> int:
    process = subprocess.Popen(
        argv,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=environment,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is None:
        process.kill()
        raise GateError("cannot monitor router output")
    recent_progress: list[str] = []
    budget_exceeded = False
    for line in process.stdout:
        stream.write(line)
        stream.flush()
        progress = router_progress(line)
        if progress is None:
            continue
        recent_progress.append(line.strip())
        recent_progress = recent_progress[-8:]
        iterations, remaining = progress
        if iterations >= ROUTER_ITERATION_BUDGET and remaining > 0:
            budget_exceeded = True
            process.terminate()
            break
    if budget_exceeded:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        curve = "; ".join(recent_progress)
        raise GateError(
            f"router exceeded {ROUTER_ITERATION_BUDGET} iterations; "
            f"last progress: {curve}"
        )
    return process.wait()


def run_commands(commands: list[list[str]], log_path: Path) -> list[dict[str, Any]]:
    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    recorded: list[dict[str, Any]] = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        for index, argv in enumerate(commands, 1):
            stream.write(f"COMMAND[{index}]={json.dumps(argv)}\n")
            stream.flush()
            if Path(argv[0]).name == "nextpnr-ecp5":
                exit_code = run_router_command(argv, stream, environment)
            else:
                completed = subprocess.run(
                    argv,
                    cwd=ROOT,
                    check=False,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    text=True,
                )
                exit_code = completed.returncode
            recorded.append({"argv": argv, "cwd": ".", "exit_code": exit_code})
            if exit_code != 0:
                raise GateError(
                    f"command {index} failed with exit {exit_code}; "
                    f"see {log_path.relative_to(ROOT)}"
                )
    return recorded


def ensure_outputs(paths: list[str]) -> None:
    for relative in paths:
        path = ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise GateError(f"missing or empty gate output: {relative}")


def run_gate(gate: str, development: bool) -> Path | None:
    config = evidence.load_config(ROOT)
    policy = config["leaf_gates"].get(gate)
    if not isinstance(policy, dict) or policy.get("producer") != PRODUCER:
        raise GateError(f"{gate}: release policy does not name {PRODUCER}")
    expected_inputs = unique(GATE_INPUTS[gate])
    if unique(policy["required_inputs"]) != expected_inputs:
        raise GateError(f"{gate}: producer and release policy input lists differ")

    evidence_directory = ROOT.joinpath(
        *evidence.relative_path(config["evidence_directory"]).parts
    )
    record_path = evidence_directory / f"{gate}.json"
    artifact_root_relative = (
        DEVELOPMENT_ARTIFACT_ROOT if development else RELEASE_ARTIFACT_ROOT
    )
    log_root_relative = DEVELOPMENT_LOG_ROOT if development else RELEASE_LOG_ROOT
    artifact_root = ROOT.joinpath(*Path(artifact_root_relative).parts)
    log_path = ROOT.joinpath(*Path(log_root_relative).parts, f"{gate}.log")
    prepare_gate_outputs(
        gate,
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
    release_plan = plan_for(gate, identities)
    if unique(policy["required_outputs"]) != unique(release_plan.outputs):
        raise GateError(f"{gate}: producer and release policy output lists differ")
    plan = (
        plan_for(
            gate,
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
            f"{gate}: DEVELOPMENT=PASS wall={wall_time:.3f}s "
            "evidence=NOT_RECORDED physical_board=NO"
        )
        return None

    try:
        commit_after, tree_after = evidence.repository_state(ROOT, require_clean=True)
    except evidence.EvidenceError as exc:
        raise GateError(f"{gate}: working tree changed during gate: {exc}") from exc
    if commit_after != commit or tree_after != tree:
        raise GateError(f"{gate}: source commit or clean-tree state changed during gate")
    if evidence.hash_files(ROOT, expected_inputs) != inputs_before:
        raise GateError(f"{gate}: a hashed input changed during gate")

    outputs = {
        relative: evidence.sha256(ROOT / relative)
        for relative in unique(plan.outputs)
    }
    record = {
        "schema": evidence.EVIDENCE_SCHEMA,
        "gate": gate,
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
    evidence.assert_record(ROOT, gate, config, commit, tree)
    print(f"{gate}: EVIDENCE=PASS path={record_path.relative_to(ROOT)}")
    return record_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--development",
        action="store_true",
        help="run real Phase 2B-fit commands without creating PASS evidence",
    )
    parser.add_argument("gate", choices=[*GATE_ORDER, "all"])
    arguments = parser.parse_args(argv)
    gates = GATE_ORDER if arguments.gate == "all" else [arguments.gate]
    try:
        configure_pinned_tool_environment()
        for gate in gates:
            run_gate(gate, arguments.development)
    except (GateError, evidence.EvidenceError, OSError) as exc:
        print(f"PHASE2B_FIT_GATE_ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
