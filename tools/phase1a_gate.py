#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run Phase 1A implementation gates and optionally record release evidence.

The public Make gate names remain evidence-only assertions.  This producer is
the separate, explicit operation which builds and tests the RTL.  Its default
mode requires a clean committed tree and writes commit-bound evidence.  The
``--development`` mode runs the identical commands on a dirty tree in an
isolated artifact directory; it neither writes nor modifies release evidence.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    from tools import evidence, toolchain_doctor
except ModuleNotFoundError:  # Direct execution as tools/phase1a_gate.py.
    import evidence  # type: ignore[no-redef]
    import toolchain_doctor  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
PRODUCER = "tools/phase1a_gate.py"
LOCK_PATH = "toolchain/ice40-homebrew-arm64.lock.json"
RELEASE_ARTIFACT_ROOT = "build/phase1a"
DEVELOPMENT_ARTIFACT_ROOT = "build/development/phase1a"
RELEASE_LOG_ROOT = "build/evidence"
DEVELOPMENT_LOG_ROOT = "build/development/evidence/phase1a"
PCF = "constraints/icebreaker-v1.1a.pcf"
CANONICAL_MODEL = "model/uniform-f12.mgwi"
CORRUPT_MODEL = "tests/fixtures/uniform-f12-corrupt.mgwi"
MALFORMED_MODEL = "tests/fixtures/uniform-f12-malformed.mgwi"
CANONICAL_OUTPUT = "expected_output.txt"
CORRUPT_OUTPUT = "reference/expected_corrupt_output.txt"
MALFORMED_OUTPUT = "reference/expected_malformed_output.txt"

COMMON_ARITH = [
    "rtl/common/limb_mul16.sv",
    "rtl/common/limb_scratch_ram.sv",
    "rtl/common/wide_mul_serial.sv",
    "rtl/common/reciprocal_divider.sv",
    "rtl/common/wide_register_file.sv",
    "rtl/common/fixed_math_engine.sv",
    "rtl/common/fnv1a_byte.sv",
]
SCHEDULER_RTL = [
    *COMMON_ARITH,
    "rtl/common/wide_alu_serial.sv",
    "rtl/common/word64_memory_port.sv",
    "rtl/common/format_string_rom.sv",
    "rtl/common/inference_formatter.sv",
    "rtl/common/transformer_scheduler.sv",
]
CORE_RTL = [
    "rtl/common/mgwi_loader.sv",
    "rtl/common/rtl_error_formatter.sv",
    *SCHEDULER_RTL,
    "rtl/common/microgpt_core.sv",
]
SIM_MEMORY = ["rtl/memory/rv_mem16_model.sv"]
TRANSPORT_RTL = [
    "rtl/ice40/chunk_buffer_ebr.sv",
    "rtl/ice40/slip_frame_tx.sv",
    "rtl/ice40/framed_uart_transport.sv",
]
UART_RTL = [
    "rtl/ice40/uart_rx_8n1.sv",
    "rtl/ice40/uart_tx_8n1.sv",
]
BOARD_RTL = [
    *CORE_RTL,
    "rtl/ice40/reset_synchronizer.sv",
    "rtl/ice40/spram16_adapter.sv",
    *UART_RTL,
    *TRANSPORT_RTL,
    "rtl/ice40/icebreaker_top.sv",
]
FIT_RTL = [
    "rtl/common/mgwi_loader.sv",
    *COMMON_ARITH,
    "rtl/ice40/reset_synchronizer.sv",
    "rtl/ice40/spram16_adapter.sv",
    "rtl/ice40/fit_probe_top.sv",
]

BASE_INPUTS = [
    "release-gates.json",
    PRODUCER,
    "tools/evidence.py",
    "tools/toolchain_doctor.py",
    LOCK_PATH,
]
GATE_INPUTS: dict[str, list[str]] = {
    "lint": [
        *BASE_INPUTS,
        *CORE_RTL,
        *SIM_MEMORY,
        *TRANSPORT_RTL,
        *UART_RTL,
        "sim/core_top.sv",
        "sim/uart_phy_top.sv",
    ],
    "sim-primitives": [
        *BASE_INPUTS,
        *COMMON_ARITH,
        "rtl/common/integer_primitives.sv",
        "sim/primitives_top.sv",
        "sim/primitives_tb.cpp",
        "reference/vectors.txt",
        "tests/vectors/packed_mul.txt",
        "tests/vectors/integer_ops.txt",
    ],
    "sim-loader": [
        *BASE_INPUTS,
        "rtl/common/mgwi_loader.sv",
        "rtl/common/rtl_error_formatter.sv",
        *SIM_MEMORY,
        *TRANSPORT_RTL,
        *UART_RTL,
        "sim/loader_stage_top.sv",
        "sim/loader_tb.cpp",
        "sim/transport_tb.cpp",
        "sim/uart_phy_top.sv",
        "sim/uart_tb.cpp",
        CANONICAL_MODEL,
        CORRUPT_MODEL,
        MALFORMED_MODEL,
    ],
    "fit-probe-ice40": [*BASE_INPUTS, *FIT_RTL, PCF],
    "sim-trace": [
        *BASE_INPUTS,
        *SCHEDULER_RTL,
        *SIM_MEMORY,
        "sim/scheduler_top.sv",
        "sim/scheduler_tb.cpp",
        CANONICAL_MODEL,
        "reference/trace.txt",
        CANONICAL_OUTPUT,
    ],
    "sim-positive": [
        *BASE_INPUTS,
        *CORE_RTL,
        *SIM_MEMORY,
        *TRANSPORT_RTL,
        "sim/transport_core_top.sv",
        "sim/transport_core_tb.cpp",
        CANONICAL_MODEL,
        CANONICAL_OUTPUT,
    ],
    "sim-negative": [
        *BASE_INPUTS,
        *CORE_RTL,
        *SIM_MEMORY,
        *TRANSPORT_RTL,
        "sim/transport_core_top.sv",
        "sim/transport_core_tb.cpp",
        CORRUPT_MODEL,
        MALFORMED_MODEL,
        CORRUPT_OUTPUT,
        MALFORMED_OUTPUT,
    ],
    "synth-ice40": [*BASE_INPUTS, *BOARD_RTL],
    "pnr-ice40": [*BASE_INPUTS, *BOARD_RTL, PCF],
    "bitstream-ice40": [*BASE_INPUTS, *BOARD_RTL, PCF],
}

GATE_ORDER = [
    "lint",
    "sim-primitives",
    "sim-loader",
    "fit-probe-ice40",
    "sim-trace",
    "sim-positive",
    "sim-negative",
    "synth-ice40",
    "pnr-ice40",
    "bitstream-ice40",
]


class GateError(RuntimeError):
    """A Phase 1A producer command or measured acceptance check failed."""


@dataclass
class GatePlan:
    commands: list[list[str]]
    outputs: list[str]
    evaluate: Callable[[Path], dict[str, Any]]


def unique(paths: list[str]) -> list[str]:
    return sorted(set(paths))


def resolved_tools(names: list[str]) -> dict[str, dict[str, Any]]:
    groups = {
        "verilator": "common",
        "yosys": "common",
        "nextpnr-ice40": "ice40",
        "icepack": "ice40",
    }
    identities: dict[str, dict[str, Any]] = {}
    for name in names:
        identity = toolchain_doctor.inspect_tool(name, groups[name])
        if identity.get("available") is not True or not identity.get("binary_sha256"):
            raise GateError(f"required tool identity is unavailable: {name}")
        identities[name] = identity
    return identities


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
        "-O3",
        "-Wall",
        "-Werror-WIDTH",
        "--top-module",
        top,
        "--Mdir",
        output_directory,
        *sources,
        testbench,
        "-CFLAGS",
        "-O3",
    ]


def verilator_lint(executable: str, top: str, sources: list[str]) -> list[str]:
    return [
        executable,
        "--lint-only",
        "--timing",
        "-Wall",
        "-Werror-WIDTH",
        "--top-module",
        top,
        *sources,
    ]


def yosys_synth(
    executable: str,
    top: str,
    sources: list[str],
    json_output: str,
    log_output: str,
) -> list[str]:
    script = (
        f"read_verilog -sv {' '.join(sources)}; "
        "synth_ice40 -device u -spram -dsp -abc2 -dffe_min_ce_use 2 "
        f"-top {top} -json {json_output}; check; stat"
    )
    return [executable, "-l", log_output, "-p", script]


def nextpnr(
    executable: str,
    design_json: str,
    asc_output: str,
    report_output: str,
    log_output: str,
) -> list[str]:
    return [
        executable,
        "--up5k",
        "--package",
        "sg48",
        "--seed",
        "1",
        "--freq",
        "12",
        "--json",
        design_json,
        "--pcf",
        PCF,
        "--asc",
        asc_output,
        "--report",
        report_output,
        "--log",
        log_output,
    ]


def pass_lines(log_path: Path, prefix: str, count: int = 1) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if prefix in line]
    if len(lines) != count:
        raise GateError(f"expected {count} {prefix!r} line(s), found {len(lines)}")
    return lines


def require_tokens(line: str, tokens: list[str]) -> None:
    missing = [token for token in tokens if token not in line]
    if missing:
        raise GateError(f"acceptance line omits {missing}: {line}")


def simulation_metrics(
    prefix: str,
    count: int = 1,
    required_tokens: list[str] | None = None,
) -> Callable[[Path], dict[str, Any]]:
    def evaluate(log_path: Path) -> dict[str, Any]:
        lines = pass_lines(log_path, prefix, count)
        if required_tokens:
            for token in required_tokens:
                if not any(token in line for line in lines):
                    raise GateError(f"{prefix} output omits required token {token!r}")
        return {"acceptance": lines}

    return evaluate


def cell_counts(path: Path, top: str) -> collections.Counter[str]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        cells = document["modules"][top]["cells"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GateError(f"cannot inspect synthesized netlist {path}: {exc}") from exc
    if not isinstance(cells, dict):
        raise GateError(f"{path}: synthesized cells are malformed")
    return collections.Counter(cell.get("type") for cell in cells.values())


def synthesis_metrics(path: Path, top: str, expected_ebr: int) -> dict[str, Any]:
    counts = cell_counts(path, top)
    expectations = {
        "SB_SPRAM256KA": 2,
        "SB_MAC16": 1,
        "SB_RAM40_4K": expected_ebr,
    }
    for cell_type, expected_count in expectations.items():
        if counts[cell_type] != expected_count:
            raise GateError(
                f"{top}: {cell_type}={counts[cell_type]}, expected {expected_count}"
            )
    unwanted = {
        cell_type: count
        for cell_type, count in counts.items()
        if isinstance(cell_type, str) and cell_type.startswith("$mem")
    }
    if unwanted:
        raise GateError(f"{top}: unmapped memories remain: {unwanted}")
    if counts["SB_LUT4"] > 5280:
        raise GateError(f"{top}: synthesized LUT4 count exceeds UP5K: {counts['SB_LUT4']}")
    return {
        "synthesized_cells": sum(counts.values()),
        "lut4": counts["SB_LUT4"],
        "carry": counts["SB_CARRY"],
        "ebr": counts["SB_RAM40_4K"],
        "spram": counts["SB_SPRAM256KA"],
        "dsp": counts["SB_MAC16"],
    }


def routed_metrics(path: Path, maximum_lcs: int) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        utilization = report["utilization"]
        fmax_entries = report["fmax"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GateError(f"cannot inspect nextpnr report {path}: {exc}") from exc
    if not isinstance(fmax_entries, dict) or not fmax_entries:
        raise GateError(f"{path}: no constrained clock result")
    achieved = min(float(clock["achieved"]) for clock in fmax_entries.values())
    constrained = max(float(clock["constraint"]) for clock in fmax_entries.values())
    resource_names = {
        "logic_cells": "ICESTORM_LC",
        "ebr": "ICESTORM_RAM",
        "spram": "ICESTORM_SPRAM",
        "dsp": "ICESTORM_DSP",
        "io": "SB_IO",
        "global_buffers": "SB_GB",
    }
    measured = {
        label: int(utilization[name]["used"])
        for label, name in resource_names.items()
    }
    if measured["logic_cells"] > maximum_lcs:
        raise GateError(
            f"placed logic cells {measured['logic_cells']} exceed limit {maximum_lcs}"
        )
    if achieved < 12.0 or constrained < 11.99:
        raise GateError(
            f"timing failed: achieved={achieved:.2f} MHz constraint={constrained:.2f} MHz"
        )
    return {
        **measured,
        "logic_cells_available": int(utilization["ICESTORM_LC"]["available"]),
        "logic_cells_free": int(utilization["ICESTORM_LC"]["available"])
        - measured["logic_cells"],
        "target_mhz": 12.0,
        "achieved_mhz": round(achieved, 6),
    }


def plan_for(
    gate: str,
    tools: dict[str, dict[str, Any]],
    *,
    artifact_root: str = RELEASE_ARTIFACT_ROOT,
    log_root: str = RELEASE_LOG_ROOT,
) -> GatePlan:
    verilator = tools.get("verilator", {}).get("path", "verilator")
    yosys = tools.get("yosys", {}).get("path", "yosys")
    pnr = tools.get("nextpnr-ice40", {}).get("path", "nextpnr-ice40")
    icepack = tools.get("icepack", {}).get("path", "icepack")
    evidence_log = f"{log_root}/{gate}.log"

    if gate == "lint":
        commands = [
            verilator_lint(verilator, "core_top", [*CORE_RTL, *SIM_MEMORY, "sim/core_top.sv"]),
            verilator_lint(verilator, "framed_uart_transport", TRANSPORT_RTL),
            verilator_lint(verilator, "uart_phy_top", [*UART_RTL, "sim/uart_phy_top.sv"]),
        ]
        return GatePlan(commands, [evidence_log], lambda _: {"lint_commands": 3})

    if gate == "sim-primitives":
        directory = f"{artifact_root}/sim-primitives"
        binary = f"{directory}/Vprimitives_top"
        commands = [
            verilator_build(
                verilator,
                "primitives_top",
                directory,
                [*COMMON_ARITH, "rtl/common/integer_primitives.sv", "sim/primitives_top.sv"],
                "sim/primitives_tb.cpp",
            ),
            [
                binary,
                "reference/vectors.txt",
                "tests/vectors/packed_mul.txt",
                "tests/vectors/integer_ops.txt",
            ],
        ]
        return GatePlan(
            commands,
            [evidence_log],
            simulation_metrics(
                "SIM_PRIMITIVES=PASS",
                required_tokens=["reference=11750", "packed=2268", "integer=9332"],
            ),
        )

    if gate == "sim-loader":
        loader_dir = f"{artifact_root}/sim-loader/loader"
        transport_dir = f"{artifact_root}/sim-loader/transport"
        uart_dir = f"{artifact_root}/sim-loader/uart"
        commands = [
            verilator_build(
                verilator,
                "loader_stage_top",
                loader_dir,
                [
                    "rtl/common/mgwi_loader.sv",
                    "rtl/common/rtl_error_formatter.sv",
                    *SIM_MEMORY,
                    "sim/loader_stage_top.sv",
                ],
                "sim/loader_tb.cpp",
            ),
            [f"{loader_dir}/Vloader_stage_top", CANONICAL_MODEL, CORRUPT_MODEL, MALFORMED_MODEL],
            verilator_build(
                verilator,
                "framed_uart_transport",
                transport_dir,
                TRANSPORT_RTL,
                "sim/transport_tb.cpp",
            ),
            [f"{transport_dir}/Vframed_uart_transport"],
            verilator_build(
                verilator,
                "uart_phy_top",
                uart_dir,
                [*UART_RTL, "sim/uart_phy_top.sv"],
                "sim/uart_tb.cpp",
            ),
            [f"{uart_dir}/Vuart_phy_top"],
        ]

        def loader_metrics(log_path: Path) -> dict[str, Any]:
            loader_line = pass_lines(log_path, "SIM_LOADER=PASS")[0]
            transport_line = pass_lines(log_path, "SIM_TRANSPORT=PASS")[0]
            uart_line = pass_lines(log_path, "SIM_UART=PASS")[0]
            require_tokens(loader_line, ["cases=22", "random_stalls=PASS"])
            require_tokens(transport_line, ["cases=10", "errors=5", "ebr_buffer=64"])
            require_tokens(uart_line, ["baud_divisor=104", "rx_cases=3"])
            return {"acceptance": [loader_line, transport_line, uart_line]}

        return GatePlan(commands, [evidence_log], loader_metrics)

    if gate == "sim-trace":
        directory = f"{artifact_root}/sim-trace"
        binary = f"{directory}/Vscheduler_top"
        commands = [
            verilator_build(
                verilator,
                "scheduler_top",
                directory,
                [*SCHEDULER_RTL, *SIM_MEMORY, "sim/scheduler_top.sv"],
                "sim/scheduler_tb.cpp",
            ),
            [binary, CANONICAL_MODEL, "reference/trace.txt", CANONICAL_OUTPUT],
        ]
        return GatePlan(
            commands,
            [evidence_log],
            simulation_metrics(
                "SIM_SCHEDULER=PASS",
                required_tokens=[
                    "events=69893",
                    "bytes=417",
                    "sample_hash=0f6b22da7c9b715b",
                    "logits_hash=0610f72f01c199cb",
                    "steps=122",
                ],
            ),
        )

    if gate in {"sim-positive", "sim-negative"}:
        directory = f"{artifact_root}/{gate}"
        binary = f"{directory}/Vtransport_core_top"
        commands = [
            verilator_build(
                verilator,
                "transport_core_top",
                directory,
                [
                    *CORE_RTL,
                    *SIM_MEMORY,
                    *TRANSPORT_RTL,
                    "sim/transport_core_top.sv",
                ],
                "sim/transport_core_tb.cpp",
            )
        ]
        if gate == "sim-positive":
            commands.append([binary, CANONICAL_MODEL, CANONICAL_OUTPUT, "run"])

            def positive_metrics(log_path: Path) -> dict[str, Any]:
                line = pass_lines(log_path, "SIM_TRANSPORT_CORE=PASS")[0]
                require_tokens(
                    line,
                    [
                        "bytes=417",
                        "sample_hash=0f6b22da7c9b715b",
                        "logits_hash=0610f72f01c199cb",
                        "steps=122",
                    ],
                )
                return {"acceptance": [line]}

            return GatePlan(commands, [evidence_log], positive_metrics)

        commands.extend(
            [
                [binary, CORRUPT_MODEL, CORRUPT_OUTPUT, "run"],
                [binary, MALFORMED_MODEL, MALFORMED_OUTPUT, "no-run"],
            ]
        )

        def negative_metrics(log_path: Path) -> dict[str, Any]:
            lines = pass_lines(log_path, "SIM_TRANSPORT_CORE=PASS", 2)
            corrupt = next((line for line in lines if "logits_hash=b10c3a08150e95c6" in line), None)
            malformed = next((line for line in lines if "error=0a" in line), None)
            if corrupt is None or malformed is None:
                raise GateError(f"negative acceptance lines are incomplete: {lines}")
            require_tokens(
                corrupt,
                ["bytes=417", "sample_hash=0f6b22da7c9b715b", "steps=122"],
            )
            require_tokens(malformed, ["bytes=13", "error=0a"])
            return {"acceptance": lines}

        return GatePlan(commands, [evidence_log], negative_metrics)

    if gate == "fit-probe-ice40":
        directory = f"{artifact_root}/fit-probe"
        design = f"{directory}/design.json"
        asc = f"{directory}/design.asc"
        report = f"{directory}/report.json"
        yosys_log = f"{directory}/yosys.log"
        pnr_log = f"{directory}/nextpnr.log"
        commands = [
            yosys_synth(yosys, "fit_probe_top", FIT_RTL, design, yosys_log),
            nextpnr(pnr, design, asc, report, pnr_log),
        ]

        def fit_metrics(_: Path) -> dict[str, Any]:
            return {
                **synthesis_metrics(ROOT / design, "fit_probe_top", 14),
                **routed_metrics(ROOT / report, 2112),
                "warning_threshold_lcs": 2112,
            }

        return GatePlan(
            commands,
            [evidence_log, design, asc, report, yosys_log, pnr_log],
            fit_metrics,
        )

    if gate == "synth-ice40":
        directory = f"{artifact_root}/synth"
        design = f"{directory}/design.json"
        yosys_log = f"{directory}/yosys.log"
        commands = [yosys_synth(yosys, "icebreaker_top", BOARD_RTL, design, yosys_log)]
        return GatePlan(
            commands,
            [evidence_log, design, yosys_log],
            lambda _: synthesis_metrics(ROOT / design, "icebreaker_top", 20),
        )

    if gate == "pnr-ice40":
        directory = f"{artifact_root}/pnr"
        design = f"{directory}/design.json"
        asc = f"{directory}/design.asc"
        report = f"{directory}/report.json"
        yosys_log = f"{directory}/yosys.log"
        pnr_log = f"{directory}/nextpnr.log"
        commands = [
            yosys_synth(yosys, "icebreaker_top", BOARD_RTL, design, yosys_log),
            nextpnr(pnr, design, asc, report, pnr_log),
        ]

        def pnr_metrics(_: Path) -> dict[str, Any]:
            return {
                **synthesis_metrics(ROOT / design, "icebreaker_top", 20),
                **routed_metrics(ROOT / report, 5280),
                "device": "iCE40UP5K",
                "package": "sg48",
                "board": "iCEBreaker v1.1a",
                "seed": 1,
            }

        return GatePlan(
            commands,
            [evidence_log, design, asc, report, yosys_log, pnr_log],
            pnr_metrics,
        )

    if gate == "bitstream-ice40":
        commands: list[list[str]] = []
        outputs = [evidence_log]
        reports: list[str] = []
        binaries: list[str] = []
        for variant in ("primary", "repro"):
            directory = f"{artifact_root}/bitstream/{variant}"
            design = f"{directory}/design.json"
            asc = f"{directory}/design.asc"
            report = f"{directory}/report.json"
            yosys_log = f"{directory}/yosys.log"
            pnr_log = f"{directory}/nextpnr.log"
            binary = f"{directory}/design.bin"
            commands.extend(
                [
                    yosys_synth(yosys, "icebreaker_top", BOARD_RTL, design, yosys_log),
                    nextpnr(pnr, design, asc, report, pnr_log),
                    [icepack, asc, binary],
                ]
            )
            outputs.extend([design, asc, report, yosys_log, pnr_log, binary])
            reports.append(report)
            binaries.append(binary)

        def bitstream_metrics(_: Path) -> dict[str, Any]:
            primary = ROOT / binaries[0]
            reproduction = ROOT / binaries[1]
            if primary.read_bytes() != reproduction.read_bytes():
                raise GateError("two pinned clean-flow bitstreams are not byte-identical")
            routed = [routed_metrics(ROOT / report, 5280) for report in reports]
            if routed[0]["logic_cells"] != routed[1]["logic_cells"]:
                raise GateError(f"repeated placement utilization differs: {routed}")
            return {
                **routed[0],
                "bitstream_sha256": evidence.sha256(primary),
                "reproducible_builds": 2,
                "bitstream_bytes": primary.stat().st_size,
            }

        return GatePlan(commands, outputs, bitstream_metrics)

    raise GateError(f"unsupported Phase 1A gate: {gate}")


def gate_work_directory(gate: str, artifact_root: Path) -> Path | None:
    if gate == "lint":
        return None
    return artifact_root / gate.replace("-ice40", "")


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
    directory = gate_work_directory(gate, artifact_root)
    if directory is not None and directory.exists():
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
                    f"command {index} failed with exit {completed.returncode}; see "
                    f"{log_path.relative_to(ROOT)}"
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
    if not isinstance(policy, dict):
        raise GateError(f"unknown release gate: {gate}")
    if policy.get("producer") != PRODUCER:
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

    required_tools = policy["required_tools"]
    identities = resolved_tools(required_tools)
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
            directory_index = argv.index("--Mdir") + 1
            (ROOT / argv[directory_index]).mkdir(parents=True, exist_ok=True)

    started_utc = evidence.utc_now()
    started = time.monotonic()
    commands = run_commands(plan.commands, log_path)
    ensure_outputs(plan.outputs)
    metrics = plan.evaluate(log_path)
    metrics["commands_completed"] = len(commands)
    wall_time = time.monotonic() - started
    finished_utc = evidence.utc_now()

    if development:
        print(
            f"{gate}: DEVELOPMENT=PASS wall={wall_time:.3f}s "
            "evidence=NOT_RECORDED"
        )
        return None

    clean_after = True
    try:
        commit_after, tree_after = evidence.repository_state(ROOT, require_clean=True)
    except evidence.EvidenceError:
        clean_after = False
        commit_after = tree_after = ""
    if not clean_after or commit_after != commit or tree_after != tree:
        raise GateError(f"{gate}: source commit or clean-tree state changed during gate")
    if evidence.hash_files(ROOT, expected_inputs) != inputs_before:
        raise GateError(f"{gate}: a hashed input changed during gate")

    lock_path = ROOT / LOCK_PATH
    outputs = {relative: evidence.sha256(ROOT / relative) for relative in unique(plan.outputs)}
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
        "toolchain_lock": {"path": LOCK_PATH, "sha256": evidence.sha256(lock_path)},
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
        help="run identical commands on a dirty tree without recording evidence",
    )
    parser.add_argument("gate", choices=[*GATE_ORDER, "all"])
    arguments = parser.parse_args(argv)
    gates = GATE_ORDER if arguments.gate == "all" else [arguments.gate]
    try:
        for gate in gates:
            run_gate(gate, arguments.development)
    except (GateError, evidence.EvidenceError, OSError) as exc:
        print(f"PHASE1A_GATE_ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
