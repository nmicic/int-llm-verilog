#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run Phase 2A ECP5 gates without bypassing the Phase 1A hardware order.

Development mode executes the real simulation, synthesis, place-and-route,
and packing commands in an isolated artifact directory, so it cannot create or
modify PASS evidence. Recording mode uses the ordinary clean-commit evidence
contract and additionally refuses to start until all three Phase 1A
physical-board evidence leaves pass.
"""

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
from typing import Any, Callable

try:
    from tools import evidence, toolchain_doctor
except ModuleNotFoundError:  # Direct execution as tools/phase2a_gate.py.
    import evidence  # type: ignore[no-redef]
    import toolchain_doctor  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
PRODUCER = "tools/phase2a_gate.py"
LOCK_PATH = "toolchain/ecp5-source-arm64.lock.json"
LPF = "constraints/ecp5-85f-cabga381-synthetic.lpf"
TARGET_TOP = "ecp5_top"
RELEASE_ARTIFACT_ROOT = "build/phase2a"
DEVELOPMENT_ARTIFACT_ROOT = "build/development/phase2a"
RELEASE_LOG_ROOT = "build/evidence"
DEVELOPMENT_LOG_ROOT = "build/development/evidence/phase2a"
CANONICAL_MODEL = "model/uniform-f12.mgwi"
CORRUPT_MODEL = "tests/fixtures/uniform-f12-corrupt.mgwi"
MALFORMED_MODEL = "tests/fixtures/uniform-f12-malformed.mgwi"
CANONICAL_OUTPUT = "expected_output.txt"
CORRUPT_OUTPUT = "reference/expected_corrupt_output.txt"
MALFORMED_OUTPUT = "reference/expected_malformed_output.txt"
HARDWARE_PREREQUISITES = (
    "hw-positive-ice40",
    "hw-negative-ice40",
    "hw-malformed-ice40",
)

COMMON_ARITH_TAIL = [
    "rtl/common/limb_scratch_ram.sv",
    "rtl/common/wide_mul_serial.sv",
    "rtl/common/reciprocal_divider.sv",
    "rtl/common/wide_register_file.sv",
    "rtl/common/fixed_math_engine.sv",
    "rtl/common/fnv1a_byte.sv",
]
ECP5_ARITH = ["rtl/ecp5/limb_mul16.sv", *COMMON_ARITH_TAIL]
PHASE1A_ARITH = ["rtl/common/limb_mul16.sv", *COMMON_ARITH_TAIL]
ECP5_SCHEDULER_RTL = [
    *ECP5_ARITH,
    "rtl/common/wide_alu_serial.sv",
    "rtl/common/word64_memory_port.sv",
    "rtl/common/format_string_rom.sv",
    "rtl/common/inference_formatter.sv",
    "rtl/common/transformer_scheduler.sv",
]
PHASE1A_SCHEDULER_RTL = [
    *PHASE1A_ARITH,
    "rtl/common/wide_alu_serial.sv",
    "rtl/common/word64_memory_port.sv",
    "rtl/common/format_string_rom.sv",
    "rtl/common/inference_formatter.sv",
    "rtl/common/transformer_scheduler.sv",
]
ECP5_CORE_RTL = [
    "rtl/common/mgwi_loader.sv",
    "rtl/common/rtl_error_formatter.sv",
    *ECP5_SCHEDULER_RTL,
    "rtl/common/microgpt_core.sv",
]
ECP5_MEMORY_RTL = [
    "rtl/ecp5/ecp5_ebr16_adapter.sv",
    "rtl/ecp5/ecp5_core_system.sv",
]
TRANSPORT_RTL = [
    "rtl/ice40/chunk_buffer_ebr.sv",
    "rtl/ice40/slip_frame_tx.sv",
    "rtl/ice40/framed_uart_transport.sv",
]
ECP5_UART_RTL = [
    "rtl/ecp5/ecp5_uart_rx_8n1.sv",
    "rtl/ecp5/ecp5_uart_tx_8n1.sv",
]
ECP5_BOARD_RTL = [
    *ECP5_CORE_RTL,
    *ECP5_MEMORY_RTL,
    *TRANSPORT_RTL,
    "rtl/ecp5/ecp5_reset_synchronizer.sv",
    *ECP5_UART_RTL,
    "rtl/ecp5/ecp5_top.sv",
]

BASE_INPUTS = [
    "release-gates.json",
    PRODUCER,
    "tools/evidence.py",
    "tools/toolchain_doctor.py",
    LOCK_PATH,
    "docs/architecture/phase2a-target.md",
]
GATE_INPUTS: dict[str, list[str]] = {
    "lint-ecp5": [
        *BASE_INPUTS,
        *ECP5_BOARD_RTL,
        "sim/ecp5/core_top.sv",
        "sim/ecp5/memory_adapter_top.sv",
        "sim/ecp5/transport_core_top.sv",
        "sim/ecp5/uart_phy_top.sv",
    ],
    "sim-primitives-ecp5": [
        *BASE_INPUTS,
        *ECP5_ARITH,
        "rtl/common/integer_primitives.sv",
        "sim/primitives_top.sv",
        "sim/primitives_tb.cpp",
        "reference/vectors.txt",
        "tests/vectors/packed_mul.txt",
        "tests/vectors/integer_ops.txt",
    ],
    "sim-loader-ecp5": [
        *BASE_INPUTS,
        "rtl/common/mgwi_loader.sv",
        "rtl/common/rtl_error_formatter.sv",
        "rtl/memory/rv_mem16_model.sv",
        "sim/loader_stage_top.sv",
        "sim/loader_tb.cpp",
        "rtl/ecp5/ecp5_ebr16_adapter.sv",
        "sim/ecp5/memory_adapter_top.sv",
        "sim/ecp5/memory_adapter_tb.cpp",
        *ECP5_UART_RTL,
        "sim/ecp5/uart_phy_top.sv",
        "sim/uart_tb.cpp",
        CANONICAL_MODEL,
        CORRUPT_MODEL,
        MALFORMED_MODEL,
    ],
    "sim-trace-ecp5": [
        *BASE_INPUTS,
        *ECP5_SCHEDULER_RTL,
        "rtl/ecp5/ecp5_ebr16_adapter.sv",
        "sim/ecp5/scheduler_top.sv",
        "sim/scheduler_tb.cpp",
        CANONICAL_MODEL,
        "reference/trace.txt",
        CANONICAL_OUTPUT,
    ],
    "sim-positive-ecp5": [
        *BASE_INPUTS,
        *ECP5_CORE_RTL,
        *ECP5_MEMORY_RTL,
        "sim/ecp5/core_top.sv",
        "sim/core_tb.cpp",
        CANONICAL_MODEL,
        CANONICAL_OUTPUT,
    ],
    "sim-negative-ecp5": [
        *BASE_INPUTS,
        *ECP5_CORE_RTL,
        *ECP5_MEMORY_RTL,
        "sim/ecp5/core_top.sv",
        "sim/core_tb.cpp",
        CORRUPT_MODEL,
        MALFORMED_MODEL,
        CORRUPT_OUTPUT,
        MALFORMED_OUTPUT,
    ],
    "cross-trace-ecp5": [
        *BASE_INPUTS,
        *PHASE1A_SCHEDULER_RTL,
        *ECP5_SCHEDULER_RTL,
        "rtl/memory/rv_mem16_model.sv",
        "rtl/ecp5/ecp5_ebr16_adapter.sv",
        "sim/scheduler_top.sv",
        "sim/ecp5/scheduler_top.sv",
        "sim/scheduler_tb.cpp",
        CANONICAL_MODEL,
        "reference/trace.txt",
        CANONICAL_OUTPUT,
    ],
    "synth-ecp5": [*BASE_INPUTS, *ECP5_BOARD_RTL],
    "pnr-ecp5": [*BASE_INPUTS, *ECP5_BOARD_RTL, LPF],
    "bitstream-ecp5": [*BASE_INPUTS, *ECP5_BOARD_RTL, LPF],
}
GATE_ORDER = [
    "lint-ecp5",
    "sim-primitives-ecp5",
    "sim-loader-ecp5",
    "sim-trace-ecp5",
    "sim-positive-ecp5",
    "sim-negative-ecp5",
    "cross-trace-ecp5",
    "synth-ecp5",
    "pnr-ecp5",
    "bitstream-ecp5",
]


class GateError(RuntimeError):
    """A Phase 2A command, ordering rule, or measured check failed."""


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
    paths: list[str] = []
    for name, variable in (
        ("nextpnr-ecp5", "NEXTPNR_ECP5"),
        ("ecppack", "ECPPACK"),
    ):
        identity = tools.get(name)
        path = identity.get("path") if isinstance(identity, dict) else None
        if not isinstance(path, str) or not path:
            raise GateError(f"ECP5 toolchain lock has no {name} path")
        path = str(Path(path).expanduser())
        os.environ[variable] = path
        paths.append(str(Path(path).parent))
    os.environ["PATH"] = os.pathsep.join([*paths, os.environ.get("PATH", "")])


def resolved_tools(names: list[str]) -> dict[str, dict[str, Any]]:
    groups = {
        "verilator": "common",
        "yosys": "common",
        "nextpnr-ecp5": "ecp5",
        "ecppack": "ecp5",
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
    parameters: dict[str, int] | None = None,
) -> list[str]:
    parameter_args = [
        f"-G{name}={value}" for name, value in (parameters or {}).items()
    ]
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
        *parameter_args,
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
    design: str,
    log: str,
) -> list[str]:
    script = (
        f"read_verilog -sv {' '.join(ECP5_BOARD_RTL)}; "
        f"synth_ecp5 -top {TARGET_TOP} -json {design}; check; stat"
    )
    return [executable, "-l", log, "-p", script]


def nextpnr(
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


def cell_entries(path: Path, top: str) -> dict[str, dict[str, Any]]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        cells = document["modules"][top]["cells"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise GateError(f"cannot inspect synthesized netlist {path}: {exc}") from exc
    if not isinstance(cells, dict):
        raise GateError(f"{path}: synthesized cells are malformed")
    return cells


def synthesis_metrics(path: Path, top: str = TARGET_TOP) -> dict[str, Any]:
    cells = cell_entries(path, top)
    counts = collections.Counter(cell.get("type") for cell in cells.values())
    if counts["DP16KD"] != 43:
        raise GateError(f"{top}: DP16KD={counts['DP16KD']}, expected 43")
    if counts["MULT18X18D"] != 1:
        raise GateError(f"{top}: MULT18X18D={counts['MULT18X18D']}, expected 1")

    model_ebr = sum(
        cell.get("type") == "DP16KD" and name.startswith("system.model_memory.")
        for name, cell in cells.items()
    )
    scratch_ebr = sum(
        cell.get("type") == "DP16KD" and name.startswith("system.scratch_memory.")
        for name, cell in cells.items()
    )
    if model_ebr != 16 or scratch_ebr != 16:
        raise GateError(
            f"large ECP5 stores did not map to DP16KD: "
            f"model={model_ebr} scratch={scratch_ebr}"
        )

    runtime_store_cells = [
        cell
        for name, cell in cells.items()
        if cell.get("type") == "DP16KD"
        and (
            name.startswith("system.model_memory.")
            or name.startswith("system.scratch_memory.")
        )
    ]
    for cell in runtime_store_cells:
        parameters = cell.get("parameters")
        init_values = (
            [value for name, value in parameters.items() if name.startswith("INITVAL_")]
            if isinstance(parameters, dict)
            else []
        )
        if len(init_values) != 64 or any(
            not isinstance(value, str) or set(value) - {"0"}
            for value in init_values
        ):
            raise GateError("runtime model/scratch DP16KD contains initialized payload data")

    unwanted = {
        cell_type: count
        for cell_type, count in counts.items()
        if isinstance(cell_type, str)
        and (cell_type.startswith("$mem") or cell_type.startswith("$mul"))
    }
    if unwanted:
        raise GateError(f"unmapped memories or soft multipliers remain: {unwanted}")
    if counts["DPR16X4C"] or counts["TRELLIS_DPR16X4"]:
        raise GateError("large memory adapter fell back to distributed RAM")

    return {
        "synthesized_cells": sum(counts.values()),
        "lut4": counts["LUT4"],
        "carry": counts["CCU2C"],
        "pfumx": counts["PFUMX"],
        "l6mux21": counts["L6MUX21"],
        "registers": counts["TRELLIS_FF"],
        "ebr": counts["DP16KD"],
        "model_ebr": model_ebr,
        "scratch_ebr": scratch_ebr,
        "runtime_store_initialized_payload_bits": 0,
        "dsp": counts["MULT18X18D"],
        "distributed_ram": 0,
        "unmapped_memory_or_multiply": 0,
    }


def routed_metrics(path: Path) -> dict[str, Any]:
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
    names = {
        "logic_cells": "TRELLIS_COMB",
        "registers": "TRELLIS_FF",
        "ebr": "DP16KD",
        "dsp": "MULT18X18D",
        "io": "TRELLIS_IO",
    }
    measured = {label: int(utilization[name]["used"]) for label, name in names.items()}
    available = int(utilization["TRELLIS_COMB"]["available"])
    if measured["logic_cells"] > available:
        raise GateError("placed ECP5 logic exceeds device capacity")
    if measured["ebr"] != 43 or measured["dsp"] != 1:
        raise GateError(f"routed hard-block counts changed: {measured}")
    if measured["io"] != 6:
        raise GateError(f"synthetic target must route exactly six IOs: {measured['io']}")
    if achieved < 25.0 or constrained < 24.99:
        raise GateError(
            f"timing failed: achieved={achieved:.2f} MHz "
            f"constraint={constrained:.2f} MHz"
        )
    return {
        **measured,
        "logic_cells_available": available,
        "logic_cells_free": available - measured["logic_cells"],
        "target_mhz": 25.0,
        "achieved_mhz": round(achieved, 6),
        "device": "LFE5U-85F",
        "package": "CABGA381",
        "speed_grade": "6",
        "seed": 1,
        "physical_board": False,
        "measurement_class": "local-development-device-fit",
    }


def trace_file_metrics(paths: list[Path]) -> dict[str, Any]:
    payloads = [path.read_bytes() for path in paths]
    if not payloads or any(payload != payloads[0] for payload in payloads[1:]):
        raise GateError("ordered event trace files differ")
    records = payloads[0].count(b"\n")
    if records != 69893:
        raise GateError(f"ordered event trace has {records} records, expected 69893")
    return {
        "trace_records": records,
        "trace_bytes": len(payloads[0]),
        "trace_sha256": evidence.sha256(paths[0]),
        "traces_compared": len(paths),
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
    pnr = tools.get("nextpnr-ecp5", {}).get("path", "nextpnr-ecp5")
    pack = tools.get("ecppack", {}).get("path", "ecppack")
    evidence_log = f"{log_root}/{gate}.log"

    if gate == "lint-ecp5":
        commands = [
            verilator_lint(
                verilator,
                "core_top",
                [*ECP5_CORE_RTL, *ECP5_MEMORY_RTL, "sim/ecp5/core_top.sv"],
            ),
            verilator_lint(verilator, TARGET_TOP, ECP5_BOARD_RTL),
            verilator_lint(
                verilator,
                "transport_core_top",
                [
                    *ECP5_CORE_RTL,
                    *ECP5_MEMORY_RTL,
                    *TRANSPORT_RTL,
                    "sim/ecp5/transport_core_top.sv",
                ],
            ),
            verilator_lint(
                verilator,
                "memory_adapter_top",
                [
                    "rtl/ecp5/ecp5_ebr16_adapter.sv",
                    "sim/ecp5/memory_adapter_top.sv",
                ],
            ),
        ]
        return GatePlan(commands, [evidence_log], lambda _: {"lint_commands": 4})

    if gate == "sim-primitives-ecp5":
        directory = f"{artifact_root}/sim-primitives-ecp5"
        binary = f"{directory}/Vprimitives_top"
        commands = [
            verilator_build(
                verilator,
                "primitives_top",
                directory,
                [*ECP5_ARITH, "rtl/common/integer_primitives.sv", "sim/primitives_top.sv"],
                "sim/primitives_tb.cpp",
            ),
            [
                binary,
                "reference/vectors.txt",
                "tests/vectors/packed_mul.txt",
                "tests/vectors/integer_ops.txt",
            ],
        ]

        def primitive_metrics(log: Path) -> dict[str, Any]:
            line = pass_lines(log, "SIM_PRIMITIVES=PASS")[0]
            require_tokens(line, ["reference=11750", "packed=2268", "integer=9332"])
            return {"acceptance": [line]}

        return GatePlan(commands, [evidence_log], primitive_metrics)

    if gate == "sim-loader-ecp5":
        directory = f"{artifact_root}/sim-loader-ecp5"
        loader_dir = f"{directory}/loader"
        memory0_dir = f"{directory}/memory0"
        memory2_dir = f"{directory}/memory2"
        uart_dir = f"{directory}/uart"
        memory_sources = [
            "rtl/ecp5/ecp5_ebr16_adapter.sv",
            "sim/ecp5/memory_adapter_top.sv",
        ]
        commands = [
            verilator_build(
                verilator,
                "loader_stage_top",
                loader_dir,
                [
                    "rtl/common/mgwi_loader.sv",
                    "rtl/common/rtl_error_formatter.sv",
                    "rtl/memory/rv_mem16_model.sv",
                    "sim/loader_stage_top.sv",
                ],
                "sim/loader_tb.cpp",
            ),
            [f"{loader_dir}/Vloader_stage_top", CANONICAL_MODEL, CORRUPT_MODEL, MALFORMED_MODEL],
            verilator_build(
                verilator,
                "memory_adapter_top",
                memory0_dir,
                memory_sources,
                "sim/ecp5/memory_adapter_tb.cpp",
                {"MEMORY_STALL_MODE": 0},
            ),
            [f"{memory0_dir}/Vmemory_adapter_top"],
            verilator_build(
                verilator,
                "memory_adapter_top",
                memory2_dir,
                memory_sources,
                "sim/ecp5/memory_adapter_tb.cpp",
                {"MEMORY_STALL_MODE": 2},
            ),
            [f"{memory2_dir}/Vmemory_adapter_top"],
            verilator_build(
                verilator,
                "uart_phy_top",
                uart_dir,
                [*ECP5_UART_RTL, "sim/ecp5/uart_phy_top.sv"],
                "sim/uart_tb.cpp",
            ),
            [f"{uart_dir}/Vuart_phy_top", "217"],
        ]

        def loader_metrics(log: Path) -> dict[str, Any]:
            loader = pass_lines(log, "SIM_LOADER=PASS")[0]
            memories = pass_lines(log, "SIM_ECP5_MEMORY=PASS", 2)
            uart = pass_lines(log, "SIM_UART=PASS")[0]
            require_tokens(loader, ["cases=22", "random_stalls=PASS"])
            require_tokens(uart, ["baud_divisor=217", "rx_cases=3"])
            stalls = []
            for line in memories:
                match = re.search(r"request_stalls=(\d+)", line)
                if match is None:
                    raise GateError(f"memory acceptance omits stall count: {line}")
                stalls.append(int(match.group(1)))
                require_tokens(line, ["transactions=133", "response_stalls=48"])
            if sorted(stalls)[0] != 0 or sorted(stalls)[1] <= 0:
                raise GateError(f"deterministic/random adapter stalls not covered: {stalls}")
            return {"acceptance": [loader, *memories, uart], "request_stalls": stalls}

        return GatePlan(commands, [evidence_log], loader_metrics)

    if gate == "sim-trace-ecp5":
        directory = f"{artifact_root}/sim-trace-ecp5"
        deterministic = f"{directory}/deterministic"
        randomized = f"{directory}/randomized"
        deterministic_trace = f"{directory}/deterministic.trace"
        randomized_trace = f"{directory}/randomized.trace"
        sources = [
            *ECP5_SCHEDULER_RTL,
            "rtl/ecp5/ecp5_ebr16_adapter.sv",
            "sim/ecp5/scheduler_top.sv",
        ]
        commands = [
            verilator_build(
                verilator,
                "scheduler_top",
                deterministic,
                sources,
                "sim/scheduler_tb.cpp",
                {"MEMORY_STALL_MODE": 0},
            ),
            [
                f"{deterministic}/Vscheduler_top",
                CANONICAL_MODEL,
                "reference/trace.txt",
                CANONICAL_OUTPUT,
                deterministic_trace,
            ],
            verilator_build(
                verilator,
                "scheduler_top",
                randomized,
                sources,
                "sim/scheduler_tb.cpp",
                {"MEMORY_STALL_MODE": 2},
            ),
            [
                f"{randomized}/Vscheduler_top",
                CANONICAL_MODEL,
                "reference/trace.txt",
                CANONICAL_OUTPUT,
                randomized_trace,
            ],
        ]

        def trace_metrics(log: Path) -> dict[str, Any]:
            lines = pass_lines(log, "SIM_SCHEDULER=PASS", 2)
            for line in lines:
                require_tokens(
                    line,
                    [
                        "events=69893",
                        "bytes=417",
                        "sample_hash=0f6b22da7c9b715b",
                        "logits_hash=0610f72f01c199cb",
                        "steps=122",
                    ],
                )
            return {
                "acceptance": lines,
                **trace_file_metrics([ROOT / deterministic_trace, ROOT / randomized_trace]),
                "wait_state_modes": ["deterministic", "pseudo-random"],
            }

        return GatePlan(
            commands,
            [evidence_log, deterministic_trace, randomized_trace],
            trace_metrics,
        )

    if gate in {"sim-positive-ecp5", "sim-negative-ecp5"}:
        directory = f"{artifact_root}/{gate}"
        binary = f"{directory}/Vcore_top"
        commands = [
            verilator_build(
                verilator,
                "core_top",
                directory,
                [*ECP5_CORE_RTL, *ECP5_MEMORY_RTL, "sim/ecp5/core_top.sv"],
                "sim/core_tb.cpp",
                {"MEMORY_STALL_MODE": 2},
            )
        ]
        if gate == "sim-positive-ecp5":
            commands.append([binary, CANONICAL_MODEL, CANONICAL_OUTPUT, "run"])

            def positive_metrics(log: Path) -> dict[str, Any]:
                line = pass_lines(log, "SIM_CORE=PASS")[0]
                require_tokens(
                    line,
                    [
                        "bytes=417",
                        "trace=69893",
                        "sample_hash=0f6b22da7c9b715b",
                        "logits_hash=0610f72f01c199cb",
                        "steps=122",
                    ],
                )
                return {"acceptance": [line], "memory_wait_state_mode": "pseudo-random"}

            return GatePlan(commands, [evidence_log], positive_metrics)

        commands.extend(
            [
                [binary, CORRUPT_MODEL, CORRUPT_OUTPUT, "run"],
                [binary, MALFORMED_MODEL, MALFORMED_OUTPUT, "no-run"],
            ]
        )

        def negative_metrics(log: Path) -> dict[str, Any]:
            lines = pass_lines(log, "SIM_CORE=PASS", 2)
            corrupt = next(
                (line for line in lines if "logits_hash=b10c3a08150e95c6" in line),
                None,
            )
            malformed = next((line for line in lines if "error=0a" in line), None)
            if corrupt is None or malformed is None:
                raise GateError(f"negative acceptance lines are incomplete: {lines}")
            require_tokens(corrupt, ["bytes=417", "trace=69893", "steps=122"])
            require_tokens(malformed, ["bytes=13", "trace=0", "steps=0"])
            return {"acceptance": lines, "memory_wait_state_mode": "pseudo-random"}

        return GatePlan(commands, [evidence_log], negative_metrics)

    if gate == "cross-trace-ecp5":
        directory = f"{artifact_root}/cross-trace-ecp5"
        phase1a_dir = f"{directory}/phase1a"
        ecp5_dir = f"{directory}/ecp5"
        phase1a_trace = f"{directory}/phase1a.trace"
        ecp5_trace = f"{directory}/ecp5.trace"
        commands = [
            verilator_build(
                verilator,
                "scheduler_top",
                phase1a_dir,
                [
                    *PHASE1A_SCHEDULER_RTL,
                    "rtl/memory/rv_mem16_model.sv",
                    "sim/scheduler_top.sv",
                ],
                "sim/scheduler_tb.cpp",
            ),
            [
                f"{phase1a_dir}/Vscheduler_top",
                CANONICAL_MODEL,
                "reference/trace.txt",
                CANONICAL_OUTPUT,
                phase1a_trace,
            ],
            verilator_build(
                verilator,
                "scheduler_top",
                ecp5_dir,
                [
                    *ECP5_SCHEDULER_RTL,
                    "rtl/ecp5/ecp5_ebr16_adapter.sv",
                    "sim/ecp5/scheduler_top.sv",
                ],
                "sim/scheduler_tb.cpp",
                {"MEMORY_STALL_MODE": 0},
            ),
            [
                f"{ecp5_dir}/Vscheduler_top",
                CANONICAL_MODEL,
                "reference/trace.txt",
                CANONICAL_OUTPUT,
                ecp5_trace,
            ],
        ]

        def cross_metrics(log: Path) -> dict[str, Any]:
            lines = pass_lines(log, "SIM_SCHEDULER=PASS", 2)
            for line in lines:
                require_tokens(line, ["events=69893", "bytes=417", "steps=122"])
            return {
                "acceptance": lines,
                **trace_file_metrics([ROOT / phase1a_trace, ROOT / ecp5_trace]),
                "comparison": "Phase1A ordered events versus ECP5 adapter ordered events",
                "cycle_counts_compared": False,
            }

        return GatePlan(
            commands,
            [evidence_log, phase1a_trace, ecp5_trace],
            cross_metrics,
        )

    if gate == "synth-ecp5":
        directory = f"{artifact_root}/synth-ecp5"
        design = f"{directory}/design.json"
        yosys_log = f"{directory}/yosys.log"
        commands = [yosys_synth(yosys, design, yosys_log)]
        return GatePlan(
            commands,
            [evidence_log, design, yosys_log],
            lambda _: synthesis_metrics(ROOT / design),
        )

    if gate == "pnr-ecp5":
        directory = f"{artifact_root}/pnr-ecp5"
        design = f"{directory}/design.json"
        config = f"{directory}/design.config"
        report = f"{directory}/report.json"
        yosys_log = f"{directory}/yosys.log"
        pnr_log = f"{directory}/nextpnr.log"
        commands = [
            yosys_synth(yosys, design, yosys_log),
            nextpnr(pnr, design, config, report, pnr_log),
        ]

        def pnr_metrics(_: Path) -> dict[str, Any]:
            return {
                **synthesis_metrics(ROOT / design),
                **routed_metrics(ROOT / report),
            }

        return GatePlan(
            commands,
            [evidence_log, design, config, report, yosys_log, pnr_log],
            pnr_metrics,
        )

    if gate == "bitstream-ecp5":
        commands: list[list[str]] = []
        outputs = [evidence_log]
        reports: list[str] = []
        bitstreams: list[str] = []
        designs: list[str] = []
        for variant in ("primary", "repro"):
            directory = f"{artifact_root}/bitstream-ecp5/{variant}"
            design = f"{directory}/design.json"
            config = f"{directory}/design.config"
            report = f"{directory}/report.json"
            yosys_log = f"{directory}/yosys.log"
            pnr_log = f"{directory}/nextpnr.log"
            bitstream = f"{directory}/design.bit"
            commands.extend(
                [
                    yosys_synth(yosys, design, yosys_log),
                    nextpnr(pnr, design, config, report, pnr_log),
                    [pack, "--compress", config, bitstream],
                ]
            )
            outputs.extend([design, config, report, yosys_log, pnr_log, bitstream])
            designs.append(design)
            reports.append(report)
            bitstreams.append(bitstream)

        def bitstream_metrics(_: Path) -> dict[str, Any]:
            primary = ROOT / bitstreams[0]
            reproduction = ROOT / bitstreams[1]
            if primary.read_bytes() != reproduction.read_bytes():
                raise GateError("two pinned clean-flow ECP5 bitstreams are not byte-identical")
            synthesized = [synthesis_metrics(ROOT / design) for design in designs]
            routed = [routed_metrics(ROOT / report) for report in reports]
            if synthesized[0] != synthesized[1] or routed[0] != routed[1]:
                raise GateError("repeated ECP5 build metrics differ")
            return {
                **synthesized[0],
                **routed[0],
                "bitstream_sha256": evidence.sha256(primary),
                "reproducible_builds": 2,
                "bitstream_bytes": primary.stat().st_size,
            }

        return GatePlan(commands, outputs, bitstream_metrics)

    raise GateError(f"unsupported Phase 2A gate: {gate}")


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


def assert_hardware_prerequisites() -> None:
    config = evidence.load_config(ROOT)
    for gate in HARDWARE_PREREQUISITES:
        policy = config["leaf_gates"].get(gate)
        if not isinstance(policy, dict) or policy.get("producer") is None:
            raise GateError(
                "Phase 2A recording is locked until all Phase 1A physical-board "
                f"leaves pass; {gate} has no implemented producer"
            )
    commit, tree = evidence.repository_state(ROOT, require_clean=True)
    for gate in HARDWARE_PREREQUISITES:
        try:
            evidence.assert_record(ROOT, gate, config, commit, tree)
        except evidence.EvidenceError as exc:
            raise GateError(
                "Phase 2A recording is locked until all Phase 1A physical-board "
                f"leaves pass; {gate} is unavailable: {exc}"
            ) from exc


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
        assert_hardware_prerequisites()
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
        help="run real commands without creating Phase 2A PASS evidence",
    )
    parser.add_argument("gate", choices=[*GATE_ORDER, "all"])
    arguments = parser.parse_args(argv)
    gates = GATE_ORDER if arguments.gate == "all" else [arguments.gate]
    try:
        configure_pinned_tool_environment()
        if not arguments.development:
            # Remove stale Phase 2A records before the mandatory order check.
            config = evidence.load_config(ROOT)
            evidence_dir = ROOT.joinpath(
                *evidence.relative_path(config["evidence_directory"]).parts
            )
            for gate in gates:
                try:
                    (evidence_dir / f"{gate}.json").unlink()
                except FileNotFoundError:
                    pass
            assert_hardware_prerequisites()
        for gate in gates:
            run_gate(gate, arguments.development)
    except (GateError, evidence.EvidenceError, OSError) as exc:
        print(f"PHASE2A_GATE_ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
