#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Produce clean-commit iCEBreaker hardware evidence for three fixtures.

The UART host must open the one-shot READY endpoint before the FPGA is released
from programming. This producer therefore starts ``uart_host.py``, waits for
its explicit serial-open marker, and only then invokes ``iceprog``. Development
artifacts are isolated and the PTY loopback path can never record evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    from tools import evidence, toolchain_doctor
except ModuleNotFoundError:  # Direct execution as tools/hw_gate.py.
    import evidence  # type: ignore[no-redef]
    import toolchain_doctor  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
PRODUCER = "tools/hw_gate.py"
LOCK_PATH = "toolchain/ice40-homebrew-arm64.lock.json"
BITSTREAM = "build/phase1a/bitstream/primary/design.bin"
RELEASE_ARTIFACT_ROOT = "build/hardware"
DEVELOPMENT_ARTIFACT_ROOT = "build/development/hardware"
RELEASE_LOG_ROOT = "build/evidence"
DEVELOPMENT_LOG_ROOT = "build/development/evidence/hardware"
BOARD_REVISION = "iCEBreaker v1.1a"
SUPPORTED_FTDI_PRODUCTS = {0x6010, 0x6014}
UART_TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class Scenario:
    model: str
    expected: str
    mode: str
    capture_name: str


SCENARIOS = {
    "hw-positive-ice40": Scenario(
        "model/uniform-f12.mgwi",
        "expected_output.txt",
        "run",
        "positive-result.bin",
    ),
    "hw-negative-ice40": Scenario(
        "tests/fixtures/uniform-f12-corrupt.mgwi",
        "reference/expected_corrupt_output.txt",
        "run",
        "negative-result.bin",
    ),
    "hw-malformed-ice40": Scenario(
        "tests/fixtures/uniform-f12-malformed.mgwi",
        "reference/expected_malformed_output.txt",
        "no-run",
        "malformed-result.bin",
    ),
}
GATE_ORDER = list(SCENARIOS)

BASE_INPUTS = [
    "docs/hardware/icebreaker-evidence.md",
    "release-gates.json",
    PRODUCER,
    "tools/evidence.py",
    "tools/toolchain_doctor.py",
    "tools/uart_host.py",
    LOCK_PATH,
    BITSTREAM,
]
GATE_INPUTS = {
    gate: [*BASE_INPUTS, scenario.model, scenario.expected]
    for gate, scenario in SCENARIOS.items()
}


class GateError(RuntimeError):
    """A board, transport, programming, or evidence check failed."""


@dataclass
class GatePlan:
    commands: list[list[str]]
    outputs: list[str]
    capture: str
    opened_marker: str
    identity_output: str
    evaluate: Callable[[Path, dict[str, Any]], dict[str, Any]]


def unique(paths: list[str]) -> list[str]:
    return sorted(set(paths))


def resolved_tools(names: list[str]) -> dict[str, dict[str, Any]]:
    groups = {"python3": "common", "iceprog": "ice40"}
    identities: dict[str, dict[str, Any]] = {}
    for name in names:
        identity = toolchain_doctor.inspect_tool(name, groups[name])
        if identity.get("available") is not True or not identity.get("binary_sha256"):
            raise GateError(f"required tool identity is unavailable: {name}")
        identities[name] = identity
    return identities


def output_paths(
    gate: str,
    *,
    artifact_root: str = RELEASE_ARTIFACT_ROOT,
    log_root: str = RELEASE_LOG_ROOT,
) -> tuple[str, str, str, str]:
    scenario = SCENARIOS[gate]
    directory = f"{artifact_root}/{gate}"
    return (
        f"{log_root}/{gate}.log",
        f"{directory}/{scenario.capture_name}",
        f"{directory}/board-identity.json",
        f"{directory}/serial-opened.txt",
    )


def plan_for(
    gate: str,
    tools: dict[str, dict[str, Any]],
    port: str,
    identity: dict[str, Any],
    *,
    artifact_root: str = RELEASE_ARTIFACT_ROOT,
    log_root: str = RELEASE_LOG_ROOT,
    loopback: bool = False,
) -> GatePlan:
    scenario = SCENARIOS[gate]
    log, capture, identity_output, opened = output_paths(
        gate, artifact_root=artifact_root, log_root=log_root
    )
    python = str(tools["python3"]["path"])
    iceprog = str(tools["iceprog"]["path"])
    host = [
        python,
        "tools/uart_host.py",
        "--port",
        port,
        "--model",
        scenario.model,
        "--expected",
        scenario.expected,
        "--output",
        capture,
        "--opened-file",
        opened,
        "--mode",
        scenario.mode,
        "--chunk-size",
        "64",
        "--timeout",
        str(UART_TIMEOUT_SECONDS),
        "--byte-gap-ms",
        "0",
    ]
    commands = [host]
    if not loopback:
        serial = identity["ftdi_serial"]
        if not isinstance(serial, str) or not serial or ":" in serial:
            raise GateError("FTDI serial is unavailable or unsafe for iceprog -d")
        selector = (
            f"s:0x{identity['usb_vendor_id']:04x}:"
            f"0x{identity['usb_product_id']:04x}:{serial}"
        )
        commands.append(
            [iceprog, "-d", selector, "-I", "A", "-S", BITSTREAM]
        )

    def evaluate(log_path: Path, board: dict[str, Any]) -> dict[str, Any]:
        lines = [
            line
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.startswith("UART_HOST=PASS ")
        ]
        if len(lines) != 1:
            raise GateError(f"expected one UART_HOST=PASS line, found {len(lines)}")
        fields: dict[str, str] = {}
        for token in lines[0].split()[1:]:
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value
        captured = ROOT / capture
        expected = ROOT / scenario.expected
        if captured.read_bytes() != expected.read_bytes():
            raise GateError("captured device bytes differ from the pinned expectation")
        expected_values = {
            "mode": scenario.mode,
            "model_bytes": str((ROOT / scenario.model).stat().st_size),
            "result_bytes": str(expected.stat().st_size),
            "model_sha256": evidence.sha256(ROOT / scenario.model),
            "result_sha256": evidence.sha256(expected),
        }
        for name, wanted in expected_values.items():
            if fields.get(name) != wanted:
                raise GateError(
                    f"UART metric {name}={fields.get(name)!r}, expected {wanted!r}"
                )
        return {
            "acceptance": lines,
            "scenario": gate,
            "mode": scenario.mode,
            "model_bytes": int(fields["model_bytes"]),
            "chunks": int(fields["chunks"]),
            "result_bytes": int(fields["result_bytes"]),
            "model_sha256": fields["model_sha256"],
            "result_sha256": fields["result_sha256"],
            "captured_sha256": evidence.sha256(captured),
            "load_seconds": float(fields["load_seconds"]),
            "result_seconds": float(fields["result_seconds"]),
            "uart_wall_seconds": float(fields["wall_seconds"]),
            "programming_mode": "loopback-trigger" if loopback else "iceprog-sram",
            **board,
        }

    return GatePlan(
        commands,
        [log, capture, identity_output],
        capture,
        opened,
        identity_output,
        evaluate,
    )


def _port_record(info: Any, pyserial_version: str) -> dict[str, Any]:
    descriptor = info.product or info.description
    return {
        "physical_board": True,
        "board_revision": BOARD_REVISION,
        "serial_device": info.device,
        "usb_vendor_id": int(info.vid),
        "usb_product_id": int(info.pid),
        "ftdi_serial": info.serial_number,
        "ftdi_descriptor": descriptor,
        "ftdi_manufacturer": info.manufacturer,
        "ftdi_interface": info.interface,
        "ftdi_location": info.location,
        "pyserial_version": pyserial_version,
        "measurement_class": "physical-icebreaker",
    }


def discover_board(port: str | None) -> dict[str, Any]:
    try:
        import serial
        from serial.tools import list_ports
    except ImportError as exc:
        raise GateError(
            "pyserial is required for FTDI identity; install it before the bench session"
        ) from exc

    supported = [
        info
        for info in list_ports.comports()
        if info.vid == 0x0403 and info.pid in SUPPORTED_FTDI_PRODUCTS
    ]
    if port is None:
        if not supported:
            raise GateError(
                "no supported FTDI serial device is attached; expected an "
                "iCEBreaker /dev/cu.usbserial-* endpoint"
            )
        if len(supported) != 1:
            devices = ", ".join(sorted(info.device for info in supported))
            raise GateError(f"multiple supported FTDI serial endpoints found: {devices}")
        selected = supported[0]
    else:
        matches = [info for info in supported if info.device == port]
        if not matches:
            available = ", ".join(sorted(info.device for info in supported)) or "none"
            raise GateError(
                f"serial port {port!r} is not an attached supported FTDI endpoint; "
                f"available={available}"
            )
        selected = matches[0]

    try:
        mode = os.stat(selected.device).st_mode
    except OSError as exc:
        raise GateError(f"cannot stat serial endpoint {selected.device}: {exc}") from exc
    if not stat.S_ISCHR(mode):
        raise GateError(f"serial endpoint is not a character device: {selected.device}")
    if not selected.serial_number:
        raise GateError("attached FTDI endpoint has no serial number")
    descriptor = selected.product or selected.description
    if not descriptor or descriptor == "n/a":
        raise GateError("attached FTDI endpoint has no product/descriptor")

    identities = {
        (info.vid, info.pid, info.serial_number)
        for info in supported
        if info.serial_number
    }
    if len(identities) != 1:
        raise GateError("more than one supported FTDI board identity is attached")
    return _port_record(selected, serial.__version__)


def same_physical_board(before: dict[str, Any], after: dict[str, Any]) -> bool:
    keys = (
        "serial_device",
        "usb_vendor_id",
        "usb_product_id",
        "ftdi_serial",
        "ftdi_descriptor",
    )
    return all(before.get(key) == after.get(key) for key in keys)


def loopback_identity(port: str) -> dict[str, Any]:
    return {
        "physical_board": False,
        "board_revision": None,
        "serial_device": port,
        "usb_vendor_id": 0,
        "usb_product_id": 0,
        "ftdi_serial": "LOOPBACK-NOT-HARDWARE",
        "ftdi_descriptor": "PTY recorded-result loopback",
        "ftdi_manufacturer": None,
        "ftdi_interface": None,
        "ftdi_location": None,
        "pyserial_version": None,
        "measurement_class": "development-recorded-stream-loopback",
    }


def write_identity(path: Path, identity: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(identity, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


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


def wait_for_open_marker(process: subprocess.Popen[bytes], marker: Path) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if marker.is_file() and marker.read_bytes() == b"SERIAL_OPEN=PASS\n":
            return
        status = process.poll()
        if status is not None:
            raise GateError(f"UART host exited with {status} before opening serial")
        time.sleep(0.02)
    raise GateError("UART host did not report an open serial endpoint within 10s")


def execute_session(
    plan: GatePlan,
    log_path: Path,
    *,
    loopback_firmware: Any | None = None,
) -> list[dict[str, Any]]:
    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    marker = ROOT / plan.opened_marker
    try:
        marker.unlink()
    except FileNotFoundError:
        pass
    log_path.parent.mkdir(parents=True, exist_ok=True)
    recorded: list[dict[str, Any]] = []
    with log_path.open("wb") as stream:
        host_argv = plan.commands[0]
        stream.write(f"COMMAND[1]={json.dumps(host_argv)}\n".encode("utf-8"))
        stream.flush()
        host = subprocess.Popen(
            host_argv,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
        )
        programmer_status = 0
        try:
            wait_for_open_marker(host, marker)
            if loopback_firmware is not None:
                stream.write(b"LOOPBACK_PROGRAM=TRIGGERED physical_board=NO\n")
                stream.flush()
                loopback_firmware.program()
            else:
                programmer_argv = plan.commands[1]
                stream.write(
                    f"COMMAND[2]={json.dumps(programmer_argv)}\n".encode("utf-8")
                )
                stream.flush()
                completed = subprocess.run(
                    programmer_argv,
                    cwd=ROOT,
                    check=False,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=environment,
                )
                programmer_status = completed.returncode
                recorded.append(
                    {"argv": programmer_argv, "cwd": ".", "exit_code": programmer_status}
                )
                if programmer_status != 0:
                    raise GateError(f"iceprog failed with exit {programmer_status}")
            try:
                host_status = host.wait(timeout=UART_TIMEOUT_SECONDS + 30)
            except subprocess.TimeoutExpired as exc:
                raise GateError("UART host exceeded the hardware gate timeout") from exc
        except BaseException:
            if host.poll() is None:
                host.terminate()
                try:
                    host.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    host.kill()
                    host.wait()
            raise
        finally:
            host_status = host.poll()
            if host_status is None:
                host_status = host.wait()
            recorded.insert(
                0,
                {"argv": host_argv, "cwd": ".", "exit_code": host_status},
            )
        if host_status != 0:
            raise GateError(f"UART host failed with exit {host_status}")
        if programmer_status != 0:
            raise GateError(f"iceprog failed with exit {programmer_status}")
    return recorded


def ensure_outputs(paths: list[str]) -> None:
    for relative in paths:
        path = ROOT / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise GateError(f"missing or empty gate output: {relative}")


def run_gate(
    gate: str,
    development: bool,
    *,
    port: str | None = None,
    loopback: bool = False,
) -> Path | None:
    if loopback and not development:
        raise GateError("loopback is development-only and can never record evidence")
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
    else:
        # A dry run still proves that the exact release inputs, including the
        # bitstream, exist. It simply does not bind them to a clean commit.
        evidence.hash_files(ROOT, expected_inputs)

    identities = resolved_tools(policy["required_tools"])
    expected_release_outputs = unique(
        list(output_paths(gate)[:3])
    )
    if unique(policy["required_outputs"]) != expected_release_outputs:
        raise GateError(f"{gate}: producer and release policy output lists differ")

    scenario = SCENARIOS[gate]

    def execute_at_endpoint(
        endpoint: str,
        board_identity: dict[str, Any],
        firmware: Any | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], GatePlan]:
        plan = plan_for(
            gate,
            identities,
            endpoint,
            board_identity,
            artifact_root=artifact_root_relative,
            log_root=log_root_relative,
            loopback=loopback,
        )
        for relative in plan.outputs:
            (ROOT / relative).parent.mkdir(parents=True, exist_ok=True)
        write_identity(ROOT / plan.identity_output, board_identity)
        commands = execute_session(plan, log_path, loopback_firmware=firmware)
        if firmware is not None:
            firmware.wait()
        ensure_outputs(plan.outputs)
        metrics = plan.evaluate(log_path, board_identity)
        return commands, metrics, plan

    started_utc = evidence.utc_now()
    started = time.monotonic()
    if loopback:
        try:
            from tools.hw_uart_loopback import LoopbackFirmware, recorded_payload
        except ModuleNotFoundError:
            try:
                from hw_uart_loopback import LoopbackFirmware, recorded_payload
            except ImportError as exc:
                raise GateError(f"cannot load development loopback: {exc}") from exc
        with LoopbackFirmware(
            (ROOT / scenario.model).read_bytes(),
            recorded_payload(ROOT / scenario.expected),
            scenario.mode == "run",
        ) as firmware:
            board_identity = loopback_identity(firmware.port)
            commands, metrics, plan = execute_at_endpoint(
                firmware.port, board_identity, firmware
            )
    else:
        board_identity = discover_board(port)
        commands, metrics, plan = execute_at_endpoint(
            str(board_identity["serial_device"]), board_identity, None
        )
        after_identity = discover_board(str(board_identity["serial_device"]))
        if not same_physical_board(board_identity, after_identity):
            raise GateError("physical board identity changed during the gate")

    metrics["commands_completed"] = len(commands)
    metrics["development_only"] = development
    wall_time = time.monotonic() - started
    finished_utc = evidence.utc_now()

    if development:
        print(
            f"{gate}: DEVELOPMENT=PASS wall={wall_time:.3f}s "
            f"evidence=NOT_RECORDED physical_board={'NO' if loopback else 'YES'}"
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
    if metrics.get("physical_board") is not True:
        raise GateError("refusing to record hardware evidence without physical_board=true")
    evidence.atomic_write_record(record_path, record)
    evidence.assert_record(ROOT, gate, config, commit, tree)
    print(f"{gate}: EVIDENCE=PASS path={record_path.relative_to(ROOT)}")
    return record_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--development",
        action="store_true",
        help="run real commands with isolated artifacts and no PASS evidence",
    )
    parser.add_argument(
        "--loopback",
        action="store_true",
        help="development-only PTY/recorded-result dry run; never physical evidence",
    )
    parser.add_argument(
        "--port",
        help="macOS FTDI callout device, for example /dev/cu.usbserial-...",
    )
    parser.add_argument("gate", choices=[*GATE_ORDER, "all"])
    arguments = parser.parse_args(argv)
    gates = GATE_ORDER if arguments.gate == "all" else [arguments.gate]
    try:
        if arguments.loopback and not arguments.development:
            raise GateError("--loopback requires --development")
        for gate in gates:
            run_gate(
                gate,
                arguments.development,
                port=arguments.port,
                loopback=arguments.loopback,
            )
    except (GateError, evidence.EvidenceError, OSError) as exc:
        print(f"HW_GATE_ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
