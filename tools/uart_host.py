#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Load an MGWI image and capture one iCEBreaker framed-UART result.

This utility deliberately knows only transport framing and byte comparison.
It does not parse MGWI, compute model values, advance RNG state, or interpret
the common-core result payload.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import select
import sys
import termios
import time
from collections import deque
from pathlib import Path


END = 0xC0
ESC = 0xDB
ESC_END = 0xDC
ESC_ESC = 0xDD

LOAD_CHUNK = 0x01
LOAD_FINAL = 0x02
RUN = 0x03
READY = 0x80
RESULT = 0x81
LOAD_ACK = 0x82
TRANSPORT_ERROR = 0xFF


class ProtocolError(RuntimeError):
    """The serial endpoint violated the framed transport contract."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_frame(frame_type: int, payload: bytes = b"") -> bytes:
    if not 0 <= frame_type <= 0xFF:
        raise ValueError("frame type must be one byte")
    encoded = bytearray([END])
    for byte in bytes([frame_type]) + payload:
        if byte == END:
            encoded.extend((ESC, ESC_END))
        elif byte == ESC:
            encoded.extend((ESC, ESC_ESC))
        else:
            encoded.append(byte)
    encoded.append(END)
    return bytes(encoded)


class FrameDecoder:
    """Incrementally decode END-delimited byte-stuffed frames."""

    def __init__(self) -> None:
        self.in_frame = False
        self.escaped = False
        self.decoded = bytearray()

    def feed(self, raw: bytes) -> list[tuple[int, bytes]]:
        frames: list[tuple[int, bytes]] = []
        for byte in raw:
            if byte == END:
                if self.escaped:
                    raise ProtocolError("received END immediately after ESC")
                if self.in_frame and self.decoded:
                    frames.append((self.decoded[0], bytes(self.decoded[1:])))
                self.in_frame = True
                self.decoded.clear()
                continue
            if not self.in_frame:
                continue
            if self.escaped:
                if byte == ESC_END:
                    self.decoded.append(END)
                elif byte == ESC_ESC:
                    self.decoded.append(ESC)
                else:
                    raise ProtocolError(f"received invalid escape byte 0x{byte:02x}")
                self.escaped = False
            elif byte == ESC:
                self.escaped = True
            else:
                self.decoded.append(byte)
        return frames


class PosixSerial:
    """Minimal standard-library 115200 8N1 serial endpoint."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.fd = -1
        self.decoder = FrameDecoder()
        self.frames: deque[tuple[int, bytes]] = deque()

    def __enter__(self) -> "PosixSerial":
        self.fd = os.open(self.path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attributes = termios.tcgetattr(self.fd)
        attributes[0] = 0
        attributes[1] = 0
        attributes[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB)
        attributes[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
        attributes[3] = 0
        attributes[4] = termios.B115200
        attributes[5] = termios.B115200
        attributes[6][termios.VMIN] = 0
        attributes[6][termios.VTIME] = 1
        termios.tcsetattr(self.fd, termios.TCSANOW, attributes)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        return self

    def __exit__(self, *_: object) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def write(self, data: bytes, byte_gap_seconds: float = 0.0) -> None:
        if self.fd < 0:
            raise ProtocolError("serial endpoint is not open")
        if byte_gap_seconds > 0:
            for byte in data:
                self._write_all(bytes([byte]))
                time.sleep(byte_gap_seconds)
        else:
            self._write_all(data)

    def _write_all(self, data: bytes) -> None:
        offset = 0
        while offset < len(data):
            _, writable, _ = select.select([], [self.fd], [], 1.0)
            if not writable:
                raise ProtocolError("serial write timed out")
            try:
                offset += os.write(self.fd, data[offset:])
            except BlockingIOError:
                continue

    def read_frame(self, timeout_seconds: float) -> tuple[int, bytes]:
        if self.fd < 0:
            raise ProtocolError("serial endpoint is not open")
        deadline = time.monotonic() + timeout_seconds
        while not self.frames:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProtocolError(f"timed out after {timeout_seconds:g}s waiting for frame")
            readable, _, _ = select.select([self.fd], [], [], min(remaining, 0.25))
            if not readable:
                continue
            try:
                raw = os.read(self.fd, 4096)
            except BlockingIOError:
                continue
            if raw:
                self.frames.extend(self.decoder.feed(raw))
        return self.frames.popleft()


def receive_expected(
    serial: PosixSerial,
    expected_type: int,
    timeout_seconds: float,
) -> bytes:
    frame_type, payload = serial.read_frame(timeout_seconds)
    if frame_type == TRANSPORT_ERROR:
        detail = payload[0] if len(payload) == 1 else None
        suffix = f"0x{detail:02x}" if detail is not None else payload.hex()
        raise ProtocolError(f"board reported TRANSPORT_ERROR {suffix}")
    if frame_type != expected_type:
        raise ProtocolError(
            f"received frame type 0x{frame_type:02x}, expected 0x{expected_type:02x}"
        )
    return payload


def exercise(
    serial: PosixSerial,
    model: bytes,
    run_after_load: bool,
    chunk_size: int,
    timeout_seconds: float,
    byte_gap_seconds: float,
) -> tuple[bytes, dict[str, float | int]]:
    if not model:
        raise ProtocolError("model image is empty")
    if not 1 <= chunk_size <= 64:
        raise ProtocolError("chunk size must be in 1..64")

    ready_payload = receive_expected(serial, READY, timeout_seconds)
    if ready_payload:
        raise ProtocolError("READY payload is not empty")
    print("UART_STATUS READY", file=sys.stderr)

    transfer_started = time.monotonic()
    accepted = 0
    chunks = 0
    while accepted < len(model):
        payload = model[accepted : accepted + chunk_size]
        final = accepted + len(payload) == len(model)
        serial.write(
            encode_frame(LOAD_FINAL if final else LOAD_CHUNK, payload),
            byte_gap_seconds,
        )
        acknowledgement = receive_expected(serial, LOAD_ACK, timeout_seconds)
        if len(acknowledgement) != 4:
            raise ProtocolError(f"LOAD_ACK length is {len(acknowledgement)}, expected 4")
        accepted += len(payload)
        chunks += 1
        reported = int.from_bytes(acknowledgement, "little")
        if reported != accepted:
            raise ProtocolError(f"LOAD_ACK count is {reported}, expected {accepted}")
        print(f"UART_STATUS LOAD_ACK count={reported}", file=sys.stderr)
    load_seconds = time.monotonic() - transfer_started

    if run_after_load:
        serial.write(encode_frame(RUN), byte_gap_seconds)
        print("UART_STATUS RUN", file=sys.stderr)
    inference_started = time.monotonic()
    result = receive_expected(serial, RESULT, timeout_seconds)
    inference_seconds = time.monotonic() - inference_started
    return result, {
        "chunks": chunks,
        "model_bytes": len(model),
        "load_seconds": load_seconds,
        "result_seconds": inference_seconds,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="POSIX serial device")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--opened-file",
        type=Path,
        help=(
            "write a synchronization marker after the serial endpoint is open; "
            "used by the hardware evidence producer before programming"
        ),
    )
    parser.add_argument("--mode", choices=("run", "no-run"), default="run")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--byte-gap-ms",
        type=float,
        default=0.0,
        help="optional delay between encoded UART bytes",
    )
    arguments = parser.parse_args(argv)
    started = time.monotonic()
    try:
        model = arguments.model.read_bytes()
        expected = arguments.expected.read_bytes()
        with PosixSerial(arguments.port) as serial:
            if arguments.opened_file is not None:
                arguments.opened_file.parent.mkdir(parents=True, exist_ok=True)
                arguments.opened_file.write_text("SERIAL_OPEN=PASS\n", encoding="utf-8")
            result, metrics = exercise(
                serial,
                model,
                arguments.mode == "run",
                arguments.chunk_size,
                arguments.timeout,
                arguments.byte_gap_ms / 1000.0,
            )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_bytes(result)
        if result != expected:
            raise ProtocolError(
                f"RESULT mismatch: captured={len(result)} bytes sha256={sha256_bytes(result)}, "
                f"expected={len(expected)} bytes sha256={sha256_bytes(expected)}"
            )
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"UART_HOST_ERROR: {exc}", file=sys.stderr)
        return 1

    total_seconds = time.monotonic() - started
    print(
        "UART_HOST=PASS "
        f"mode={arguments.mode} model_bytes={metrics['model_bytes']} "
        f"chunks={metrics['chunks']} result_bytes={len(result)} "
        f"model_sha256={sha256_bytes(model)} result_sha256={sha256_bytes(result)} "
        f"load_seconds={metrics['load_seconds']:.6f} "
        f"result_seconds={metrics['result_seconds']:.6f} "
        f"wall_seconds={total_seconds:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
