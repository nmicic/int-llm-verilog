#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Development-only PTY firmware loopback for the hardware gate producer."""

from __future__ import annotations

import errno
import os
import pty
import select
import threading
from pathlib import Path

try:
    from tools import uart_host
except ModuleNotFoundError:  # Direct execution through tools/hw_gate.py.
    import uart_host  # type: ignore[no-redef]


class LoopbackError(RuntimeError):
    """The host did not exercise the expected framed-UART transaction."""


class LoopbackFirmware:
    """Emulate only framing/ACKs and replay one pre-recorded RESULT payload."""

    def __init__(self, model: bytes, result: bytes, run_after_load: bool) -> None:
        self.model = model
        self.result = result
        self.run_after_load = run_after_load
        self.port = ""
        self._master = -1
        self._programmed = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def __enter__(self) -> "LoopbackFirmware":
        master, slave = pty.openpty()
        self._master = master
        self.port = os.ttyname(slave)
        os.close(slave)
        os.set_blocking(master, False)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def program(self) -> None:
        """Model the instant at which programming releases FPGA reset."""
        self._programmed.set()

    def wait(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            raise LoopbackError("loopback was not started")
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise LoopbackError("loopback transaction did not finish")
        if self._error is not None:
            raise LoopbackError(str(self._error)) from self._error

    def __exit__(self, *_: object) -> None:
        try:
            self.wait()
        finally:
            if self._master >= 0:
                os.close(self._master)
                self._master = -1

    def _write(self, payload: bytes) -> None:
        offset = 0
        while offset < len(payload):
            _, writable, _ = select.select([], [self._master], [], 1.0)
            if not writable:
                raise LoopbackError("loopback write timed out")
            offset += os.write(self._master, payload[offset:])

    def _serve(self) -> None:
        try:
            if not self._programmed.wait(10.0):
                raise LoopbackError("producer never triggered loopback programming")
            self._write(uart_host.encode_frame(uart_host.READY))
            decoder = uart_host.FrameDecoder()
            received = bytearray()
            final_seen = False
            while True:
                readable, _, _ = select.select([self._master], [], [], 5.0)
                if not readable:
                    raise LoopbackError("loopback read timed out")
                try:
                    raw = os.read(self._master, 4096)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        raise LoopbackError("host closed before RESULT") from exc
                    raise
                if not raw:
                    raise LoopbackError("host closed before RESULT")
                for frame_type, payload in decoder.feed(raw):
                    if frame_type in (uart_host.LOAD_CHUNK, uart_host.LOAD_FINAL):
                        if final_seen or not 1 <= len(payload) <= 64:
                            raise LoopbackError("invalid LOAD frame sequence")
                        received.extend(payload)
                        final_seen = frame_type == uart_host.LOAD_FINAL
                        self._write(
                            uart_host.encode_frame(
                                uart_host.LOAD_ACK,
                                len(received).to_bytes(4, "little"),
                            )
                        )
                        if final_seen:
                            if bytes(received) != self.model:
                                raise LoopbackError("host model bytes changed")
                            if not self.run_after_load:
                                self._write(
                                    uart_host.encode_frame(uart_host.RESULT, self.result)
                                )
                                return
                    elif frame_type == uart_host.RUN:
                        if payload or not final_seen or not self.run_after_load:
                            raise LoopbackError("invalid RUN frame sequence")
                        self._write(uart_host.encode_frame(uart_host.RESULT, self.result))
                        return
                    else:
                        raise LoopbackError(
                            f"unexpected host frame type 0x{frame_type:02x}"
                        )

        except BaseException as exc:  # Propagate thread failures to the producer.
            self._error = exc


def recorded_payload(path: Path) -> bytes:
    """Name the dry-run boundary explicitly: payload bytes are replayed."""
    return path.read_bytes()
