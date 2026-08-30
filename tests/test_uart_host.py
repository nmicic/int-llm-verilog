#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Tests for the physical framed-UART host utility."""

from __future__ import annotations

import unittest

from tools import uart_host


class UartHostTests(unittest.TestCase):
    def test_frame_round_trip_with_fragmentation_and_escapes(self) -> None:
        payload = bytes([0x00, uart_host.END, 0x7F, uart_host.ESC, 0xFF])
        encoded = uart_host.encode_frame(uart_host.RESULT, payload)
        decoder = uart_host.FrameDecoder()
        frames: list[tuple[int, bytes]] = []
        for byte in encoded:
            frames.extend(decoder.feed(bytes([byte])))
        self.assertEqual(frames, [(uart_host.RESULT, payload)])

    def test_noise_and_consecutive_end_bytes_are_ignored(self) -> None:
        decoder = uart_host.FrameDecoder()
        raw = bytes([0x11, 0x22, uart_host.END, uart_host.END])
        raw += uart_host.encode_frame(uart_host.READY)
        self.assertEqual(decoder.feed(raw), [(uart_host.READY, b"")])

    def test_bad_escape_is_rejected(self) -> None:
        decoder = uart_host.FrameDecoder()
        with self.assertRaisesRegex(uart_host.ProtocolError, "invalid escape"):
            decoder.feed(
                bytes(
                    [
                        uart_host.END,
                        uart_host.RESULT,
                        uart_host.ESC,
                        0x00,
                        uart_host.END,
                    ]
                )
            )

    def test_frame_type_must_be_one_byte(self) -> None:
        with self.assertRaises(ValueError):
            uart_host.encode_frame(256)


if __name__ == "__main__":
    unittest.main()
