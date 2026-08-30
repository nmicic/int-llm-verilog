#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Tests for the pinned dataset validator."""

from __future__ import annotations

import hashlib
import unittest
from unittest import mock

from tools import fetch_input


class DatasetValidationTests(unittest.TestCase):
    def test_small_pinned_dataset_shape(self) -> None:
        data = b"ada\nlin"
        with (
            mock.patch.object(fetch_input, "EXPECTED_SIZE", len(data)),
            mock.patch.object(
                fetch_input, "EXPECTED_SHA256", hashlib.sha256(data).hexdigest()
            ),
            mock.patch.object(fetch_input, "EXPECTED_LF", 1),
            mock.patch.object(fetch_input, "EXPECTED_DOCUMENTS", 2),
        ):
            fetch_input.verify(data)

    def test_rejects_final_line_feed(self) -> None:
        data = b"ada\n"
        with (
            mock.patch.object(fetch_input, "EXPECTED_SIZE", len(data)),
            mock.patch.object(
                fetch_input, "EXPECTED_SHA256", hashlib.sha256(data).hexdigest()
            ),
            mock.patch.object(fetch_input, "EXPECTED_LF", 1),
            mock.patch.object(fetch_input, "EXPECTED_DOCUMENTS", 2),
        ):
            with self.assertRaisesRegex(ValueError, "must not be LF-terminated"):
                fetch_input.verify(data)

    def test_source_url_is_commit_pinned(self) -> None:
        self.assertIn(fetch_input.SOURCE_COMMIT, fetch_input.SOURCE_URL)
        self.assertNotIn("/master/", fetch_input.SOURCE_URL)


if __name__ == "__main__":
    unittest.main()
