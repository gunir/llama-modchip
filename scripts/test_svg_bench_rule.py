#!/usr/bin/env python3
"""Tests for scripts/bench_unlimited_svg.py's LogCursor: the print_timing race.

No server, no corpus, no PIL — a fake log file that appears (and gets its
timing block appended) late is the whole measurement.

Run with: python3 -m unittest discover -s scripts -p "test_*.py"
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_unlimited_svg as B


class LogCursorRaceTest(unittest.TestCase):
    """The row that lost its timings: print_timing lands in the log AFTER the
    response is flushed, so one read at the end of a request can miss it."""

    TIMING = ("prompt eval time = 21050.12 ms / 1061 tokens "
              "(19.84 ms per token, 50.40 tokens per second)\n"
              "eval time = 5000.00 ms / 281 tokens\n")

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix="svg_logcursor_")
        self.path = os.path.join(self.tmp, "logs", "svg_server.log")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_line_appearing_late_is_still_read(self):
        cursor = B.LogCursor(self.path)          # file does not exist yet
        self.assertEqual(cursor.pos, 0)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("00:00.001 I ready\n")

        def late():
            time.sleep(0.3)                      # the flush race, faked
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(self.TIMING)

        th = threading.Thread(target=late)
        th.start()
        text, found = cursor.wait_for(B._PROMPT_EVAL_RE, timeout_s=2.0,
                                      poll_s=0.02)
        th.join()
        self.assertTrue(found, "the late print_timing block was missed")
        self.assertIn("prompt eval time", text)
        t = B.parse_timings(text)
        self.assertAlmostEqual(t["prompt_eval_s"], 21.05012, places=5)
        self.assertEqual(t["prompt_tokens"], 1061)
        # the cursor moved past what it returned: the next take() is empty
        self.assertEqual(cursor.take(), "")

    def test_absent_line_times_out_and_says_so(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("00:00.100 W some other line\n")
        cursor = B.LogCursor(self.path)
        cursor.pos = 0
        t0 = time.monotonic()
        text, found = cursor.wait_for(B._PROMPT_EVAL_RE, timeout_s=0.25,
                                      poll_s=0.02)
        waited = time.monotonic() - t0
        self.assertFalse(found)
        self.assertIn("some other line", text)
        self.assertGreaterEqual(waited, 0.2)     # it really polled
        self.assertLess(waited, 2.0)              # and really was bounded
        self.assertEqual(cursor.take(), "")        # region consumed once

    def test_zero_timeout_is_a_plain_poll(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(self.TIMING)
        cursor = B.LogCursor(self.path)
        cursor.pos = 0
        text, found = cursor.wait_for(B._PROMPT_EVAL_RE, timeout_s=0.0)
        self.assertTrue(found)
        self.assertIn("eval time", text)

    def test_missing_file_does_not_move_the_cursor(self):
        cursor = B.LogCursor(os.path.join(self.tmp, "nope", "x.log"))
        text, found = cursor.wait_for("prompt eval", timeout_s=0.05, poll_s=0.01)
        self.assertEqual(text, "")
        self.assertFalse(found)
        self.assertEqual(cursor.pos, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
