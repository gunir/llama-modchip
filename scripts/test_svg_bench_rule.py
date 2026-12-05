#!/usr/bin/env python3
"""Tests for the §6.3 ship rule in scripts/bench_unlimited_svg.py, and for the
LogCursor print_timing race fix.

SYNTHETIC data only: no server, no corpus, no PIL. The point of these tests is
that the RULE cannot be flipped by the things that flipped the real one —
a 6-image mean, a malformed document in the other arm, one lucky sample.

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

#: six images so the "not enough images" case is the DEFAULT in this file
IMAGES6 = ["icon_ring", "wordmark", "geometric_logo", "barchart",
           "nested_shapes", "pixelated_icon"]
EXTRA8 = ["pixel_icon_16", "pixel_icon_32", "pixel_icon_64", "wordmark_large",
          "wordmark_small", "barchart_dense", "thin_strokes", "document_layout"]


def make_arm(variant, medians, aspect=0.10, repeats=3, jitter=0.05,
             shipping=None, expect_2048=None, broken_images=(),
             image_size=2048, tiles=0):
    """Build an Arm whose rows have the requested per-image MEDIAN.

    medians: {image: iou_ink}. Rows are laid out as median-jitter / median /
    median+jitter (so the median is exact for any repeats in {1,2,3} and the
    within-arm noise quant is exactly 2*jitter). aspect may be a scalar or a
    {image: value} map. `broken_images` get valid_xml=False on their LAST
    repeat — one malformed document in one session, the exact event that used
    to flip the verdict.
    """
    arm = B.Arm()
    arm.variant = variant
    arm.shipping = (variant in B.SHIPPING_VARIANTS) if shipping is None else shipping
    arm.expect_2048 = arm.shipping if expect_2048 is None else expect_2048
    arm.image = image_size
    arm.tiles = tiles
    for name, med in medians.items():
        offs = {1: [0.0], 2: [-jitter, jitter]}.get(repeats,
                                                    [-jitter, 0.0, jitter])
        a_med = aspect.get(name, aspect) if isinstance(aspect, dict) else aspect
        for i, off in enumerate(offs, start=1):
            row = B.ImageRun(name=name, repeat=i)
            row.iou_ink = med + off
            row.mae_luma = 0.05
            row.aspect_err_ink = max(0.0, a_med + off / 10.0)
            row.valid_xml = True
            row.has_close_tag = True
            row.gen_tokens = 500
            row.prompt_eval_s = 20.0
            row.decode_s = 10.0
            if name in broken_images and i == len(offs):
                row.valid_xml = False
                row.has_close_tag = False
                row.truncated = True
                row.truncated_by = "model"
                # a malformed document still carries metrics — that is exactly
                # the trap: they describe a document that does not exist
                row.iou_ink = 0.99
                row.aspect_err_ink = 0.001
            arm.score[B.row_key(name, i)] = row
    return arm


def arms_for(ship_medians, base_medians, extra=None, repeats=3, **kw):
    arms = {"V_A": make_arm("V_A", ship_medians, repeats=repeats, **kw),
            "V_U": make_arm("V_U", base_medians, repeats=repeats,
                            expect_2048=False, image_size=1024, tiles=32)}
    for name, medians in (extra or {}).items():
        arms[name] = make_arm(name, medians, repeats=repeats, expect_2048=False,
                              image_size=1024, tiles=32)
    return arms


def by_images(names, deltas):
    return {n: d for n, d in zip(names, deltas)}


class PairedRuleTest(unittest.TestCase):
    """(a)-(e) of the rule rewrite, on synthetic rows."""

    def test_a_win_inside_the_noise_is_not_shipped(self):
        # mean paired delta +0.005, per-image deltas straddle zero: the
        # bootstrap cannot resolve it and it is under --min-margin.
        ship = by_images(IMAGES6, [0.600, 0.310, 0.900, 0.950, 0.800, 0.700])
        base = by_images(IMAGES6, [0.595, 0.330, 0.860, 0.960, 0.780, 0.710])
        d = B.decide(arms_for(ship, base, jitter=0.20))
        self.assertEqual(d.verdict, "FALLBACK_REF")
        self.assertTrue(d.passed)          # FALLBACK_REF is a legitimate outcome
        self.assertNotEqual(d.exit_code, 0)
        pair = d.detail["paired_primary"]["V_U"]
        self.assertLess(pair["mean_paired_delta"], 0.02)   # under --min-margin
        self.assertGreaterEqual(pair["bootstrap_p_one_sided"], 0.05)
        # the noise quant is reported next to the verdict, per arm
        self.assertEqual(pair["noise_quant"]["shipping"]
                         ["worst_within_arm_repeat_spread"], 0.4)
        self.assertEqual(pair["noise_worst_of_pair"], 0.4)

    def test_b_clear_win_is_shipped(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6, [0.60, 0.31, 0.70, 0.78, 0.65, 0.66])
        d = B.decide(arms_for(ship, base, jitter=0.05))
        self.assertEqual(d.verdict, "SHIP_LOCAL")
        self.assertEqual(d.exit_code, 0)
        self.assertTrue(d.passed)
        self.assertEqual(d.winner, "V_A")
        self.assertIn("p", str(d.detail["paired_primary"]["V_U"]))
        self.assertLess(d.detail["paired_primary"]["V_U"]["bootstrap_p_one_sided"],
                        0.05)

    def test_c_malformed_doc_in_the_baseline_cannot_flip_the_aspect_guard(self):
        # V_A is BETTER on every image's aspect_err except `wordmark`, where
        # V_U produced a malformed document whose aspect_err was recorded as
        # 0.001 (a truncated path set has a tiny content box). The OLD rule
        # compared MEANS and called V_A the loser; the paired, clean-rows-only
        # guard must EXCLUDE wordmark and pass.
        ship_a = 0.058          # slightly WORSE than V_U's 0.06 ...
        base_a = 0.06           # ... which is what the naive mean must not see
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6, [0.60, 0.31, 0.70, 0.78, 0.65, 0.66])
        arms = arms_for(ship, base)
        arms["V_A"] = make_arm("V_A", ship, aspect=ship_a, jitter=0.0)
        arms["V_U"] = make_arm("V_U", base, aspect=base_a, jitter=0.0,
                               expect_2048=False, image_size=1024, tiles=32,
                               broken_images=["wordmark"])
        # sanity: the OLD mean-over-rows comparison really does flip. The
        # malformed V_U document scored aspect_err 0.001, which drags V_U's
        # mean BELOW V_A's, so `mean aspect(V_A) <= mean aspect(V_U)` fails.
        mean_a = B._mean_of(arms["V_A"], "aspect_err_ink")
        mean_u = B._mean_of(arms["V_U"], "aspect_err_ink")
        self.assertGreater(mean_a, mean_u)
        guard = B.decide(arms)
        self.assertNotEqual(guard.verdict, "ABORT_CONVERTER")
        pair = guard.detail["paired_aspect_guard"]["V_U"]
        self.assertEqual(pair["n_paired"], 5)
        self.assertNotIn("wordmark", pair["images_paired"])
        self.assertIn("wordmark", [e["image"] for e in pair["rows_excluded"]])
        # paired on the SAME clean images, V_A is the better arm
        self.assertLess(pair["mean_paired_delta"], 0.0)

    def test_d_14_images_resolve_what_6_images_cannot(self):
        # the corpus expansion, as a test: the SAME shipping arm, resolved at
        # 14 images and unresolved at 6. p must fall, and the verdict with it.
        six_ship = by_images(IMAGES6, [0.69, 0.31, 0.92, 0.93, 0.72, 0.62])
        six_base = by_images(IMAGES6, [0.60, 0.36, 0.80, 0.95, 0.65, 0.70])
        d6 = B.decide(arms_for(six_ship, six_base, jitter=0.05))
        p6 = d6.detail["paired_primary"]["V_U"]["bootstrap_p_one_sided"]
        all_ship, all_base = dict(six_ship), dict(six_base)
        for i, name in enumerate(EXTRA8):
            all_ship[name] = 0.70 + 0.01 * i
            all_base[name] = 0.70 + 0.01 * i - [0.05, 0.06, 0.04, 0.05,
                                                0.03, 0.06, 0.04, 0.05][i]
        d14 = B.decide(arms_for(all_ship, all_base, jitter=0.05))
        p14 = d14.detail["paired_primary"]["V_U"]["bootstrap_p_one_sided"]
        self.assertEqual(d6.detail["paired_primary"]["V_U"]["n_paired"], 6)
        self.assertEqual(d14.detail["paired_primary"]["V_U"]["n_paired"], 14)
        self.assertGreaterEqual(p6, 0.05)      # 6 images: not resolved
        self.assertLess(p14, 0.05)              # 14 images: resolved
        self.assertLess(p14, p6)
        self.assertEqual(d6.verdict, "FALLBACK_REF")
        self.assertEqual(d14.verdict, "SHIP_LOCAL")

    def test_e_repeats_are_recorded_on_every_row(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6, [0.60, 0.31, 0.70, 0.78, 0.65, 0.66])
        arms = arms_for(ship, base, repeats=3)
        arm = arms["V_A"]
        self.assertEqual(len(arm.score), 18)
        self.assertEqual(arm.n_repeats(), 3)
        self.assertEqual([r.repeat for r in arm.rows_for("barchart")], [1, 2, 3])
        self.assertEqual(sorted(arm.score)[1], "barchart#r2")   # row keys
        self.assertEqual(arm.means()["n_repeats"], 3)
        self.assertEqual(arm.means()["n_images"], 6)
        self.assertEqual(arm.means()["n_rows"], 18)
        d = B.decide(arms)
        self.assertEqual(d.detail["repeats"], {"shipping": 3, "V_U": 3})
        self.assertIn("3 repeats", d.statistical_power)
        # and a repeat-1 run says so loudly instead of deciding
        d1 = B.decide(arms_for(ship, base, repeats=1))
        self.assertEqual(d1.statistical_power, B.SINGLE_SAMPLE_POWER)
        self.assertEqual(d1.verdict, "FALLBACK_REF")   # cannot ship on 1 sample
        self.assertNotEqual(d1.verdict, "SHIP_LOCAL")

    def test_single_sample_row_round_trip_keeps_repeat(self):
        arm = make_arm("V_A", by_images(IMAGES6, [0.5] * 6), repeats=2)
        rec = arm.to_record()
        self.assertEqual(len(rec["images"]), 12)
        again = B.Arm.from_record(rec)
        self.assertEqual(sorted(again.score), sorted(arm.score))
        self.assertEqual(again.n_repeats(), 2)

    def test_baseline_is_the_best_arm_actually_run(self):
        # V_U is weak, V_UM is strong; V_A beats V_U clearly but LOSES to V_UM.
        # The old rule (V_B by name) would have shipped; the new one blocks on
        # the best non-shipping arm actually run.
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        weak = by_images(IMAGES6, [0.50, 0.30, 0.60, 0.70, 0.55, 0.55])
        strong = by_images(IMAGES6, [0.90, 0.60, 0.99, 0.99, 0.95, 0.95])
        arms = arms_for(ship, weak, extra={"V_UM": strong})
        d = B.decide(arms)
        self.assertEqual(d.detail["baseline_best"], "V_UM")
        self.assertEqual(sorted(d.detail["margins_vs_each_baseline"]),
                         ["V_U", "V_UM"])
        self.assertGreater(d.detail["margins_vs_each_baseline"]["V_U"], 0)
        self.assertLess(d.detail["margins_vs_each_baseline"]["V_UM"], 0)
        self.assertEqual(d.verdict, "FALLBACK_REF")
        # naming the baseline explicitly narrows the comparison
        d2 = B.decide(arms, baseline="V_U")
        self.assertEqual(d2.detail["baseline_best"], "V_U")
        self.assertEqual(d2.verdict, "SHIP_LOCAL")

    def test_tier1_failure_still_aborts(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6, [0.60, 0.31, 0.70, 0.78, 0.65, 0.66])
        arms = arms_for(ship, base)
        arms["V_A"] = make_arm("V_A", ship, broken_images=["barchart"])
        d = B.decide(arms)
        self.assertEqual(d.verdict, "ABORT_CONVERTER")
        self.assertEqual(d.exit_code, 20)
        self.assertTrue(any("barchart r3" in r for r in d.reasons))

    def test_provenance_of_the_shipping_arm_blocks(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6, [0.60, 0.31, 0.70, 0.78, 0.65, 0.66])
        arms = arms_for(ship, base)
        arms["V_A"].tiles = 9          # the patch did not take effect
        d = B.decide(arms)
        self.assertEqual(d.verdict, "ABORT_CONVERTER")
        self.assertTrue(any("2048/0" in r for r in d.reasons))

    def test_no_baseline_is_incomplete_not_ship(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        arms = {"V_A": make_arm("V_A", ship)}
        d = B.decide(arms)
        self.assertEqual(d.verdict, "INCOMPLETE_RUN")
        self.assertEqual(d.exit_code, 75)

    def test_renderer_less_falls_back_to_the_tier1_tie(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6, [0.60, 0.31, 0.70, 0.78, 0.65, 0.66])
        arms = arms_for(ship, base)
        for arm in arms.values():
            for row in arm.all_rows():
                row.iou_ink = None
                row.aspect_err_ink = 0.05 if arm.variant == "V_A" else 0.20
        d = B.decide(arms)
        self.assertEqual(d.verdict, "TIE_TIER1_ONLY")
        self.assertEqual(d.exit_code, 30)
        self.assertTrue(d.passed)   # aspect is 2x better -> ship on Tier-1

    def test_resume_predicate_across_repeats(self):
        # crash-resume: rows are keyed per (image, repeat), so the runner can
        # tell a 1-of-3 run from a complete one. Repeat 1 keeps the BARE image
        # name, which is what every JSON written before --repeats exists with.
        ship = by_images(IMAGES6, [0.8] * 6)
        arm = make_arm("V_A", ship, repeats=1)
        self.assertEqual(sorted(arm.score), sorted(IMAGES6))
        imgs = [B.CorpusImage(name=n, path="/dev/null") for n in IMAGES6]
        self.assertTrue(B.arm_complete(arm, imgs, 1))
        self.assertFalse(B.arm_complete(arm, imgs, 3))
        for r in (2, 3):
            for name in IMAGES6:
                row = B.ImageRun(name=name, repeat=r, valid_xml=True)
                row.iou_ink = 0.8
                arm.score[B.row_key(name, r)] = row
        self.assertTrue(B.arm_complete(arm, imgs, 3))
        self.assertEqual(arm.n_repeats(), 3)

    def test_paired_excludes_rows_and_says_which(self):
        ship = by_images(IMAGES6, [0.80, 0.50, 0.90, 0.95, 0.85, 0.85])
        base = by_images(IMAGES6[:5], [0.60, 0.31, 0.70, 0.78, 0.65])
        d = B.decide(arms_for(ship, base))
        pair = d.detail["paired_primary"]["V_U"]
        self.assertEqual(pair["n_paired"], 5)
        self.assertIn("pixelated_icon", [e["image"] for e in pair["rows_excluded"]])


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


class PrepResampleFlagTest(unittest.TestCase):
    """--resample is a THIN wrapper: it names the helper's validated policy and
    sets the environment the helper reads, so the bench never grows a second
    filter table of its own."""

    def test_parser_takes_every_policy_name(self):
        ap = B.build_parser()
        for v in ("auto", "bicubic", "bilinear", "lanczos", "nearest", "box"):
            self.assertEqual(ap.parse_args(["--resample", v]).resample, v)
        self.assertEqual(ap.parse_args([]).resample, "")   # empty == hands off

    def test_the_validator_is_the_helpers_one(self):
        import svg_helper
        self.assertEqual(svg_helper._resample_name("AUTO"), "auto")
        for bad in ("bicube", "auto2", "nn"):
            with self.assertRaises(svg_helper.HelperError):
                svg_helper._resample_name(bad)

    def test_reproduce_command_carries_the_setting(self):
        # the A/B is only reproducible if the recorded command line says which
        # filter produced the rasters
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "bench_unlimited_svg.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn('" --resample %s" % a.resample', src)
        self.assertIn('"prep_resample"', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
