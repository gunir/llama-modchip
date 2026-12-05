#!/usr/bin/env python3
"""Tests for scripts/svg_toolkit.py (plan item N15, toolkit subset).

A later agent appends the corpus/fidelity tests (N11/N12/M2) to this same
file; everything here must keep running with the standard library only:
no network, no PIL, no files, no external binaries.

Run with: python3 -m unittest discover -s scripts -p "test_*.py" -v
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import svg_toolkit as tk

# ---------------------------------------------------------------------------
# fixtures (module-level constants)
# ---------------------------------------------------------------------------

VALID_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <!-- a comment that tidy must drop -->
  <g id="strokes">
    <path d="M 4 4 L 28 4 L 28 28 Z" fill="none"/>
    <path d="M 10 10 C 100 0 100 100 50 50"/>
  </g>
</svg>
"""

CUT_SVG = """<svg viewBox="0 0 32 32">
  <g id="a"><path d="M 1 1 L 2 2"/></g>
  <path d="M 4 4 L 8 8 Z"/>
  <path d="M 1 1 L 20 2"""

CUT_MID_ATTR_SVG = (
    '<svg viewBox="0 0 32 32"><path d="M 1 1 L 2 2"/>'
    '<rect x="0" y="0" width="4" height="4'
)

IMAGE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<image href="data:image/png;base64,iVBORw0KGgo=" width="64" height="64"/>'
    '<path d="M 2 2 L 60 60"/>'
    "</svg>"
)

BBOX_CUBIC_SVG = (
    '<svg viewBox="0 0 200 200">'
    '<path d="M 10 10 C 100 0 100 100 50 50"/>'
    "</svg>"
)

BBOX_REL_SVG = (
    '<svg viewBox="0 0 200 200">'
    '<path d="M 10 10 c 5 5 20 20 30 30"/>'
    "</svg>"
)

PRIMITIVES_SVG = (
    '<svg viewBox="0 0 100 100">'
    '<rect x="10" y="20" width="30" height="40"/>'
    '<circle cx="80" cy="30" r="10"/>'
    '<line x1="0" y1="90" x2="50" y2="70"/>'
    '<polyline points="95,95 85,88 90,80"/>'
    "</svg>"
)

ARC_SVG = (
    '<svg viewBox="0 0 100 100">'
    '<path d="M 10 80 A 25 25 0 0 1 60 80"/>'
    '<path d="M 60 80 a 25,25 0 0150 0"/>'
    "</svg>"
)

CONTROL_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40">'
    '<text x="1" y="10">&lt;|im_start|&gt; system &lt;|im_start|&gt;hi</text>'
    '<text x="1" y="30">fullwidth pipe ｜ here and ＜｜im_start｜＞ back</text>'
    '<path d="M 0 0 L 10 10"/>'
    "</svg>"
)

# Big enough that the *full* digest (with its 1536-char text sample stage)
# overshoots the budget and the documented field-shrinking order kicks in.
_BIG_LINES = "traced transcript line; " * 200  # ~4.4 KB of <text> content
BIG_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
    "<text>" + _BIG_LINES + "</text>"
    + "".join(
        '<path id="p%d" d="M %d %d L %d %d"/>' % (i, i, i, i + 1, i + 1)
        for i in range(300)
    )
    + "</svg>"
)


class SvgToolkitParseTest(unittest.TestCase):
    def test_valid_svg(self):
        rep = tk.parse_and_validate(VALID_SVG)
        self.assertTrue(rep.valid)
        self.assertTrue(rep.closed)
        self.assertEqual(rep.root_tag, "svg")
        self.assertEqual(rep.n_paths, 2)
        self.assertEqual(rep.n_image_elems, 0)
        self.assertTrue(rep.has_viewBox)
        self.assertEqual(rep.viewBox, (0.0, 0.0, 32.0, 32.0))
        self.assertEqual(rep.n_elements.get("svg"), 1)
        self.assertEqual(rep.n_elements.get("g"), 1)
        self.assertEqual(rep.n_elements.get("path"), 2)
        self.assertFalse(rep.control_seq_scrubbed)
        self.assertNotIn("truncated", rep.warnings)

    def test_unclosed_is_invalid(self):
        rep = tk.parse_and_validate(CUT_SVG)
        self.assertFalse(rep.valid)
        self.assertFalse(rep.closed)
        self.assertIn("truncated", rep.warnings)
        # exact stitch point: just past the last COMPLETE element (the
        # second <path/>), so the cut <path> stays in the remainder.
        needle = 'd="M 4 4 L 8 8 Z"/>'
        expected = CUT_SVG.index(needle) + len(needle)
        self.assertEqual(rep.last_good_offset, expected)
        self.assertTrue(CUT_SVG[: rep.last_good_offset].endswith("/>"))
        self.assertIn("L 20 2", CUT_SVG[rep.last_good_offset :])
        # cut mid attribute: the previous self-closed <path/> is the stitch
        rep2 = tk.parse_and_validate(CUT_MID_ATTR_SVG)
        self.assertFalse(rep2.valid)
        self.assertIn("truncated", rep2.warnings)
        needle2 = 'd="M 1 1 L 2 2"/>'
        self.assertEqual(
            rep2.last_good_offset, CUT_MID_ATTR_SVG.index(needle2) + len(needle2)
        )
        remainder = CUT_MID_ATTR_SVG[rep2.last_good_offset :]
        self.assertTrue(remainder.startswith("<rect"), remainder[:20])
        self.assertIn('height="4', remainder)
        # the stitched prefix of a cut document still ends on a complete tag
        self.assertTrue(CUT_SVG[: rep.last_good_offset].endswith("/>"))

    def test_image_element_flagged(self):
        rep = tk.parse_and_validate(IMAGE_SVG)
        self.assertTrue(rep.valid)
        self.assertEqual(rep.n_image_elems, 1)  # Tier-1 gate metric (§5/§6.3)
        self.assertEqual(rep.n_paths, 1)
        self.assertEqual(rep.content_bbox, (2.0, 2.0, 60.0, 60.0))


class SvgToolkitGeometryTest(unittest.TestCase):
    def test_content_bbox_control_points(self):
        # cubic whose control points extend beyond its anchors widens the box
        box = tk.content_bbox(BBOX_CUBIC_SVG)
        self.assertEqual(box, (10.0, 0.0, 100.0, 100.0))
        # relative commands are offset against the current point:
        # M 10 10 -> c cp1 (15,15) cp2 (30,30) end (40,40)
        box_rel = tk.content_bbox(BBOX_REL_SVG)
        self.assertEqual(box_rel, (10.0, 10.0, 40.0, 40.0))
        # arc endpoints AND the axis extremes the sweep actually passes
        # through: "M 10 80 A 25 25 0 0 1 60 80" is the upper half of a circle
        # centred at (35, 80), so the box must reach y = 55, not stop at y = 80
        self.assertEqual(tk.content_bbox(ARC_SVG), (10.0, 55.0, 110.0, 80.0))
        # mixed simple primitives are folded in
        self.assertEqual(tk.content_bbox(PRIMITIVES_SVG), (0.0, 20.0, 95.0, 95.0))
        # malformed path data is skipped, never fatal
        self.assertIsNone(tk.content_bbox('<svg><path d="M 5 5 L"/></svg>'))
        self.assertEqual(
            tk.content_bbox('<svg><path d="oops"/><rect x="1" y="2" width="3" height="4"/></svg>'),
            (1.0, 2.0, 4.0, 6.0),
        )

    def test_content_bbox_arc_sweep_extremes(self):
        # A full circle written as two 180-degree arcs (exactly what the vendor
        # model emits for a donut) must box as the circle, not as its two ends.
        ring = '<svg viewBox="0 0 1024 1024"><path d="M512 142A370 370 0 1 1 512 882 370 370 0 1 1 512 142Z"/></svg>'
        self.assertEqual(tk.content_bbox(ring), (142.0, 142.0, 882.0, 882.0))
        # a quarter arc must NOT inherit the whole ellipse box
        quarter = '<svg viewBox="0 0 100 100"><path d="M10 50 A40 40 0 0 1 50 10"/></svg>'
        box = tk.content_bbox(quarter)
        self.assertAlmostEqual(box[0], 10.0)
        self.assertAlmostEqual(box[1], 10.0)
        self.assertLess(box[2], 50.01)
        self.assertLess(box[3], 50.01)
        # degenerate / zero-radius arcs must not raise or invent geometry
        self.assertEqual(tk.content_bbox('<svg><path d="M5 5 A0 0 0 0 1 9 9"/></svg>'), (5.0, 5.0, 9.0, 9.0))
        self.assertEqual(
            tk.content_bbox('<svg><path d="M7 7 A10 10 0 0 1 7 7"/></svg>'), (7.0, 7.0, 7.0, 7.0)
        )

    def test_content_bbox_ignores_full_canvas_backdrop(self):
        # What Unlimited-SVG actually emits: a white full-canvas path first,
        # then the trace. Without the backdrop rule the content box is the
        # canvas, and aspect_err_ink measures the padding instead of the trace.
        vendor = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" '
            'viewBox="0 0 1024 1024">'
            '<g id="background"><path d="M0 0H1024V1024H0Z" fill="#ffffff"/></g>'
            '<path d="M200 300H700V800H200Z"/></g>'
        )
        self.assertEqual(tk.content_bbox(vendor), (200.0, 300.0, 700.0, 800.0))
        self.assertEqual(tk.content_bbox_info(vendor).source, "backdrop-dropped")
        self.assertEqual(
            tk.content_bbox(vendor, ignore_backdrop=False), (0.0, 0.0, 1024.0, 1024.0)
        )
        # width/height instead of viewBox, and a <rect> backdrop
        alt = (
            '<svg width="100" height="50"><rect width="100" height="50" fill="#fff"/>'
            '<circle cx="50" cy="25" r="10"/></svg>'
        )
        self.assertEqual(tk.content_bbox(alt), (40.0, 15.0, 60.0, 35.0))
        # everything covering the canvas -> content_bbox still returns the
        # box (records), but it is LABELLED fallback-canvas: the box is the
        # canvas, not the trace, and a scorer must treat it as NOT measurable.
        # The old expectation ("keep it, score it") was the bug: gate v2
        # scored exactly this box as wordmark's 0.7612 in every arm.
        only = '<svg viewBox="0 0 10 10"><path d="M0 0H10V10H0Z"/></svg>'
        self.assertEqual(tk.content_bbox(only), (0.0, 0.0, 10.0, 10.0))
        self.assertEqual(tk.content_bbox_info(only).source, "fallback-canvas")
        # an element at 100% width but 50% height is content, not a backdrop
        band = '<svg viewBox="0 0 100 100"><path d="M0 0H100V50H0Z"/></svg>'
        self.assertEqual(tk.content_bbox(band), (0.0, 0.0, 100.0, 50.0))
        self.assertEqual(tk.content_bbox_info(band).source, "geometry")

    def test_aspect_err_detects_half_scale(self):
        # half-scale output keeps the aspect: the §5 discriminator is ~0
        err = tk.aspect_err_ink((0.0, 0.0, 200.0, 100.0), (0.0, 0.0, 400.0, 200.0))
        self.assertIsNotNone(err)
        self.assertAlmostEqual(err, 0.0, delta=1e-9)
        err2 = tk.aspect_err_ink((0.0, 0.0, 13.0, 6.5), (0.0, 0.0, 400.0, 200.0))
        self.assertAlmostEqual(err2, 0.0, delta=1e-9)
        # genuinely wrong aspect: 2 vs 4 -> 0.5 relative
        self.assertAlmostEqual(
            tk.aspect_err_ink((0.0, 0.0, 200.0, 100.0), (0.0, 0.0, 400.0, 100.0)),
            0.5,
            delta=1e-9,
        )
        # missing / degenerate boxes are "not measurable", never 0.0
        self.assertIsNone(tk.aspect_err_ink(None, (0, 0, 10, 10)))
        self.assertIsNone(tk.aspect_err_ink((0, 0, 10, 10), None))
        self.assertIsNone(tk.aspect_err_ink((0, 0, 0, 10), (0, 0, 10, 10)))
        self.assertIsNone(tk.aspect_err_ink((0, 0, 10, 10), (5, 5, 5, 9)))


class SvgToolkitBboxProvenanceTest(unittest.TestCase):
    """content_bbox_info / report flags / digest provenance (the gate-v2
    'instrument hole': a text-only trace behind the vendor white background
    produced a canvas-sized 'content box' that was SCORED as if measured)."""

    BACKDROP = ('<g id="background"><path d="M0 0H1024V1024H0Z" '
                'fill="#ffffff"/></g>')

    def text_only_doc(self):
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="1024" '
                'height="1024" viewBox="0 0 1024 1024">' + self.BACKDROP +
                '<text x="100" y="524" font-size="85">vector</text></svg>')

    def test_text_only_document_is_labelled_not_measured(self):
        doc = self.text_only_doc()
        info = tk.content_bbox_info(doc)
        self.assertEqual(info.source, "fallback-canvas")
        self.assertEqual(info.box, (0.0, 0.0, 1024.0, 1024.0))  # kept, records
        self.assertTrue(info.has_geometry)     # the backdrop IS geometry bytes
        self.assertFalse(info.has_nonbackdrop_geometry)
        self.assertTrue(info.text_only)
        self.assertFalse(info.no_geometry)     # geometry exists; it is backdrop
        self.assertFalse(info.image_only)
        rep = tk.parse_and_validate(doc)
        self.assertEqual(rep.bbox_source, "fallback-canvas")
        self.assertTrue(rep.text_only)
        d = tk.digest(doc, rep)
        self.assertEqual(d["bbox_source"], "fallback-canvas")
        self.assertTrue(d["text_only"])
        # the naive number still exists at the box level (it is the BOX that
        # is a fallback, and aspect_err_ink() is a pure box-vs-box function);
        # this is precisely the value gate v2 wrongly attributed to the arms
        self.assertGreater(
            tk.aspect_err_ink(info.box, (100.0, 450.0, 900.0, 560.0)), 0.8)

    def test_text_only_without_any_geometry(self):
        doc = ('<svg viewBox="0 0 1024 1024"><text x="10" y="20">hi</text>'
               '</svg>')
        info = tk.content_bbox_info(doc)
        self.assertIsNone(info.box)
        self.assertEqual(info.source, "none")
        self.assertTrue(info.no_geometry)
        self.assertTrue(info.text_only)
        rep = tk.parse_and_validate(doc)
        self.assertTrue(rep.no_geometry)
        self.assertEqual(tk.digest(doc, rep)["bbox_source"], "none")

    def test_image_only_document(self):
        # <image> carries no geometry we box: same fallback, image_only flag
        doc = ('<svg xmlns="http://www.w3.org/2000/svg" width="1024" '
               'height="1024" viewBox="0 0 1024 1024">' + self.BACKDROP +
               '<image href="x.png" x="0" y="0" width="1024" height="512"/>'
               '</svg>')
        info = tk.content_bbox_info(doc)
        self.assertEqual(info.source, "fallback-canvas")
        self.assertTrue(info.image_only)
        self.assertFalse(info.text_only)
        self.assertFalse(info.has_text)
        rep = tk.parse_and_validate(doc)
        self.assertTrue(rep.image_only)
        self.assertEqual(tk.digest(doc, rep)["image_only"], True)

    def test_image_only_without_geometry_or_text(self):
        doc = ('<svg viewBox="0 0 100 50"><image href="x.png" x="0" y="0" '
               'width="100" height="50"/></svg>')
        info = tk.content_bbox_info(doc)
        self.assertIsNone(info.box)
        self.assertEqual(info.source, "none")
        self.assertTrue(info.no_geometry)
        self.assertTrue(info.image_only)

    def test_text_plus_one_path_is_measurable_geometry(self):
        # the moment ONE real glyph-as-path exists, the box is the trace: the
        # text_only flag clears and the box is scored normally
        doc = ('<svg viewBox="0 0 1024 1024">' + self.BACKDROP +
               '<text x="10" y="20">hi</text>'
               '<path d="M200 300H700V800H200Z"/></svg>')
        info = tk.content_bbox_info(doc)
        self.assertEqual(info.source, "backdrop-dropped")
        self.assertEqual(info.box, (200.0, 300.0, 700.0, 800.0))
        self.assertTrue(info.has_text)
        self.assertFalse(info.text_only)
        rep = tk.parse_and_validate(doc)
        self.assertFalse(rep.text_only)
        self.assertEqual(tk.digest(doc, rep)["bbox_source"], "backdrop-dropped")

    def test_plain_geometry_document_source_is_geometry(self):
        doc = '<svg viewBox="0 0 100 100"><path d="M10 10H90V90H10Z"/></svg>'
        self.assertEqual(tk.content_bbox_info(doc).source, "geometry")

    def test_stroke_only_primitives_are_stroke_approx(self):
        # a box from <line>/<polyline> omits the stroke width: still a real
        # measurement (measurable), but labelled as an approximation
        doc = ('<svg viewBox="0 0 100 100"><line x1="0" y1="0" x2="80" '
               'y2="80" stroke="black" stroke-width="4"/></svg>')
        info = tk.content_bbox_info(doc)
        self.assertEqual(info.source, "stroke-approx")
        self.assertEqual(info.box, (0.0, 0.0, 80.0, 80.0))
        # a filled path alongside lifts the approximation label
        doc2 = ('<svg viewBox="0 0 100 100"><line x1="0" y1="0" x2="80" '
                'y2="80"/><path d="M10 10H20"/></svg>')
        self.assertEqual(tk.content_bbox_info(doc2).source, "geometry")


class SvgToolkitTidyDigestTest(unittest.TestCase):
    def test_tidy_preserves_validity(self):
        fixtures = [
            VALID_SVG,
            CUT_SVG,
            CUT_MID_ATTR_SVG,
            IMAGE_SVG,
            CONTROL_SVG,
            PRIMITIVES_SVG,
            BBOX_CUBIC_SVG,
            BBOX_REL_SVG,
            ARC_SVG,
        ]
        for doc in fixtures:
            with self.subTest(doc=doc[:40]):
                result = tk.tidy(doc)
                self.assertEqual(
                    tk.parse_and_validate(result.text).valid,
                    tk.parse_and_validate(doc).valid,
                )
                self.assertLessEqual(result.bytes_after, result.bytes_before)
                # geometry and attribute values are never rewritten
                self.assertEqual(
                    tk.content_bbox(result.text), tk.content_bbox(doc)
                )
                if doc is VALID_SVG:
                    self.assertTrue(result.trimmed)
                    self.assertIn("<!--", doc)
                    self.assertNotIn("<!--", result.text)
                    self.assertIn('d="M 10 10 C 100 0 100 100 50 50"', result.text)

    def test_tidy_drops_post_svg_chatter(self):
        # Deliberate asymmetry with the invariant above: post-</svg> chatter
        # is exactly what tidy (a) exists to remove, so a document that was
        # invalid *only* because of it becomes valid after tidy.
        doc = VALID_SVG + "\nDONE\n"
        self.assertFalse(tk.parse_and_validate(doc).valid)
        result = tk.tidy(doc)
        self.assertTrue(result.text.endswith("</svg>"))
        self.assertTrue(tk.parse_and_validate(result.text).valid)
        self.assertTrue(result.trimmed)

    def test_digest_capped(self):
        rep = tk.parse_and_validate(BIG_SVG)
        d = tk.digest(BIG_SVG, rep)
        s = json.dumps(d)
        self.assertLessEqual(len(s), 1536)
        self.assertTrue(d["valid"])
        self.assertEqual(d["n_paths"], 300)
        # a hostile budget still cannot blow the cap: worst-case shedding
        self.assertLessEqual(len(json.dumps(tk.digest(BIG_SVG, rep, max_bytes=64))), 64)
        self.assertLessEqual(len(json.dumps(tk.digest(BIG_SVG, rep, max_bytes=2))), 2)

    def test_digest_scrubs_control_sequences(self):
        rep = tk.parse_and_validate(CONTROL_SVG)
        self.assertTrue(rep.valid)  # the fixture is well-formed XML
        self.assertTrue(rep.control_seq_scrubbed)
        # the <text> channel really carries the digraph before scrubbing
        self.assertIn("<|", tk._text_sample(CONTROL_SVG, 200))
        self.assertIn("｜", CONTROL_SVG)  # U+FF5C fullwidth pipe variant
        d = tk.digest(CONTROL_SVG, rep)
        s = json.dumps(d)
        self.assertNotIn("<|", s)
        self.assertNotIn("|>", s)
        self.assertIn("im_start", s)  # neutralised, not silently deleted
        # _scrub_control_seqs guarantees: idempotent + digraph-free, even
        # when invisible chars or fullwidth forms hide the digraph.
        for probe in (
            "<|im_start|>x",
            "＜｜im_end｜＞",
            "<\u200b|zero-width-hidden",
            "a\u200c|>b",
            "\u2060<|\ufeffnested\u00ad|>",
        ):
            once = tk._scrub_control_seqs(probe)
            self.assertNotIn("<|", once)
            self.assertNotIn("|>", once)
            self.assertEqual(once, tk._scrub_control_seqs(once))


# ---------------------------------------------------------------------------
# N11/N12 tests (plan §4.1 N15 reserved these two rows in this file; the
# block above is the untouched N7/N15 toolkit suite). Both need PIL because
# the corpus is PNG and the source-ink read is PIL -- on a box without PIL
# they SKIP, they never fail, and everything above still runs PIL-free.
# ---------------------------------------------------------------------------

import hashlib
import shutil
import tempfile

try:  # module-level probe, never a hard import (the `[3.11]` CI rule)
    import PIL.Image  # noqa: F401

    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

import svg_corpus
import svg_fidelity

TRACE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
    '<rect x="100" y="100" width="312" height="312" fill="none" '
    'stroke="black" stroke-width="20"/>'
    "</svg>"
)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@unittest.skipUnless(_HAS_PIL, "PIL required to write/read the corpus PNGs")
class SvgCorpusFidelityTest(unittest.TestCase):
    #: the six §6.1 images whose PNG bytes the published gate pins
    PUBLISHED_GATE_JSON = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "benchmarks", "results", "unlimited_svg_preproc_gate_v1.json")

    def test_corpus_determinism(self):
        # N11 acceptance: two runs into two different dirs -> identical file
        # hashes. Fixed smaller size: fast, and exercises the same code path
        # the bench uses (DEFAULT_SIZE is covered by the CLI smoke run).
        dir_a = tempfile.mkdtemp(prefix="svg_corpus_a_")
        dir_b = tempfile.mkdtemp(prefix="svg_corpus_b_")
        try:
            corpus_a = svg_corpus.build_corpus(dir_a, size=128)
            corpus_b = svg_corpus.build_corpus(dir_b, size=128)
            self.assertEqual(len(corpus_a), len(svg_corpus.CORPUS_NAMES))
            self.assertEqual(len(svg_corpus.CORPUS_NAMES), 14)
            self.assertEqual(
                sorted(p.stem for p in corpus_a), sorted(svg_corpus.CORPUS_NAMES)
            )
            for pa, pb in zip(sorted(corpus_a), sorted(corpus_b)):
                self.assertEqual(pa.name, pb.name)
                self.assertEqual(_sha256(pa), _sha256(pb), "not deterministic: " + pa.name)
            man = svg_corpus.manifest(corpus_a)
            names = [row["name"] for row in man]
            self.assertEqual(names, sorted(names))  # manifest sorted by name
            self.assertEqual(set(names), set(svg_corpus.CORPUS_NAMES))
            for row in man:
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                box = row["ink_bbox"]
                self.assertIsNotNone(box, row["name"] + " has no ink")
                self.assertEqual(len(box), 4)
                self.assertGreater(box[2], box[0])
                self.assertGreater(box[3], box[1])
                self.assertGreater(row["aspect"], 0.0)
        finally:
            shutil.rmtree(dir_a, ignore_errors=True)
            shutil.rmtree(dir_b, ignore_errors=True)

    def test_corpus_expansion_names_and_coverage(self):
        # the expansion set (§6.3 annotation): 8 NEW rows over the classes the
        # six originals never covered, and the ORIGINAL SIX NAMES still first
        self.assertEqual(len(svg_corpus.ORIGINAL_CORPUS_NAMES), 6)
        self.assertEqual(svg_corpus.CORPUS_NAMES[:6], svg_corpus.ORIGINAL_CORPUS_NAMES)
        new = set(svg_corpus.CORPUS_NAMES) - set(svg_corpus.ORIGINAL_CORPUS_NAMES)
        self.assertEqual(new, {
            "pixel_icon_16", "pixel_icon_32", "pixel_icon_64",
            "wordmark_large", "wordmark_small", "barchart_dense",
            "thin_strokes", "document_layout"})
        self.assertEqual(len(svg_corpus.CORPUS_NAMES),
                         len(set(svg_corpus.CORPUS_NAMES)))  # no duplicates
        # every generator exists, and only the generators exist
        self.assertEqual(sorted(svg_corpus._GENERATORS),
                         sorted(svg_corpus.CORPUS_NAMES))

    @unittest.skipUnless(os.path.isfile(PUBLISHED_GATE_JSON),
                         "published gate JSON not present")
    def test_original_six_are_byte_identical_to_the_published_hashes(self):
        # THE FREEZE: benchmarks/results/unlimited_svg_preproc_gate_v1.json
        # publishes the six §6.1 sha256s, and the published corpus dir holds
        # those bytes. Regenerating at DEFAULT_SIZE must reproduce them
        # exactly, or every number in the published gate becomes unreproducible.
        with open(self.PUBLISHED_GATE_JSON, "r", encoding="utf-8") as fh:
            published = {row["name"]: row["sha256"]
                         for row in json.load(fh)["corpus"]["images"]}
        self.assertEqual(sorted(published), sorted(svg_corpus.ORIGINAL_CORPUS_NAMES))
        dir_a = tempfile.mkdtemp(prefix="svg_corpus_pub_")
        try:
            man = svg_corpus.manifest(svg_corpus.build_corpus(dir_a))
            got = {row["name"]: row["sha256"] for row in man}
            for name, want in published.items():
                self.assertEqual(got.get(name), want,
                                 "%s drifted from the published hash" % name)
        finally:
            shutil.rmtree(dir_a, ignore_errors=True)

    def test_pixel_art_block_sizes_are_real(self):
        # "KNOWN block sizes" is a claim about the PNG, not about the code:
        # every PIXEL_BLOCK_SIZES image must be uniform inside each block x
        # block cell, and must NOT be uniform at half that block (otherwise
        # the recorded period is meaningless for the resample probe).
        dir_a = tempfile.mkdtemp(prefix="svg_corpus_px_")
        try:
            paths = {p.stem: p for p in svg_corpus.build_corpus(dir_a, size=128)}
            from PIL import Image
            for name, block in svg_corpus.PIXEL_BLOCK_SIZES.items():
                if name == "pixelated_icon":
                    continue   # its upscale is size//64, so the block edge is
                               # only 8 px at DEFAULT_SIZE (and this test runs
                               # at 128, where it is 2 px): not a fixed period
                if name not in paths:
                    continue
                with Image.open(paths[name]) as im:
                    rgb = im.convert("RGB")
                w, h = rgb.size
                self.assertEqual(w % block, 0, name + " is not a whole number of blocks")
                self.assertEqual(h % block, 0, name + " is not a whole number of blocks")
                px = rgb.load()
                for y in range(0, h, block):
                    for x in range(0, w, block):
                        c0 = px[x, y]
                        for dy in range(block):
                            for dx in range(block):
                                self.assertEqual(
                                    px[x + dx, y + dy], c0,
                                    "%s: block at (%d,%d) is not flat" % (name, x, y))
                # the period really is `block`: a half-block step is not flat
                half = max(1, block // 2)
                self.assertTrue(
                    any(px[x, y] != px[x + half, y] or px[x, y] != px[x, y + half]
                        for y in range(0, h - half, half)
                        for x in range(0, w - half, half)),
                    "%s: no detail at half the recorded block size" % name)
        finally:
            shutil.rmtree(dir_a, ignore_errors=True)

    def test_corpus_at_default_size_is_deterministic_and_recorded(self):
        # the corpus_manifest()/manifest() contract for the NEW images at the
        # size the gate actually runs (512): two builds, two identical
        # manifests, ink_bbox + aspect recorded for every row.
        dir_a = tempfile.mkdtemp(prefix="svg_corpus_512a_")
        dir_b = tempfile.mkdtemp(prefix="svg_corpus_512b_")
        try:
            man_a = svg_corpus.manifest(svg_corpus.build_corpus(dir_a))
            man_b = svg_corpus.manifest(svg_corpus.build_corpus(dir_b))
            self.assertEqual(man_a, man_b)
            self.assertEqual(len(man_a), 14)
            for row in man_a:
                self.assertIsNotNone(row["aspect"], row["name"])
                self.assertIsNotNone(row["ink_bbox"], row["name"])
        finally:
            shutil.rmtree(dir_a, ignore_errors=True)
            shutil.rmtree(dir_b, ignore_errors=True)

    def test_score_without_renderer(self):
        # N12 acceptance row: with NO renderer resolvable the Score keeps
        # every Tier-1 metric (aspect_err_ink non-null), reports
        # renderer == "none", leaves both Tier-2 metrics None, and the CLI
        # exits 0 -- the gate is never blocked by a missing package (§5).
        tmp = tempfile.mkdtemp(prefix="svg_fidelity_")
        try:
            corpus = svg_corpus.build_corpus(os.path.join(tmp, "corpus"), size=128)
            src = next(p for p in corpus if p.name == "icon_ring.png")
            svg = os.path.join(tmp, "trace.svg")
            with open(svg, "w", encoding="utf-8") as fh:
                fh.write(TRACE_SVG)
            s = svg_fidelity.score(str(src), svg, renderer="none")
            self.assertEqual(s.renderer, "none")
            self.assertIsNone(s.iou_ink)
            self.assertIsNone(s.mae_luma)
            self.assertIsNotNone(s.aspect_err_ink)
            self.assertTrue(s.valid_xml)
            self.assertTrue(s.has_close)
            self.assertEqual(s.n_image_elems, 0)
            self.assertEqual(s.n_paths, 0)  # the fixture is a <rect>, no <path>
            self.assertEqual(s.viewBox, (0.0, 0.0, 512.0, 512.0))
            self.assertEqual(s.gen_tokens, 0)  # caller pass-through defaults
            self.assertEqual(s.wall_s, 0.0)
            # a square ring around a square source: aspect error is small
            self.assertLess(s.aspect_err_ink, 0.5)
            # Tier-1 purity does not silently acquire a renderer:
            s2 = svg_fidelity.score(str(src), svg, renderer="nonexistent-backend")
            self.assertEqual(s2.renderer, "none")
            self.assertIsNone(s2.iou_ink)
            # CLI path (main() return value == the process exit code)
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = svg_fidelity.main([str(src), svg, "--renderer", "none", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf_out.getvalue())
            self.assertEqual(payload["renderer"], "none")
            self.assertIsNone(payload["iou_ink"])
            self.assertIsNotNone(payload["aspect_err_ink"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless(_HAS_PIL, "PIL required")
    def test_score_text_only_aspect_is_not_measured(self):
        # THE GATE-V2 INSTRUMENT HOLE: a trace whose only content is <text>
        # behind the vendor full-canvas white background has NO content box —
        # the old code scored the CANVAS as if it were the trace (wordmark's
        # identical 0.7612 in every arm). The fixed contract: aspect_err_ink
        # is None (not measurable: can neither help nor hurt an arm) and the
        # naive number survives in aspect_err_unverified for records.
        tmp = tempfile.mkdtemp(prefix="svg_fidelity_textonly_")
        try:
            corpus = svg_corpus.build_corpus(os.path.join(tmp, "corpus"),
                                             size=128)
            # a NON-square ink box: the naive canvas comparison must be a
            # big fake number, which is exactly what must now be excluded
            src = next(p for p in corpus if p.name == "wordmark.png")
            ink, _mask = svg_fidelity.ink_bbox_and_mask(str(src))
            self.assertIsNotNone(ink)
            self.assertNotAlmostEqual(ink[2] - ink[0], ink[3] - ink[1], places=1)
            svg = os.path.join(tmp, "trace.svg")
            with open(svg, "w", encoding="utf-8") as fh:
                fh.write('<svg xmlns="http://www.w3.org/2000/svg" '
                         'width="1024" height="1024" viewBox="0 0 1024 1024">'
                         '<g id="background"><path d="M0 0H1024V1024H0Z" '
                         'fill="#fff"/></g>'
                         '<text x="100" y="524" font-size="85">vector</text>'
                         '</svg>')
            s = svg_fidelity.score(str(src), svg, renderer="none")
            self.assertIsNone(s.aspect_err_ink)      # NOT MEASURABLE
            self.assertEqual(s.bbox_source, "fallback-canvas")
            self.assertIsNotNone(s.aspect_err_unverified)
            # the kept number is exactly the naive box-vs-box computation
            self.assertAlmostEqual(
                s.aspect_err_unverified,
                tk.aspect_err_ink((0.0, 0.0, 1024.0, 1024.0), ink), places=12)
            # and it is the same number for EVERY arm: that is the proof the
            # old metric measured the source image, not the trace
            self.assertGreater(s.aspect_err_unverified, 0.3)
            # a measurable document is untouched by the rule
            s2 = svg_fidelity.score(str(src), TRACE_SVG, renderer="none")
            self.assertIsNotNone(s2.aspect_err_ink)
            self.assertIsNone(s2.aspect_err_unverified)
            self.assertEqual(s2.bbox_source, "geometry")
            # JSON record carries the new fields (gate JSON is the record)
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = svg_fidelity.main([str(src), svg, "--renderer", "none",
                                        "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf_out.getvalue())
            self.assertIsNone(payload["aspect_err_ink"])
            self.assertIsNotNone(payload["aspect_err_unverified"])
            self.assertEqual(payload["bbox_source"], "fallback-canvas")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# M2 guard, post-merge contract (plan §4.2 M2 / finding 14, revised once
# upstream shipped deepseek2-ocr as a first-class CHAT preset — FAQ
# Q18/Q19): inspect_gguf() stays a pure inspector (it is called by --audit and
# the TUI and must never exit), and main() PROFILES the arch like any other
# chat arch — the old refusal (exit 2) is gone because the same arch string
# now names a legitimately-installed chat preset.  The ./modchip svg tool
# path never goes through this profiler at all.
# ---------------------------------------------------------------------------
class SvgArchProfilerGuardTest(unittest.TestCase):

    @staticmethod
    def _svg_profile_info(path: str):
        """Fully-populated deepseek2-ocr GGUFModelInfo (same field values as
        upstream's test_unlimited_svg_deepseek2_ocr_launch_profile), so main()
        can be exercised end-to-end on a header-only synthetic file."""
        import llama_modchip
        return llama_modchip.GGUFModelInfo(
            path=path,
            filename=os.path.basename(path),
            file_size_gib=2.22,
            arch="deepseek2-ocr",
            name="Unlimited SVG",
            block_count=12,
            context_length=32768,
            embedding_length=1280,
            head_count=10,
            attn_layers=12,
            ssm_layers=0,
            total_kv_heads=120,
            key_length=128,
            value_length=128,
            kv_bytes_per_tok_fp16=61440,
            kv_bytes_per_tok_q8q4=61440,
            expert_count=64,
            expert_used_count=6,
            expert_shared_count=2,
            expert_ffn_length=896,
            expert_shared_ffn_length=1792,
            expert_weights_norm=True,
            expert_weights_scale=1.0,
            effective_expert_units=8,
            has_mtp=False,
            ple_dim=0,
        )

    @staticmethod
    def _write_minimal_svg_gguf(path: str) -> None:
        """Synthetic GGUF v3 header: 0 tensors, one KV pair (the architecture).

        A few dozen bytes — no tensors, no data, nothing but what inspect_gguf
        reads before it starts using .get() defaults (plan §7 step 13).
        """
        import struct

        def kv_string(key: str, value: str) -> bytes:
            kb = key.encode("utf-8")
            vb = value.encode("utf-8")
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb

        with open(path, "wb") as fh:
            fh.write(b"GGUF")
            fh.write(struct.pack("<I", 3))    # version
            fh.write(struct.pack("<Q", 0))    # n_tensors
            fh.write(struct.pack("<Q", 1))    # n_kv
            fh.write(kv_string("general.architecture", "deepseek2-ocr"))

    def test_inspect_gguf_does_not_exit_on_svg_arch(self):
        import llama_modchip

        tmp = tempfile.mkdtemp(prefix="svg_m2_")
        try:
            gguf = os.path.join(tmp, "Unlimited-SVG-Q8_0.gguf")
            self._write_minimal_svg_gguf(gguf)

            # the inspector stays pure: no SystemExit, no exception, and it
            # recognises the arch (both surfaces depend on that).
            try:
                info = llama_modchip.inspect_gguf(gguf)
            except SystemExit as exc:  # pragma: no cover - the regression
                self.fail(f"inspect_gguf() must never sys.exit on the helper arch (finding 14), got SystemExit({exc.code})")
            self.assertEqual(info.arch, "deepseek2-ocr")
            # arch_summary / profile inputs must not blow up either (--audit path)
            self.assertIsInstance(info.arch_summary, str)
            # post-merge: there is no arch-based refusal set to consult — the
            # profiler must not re-grow one (the real launch path is covered
            # by test_llama_modchip_launch.test_unlimited_svg_deepseek2_ocr_launch_profile).
            self.assertFalse(
                hasattr(llama_modchip, "SVG_ARCHS"),
                "SVG_ARCHS was the pre-upstream refusal marker; deepseek2-ocr is a chat arch now (FAQ Q18) — drop any re-addition or narrow it to our artefact paths",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_main_profiles_svg_arch_instead_of_refusing(self):
        """main() --model <deepseek2-ocr gguf> --print-cmd returns 0 and emits
        upstream's flags — the OLD exit-2 refusal must never come back."""
        from unittest import mock
        import llama_modchip
        from test_llama_modchip_launch import _hardware

        tmp = tempfile.mkdtemp(prefix="svg_m2_main_")
        try:
            gguf = os.path.join(tmp, "Synchopate-Unlimited-SVG-MaxQ.gguf")
            self._write_minimal_svg_gguf(gguf)
            mmproj = os.path.join(tmp, "mmproj-Unlimited-SVG-F16.gguf")
            open(mmproj, "wb").close()

            # The synthetic GGUF carries only the arch key; inject the real
            # header fields (and a deterministic 16 GiB host) so the ONLY
            # thing under test is main()'s arch handling + launch emission.
            profile_info = self._svg_profile_info(gguf)
            buf_out, buf_err = io.StringIO(), io.StringIO()
            old_argv = sys.argv
            try:
                sys.argv = ["llama_modchip.py", "--model", gguf, "--print-cmd"]
                with mock.patch.object(llama_modchip, "probe_hardware", return_value=_hardware(16.0)), \
                     mock.patch.object(llama_modchip, "inspect_gguf", return_value=profile_info), \
                     redirect_stdout(buf_out), redirect_stderr(buf_err):
                    rc = llama_modchip.main()
            finally:
                sys.argv = old_argv
            out = buf_out.getvalue()
            self.assertEqual(rc, 0, f"main() must profile the chat preset, got rc={rc}: {out + buf_err.getvalue()}")
            self.assertNotIn("Use ./modchip svg run", out)   # the old refusal is gone
            # upstream's shipped flags for deepseek2-ocr (policy: chat surface wins)
            self.assertIn("--jinja", out)
            self.assertIn(f"--mmproj {mmproj}", out)
            self.assertIn("--flash-attn on", out)
            self.assertIn("-c 32768", out)
            self.assertIn("--cache-type-k f16 --cache-type-v f16", out)
            self.assertNotIn("--reasoning-format", out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# MINOR 1 — rotated-arc fallback must be the AABB of the ROTATED ellipse
# ---------------------------------------------------------------------------

class RotatedArcBBoxTest(unittest.TestCase):
    # ellipse rx=100 ry=10 rotated 45°, endpoints at t=0 and t=90° of
    # p(t) = R(45°) · (100 cos t, 10 sin t)  — a 90° arc.
    PHI = math.radians(45.0)
    P0 = (100 * math.cos(PHI), 100 * math.sin(PHI))            # 70.7107, 70.7107
    P1 = (-10 * math.sin(PHI), 10 * math.cos(PHI))             # -7.0711, 7.0711
    # true half-extents of the rotated ellipse
    HW = math.hypot(100 * math.cos(PHI), 10 * math.sin(PHI))   # 71.0634
    HH = math.hypot(100 * math.sin(PHI), 10 * math.cos(PHI))   # 71.0634

    def test_rotated_arc_box_reaches_true_extent(self):
        pts = tk._arc_reachable_points(*self.P0, *self.P1, 100, 10, 45, 0, 1)
        self.assertTrue(pts)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        # the OLD fallback returned cx±rx / cy±ry — here y capped at ±10,
        # which did not even contain the arc's own endpoint at y = 70.71.
        self.assertAlmostEqual(max(ys), self.HH, delta=1e-9)
        self.assertAlmostEqual(min(ys), -self.HH, delta=1e-9)
        self.assertAlmostEqual(max(xs), self.HW, delta=1e-9)
        self.assertAlmostEqual(min(xs), -self.HW, delta=1e-9)
        self.assertGreater(max(ys), 71.0)   # the review's "71.1", not 10
        # the box must contain both endpoints of the arc
        for px, py in (self.P0, self.P1):
            self.assertLessEqual(min(xs), px)
            self.assertLessEqual(min(ys), py)
        # end-to-end through content_bbox (float noise from the parser path)
        d = "M%.4f %.4fA100 10 45 0 1 %.4f %.4f" % (*self.P0, *self.P1)
        box = tk.content_bbox('<svg viewBox="-120 -120 240 240"><path d="%s"/></svg>' % d)
        self.assertAlmostEqual(box[1], -self.HH, delta=1e-3)
        self.assertAlmostEqual(box[3], self.HH, delta=1e-3)

    def test_unrotated_arc_box_unchanged(self):
        # regression guard: corpus-style donut, two 370-radius half arcs —
        # the unrotated branch (exact sweep extremes) is untouched by MINOR 1
        pts = tk._arc_reachable_points(512, 142, 512, 882, 370, 370, 0, 1, 1)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.assertAlmostEqual(min(xs), 512.0)   # this half only reaches x=512
        self.assertAlmostEqual(min(ys), 142.0)
        self.assertAlmostEqual(max(ys), 882.0)
        ring = ('<svg viewBox="0 0 1024 1024"><path '
                'd="M512 142A370 370 0 1 1 512 882 370 370 0 1 1 512 142Z"/></svg>')
        self.assertEqual(tk.content_bbox(ring), (142.0, 142.0, 882.0, 882.0))


# ---------------------------------------------------------------------------
# MINOR 7 (MCP half) — the envelope ladder must re-test, revert, and CAP
# ---------------------------------------------------------------------------

class McpEnvelopeLadderTest(unittest.TestCase):
    """mcp_raster_to_svg is stdlib-only and side-effect-free to import, so
    its envelope path is testable without a server."""

    class _Res:
        """Stand-in for svg_helper.SvgResult: only .envelope() is used."""
        ok = True

        def __init__(self, env):
            self._env = env
            self.path = env.get("path", "/tmp/x.svg")

        def envelope(self, inline="digest"):
            return dict(self._env)

    @staticmethod
    def _big_env():
        return {"ok": True, "path": "/very/long/" + "d" * 4000 + "/out.svg",
                "bytes": 1234, "sha256": "a" * 64, "valid": True,
                "warnings": ["w%d" % i for i in range(60)],
                "gen_tokens": 12, "wall_ms": 34, "resume_used": False,
                "mode": "icon",
                "digest": {"tokens": [{"i": i} for i in range(200)]}}

    def test_oversize_envelope_is_capped(self):
        import mcp_raster_to_svg as mcp
        env = self._big_env()
        text = mcp._envelope_text(self._Res(env), "digest")
        self.assertLessEqual(len(text.encode("utf-8")), mcp.MAX_ENVELOPE_BYTES)
        json.loads(text)                      # still parseable JSON
        self.assertIn("out.svg", text)        # path degraded to its basename

    def test_ladder_is_the_shared_svg_helper_implementation(self):
        # the two sides cannot drift: MCP delegates to the very same function
        import mcp_raster_to_svg as mcp
        import svg_helper as sh
        env = self._big_env()
        text = mcp._envelope_text(self._Res(env), "digest")
        self.assertEqual(text, sh._envelope_json(env, limit=mcp.MAX_ENVELOPE_BYTES))

    def test_small_envelope_untouched(self):
        # no degradation when the envelope already fits (fast path intact)
        import mcp_raster_to_svg as mcp
        env = {"ok": True, "path": "/tmp/x.svg", "bytes": 10, "sha256": "b" * 64,
               "valid": True, "warnings": [], "gen_tokens": 1, "wall_ms": 2,
               "resume_used": False, "mode": "icon", "digest": {"n": 1}}
        text = mcp._envelope_text(self._Res(env), "digest")
        self.assertEqual(text, json.dumps(env, separators=(",", ":")))


if __name__ == "__main__":
    unittest.main()
