#!/usr/bin/env python3
"""
svg_toolkit.py — stdlib-only SVG validation, tidy, and agent-facing digest
===========================================================================
Part of the Unlimited-SVG raster->vector helper (ARCHITECTURE_PLAN
§4.1 N7). Everything here runs on CPython 3.11 with the standard library
alone (the `[3.11]` rule): no PIL, no numpy, no external renderer, no
network, no files. This is the Tier-1 purity requirement of §5 — the hard
gate metrics (``valid_xml``, ``truncated``, ``n_image_elems``,
``has_close_tag``, ``aspect_err_ink``) must be computable on a PC that only
has ``python3`` + ``numpy`` installed.

Public surface:
  SvgReport           structural facts about one SVG document
  parse_and_validate  never raises; malformed/truncated input becomes a report
  content_bbox        bbox of drawn geometry from `d` data + simple primitives
  content_bbox_info   the same box PLUS its provenance (bbox_source, flags): a
                      box that is only the canvas (text/image-only trace) is a
                      FALLBACK, not a measurement — callers must not score it
  tidy                provably-safe trimming (post-</svg>, comments, gaps)
  digest              <=1536 B JSON-serialisable summary for the agent
  _scrub_control_seqs neutralises chat-template / tool-call control literals
  aspect_err_ink      Tier-1 discriminator: SVG content box vs source ink box

Design notes:
  * ``tidy`` deliberately never re-emits geometry: it only deletes bytes
    between/after markup, so ``parse_and_validate(tidy(x)).valid ==
    parse_and_validate(x).valid`` holds (O3 in §10: no minifier, no
    coordinate rewriting).
  * Only the agent-facing ``digest`` is scrubbed; the ``.svg`` written to
    disk must stay byte-faithful to what the model produced (§8/§10-15).
  * Offsets (``last_good_offset``) are indices into the ``str``; for the
    ASCII/UTF-8-with-ASCII-markup documents the model emits they equal the
    byte offset, which is what the resume-and-stitch caller needs.
"""

from __future__ import annotations

import html
import json
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Box = Tuple[float, float, float, float]

# The replacement for the "<|" and "|>" digraphs: U+00A6 BROKEN BAR keeps the
# visual hint for a human reader but is inert for the gateway's DSML parser
# (gateway/sse_gateway.py:310-500) and is stable under NFKC, which keeps
# _scrub_control_seqs idempotent.
_PIPE_SAFE = "\u00a6"

# Zero-width / invisible code points used to smuggle control sequences past a
# naive substring check, plus SOFT HYPHEN. Stripped before NFKC so that
# "<​|" (with a hidden space) still collapses into the digraph and gets
# neutralised.
_INVISIBLE_RE = re.compile("[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]")

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SVG_CLOSE_RE = re.compile(r"</\s*svg\s*>", re.IGNORECASE)
_XML_NS = "{http://www.w3.org/2000/svg}"

# Start-tag sniff used when the document does not parse (truncated output):
# counts every tag that at least *started*, comments stripped first.
_START_TAG_RE = re.compile(r"<([A-Za-z_][\w.\-]*)")
# A full tag: name + attributes + the closing ">". Attribute values are
# matched quote-aware so a ">" inside a quoted value cannot end the match.
_FULL_TAG_RE = re.compile(
    r"<(/?)([A-Za-z_][\w.\-]*)((?:\"[^\"]*\"|'[^']*'|[^'\">])*)>", re.DOTALL
)
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_ATTR_RE = re.compile(r"([\w:.\-]+)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
_D_ATTR_RE = re.compile(
    r"""(?<![\w:.\-])d\s*=\s*(?:"([^"]*)"|'([^']*)')"""
)
_PRIMITIVE_RE = re.compile(
    r"<(rect|circle|ellipse|line|polyline|polygon)\b((?:\"[^\"]*\"|'[^']*'|[^'\">])*)>"
)
_TEXT_ELEM_RE = re.compile(
    r"<text\b[^>]*>(.*?)</text\s*>", re.DOTALL | re.IGNORECASE
)
# Presence probes used by content_bbox_info: a document whose "content" is
# only <text> or only <image> has NO geometry we can box, and the canvas
# fallback that produces must be labelled as such (see BboxInfo.source).
_TEXT_TAG_RE = re.compile(r"<text\b", re.IGNORECASE)
_IMAGE_TAG_RE = re.compile(r"<image\b", re.IGNORECASE)
_PATH_CMDS = "MmLlHhVvCcSsQqTtAaZz"

#: content_bbox_info().source values — HOW the returned box was obtained.
#:   geometry          real path/primitive coordinates, nothing dropped
#:   backdrop-dropped  real coordinates after removing full-canvas backdrops
#:   stroke-approx     only stroked line/polyline primitives contributed; the
#:                     coordinate box ignores stroke width (an approximation
#:                     of the painted box, still a measurement)
#:   fallback-canvas   NO content geometry survived: the "box" is the canvas
#:                     (text-only / image-only / backdrop-only documents).
#:                     NOT MEASURABLE — aspect comparisons against it compare
#:                     the canvas, not the trace, and must be reported None.
#:   none              no geometry at all; no box returned (content_bbox = None)
BBOX_SOURCE_GEOMETRY = "geometry"
BBOX_SOURCE_BACKDROP_DROPPED = "backdrop-dropped"
BBOX_SOURCE_STROKE_APPROX = "stroke-approx"
BBOX_SOURCE_FALLBACK_CANVAS = "fallback-canvas"
BBOX_SOURCE_NONE = "none"


@dataclass
class SvgReport:
    """Structural facts about one (possibly broken) SVG document."""

    valid: bool = False
    closed: bool = False
    root_tag: str = ""
    n_elements: Dict[str, int] = field(default_factory=dict)
    n_paths: int = 0
    n_image_elems: int = 0
    has_viewBox: bool = False
    viewBox: Optional[Box] = None
    content_bbox: Optional[Box] = None
    #: how content_bbox was obtained: see BBOX_SOURCE_* constants
    #: ("fallback-canvas" means the box is the canvas, NOT the trace)
    bbox_source: str = BBOX_SOURCE_NONE
    #: True: the document has <text> but no non-backdrop geometry — its only
    #: content is text, so any "content box" is a canvas fallback.
    text_only: bool = False
    #: True: no path/primitive geometry at all (empty or markup-only document)
    no_geometry: bool = False
    #: True: the document's only visual elements are <image> (no geometry,
    #: no text) — same not-measurable situation as text_only.
    image_only: bool = False
    warnings: List[str] = field(default_factory=list)
    last_good_offset: int = 0
    control_seq_scrubbed: bool = False


@dataclass
class TidyResult:
    """Outcome of tidy(): the cleaned text plus byte accounting."""

    text: str
    bytes_before: int
    bytes_after: int
    trimmed: bool


def _local(tag: str) -> str:
    """Strip a '{namespace}' (parsed) or 'prefix:' (raw) tag qualifier."""
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[-1]
    return tag.split(":", 1)[-1] if ":" in tag else tag


def _scrub_control_seqs(s: str) -> str:
    """Neutralise chat-template / tool-call control literals in one string.

    Pipeline: (1) drop invisible code points (U+200B..U+200F, U+2060, U+FEFF,
    U+00AD) that could hide a digraph; (2) NFKC so fullwidth forms collapse
    (U+FF5C FULLWIDTH VERTICAL LINE -> '|', U+FF1C -> '<', U+FF1E -> '>');
    (3) replace the "<|" and "|>" digraphs with U+00A6 BROKEN BAR.

    Guarantees: the output contains neither "<|" nor "|>"; the function is
    idempotent (NFKC is idempotent, the invisibles are gone, the digraphs
    are gone and cannot be re-created) and deterministic (pure function of
    the input). Non-str input is returned unchanged so digest() can be
    defensive about every value it emits.
    """
    if not isinstance(s, str):
        return s
    out = _INVISIBLE_RE.sub("", s)
    out = unicodedata.normalize("NFKC", out)
    out = out.replace("<|", "<" + _PIPE_SAFE)
    out = out.replace("|>", _PIPE_SAFE + ">")
    return out


def _needs_scrub(s: str) -> bool:
    """True when _scrub_control_seqs would change s (invisibles, fullwidth
    or digraph forms present)."""
    return _scrub_control_seqs(s) != s


def _parse_viewbox(raw: Optional[str]) -> Optional[Box]:
    """Parse an SVG viewBox attribute ('minx miny w h', comma-or-space
    separated) into a float tuple, or None when absent/malformed."""
    if not raw:
        return None
    parts = [p for p in re.split(r"[\s,]+", raw.strip()) if p]
    if len(parts) != 4:
        return None
    try:
        return tuple(float(p) for p in parts)  # type: ignore[return-value]
    except ValueError:
        return None


def _attrs_of(attr_text: str) -> Dict[str, str]:
    """Extract attribute name->value pairs from a raw tag-attribute run."""
    out: Dict[str, str] = {}
    for m in _ATTR_RE.finditer(attr_text):
        name = m.group(1)
        value = m.group(2) if m.group(2) is not None else m.group(3)
        out[name.lower()] = value
    return out


def _scan_document(svg_text: str) -> Tuple[int, Optional[int], bool]:
    """Single pass over raw markup tracking which elements *completed*.

    Returns (last_complete_end, root_close_end, saw_any_tag):
      last_complete_end -- offset just past the end tag (or "/>") of the last
        element whose closing marker was seen, deepest-first; 0 if none.
      root_close_end    -- offset just past the last close of the FIRST tag
        of the document (the root), i.e. the safe stitch point for a
        document that was cut after "</svg>"; None if the root never closed.
      saw_any_tag       -- False for text with no recognisable tag at all.
    """
    stack: List[str] = []
    root_name: Optional[str] = None
    saw_any = False
    last_complete = 0
    root_close: Optional[int] = None
    for m in _FULL_TAG_RE.finditer(svg_text):
        saw_any = True
        closing, name, attrs = m.group(1), m.group(2), m.group(3)
        if root_name is None:
            root_name = name
        if closing:
            # Pop the matching open; tolerate unbalanced closes by ignoring
            # them (the XML parser is the arbiter of validity, this scan
            # only locates stitch offsets in text that will NOT parse).
            if name in stack:
                while stack[-1] != name:
                    stack.pop()
                stack.pop()
                if not stack:
                    root_close = m.end()
                if name != root_name:
                    last_complete = m.end()
            continue
        if attrs.rstrip().endswith("/"):
            if not stack and name == root_name:
                root_close = m.end()
            last_complete = m.end()
            continue
        stack.append(name)
    return last_complete, root_close, saw_any


def parse_and_validate(svg_text: str) -> SvgReport:
    """Parse an SVG document into an SvgReport. NEVER raises.

    Well-formed documents get exact per-tag element counts from the parsed
    tree; truncated ones fall back to a regex scan so the report is still
    useful (counts then include tags that started but were cut). A document
    whose root element was opened but never closed (or that was cut mid
    attribute / mid ``d=``) gets warnings ∋ "truncated" and a
    ``last_good_offset`` just past the last complete element, which is the
    stitch point the resume path (N8 _resume) appends onto.
    """
    if svg_text is None:
        svg_text = ""
    rep = SvgReport()
    rep.control_seq_scrubbed = _needs_scrub(svg_text)
    rep.closed = _SVG_CLOSE_RE.search(svg_text) is not None
    info = content_bbox_info(svg_text)
    rep.content_bbox = info.box
    rep.bbox_source = info.source
    rep.text_only = info.text_only
    rep.no_geometry = info.no_geometry
    rep.image_only = info.image_only

    parse_error: Optional[str] = None
    root = None
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:  # malformed OR truncated: report, never raise
        parse_error = str(exc)
    except Exception as exc:  # defensive: ET can raise ValueError on nil bytes
        parse_error = str(exc)

    if root is not None:
        rep.root_tag = _local(root.tag)
        counts: Dict[str, int] = {}
        for el in root.iter():
            name = _local(el.tag) if isinstance(el.tag, str) else ""
            if not name:
                continue
            counts[name] = counts.get(name, 0) + 1
        rep.n_elements = counts
    else:
        rep.warnings.append("malformed")
        if parse_error:
            rep.warnings.append("xml: " + parse_error[:120])
        stripped = _COMMENT_RE.sub("", svg_text)
        counts = {}
        for m in _START_TAG_RE.finditer(stripped):
            name = _local(m.group(1))
            counts[name] = counts.get(name, 0) + 1
        rep.n_elements = counts
        first = _START_TAG_RE.search(stripped)
        rep.root_tag = _local(first.group(1)) if first else ""

    rep.n_paths = rep.n_elements.get("path", 0)
    rep.n_image_elems = rep.n_elements.get("image", 0)

    # viewBox from the parsed root, else from the raw "<svg ...>" open tag.
    vb_raw: Optional[str] = None
    if root is not None:
        vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if vb_raw is None and root.tag == _XML_NS + "svg":
            vb_raw = root.attrib.get("viewBox")
    if vb_raw is None:
        m = re.search(r"<svg\b((?:\"[^\"]*\"|'[^']*'|[^'\">])*)>", svg_text, re.IGNORECASE)
        if m:
            vb_raw = _attrs_of(m.group(1)).get("viewbox")
    vb = _parse_viewbox(vb_raw)
    rep.has_viewBox = vb is not None
    rep.viewBox = vb

    last_complete, root_close, saw_any = _scan_document(svg_text)
    rep.last_good_offset = root_close if root_close is not None else last_complete

    if rep.root_tag.lower() != "svg":
        rep.warnings.append("root-not-svg")
    truncated = root is None and not rep.closed and saw_any
    if truncated:
        rep.warnings.append("truncated")
    rep.valid = root is not None and rep.root_tag.lower() == "svg" and rep.closed
    return rep


def _arc_reachable_points(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    rx: float,
    ry: float,
    phi_deg: float,
    large_arc: float,
    sweep: float,
) -> List[Tuple[float, float]]:
    """Axis extremes an elliptical arc actually sweeps through.

    An arc's endpoints alone UNDERSTATE the geometry it paints: the vendor's
    donut is `M512 142A370 370 0 1 1 512 882 ...`, whose two endpoints share an
    x, so an endpoint-only box calls a circle 20 px wide. This is the
    endpoint-to-centre reparametrisation of SVG 1.1 F.6.5/F.6.6 plus the
    four candidate angles where x or y is extremal - geometry, not a
    rasteriser (§5 rejects a renderer, not a bounding box). Rotated arcs
    fall back to the AXIS-ALIGNED box of the whole rotated ellipse — an
    over-approximation of the arc that is nevertheless a true bound; the
    ellipse's own axis box (cx±rx, cy±ry) is NOT one: with rx=100 ry=10 and
    a 45° rotation the ellipse reaches y = ±71.1, far outside cy±10.
    """
    rx, ry = abs(rx), abs(ry)
    if rx <= 0 or ry <= 0 or (x1 == x2 and y1 == y2):
        return []
    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p = cos_p * dx + sin_p * dy
    y1p = -sin_p * dx + cos_p * dy
    lam = (x1p / rx) ** 2 + (y1p / ry) ** 2
    if lam > 1.0:  # radii too small: the spec scales them up
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    if den <= 0:
        return []
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    co = (1.0 if large_arc != sweep else -1.0) * math.sqrt(max(0.0, num / den))
    cxp = co * rx * y1p / ry
    cyp = -co * ry * x1p / rx
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0
    two_pi = 2.0 * math.pi
    theta1 = math.atan2((y1p - cyp) / ry, (x1p - cxp) / rx)
    dtheta = math.atan2((-y1p - cyp) / ry, (-x1p - cxp) / rx) - theta1
    dtheta %= two_pi
    if sweep == 0 and dtheta > 0:
        dtheta -= two_pi
    elif sweep == 1 and dtheta < 0:
        dtheta += two_pi

    def swept(t: float) -> bool:
        off = (t - theta1) % two_pi if dtheta > 0 else (theta1 - t) % two_pi
        return off <= abs(dtheta) + 1e-9

    pts: List[Tuple[float, float]] = []
    if abs(sin_p) < 1e-9:  # unrotated (every trace seen in practice)
        for t in (0.0, math.pi / 2, math.pi, 3.0 * math.pi / 2):
            if swept(t):
                pts.append((cx + rx * math.cos(t), cy + ry * math.sin(t)))
    else:
        # MINOR 1: axis-aligned bounding box of the ROTATED ellipse.
        # x(t) = cx + rx*cos(phi)*cos t + ry*sin(phi)*sin t, so its half
        # extent is hypot(rx*cos phi, ry*sin phi); y(t) likewise with the
        # sin/cos pair swapped.  (The old cx±rx / cy±ry was the ellipse's
        # OWN axis box, which is not a bound once phi != 0.)
        hw = math.hypot(rx * cos_p, ry * sin_p)
        hh = math.hypot(rx * sin_p, ry * cos_p)
        for px in (cx - hw, cx + hw):
            for py in (cy - hh, cy + hh):
                pts.append((px, py))
    return pts


def _path_points(d: str) -> Optional[List[Tuple[float, float]]]:
    """Absolute anchor + control points of one path ``d`` string.

    Tracks the current point so relative commands (lower-case) are offset
    correctly, expands implicit repeated parameter groups (and the M->L /
    m->l implicit lineto rule), reflects control points for S/T, and parses
    arc flags as single digits so packed forms like "a25,25 0 0150 50"
    survive. Returns None when the data is malformed (coordinates before a
    command, or a parameter group that runs out mid-way) so the caller can
    skip the path instead of failing.
    """
    pts: List[Tuple[float, float]] = []
    n = len(d)
    i = 0
    cx = cy = 0.0  # current point
    sx = sy = 0.0  # subpath start
    last_ctrl: Optional[Tuple[float, float]] = None  # last curve control point
    cmd: Optional[str] = None

    def skip_sep(pos: int) -> int:
        while pos < n and (d[pos].isspace() or d[pos] == ","):
            pos += 1
        return pos

    def number(pos: int) -> Optional[Tuple[float, int]]:
        pos = skip_sep(pos)  # numbers may be space- or comma-separated
        m = _NUMBER_RE.match(d, pos)
        if not m:
            return None
        try:
            return float(m.group(0)), m.end()
        except ValueError:
            return None

    def flag(pos: int) -> Optional[Tuple[float, int]]:
        # large-arc / sweep flags are single 0/1 digits; parsing them as
        # full numbers would glue "0 1 50" packed as "0150" into 150.
        if pos < n and d[pos] in "01":
            return float(d[pos]), pos + 1
        return None

    while True:
        i = skip_sep(i)
        if i >= n:
            return pts  # input cleanly exhausted; Z-terminated docs end here
        if d[i].isalpha():
            cmd = d[i]
            i += 1
        if cmd is None:
            return None  # coordinates before any command
        low = cmd.lower()
        if low == "z":
            cx, cy = sx, sy
            pts.append((cx, cy))
            last_ctrl = None
            cmd = None  # a Z takes no parameters; require a fresh command
            continue
        first_group = True
        while True:
            rel = cmd.islower()
            if low in ("m", "l"):
                got_x = number(i)
                if got_x is None:
                    return None if first_group else pts
                x, i = got_x
                got_y = number(i)
                if got_y is None:
                    return None if first_group else pts
                y, i = got_y
                if rel:
                    x, y = cx + x, cy + y
                pts.append((x, y))
                cx, cy = x, y
                if low == "m":
                    sx, sy = x, y
                last_ctrl = None
            elif low == "h":
                got = number(i)
                if got is None:
                    return None if first_group else pts
                x, i = got
                cx = cx + x if rel else x
                pts.append((cx, cy))
                last_ctrl = None
            elif low == "v":
                got = number(i)
                if got is None:
                    return None if first_group else pts
                y, i = got
                cy = cy + y if rel else y
                pts.append((cx, cy))
                last_ctrl = None
            elif low == "c":
                vals = []
                for _ in range(6):
                    got = number(i)
                    if got is None:
                        return None if first_group else pts
                    vals.append(got[0])
                    i = got[1]
                x1, y1, x2, y2, x, y = vals
                if rel:
                    x1, y1 = cx + x1, cy + y1
                    x2, y2 = cx + x2, cy + y2
                    x, y = cx + x, cy + y
                pts.append((x1, y1))
                pts.append((x2, y2))
                pts.append((x, y))
                cx, cy = x, y
                last_ctrl = (x2, y2)
            elif low == "s":
                vals = []
                for _ in range(4):
                    got = number(i)
                    if got is None:
                        return None if first_group else pts
                    vals.append(got[0])
                    i = got[1]
                x2, y2, x, y = vals
                if rel:
                    x2, y2 = cx + x2, cy + y2
                    x, y = cx + x, cy + y
                if last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                pts.append((x1, y1))
                pts.append((x2, y2))
                pts.append((x, y))
                cx, cy = x, y
                last_ctrl = (x2, y2)
            elif low == "q":
                vals = []
                for _ in range(4):
                    got = number(i)
                    if got is None:
                        return None if first_group else pts
                    vals.append(got[0])
                    i = got[1]
                x1, y1, x, y = vals
                if rel:
                    x1, y1 = cx + x1, cy + y1
                    x, y = cx + x, cy + y
                pts.append((x1, y1))
                pts.append((x, y))
                cx, cy = x, y
                last_ctrl = (x1, y1)
            elif low == "t":
                vals = []
                for _ in range(2):
                    got = number(i)
                    if got is None:
                        return None if first_group else pts
                    vals.append(got[0])
                    i = got[1]
                x, y = vals
                if rel:
                    x, y = cx + x, cy + y
                if last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                pts.append((x1, y1))
                pts.append((x, y))
                cx, cy = x, y
                last_ctrl = (x1, y1)
            elif low == "a":
                vals = []
                for _ in range(3):  # rx ry rot (flags are digits, read below)
                    got = number(i)
                    if got is None:
                        return None if first_group else pts
                    vals.append(got[0])
                    i = got[1]
                rx, ry, rot = vals
                i = skip_sep(i)
                got_laf = flag(i)
                if got_laf is None:
                    return None if first_group else pts
                i = skip_sep(got_laf[1])
                got_sf = flag(i)
                if got_sf is None:
                    return None if first_group else pts
                i = got_sf[1]
                got_x = number(i)
                if got_x is None:
                    return None if first_group else pts
                x, i = got_x
                got_y = number(i)
                if got_y is None:
                    return None if first_group else pts
                y, i = got_y
                if rel:
                    x, y = cx + x, cy + y
                pts.append((x, y))
                pts.extend(
                    _arc_reachable_points(
                        cx, cy, x, y, rx, ry, rot, got_laf[0], got_sf[0]
                    )
                )  # the sweep's axis extremes, not just the endpoints
                cx, cy = x, y
                last_ctrl = None
            else:
                return None  # command we do not understand (not in the
                # MmLlHhVvCcSsQqTtAaZz set): skip the whole path.
            # Implicit repetition: M/m subsequent groups behave as L/l.
            if low == "m":
                cmd = "l" if rel else "L"
                low = "l"
            first_group = False
            i = skip_sep(i)
            if i < n and d[i].isalpha():
                break  # next command letter: leave the implicit loop
            # Not enough input left for another group of this command?
            # Loop again; the number() probes decide (partial tail -> the
            # "return pts" paths above keep what we parsed for later groups).


def _merge_box(
    acc: Optional[List[float]], x0: float, y0: float, x1: float, y1: float
) -> List[float]:
    lo_x, hi_x = (x0, x1) if x0 <= x1 else (x1, x0)
    lo_y, hi_y = (y0, y1) if y0 <= y1 else (y1, y0)
    if acc is None:
        return [lo_x, lo_y, hi_x, hi_y]
    acc[0] = min(acc[0], lo_x)
    acc[1] = min(acc[1], lo_y)
    acc[2] = max(acc[2], hi_x)
    acc[3] = max(acc[3], hi_y)
    return acc


def _primitive_boxes(svg_text: str) -> List[Tuple[List[float], bool]]:
    """Boxes of simple shapes: rect, circle, ellipse, line, polyline, polygon.

    Returns one (box, stroke_only) per element. `stroke_only` marks the two
    primitives that are ALWAYS stroked and never enclose a fill area that
    dominates (`line`, `polyline`): their coordinate box omits the stroke
    width, so it approximates the painted box instead of bounding it — the
    honest label for such a union is BBOX_SOURCE_STROKE_APPROX.

    Real model output mixes these with <path>; ignoring them would shrink
    the content bbox of otherwise-valid documents. Coordinates are taken in
    user space — transforms are NOT composed (that would be a renderer in
    disguise, §5). Malformed shapes are skipped, never fatal. One box per
    element (not a merged union), so _drop_backdrops can judge each element.
    """
    boxes: List[Tuple[List[float], bool]] = []
    for m in _PRIMITIVE_RE.finditer(svg_text):
        name = m.group(1).lower()
        attrs = _attrs_of(m.group(2))
        try:
            if name == "rect":
                x = float(attrs.get("x", "0"))
                y = float(attrs.get("y", "0"))
                w = float(attrs["width"])
                h = float(attrs["height"])
            elif name == "circle":
                r = float(attrs["r"])
                cx = float(attrs.get("cx", "0"))
                cy = float(attrs.get("cy", "0"))
                x, y, w, h = cx - r, cy - r, 2 * r, 2 * r
            elif name == "ellipse":
                rx = float(attrs["rx"])
                ry = float(attrs["ry"])
                cx = float(attrs.get("cx", "0"))
                cy = float(attrs.get("cy", "0"))
                x, y, w, h = cx - rx, cy - ry, 2 * rx, 2 * ry
            elif name == "line":
                x1 = float(attrs.get("x1", "0"))
                y1 = float(attrs.get("y1", "0"))
                x2 = float(attrs.get("x2", "0"))
                y2 = float(attrs.get("y2", "0"))
                x, y = min(x1, x2), min(y1, y2)
                w, h = abs(x2 - x1), abs(y2 - y1)
            else:  # polyline / polygon
                nums = [float(v) for v in _NUMBER_RE.findall(attrs.get("points", ""))]
                if len(nums) < 4:
                    continue
                xs = nums[0::2]
                ys = nums[1::2]
                x, y = min(xs), min(ys)
                w, h = max(xs) - min(xs), max(ys) - min(ys)
        except (KeyError, ValueError):
            continue  # malformed primitive: skip
        if w < 0 or h < 0:
            continue
        boxes.append(([x, y, x + w, y + h], name in ("line", "polyline")))
    return boxes


# Unlimited-SVG, like most tracers, opens its documents with a backdrop covering
# the whole canvas: <g id="background"><path d="M0 0H1024V1024H0Z"
# fill="#ffffff"/></g>. Counted as content it makes the content box the canvas
# every time, which turns aspect_err_ink into a function of the source image
# alone - measured in the bake-off, where all three arms scored the same
# aspect_err_ink per image to 15 significant digits.
_BACKDROP_COVER = 0.995


def _canvas_box(svg_text: str) -> Optional[Box]:
    """Root canvas: ``viewBox`` if present, else the root ``width``/``height``."""
    m = re.search(r"<svg\b([^>]*)>", svg_text, re.IGNORECASE)
    if not m:
        return None
    attrs = _attrs_of(m.group(1))
    vb = _parse_viewbox(attrs.get("viewBox") or attrs.get("viewbox"))
    if vb is not None:
        return vb
    try:
        return (0.0, 0.0, float(attrs["width"]), float(attrs["height"]))
    except (KeyError, ValueError):
        return None


def _covers_canvas(box: Box, canvas: Box, frac: float = _BACKDROP_COVER) -> bool:
    bw, bh = box[2] - box[0], box[3] - box[1]
    cw, ch = canvas[2] - canvas[0], canvas[3] - canvas[1]
    if cw <= 0 or ch <= 0:
        return False
    return bw >= frac * cw and bh >= frac * ch


def _drop_backdrops(
    boxes: List[Tuple[List[float], bool]],
    canvas: Optional[Box],
    frac: float = _BACKDROP_COVER,
) -> Tuple[List[Tuple[List[float], bool]], List[Tuple[List[float], bool]]]:
    """Split into (kept, dropped): dropped = elements spanning the whole canvas.

    Returns (boxes, []) when the canvas is unknown or nothing covers it, and
    ([], boxes) when EVERY element covers it — the caller must then label the
    union as a canvas fallback, not content (a text-only trace behind its own
    white background is the case that produced the gate's fake 0.7612).
    """
    if canvas is None or not boxes:
        return list(boxes), []
    kept = [b for b in boxes if not _covers_canvas(b[0], canvas, frac)]
    if not kept:
        return [], list(boxes)
    return kept, [b for b in boxes if b not in kept]


@dataclass
class BboxInfo:
    """content_bbox's box WITH its provenance (see BBOX_SOURCE_* constants).

    A caller that SCORES the box must treat source == fallback-canvas as
    "not measurable": the box is the canvas, so an aspect comparison
    measures the source image, not the trace (gate v2 recorded exactly that
    as wordmark's 0.7612 / wordmark_small's 0.9004 in every arm).
    """

    box: Optional[Box] = None
    source: str = BBOX_SOURCE_NONE
    #: the document contains at least one path/primitive we could box
    has_geometry: bool = False
    #: at least one such element is NOT a full-canvas backdrop
    has_nonbackdrop_geometry: bool = False
    has_text: bool = False
    has_image: bool = False
    #: convenience flags (same rules SvgReport reports; see SvgReport)
    text_only: bool = False
    no_geometry: bool = False
    image_only: bool = False


def content_bbox_info(
    svg_text: str, *, ignore_backdrop: bool = True
) -> BboxInfo:
    """content_bbox() plus WHY the box is what it is. Never raises.

    See content_bbox() for the geometry model. The source distinguishes a box
    measured from the trace (`geometry`, `backdrop-dropped`, `stroke-approx`)
    from one that merely equals the canvas (`fallback-canvas`: every element
    that was found covers it — in practice the vendor white background behind
    a <text>-only or <image>-only document) and from no box at all (`none`).
    """
    info = BboxInfo()
    if not svg_text:
        return info
    stripped = _COMMENT_RE.sub("", svg_text)
    info.has_text = _TEXT_TAG_RE.search(stripped) is not None
    info.has_image = _IMAGE_TAG_RE.search(stripped) is not None
    entries: List[Tuple[List[float], bool]] = []
    for m in _D_ATTR_RE.finditer(stripped):
        d = m.group(1) if m.group(1) is not None else m.group(2)
        if not d:
            continue
        pts = _path_points(d)
        if not pts:
            continue  # malformed or empty: skip this path, never fatal
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        entries.append(([min(xs), min(ys), max(xs), max(ys)], False))
    entries.extend(_primitive_boxes(stripped))
    info.has_geometry = bool(entries)
    info.no_geometry = not entries
    if not entries:
        # nothing boxable at all: text-only / image-only / empty document
        info.text_only = info.has_text
        info.image_only = info.has_image and not info.has_text
        return info
    kept = entries
    dropped: List[Tuple[List[float], bool]] = []
    # Backdrop classification ALWAYS runs (the text_only / image_only flags
    # are document properties, not query properties); `ignore_backdrop` only
    # decides which boxes the returned box/source are built from.
    canvas = _canvas_box(stripped)
    if canvas is None:
        union = _merge_box(None, *entries[0][0])
        for b in entries[1:]:
            union = _merge_box(union, b[0][0], b[0][1], b[0][2], b[0][3])
        canvas = (union[0], union[1], union[2], union[3])
    content, dropped_ref = _drop_backdrops(entries, canvas)
    info.has_nonbackdrop_geometry = bool(content)
    info.text_only = info.has_text and not info.has_nonbackdrop_geometry
    info.image_only = (info.has_image and not info.has_text
                       and not info.has_nonbackdrop_geometry)
    if ignore_backdrop:
        kept, dropped = content, dropped_ref
    if not kept:
        # the ONLY geometry covers the canvas (or the caller asked to keep
        # it): the text-only / image-only / backdrop-only trace whose
        # "content box" is the white background. Labelled, never scored.
        acc = _merge_box(None, *entries[0][0])
        for b in entries[1:]:
            acc = _merge_box(acc, b[0][0], b[0][1], b[0][2], b[0][3])
        info.box = acc[0], acc[1], acc[2], acc[3]
        info.source = BBOX_SOURCE_FALLBACK_CANVAS
        return info
    if all(stroke_only for _, stroke_only in kept):
        # only stroked line/polyline primitives contributed: the coordinate
        # box omits stroke width (an approximation of the painted box)
        info.source = BBOX_SOURCE_STROKE_APPROX
    elif dropped:
        info.source = BBOX_SOURCE_BACKDROP_DROPPED
    else:
        info.source = BBOX_SOURCE_GEOMETRY
    acc = _merge_box(None, *kept[0][0])
    for b in kept[1:]:
        acc = _merge_box(acc, b[0][0], b[0][1], b[0][2], b[0][3])
    info.box = acc[0], acc[1], acc[2], acc[3]
    return info


def content_bbox(svg_text: str, *, ignore_backdrop: bool = True) -> Optional[Box]:
    """(x0, y0, x1, y1) of the drawn geometry, stdlib only, never raises.

    Primary source is path data: every anchor AND bezier control point of
    every ``d="..."`` attribute (arc *endpoints* are included; the arc
    bulge between endpoints is not — this is the coordinate-extent model of
    §5, not a rasteriser). Absolute vs relative commands are tracked
    against the current point, so "c 5 5 20 20 30 30" contributes the
    absolute points it actually paints towards. Simple primitives (rect,
    circle, ellipse, line, polyline, polygon) are folded in as well because
    real output mixes them with paths. Malformed path/shape data is skipped
    per-item; transforms and <use> indirection are not composed. Returns
    None when no geometry was found.

    ``ignore_backdrop`` (default True) excludes elements that cover the whole
    canvas, because the vendor model opens every document with a full-canvas
    white path. Keeping it would report the canvas as the content box and make
    the Tier-1 ``aspect_err_ink`` metric blind to the trace itself.

    A NON-None return here is not automatically a MEASUREMENT: when every
    element covers the canvas (a text-only trace behind its white background)
    the returned box IS the canvas. Callers that score the box must ask how it
    was obtained — use ``content_bbox_info()`` and treat
    ``source == BBOX_SOURCE_FALLBACK_CANVAS`` as not measurable.
    """
    return content_bbox_info(svg_text, ignore_backdrop=ignore_backdrop).box


def aspect_err_ink(
    svg_box: Optional[Box], ink_box: Optional[Box]
) -> Optional[float]:
    """Relative difference between the aspect ratios of two boxes.

    aspect_err_ink = |aspect(svg_box) - aspect(ink_box)| / aspect(ink_box)
    with aspect = width / height. This is the Tier-1 discriminator of §5:
    wrong-scale output from the tiling path shows up here, while a merely
    half-scale (same-aspect) result scores ~0. Returns None when either box
    is missing or degenerate (zero width/height), so a caller can
    distinguish "not measurable" from "measured perfect".
    """

    def aspect(box: Optional[Box]) -> Optional[float]:
        if box is None:
            return None
        try:
            x0, y0, x1, y1 = box
        except (TypeError, ValueError):
            return None
        w = x1 - x0
        h = y1 - y0
        if w <= 0 or h <= 0:
            return None
        return w / h

    a_svg = aspect(svg_box)
    a_ink = aspect(ink_box)
    if a_svg is None or a_ink is None:
        return None
    return abs(a_svg - a_ink) / a_ink


def tidy(svg_text: str) -> TidyResult:
    """Trim an SVG document to its provably-safe subset. ONLY:

    (a) drop everything after the LAST ``</svg>`` (post-root chatter from
        the model or a code-fence);
    (b) remove ``<!-- -->`` comments;
    (c) collapse whitespace that sits entirely BETWEEN tags (``>   <``).

    It never rewrites ``d=`` geometry and never touches any attribute value
    or non-whitespace text content, so
    ``parse_and_validate(tidy(x)).valid == parse_and_validate(x).valid``.
    Truncated documents (no ``</svg>`` at all) are only comment-stripped
    and gap-collapsed, never cut, so a later resume/stitch still sees the
    partial geometry.
    """
    if svg_text is None:
        svg_text = ""
    before = svg_text
    bytes_before = len(svg_text.encode("utf-8"))
    text = svg_text

    # Comment spans first, so (a) can ignore a literal "</svg>" that lives
    # inside a trailing comment instead of cutting the document in half.
    comment_spans = [(m.start(), m.end()) for m in _COMMENT_RE.finditer(text)]

    def in_comment(pos: int) -> bool:
        return any(a <= pos < b for a, b in comment_spans)

    # (a) drop everything after the last real </svg>
    last_close = None
    for m in _SVG_CLOSE_RE.finditer(text):
        if not in_comment(m.start()):
            last_close = m
    if last_close is not None:
        text = text[: last_close.end()]

    # (b) remove comments (recomputed on the possibly-shortened text)
    text = _COMMENT_RE.sub("", text)

    # (c) collapse inter-tag whitespace only
    text = re.sub(r">\s+<", "><", text)

    bytes_after = len(text.encode("utf-8"))
    return TidyResult(
        text=text,
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        trimmed=text != before,
    )


def _text_sample(svg_text: str, cap: int) -> str:
    """Plain-text content of <text> elements, truncated to cap chars.

    This is exactly the channel through which a traced screenshot of an
    agent transcript smuggles <|im_start|> into the digest (§8), so the
    digest runs it through _scrub_control_seqs before returning it.
    """
    if cap <= 0:
        return ""
    chunks: List[str] = []
    for m in _TEXT_ELEM_RE.finditer(svg_text):
        inner = re.sub(r"<[^>]+>", " ", m.group(1))
        inner = html.unescape(inner)
        inner = re.sub(r"\s+", " ", inner).strip()
        if inner:
            chunks.append(inner)
    joined = " ".join(chunks)
    return joined[:cap]


def digest(svg_text: str, rep: SvgReport, *, max_bytes: int = 1536) -> dict:
    """Small agent-facing structural summary of the document (§3.1).

    The result always serialises with json.dumps to <= max_bytes. When the
    full summary does not fit, fields are dropped/shrunk in this documented
    priority order (least important first):

      1. <text> sample          (1536 -> 256 -> 64 -> dropped)
      2. n_elements             (all -> top 8 -> top 6 -> dropped)
      3. warnings               (all -> 6 -> 4 -> 3 -> 2 -> 1 -> dropped;
                                 each string capped 200 -> 120 -> 80 -> 60 ->
                                 48 -> 32 chars)
      4. viewBox / has_viewBox
      5. content_bbox (+ its provenance: bbox_source, and the text_only /
         no_geometry / image_only flags — dropped together with the box)
      6. n_elements kept-alive flags (has_viewBox), then bytes
      7. everything except {valid, closed, root_tag, n_paths, n_image_elems,
         truncated_at}, and finally the root_tag string itself shrinks.

    Every string value (keys from the document, warnings, the text sample,
    the root tag) goes through _scrub_control_seqs, so the serialised
    digest contains neither "<|" nor "|>" no matter what the traced input
    contained. rep may be None (parsed from svg_text on demand).
    """
    if svg_text is None:
        svg_text = ""
    if rep is None:
        rep = parse_and_validate(svg_text)

    def build(
        text_cap: int,
        elem_limit: Optional[int],
        warn_limit: Optional[int],
        warn_len: int,
        keep_view: bool,
        keep_bbox: bool,
        keep_extra: bool,
        root_len: int,
    ) -> dict:
        d: dict = {}
        d["root_tag"] = _scrub_control_seqs(rep.root_tag[:root_len]) or None
        d["valid"] = bool(rep.valid)
        d["closed"] = bool(rep.closed)
        d["n_paths"] = int(rep.n_paths)
        d["n_image_elems"] = int(rep.n_image_elems)
        if "truncated" in rep.warnings:
            d["truncated_at"] = int(rep.last_good_offset)
        if keep_view:
            d["has_viewBox"] = bool(rep.has_viewBox)
            d["viewBox"] = list(rep.viewBox) if rep.viewBox else None
        if keep_bbox:
            d["content_bbox"] = list(rep.content_bbox) if rep.content_bbox else None
            # provenance of that box: "fallback-canvas" means the box IS the
            # canvas (text/image-only trace), NOT a measurement of the trace.
            d["bbox_source"] = rep.bbox_source
            if rep.text_only:
                d["text_only"] = True
            if rep.no_geometry:
                d["no_geometry"] = True
            if rep.image_only:
                d["image_only"] = True
        if keep_extra:
            d["bytes"] = len(svg_text.encode("utf-8"))
        if elem_limit and rep.n_elements:
            items = sorted(
                rep.n_elements.items(), key=lambda kv: (-kv[1], str(kv[0]))
            )[:elem_limit]
            d["n_elements"] = {_scrub_control_seqs(str(k)): int(v) for k, v in items}
        if warn_limit and rep.warnings:
            ws = [_scrub_control_seqs(w[:warn_len]) for w in rep.warnings]
            d["warnings"] = ws[:warn_limit]
        if text_cap:
            sample = _scrub_control_seqs(_text_sample(svg_text, text_cap))
            if sample:
                d["text_sample"] = sample
        return d

    def size(d: dict) -> int:
        return len(json.dumps(d))

    # (text_cap, elem_limit, warn_limit, warn_len, view, bbox, extra, root);
    # a 0 for text_cap/elem_limit/warn_limit means "field dropped entirely".
    stages = [
        (1536, 999, 999, 200, True, True, True, 128),
        (256, 8, 6, 120, True, True, True, 128),
        (64, 6, 4, 80, True, True, True, 64),
        (0, 6, 3, 60, True, True, True, 64),
        (0, 0, 3, 48, True, True, False, 48),
        (0, 0, 2, 48, True, False, False, 48),
        (0, 0, 1, 32, False, False, False, 32),
        (0, 0, 0, 0, False, False, False, 16),
        (0, 0, 0, 0, False, False, False, 4),
    ]
    out = build(*stages[0])
    for stage in stages[1:]:
        if size(out) <= max_bytes:
            break
        out = build(*stage)
    # Last resort for pathological max_bytes: shed keys from the tail
    # (insertion order runs most-important-first) until it fits.
    while size(out) > max_bytes and out:
        out.pop(next(reversed(list(out.keys()))), None)
    return out
