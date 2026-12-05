#!/usr/bin/env python3
"""
svg_fidelity.py — Tier-1/Tier-2 scoring of one traced SVG against its source
=============================================================================
Plan item N12 (ARCHITECTURE_PLAN §4.1, §5, §6.2/§6.3, §7 step 10). Produces
the `Score` that `bench_unlimited_svg.decide()` (N13) consumes.

Measurement policy (§5) — this file MUST obey it:
  * Tier-1 (hard gate): valid_xml, has_close, n_paths, n_image_elems,
    viewBox and aspect_err_ink. Computed from svg_toolkit (stdlib) plus one
    PIL read of the SOURCE raster. NO renderer, no network, no GPU, no
    server. Without PIL even the source read is impossible, so
    aspect_err_ink degrades to None (never to a fake 0.0).
  * Tier-2 (reported, optional): iou_ink and mae_luma, only when
    resolve_renderer() finds a rasteriser (cairosvg -> rsvg-convert ->
    svglib+reportlab -> none). The backend NAME is recorded in the Score
    (and thence in the gate JSON). When it is "none", both metrics are
    None and §6.3's TIE_TIER1_ONLY tie-break applies. A renderer is never
    required and never installed by us.

Anti-double-padding (§5): Tier-2 rasterises the SVG *directly into the
source's pixel box* (the source image's own W x H) and compares ink masks
in that one coordinate system. We never crop the source to its ink bbox,
never pad it square, and never resize either raster to "make them match"
-- any such normalisation would measure our own resizing instead of the
model's fidelity. If the SVG's viewBox aspect differs from the source
canvas, the renderer's own preserveAspectRatio letterboxing is part of what
iou_ink punishes; the aspect-only view of that stays in Tier-1
aspect_err_ink, which is why Tier-2 must not repeat the padding.

`[3.11]`: stdlib at import time; PIL / cairosvg / svglib / reportlab are
imported lazily inside functions. numpy not needed (mask maths is PIL
channel ops + histograms).

CLI:  python3 scripts/svg_fidelity.py SRC.png OUT.svg [--json]
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import svg_toolkit  # N7: Tier-1 primitives; bbox work is delegated here

Box = Tuple[float, float, float, float]

#: A renderer is ``render(svg_text, width, height) -> PNG bytes``.
Renderer = Callable[[str, int, int], bytes]

_INK_LUMA_THRESHOLD = 0  # any visible difference from the corner colour = ink


@dataclass
class Score:
    """Gate metrics for one (source raster, traced SVG) pair (§4.1 N12).

    Tier-1 fields are always computed where their inputs exist; the three
    Tier-2/None-able ones are Optional and stay None when unmeasurable --
    None means "not measured", never "measured perfect" (§5 discipline,
    mirrored by svg_toolkit.aspect_err_ink).
    """

    valid_xml: bool = False
    has_close: bool = False
    viewBox: Optional[Box] = None
    n_paths: int = 0
    n_image_elems: int = 0
    aspect_err_ink: Optional[float] = None
    #: Naive canvas-vs-ink aspect error KEPT FOR RECORDS ONLY when the SVG's
    #: content box was a fallback-canvas box (text-only / image-only trace:
    #: the box is the canvas, not the trace). aspect_err_ink stays None in
    #: that case — "not measurable", so a broken instrument can neither help
    #: nor hurt an arm (§5); this field is what the naive computation said.
    aspect_err_unverified: Optional[float] = None
    #: provenance of the content box used for aspect_err_ink, from
    #: svg_toolkit.content_bbox_info(): geometry | backdrop-dropped |
    #: stroke-approx | fallback-canvas | none
    bbox_source: str = "none"
    iou_ink: Optional[float] = None
    mae_luma: Optional[float] = None
    renderer: str = "none"
    gen_tokens: int = 0
    wall_s: float = 0.0


# ---------------------------------------------------------------------------
# renderer backends (Tier-2 only; every import here is lazy)
# ---------------------------------------------------------------------------


def _render_cairosvg(svg_text: str, width: int, height: int) -> bytes:
    import cairosvg  # lazy: not present on CI boxes

    return cairosvg.svg2png(
        bytestring=svg_text.encode("utf-8"),
        output_width=width,
        output_height=height,
    )


def _render_rsvg(svg_text: str, width: int, height: int) -> bytes:
    """rsvg-convert via stdin/stdout -- no temp files, no host paths. The
    binary is found with shutil.which only (opportunistic per §5; we never
    install it and never hard-code /usr/bin anywhere)."""
    exe = shutil.which("rsvg-convert")
    if exe is None:
        raise RuntimeError("rsvg-convert not on PATH")
    proc = subprocess.run(
        [exe, "-w", str(width), "-h", str(height), "-f", "png", "-"],
        input=svg_text.encode("utf-8"),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "rsvg-convert rc=%d: %s"
            % (proc.returncode, proc.stderr.decode("utf-8", "replace")[:200])
        )
    return proc.stdout


def _render_svglib(svg_text: str, width: int, height: int) -> bytes:
    from svglib.svglib import svg2rlg  # lazy
    from reportlab.graphics import renderPM  # lazy

    drawing = svg2rlg(io.BytesIO(svg_text.encode("utf-8")))
    if drawing is None:
        raise RuntimeError("svglib returned no drawing")
    sx = width / float(drawing.width or width)
    sy = height / float(drawing.height or height)
    drawing.width, drawing.height = float(width), float(height)
    drawing.scale(sx, sy)
    return renderPM.drawToString(drawing, fmt="PNG")


#: probe name -> (backend name recorded in the gate JSON, lazy renderer)
_RENDERER_CHAIN: List[Tuple[str, str, Renderer]] = [
    ("cairosvg", "cairosvg", _render_cairosvg),
    ("rsvg-convert", "rsvg-convert", _render_rsvg),
    ("svglib", "svglib+reportlab", _render_svglib),
]


def resolve_renderer() -> Tuple[str, Optional[Renderer]]:
    """First available backend per §5 order, or ("none", None).

    Detection is cheap and side-effect-free: importlib.util.find_spec for
    pip packages (no import happens here) and shutil.which for the
    rsvg-convert binary. The returned name is exactly what Score.renderer
    and the gate JSON record.
    """
    for probe, name, fn in _RENDERER_CHAIN:
        try:
            if probe == "rsvg-convert":
                if shutil.which(probe) is not None:
                    return name, fn
            elif importlib.util.find_spec(probe) is not None:
                return name, fn
        except (ImportError, ValueError, OSError):
            continue  # a broken site-packages must not break the probe
    return "none", None


def _lookup_renderer(name: str) -> Tuple[str, Optional[Renderer]]:
    """Named backend for score(renderer=...); ("none", None) if unavailable.
    Unknown names degrade to "none" rather than raise (the gate must not
    crash on a typo in a bench config)."""
    key = name.strip().lower()
    for probe, real, fn in _RENDERER_CHAIN:
        if key in (probe, real):
            got_name, got_fn = resolve_renderer()
            if got_fn is not None and got_name == real:
                return real, got_fn
            # not resolvable right now: fall through to "none"
            return "none", None
    return "none", None


# ---------------------------------------------------------------------------
# PIL-side helpers (all lazy)
# ---------------------------------------------------------------------------


def _require_pil_image():
    from PIL import Image  # lazy, `[3.11]` rule

    return Image


def _open_rgb(path):
    Image = _require_pil_image()
    with Image.open(path) as f:
        return f.convert("RGB")


def _rgb_to_white(bg_im) -> "object":
    """Composite a possibly-transparent render over white, as any viewer
    would, so 'ink' means the same thing on both rasters."""
    Image = _require_pil_image()
    if bg_im.mode in ("RGBA", "LA") or (bg_im.mode == "P" and "transparency" in bg_im.info):
        rgba = bg_im.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return bg_im.convert("RGB")


def _ink_mask(im_rgb) -> "object":
    """PIL "L" mask, 255 where the pixel differs from the corner colour
    (the background). Same ink notion as svg_corpus.ink_bbox / §5."""
    Image = _require_pil_image()
    ImageChops = _import_imagechops()
    bg = im_rgb.getpixel((0, 0))
    if isinstance(bg, int):
        bg = (bg, bg, bg)
    diff = ImageChops.difference(im_rgb, Image.new("RGB", im_rgb.size, tuple(bg)))
    return diff.convert("L").point(lambda v: 255 if v > _INK_LUMA_THRESHOLD else 0)


def _import_imagechops():
    import PIL.ImageChops  # lazy

    return PIL.ImageChops


def ink_bbox_and_mask(png_path) -> Tuple[Optional[Box], Optional[object]]:
    """(tight ink bbox, binary ink mask) of a source raster.

    bbox is (x0, y0, x1, y1) in pixel coords with the PIL getbbox()
    convention (x1/y1 exclusive), or None when the raster is blank; the
    mask is a PIL "L" image the size of the raster. Requires PIL -- this is
    the only source-raster read Tier-1 and Tier-2 share.
    """
    im = _open_rgb(png_path)
    mask = _ink_mask(im)
    bbox = mask.getbbox()
    if bbox is None:
        return None, mask
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])), mask


def _mask_count(mask) -> int:
    hist = mask.histogram()
    return int(hist[255])


def _iou_masks(a, b) -> Optional[float]:
    """Intersection-over-union of two same-size binary masks (PIL ops;
    min/max on 0/255 images == AND/OR). Both-empty is defined as 1.0 so a
    blank-vs-blank pair cannot be punished; one-empty stays 0.0. None only
    when the sizes mismatch (caller bug, not a model failure)."""
    ImageChops = _import_imagechops()
    if a.size != b.size:
        return None
    inter = _mask_count(ImageChops.darker(a, b))  # min == AND on binary
    union = _mask_count(ImageChops.lighter(a, b))  # max == OR on binary
    if union == 0:
        return 1.0
    return inter / union


def _mae_luma(im_a, im_b) -> Optional[float]:
    """Mean absolute error of luma, normalised to [0, 1]. Both rasters must
    already be in the SAME pixel box (the whole point of the
    anti-double-padding rule above)."""
    ImageChops = _import_imagechops()
    if im_a.size != im_b.size:
        return None
    diff = ImageChops.difference(im_a.convert("L"), im_b.convert("L"))
    # mean via histogram: works on every Pillow version (getdata() is
    # deprecated in 13.x and gone in 14), and avoids materialising W*H ints
    hist = diff.histogram()
    total = sum(i * n for i, n in enumerate(hist))
    n = diff.size[0] * diff.size[1]
    if n == 0:
        return None
    return (total / n) / 255.0


# ---------------------------------------------------------------------------
# the Score
# ---------------------------------------------------------------------------


def _read_svg_text(out_svg) -> str:
    """Accept a filesystem path (the bench's contract) or an inline SVG
    string (handy in tests): anything containing '<' that is not an
    existing file is treated as the document itself."""
    if isinstance(out_svg, os.PathLike):
        return Path(out_svg).read_text(encoding="utf-8", errors="replace")
    if isinstance(out_svg, bytes):
        return out_svg.decode("utf-8", "replace")
    if isinstance(out_svg, str) and ("<svg" in out_svg or out_svg.lstrip().startswith("<?xml")):
        return out_svg
    try:
        p = Path(out_svg)
        if p.exists():
            return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return str(out_svg)


def _has_pil() -> bool:
    try:
        import PIL.Image  # noqa: F401  (lazy probe, `[3.11]`)
    except Exception:
        return False
    return True


def score(
    src_png,
    out_svg,
    *,
    renderer: str = "auto",
    gen_tokens: int = 0,
    wall_s: float = 0.0,
) -> Score:
    """Score one trace. Never raises for a *bad SVG* -- a bad SVG is a bad
    Score, not an exception (the bench iterates hundreds). A missing source
    file or a renderer crash degrades the affected metric to None.

    renderer: "auto" (resolve per §5), "none" (force Tier-1 only), or a
    backend name ("cairosvg" / "rsvg-convert" / "svglib") to pin it.
    gen_tokens / wall_s are pass-through bookkeeping from the caller (the
    arm runner knows them; score() cannot).
    """
    svg_text = _read_svg_text(out_svg)
    rep = svg_toolkit.parse_and_validate(svg_text)
    s = Score(
        valid_xml=bool(rep.valid),
        has_close=bool(rep.closed),
        viewBox=rep.viewBox,
        n_paths=int(rep.n_paths),
        n_image_elems=int(rep.n_image_elems),
        gen_tokens=int(gen_tokens),
        wall_s=float(wall_s),
    )

    # ---- Tier-1 -----------------------------------------------------------
    # aspect_err_ink needs ONE read of the source raster (PIL), but never a
    # renderer; without PIL it stays None ("not measurable"), per §5.
    src_im = None
    src_mask = None
    src_bbox: Optional[Box] = None
    if _has_pil():
        try:
            src_im = _open_rgb(src_png)
            src_mask = _ink_mask(src_im)
            bb = src_mask.getbbox()
            if bb is not None:
                src_bbox = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        except Exception:
            src_im = src_mask = None
            src_bbox = None
    # bbox work is DELEGATED to svg_toolkit (N7) -- content box from `d`
    # commands + simple primitives, aspect comparison identical to §5.
    # PROVENANCE MATTERS: a fallback-canvas box (text-only or image-only
    # trace behind the vendor's full-canvas white background) is the CANVAS,
    # not the trace. Scoring it would compare 1.0 against the image's real
    # aspect — an instrument artefact identical in every arm (gate v2's
    # wordmark 0.7612 / wordmark_small 0.9004). It is reported as NOT
    # MEASURABLE (None) with the naive number kept in aspect_err_unverified.
    info = svg_toolkit.content_bbox_info(svg_text)
    s.bbox_source = info.source
    naive = svg_toolkit.aspect_err_ink(info.box, src_bbox)
    if info.source == svg_toolkit.BBOX_SOURCE_FALLBACK_CANVAS:
        s.aspect_err_ink = None
        s.aspect_err_unverified = naive
    else:
        s.aspect_err_ink = naive

    # ---- Tier-2 (only if a renderer resolved) ----------------------------
    if renderer == "auto":
        name, fn = resolve_renderer()
    elif renderer in ("", "none"):
        name, fn = "none", None
    else:
        name, fn = _lookup_renderer(renderer)
    s.renderer = name
    if fn is None or src_im is None or src_mask is None:
        return s  # renderer == "none" keeps iou_ink/mae_luma None (§6.3)

    try:
        w, h = src_im.size
        # ANTI-DOUBLE-PADDING: render into the SOURCE pixel box (w x h) at
        # face value; neither raster is cropped, padded, or resized here.
        png_bytes = fn(svg_text, w, h)
        out_im = _rgb_to_white(_bytes_to_image(png_bytes))
        if out_im.size != (w, h):
            out_im = out_im.resize((w, h))  # backend ignored the request;
            # a resize of the RENDER (never the source) keeps the boxes
            # comparable -- sizes matched by construction one way or other.
        out_mask = _ink_mask(out_im)
        s.iou_ink = _iou_masks(src_mask, out_mask)
        s.mae_luma = _mae_luma(src_im, out_im)
    except Exception:
        # A renderer that resolved but crashed stays NAMED (honesty for the
        # JSON) but leaves the metric None -> treated as unmeasured, §5.
        pass
    return s


def _bytes_to_image(data: bytes):
    Image = _require_pil_image()
    return Image.open(io.BytesIO(data))


def score_to_dict(s: Score) -> dict:
    """JSON-friendly form (tuples -> lists) for the gate JSON (N19)."""
    d = asdict(s)
    if d.get("viewBox") is not None:
        d["viewBox"] = [float(v) for v in d["viewBox"]]
    return d


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Score a traced SVG against its source raster (N12). "
        "Tier-1 metrics need no renderer; Tier-2 prints null without one."
    )
    ap.add_argument("src_png", help="source raster (PNG) the SVG was traced from")
    ap.add_argument("out_svg", help="path to the traced .svg")
    ap.add_argument("--renderer", default="auto",
                    help="auto | none | cairosvg | rsvg-convert | svglib")
    ap.add_argument("--json", action="store_true", help="emit one JSON object")
    args = ap.parse_args(argv)
    s = score(args.src_png, args.out_svg, renderer=args.renderer)
    if args.json:
        print(json.dumps(score_to_dict(s), sort_keys=True))
    else:
        for k, v in score_to_dict(s).items():
            print("%s=%s" % (k, v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
