#!/usr/bin/env python3
"""
bench_unlimited_svg.py — Unlimited-SVG pre-processing bake-off / quality gate
=============================================================================
Plan item **N13** (ARCHITECTURE_PLAN_unlimited-svg-helper.md §4.1 N13, §5,
§6.1-§6.5, §7 step 11).  One generator writes BOTH artefacts (N18 the Markdown
gate report, N19 the JSON): `benchmarks/QUALITY_GATE_UNLIMITED_SVG.md` and
`benchmarks/results/unlimited_svg_preproc_gate_v1.json`.  Nothing here is
committed by this script; it only writes the two output files (plus SVG /
corpus scratch on the dist volume).

WHAT IS BEING SETTLED
---------------------
The vendor recipe is a 2048 px SINGLE view (`preproc_image_size=2048`,
`min_tiles=0`, `max_tiles=0`), which needs the 3-hunk engine patch (N1) to be
honoured at all: llama.cpp hard-assigns (verified at b12604 and again at the pinned b12981) `image_size=1024` inside the
deepseekocr case and the tile branch fires on image size alone (F12/F14).  The
gate measures whether our own conversion + patch actually beats the honest
"just download a GGUF" baseline, and refuses to ship if it does not.

ARMS — MEASURED LABEL CORRECTION (supersedes the plan's arm table)
-------------------------------------------------------------------
The plan's §4.1/§6.2 table says V_A = `sft` and V_A2 = `passthrough`.  That is
BACKWARDS and the plan's own rationale for it is wrong: the vendor prompt is
the literal `"<image> SVG:"` because `modeling_unlimitedsvg.py:741` calls
`format_messages(..., sft_format='plain')` — NOT the deepseek SFT wrapping the
plan assumed — and that literal is exactly what our `passthrough` template
renders (`tokenizer.chat_template = "{% for m in messages %}{{m['content']}}{%
endfor %}"`, read back out of the GGUF).  The plan's names are KEPT, the
content is corrected:

  V_A   our Q8_0 + our 2048 mmproj + PATCHED binary (no --jinja: the server
        concatenates the content parts, so no template is applied at all; the
        GGUF used to carry the `passthrough` string when this arm was first
        measured and now carries `vendor`, which renders the identical prompt
        either way — the JSON records the template actually in the GGUF)
        -> THE ARTEFACT THAT SHIPS (asserts §6.5 provenance 2048 / 0 tiles)
  V_A2  our Q8_0 built with `--template sft` + our 2048 mmproj + PATCHED binary
        -> the plan's hypothesis arm (settles decision 14 by measurement)
  V_B   markldn Q8_0 + markldn mmproj (1024 tables, no preproc_* keys) +
        `llama-server-baseline` (pristine b12981) -> 1024 overview + up to 9
        tiles: the degraded reference path
  V_C   our Q8_0 + markldn mmproj + baseline binary -> CONDITIONAL arm, run
        only when the tier-1 verdict would otherwise be FALLBACK_REF or
        ABORT_CONVERTER; it separates "our TEXT conversion is wrong" from
        "our mmproj/metadata is wrong"

UPSTREAM COMPARISON ARMS (added for the upstream-vs-local bake-off). They are
NON-SHIPPING arms, which under the rewritten rule means they ARE the baseline
pool: `decide()` blocks on the best non-shipping arm actually run (V_B, V_C,
V_U, V_UM — `--baseline` to narrow it), never on `V_B` by name:

  V_U   upstream's shipped preset: Synchopate-Unlimited-SVG-Q8_0.gguf (quant-
        matched to V_A) + upstream's mmproj (tensor-identical projector to
        markldn's, but clip.vision.preproc_max_tiles=32) + llama-server-modchip-
        v33 (upstream's release engine; its patch touches zero mtmd files, so
        the vision path is pristine b12981).  template "jinja": the GGUF ships
        a REAL tokenizer.chat_template that renders the vendor form literally,
        so the server runs --jinja and receives the SAME content-array request
        body as every other arm (image, then TEXT_AFTER_IMAGE).
  V_UM  identical, but Synchopate-Unlimited-SVG-MaxQ.gguf (upstream's DEFAULT
        preset): isolates whether MaxQ hurts versus their own Q8_0.

`model_path` in the JSON is a BASENAME only and every path written into an
output file is re-anchored to `${WORKSPACE_DIR}` / `${MODCHIP_SVG_DIST}` /
`${REPO_ROOT}` / `${HOME}` notation (OPSEC, plan §10 finding 2/20).

NOTE ON `sft/Unlimited-SVG-Q8_0-sft.gguf` (the V_A2 input): it is a BENCH
INPUT ONLY.  It must NEVER be installed into `${WORKSPACE_DIR}/models/svg`
(the `local` shipping channel); it lives under `${MODCHIP_SVG_DIST}/sft/`.

THE SHIP RULE (§6.3, implemented by decide()) — PAIRED / NOISE-AWARE /
BASELINE-FLEXIBLE.  Rewritten after measurement, NOT after the plan: the
published run said SHIP_LOCAL and a re-run of the IDENTICAL command said
ABORT_CONVERTER, because a 6-image MEAN was compared against the literal V_B
and one malformed XML document in one arm moved the other arm's score.  What
the measurements forced into the rule:

  1. REPEATS (`--repeats N`, default 3).  Each corpus image is traced N times,
     each time in a FRESH server session (a second request inside a live
     session is an automatic prefix-cache hit: measured prompt eval 21.0 s ->
     0.02 s, i.e. it measures nothing).  Every row is kept, tagged `repeat`.
  2. PAIRED.  Per image take the MEDIAN over its repeats, then compare arms on
     the per-image DELTAS, over the images that are Tier-1 clean in BOTH arms
     (rows dropped from the pairing are printed).  At temp 0 a single sample of
     one image swings by up to 0.46 iou, so an unpaired mean is noise.
  3. BASELINE.  `--baseline V_B,V_U,V_UM` (default: every non-shipping arm
     actually run).  The rule blocks on the BEST of them, not on `V_B` by name,
     and reports every pairwise margin.
  4. DECISION.  Ship the winning local arm iff, on the paired Tier-1-clean
     images:
       Tier-1 clean for the shipping arm on EVERY repeat (valid_xml all,
       truncated 0, n_image_elems 0) AND its own §6.5 log says 2048/0 tiles
       AND paired median aspect_err_ink is no WORSE than the baseline's (the
       guard, still blocking, now paired-and-clean-only so one arm's malformed
       document cannot flip the other arm's verdict)
       AND mean(paired iou_ink delta) > 0
       AND one-sided bootstrap OVER IMAGES p < 0.05
       AND mean(paired iou_ink delta) >= --min-margin (default 0.02)
     The noise quant (each arm's within-arm repeat swing per image) is
     reported next to every delta, and `statistical_power` says what the run
     could resolve: with --repeats 1 the JSON says "single-sample — not
     decisive" and the rule WILL NOT ship on it.
  5. Verdicts and exits are unchanged: SHIP_LOCAL 0, FALLBACK_REF 10 (a
     LEGITIMATE PASSING OUTCOME: the vendor premise did not pay off, ship the
     reference channel), ABORT_CONVERTER 20 (Tier-1 / provenance / the aspect
     guard / V_C != V_B: our conversion is wrong), TIE_TIER1_ONLY 30 (no
     paired Tier-2 metric at all: renderer-less), INCOMPLETE_RUN 75.
     Only Tier-1 metrics and the aspect guard may block (§5).


WHY V_B/V_C DO NOT GO THROUGH `raster_to_svg()`
------------------------------------------------
`svg_helper.raster_to_svg()` calls `ensure_svg_server()`, which REFUSES (exit
75) any server whose log does not say 2048/0 tiles — that guard is the whole
point of N1 and must stay.  The bake-off nevertheless has to measure the
degraded 1024-px path, so those two arms drive the SAME building blocks the
helper uses (`_prepare_raster`, `_post_image`, `_resume`, `_finalize_text`,
`_check_prefix_tokens`, one resume, same lock, same tidying) with the
provenance assertion moved to arm startup where it is conditional on the arm.
V_A/V_A2 run the shipped `raster_to_svg()` unchanged, so the shipping numbers
come from the shipping code path.

`[3.11]` module: standard library only at import (PIL arrives lazily through
svg_corpus / svg_fidelity / svg_helper).  No `match`, no 3.12+ syntax.

CLI
---
  python3 scripts/bench_unlimited_svg.py \
      --variants V_A,V_A2,V_B --repeats 3 --min-margin 0.02 \
      --max-tokens 30000 --image-deadline 1500 \
      --out benchmarks/results/unlimited_svg_preproc_gate_v1.json \
      --md benchmarks/QUALITY_GATE_UNLIMITED_SVG.md

  python3 scripts/bench_unlimited_svg.py --rescore benchmarks/results/x.json \
      --rescore-svg ${MODCHIP_SVG_DIST}/bench --images a,b --out /dev/null
      (re-runs decide() over STORED rows/SVGs; starts no server)

  --resume            keep completed variants/images from an existing --out
  --images a,b,c      subset (stems)
  --corpus DIR        generated if empty (scripts/svg_corpus.py); if DIR
                      already holds *.png/*.jpg they are used as-is (photos)
  --drafter none,ngram-map   V_A settings, INFORMATION ONLY (decision 15).
                      start_svg_server.sh keeps ONE literal argv list but
                      takes --spec-type from the SVG_SPEC_TYPE env var
                      (default none), so the probe re-runs ONE corpus image
                      per setting through that same list — no second flag
                      list (N10).  Accept-rate is parsed from the server's
                      "draft acceptance = ..." print_usage line; net tok/s
                      from the same "eval time" line the arms use.
                      NOTE: the literal name `ngram-map` does not exist at
                      the pinned llama.cpp sha (the server refuses it); the
                      probe maps it to `ngram-map-k`, the self-speculative
                      ngram-map implementation, and records the mapping.

Environment (all optional; NO path is hard-coded in this file):
  WORKSPACE_DIR        modchip workspace (bin/llama-server-modchip-svg,
                       bin/llama-server-baseline, models/svg/)
  MODCHIP_SVG_DIST     dist volume holding the local channel, ref/, oracle/,
                       sft/ and the bench scratch (corpus, per-arm workspaces)
  MODCHIP_SVG_BENCH_DIR  override for the bench scratch root
  SVG_BENCH_MODEL_LOCAL / SVG_BENCH_MODEL_SFT / SVG_BENCH_MODEL_REF /
  SVG_BENCH_MMPROJ_LOCAL / SVG_BENCH_MMPROJ_REF /
  SVG_BENCH_BIN_PATCHED / SVG_BENCH_BIN_BASELINE   per-file overrides
  SVG_BENCH_BIN_V33 / SVG_BENCH_MODEL_UPSTREAM_Q8 / SVG_BENCH_MODEL_UPSTREAM_MAXQ /
  SVG_BENCH_MMPROJ_UPSTREAM    per-file overrides for the UPSTREAM arms below
  SVG_THREADS, MODCHIP_SVG_CORES, MODCHIP_SVG_MIN_FREE_GIB ... honoured by
  svg_helper / start_svg_server.sh (this script never re-implements them)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import svg_corpus    # N11: build_corpus()/manifest() — the drawing code stays there
import svg_fidelity  # N12: Score / resolve_renderer()/score()
import svg_helper    # N8: raster_to_svg, _post_image, lifecycle, provenance

# --------------------------------------------------------------- constants --

SCHEMA = 1
GENERATED_BY = "scripts/bench_unlimited_svg.py"
#: N19's mandatory model_label (docs/RELEASE_PROCEDURE.md Gate 3 row: every
#: results/*_vXY.json must carry model_label + sanitised model_path).
MODEL_LABEL = "Unlimited-SVG-Q8_0-2048"

#: vendor F5 max_new_tokens; svg_helper.MODES carries the same 30000.
DEFAULT_MAX_TOKENS = 30000

#: Per-image wall-clock deadline.  MEASURED on this host: ~25 t/s decode at
#: -t 4, and ~26 s for the 1061-token prompt (image encode + prefill).  A
#: 30000-token loop is therefore ~1250 s — a ~20 minute stall, so a deadline
#: is mandatory (svg_helper's TIMEOUT_S_DEFAULT=900 would truncate a maximal
#: document).  1500 s = 26 s prompt + 1200 s decode + margin.
DEFAULT_IMAGE_DEADLINE_S = 1500.0

#: server load wait; the patched build mmaps 3.1 GiB + builds an 18.4 GiB
#: vision graph (measured ~5 s warm, but page-cache-cold starts are slower)
DEFAULT_WAIT_READY_S = 300.0

IMAGE_EXTS = (".png", ".jpg", ".jpeg")

#: §6.3 verdict -> process exit code
VERDICT_EXIT: Dict[str, int] = {
    "SHIP_LOCAL": 0,
    "FALLBACK_REF": 10,        # LEGITIMATE PASSING OUTCOME (plan §7 step 11)
    "ABORT_CONVERTER": 20,
    "TIE_TIER1_ONLY": 30,
    "INCOMPLETE_RUN": 75,      # not a §6.3 verdict: the gate is not runnable
}

#: the rule text that lands verbatim in decision.rule and in the Markdown
SHIP_RULE = (
    "§6.3 (paired / noise-aware / baseline-flexible, rewritten after "
    "measurement): trace every corpus image --repeats N times, ONE FRESH "
    "SERVER SESSION PER REPEAT (a repeat inside a live session is a "
    "prefix-cache hit and measures nothing). Ship the winning local arm iff, on "
    "the images that are Tier-1 clean in BOTH arms: valid_xml == all AND "
    "truncated == 0 AND n_image_elems == 0 on EVERY repeat AND the §6.5 log "
    "check reports image_size=2048 tiles=0 for the shipping arm's own log AND "
    "the PAIRED median aspect_err_ink is no worse than the baseline's (a "
    "blocking guard, computed on paired clean rows only so one arm's malformed "
    "document cannot flip the other arm's verdict; a fallback-canvas box — a "
    "text-only or image-only trace whose 'content box' is the canvas — is NOT "
    "MEASURABLE, is excluded from the pairing, and its naive number is kept "
    "out of the gate in aspect_err_unverified) AND mean(paired iou_ink "
    "delta of per-image medians) > 0 AND a one-sided bootstrap OVER IMAGES "
    "gives p < 0.05 AND that mean >= --min-margin (default 0.02). The baseline "
    "is the BEST non-shipping arm actually run (--baseline to name them), not "
    "the literal V_B; every pairwise margin and both arms' within-arm repeat "
    "swing (the noise quant) are reported next to the verdict. No paired "
    "Tier-2 metric at all (renderer-less) -> TIE_TIER1_ONLY, ship iff "
    "aspect_err_ink <= 0.5 x the baseline's. Anything else that fails the "
    "paired test -> FALLBACK_REF (a legitimate passing outcome: delete N1, pin "
    "the ref channel). Tier-1 failure, tiles != 0, the aspect guard, or V_C != "
    "V_B -> ABORT_CONVERTER. --repeats 1 sets statistical_power to "
    "'single-sample - not decisive' and cannot ship. Paper promotion (M9) only "
    "if the paired iou margin >= 0.05 or aspect_err_ink improves >= 3x. "
    "LABEL CORRECTION vs the plan's arm table: the vendor prompt is the literal "
    "\"<image> SVG:\" (modeling_unlimitedsvg.py:741 uses sft_format='plain'), "
    "which is what the passthrough template writes, so V_A = passthrough = the "
    "shipping artefact and V_A2 = --template sft = the hypothesis arm (the "
    "plan's table has these two swapped); the plan's names are kept."
)

#: §6.5: the strings svg_helper actually parses (kept in the JSON so the
#: proof is auditable without reading the code)
LOG_REGEXES = {
    "image_size": svg_helper.LOG_IMAGE_RE.pattern,
    "tiles": svg_helper.LOG_TILES_RE.pattern,
    "tiles_note": "tiles==0 is proven by the ABSENCE of the preproc_tiles "
                  "line (mtmd-model.cpp:1410-1413 prints it only when "
                  "max_tiles > 0); needs -lv 4 (start_svg_server.sh)",
}

#: prompt-eval / eval timing lines emitted by llama-server's print_timing
_PROMPT_EVAL_RE = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")
_EVAL_RE = re.compile(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")


def _log(msg: str) -> None:
    sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


# ------------------------------------------------------------------ paths ---

# --------------------------------------------------------------- the paths --
# The bench's OWN path model is frozen at import time: run_arm() repoints
# WORKSPACE_DIR at a per-arm workspace so svg_helper + start_svg_server.sh put
# their log/pid/lock/prepared files there, and that mutation must never leak
# back into path resolution or into the published artefacts.
_ORIG_ROOTS = {
    "workspace": svg_helper.workspace_dir(),
    "dist": os.environ.get("MODCHIP_SVG_DIST"),
    "bench": os.environ.get("MODCHIP_SVG_BENCH_DIR"),
    "repo": svg_helper.repo_root(),
    "home": os.path.expanduser("~"),
}

#: env keys _apply_arm_env() rewrites (and restores after the arm finishes)
_ARM_ENV_KEYS = ("WORKSPACE_DIR", "SVG_PORT", "SVG_BIN", "SVG_MODEL", "SVG_MMPROJ",
                 "MODCHIP_SVG_SKIP_VERIFY", "MODCHIP_SVG_IDLE_SEC", "SVG_JINJA",
                 "LLAMA_ARG_ENDPOINT_SLOTS", "LLAMA_SERVER_SLOTS_DEBUG")


def workspace_root() -> str:
    return _ORIG_ROOTS["workspace"]


def dist_root() -> str:
    env = _ORIG_ROOTS["dist"]
    if env:
        return os.path.abspath(env)
    return os.path.join(workspace_root(), "models", "svg")


def repo_root() -> str:
    return _ORIG_ROOTS["repo"]


def bench_root() -> str:
    env = _ORIG_ROOTS["bench"]
    if env:
        return os.path.abspath(env)
    return os.path.join(dist_root(), "bench")


def _known_roots() -> List[Tuple[str, str]]:
    """(absolute prefix, ${NOTATION}) pairs, longest-first, for re-anchoring."""
    pairs = [
        (workspace_root(), "${WORKSPACE_DIR}"),
        (dist_root(), "${MODCHIP_SVG_DIST}"),
        (repo_root(), "${REPO_ROOT}"),
        (_ORIG_ROOTS["home"], "${HOME}"),
    ]
    out = []
    for pfx, note in pairs:
        try:
            out.append((os.path.abspath(pfx), note))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda kv: -len(kv[0]))
    return out


def display(path: Any) -> Any:
    """Re-anchor a host path into ${VAR} notation for the published artefacts.
    Anything still looking like a private home directory degrades to a
    basename (OPSEC: preflight_release_check.OPSEC_FORBIDDEN_PATTERNS)."""
    if not isinstance(path, str) or not path:
        return path
    ap = os.path.abspath(path)
    for pfx, note in _known_roots():
        if ap == pfx or ap.startswith(pfx + os.sep):
            return note + ap[len(pfx):].replace(os.sep, "/")
    if re.search(r"/(?:home|Users)/[A-Za-z0-9._-]+/", ap):
        return os.path.basename(ap)
    return ap.replace(os.sep, "/")


def _scrub(line: str) -> str:
    """Strip known host roots out of a log line before publishing it."""
    out = line
    for pfx, note in _known_roots():
        out = out.replace(pfx, note)
    return out


def _local_channel_file(name: str) -> str:
    """A `local` channel artefact: prefer the INSTALLED copy under
    ${WORKSPACE_DIR}/models/svg (that is what ships), fall back to the dist
    build directory."""
    for base in (os.path.join(workspace_root(), "models", "svg"), dist_root()):
        p = os.path.join(base, name)
        if os.path.isfile(p):
            return p
    return os.path.join(dist_root(), name)


def resolve_files() -> Dict[str, str]:
    """Every artefact an arm needs, from env with repo/workspace defaults."""
    ws = workspace_root()
    dist = dist_root()
    return {
        "bin_patched": os.environ.get("SVG_BENCH_BIN_PATCHED")
        or os.path.join(ws, "bin", "llama-server-modchip-svg"),
        "bin_baseline": os.environ.get("SVG_BENCH_BIN_BASELINE")
        or os.path.join(ws, "bin", "llama-server-baseline"),
        "model_local": os.environ.get("SVG_BENCH_MODEL_LOCAL")
        or _local_channel_file("Unlimited-SVG-Q8_0.gguf"),
        "mmproj_local": os.environ.get("SVG_BENCH_MMPROJ_LOCAL")
        or _local_channel_file("mmproj-Unlimited-SVG-2048-F16.gguf"),
        # V_A2 input: BENCH ONLY, never installed into models/svg
        "model_sft": os.environ.get("SVG_BENCH_MODEL_SFT")
        or os.path.join(dist, "sft", "Unlimited-SVG-Q8_0-sft.gguf"),
        "model_ref": os.environ.get("SVG_BENCH_MODEL_REF")
        or os.path.join(dist, "ref", "Unlimited-SVG-Q8_0.gguf"),
        "mmproj_ref": os.environ.get("SVG_BENCH_MMPROJ_REF")
        or os.path.join(dist, "ref", "mmproj-Unlimited-SVG-F16.gguf"),
        # upstream's published first-class Unlimited-SVG artefacts (V_U/V_UM):
        # downloaded from upstream's release, sha256-verified against their
        # published SHA256SUMS.txt (upstream/SHA256SUMS.txt on the dist volume);
        # they live OUTSIDE our manifest, so the arms verify by sha, not pin.
        # Upstream's engine, built the way their release is built.  NOT
        # "llama-server-modchip-v33": that one is a local -march=znver5 /
        # GGML_NATIVE=ON build, and install.sh --prebuilt ships the PORTABLE
        # block (-march=skylake-avx512 -mavx512vbmi -mavx512vnni,
        # GGML_NATIVE=OFF).  The difference was measured, not assumed: the
        # native build cost +50% prompt-eval and produced 3/12 SVGs that do not
        # parse (benchmarks/QUALITY_GATE_UPSTREAM_VS_LOCAL.md).  Measuring an
        # opponent on a build it does not ship is not a comparison.
        "bin_v33": os.environ.get("SVG_BENCH_BIN_V33")
        or os.path.join(ws, "bin", "llama-server-modchip-v33-portable"),
        "model_upstream_q8": os.environ.get("SVG_BENCH_MODEL_UPSTREAM_Q8")
        or os.path.join(dist, "upstream", "Synchopate-Unlimited-SVG-Q8_0.gguf"),
        "model_upstream_maxq": os.environ.get("SVG_BENCH_MODEL_UPSTREAM_MAXQ")
        or os.path.join(dist, "upstream", "Synchopate-Unlimited-SVG-MaxQ.gguf"),
        "mmproj_upstream": os.environ.get("SVG_BENCH_MMPROJ_UPSTREAM")
        or os.path.join(dist, "upstream", "mmproj-Unlimited-SVG-F16.gguf"),
    }


# --------------------------------------------------------------- the arms ---
#: §6.2 rows (with the measured V_A/V_A2 correction from the module docstring).
#: `binary`/`model`/`mmproj` are keys into resolve_files().
VARIANTS: Dict[str, Dict[str, Any]] = {
    "V_A": {
        "binary": "bin_patched",
        "model": "model_local",
        "mmproj": "mmproj_local",
        "template": "passthrough",
        "port": 8790,
        "shipping": True,
        "conditional": False,
        "expect_2048": True,
        "model_channel": "local",
        "mmproj_channel": "local",
        "purpose": "our Q8_0 (no --jinja: no template applied; the GGUF's baked "
                   "chat_template is recorded per run) + our 2048 mmproj + "
                   "patched binary: THE ARTEFACT THAT SHIPS",
    },
    "V_A2": {
        "binary": "bin_patched",
        "model": "model_sft",
        "mmproj": "mmproj_local",
        "template": "sft",
        "port": 8791,
        "shipping": True,
        "conditional": False,
        "expect_2048": True,
        "model_channel": None,        # the sft bench artefact is not in N5
        "mmproj_channel": "local",
        "purpose": "same 2048 mmproj + patched binary, our Q8_0 converted with "
                   "--template sft: the plan's hypothesis arm (decision 14)",
    },
    "V_B": {
        "binary": "bin_baseline",
        "model": "model_ref",
        "mmproj": "mmproj_ref",
        "template": "passthrough",
        "port": 8792,
        "shipping": False,
        "conditional": False,
        "expect_2048": False,
        "model_channel": "ref",
        "mmproj_channel": "ref",
        "purpose": "markldn Q8_0 + markldn mmproj (1024 tables, no preproc_* "
                   "keys) + pristine b12981: 1024 overview + up to 9 tiles",
    },
    "V_C": {
        "binary": "bin_baseline",
        "model": "model_local",
        "mmproj": "mmproj_ref",
        "template": "passthrough",
        "port": 8793,
        "shipping": False,
        "conditional": True,
        "expect_2048": False,
        "model_channel": "local",
        "mmproj_channel": "ref",
        "purpose": "our Q8_0 + markldn mmproj + baseline binary: separates "
                   "'our text conversion is wrong' from 'the mmproj/metadata "
                   "is wrong' (conditional, §6.2)",
    },
    # ---- upstream's first-class release (benchmark arms, never shipping) --
    # Upstream's own GGUFs ship a REAL jinja chat template that renders the
    # vendor form literally (media marker + " SVG:"); the arms therefore use
    # template "jinja": the server is started with --jinja (SVG_JINJA, same
    # env-selected-flag pattern as SVG_SPEC_TYPE) and the request body is the
    # SAME content array (image then TEXT_AFTER_IMAGE) every other arm sends —
    # exactly how upstream documents driving it.
    "V_U": {
        "binary": "bin_v33",
        "model": "model_upstream_q8",
        "mmproj": "mmproj_upstream",
        "template": "jinja",
        "port": 8794,
        "shipping": False,
        "conditional": False,
        "expect_2048": False,
        "model_channel": None,        # upstream artefacts are not in our manifest
        "mmproj_channel": None,
        "purpose": "upstream's shipped preset (Synchopate Unlimited-SVG Q8_0 + "
                   "their F16 mmproj: 1024 overview, up to 32 tiles) on the "
                   "v3.3.0 engine, with the QUANT-MATCHED model vs V_A",
    },
    "V_UM": {
        "binary": "bin_v33",
        "model": "model_upstream_maxq",
        "mmproj": "mmproj_upstream",
        "template": "jinja",
        "port": 8795,
        "shipping": False,
        "conditional": False,
        "expect_2048": False,
        "model_channel": None,
        "mmproj_channel": None,
        "purpose": "upstream's DEFAULT preset (Synchopate Unlimited-SVG MaxQ + "
                   "their F16 mmproj) on the v3.3.0 engine: does MaxQ hurt vs "
                   "their Q8_0 (V_U)?",
    },
}


# --------------------------------------------------------------- row keys --
#: `Arm.score` is keyed by a ROW key so that repeats can live in one arm
#: without losing the (image, repeat) identity. Repeat 1 keeps the bare image
#: name, so the published gate JSON and every --resume file written before the
#: `--repeats` flag load unchanged.

_ROW_SUFFIX_RE = re.compile(r"^(.*)#r(\d+)$")
DEFAULT_REPEATS = 3          #: fresh server session per repeat
_BOOTSTRAP_N = 4000          #: resamples for the one-sided image bootstrap
_BOOTSTRAP_SEED = 0x5C0FFEE   #: fixed: the p-value must be reproducible


def row_key(name: str, repeat: int = 1) -> str:
    """'icon_ring' for repeat 1, 'icon_ring#r2' for repeat 2."""
    try:
        r = int(repeat)
    except (TypeError, ValueError):
        r = 1
    return name if r <= 1 else "%s#r%d" % (name, r)


def row_parts(key: str) -> Tuple[str, int]:
    """Inverse of row_key(): ('icon_ring', 2). A bare name is repeat 1."""
    m = _ROW_SUFFIX_RE.match(key or "")
    if not m:
        return key or "", 1
    return m.group(1), int(m.group(2))


@dataclass
class ImageRun:
    """One (arm, corpus image, repeat) measurement — the N19 `images[]` row."""

    name: str = ""
    temp: float = 0.0
    #: 1-based index of the fresh server session this row came from. Rows are
    #: NOT collapsed: one row per (image, repeat) is what makes the §6.3
    #: comparison PAIRED, and it is what the crash-resume bookkeeping needs.
    repeat: int = 1
    # ---- Tier-1 (§5: may block) ------------------------------------------
    valid_xml: bool = False
    has_close_tag: bool = False
    truncated: bool = False
    truncated_by: str = ""          # "" | model | deadline | max_tokens
    n_image_elems: int = 0
    n_paths: int = 0
    aspect_err_ink: Optional[float] = None
    #: None aspect_err_ink has TWO causes and they must stay distinguishable:
    #: genuinely unmeasurable boxes (degenerate, no PIL, no geometry) and the
    #: fallback-canvas box of a text-only/image-only trace, whose naive number
    #: is kept HERE for records (never paired, never gates — the box is the
    #: canvas, so the naive value measures the source image, not the arm).
    aspect_err_unverified: Optional[float] = None
    #: content-box provenance from svg_toolkit.content_bbox_info():
    #: geometry | backdrop-dropped | stroke-approx | fallback-canvas | none
    bbox_source: str = ""
    # ---- Tier-2 (§5: reported, never blocks on its own) ------------------
    iou_ink: Optional[float] = None
    mae_luma: Optional[float] = None
    renderer: str = "none"
    # ---- cost accounting (for budgeting the next run) --------------------
    gen_tokens: int = 0
    wall_s: float = 0.0
    prompt_tokens: int = 0
    prompt_eval_s: float = 0.0
    decode_s: float = 0.0
    decode_tps: float = 0.0
    svg_bytes: int = 0
    svg_sha256: str = ""
    #: True when the server's print_timing block was NOT seen for this request
    #: (LogCursor.wait_for timed out). The zeros below are then "not measured",
    #: never "measured fast" (§5 discipline; this is the row that used to be
    #: silently written as prompt_eval_s=0.0 by the log-cursor race).
    timings_missing: bool = False
    #: sha256 of the EXACT prepared 2048-px raster this (arm, image) sent —
    #: the fairness proof that every arm saw identical pixels (the harness
    #: prepares via the same svg_helper._prepare_raster for ALL arms; any
    #: per-arm resize would show up here as a differing digest).
    prepared_sha256: str = ""
    warnings: List[str] = field(default_factory=list)
    error: str = ""

    def to_record(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "repeat": self.repeat,
            "temp": self.temp,
            "valid_xml": self.valid_xml,
            "truncated": self.truncated,
            "truncated_by": self.truncated_by,
            "has_close_tag": self.has_close_tag,
            "n_image_elems": self.n_image_elems,
            "n_paths": self.n_paths,
            "aspect_err_ink": self.aspect_err_ink,
            "aspect_err_unverified": self.aspect_err_unverified,
            "bbox_source": self.bbox_source,
            "iou_ink": self.iou_ink,
            "mae_luma": self.mae_luma,
            "renderer": self.renderer,
            "gen_tokens": self.gen_tokens,
            "wall_s": self.wall_s,
            "prompt_tokens": self.prompt_tokens,
            "prompt_eval_s": self.prompt_eval_s,
            "decode_s": self.decode_s,
            "decode_tps": self.decode_tps,
            "svg_bytes": self.svg_bytes,
            "svg_sha256": self.svg_sha256,
            "timings_missing": self.timings_missing,
            "prepared_sha256": self.prepared_sha256,
            "warnings": list(self.warnings),
            "error": self.error,
        }

    @staticmethod
    def from_record(rec: Dict[str, Any]) -> "ImageRun":
        keep = {k: v for k, v in rec.items() if k in ImageRun.__dataclass_fields__}
        return ImageRun(**keep)


@dataclass
class Arm:
    """§4.1 N13's Arm (variant, binary, model, mmproj, template, tiles, image,
    temp, score) plus the bookkeeping the JSON/resume path needs.
    `image`/`tiles` are the §6.5 LOG-DERIVED provenance values."""

    variant: str = ""
    binary: str = ""
    model: str = ""
    mmproj: str = ""
    template: str = ""
    tiles: Optional[int] = None
    image: Optional[int] = None
    temp: float = 0.0
    score: Dict[str, ImageRun] = field(default_factory=dict)
    # ---- bookkeeping -----------------------------------------------------
    purpose: str = ""
    shipping: bool = False
    expect_2048: bool = True
    port: int = 0
    port_base: int = 8790
    workspace: str = ""
    out_dir: str = ""
    log_path: str = ""
    binary_sha256: str = ""
    model_sha256: str = ""
    mmproj_sha256: str = ""
    chat_template: Optional[str] = None
    #: for the jinja arms (V_U/V_UM): where the served template came from
    #: (GGUF tokenizer.chat_template rendered by --jinja) + the log evidence
    template_provenance: str = ""
    #: the ACTUAL prompt that reached the model for the first traced image
    #: (read back from the server's /slots debug view after the request)
    rendered_prompt: str = ""
    manifest_check: str = "not checked"
    provenance_lines: List[str] = field(default_factory=list)
    load_s: float = 0.0
    error: str = ""
    skipped: str = ""
    complete: bool = False

    # -- serialisation ----------------------------------------------------
    def to_record(self) -> Dict[str, Any]:
        names = sorted(self.score.keys(), key=row_parts)
        return {
            "variant": self.variant,
            "binary": display(self.binary),
            "binary_sha256": self.binary_sha256,
            "model": display(self.model),
            "model_sha256": self.model_sha256,
            "mmproj": display(self.mmproj),
            "mmproj_sha256": self.mmproj_sha256,
            "template": self.template,
            "chat_template": self.chat_template,
            "template_provenance": self.template_provenance,
            "rendered_prompt": self.rendered_prompt,
            "purpose": self.purpose,
            "shipping": self.shipping,
            "image_size": self.image,
            "tiles": self.tiles,
            "provenance": {
                "image_size": self.image,
                "tiles": self.tiles,
                "log_lines": list(self.provenance_lines),
            },
            "port": self.port,
            "log_path": display(self.log_path),
            "load_s": round(self.load_s, 2),
            "manifest_check": self.manifest_check,
            "temp": self.temp,
            "error": self.error,
            "skipped": self.skipped,
            "complete": self.complete,
            "images": [self.score[n].to_record() for n in names],
        }

    @staticmethod
    def from_record(rec: Dict[str, Any]) -> "Arm":
        arm = Arm()
        arm.variant = str(rec.get("variant", ""))
        arm.binary = str(rec.get("binary", ""))
        arm.binary_sha256 = str(rec.get("binary_sha256", ""))
        arm.model = str(rec.get("model", ""))
        arm.model_sha256 = str(rec.get("model_sha256", ""))
        arm.mmproj = str(rec.get("mmproj", ""))
        arm.mmproj_sha256 = str(rec.get("mmproj_sha256", ""))
        arm.template = str(rec.get("template", ""))
        arm.chat_template = rec.get("chat_template")
        arm.template_provenance = str(rec.get("template_provenance") or "")
        arm.rendered_prompt = str(rec.get("rendered_prompt") or "")
        arm.purpose = str(rec.get("purpose", ""))
        arm.shipping = bool(rec.get("shipping", False))
        arm.image = rec.get("image_size")
        arm.tiles = rec.get("tiles")
        prov = rec.get("provenance") or {}
        arm.provenance_lines = list(prov.get("log_lines") or [])
        arm.port = int(rec.get("port") or 0)
        arm.log_path = str(rec.get("log_path") or "")
        arm.load_s = float(rec.get("load_s") or 0.0)
        arm.manifest_check = str(rec.get("manifest_check") or "not checked")
        arm.temp = float(rec.get("temp", 0.0))
        arm.error = str(rec.get("error") or "")
        arm.skipped = str(rec.get("skipped") or "")
        arm.complete = bool(rec.get("complete", False))
        for row in rec.get("images") or []:
            ir = ImageRun.from_record(row)
            arm.score[row_key(ir.name, ir.repeat)] = ir
        return arm

    # -- queries ----------------------------------------------------------
    def row(self, name: str, repeat: int = 1) -> Optional[ImageRun]:
        return self.score.get(row_key(name, repeat))

    def images(self) -> List[str]:
        """Distinct corpus images this arm has at least one row for."""
        return sorted({row_parts(k)[0] for k in self.score})

    def rows_for(self, name: str) -> List[ImageRun]:
        """Every repeat we have for one image, ordered by repeat."""
        rows = [(row_parts(k)[1], ir) for k, ir in self.score.items()
                if row_parts(k)[0] == name]
        return [ir for _, ir in sorted(rows, key=lambda t: t[0])]

    def all_rows(self) -> List[ImageRun]:
        return [self.score[k] for k in sorted(self.score.keys(), key=row_parts)]

    def n_repeats(self) -> int:
        """Max repeat index present (1 for a single-sample arm)."""
        return max([row_parts(k)[1] for k in self.score] or [0])

    def values(self, key: str) -> List[Any]:
        out = []
        for ir in self.score.values():
            val = getattr(ir, key, None)
            if val is not None:
                out.append(val)
        return out

    def means(self) -> Dict[str, Any]:
        runs = list(self.score.values())
        n = len(runs)
        timed = [r for r in runs if not r.timings_missing]

        def _mean(key: str, rows: Optional[List[ImageRun]] = None) -> Optional[float]:
            rows = runs if rows is None else rows
            vals = [getattr(r, key) for r in rows if getattr(r, key) is not None]
            return (sum(vals) / len(vals)) if vals else None

        return {
            "n_images": len({row_parts(k)[0] for k in self.score}),
            "n_rows": n,
            "n_repeats": self.n_repeats(),
            "valid_xml": sum(1 for r in runs if r.valid_xml),
            "truncated": sum(1 for r in runs if r.truncated),
            "n_image_elems": sum(int(r.n_image_elems or 0) for r in runs),
            "aspect_err_ink": _mean("aspect_err_ink"),
            # records-only mean of the rows whose box was fallback-canvas;
            # NOT part of the guard (those rows are not measurable)
            "aspect_err_unverified": _mean("aspect_err_unverified"),
            "iou_ink": _mean("iou_ink"),
            "mae_luma": _mean("mae_luma"),
            "gen_tokens_total": sum(int(r.gen_tokens or 0) for r in runs),
            "gen_tokens_mean": _mean("gen_tokens"),
            "wall_s_mean": _mean("wall_s", timed),
            "wall_s_total": sum(float(r.wall_s or 0.0) for r in runs),
            "prompt_eval_s_mean": _mean("prompt_eval_s", timed),
            "decode_tps_mean": _mean("decode_tps", timed),
            "n_rows_missing_timings": sum(1 for r in runs if r.timings_missing),
            "load_s": round(self.load_s, 2),
            "errors": [r.name for r in runs if r.error],
        }


# ------------------------------------------------------------ GGUF helpers --

_GGUF_TYPES = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
    10: "<Q", 11: "<q", 12: "<d",
}


def gguf_string_kv(path: str, key: str, max_bytes: int = 1 << 26) -> Optional[str]:
    """Read one string KV out of a GGUF header (stdlib; best effort, returns
    None on any surprise).  Used only to RECORD the chat template an arm
    really carries, so the V_A/V_A2 labels cannot drift silently."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)
            n_tensors = int.from_bytes(f.read(8), "little")
            n_kv = int.from_bytes(f.read(8), "little")

            def read(t: int) -> Any:
                if t == 8:                      # string
                    n = int.from_bytes(f.read(8), "little")
                    return f.read(n).decode("utf-8", "replace")
                if t == 9:                      # array
                    at = int.from_bytes(f.read(4), "little")
                    cnt = int.from_bytes(f.read(8), "little")
                    return [read(at) for _ in range(cnt)]
                fmt = _GGUF_TYPES.get(t)
                if fmt is None:
                    raise ValueError("gguf type %d" % t)
                size = 4 if t in (6,) else 8 if t in (12,) else int(
                    {"<B": 1, "<b": 1, "<H": 2, "<h": 2, "<I": 4, "<i": 4,
                     "<Q": 8, "<q": 8}.get(fmt, 1))
                return f.read(size)

            for _ in range(n_kv):
                k = read(8)
                t = int.from_bytes(f.read(4), "little")
                v = read(t)
                if k == key and isinstance(v, str):
                    return v
                if f.tell() > max_bytes:
                    return None
            return None
    except (OSError, ValueError, MemoryError):
        return None


def _sha256_file(path: str, cache: Dict[str, str]) -> str:
    if path in cache:
        return cache[path]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    cache[path] = h.hexdigest()
    return cache[path]


def load_manifest() -> Dict[str, Any]:
    try:
        with open(svg_helper.manifest_path(), "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def manifest_check(arm: Arm, manifest: Dict[str, Any],
                   chans: Dict[str, Optional[str]]) -> str:
    """Verify an arm's artefacts against scripts/svg_helper_manifest.json.
    The bake-off must not measure a file nothing pins, and it must not
    silently measure the WRONG channel: both channels ship a file called
    `Unlimited-SVG-Q8_0.gguf`, so the expected channel is stated per file
    (`local` for our conversion, `ref` for markldn) and a hash that matches
    another channel's pin is a MISMATCH."""
    chans_doc = (manifest.get("channels") or {})
    by_channel: Dict[str, Dict[str, str]] = {}
    for name in ("local", "ref"):
        by_channel[name] = {os.path.basename(str(e.get("file", ""))):
                            str(e.get("sha256", ""))
                            for e in ((chans_doc.get(name) or {}).get("files") or [])}
    problems, checked = [], 0
    for role, path, digest in (("model", arm.model, arm.model_sha256),
                               ("mmproj", arm.mmproj, arm.mmproj_sha256)):
        channel = chans.get(role)
        if not channel:
            continue                       # e.g. the sft bench artefact: unpinned
        base = os.path.basename(path)
        pin = by_channel.get(channel, {}).get(base)
        if pin is None:
            continue                       # the manifest does not describe it
        checked += 1
        if not digest:
            problems.append("%s %s: no hash computed" % (role, base))
        elif digest != pin:
            other = [c for c in by_channel if by_channel[c].get(base) == digest]
            problems.append("%s %s: sha %s != the '%s' channel pin %s%s"
                            % (role, base, digest[:12], channel, pin[:12],
                               " (it IS the %s channel's file!)" % "/".join(other)
                               if other else ""))
    if problems:
        return "MISMATCH: " + "; ".join(problems)
    return ("ok (%d artefact(s) matched their manifest pin)" % checked
            if checked else "not pinned (bench-only artefact)")


# ---------------------------------------------------------------- logging --

class LogCursor:
    """Byte cursor into an arm's server log, so the timing of ONE image
    request can be attributed to that request."""

    #: how long to wait for the print_timing block after a request returns.
    #: MEASURED RACE: the HTTP response is flushed to the client BEFORE
    #: server_task_result_success is appended to the log, so a take() issued
    #: the moment generation finished can miss the whole `prompt eval time`
    #: block (it cost the V_U/wordmark repeat-1 row its prompt_eval_s, and
    #: wrote 0.0 as if the prompt had been free).
    TIMING_WAIT_S = 2.0
    TIMING_POLL_S = 0.05

    def __init__(self, path: str) -> None:
        self.path = path
        self.pos = 0
        self.reset()

    def reset(self) -> None:
        try:
            self.pos = os.path.getsize(self.path)
        except OSError:
            self.pos = 0

    def _read(self) -> Tuple[str, int]:
        """(text after the cursor, new end offset). Missing/unreadable file
        is not an error and does not move the cursor: a log that has not been
        created yet must not swallow the region in front of it."""
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
                end = f.tell()
        except OSError:
            return "", self.pos
        return data.decode("utf-8", "replace"), end

    def take(self) -> str:
        """Return everything written since the last take() and advance."""
        text, end = self._read()
        self.pos = end
        return text

    def wait_for(self, pattern, timeout_s: Optional[float] = None,
                 poll_s: Optional[float] = None) -> Tuple[str, bool]:
        """Poll (bounded) for `pattern` in the region after the cursor, then
        take() it. Returns (text, found).

        The cursor only moves when we return, so the poll re-reads the same
        region instead of consuming it. `pattern` is a compiled regex (or any
        object with .search) or a plain substring. A file that does not exist
        yet is not an error: reset() puts the cursor at 0 and the poll keeps
        trying for `timeout_s` (the log appears when the server starts).
        """
        if timeout_s is None:
            timeout_s = self.TIMING_WAIT_S
        if poll_s is None:
            poll_s = self.TIMING_POLL_S
        timeout_s, poll_s = max(0.0, float(timeout_s)), max(0.005, float(poll_s))
        search = getattr(pattern, "search", None)
        deadline = time.monotonic() + timeout_s
        while True:
            text, end = self._read()
            hit = bool(search(text)) if search is not None else (pattern in text)
            if hit:
                self.pos = end
                return text, True
            if time.monotonic() >= deadline:
                # NOT found: still consume the region (the next image must not
                # re-read this one's log lines) and let the caller record it.
                self.pos = end
                return text, False
            time.sleep(poll_s)


def parse_timings(text: str) -> Dict[str, float]:
    """Sum print_timing prompt/eval lines found in `text` (a resumed document
    produces two of each: the initial pass and the single resume pass)."""
    out = {"prompt_eval_s": 0.0, "decode_s": 0.0, "prompt_tokens": 0, "decode_tokens": 0}
    for ms, tok in _PROMPT_EVAL_RE.findall(text):
        out["prompt_eval_s"] += float(ms) / 1000.0
        out["prompt_tokens"] += int(tok)
    for ms, tok in _EVAL_RE.findall(text):
        out["decode_s"] += float(ms) / 1000.0
        out["decode_tokens"] += int(tok)
    return out


def provenance_lines(text: str, limit: int = 4) -> List[str]:
    out = []
    for line in text.splitlines():
        if "image_size" in line or "preproc_tiles" in line:
            out.append(_scrub(line.strip())[:200])
    return out[-limit:]


# ------------------------------------------------------------ corpus I/O ---

@dataclass
class CorpusImage:
    name: str
    path: str


def ensure_corpus(dirpath: str, size: int, only: Optional[List[str]],
                  rebuild: bool = False) -> List[CorpusImage]:
    """§6.1 corpus. An empty (or absent) DIR gets the deterministic images
    from scripts/svg_corpus.py (that module owns the drawing code — never
    duplicated here). A DIR that already holds *.png/*.jpg is used as-is,
    which is how real photos join the gate without code changes."""
    exists = []
    if os.path.isdir(dirpath) and not rebuild:
        for entry in sorted(os.listdir(dirpath)):
            if entry.lower().endswith(IMAGE_EXTS):
                exists.append(os.path.join(dirpath, entry))
    if not exists:
        try:
            paths = svg_corpus.build_corpus(dirpath, size=size)
        except ImportError as exc:
            raise SystemExit("[!] corpus %s is empty and the synthetic corpus "
                             "cannot be generated without Pillow (%s)"
                             % (display(dirpath), exc))
        exists = [str(p) for p in paths]
    imgs = [CorpusImage(name=os.path.splitext(os.path.basename(p))[0], path=p)
            for p in sorted(exists)]
    if only:
        have = {c.name for c in imgs}
        missing = [n for n in only if n not in have]
        if missing:
            raise SystemExit(
                "[!] --images names not present in the corpus: %s\n    corpus "
                "%s has: %s" % (", ".join(missing), display(dirpath),
                                ", ".join(sorted(have))))
        imgs = [c for c in imgs if c.name in set(only)]
    if not imgs:
        raise SystemExit("[!] corpus %s is empty and PIL is unavailable to "
                         "generate it" % display(dirpath))
    return imgs


def corpus_manifest(imgs: List[CorpusImage]) -> List[Dict[str, Any]]:
    try:
        return svg_corpus.manifest([c.path for c in imgs])
    except Exception as exc:  # PIL missing: the row set stays, the geometry goes
        _log("corpus manifest unavailable (%s)" % exc)
        return [{"name": c.name, "sha256": _sha256_file(c.path, {}),
                 "ink_bbox": None, "aspect": None} for c in imgs]


def prepared_raster_sha(img: CorpusImage, scratch_parent: str) -> str:
    """FAIRNESS PROOF: sha256 of the EXACT 2048-px raster the harness sends.

    Re-runs the very same svg_helper._prepare_raster() every generation path
    uses (V_A through raster_to_svg, V_B/V_C/V_U/V_UM through
    _generate_degraded) into a scratch dir, hashes the result and deletes it.
    The prepared bytes depend only on the source image bytes (fixed PREP =
    2048x2048 gray-127 pad; no arm-dependent parameter exists anywhere in the
    prepare or the request body), so equal digests across arms prove the same
    pixels were sent.  Best effort: '' when PIL is unavailable or prepare
    fails — the generation itself will fail loudly in that case."""
    d = os.path.join(scratch_parent, "run", "prepared-sha")
    try:
        os.makedirs(d, exist_ok=True)
        prepared = svg_helper._prepare_raster(img.path, work_dir=d)
        try:
            return _sha256_file(prepared, {})
        finally:
            svg_helper.unlink_prepared(prepared, img.path)
    except (svg_helper.HelperError, OSError) as exc:
        _log("prepared-sha(%s): unavailable (%s)" % (img.name, exc))
        return ""


def jinja_template_provenance(log_text: str,
                              chat_template: Optional[str]) -> str:
    """Record, for a jinja arm, WHERE the served template came from: the
    startup-log lines mentioning jinja/chat-template plus the GGUF key the
    arm's chat_template field was read from (same source the existing arms
    record; --jinja makes the server render it instead of the mini-parser)."""
    hits = [ln.strip() for ln in log_text.splitlines()
            if re.search(r"jinja|chat.?template", ln, re.I)]
    parts = ["served from tokenizer.chat_template in the GGUF (%d chars), "
             "rendered by --jinja" % (len(chat_template) if chat_template
                                       else 0)]
    if hits:
        parts.append("server log: " + " | ".join(_scrub(ln)[:160] for ln in hits[-3:]))
    else:
        parts.append("server log printed no jinja/template line (silent "
                     "apply at -lv 4)")
    return "; ".join(parts)


def slots_rendered_prompt(p: int) -> str:
    """The ACTUAL prompt that reached the model, read back from the server's
    own /slots debug view (server-context.cpp:870 detokenizes the current —
    or just-finished, task_prev — task's tokens, image placeholder included).
    Best effort: '' on any surprise."""
    try:
        status, payload = svg_helper._http_json("GET", p, "/slots", timeout=5.0)
    except Exception:
        return ""
    if status != 200 or not isinstance(payload, list):
        return ""
    for slot in payload:
        if isinstance(slot, dict):
            pr = slot.get("prompt")
            if isinstance(pr, str) and pr.strip():
                # while/after generation the server's debug view keeps
                # appending; if the slot's own "generated" text was included
                # as a suffix, cut it so we report the PROMPT only
                gen = slot.get("generated")
                if isinstance(gen, str) and gen and pr.endswith(gen):
                    pr = pr[:len(pr) - len(gen)]
                return pr
    return ""


# ------------------------------------------------------------- generation --

@dataclass
class Gen:
    """The bits of svg_helper.SvgResult the bench needs, from either path."""
    path: str = ""
    gen_tokens: int = 0
    wall_s: float = 0.0
    warnings: List[str] = field(default_factory=list)
    ok: bool = False
    svg_bytes: int = 0
    sha256: str = ""


def _generate_degraded(arm: Arm, image_path: str, out_path: str, *,
                       mode: str, temperature: float, max_tokens: int,
                       timeout_s: float, seed: Optional[int]) -> Gen:
    """One trace for the 1024-px arms (V_B/V_C), built out of the SAME
    svg_helper primitives raster_to_svg() uses — but WITHOUT its
    ensure_svg_server() provenance refusal, which by design will not start a
    server that is not 2048/0-tiles (that guard is what the bake-off is
    measuring against, so it cannot also gate the measurement)."""
    _ = mode
    t0 = time.monotonic()
    deadline = t0 + float(timeout_s)
    warnings: List[str] = []
    work_dir = svg_helper.prepared_dir()
    prepared = ""
    # NIT A: the previously-here lock_fd open/LOCK_UN was DEAD CODE — the fd
    # was never flock()ed, so the "unlock" serialised nothing (and each arm
    # has its own WORKSPACE_DIR, hence its own run/svg_server.lock anyway).
    # Removed rather than made real: the bench runs its arms and images in a
    # strictly sequential single-threaded loop (main -> run_arm per arm, one
    # server up at a time), so no cross-process serialisation is needed here;
    # svg_helper's single-flight lock protects the SHIPPING path, which goes
    # through raster_to_svg proper, not this degraded-arm code path.
    collected: List[str] = []
    aborted = ""
    resume_used = False
    gen_tokens = 0
    text = ""
    try:
        # MAJOR 1 + BLOCKER 1 (the contract svg_helper.raster_to_svg follows):
        # prepare under a name that is unique per source version, and delete it
        # afterwards — run/prepared/ is not a scratch volume.  The unique name
        # and the cleanup hold regardless of any lock, and the 2048 arms go
        # through raster_to_svg proper.
        prepared = svg_helper._prepare_raster(image_path, work_dir=work_dir)
        try:
            text, gen_tokens, usage = svg_helper._post_image(
                svg_helper.TEXT_AFTER_IMAGE, prepared, max_tokens=max_tokens,
                temperature=float(temperature), deadline=deadline, seed=seed,
                p=arm.port, on_chunk=collected.append)
            svg_helper._check_prefix_tokens(usage, warnings)
        except svg_helper.StreamAbort as exc:
            aborted = "timeout" if "deadline" in str(exc) else "stream_error"
        if not aborted and "</svg>" not in text.lower() and time.monotonic() < deadline:
            try:
                cont, cont_tokens = svg_helper._resume(
                    text, prepared, deadline=deadline, temperature=float(temperature),
                    max_tokens=max_tokens, seed=seed, on_chunk=collected.append)
                gen_tokens += cont_tokens
                text = text + cont
            except svg_helper.StreamAbort as exc:
                aborted = ("resume_timeout" if "deadline" in str(exc)
                           else "resume_stream_error")
            resume_used = True
        if aborted:
            warnings.append(aborted)
            text = "".join(collected)          # keep the PARTIAL document
        final_text, rep, extra = svg_helper._finalize_text(text, True)
        warnings.extend(extra)
    finally:
        svg_helper.unlink_prepared(prepared, image_path)
    if not final_text.strip():
        return Gen(gen_tokens=gen_tokens, wall_s=time.monotonic() - t0,
                   warnings=warnings, ok=False)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    sha = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
    tmp = "%s.tmp-%d" % (out_path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(final_text)
    os.replace(tmp, out_path)
    if resume_used:
        warnings.append("resume_used")
    return Gen(path=out_path, gen_tokens=int(gen_tokens),
               wall_s=time.monotonic() - t0, warnings=warnings,
               ok=bool(rep.valid and not aborted),
               svg_bytes=os.path.getsize(out_path), sha256=sha)


def generate_one(arm: Arm, img: CorpusImage, max_tokens: int, temp: float,
                 deadline_s: float, mode: str, seed: Optional[int]) -> Gen:
    """Shipping arms go through the SHIPPED path (svg_helper.raster_to_svg);
    degraded arms go through the equivalent primitive call."""
    out_path = os.path.join(arm.out_dir, "%s.svg" % img.name)
    if arm.expect_2048:
        res = svg_helper.raster_to_svg(
            img.path, out_path, mode=mode, temperature=temp,
            max_tokens=max_tokens, timeout_s=deadline_s, seed=seed)
        return Gen(path=res.path, gen_tokens=res.gen_tokens,
                   wall_s=res.wall_ms / 1000.0, warnings=list(res.warnings),
                   ok=res.ok, svg_bytes=res.bytes, sha256=res.sha256)
    return _generate_degraded(arm, img.path, out_path, mode=mode,
                              temperature=temp, max_tokens=max_tokens,
                              timeout_s=deadline_s, seed=seed)


# ------------------------------------------------------------- lifecycle ---

def _apply_arm_env(arm: Arm) -> None:
    """Point svg_helper AND scripts/start_svg_server.sh (the ONE flag list) at
    this arm.  Everything else (cores, threads, ctx, marker, RAM floor) keeps
    coming from the environment / the script's own defaults.  The bench's own
    path model (_ORIG_ROOTS) is frozen, so this mutation cannot leak."""
    os.environ["WORKSPACE_DIR"] = arm.workspace
    os.environ["SVG_PORT"] = str(arm.port)
    os.environ["SVG_BIN"] = arm.binary
    os.environ["SVG_MODEL"] = arm.model
    os.environ["SVG_MMPROJ"] = arm.mmproj
    # jinja arms (V_U/V_UM): the GGUF ships a real chat template the built-in
    # mini-parser cannot render — start_svg_server.sh appends --jinja on this
    # flag (same env-selected-flag pattern as SVG_SPEC_TYPE).  Everything else
    # keeps the ONE literal argv list (N10).
    os.environ["SVG_JINJA"] = "1" if arm.template == "jinja" else "0"
    # jinja arms additionally read back the ACTUAL prompt from the server's
    # /slots debug view: LLAMA_ARG_ENDPOINT_SLOTS enables the endpoint (env
    # twin of the --slots flag) and LLAMA_SERVER_SLOTS_DEBUG=1 makes /slots
    # return the full debug JSON incl. the detokenized prompt.  Both die with
    # the arm (restored from _ARM_ENV_KEYS); other arms never see them.
    if arm.template == "jinja":
        os.environ["LLAMA_ARG_ENDPOINT_SLOTS"] = "1"
        os.environ["LLAMA_SERVER_SLOTS_DEBUG"] = "1"
    else:
        os.environ.pop("LLAMA_ARG_ENDPOINT_SLOTS", None)
        os.environ.pop("LLAMA_SERVER_SLOTS_DEBUG", None)
    # The bench verifies its OWN channel (manifest_check() + sha256 in the
    # JSON); start_svg_server.sh's local-channel gate would hash 3.9 GiB twice.
    os.environ["MODCHIP_SVG_SKIP_VERIFY"] = "1"
    # the idle reaper must not unload a server between corpus images
    os.environ.setdefault("MODCHIP_SVG_IDLE_SEC", "7200")


def _wait_ready(arm: Arm, wait_s: float) -> Dict[str, Any]:
    """Like svg_helper._wait_ready, but the provenance line is RECORDED rather
    than asserted (the arms differ in resolution by design).  Identity is
    still asserted through assert_server_identity(): a foreign server on the
    arm's port is a refusal, never a measurement."""
    deadline = time.monotonic() + float(wait_s)
    while time.monotonic() < deadline:
        pid = svg_helper.read_pid(svg_helper.pid_file())
        if pid is None or not svg_helper.is_pid_alive(pid):
            raise svg_helper.HelperError(
                "svg server for %s exited during start (see %s)"
                % (arm.variant, display(arm.log_path)), 75)
        if svg_helper.is_port_up(arm.port):
            try:
                svg_helper.assert_server_identity(arm.port)
            except svg_helper.HelperError as exc:
                msg = str(exc)
                if "HTTP 5" in msg or "HTTP 0" in msg:
                    time.sleep(0.5)      # bound but still loading
                    continue
                raise
            prov = svg_helper.read_provenance(arm.log_path)
            if prov["image_size"] is not None:
                return prov
        time.sleep(0.5)
    raise svg_helper.HelperError(
        "svg server for %s not ready within %.0f s (see %s)"
        % (arm.variant, wait_s, display(arm.log_path)), 75)


def start_arm_server(arm: Arm, wait_s: float) -> Dict[str, Any]:
    """Bring up this arm's server through scripts/start_svg_server.sh (reuses
    svg_helper._launch_server: same log redirection, same pid file, same
    argv — no flag list here)."""
    if svg_helper.is_port_up(arm.port):
        svg_helper.stop_svg_server(force=True)      # our own stale pid file?
        if svg_helper.is_port_up(arm.port):
            svg_helper.assert_server_identity(arm.port)  # refuses a foreign id
            raise svg_helper.HelperError(
                "port %d is up with our alias but no pid file we own — refusing "
                "to reuse it (kill it or pick another port)" % arm.port, 75)
    free = svg_helper.mem_available_gib()
    floor = svg_helper.min_free_gib()
    if free < floor:
        raise svg_helper.HelperError(
            "RAM gate: MemAvailable %.2f GiB < %.2f GiB (MODCHIP_SVG_MIN_FREE_GIB)"
            % (free, floor), 75)
    svg_helper._check_binary()
    t0 = time.monotonic()
    svg_helper._launch_server()
    prov = _wait_ready(arm, wait_s)
    arm.load_s = time.monotonic() - t0
    return prov


def stop_arm_server(arm: Arm) -> None:
    try:
        svg_helper.stop_svg_server(force=True)
    except Exception as exc:  # never let teardown mask a measurement
        _log("%s: server stop failed: %s" % (arm.variant, exc))


# ------------------------------------------------------------------ run ---

def apply_repeat_paths(arm: Arm, repeat: int) -> Arm:
    """Point an arm's scratch roots at ONE repeat.

    Repeat 1 keeps the historical `<bench>/<VARIANT>/{ws,svg}` layout (the
    published runs stay reproducible); repeat n > 1 gets
    `<bench>/r<n>/<VARIANT>/...`. Every (arm, repeat) pair is its OWN server
    session, which is the point: a second request inside a live session is an
    automatic prefix-cache hit (measured: prompt_eval 21.0 s -> 0.02 s) and
    measures nothing about the arm.
    """
    root = bench_root() if int(repeat) <= 1 else os.path.join(bench_root(),
                                                              "r%d" % int(repeat))
    arm.workspace = os.path.join(root, arm.variant, "ws")
    arm.out_dir = os.path.join(root, arm.variant, "svg")
    arm.log_path = os.path.join(arm.workspace, "logs", "svg_server.log")
    os.makedirs(arm.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(arm.log_path), exist_ok=True)
    return arm


def make_arm(variant: str, files: Dict[str, str], temp: float,
             repeat: int = 1) -> Arm:
    spec = VARIANTS[variant]
    arm = Arm()
    arm.variant = variant
    arm.binary = files[spec["binary"]]
    arm.model = files[spec["model"]]
    arm.mmproj = files[spec["mmproj"]]
    arm.template = str(spec["template"])
    arm.purpose = str(spec["purpose"])
    arm.shipping = bool(spec["shipping"])
    arm.expect_2048 = bool(spec["expect_2048"])
    arm.port = int(spec["port"])
    arm.temp = float(temp)
    return apply_repeat_paths(arm, repeat)


def arm_missing_files(arm: Arm) -> List[str]:
    return [display(p) for p in (arm.binary, arm.model, arm.mmproj)
            if not os.path.isfile(p)]


def run_arm(arm: Arm, images: List[CorpusImage], *, gate: "Gate",
            max_tokens: int = DEFAULT_MAX_TOKENS,
            deadline_s: float = DEFAULT_IMAGE_DEADLINE_S,
            renderer: str = "auto", mode: str = "icon",
            seed: Optional[int] = None, wait_s: float = DEFAULT_WAIT_READY_S,
            repeat: int = 1,
            log: Callable[[str], None] = _log) -> Arm:
    """Start this arm's server, trace every pending corpus image, score it,
    save the gate JSON after EVERY image, tear the server down.

    ONE server session per call, so `--repeats N` (one call per repeat) is
    also one fresh session per repeat — never a prefix-cache hit.
    """
    apply_repeat_paths(arm, repeat)
    todo = [c for c in images
            if not arm.row(c.name, repeat) or arm.row(c.name, repeat).error]
    if not todo:
        arm.complete = arm_complete(arm, images, gate.repeats())
        return arm
    saved_env = {k: os.environ.get(k) for k in _ARM_ENV_KEYS}
    try:
        return _run_arm_inner(arm, todo, gate=gate, max_tokens=max_tokens,
                              deadline_s=deadline_s, renderer=renderer, mode=mode,
                              seed=seed, wait_s=wait_s, repeat=repeat, log=log)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_arm_inner(arm: Arm, todo: List[CorpusImage], *, gate: "Gate",
                   max_tokens: int, deadline_s: float, renderer: str, mode: str,
                   seed: Optional[int], wait_s: float, repeat: int,
                   log: Callable[[str], None]) -> Arm:
    """Body of run_arm(), with the environment save/restore handled outside."""
    missing = arm_missing_files(arm)
    if missing:
        arm.error = "missing artefact(s): %s" % ", ".join(missing)
        log("%s: %s" % (arm.variant, arm.error))
        return arm
    _apply_arm_env(arm)
    cache: Dict[str, str] = gate.sha_cache
    try:
        arm.binary_sha256 = _sha256_file(arm.binary, cache)
        arm.model_sha256 = _sha256_file(arm.model, cache)
        arm.mmproj_sha256 = _sha256_file(arm.mmproj, cache)
        arm.chat_template = gguf_string_kv(arm.model, "tokenizer.chat_template")
        arm.manifest_check = manifest_check(arm, gate.manifest, {
            "model": VARIANTS[arm.variant].get("model_channel"),
            "mmproj": VARIANTS[arm.variant].get("mmproj_channel"),
        })
        if arm.manifest_check.startswith("MISMATCH"):
            arm.error = "manifest verification failed: %s" % arm.manifest_check
            log("[!] %s: %s" % (arm.variant, arm.error))
            return arm
        log("%s: starting %s on :%d (model %s, mmproj %s)"
            % (arm.variant, display(arm.binary), arm.port,
               os.path.basename(arm.model), os.path.basename(arm.mmproj)))
        # NOTE: the cursor is created AFTER start_arm_server() — _launch_server()
        # ROTATES logs/svg_server.log (-> .1) at every fresh launch, so a cursor
        # positioned in the pre-rotation file sits past EOF of the new one and
        # take() would return nothing (a re-run in the same bench workspace
        # would silently record EMPTY provenance lines; found while adding the
        # V_U/V_UM arms).  Reading the rotated-in log from 0 is exactly the
        # state of a first run, which reproduces the published provenance.
        prov = start_arm_server(arm, wait_s)
        cursor = LogCursor(arm.log_path)
        cursor.pos = 0
        arm.image = prov["image_size"]
        arm.tiles = prov["tiles"]
        startup_log = cursor.take()
        arm.provenance_lines = provenance_lines(startup_log)
        if arm.template == "jinja":
            arm.template_provenance = jinja_template_provenance(startup_log,
                                                                 arm.chat_template)
            log("%s: template provenance — %s"
                % (arm.variant, arm.template_provenance))
        log("%s: READY in %.1f s — log says image_size=%s tiles=%s"
            % (arm.variant, arm.load_s, arm.image, arm.tiles))
        if arm.expect_2048:
            # the shipping guard, asserted for the shipping arms only
            svg_helper.assert_provenance(arm.log_path)
        try:
            for img in todo:
                cursor.reset()
                t0 = time.monotonic()
                key = row_key(img.name, repeat)
                run = ImageRun(name=img.name, temp=arm.temp, repeat=repeat)
                # fairness: the digest of the raster THIS arm is about to send
                run.prepared_sha256 = prepared_raster_sha(img, arm.workspace)
                try:
                    gen = generate_one(arm, img, max_tokens, arm.temp,
                                       deadline_s, mode, seed)
                except svg_helper.HelperError as exc:
                    run.error = "%s" % exc
                    run.wall_s = time.monotonic() - t0
                    arm.score[key] = run
                    gate.save()
                    log("%s/%s r%d: ERROR %s" % (arm.variant, img.name, repeat, exc))
                    break
                wall_s = time.monotonic() - t0
                # the print_timing block lands in the log AFTER the response is
                # flushed (measured race): poll briefly, and if it is still
                # absent record the row as timings_missing rather than 0.0.
                timing_text, timed = cursor.wait_for(_PROMPT_EVAL_RE)
                timings = parse_timings(timing_text)
                run.timings_missing = not timed and not timings["prompt_tokens"]
                if run.timings_missing:
                    log("%s/%s: no print_timing block in the log within %.1f s "
                        "— timings recorded as MISSING, not 0"
                        % (arm.variant, img.name, LogCursor.TIMING_WAIT_S))
                if arm.template == "jinja" and not arm.rendered_prompt:
                    # once per arm: the ACTUAL prompt that reached the model
                    # (server /slots detokenizes the just-finished task)
                    arm.rendered_prompt = slots_rendered_prompt(arm.port)
                    gate.notes.append(
                        "%s: rendered prompt (first traced image, from /slots): "
                        "%r" % (arm.variant, arm.rendered_prompt[:300]))
                    log("%s: rendered prompt = %r"
                        % (arm.variant, arm.rendered_prompt[:300]))
                if gen.path and os.path.isfile(gen.path):
                    sc = svg_fidelity.score(img.path, gen.path,
                                             renderer=renderer,
                                             gen_tokens=gen.gen_tokens,
                                             wall_s=wall_s)
                    run.valid_xml = bool(sc.valid_xml)
                    run.has_close_tag = bool(sc.has_close)
                    run.n_image_elems = int(sc.n_image_elems)
                    run.n_paths = int(sc.n_paths)
                    run.aspect_err_ink = sc.aspect_err_ink
                    run.aspect_err_unverified = sc.aspect_err_unverified
                    run.bbox_source = sc.bbox_source
                    run.iou_ink = sc.iou_ink
                    run.mae_luma = sc.mae_luma
                    run.renderer = sc.renderer
                    run.svg_bytes = int(gen.svg_bytes or os.path.getsize(gen.path))
                    run.svg_sha256 = gen.sha256
                run.gen_tokens = int(gen.gen_tokens)
                run.wall_s = round(wall_s, 2)
                run.warnings = list(gen.warnings)
                run.prompt_tokens = int(timings.get("prompt_tokens", 0))
                run.prompt_eval_s = round(float(timings.get("prompt_eval_s", 0.0)), 2)
                run.decode_s = round(float(timings.get("decode_s", 0.0)), 2)
                if run.decode_s > 0 and timings.get("decode_tokens"):
                    run.decode_tps = round(timings["decode_tokens"] / run.decode_s, 2)
                # truncated: the toolkit's own verdict first, then the budget
                run.truncated = ("truncated" in gen.warnings) or (not run.has_close_tag)
                if run.truncated:
                    if "timeout" in " ".join(gen.warnings):
                        run.truncated_by = "deadline"
                    elif max_tokens and run.gen_tokens >= max_tokens:
                        run.truncated_by = "max_tokens"
                    else:
                        run.truncated_by = "model"
                arm.score[key] = run
                gate.save()
                log("%s/%s r%d: valid=%s trunc=%s aerr=%s iou=%s tok=%d wall=%.1fs "
                    "(prompt %.1fs, decode %.2f t/s%s)"
                    % (arm.variant, img.name, repeat, run.valid_xml, run.truncated,
                       _fmt(run.aspect_err_ink), _fmt(run.iou_ink), run.gen_tokens,
                       run.wall_s, run.prompt_eval_s, run.decode_tps,
                       ", timings MISSING" if run.timings_missing else ""))
        finally:
            stop_arm_server(arm)
        arm.complete = arm_complete(arm, gate.images, gate.repeats())
    except svg_helper.HelperError as exc:
        arm.error = str(exc)
        log("[!] %s: %s" % (arm.variant, exc))
        stop_arm_server(arm)
    except KeyboardInterrupt:
        stop_arm_server(arm)
        raise
    return arm


# --------------------------------------------------------------- decision --

#: the paired primary metric (higher is better) and the paired GUARD (lower is
#: better). aspect_err_ink stayed blocking, but it is now evaluated PAIRED and
#: on Tier-1-clean rows only, so a malformed document in one arm can no longer
#: make the other arm look right (or wrong) — that flip cost a SHIP_LOCAL /
#: ABORT_CONVERTER disagreement between two runs of one command.
#: A fallback-canvas box (text-only / image-only trace: the "content box" IS
#: the canvas, so the naive number is identical in every arm and measures the
#: source image) is NOT MEASURABLE: svg_fidelity reports aspect_err_ink None
#: and paired_compare() drops the row with "no aspect_err_ink row", so the
#: broken-instrument case neither helps nor hurts any arm. The naive value
#: survives in the rows' aspect_err_unverified for records.
PRIMARY_METRIC = "iou_ink"
GUARD_METRIC = "aspect_err_ink"

#: the arms that can ship (V_A2 is the plan's template hypothesis)
SHIPPING_VARIANTS = ("V_A", "V_A2")

#: the paired mean iou_ink advantage the shipping arm must show
DEFAULT_MIN_MARGIN = 0.02

#: what the JSON says when the run has one sample per image
SINGLE_SAMPLE_POWER = "single-sample — not decisive"

_INF = float("inf")


@dataclass
class Decision:
    verdict: str = "INCOMPLETE_RUN"
    exit_code: int = VERDICT_EXIT["INCOMPLETE_RUN"]
    passed: bool = False
    rule: str = SHIP_RULE
    reasons: List[str] = field(default_factory=list)
    winner: str = ""
    tier1_pass: bool = False
    tier2_measured: bool = False
    paper_promotion: bool = False
    #: "paired: N repeats x M images" or SINGLE_SAMPLE_POWER, never silent
    statistical_power: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "passed": self.passed,
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "winner": self.winner,
            "tier1_pass": self.tier1_pass,
            "tier2_measured": self.tier2_measured,
            "paper_promotion": self.paper_promotion,
            "statistical_power": self.statistical_power,
            "reasons": list(self.reasons),
            "detail": self.detail,
        }


def _fmt(v: Optional[float], nd: int = 4) -> str:
    if v is None:
        return "null"
    if isinstance(v, float):
        return ("%.*f" % (nd, v)).rstrip("0").rstrip(".") or "0"
    return str(v)


def arm_complete(arm: Arm, images: List[CorpusImage], repeats: int = 1) -> bool:
    """Crash-resume predicate: every requested (image, repeat) row exists and
    carried no error. Repeat 1 alone keeps the pre-`--repeats` semantics."""
    reps = max(1, int(repeats))
    for img in images:
        for r in range(1, reps + 1):
            row = arm.row(img.name, r)
            if row is None or row.error:
                return False
    return True


def tier1_failures(arm: Arm) -> List[str]:
    """§5 Tier-1 blockers + the §6.5 log check, per arm (empty list = pass).

    EVERY row counts: with --repeats the same image is traced N times, and one
    malformed document in one session is a Tier-1 failure (the point of the
    repeats is that a converter that breaks 1 time in 3 does not ship). The
    message names (image, repeat) so a reader sees 1/18, not 18/18."""
    out: List[str] = []
    if arm.error:
        out.append("%s: arm error: %s" % (arm.variant, arm.error))
    runs = arm.all_rows()
    if not runs:
        out.append("%s: no images measured" % arm.variant)
        return out
    bad_valid = ["%s r%d" % (r.name, r.repeat) for r in runs if not r.valid_xml]
    if bad_valid:
        out.append("%s: valid_xml false on %s" % (arm.variant, ", ".join(bad_valid)))
    trunc = ["%s r%d" % (r.name, r.repeat) for r in runs if r.truncated]
    if trunc:
        out.append("%s: truncated != 0 on %s" % (arm.variant, ", ".join(trunc)))
    imgs = ["%s r%d" % (r.name, r.repeat) for r in runs if r.n_image_elems]
    if imgs:
        out.append("%s: n_image_elems > 0 on %s" % (arm.variant, ", ".join(imgs)))
    if arm.expect_2048 and (arm.image != 2048 or (arm.tiles or 0) != 0):
        out.append("%s: §6.5 log check failed (image_size=%s tiles=%s, want "
                   "2048/0)" % (arm.variant, arm.image, arm.tiles))
    return out


def _mean_of(arm: Arm, key: str) -> Optional[float]:
    vals = arm.values(key)
    return (sum(vals) / len(vals)) if vals else None


def _mean(vals: List[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _median(vals: List[float]) -> Optional[float]:
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    n = len(vals)
    mid = n // 2
    return vals[mid] if n % 2 else 0.5 * (vals[mid - 1] + vals[mid])


def per_image_median(arm: Arm, key: str) -> Dict[str, float]:
    """median over the repeats of each image. An image with no usable row is
    absent, never zero (None means "not measured", §5)."""
    out: Dict[str, float] = {}
    for name in arm.images():
        vals = [getattr(r, key) for r in arm.rows_for(name)
                if getattr(r, key, None) is not None]
        med = _median(vals)
        if med is not None:
            out[name] = med
    return out


def tier1_clean_images(arm: Arm) -> Dict[str, bool]:
    """image -> True when EVERY repeat of it is valid_xml, not truncated and
    free of <image> elements. Paired comparisons run on clean images only,
    in BOTH arms, which is what stops one arm's bad document from being
    scored against the other arm's good one."""
    out: Dict[str, bool] = {}
    for name in arm.images():
        rows = arm.rows_for(name)
        out[name] = bool(rows) and all(r.valid_xml and not r.truncated
                                       and not r.n_image_elems and not r.error
                                       for r in rows)
    return out


def noise_quant(arm: Arm, key: str = PRIMARY_METRIC) -> Dict[str, Any]:
    """Within-arm repeat swing per image (max - min over the repeats of the
    raw rows): the resolution FLOOR. A per-image delta smaller than this is
    not evidence about anything, which is the whole reason §6.3 is paired."""
    per: Dict[str, Any] = {}
    for name in arm.images():
        vals = [getattr(r, key) for r in arm.rows_for(name)
                if getattr(r, key, None) is not None]
        if not vals:
            continue
        per[name] = {"values": [round(v, 6) for v in vals],
                     "median": round(_median(vals) or 0.0, 6),
                     "spread": round(max(vals) - min(vals), 6)}
    spreads = [v["spread"] for v in per.values()]
    return {
        "metric": key,
        "per_image": per,
        "mean_within_arm_repeat_spread": round(_mean(spreads) or 0.0, 6)
                                        if spreads else None,
        "worst_within_arm_repeat_spread": round(max(spreads), 6) if spreads else None,
    }


def bootstrap_p_positive(deltas: List[float],
                         n_resamples: int = _BOOTSTRAP_N,
                         seed: int = _BOOTSTRAP_SEED) -> Tuple[Optional[float],
                                                               Optional[List[float]]]:
    """One-sided bootstrap over IMAGES for H1: mean(delta) > 0.

    The resampling unit is the IMAGE (the paired per-image median delta), not
    the row: repeats of one image are not independent evidence, and 6 images
    is 6 observations however many times they were traced. p is the share of
    resampled means at or below zero (with the +1/+1 continuity correction, so
    p is never reported as 0). Returns (p, 95% percentile CI of the mean)."""
    vals = [d for d in deltas if d is not None]
    k = len(vals)
    if k == 0:
        return None, None
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(int(n_resamples)):
        pick = [vals[rng.randrange(k)] for _ in range(k)]
        means.append(sum(pick) / k)
    means.sort()
    below = sum(1 for m in means if m <= 0.0)
    p = (below + 1) / (n_resamples + 1)
    last = len(means) - 1
    ci = [round(means[int(0.025 * last)], 6), round(means[int(0.975 * last)], 6)]
    return round(p, 6), ci


def paired_compare(ship: Arm, base: Arm, key: str) -> Dict[str, Any]:
    """The §6.3 comparison: per-image median over repeats, then the PAIRED
    delta against `base`, on the images BOTH arms measured on EVERY repeat and
    that are Tier-1 clean in BOTH arms.

    Every row dropped from the pairing is listed in `rows_excluded` with the
    arm and the reason, because "which images did the verdict rest on" is the
    first thing the next reader has to be able to check."""
    ship_med = per_image_median(ship, key)
    base_med = per_image_median(base, key)
    ship_clean = tier1_clean_images(ship)
    base_clean = tier1_clean_images(base)
    paired: List[str] = []
    excluded: List[Dict[str, str]] = []

    def drop(name: str, arm_v: str, reason: str) -> None:
        excluded.append({"image": name, "arm": arm_v, "reason": reason})

    # iterate EVERY image either arm has a row for, not just the images that
    # produced a median: an image whose metric is None in BOTH arms (e.g. the
    # fallback-canvas rows of a text-only trace, which are reported as NOT
    # MEASURABLE) must still show up in rows_excluded — a pairing that
    # silently loses images is exactly how an instrument bug hides.
    for name in sorted(set(ship.images()) | set(base.images())
                       | set(ship_med) | set(base_med)):
        if name not in ship_med:
            drop(name, ship.variant, "no %s row" % key)
        elif name not in base_med:
            drop(name, base.variant, "no %s row" % key)
        elif not ship_clean.get(name, False):
            drop(name, ship.variant, "not Tier-1 clean in every repeat")
        elif not base_clean.get(name, False):
            drop(name, base.variant, "not Tier-1 clean in every repeat")
        else:
            paired.append(name)
    deltas = {n: ship_med[n] - base_med[n] for n in paired}
    vals = [deltas[n] for n in paired]
    p, ci = bootstrap_p_positive(vals)
    spread = noise_quant(ship, key)
    spread_b = noise_quant(base, key)
    return {
        "metric": key,
        "shipping": ship.variant,
        "baseline": base.variant,
        "n_paired": len(paired),
        "images_paired": paired,
        "rows_excluded": excluded,
        "per_image_median": {ship.variant: {n: round(ship_med[n], 6) for n in paired},
                             base.variant: {n: round(base_med[n], 6) for n in paired}},
        "per_image_median_delta": {n: round(deltas[n], 6) for n in paired},
        "mean_paired_delta": (round(_mean(vals), 6) if vals else None),
        "wins": sum(1 for v in vals if v > 0),
        "bootstrap_p_one_sided": p,
        "bootstrap_ci95": ci,
        "noise_quant": {"shipping": spread, "baseline": spread_b},
        "noise_worst_of_pair": (max([s for s in
                                     (spread["worst_within_arm_repeat_spread"],
                                      spread_b["worst_within_arm_repeat_spread"])
                                     if s is not None] or [None])),
    }


def _baseline_names(baseline: Any) -> List[str]:
    if baseline is None:
        return []
    if isinstance(baseline, str):
        return [x.strip() for x in baseline.split(",") if x.strip()]
    return [str(x).strip() for x in baseline if str(x).strip()]


def _iou_measurable(arm: Arm) -> bool:
    return bool(arm.values("iou_ink"))


def _vc_differs_from_vb(vc: Arm, vb: Arm) -> Optional[str]:
    """§6.3's `V_C != V_B`.  AMBIGUITY: the plan does not define "!=", so it is
    read as "the mixed arm does not behave like the reference arm", evaluated
    as (i) a different Tier-1 outcome, or (ii) when iou_ink is measurable for
    both, |mean iou(V_C) - mean iou(V_B)| > 0.05 (the plan's own granularity
    for a meaningful iou difference, §6.3 paper-promotion row).  Equal Tier-1
    outcomes with an unmeasurable iou stay "equal" (no evidence to the
    contrary)."""
    vc_pass = not tier1_failures(vc)
    vb_pass = not tier1_failures(vb)
    if vc_pass != vb_pass:
        return ("Tier-1 outcome differs (V_C %s, V_B %s)"
                % ("pass" if vc_pass else "fail", "pass" if vb_pass else "fail"))
    i_c, i_b = _mean_of(vc, "iou_ink"), _mean_of(vb, "iou_ink")
    if i_c is not None and i_b is not None and abs(i_c - i_b) > 0.05:
        return ("mean iou_ink differs by %s (> 0.05): V_C %s vs V_B %s"
                % (_fmt(abs(i_c - i_b)), _fmt(i_c), _fmt(i_b)))
    return None


def _pick_winner(cands: List[Arm]) -> Arm:
    """Ship V_A (or V_A2, whichever wins). Ranked on the SAME statistic the
    ship rule now uses — the mean of the per-image medians of `iou_ink` — with
    the aspect guard as the tie-break and V_A preferred on a dead tie (it is
    the artefact that ships)."""
    def key(arm: Arm) -> Tuple[float, float, int]:
        i = _mean(list(per_image_median(arm, PRIMARY_METRIC).values()))
        a = _mean(list(per_image_median(arm, GUARD_METRIC).values()))
        return (-i if i is not None else _INF,     # no iou: rank LAST
                a if a is not None else _INF,
                0 if arm.variant == "V_A" else 1)
    return sorted(cands, key=key)[0]


def _best_baseline(pool: List[Arm], primary: Dict[str, Dict[str, Any]]) -> Arm:
    """The opponent the shipping arm has to beat: the strongest non-shipping
    arm ACTUALLY RUN, by its own mean per-image-median iou (falling back to
    the best aspect_err when the renderer did not resolve). NOT `V_B` by
    name — with the upstream arms in the run, V_B is not even the point."""
    def strength(arm: Arm) -> Tuple[float, float]:
        i = _mean(list(per_image_median(arm, PRIMARY_METRIC).values()))
        if i is not None:
            return (-i, 0.0)                       # higher iou = stronger
        a = _mean(list(per_image_median(arm, GUARD_METRIC).values()))
        return (0.0, a if a is not None else _INF)  # lower aspect_err = stronger
    return sorted(pool, key=strength)[0]


def decide(arms: Dict[str, Arm], *, baseline: Any = None,
           min_margin: float = DEFAULT_MIN_MARGIN,
           p_threshold: float = 0.05) -> Decision:
    """§6.3 as measured: PAIRED (per-image median over repeats, then the
    paired delta), NOISE-AWARE (one-sided bootstrap over images + the noise
    quant reported next to every delta) and BASELINE-FLEXIBLE (the shipping arm
    is compared against the best non-shipping arm actually run, and every
    pairwise margin is reported).

    FALLBACK_REF stays a LEGITIMATE PASSING OUTCOME, not an error path: it
    says the vendor premise did not pay off (or was not shown to have) and
    the reference channel is the honest artefact to ship."""
    det: Dict[str, Any] = {}

    def verdict(name: str, reasons: List[str], passed: bool, **kw: Any) -> Decision:
        power = kw.pop("statistical_power", "")
        d = Decision(verdict=name, exit_code=VERDICT_EXIT[name], passed=passed,
                     reasons=reasons, winner=kw.pop("winner", ""),
                     tier1_pass=kw.pop("tier1_pass", False),
                     tier2_measured=kw.pop("tier2_measured", False),
                     paper_promotion=kw.pop("paper_promotion", False),
                     statistical_power=power)
        d.detail.update(det)
        d.detail.update(kw)
        return d

    # ---- the shipping arm(s) --------------------------------------------
    cands_all = [arms[v] for v in SHIPPING_VARIANTS
                 if arms.get(v) is not None and arms[v].score]
    if not cands_all:
        return verdict("INCOMPLETE_RUN",
                       ["no shipping arm (V_A/V_A2) has any measured row "
                        "(have: %s)"
                        % ", ".join(sorted(k for k, v in arms.items() if v.score))],
                       False)

    # ---- the baseline pool ----------------------------------------------
    wanted = _baseline_names(baseline)
    pool: List[Arm] = []
    not_run: List[str] = []
    for name in wanted:
        arm = arms.get(name)
        if arm is None or not arm.score:
            not_run.append(name)
        else:
            pool.append(arm)
    if not wanted:
        pool = [a for v, a in sorted(arms.items())
                if v not in SHIPPING_VARIANTS and a.score]
    det["baselines_requested"] = wanted or ["<best non-shipping arm actually run>"]
    det["baselines_run"] = [a.variant for a in pool]
    if not pool:
        return verdict("INCOMPLETE_RUN",
                       ["--baseline named %s but none of them has measured "
                        "rows; the ship rule needs a non-shipping arm to be "
                        "paired against" % ", ".join(sorted(not_run or wanted))],
                       False)

    # ---- Tier-1 (blocks) + the shipping arm's OWN log provenance ---------
    per_arm: Dict[str, List[str]] = {a.variant: tier1_failures(a)
                                      for a in cands_all}
    det["tier1"] = per_arm
    cands = [a for a in cands_all if not per_arm[a.variant]]
    if not cands:
        reasons = [x for a in cands_all for x in per_arm[a.variant]]
        reasons.append("Tier-1 failure (valid_xml / truncated / n_image_elems on "
                       "any repeat of any image, or the image_size=2048/tiles=0 "
                       "log check) -> our conversion/patch is wrong; fix N3/N1, "
                       "do not ship")
        return verdict("ABORT_CONVERTER", reasons, False, tier1_pass=False)
    winner = _pick_winner(cands)
    det["repeats"] = {"shipping": winner.n_repeats(),
                      **{a.variant: a.n_repeats() for a in pool}}
    power = SINGLE_SAMPLE_POWER if winner.n_repeats() <= 1 else (
        "paired: %d repeats per image (bootstrap over images, n pending)"
        % winner.n_repeats())

    # ---- V_C cross-check (conditional arm; still an ABORT condition) -----
    vc, vb = arms.get("V_C"), arms.get("V_B")
    if vc is not None and vc.score and vb is not None and vb.score:
        diff = _vc_differs_from_vb(vc, vb)
        det["v_c"] = {"iou_ink": _mean_of(vc, "iou_ink"),
                      "tier1_pass": not tier1_failures(vc),
                      "differs_from_vb": diff}
        if diff:
            return verdict("ABORT_CONVERTER",
                           ["V_C != V_B (%s) -> our TEXT conversion is wrong; "
                            "fix N3, do not ship" % diff],
                           False, winner=winner.variant, tier1_pass=True)

    # ---- the paired comparisons -----------------------------------------
    primary = {a.variant: paired_compare(winner, a, PRIMARY_METRIC) for a in pool}
    guard = {a.variant: paired_compare(winner, a, GUARD_METRIC) for a in pool}
    best = _best_baseline(pool, primary)
    det["baseline_best"] = best.variant
    det["paired_primary"] = primary
    det["paired_aspect_guard"] = guard
    det["margins_vs_each_baseline"] = {
        v: (None if c["mean_paired_delta"] is None else
            round(c["mean_paired_delta"], 6)) for v, c in primary.items()}
    if len(pool) > 1:
        det["note_baselines"] = (
            "the rule blocks on the BEST baseline (%s), not on V_B by name; "
            "every pairwise margin is in margins_vs_each_baseline"
            % best.variant)

    # the V_C clause of §6.3, now expressed on the paired delta
    if vc is not None and vc.variant in primary and vc.variant != best.variant:
        vc_delta = primary[vc.variant]["mean_paired_delta"]
        if vc_delta is not None and vc_delta < -0.01:
            return verdict("ABORT_CONVERTER",
                           ["paired iou_ink(%s) - paired iou_ink(V_C) = %s < "
                            "-0.01 -> our mmproj/metadata conversion is worse "
                            "than the same text model on the reference mmproj; "
                            "fix N3" % (winner.variant, _fmt(vc_delta))],
                           False, winner=winner.variant, tier1_pass=True,
                           tier2_measured=True)

    best_cmp = primary[best.variant]
    best_guard = guard[best.variant]
    if best_cmp["n_paired"] and winner.n_repeats() > 1:
        power = "paired: %d repeats x %d images (median per image, " \
                "bootstrap over images)" % (max([winner.n_repeats(),
                                                 best.n_repeats()]),
                                            best_cmp["n_paired"])
    det["statistical_power"] = power

    # ---- no paired Tier-2 metric at all -> Tier-1-only tie ---------------
    if best_cmp["mean_paired_delta"] is None:
        a_w = _mean(list(per_image_median(winner, GUARD_METRIC).values()))
        a_b = _mean(list(per_image_median(best, GUARD_METRIC).values()))
        ship_ok = a_w is not None and a_b not in (None, 0) and a_w <= 0.5 * a_b
        reasons = [
            "no image is paired (Tier-1 clean in both arms AND %s measured in "
            "both): %s -> Tier-2 unmeasured, verdict TIE_TIER1_ONLY"
            % (PRIMARY_METRIC,
               "; ".join("%s: %s" % (e["image"], e["reason"])
                         for e in best_cmp["rows_excluded"][:6]) or "no rows"),
            "ship iff median aspect_err_ink(%s)=%s <= 0.5 x %s's %s -> %s"
            % (winner.variant, _fmt(a_w), best.variant, _fmt(a_b),
               "SHIP on Tier-1 evidence" if ship_ok else "do NOT ship on Tier-1 alone"),
        ]
        return verdict("TIE_TIER1_ONLY", reasons, bool(ship_ok),
                       winner=winner.variant, tier1_pass=True,
                       tier2_measured=False, statistical_power=power)

    # ---- the aspect GUARD (blocking, paired, clean rows only) -----------
    if best_guard["mean_paired_delta"] is None:
        return verdict("ABORT_CONVERTER",
                       ["%s: aspect_err_ink cannot be paired against %s (no "
                        "image is Tier-1 clean with an aspect_err in both "
                        "arms) — the guard cannot be evaluated"
                        % (winner.variant, best.variant)],
                       False, winner=winner.variant, tier1_pass=True,
                       tier2_measured=True)
    if best_guard["mean_paired_delta"] > 0:
        return verdict("ABORT_CONVERTER",
                       ["paired median aspect_err_ink(%s) - %s = %s over %d "
                        "Tier-1-clean images: the shipping arm lays out its "
                        "content WORSE than the best baseline it is measured "
                        "against" % (winner.variant, best.variant,
                                      _fmt(best_guard["mean_paired_delta"]),
                                      best_guard["n_paired"]),
                        "excluded from the pairing: %s"
                        % "; ".join("%s[%s]: %s" % (e["image"], e["arm"], e["reason"])
                                    for e in best_guard["rows_excluded"]) or "none"],
                       False, winner=winner.variant, tier1_pass=True,
                       tier2_measured=True, statistical_power=power)

    # ---- the paired primary test ----------------------------------------
    mean_delta = best_cmp["mean_paired_delta"]
    p = best_cmp["bootstrap_p_one_sided"]
    reasons: List[str] = []
    ok_sign = mean_delta is not None and mean_delta > 0
    ok_margin = mean_delta is not None and mean_delta >= float(min_margin)
    ok_p = p is not None and p < float(p_threshold)
    reasons.append(
        "paired %s: mean delta %s (wins %d/%d images, bootstrap one-sided "
        "p=%s, 95%% CI %s) vs the best baseline %s; needs > 0, >= %s and p < %s"
        % (PRIMARY_METRIC, _fmt(mean_delta), best_cmp["wins"],
           best_cmp["n_paired"], _fmt(p), best_cmp["bootstrap_ci95"],
           best.variant, _fmt(float(min_margin)), _fmt(float(p_threshold))))
    reasons.append(
        "noise quant (within-arm repeat swing of %s): worst %s = %s, worst "
        "%s = %s — a per-image delta inside that band is not evidence"
        % (PRIMARY_METRIC, winner.variant,
           _fmt(best_cmp["noise_quant"]["shipping"]["worst_within_arm_repeat_spread"]),
           best.variant,
           _fmt(best_cmp["noise_quant"]["baseline"]["worst_within_arm_repeat_spread"])))
    if best_cmp["rows_excluded"]:
        reasons.append("excluded from the pairing: %s"
                       % "; ".join("%s[%s]: %s" % (e["image"], e["arm"], e["reason"])
                                   for e in best_cmp["rows_excluded"]))

    paper = ((mean_delta is not None and mean_delta >= 0.05)
             or (best_guard["mean_paired_delta"] is not None
                 and _mean(list(per_image_median(best, GUARD_METRIC).values()))
                 and _mean(list(per_image_median(winner, GUARD_METRIC).values()))
                 and _mean(list(per_image_median(best, GUARD_METRIC).values()))
                 >= 3.0 * _mean(list(per_image_median(winner, GUARD_METRIC).values()))))

    if ok_sign and ok_p and ok_margin:
        if winner.n_repeats() <= 1:
            reasons.append(
                "NOT SHIPPED ON ONE SAMPLE PER IMAGE: %s. The margin cleared "
                "the bar, but a single trace per image cannot separate a "
                "conversion win from the measured 0.006-0.46 repeat swing. "
                "Re-run with --repeats >= 2 (default %d)."
                % (SINGLE_SAMPLE_POWER, DEFAULT_REPEATS))
            return verdict("FALLBACK_REF", reasons, True,
                           winner=winner.variant, tier1_pass=True,
                           tier2_measured=True, paper_promotion=bool(paper),
                           statistical_power=power)
        reasons.append("all Tier-1 conditions hold for %s on every repeat; the "
                       "paired bootstrap clears the margin against the best "
                       "baseline actually run (%s)" % (winner.variant, best.variant))
        return verdict("SHIP_LOCAL", reasons, True,
                       winner=winner.variant, tier1_pass=True,
                       tier2_measured=True, paper_promotion=bool(paper),
                       statistical_power=power)
    reasons.append(
        "Tier-1 passed and the aspect guard held, but the paired %s test did "
        "not: %s. FALLBACK_REF IS A LEGITIMATE PASSING OUTCOME (plan §6.3/"
        "§7 step 11): delete N1 from the build, pin the `ref` channel in "
        "N5/N6, document why."
        % (PRIMARY_METRIC,
           "the shipping arm is not better" if not ok_sign else
           ("the margin is below --min-margin %s" % _fmt(float(min_margin))
            if not ok_margin else
            "the bootstrap over %d images does not clear p < %s (p=%s): more "
            "IMAGES, not more repeats" % (best_cmp["n_paired"],
                                           _fmt(float(p_threshold)), _fmt(p)))))
    return verdict("FALLBACK_REF", reasons, True,
                   winner=winner.variant, tier1_pass=True, tier2_measured=True,
                   paper_promotion=bool(paper), statistical_power=power)
# ------------------------------------------------------------- drafter ----

#: plan §6.2 setting name (--drafter) -> the --spec-type value the pinned
#: llama.cpp sha actually accepts.  The literal `ngram-map` does NOT exist at
#: 46eb1742d+b12604 — the server refuses startup with
#: "unknown speculative type: ngram-map" (verified against the built binary);
#: ngram-map-k is the self-speculative ngram-map implementation (no draft
#: model required), so the probe measures THAT and records the mapping.
_DRAFTER_SPEC_TYPES: Dict[str, str] = {
    "none": "none",
    "ngram-map": "ngram-map-k",
}

#: the ONE server-log line with the accept-rate (tools/server/server-context.cpp
#: print_usage, SLT_INF, visible at -lv 4 which start_svg_server.sh already
#: passes):
#:   "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f"
#: printed once per finished task; it is absent when no draft token was ever
#: generated (n_draft_total == 0), which is itself the honest "not measurable"
#: signal.
_DRAFT_ACCEPT_RE = re.compile(
    r"draft acceptance\s*=\s*([0-9.]+)\s*\(\s*(\d+) accepted\s*/\s*"
    r"(\d+) generated\)(?:.*?mean len\s*=\s*([0-9.]+))?")

#: per-setting probe servers run sequentially on ports above the V_A..V_C range
_DRAFTER_PORT_BASE = 8810


def _drafter_probe_arm(setting: str, files: Dict[str, str], temp: float,
                       port: int) -> Arm:
    """V_A's arm rebuilt for one drafter setting: same binary/model/mmproj,
    its OWN bench workspace so the probe's log/SVG artefacts never collide
    with the published gate ones."""
    arm = make_arm("V_A", files, temp)
    root = os.path.join(bench_root(), "drafter", setting)
    arm.workspace = os.path.join(root, "ws")
    arm.out_dir = os.path.join(root, "svg")
    arm.log_path = os.path.join(arm.workspace, "logs", "svg_server.log")
    arm.port = port
    os.makedirs(arm.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(arm.log_path), exist_ok=True)
    return arm


def drafter_probe(spec: str, gate: "Gate") -> Dict[str, Any]:
    """`--drafter` (plan §6.2 + decision 15): INFORMATION ONLY, never a gate.

    start_svg_server.sh keeps the ONE literal argv list N10 demands but reads
    `--spec-type` from SVG_SPEC_TYPE (default `none` == the historical list),
    so this probe re-runs V_A's settings for ONE corpus image per requested
    drafter through that same list.  Accept-rate comes from the server's own
    `draft acceptance = ...` print_usage line (server-context.cpp, SLT_INF);
    net tok/s from the same `eval time` line parse_timings() uses.  Nothing
    here gates the verdict, and nothing is guessed: a setting the engine
    cannot run, or one that produces no draft tokens on this content, is
    stored as the honest outcome with the log lines as evidence.
    """
    names = [x.strip() for x in (spec or "").split(",") if x.strip()]
    out: Dict[str, Any] = {"requested": names, "gates_the_run": False,
                           "arms": {}}
    va = gate.arms.get("V_A")
    base = _mean_of(va, "decode_tps") if (va is not None and va.score) else None
    args = gate.args
    image = gate.images[0] if gate.images else None
    for idx, name in enumerate(names):
        flag = _DRAFTER_SPEC_TYPES.get(name, name)
        entry: Dict[str, Any] = {
            "status": "not measured",
            "spec_type_requested": name,
            "spec_type_used": flag,
            "image": image.name if image else None,
            "accept_rate": None,
            "accepted_tokens": None,
            "draft_tokens": None,
            "mean_accept_len": None,
            "net_tok_s": None,
            "baseline_tok_s": base,
            "note": "",
        }
        if name != flag:
            entry["note"] = (
                "'--drafter %s' (plan name) measured as --spec-type %s: the "
                "literal name does not exist at the pinned llama.cpp sha; "
                "%s is the self-speculative ngram-map implementation"
                % (name, flag, flag))
        if image is None:
            entry["reason"] = "no corpus image available to trace"
            out["arms"][name] = entry
            continue
        arm = _drafter_probe_arm(name, gate.files, float(args.temp),
                                  _DRAFTER_PORT_BASE + idx)
        saved_env = {k: os.environ.get(k)
                     for k in _ARM_ENV_KEYS + ("SVG_SPEC_TYPE",)}
        cursor = LogCursor(arm.log_path)
        try:
            _apply_arm_env(arm)
            os.environ["SVG_SPEC_TYPE"] = flag
            _log("drafter[%s]: starting %s on :%d (--spec-type %s)"
                % (name, display(arm.binary), arm.port, flag))
            start_arm_server(arm, args.wait_ready)
            spec_startup = [ln.strip() for ln in cursor.take().splitlines()
                            if "spec" in ln.lower()]
            if spec_startup:
                entry["server_spec_log"] = [_scrub(ln)[:200]
                                             for ln in spec_startup[-4:]]
            cursor.reset()
            gen = generate_one(arm, image, int(args.max_tokens), arm.temp,
                               args.image_deadline, args.mode, args.seed)
            text = cursor.take()
            timings = parse_timings(text)
            if timings["decode_s"] > 0 and timings["decode_tokens"]:
                entry["net_tok_s"] = round(
                    timings["decode_tokens"] / timings["decode_s"], 2)
            rows = _DRAFT_ACCEPT_RE.findall(text)
            if rows:
                accepted = sum(int(r[1]) for r in rows)
                generated = sum(int(r[2]) for r in rows)
                entry["accepted_tokens"] = accepted
                entry["draft_tokens"] = generated
                if generated > 0:
                    entry["accept_rate"] = round(float(accepted) / generated, 4)
                    if all(r[3] for r in rows):
                        entry["mean_accept_len"] = round(
                            sum(float(r[3]) * int(r[2]) for r in rows)
                            / generated, 2)
                entry["status"] = "measured"
            elif flag == "none":
                entry["status"] = "measured"
                extra = ("no 'draft acceptance' log line is expected: "
                         "--spec-type none generates no draft tokens")
                entry["note"] = (entry["note"] + " " + extra if entry["note"]
                                 else extra)
            else:
                entry["status"] = "not measurable"
                entry["reason"] = (
                    "server logged no 'draft acceptance' line for this trace "
                    "(n_draft_tokens == 0: the drafter found no usable "
                    "n-gram continuation while tracing %s.svg); net tok/s "
                    "is still measured" % image.name)
            if entry["net_tok_s"] is None and entry["status"] == "measured":
                entry["status"] = "partial"
                entry["reason"] = "accept-rate parsed but no eval-time line"
            if gen.warnings:
                entry["warnings"] = list(gen.warnings)
            _log("drafter[%s]: accept_rate=%s (%s/%s draft), net %s tok/s"
                % (name, entry["accept_rate"], entry["accepted_tokens"],
                   entry["draft_tokens"], entry["net_tok_s"]))
        except (svg_helper.HelperError, OSError) as exc:
            entry["reason"] = str(exc)
            evidence = [ln.strip() for ln in cursor.take().splitlines()
                        if "spec" in ln.lower() or "ERROR" in ln]
            if evidence:
                entry["log_evidence"] = [_scrub(ln)[:200] for ln in evidence[-6:]]
            _log("drafter[%s]: NOT MEASURED — %s" % (name, exc))
        finally:
            stop_arm_server(arm)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        out["arms"][name] = entry
    return out


# --------------------------------------------------------------- the gate --

class Gate:
    """Owns the output dict; one save() feeds BOTH the JSON and the Markdown,
    so the published numbers cannot diverge (N18 acceptance)."""

    def __init__(self, args: argparse.Namespace, files: Dict[str, str],
                 images: List[CorpusImage], renderer: str,
                 variants: List[str]) -> None:
        self.args = args
        self.files = files
        self.images = images
        self.renderer = renderer
        self.variants = variants
        self.sha_cache: Dict[str, str] = {}
        self.manifest = load_manifest()
        self.arms: Dict[str, Arm] = {}
        self.decision: Optional[Decision] = None
        self.drafter: Dict[str, Any] = {"requested": [], "status": "not requested"}
        self.notes: List[str] = []
        self.started = time.time()

    # -- resume -----------------------------------------------------------
    def load_resume(self) -> None:
        path = self.args.out
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as exc:
            self.notes.append("--resume: could not parse existing %s (%s); "
                              "starting fresh" % (display(path), exc))
            return
        for rec in doc.get("arms") or []:
            arm = Arm.from_record(rec)
            if arm.variant not in VARIANTS or not arm.score:
                continue
            keep = {n: r for n, r in arm.score.items()
                    if any(c.name == row_parts(n)[0] for c in self.images)}
            arm.score = keep
            # re-point at the paths THIS host resolves (the JSON stores them in
            # ${VAR} notation, so a resumed arm is rebuilt from VARIANTS)
            fresh = make_arm(arm.variant, self.files, arm.temp or self.args.temp)
            arm.binary, arm.model, arm.mmproj = fresh.binary, fresh.model, fresh.mmproj
            arm.expect_2048 = fresh.expect_2048
            if not arm.binary_sha256 and os.path.isfile(arm.binary):
                arm.binary_sha256 = _sha256_file(arm.binary, self.sha_cache)
            arm.workspace, arm.out_dir, arm.log_path = (fresh.workspace,
                                                         fresh.out_dir, fresh.log_path)
            arm.port = fresh.port
            self.arms[arm.variant] = arm
        self.notes.append("--resume: kept %s from %s"
                          % (", ".join(sorted("%s(%d rows / %d images)"
                                              % (v, len(a.score), len(a.images()))
                                              for v, a in self.arms.items())) or "nothing",
                             display(path)))

    # -- records ----------------------------------------------------------
    def repeats(self) -> int:
        """--repeats (1 when the flag is absent, e.g. in a resumed run)."""
        return max(1, int(getattr(self.args, "repeats", 1) or 1))

    def means(self) -> Dict[str, Any]:
        return {v: self.arms[v].means() for v in sorted(self.arms)}

    def reproduce_command(self) -> str:
        a = self.args
        # NOTE: deliberately "python3 scripts/...", never sys.executable — the
        # interpreter path is a host path and must not reach a published file.
        return ("WORKSPACE_DIR=<workspace> MODCHIP_SVG_DIST=<dist> "
                "python3 scripts/bench_unlimited_svg.py --variants %s "
                "--corpus %s --max-tokens %d --image-deadline %g --mode %s "
                "--temp %g --repeats %d --min-margin %g%s%s"
                % (",".join(self.variants), display(a.corpus), a.max_tokens,
                   a.image_deadline, a.mode, a.temp, self.repeats(),
                   float(getattr(a, "min_margin", DEFAULT_MIN_MARGIN)),
                   " --baseline %s" % a.baseline if getattr(a, "baseline", "") else "",
                   " --resample %s" % a.resample if getattr(a, "resample", "") else ""))

    def record(self) -> Dict[str, Any]:
        shipping = self.arms.get("V_A") or self.arms.get("V_A2")
        prov = {
            "log_regex": LOG_REGEXES,
            "image_size": shipping.image if shipping else None,
            "tiles": shipping.tiles if shipping else None,
            "image_tokens": svg_helper.IMAGE_TOKENS,
            "image_tokens_note": "MEASURED 1057 (32*32 patches + 32 image_newline "
                                 "+ 1 view_seperator), not the plan's 1024 "
                                 "(F7 counts patches only)",
        }
        conv = self.manifest.get("converter") or {}
        if conv:
            prov["converter"] = {k: conv.get(k) for k in
                                 ("script", "engine_patch", "engine_commit", "repo_rev")
                                 if conv.get(k)}
            prov["checkpoint_rev"] = (self.manifest.get("source") or {}).get("rev")
        model_path = "Unlimited-SVG-Q8_0.gguf"
        if shipping and shipping.model:
            model_path = os.path.basename(shipping.model)
        doc: Dict[str, Any] = {
            "schema": SCHEMA,
            "model_label": MODEL_LABEL,
            "model_path": model_path,      # BASENAME ONLY (OPSEC, N19)
            "generated_by": GENERATED_BY,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "renderer": self.renderer,
            "verdict": self.decision.verdict if self.decision else "INCOMPLETE_RUN",
            "provenance": prov,
            "corpus": {
                "dir": display(self.args.corpus),
                "images": corpus_manifest(self.images),
            },
            "settings": {
                "max_tokens": self.args.max_tokens,
                "image_deadline_s": self.args.image_deadline,
                "mode": self.args.mode,
                "temp": self.args.temp,
                "repeats": self.repeats(),
                "repeats_note": "one FRESH server session per (arm, repeat): a "
                                "second request inside a live session is a "
                                "prefix-cache hit and measures nothing",
                "baseline": getattr(self.args, "baseline", "") or
                            "<best non-shipping arm actually run>",
                "min_margin": float(getattr(self.args, "min_margin",
                                             DEFAULT_MIN_MARGIN)),
                "ctx_size": svg_helper.ctx_size(),
                "image_tokens": svg_helper.IMAGE_TOKENS,
                "prep_resample": os.environ.get("MODCHIP_SVG_PREP_RESAMPLE",
                                                svg_helper.PREP_RESAMPLE_DEFAULT),
                "timeout_note": "wall-clock per image is capped by "
                                "--image-deadline; a truncated document says so "
                                "in truncated_by",
            },
            "variants_requested": list(self.variants),
            "notes": list(self.notes),
            "arms": [self.arms[v].to_record() for v in sorted(self.arms)],
            "means": self.means(),
            "drafter": self.drafter,
            "reproduce": self.reproduce_command(),
            "decision": self.decision.to_record() if self.decision else {
                "rule": SHIP_RULE, "passed": False, "verdict": "INCOMPLETE_RUN",
                "reasons": ["run not finished"],
            },
        }
        return doc

    def save(self) -> None:
        doc = self.record()
        _write_json(doc, self.args.out)
        if self.args.md:
            _write_text(render_markdown(doc), self.args.md)


def _write_json(doc: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def _write_text(text: str, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


# ------------------------------------------------------------- markdown ---

def _md_table(header: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def render_markdown(doc: Dict[str, Any]) -> str:
    """N18: generated from the SAME dict as the JSON (key-for-key)."""
    dec = doc.get("decision") or {}
    lines: List[str] = []
    add = lines.append
    add("# Unlimited-SVG pre-processing quality gate (N13/N18/N19)")
    add("")
    add("- **Verdict:** `%s` (exit `%s`, passed `%s`) — winner `%s`"
        % (dec.get("verdict"), VERDICT_EXIT.get(str(dec.get("verdict")), ""),
           dec.get("passed"), dec.get("winner") or "—"))
    add("- **Generated by:** `%s` at %s" % (doc.get("generated_by"), doc.get("generated_at")))
    add("- **Renderer (Tier-2):** `%s`" % doc.get("renderer"))
    add("- **model_label / model_path:** `%s` / `%s`"
        % (doc.get("model_label"), doc.get("model_path")))
    add("")
    add("## 1. Arms")
    add("")
    rows = []
    for a in doc.get("arms") or []:
        rows.append([
            "**%s**" % a.get("variant"),
            "`%s`" % os.path.basename(str(a.get("binary", ""))),
            "`%s`" % str(a.get("binary_sha256", ""))[:12],
            "`%s`" % os.path.basename(str(a.get("model", ""))),
            "`%s`" % str(a.get("model_sha256", ""))[:12],
            "`%s`" % os.path.basename(str(a.get("mmproj", ""))),
            "`%s`" % str(a.get("mmproj_sha256", ""))[:12],
            a.get("template"),
            a.get("port"),
            "complete" if a.get("complete") else "partial",
        ])
    add(_md_table(["Arm", "binary", "binary sha", "model", "model sha", "mmproj",
                   "mmproj sha", "template", "port", "state"], rows))
    for a in doc.get("arms") or []:
        add("- **%s** — %s" % (a.get("variant"), a.get("purpose")))
        add("  - chat_template in the GGUF: `%s`"
            % str(a.get("chat_template") or "unreadable")[:120].replace("|", "\\|"))
        if a.get("template_provenance"):
            add("  - template provenance: %s"
                % str(a.get("template_provenance")).replace("|", "\\|"))
        if a.get("rendered_prompt"):
            add("  - rendered prompt that reached the model (from /slots): "
                "`%r`" % str(a.get("rendered_prompt"))[:300])
        add("  - manifest check: %s" % a.get("manifest_check"))
        if a.get("error"):
            add("  - error: %s" % a.get("error"))
        if a.get("skipped"):
            add("  - skipped: %s" % a.get("skipped"))
    add("")
    add("## 2. Runtime provenance (§6.5, parsed from each arm's server log)")
    add("")
    prov = doc.get("provenance") or {}
    add("- image_size regex: `%s`" % (prov.get("log_regex") or {}).get("image_size"))
    add("- tiles regex: `%s` — %s"
        % ((prov.get("log_regex") or {}).get("tiles"),
           (prov.get("log_regex") or {}).get("tiles_note")))
    add("- image_tokens: `%s` (%s)" % (prov.get("image_tokens"),
                                       prov.get("image_tokens_note")))
    add("")
    rows = []
    for a in doc.get("arms") or []:
        p = a.get("provenance") or {}
        rows.append([a.get("variant"), "`%s`" % a.get("image_size"),
                     "`%s`" % a.get("tiles"),
                     " ; ".join(p.get("log_lines") or [])[:120] or "—",
                     a.get("load_s")])
    add(_md_table(["Arm", "image_size (log)", "tiles (log)",
                   "log line", "server load s"], rows))
    add("")
    add("## 3. Tier-1 metrics (the only blockers, §5)")
    add("")
    for a in doc.get("arms") or []:
        if not (a.get("images") or []):
            add("### %s\n\n*no images measured%s*\n"
                % (a.get("variant"),
                   " (%s)" % a.get("skipped") if a.get("skipped") else ""))
            continue
        add("### %s" % a.get("variant"))
        add("")
        rows = []
        for im in a.get("images") or []:
            rows.append([im.get("name"), im.get("repeat"), im.get("temp"),
                         "yes" if im.get("valid_xml") else "**no**",
                         "**yes** (%s)" % im.get("truncated_by") if im.get("truncated") else "no",
                         im.get("n_image_elems"),
                         _fmt(im.get("aspect_err_ink")),
                         im.get("n_paths"),
                         im.get("gen_tokens"),
                         "%.1f" % float(im.get("wall_s") or 0.0),
                         "**missing**" if im.get("timings_missing")
                         else im.get("prompt_eval_s"),
                         im.get("decode_tps")])
        add(_md_table(["image", "r", "temp", "valid_xml", "truncated",
                       "n_image_elems", "aspect_err_ink", "paths", "tokens",
                       "wall s", "prompt s", "decode t/s"], rows))
        err = [im for im in a.get("images") or [] if im.get("error")]
        for im in err:
            add("- `%s` ERROR: %s" % (im.get("name"), im.get("error")))
        add("")
    add("## 4. Tier-2 metrics (reported, never a blocker on their own)")
    add("")
    if str(doc.get("renderer")) == "none" or not any(
            (doc.get("means") or {}).get(v, {}).get("iou_ink") is not None
            for v in (doc.get("means") or {})):
        add("**renderer=none — fidelity: unmeasured.** `iou_ink` / `mae_luma` "
            "are `null` for every arm, so §6.3's `TIE_TIER1_ONLY` tie-break "
            "applies (ship on Tier-1 evidence only, aspect_err_ink <= 0.5 x "
            "V_B).")
    else:
        rows = []
        for a in doc.get("arms") or []:
            m = (doc.get("means") or {}).get(a.get("variant"), {})
            rend = next((im.get("renderer") for im in (a.get("images") or [])
                         if im.get("renderer")), "none")
            rows.append([a.get("variant"), rend,
                         _fmt(m.get("iou_ink")), _fmt(m.get("mae_luma")),
                         _fmt(m.get("aspect_err_ink"))])
        add(_md_table(["Arm", "renderer", "mean iou_ink", "mean mae_luma",
                       "mean aspect_err_ink"], rows))
        for a in doc.get("arms") or []:
            if not (a.get("images") or []):
                continue
            rows = []
            for im in a.get("images") or []:
                rows.append([im.get("name"), im.get("renderer"),
                             _fmt(im.get("iou_ink")), _fmt(im.get("mae_luma"))])
            if rows:
                add("")
                add("#### %s — per image" % a.get("variant"))
                add("")
                add(_md_table(["image", "renderer", "iou_ink", "mae_luma"], rows))
    add("")
    add("## 5. Means")
    add("")
    rows = []
    for v, m in sorted((doc.get("means") or {}).items()):
        rows.append([v, m.get("n_images"), m.get("valid_xml"), m.get("truncated"),
                     m.get("n_image_elems"), _fmt(m.get("aspect_err_ink")),
                     _fmt(m.get("iou_ink")), _fmt(m.get("mae_luma")),
                     m.get("gen_tokens_total"), _fmt(m.get("gen_tokens_mean")),
                     _fmt(m.get("wall_s_mean"), 1), _fmt(m.get("decode_tps_mean"), 1)])
    add(_md_table(["Arm", "imgs", "valid", "trunc", "img_elems", "aspect_err",
                   "iou", "mae", "tokens", "tok/img", "s/img", "t/s"], rows))
    add("")
    add("## 6. Decision rule (§6.3, implemented by `decide()`)")
    add("")
    add("> %s" % str(dec.get("rule", SHIP_RULE)).replace("\n", " "))
    add("")
    add("- statistical power: **%s**" % (dec.get("statistical_power") or "n/a"))
    for r in dec.get("reasons") or []:
        add("- %s" % r)
    add("")
    detail = dec.get("detail") or {}
    paired = detail.get("paired_primary") or {}
    if paired:
        add("### 6.1 Paired %s (per-image median over repeats, Tier-1-clean "
            "images only)" % PRIMARY_METRIC)
        add("")
        rows = []
        for name, cmp_ in sorted(paired.items()):
            rows.append([cmp_.get("baseline"), cmp_.get("n_paired"),
                         _fmt(cmp_.get("mean_paired_delta")),
                         "%s/%s" % (cmp_.get("wins"), cmp_.get("n_paired")),
                         _fmt(cmp_.get("bootstrap_p_one_sided")),
                         cmp_.get("bootstrap_ci95"),
                         _fmt(cmp_.get("noise_worst_of_pair"))])
        add(_md_table(["vs baseline", "images paired", "mean paired delta",
                       "wins", "bootstrap p (1-sided)", "95% CI",
                       "worst repeat swing"], rows))
        add("")
        add("- baseline the rule blocked on: `%s` (the best non-shipping arm "
            "actually run); margins vs each: %s"
            % (detail.get("baseline_best"),
               ", ".join("%s %s" % (k, _fmt(v)) for k, v in
                         sorted((detail.get("margins_vs_each_baseline") or {}).items()))))
        for name, cmp_ in sorted(paired.items()):
            if not cmp_.get("images_paired"):
                continue
            add("  - `%s`: %s" % (name, ", ".join(
                "%s %s" % (img, _fmt(d)) for img, d in
                sorted((cmp_.get("per_image_median_delta") or {}).items()))))
        excluded = [e for c in paired.values() for e in (c.get("rows_excluded") or [])]
        if excluded:
            add("  - excluded from the pairing: %s"
                % "; ".join("%s[%s]: %s" % (e.get("image"), e.get("arm"),
                                            e.get("reason")) for e in excluded))
    guard = detail.get("paired_aspect_guard") or {}
    if guard:
        add("### 6.2 %s guard (blocking, paired, clean rows only)" % GUARD_METRIC)
        add("")
        rows = [[c.get("baseline"), c.get("n_paired"), _fmt(c.get("mean_paired_delta")),
                 "worse (blocks)" if (c.get("mean_paired_delta") or 0) > 0 else "ok"]
                for _n, c in sorted(guard.items())]
        add(_md_table(["vs baseline", "images paired", "mean paired delta",
                       "guard"], rows))
        add("")
    add("- paper promotion (M9): `%s`" % dec.get("paper_promotion"))
    if dec.get("detail"):
        add("- detail: `%s`" % json.dumps(dec.get("detail"), sort_keys=True))
    add("")
    add("## 7. Drafter (information only, decision 15)")
    add("")
    add("```json")
    add(json.dumps(doc.get("drafter") or {}, indent=2, sort_keys=True))
    add("```")
    add("")
    add("## 8. Reproduce")
    add("")
    add("```bash")
    add(doc.get("reproduce") or "")
    add("```")
    add("")
    add("Corpus: `%s` (`python3 scripts/svg_corpus.py <dir>` regenerates it; "
        "never committed)." % (doc.get("corpus") or {}).get("dir", ""))
    add("")
    add("## 9. Corpus")
    add("")
    rows = []
    for im in ((doc.get("corpus") or {}).get("images") or []):
        rows.append([im.get("name"), str(im.get("sha256"))[:12], im.get("ink_bbox"),
                     _fmt(im.get("aspect"), 3)])
    add(_md_table(["image", "sha256", "ink_bbox", "aspect"], rows))
    add("")
    if doc.get("notes"):
        add("## Notes")
        add("")
        for n in doc["notes"]:
            add("- %s" % n)
        add("")
    return "\n".join(lines)


# ------------------------------------------------------------------- CLI ---

def parse_variants(spec: str) -> List[str]:
    out: List[str] = []
    for tok in (spec or "").split(","):
        tok = tok.strip().upper()
        if not tok:
            continue
        if tok not in VARIANTS:
            raise SystemExit("[!] unknown variant %r (have: %s)"
                             % (tok, ",".join(VARIANTS)))
        if tok not in out:
            out.append(tok)
    if not out:
        out = ["V_A", "V_A2", "V_B"]
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="bench_unlimited_svg.py",
        description="Unlimited-SVG pre-processing bake-off / quality gate "
                    "(plan N13). Writes the N19 JSON and the N18 Markdown from "
                    "one generator.")
    ap.add_argument("--variants", default="V_A,V_A2,V_B",
                    help="comma list of V_A,V_A2,V_B,V_C (V_C is CONDITIONAL: "
                         "it only runs if the verdict without it would be "
                         "FALLBACK_REF or ABORT_CONVERTER)")
    ap.add_argument("--corpus", default="",
                    help="corpus dir (default: ${MODCHIP_SVG_DIST}/bench/corpus; "
                         "generated with scripts/svg_corpus.py when empty, used "
                         "as-is when it already holds *.png/*.jpg)")
    ap.add_argument("--corpus-size", type=int, default=512)
    ap.add_argument("--rebuild-corpus", action="store_true",
                    help="regenerate the synthetic corpus even if the "
                         "corpus dir is non-empty")
    ap.add_argument("--images", default="",
                    help="comma list of image stems to run (default: all)")
    ap.add_argument("--out", default=None,
                    help="gate JSON (default: ${REPO_ROOT}/benchmarks/results/"
                         "unlimited_svg_preproc_gate_v1.json)")
    ap.add_argument("--md", default=None,
                    help="gate Markdown (default: ${REPO_ROOT}/benchmarks/"
                         "QUALITY_GATE_UNLIMITED_SVG.md; pass 'none' to skip)")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                    help="vendor F5 generation budget (clamped by svg_helper "
                         "to ctx - %d - 64)" % svg_helper.IMAGE_TOKENS)
    ap.add_argument("--image-deadline", type=float, default=DEFAULT_IMAGE_DEADLINE_S,
                    help="wall-clock cap per image (measured ~25 t/s at 4 "
                         "threads: 30000 tokens is a ~1250 s stall)")
    ap.add_argument("--wait-ready", type=float, default=DEFAULT_WAIT_READY_S,
                    help="max seconds to wait for an arm's server to load")
    ap.add_argument("--mode", default="icon", choices=sorted(svg_helper.MODES))
    ap.add_argument("--temp", type=float, default=None,
                    help="override the mode temperature (arm.temp)")
    ap.add_argument("--renderer", default="auto",
                    help="auto | none | cairosvg | rsvg-convert | svglib")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                    help="trace every corpus image N times, ONE FRESH SERVER "
                         "SESSION PER REPEAT (a second request inside a live "
                         "session is a prefix-cache hit: measured prompt eval "
                         "21.0 s -> 0.02 s). The §6.3 rule takes the per-image "
                         "MEDIAN over the repeats and compares PAIRED. At 1 "
                         "the verdict says %r instead of pretending to decide."
                         % SINGLE_SAMPLE_POWER)
    ap.add_argument("--baseline", default="",
                    help="comma list of arms the shipping arm is measured "
                         "against (e.g. V_B,V_U,V_UM). Default: every "
                         "NON-SHIPPING arm actually run; the rule then blocks "
                         "on the BEST of them, not on the literal V_B. Every "
                         "pairwise margin is reported either way.")
    ap.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN,
                    help="minimum mean PAIRED %s advantage the shipping arm "
                         "needs on the Tier-1-clean images (default %s)"
                         % (PRIMARY_METRIC, DEFAULT_MIN_MARGIN))
    ap.add_argument("--resample", default="",
                    help="prepare-step resample policy for THIS run: it sets "
                         "MODCHIP_SVG_PREP_RESAMPLE, which is what "
                         "svg_helper._prepare_raster() reads (empty = leave the "
                         "environment/helper default alone). The knob exists to "
                         "A/B auto vs bicubic on pixel art without editing code.")
    ap.add_argument("--rescore", default="",
                    help="comma list of stored run JSONs to re-score through "
                         "decide() WITHOUT starting a server (rows come from "
                         "arms[].images or a flat per_generation[] list); "
                         "combine with --rescore-svg to re-measure the stored "
                         "SVGs from disk instead of trusting the stored rows")
    ap.add_argument("--rescore-svg", default="",
                    help="root of stored SVGs for --rescore: <root>/[r<N>|h2h_r<N>]/"
                         "<VARIANT>/svg/<image>.svg")
    ap.add_argument("--drafter", default="",
                    help="e.g. none,ngram-map — V_A settings, INFORMATION ONLY "
                         "(decision 15); traces one corpus image per setting "
                         "through SVG_SPEC_TYPE and reports the server's own "
                         "accept-rate + net tok/s")
    ap.add_argument("--resume", action="store_true",
                    help="keep completed variants/images from --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve arms + corpus and print the plan; start no server")
    return ap


def record_fairness(gate: "Gate") -> None:
    """FAIRNESS ASSERTION: every arm must have sent the SAME prepared raster
    per corpus image.  Each per-image record already carries the sha256 of
    the raster that arm prepared (prepared_raster_sha re-runs the exact
    svg_helper._prepare_raster the generation paths use — no per-arm resize
    exists anywhere in the harness); here we turn those digests into an
    explicit cross-arm equality statement in the run notes, per image, and
    shout if they ever differ."""
    have = {v: a for v, a in gate.arms.items()
            if a.score and any(r.prepared_sha256 for r in a.score.values())}
    if len(have) < 2:
        return
    names = set.intersection(*[set(a.images()) for a in have.values()])
    all_ok = True
    for name in sorted(names):
        # one digest per (arm, image): every repeat of one image prepares the
        # same bytes, so a per-arm SET of digests is the honest check
        per_arm = {v: sorted({r.prepared_sha256 for r in have[v].rows_for(name)
                              if r.prepared_sha256}) for v in sorted(have)}
        uniq = sorted({d for lst in per_arm.values() for d in lst})
        shown = {v: (",".join(d[:12] for d in lst) or "n/a")
                 for v, lst in per_arm.items()}
        if len(uniq) > 1:
            all_ok = False
            gate.notes.append("FAIRNESS VIOLATION [%s]: prepared 2048-px raster "
                              "differs across arms: %s" % (name, shown))
            _log("[!] fairness: %s differs: %s" % (name, shown))
        elif uniq:
            gate.notes.append("fairness [%s]: prepared raster sha256 %s is the "
                              "same for %s" % (name, uniq[0],
                                               ", ".join(sorted(per_arm))))
            _log("fairness [%s]: %s == across %s"
                 % (name, uniq[0][:16] + "...", ", ".join(sorted(per_arm))))
    if all_ok:
        gate.notes.append("fairness: ALL arms sent byte-identical prepared "
                         "rasters for every shared corpus image (V_A vs V_U "
                         "explicitly checked)")


def arms_from_rows(rows: List[Dict[str, Any]],
                   provenance: Optional[Dict[str, Any]] = None) -> Dict[str, Arm]:
    """Rebuild `{variant: Arm}` from STORED row records — no server, no
    generation. Used by `--rescore`, which exists so a rule change can be
    audited against data already on disk (the honest way to A/B a verdict).

    `provenance` is the run JSON's per-arm provenance block (image_size /
    tiles / log_lines): the §6.5 log check is the arm's OWN evidence, so a
    re-score keeps asserting it from the recorded log lines rather than
    trusting the arm's name."""
    arms: Dict[str, Arm] = {}
    for rec in rows:
        variant = str(rec.get("arm") or rec.get("variant") or "")
        if not variant:
            continue
        arm = arms.get(variant)
        if arm is None:
            arm = Arm()
            arm.variant = variant
            spec = VARIANTS.get(variant) or {}
            arm.shipping = bool(spec.get("shipping", variant in SHIPPING_VARIANTS))
            arm.expect_2048 = bool(spec.get("expect_2048",
                                            variant in SHIPPING_VARIANTS))
            arms[variant] = arm
        prov = (provenance or {}).get(variant) or {}
        if prov.get("image_size") is not None and arm.image is None:
            arm.image = prov.get("image_size")
            arm.tiles = prov.get("tiles")
            arm.provenance_lines = list(prov.get("log_lines") or [])
            arm.manifest_check = str(prov.get("manifest_check") or "stored")
        ir = ImageRun.from_record(rec)
        if not ir.repeat:
            ir.repeat = int(rec.get("repeat") or 1)
        if "timings_missing" not in rec:
            # a pre-fix row: the log-cursor race wrote 0.0 for a timing that
            # was never read. Recover the flag instead of trusting the zero.
            ir.timings_missing = (float(rec.get("prompt_eval_s") or 0.0) == 0.0
                                  and int(rec.get("prompt_tokens") or 0) == 0)
        arm.score[row_key(ir.name, ir.repeat)] = ir
        arm.complete = True
    for arm in arms.values():
        if arm.image is None and arm.expect_2048:
            # no recorded provenance to re-score against: the §6.5 check then
            # has nothing to assert, which tier1_failures() reports.
            pass
    return arms


def _stored_svg_path(root: str, variant: str, name: str, repeat: int) -> str:
    """Where a stored SVG lives for a given (variant, repeat). Covers the
    published layout (`<bench>/<V>/svg`), the `--repeats` layout
    (`<bench>/r<N>/<V>/svg`) and the head-to-head dirs (`<bench>/h2h_r<N>/<V>/svg`)."""
    roots = [os.path.join(root, "r%d" % repeat, variant, "svg"),
             os.path.join(root, "h2h_r%d" % repeat, variant, "svg"),
             os.path.join(root, variant, "svg") if repeat <= 1 else "",
             root]
    for d in roots:
        if not d:
            continue
        for cand in (os.path.join(d, "%s.svg" % name),
                     os.path.join(d, "%s_r%d.svg" % (name, repeat))):
            if os.path.isfile(cand):
                return cand
    return ""


def rescore_metrics(arms: Dict[str, Arm], images: List[CorpusImage],
                    svg_root: str, log: Callable[[str], None] = _log,
                    renderer: str = "auto") -> Dict[str, Any]:
    """Re-measure the STORED SVGs (Tier-1 + Tier-2) so a verdict is computed
    from the artefacts, not from somebody's transcription of them."""
    src = {c.name: c.path for c in images}
    done, missing, no_source = 0, 0, 0
    for arm in arms.values():
        for row in arm.all_rows():
            path = _stored_svg_path(svg_root, arm.variant, row.name, row.repeat)
            if not path:
                missing += 1
                continue
            if row.name not in src:
                no_source += 1
                continue
            sc = svg_fidelity.score(src[row.name], path, renderer=renderer,
                                    gen_tokens=row.gen_tokens, wall_s=row.wall_s)
            row.valid_xml = bool(sc.valid_xml)
            row.has_close_tag = bool(sc.has_close)
            row.n_image_elems = int(sc.n_image_elems)
            row.n_paths = int(sc.n_paths)
            row.aspect_err_ink = sc.aspect_err_ink
            row.aspect_err_unverified = sc.aspect_err_unverified
            row.bbox_source = sc.bbox_source
            row.iou_ink = sc.iou_ink
            row.mae_luma = sc.mae_luma
            row.renderer = sc.renderer
            row.truncated = row.truncated or (not sc.has_close)
            done += 1
    summary = {"svg_root": display(svg_root), "rows_re_measured": done,
               "rows_svg_missing": missing, "rows_source_missing": no_source}
    log("re-scored %d row(s) from stored SVGs (%s); %d had no stored SVG and "
        "kept their stored metrics"
        % (done, display(svg_root), missing))
    return summary


def rescore_main(args: argparse.Namespace, images: List[CorpusImage],
                 log: Callable[[str], None] = _log) -> int:
    """`--rescore`: rebuild the arms from stored JSON(s) and run decide()."""
    rows: List[Dict[str, Any]] = []
    provenance: Dict[str, Any] = {}
    for path in [p.strip() for p in (args.rescore or "").split(",") if p.strip()]:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        for variant, prov in (doc.get("provenance") or {}).items():
            if isinstance(prov, dict):
                provenance.setdefault(variant, prov)
        for rec in doc.get("per_generation") or []:
            rows.append(dict(rec, arm=rec.get("arm") or rec.get("variant")))
        for armrec in (doc.get("arms") if isinstance(doc.get("arms"), list) else []):
            variant = str(armrec.get("variant") or "")
            provenance.setdefault(variant, {
                "image_size": armrec.get("image_size"),
                "tiles": armrec.get("tiles"),
                "log_lines": (armrec.get("provenance") or {}).get("log_lines"),
                "manifest_check": armrec.get("manifest_check")})
            for rec in armrec.get("images") or []:
                rows.append(dict(rec, arm=variant))
        log("%s: %d row(s) read" % (display(path), len(rows)))
    if not rows:
        _log("--rescore: no rows found in %s" % args.rescore)
        return 2
    arms = arms_from_rows(rows, provenance)
    log("arms: %s" % ", ".join("%s(%d rows, %d images, %d repeats)"
                               % (v, len(a.score), len(a.images()), a.n_repeats())
                               for v, a in sorted(arms.items())))
    summary = None
    if args.rescore_svg:
        summary = rescore_metrics(arms, images, args.rescore_svg,
                                  renderer=args.renderer)
    decision = decide(arms, baseline=args.baseline,
                      min_margin=args.min_margin)
    out = {"generated_by": GENERATED_BY + " (--rescore)",
           "inputs": [display(p.strip()) for p in
                      (args.rescore or "").split(",") if p.strip()],
           "re_scored_from_svg": summary,
           "arms": {v: a.means() for v, a in sorted(arms.items())},
           "decision": decision.to_record()}
    text = json.dumps(out, indent=2, sort_keys=False)
    if args.out:
        _write_json(out, args.out)
        log("json: %s" % display(args.out))
    else:
        print(text)
    _log("VERDICT: %s (exit %d, winner=%s) — %s"
         % (decision.verdict, decision.exit_code, decision.winner or "-",
            decision.statistical_power or "n/a"))
    for r in decision.reasons:
        _log("  - %s" % r)
    return int(decision.exit_code)


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.resample:
        # ONE source of truth for the filter: the helper's validated policy. The
        # bench only sets the environment it would otherwise inherit, so a bad
        # value is the helper's refusal, not a second validation here.
        try:
            svg_helper._resample_name(args.resample)
        except svg_helper.HelperError as exc:
            ap.error(str(exc))
        os.environ["MODCHIP_SVG_PREP_RESAMPLE"] = args.resample.strip().lower()
    variants = parse_variants(args.variants)
    root = repo_root()
    if not args.out:
        args.out = os.path.join(root, "benchmarks", "results",
                                "unlimited_svg_preproc_gate_v1.json")
    if args.md is None:
        args.md = os.path.join(root, "benchmarks", "QUALITY_GATE_UNLIMITED_SVG.md")
    elif args.md.strip().lower() in ("none", "-"):
        args.md = ""          # explicitly suppressed
    files = resolve_files()

    # per-arm temperature: the mode's vendor temperature unless overridden
    temp = args.temp
    if temp is None:
        temp = float(svg_helper.MODES.get(args.mode, (0.0, 0))[0])
    args.temp = temp

    only = [x.strip() for x in args.images.split(",") if x.strip()] or None
    corpus_dir = args.corpus or os.path.join(bench_root(), "corpus")
    images = ensure_corpus(corpus_dir, args.corpus_size, only,
                           rebuild=args.rebuild_corpus)
    renderer_name, _fn = svg_fidelity.resolve_renderer()
    if args.renderer == "none":
        renderer_name = "none"
    _log("corpus: %s (%s); renderer: %s"
         % (", ".join(c.name for c in images), display(corpus_dir), renderer_name))
    args.corpus = corpus_dir

    if args.rescore:
        # --rescore never starts a server: it re-runs the RULE over rows that
        # already exist (optionally re-measuring the stored SVGs on disk).
        return rescore_main(args, images)

    gate = Gate(args, files, images, renderer_name, variants)
    args.corpus = corpus_dir
    if args.resume:
        gate.load_resume()

    if args.dry_run:
        for v in variants:
            arm = make_arm(v, files, temp)
            missing = arm_missing_files(arm)
            print("%-4s port %-5d binary=%s model=%s mmproj=%s template=%s%s"
                  % (v, arm.port, display(arm.binary), os.path.basename(arm.model),
                     os.path.basename(arm.mmproj), arm.template,
                     ("  MISSING: " + ", ".join(missing)) if missing else ""))
        print("out: %s\nmd:  %s" % (display(args.out), display(args.md)))
        print("reproduce: %s" % gate.reproduce_command())
        return 0

    unconditional = [v for v in variants if not VARIANTS[v]["conditional"]]
    for repeat in range(1, args.repeats + 1):
        # ONE fresh server session per (arm, repeat): run_arm() starts and
        # stops the server itself, so a repeat can never be a prefix-cache hit
        # on the previous one's prompt.
        for v in unconditional:
            arm = gate.arms.get(v)
            if arm is None:
                arm = make_arm(v, files, temp, repeat=repeat)
                gate.arms[v] = arm
            if arm_complete(arm, images, repeat):
                _log("%s: rows for repeats 1..%d already measured (--resume) — "
                     "skipped" % (v, repeat))
                arm.complete = arm_complete(arm, images, args.repeats)
                continue
            run_arm(arm, images, gate=gate, max_tokens=args.max_tokens,
                    deadline_s=args.image_deadline, renderer=args.renderer,
                    mode=args.mode, seed=args.seed, wait_s=args.wait_ready,
                    repeat=repeat)
            gate.save()

    record_fairness(gate)
    gate.save()

    # V_C is conditional (§6.2/O4): run it only when the verdict without it
    # would be FALLBACK_REF or ABORT_CONVERTER.
    if "V_C" in variants:
        provisional = decide(gate.arms, baseline=args.baseline,
                             min_margin=args.min_margin)
        if provisional.verdict in ("FALLBACK_REF", "ABORT_CONVERTER"):
            _log("V_C: provisional verdict %s -> running the diagnostic arm"
                 % provisional.verdict)
            arm = gate.arms.get("V_C") or make_arm("V_C", files, temp)
            gate.arms["V_C"] = arm
            for repeat in range(1, args.repeats + 1):
                if arm_complete(arm, images, repeat):
                    continue
                run_arm(arm, images, gate=gate, max_tokens=args.max_tokens,
                        deadline_s=args.image_deadline, renderer=args.renderer,
                        mode=args.mode, seed=args.seed, wait_s=args.wait_ready,
                        repeat=repeat)
        else:
            arm = gate.arms.setdefault("V_C", make_arm("V_C", files, temp))
            arm.skipped = ("not required by §6.3 (verdict without it is %s)"
                           % provisional.verdict)
            _log("V_C: %s" % arm.skipped)

    gate.drafter = drafter_probe(args.drafter, gate)
    decision = decide(gate.arms, baseline=args.baseline,
                      min_margin=args.min_margin)
    gate.decision = decision
    gate.save()

    _log("=" * 64)
    _log("VERDICT: %s (exit %d, passed=%s, winner=%s) — %s"
         % (decision.verdict, decision.exit_code, decision.passed,
            decision.winner or "-", decision.statistical_power or "n/a"))
    for r in decision.reasons:
        _log("  - %s" % r)
    _log("json: %s" % display(args.out))
    _log("md:   %s" % display(args.md))
    return int(decision.exit_code)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.stderr.write("[!] interrupted\n")
        sys.exit(130)
