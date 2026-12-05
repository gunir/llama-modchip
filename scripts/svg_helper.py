#!/usr/bin/env python3
"""
svg_helper.py — Unlimited-SVG raster->vector helper core (plan §4.1 N8).

CLI + library; NO HTTP server of its own (subcommands: run | start | stop |
status | digest).  The agent calls ``raster_to_svg(path)`` and gets back a
path plus a <=1.5 KB structural digest — never the SVG body (plan decision 7).

`[3.11]` module: standard library only at import; PIL is imported lazily
inside ``_prepare_raster`` (CI runs CPython 3.11 with numpy only).

Request shape — MEASURED on this host, not assumed (plan §7 step 8):
    POST /v1/chat/completions with a content array
        [{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},
         {"type":"text","text":" SVG:"}]
    against our passthrough template (``{% for m in messages %}{{m['content']}}{% endfor %}``)
    DOES consume the image: usage.prompt_tokens = 1061 (= BOS + 1057 + " SVG:")
    and the server log prints ``decoding image batch 1/1, n_tokens_batch = 1057``
    (server at 46eb1742d, patched engine, mmproj preproc_image_size=2048).
    (The shipping GGUF now bakes the ``vendor`` template instead — same output
    for this request shape, ``<__media__> SVG:``; it only differs on a content
    ARRAY under ``--jinja``, where passthrough would print a Python repr.  The
    measurement above is what the NON-jinja path does, template never applied.)
    So chat/completions is the shipped shape.  The documented fallback
    ``POST /completion {"prompt":{"prompt_string":"<marker> SVG:",
    "multimodal_data":[b64]}}`` was also verified end-to-end (same 1057-token
    log line) and stays selectable with MODCHIP_SVG_ENDPOINT=completion —
    it needs the pinned media marker (LLAMA_MEDIA_MARKER, default <__media__>,
    read back from GET /props at runtime).
    At runtime the prompt-token count is re-checked against IMAGE_TOKENS so a
    silently-dropped image or a phantom tile fails loudly (plan F12/F14 guard).

Server lifecycle (plan §3.2): the state carrier is run/svg_server.pid
(validated with kill -0 — a stale file never blocks a restart), the log
logs/svg_server.log carries the §6.5 provenance proof (needs -lv 4, emitted by
scripts/start_svg_server.sh), and run/svg_server.lock (flock) serialises agents
(single-flight; the idle reaper skips a BUSY server).  logs/svg_server.log is
rotated to .1 (single generation) on every launch THIS module performs, so the
provenance parse only ever has to describe the session that is running now,
and run/svg_server.start.lock (a second, distinct lock) makes the ABSENT ->
launch sequence single-flight.
"""

from __future__ import annotations

import argparse
import base64
import errno
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svg_toolkit  # noqa: E402  (N7: parse_and_validate / tidy / digest)

# --------------------------------------------------------------- constants --
# Plan §4.1 N8 + §6.4 + the step-4/step-8 measured corrections.

#: mode -> (temperature, max_tokens).  Vendor F5: greedy default; photo
#: guidance 0.5-0.8 ("avoid repetitive loops"); max 30000 (F5), NO invented cap.
MODES: Dict[str, Tuple[float, int]] = {
    "icon": (0.0, 30000),
    "diagram": (0.0, 30000),
    "photo": (0.6, 30000),
}

CTX_SIZE_DEFAULT = 32768

#: LLM positions ONE 2048-px single view occupies.  MEASURED 1057, NOT F7's
#: 1024: the vendor's "1024 vision tokens" counts patches only; the LLM stream
#: is 32*32 patches + 32 per-row image_newline + 1 view_seperator
#: = 32*(32+1)+1 = 1057 (proven twice: server log
#: ``decoding image batch 1/1, n_tokens_batch = 1057`` and
#: usage.prompt_tokens = 1061 = BOS + 1057 + " SVG:").  The plan text saying
#: 1024 predates the measurement ("CORRECTIONS FROM STEP 4" item 1).
IMAGE_TOKENS = 1057

#: whole-call budget: lock wait, generation, resume (plan §6.4: worst case
#: ~333 s at 90 t/s; 900 s leaves margin down to ~40 t/s).
TIMEOUT_S_DEFAULT = 900

#: Per-request sampling (client half of plan §8 "Vendor sampling drift";
#: the server half lives in scripts/start_svg_server.sh --samplers chain).
#: top_k MUST be sent as 0: llama.cpp's request default is 40.
SAMPLING: Dict[str, float] = {"top_k": 0, "top_p": 1.0, "min_p": 0.0}

#: vendor preprocessing contract F6: 2048x2048 canvas, pad colour gray(127).
PREP: Tuple[int, int, Tuple[int, int, int]] = (2048, 2048, (127, 127, 127))

#: Resample filter used by the ONE resize in the prepare step
#: (``ImageOps.pad`` -> Pillow's ``method=``).  ``auto`` = detect block art and
#: use ``nearest`` for it, else ``bicubic``; see ``_prepare_raster`` for the
#: measurement that decided which of those two is the DEFAULT.
#: Override: MODCHIP_SVG_PREP_RESAMPLE (validated; a bad value is a refusal).
#: NOT "auto": the paired 36-generation probe below could not show that auto
#: helps (pixel set mean delta +0.0232, one-sided bootstrap p = 0.261 on the
#: three images that stayed Tier-1 clean in both arms, every delta inside the
#: within-arm repeat spread), so the shipped default stays the vendor's
#: BICUBIC and ``auto`` is opt-in.
PREP_RESAMPLE_CHOICES = ("auto", "bicubic", "bilinear", "lanczos", "nearest", "box")
PREP_RESAMPLE_DEFAULT = "bicubic"

#: Candidate block edges (px) for ``detect_block_grid``.  Small on purpose: the
#: question is "is this source EXACTLY a k-px grid", and k >= 4 because a 1/2 px
#: "grid" is every image there is.  A source with k0-px blocks matches every
#: candidate divisor of k0, so ``detect_block_grid`` returns the finest (smallest)
#: k the round trip proves, not the artist's block size.
PREP_BLOCK_GRID_CANDIDATES = (4, 8, 16, 32, 64, 128)

#: the literal text the vendor prompt puts after the image ("<image> SVG:")
TEXT_AFTER_IMAGE = " SVG:"

PORT_DEFAULT = 8790

#: RAM gate floor for AUTOSTART.  MEASURED on this host against the engine
#: pin scripts/build_svg_engine.sh --print-pins reports (llama.cpp
#: 017c3a785 / b12981 + patches/upstream/unlimited-svg-mtmd-v2.patch, the
#: 3-hunk set whose f16 rel-pos mask shrinks the vision graph to 6436.22 MiB):
#: one real `./modchip svg run` of a corpus raster, /proc/<server>/status
#: sampled at 0.25 s.  VmRSS after the mlocked load = 5.20 GiB (model + KV);
#: the FIRST image request touched the 2048-px mtmd compute buffer and the
#: process peaked at VmRSS = VmHWM = 11,779,188 kB = 11.23 GiB for the rest of
#: the trace.  Warm+busy footprint = 11.23 GiB (was 22.9 GiB with the f32
#: mask; see docs/UNLIMITED_SVG_OPTIMIZATIONS.md §RAM).
#: NOTE: the plan asked for a measurement *with the ~45-48 GiB chat server
#: resident*; that is impossible on this box (no chat model is installed
#: here), so the threshold is measured helper-only — the chat co-residency
#: case only changes whether the gate PASSES, never the helper's own need.
#: Threshold = 11.23 GiB measured + ~1.8 GiB margin (generation-phase slack:
#: thread stacks, 30 K-token batch buffers, page-cache churn; the same ~15 %
#: slack the f32-mask figure carried) -> 13.0 GiB.  Override:
#: MODCHIP_SVG_MIN_FREE_GIB.
MIN_FREE_GIB_DEFAULT = 13.0

#: idle unload: `start` spawns a reaper that stops a server idle longer than
#: this (a BUSY server — flock held — is never touched).
IDLE_SEC_DEFAULT = 300

#: hard cap on the base64 request body (plan §8 row "2048^2 photo body size").
MAX_IMAGE_BYTES = 64 << 20

# ---- input normalisation + verification artefact (the "one command" API) ---
# `run <input>` takes whatever the caller actually HAS: a local raster, a URL,
# an existing .svg (re-tracing a finished SVG is how you get a hand-drawn /
# simplified version of it), or `text:`<glyph> to trace an emoji/letter.
URL_RE = re.compile(r"^https?://", re.I)
TEXT_PREFIX = "text:"
INPUT_RASTER_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
                     ".tif", ".tiff", ".ppm", ".pgm")
DOWNLOAD_TIMEOUT_S = 30.0

#: SVG -> PNG renderer, used for `.svg`/`text:` inputs and for the preview.
#: rsvg-convert (librsvg, pango) is what this host has and what the gio-icon
#: skill already requires; MODCHIP_SVG_RSVG overrides (e.g. a resvg binary).
RSVG_ENV = "MODCHIP_SVG_RSVG"

#: rasterise an input SVG this wide before padding (env override:
#: MODCHIP_SVG_SVG_INPUT_PX).  1024 keeps the antialiasing scale of a normal
#: icon sheet while staying well under the 2048 view the model pads into.
SVG_INPUT_PX_DEFAULT = 1024

#: side-by-side PNG next to the output (env override: MODCHIP_SVG_PREVIEW).
#: "both" = [source | trace], "trace" = the trace alone, "off" = no PNG.
PREVIEW_MODE_DEFAULT = "both"
PREVIEW_PX_DEFAULT = 512

#: identity: --alias from scripts/start_svg_server.sh; assert_server_identity()
#: refuses anything else (a /health 200 is NOT identity, plan §8).
ALIAS = "Unlimited-SVG-Q8_0-2048"

#: must agree with scripts/start_svg_server.sh MODCHIP_SVG_MEDIA_MARKER
MEDIA_MARKER_DEFAULT = "<__media__>"

#: §6.5 provenance, ADJUSTED to the real log format (notes item 2):
#: the image_size line and the tiles line are SEPARATE, and with
#: max_tiles == 0 the "preproc_tiles:" line is NOT printed at all
#: (mtmd-model.cpp:1410-1413) — ABSENCE means tiles == 0.  Both require the
#: server to run with -lv 4 (start_svg_server.sh always passes it).
LOG_IMAGE_RE = re.compile(r"image_size[ :=]+\s*(\d+)")
LOG_TILES_RE = re.compile(r"preproc_tiles:\s*(\d+)\s*-\s*(\d+)")

#: MAJOR 2: how much of logs/svg_server.log one provenance parse is allowed
#: to read.  The server runs -lv 4 and writes per-batch debug lines, so a
#: single 30 K-token trace can push the log past a MiB; f.read() of the whole
#: file on every `status`/`run` was the cost.  The §6.5 hparams block is
#: ~200 contiguous bytes (mtmd-model.cpp:1392..1413 print it in one go), so
#: 1 MiB around the block is ample: read_provenance() reads the LAST 1 MiB and,
#: if the block is not in it, the FIRST 1 MiB — which is where it lives,
#: because _launch_server() truncates/rotates the log at every fresh launch.
#: Override: MODCHIP_SVG_LOG_WINDOW_BYTES (a bigger value only costs memory).
LOG_TAIL_BYTES_DEFAULT = 1 << 20

#: exit code for every "refuse, do not proceed" path (systemd EX_TEMPFAIL,
#: plan §8: RAM gate / identity / provenance refusals).
EXIT_REFUSE = 75

#: MAJOR 5: the piece of RAM that is NOT yet allocated when a request starts —
#: the mtmd compute buffer for the 2048-px single view.  MEASURED 6436.22 MiB
#: at the 2048 view with patches/upstream/unlimited-svg-mtmd-v2.patch on
#: 017c3a785/b12981 (the log line `mtmd_context: CPU compute buffer size =
#: 6436.22 MiB`; 1213.02 MiB is what the same mmproj costs at the unpatched
#: 1024 view, and 18868.22 MiB is what the 2048 view cost BEFORE the f16
#: rel-pos-mask hunk).  6436.22 MiB = 6.29 GiB, rounded up to 7.0 GiB here.
#: It doubles as the "graph already resident" test in request_ram_gate():
#: post-load RSS is 5.20 GiB, warm RSS 11.23 GiB, so 7.0 separates the two.
#: The launch-time gate
#: (MIN_FREE_GIB_DEFAULT) already assumes it; this constant is re-checked at
#: REQUEST time because `svg start` and the request can be hours apart and a
#: chat model may have moved in between.  Override: MODCHIP_SVG_MIN_FREE_GIB_REQUEST
#: (0 disables the request-time gate; there is no launch-time equivalent —
#: MODCHIP_SVG_MIN_FREE_GIB owns that one).
REQUEST_GRAPH_GIB_DEFAULT = 7.0

#: MINOR 7: the size the CLI/MCP docs promise for the `run --json` envelope
#: ("<=1.6 KB").  1.6 KiB = 1638.4 B; the code must guarantee 1638 B, so that
#: is the hard number used and re-tested after every degradation step.
ENVELOPE_MAX_BYTES = 1638

HELP_RECLAIM = (
    "Reclaim RAM first: ./modchip stop (chat server), close browsers, or run\n"
    "  ./modchip svg stop  after other agents finish.  The helper needs the\n"
    "  whole 2048-px vision graph resident; starting it short of RAM OOM-kills\n"
    "  a mid-trace request instead of this clean refusal."
)


class HelperError(RuntimeError):
    """Refusal carrying the process exit code (75 = refuse, 3 = verify...)."""

    def __init__(self, message: str, exit_code: int = EXIT_REFUSE) -> None:
        RuntimeError.__init__(self, message)
        self.exit_code = exit_code


# ------------------------------------------------------------- path model ---
# Everything derives from REPO_ROOT / WORKSPACE_DIR env with sane defaults so
# the committed file contains zero host paths (modchip:20-31 convention).

def repo_root() -> str:
    env = os.environ.get("REPO_ROOT")
    if env:
        return env
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def workspace_dir() -> str:
    env = os.environ.get("WORKSPACE_DIR")
    if env:
        return env
    marker = os.path.join(repo_root(), ".modchip_workspace")
    try:
        with open(marker, "r", encoding="utf-8") as f:
            saved = f.readline().strip()
        if saved:
            return saved
    except OSError:
        pass
    return os.path.join(repo_root(), "workspace")


def pid_dir() -> str:
    return os.path.join(workspace_dir(), "run")


def log_path() -> str:
    return os.path.join(workspace_dir(), "logs", "svg_server.log")


def pid_file() -> str:
    return os.path.join(pid_dir(), "svg_server.pid")


def reaper_pid_file() -> str:
    return os.path.join(pid_dir(), "svg_server.reaper.pid")


def lock_file() -> str:
    return os.path.join(pid_dir(), "svg_server.lock")


def start_lock_file() -> str:
    """MAJOR 4: launch serialisation.  Deliberately a DIFFERENT file from the
    request lock — see _start_lock() for why taking run/svg_server.lock here
    would deadlock."""
    return os.path.join(pid_dir(), "svg_server.start.lock")


def prepared_dir() -> str:
    return os.path.join(pid_dir(), "prepared")


def activity_file() -> str:
    return os.path.join(pid_dir(), "svg_server.activity")


def svg_out_dir() -> str:
    return os.path.join(workspace_dir(), "svg")


def start_script() -> str:
    return os.path.join(repo_root(), "scripts", "start_svg_server.sh")


def manifest_path() -> str:
    return os.path.join(repo_root(), "scripts", "svg_helper_manifest.json")


def installer_script() -> str:
    return os.path.join(repo_root(), "scripts", "install_svg_helper.sh")


def port() -> int:
    return int(os.environ.get("SVG_PORT") or os.environ.get("MODCHIP_SVG_PORT") or PORT_DEFAULT)


def ctx_size() -> int:
    return int(os.environ.get("SVG_CTX") or CTX_SIZE_DEFAULT)


def min_free_gib() -> float:
    return float(os.environ.get("MODCHIP_SVG_MIN_FREE_GIB") or MIN_FREE_GIB_DEFAULT)


def idle_sec() -> float:
    return float(os.environ.get("MODCHIP_SVG_IDLE_SEC") or IDLE_SEC_DEFAULT)


def timeout_s_default() -> float:
    return float(os.environ.get("MODCHIP_SVG_TIMEOUT_S") or TIMEOUT_S_DEFAULT)


def media_marker_env() -> str:
    return os.environ.get("MODCHIP_SVG_MEDIA_MARKER") or MEDIA_MARKER_DEFAULT


def prep_resample() -> str:
    """MODCHIP_SVG_PREP_RESAMPLE: the prepare step's resample policy.

    Validated rather than tolerated: the value picks the filter that decides
    what the model gets to see, so a typo must refuse (exit 75, the helper's
    "do not proceed" code) instead of silently preparing the raster with
    another one.  Empty/unset -> ``PREP_RESAMPLE_DEFAULT``.
    """
    raw = os.environ.get("MODCHIP_SVG_PREP_RESAMPLE") or ""
    name = raw.strip().lower()
    if not name:
        return PREP_RESAMPLE_DEFAULT
    if name not in PREP_RESAMPLE_CHOICES:
        raise HelperError(
            "MODCHIP_SVG_PREP_RESAMPLE=%r is not one of %s"
            % (raw, "|".join(PREP_RESAMPLE_CHOICES)), EXIT_REFUSE)
    return name


def log_window_bytes() -> int:
    return int(os.environ.get("MODCHIP_SVG_LOG_WINDOW_BYTES") or LOG_TAIL_BYTES_DEFAULT)


def min_request_free_gib() -> float:
    return float(os.environ.get("MODCHIP_SVG_MIN_FREE_GIB_REQUEST")
                 or REQUEST_GRAPH_GIB_DEFAULT)


# ------------------------------------------------------------- small utils --

def mem_available_gib() -> float:
    """Python twin of install.sh's ``awk '/MemAvailable:/{print $2}'``."""
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    raise HelperError("MemAvailable not found in /proc/meminfo", 1)


def clamp_max_tokens(max_tokens: int, ctx: Optional[int] = None) -> int:
    """Plan §6.4: max_tokens = min(max_tokens, ctx - IMAGE_TOKENS - 64).

    With the MEASURED IMAGE_TOKENS=1057 (not the plan's 1024): the vendor's
    30000 fits in 32768 with room to spare (31647), so the clamp only bites
    on explicit oversized values.
    """
    budget = (ctx if ctx is not None else ctx_size()) - IMAGE_TOKENS - 64
    return max(1, min(int(max_tokens), budget))


def is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError as exc:
        return exc.errno == errno.EPERM  # exists but not ours -> alive
    return True


def read_pid(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def is_port_up(p: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    """Twin of modchip:141 is_port_up (TCP connect probe)."""
    try:
        with socket.create_connection((host, p), timeout=timeout):
            return True
    except OSError:
        return False


#: fds of a lock file THIS process holds, fd -> path.  flock() locks are owned
#: by the open file description, not the process: probing with a second fd
#: always fails while we hold the first one, so lock_held() used to answer
#: BUSY to raster_to_svg()'s own status call (MINOR 5 — and that made
#: ensure_svg_server() skip the reaper spawn from inside a live request).
#: The registry lets lock_held(ignore_self=True) tell "we are the holder" from
#: "someone else is".
_HELD_LOCKS: Dict[int, str] = {}


def _held_here(path: str) -> bool:
    want = os.path.realpath(path)
    return any(os.path.realpath(p) == want for p in _HELD_LOCKS.values())


def lock_held(path: Optional[str] = None, ignore_self: bool = False) -> bool:
    """True when some process holds run/svg_server.lock (BUSY, plan §3.2).

    ignore_self=True (MINOR 5): when THIS process is the holder, answer False
    — the caller is not waiting on anybody, so it must not be told the server
    is busy because of its own request.
    """
    path = path or lock_file()
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if ignore_self and _held_here(path):
                return False  # the holder is us: not a contention signal
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _touch(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        os.utime(path, None)
    except OSError:
        with open(path, "a"):
            pass


# ------------------------------------------------------------- http utils ---
# stdlib only (urllib / http.client).  127.0.0.1 calls; no proxies.

def _http_json(method: str, p: int, path: str, body: Optional[dict] = None,
               timeout: float = 10.0) -> Tuple[int, Any]:
    url = "http://127.0.0.1:%d%s" % (p, path)
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # never use a proxy for localhost (urllib would honour *_proxy env)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            payload = resp.read().decode("utf-8", "replace")
            try:
                return resp.status, json.loads(payload)
            except ValueError:
                return resp.status, payload
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:400]
    except (urllib.error.URLError, OSError) as exc:
        return 0, str(exc)


def server_health(p: int) -> bool:
    status, _ = _http_json("GET", p, "/health", timeout=2.0)
    return status == 200


def get_media_marker(p: int) -> str:
    """The server exposes the EFFECTIVE marker at GET /props; prefer it over
    the env default so the /completion shape never desynchronises."""
    status, payload = _http_json("GET", p, "/props", timeout=5.0)
    if status == 200 and isinstance(payload, dict):
        got = payload.get("media_marker")
        if isinstance(got, str) and got:
            return got
    return media_marker_env()


def server_model_ids(p: int) -> List[str]:
    """All id/name strings advertised at /v1/models (both response shapes:
    {"data":[{"id":...}]} OAI and {"models":[{"name":...}]} this fork uses;
    same tolerance as modchip cmd_status:489)."""
    status, payload = _http_json("GET", p, "/v1/models", timeout=5.0)
    if status != 200:
        raise HelperError(
            "cannot read model identity from 127.0.0.1:%d/v1/models (HTTP %s: %s)"
            % (p, status, str(payload)[:120]), EXIT_REFUSE)
    ids: List[str] = []
    if isinstance(payload, dict):
        entries = payload.get("data") or payload.get("models") or []
        if isinstance(entries, list):
            for ent in entries:
                if isinstance(ent, dict):
                    for key in ("id", "name"):
                        val = ent.get(key)
                        if isinstance(val, str) and val:
                            ids.append(val)
    return ids


def assert_server_identity(p: int) -> str:
    """Return the matching alias, or REFUSE (exit 75) naming the offending id.
    /health 200 is deliberately NOT identity (plan §8 'chat server on 8790')."""
    ids = server_model_ids(p)
    for ident in ids:
        if ALIAS in ident:
            return ident
    raise HelperError(
        "port %d is up but is NOT the Unlimited-SVG helper: /v1/models id %r "
        "does not contain %r — refusing to attach (stop the conflicting "
        "server or choose SVG_PORT)" % (p, (ids[0] if ids else "<none advertised>"), ALIAS),
        EXIT_REFUSE)


# ---------------------------------------------------------- provenance -----

def _read_log_window(path: str, *, from_end: bool, max_bytes: int) -> str:
    """Bounded read of one window of the log (MAJOR 2).  A partial first/last
    line is irrelevant: the §6.5 block is ~200 contiguous bytes and both
    windows are far larger."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return ""
    n = min(size, max(1, int(max_bytes)))
    try:
        with open(path, "rb") as f:
            if from_end and size > n:
                f.seek(size - n)
            data = f.read(n)
    except OSError:
        return ""
    if from_end and size > n:
        # the window starts mid-line: drop the fragment so a split token
        # cannot be mistaken for a hparams line
        nl = data.find(b"\n")
        data = data[nl + 1:] if nl >= 0 else b""
    return data.decode("utf-8", "replace")


def _parse_provenance(text: str) -> Dict[str, Any]:
    """One bounded window of log text -> {"image_size", "tiles", "tiles_line_seen"}.

    BLOCKER 2 windowing: `preproc_tiles:` is printed ONLY when max_tiles > 0,
    so "absence proves tiles == 0" is only meaningful for the session that is
    running now.  The two lines come from the SAME contiguous hparams block
    (mtmd-model.cpp:1392 prints image_size, :1410-1413 prints preproc_tiles
    right after it), so a tiles line that appears BEFORE the last image_size
    line belongs to an EARLIER session in the same appended log — which is
    exactly the false positive that used to kill a correct 2048 server.
    """
    out: Dict[str, Any] = {"image_size": None, "tiles": 0, "tiles_line_seen": False}
    last = None
    for m in LOG_IMAGE_RE.finditer(text):
        last = m
    if last is None:
        return out
    out["image_size"] = int(last.group(1))
    window = text.rfind("\n", 0, last.start()) + 1   # start of that image_size LINE
    for m in LOG_TILES_RE.finditer(text, window):
        out["tiles_line_seen"] = True
        out["tiles"] = int(m.group(2))
    return out


def read_provenance(path: Optional[str] = None) -> Dict[str, Any]:
    """Parse logs/svg_server.log per §6.5 (adjusted regexes).

    Returns {"image_size": int|None, "tiles": int, "tiles_line_seen": bool}.
    tiles==0 is proven by the ABSENCE of the preproc_tiles line WITHIN the
    current session (step-4 note); if the line exists, its SECOND number
    (max) is the tile count.

    The read is BOUNDED (MAJOR 2): the last MODCHIP_SVG_LOG_WINDOW_BYTES
    (1 MiB default), and only if that window carries no image_size line, the
    first window as well.  That is sufficient because the hparams block is
    contiguous per load and _launch_server() rotates the log at every fresh
    launch, so the block of the session that is running now sits at the head
    until it scrolls out of the tail window — one of the two windows always
    contains it for a helper-managed server.
    """
    path = path or log_path()
    window = log_window_bytes()
    tail = _read_log_window(path, from_end=True, max_bytes=window)
    prov = _parse_provenance(tail)
    if prov["image_size"] is None:
        head = _read_log_window(path, from_end=False, max_bytes=window)
        if head != tail:
            prov = _parse_provenance(head)
    return prov


def assert_provenance(path: Optional[str] = None) -> Dict[str, Any]:
    """Guard for plan F12/F14 at runtime: refuse a server that is not the
    2048-px single-view path (the ONLY thing standing between us and the
    silent 640-px phantom tile / 1024 overview)."""
    prov = read_provenance(path)
    if prov["image_size"] != 2048 or prov["tiles"] != 0:
        raise HelperError(
            "provenance check FAILED: logs/svg_server.log reports image_size=%s "
            "tiles=%s — expected image_size=2048 tiles=0 (patched engine + "
            "mmproj-Unlimited-SVG-2048-F16.gguf, -lv 4). Refusing to generate "
            "on the degraded vision path."
            % (prov["image_size"], prov["tiles"]), EXIT_REFUSE)
    return prov


# ------------------------------------------------------------- lifecycle ---

def svg_server_status() -> str:
    """§3.2 state machine. One of ABSENT/STARTING/READY/BUSY/DEAD.

    A stale pid file NEVER blocks: dead pid -> unlink -> ABSENT.
    """
    pid = read_pid(pid_file())
    if pid is None or not is_pid_alive(pid):
        if pid is not None:
            try:
                os.unlink(pid_file())
            except OSError:
                pass
        return "ABSENT"
    p = port()
    if not is_port_up(p):
        return "STARTING"
    # port is up and OUR pid is alive — but is it really our model?
    try:
        assert_server_identity(p)
    except HelperError as exc:
        if "HTTP 5" in str(exc) or "HTTP 0" in str(exc):
            return "STARTING"  # bound but still loading the model (503)
        return "DEAD"
    prov = read_provenance()
    if prov["image_size"] is None:
        # log not (yet) carrying the line: server may still be finishing the
        # first request-less load; callers waiting in ensure_* have a timeout.
        return "STARTING"
    if prov["image_size"] != 2048 or prov["tiles"] != 0:
        return "DEAD"
    # MINOR 5: ignore_self — when the caller IS the request that holds
    # run/svg_server.lock, this process is not waiting on anybody; reporting
    # BUSY made ensure_svg_server() return early and skip the reaper spawn.
    return "BUSY" if lock_held(ignore_self=True) else "READY"


def _verify_artefacts() -> None:
    """install_svg_helper.sh --channel local --verify-only (plan §3.1 step 2;
    guard for the 'mixed channels in models/svg/' failure mode)."""
    if os.environ.get("MODCHIP_SVG_SKIP_VERIFY") == "1":
        return
    if not os.path.isfile(manifest_path()):
        raise HelperError(
            "scripts/svg_helper_manifest.json is missing — artefacts cannot be "
            "verified; run scripts/build_unlimited_svg_gguf.sh (the manifest's "
            "single writer) first", 3)
    rc = subprocess.call(
        ["bash", installer_script(), "--channel", "local", "--verify-only"],
        stdout=subprocess.DEVNULL)
    if rc != 0:
        raise HelperError(
            "local-channel sha verification failed (rc=%d) — refusing to start "
            "a possibly-mixed channel; re-run ./modchip svg install" % rc, 3)


def _check_binary() -> None:
    binp = os.environ.get("SVG_BIN") or os.path.join(workspace_dir(), "bin", "llama-server-modchip-svg")
    if not os.path.isfile(binp) or not os.access(binp, os.X_OK):
        raise HelperError(
            "missing %s — run scripts/build_svg_engine.sh" % binp, 1)
    try:
        help_txt = subprocess.run([binp, "--help"], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, timeout=30).stdout.decode("utf-8", "replace")
    except (subprocess.SubprocessError, OSError):
        return  # cannot probe; the exec attempt will fail loudly anyway
    if "--mmproj" not in help_txt:
        raise HelperError(
            "%s does not advertise --mmproj (wrong/chat binary? mtmd not "
            "compiled in) — run scripts/build_svg_engine.sh" % binp, 1)


def _rotate_log() -> None:
    """BLOCKER 2 / MAJOR 2: bound logs/svg_server.log at a FRESH launch.

    The server opens the log in append mode and nothing ever truncated it, so
    a previous session's `preproc_tiles: 2 - 9` (printed only by a 1024-px /
    tiled load) outlived that session and poisoned the provenance read of the
    next one — and the file grew without bound.  One generation of history is
    kept as .1 for post-mortems; the previous .1 dies in the replace.

    Truncating while another process holds the fd would be lost (the kernel
    writes at the saved offset), which is why this runs BEFORE the spawn and
    only for a server we are about to start.
    """
    p = log_path()
    try:
        if os.path.getsize(p) > 0:
            os.replace(p, p + ".1")
    except OSError:
        pass  # a log we cannot rotate is not a reason to refuse a start


def _launch_server() -> int:
    """Spawn scripts/start_svg_server.sh detached; OUR pid file records the
    server pid (the script execs, so bash's pid becomes llama-server's).

    Called with run/svg_server.start.lock held (MAJOR 4).  A pid file whose pid
    is ALIVE is never overwritten: that would orphan a resident ~11 GiB server
    that nothing can stop any more (the whole MAJOR 4 failure)."""
    os.makedirs(os.path.dirname(log_path()), exist_ok=True)
    os.makedirs(pid_dir(), exist_ok=True)
    live = read_pid(pid_file())
    if live is not None and is_pid_alive(live):
        raise HelperError(
            "refusing to overwrite %s: pid %d is alive — the svg server is "
            "already running (or starting). ./modchip svg status"
            % (pid_file(), live), EXIT_REFUSE)
    env = dict(os.environ)
    env.setdefault("WORKSPACE_DIR", workspace_dir())
    # ensure_svg_server() is the verifier (it just ran install_svg_helper.sh
    # --verify-only, or the operator set MODCHIP_SVG_SKIP_VERIFY); do not make
    # the script re-hash 3.9 GiB a second time per start.
    env["MODCHIP_SVG_SKIP_VERIFY"] = "1"
    _rotate_log()
    with open(log_path(), "ab") as logf:
        proc = subprocess.Popen(
            ["bash", start_script()],
            stdout=logf, stderr=logf, stdin=subprocess.DEVNULL,
            start_new_session=True, env=env)
    with open(pid_file(), "w", encoding="utf-8") as f:
        f.write("%d\n" % proc.pid)
    _touch(activity_file())
    return proc.pid


def _spawn_reaper() -> None:
    try:
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "_reaper",
             "--idle", str(idle_sec())],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, start_new_session=True)
        with open(reaper_pid_file(), "w", encoding="utf-8") as f:
            f.write("%d\n" % proc.pid)
    except OSError:
        pass  # reaper is an optimisation, not a correctness requirement


def _wait_ready(p: int, wait_s: float) -> str:
    """Poll until /health AND identity AND provenance are all good."""
    deadline = time.monotonic() + wait_s
    last_state = "STARTING"
    while time.monotonic() < deadline:
        pid = read_pid(pid_file())
        if pid is None or not is_pid_alive(pid):
            raise HelperError(
                "svg server exited during start (see %s)" % log_path(), EXIT_REFUSE)
        if is_port_up(p):
            try:
                assert_server_identity(p)
            except HelperError as exc:
                msg = str(exc)
                if "HTTP 5" in msg or "HTTP 0" in msg:
                    # port bound but the model is still loading (503
                    # 'Loading model') or nothing answers yet — transient
                    time.sleep(0.5)
                    continue
                # answered 200 with the WRONG id: that cannot be our fresh
                # server (it could not even bind) — propagate the refusal
                raise
            prov = read_provenance()
            if prov["image_size"] == 2048 and prov["tiles"] == 0:
                return "READY"
            if prov["image_size"] not in (None, 2048) or prov["tiles"] != 0:
                _kill_server(read_pid(pid_file()) or 0, grace_s=5)
                raise HelperError(
                    "started server FAILED the §6.5 provenance check "
                    "(image_size=%s tiles=%s) — refusing to use it; killed."
                    % (prov["image_size"], prov["tiles"]), EXIT_REFUSE)
            last_state = "STARTING"
        time.sleep(0.5)
    raise HelperError(
        "svg server not ready within %.0f s (last state %s; see %s)"
        % (wait_s, last_state, log_path()), EXIT_REFUSE)


def _start_lock(timeout: float) -> int:
    """MAJOR 4: take run/svg_server.start.lock and return its fd (caller
    unlocks + closes).

    WHY A DIFFERENT LOCK FILE AND NOT THE REQUEST LOCK: raster_to_svg() calls
    ensure_svg_server() while it ALREADY holds run/svg_server.lock, and Linux
    flock() ownership is per open-file-description, not per process — re-locking
    the same file through a second fd from the same process blocks forever
    (with LOCK_NB it would make our OWN request look "locked" and fail it).
    A dedicated start lock therefore costs nothing (nobody ever takes the two
    locks in the opposite order: the launcher never needs the request lock and
    the reaper never takes the start lock), and it still serialises the two
    things that must not interleave: the 10-20 s artefact hash and the launch.
    """
    os.makedirs(pid_dir(), exist_ok=True)
    fd = os.open(start_lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise HelperError(
                    "another svg helper start is in progress (%s held for "
                    "%.0f s: sha verification of 3.9 GB + model load) — retry "
                    "shortly" % (start_lock_file(), timeout), EXIT_REFUSE)
            time.sleep(0.25)


def _server_rss_gib() -> Optional[float]:
    """Resident size of the recorded svg server, or None when unknown."""
    pid = read_pid(pid_file())
    if pid is None:
        return None
    try:
        with open("/proc/%d/statm" % pid, "r", encoding="utf-8") as f:
            resident_pages = int(f.read().split()[1])
        page = os.sysconf("SC_PAGE_SIZE")  # 4096 on every target platform
    except (OSError, ValueError, IndexError):  # pragma: no cover - non-Linux
        return None
    if page <= 0:  # pragma: no cover
        return None
    return resident_pages * float(page) / float(1024 ** 3)


def request_ram_gate() -> None:
    """MAJOR 5: re-check free RAM BEFORE the first POST, not only at start.

    The launch-time gate (MIN_FREE_GIB) covers the model + KV; the 2048-px
    mtmd compute buffer (REQUEST_GRAPH_GIB_DEFAULT, 6436 MiB measured) is
    only touched by the FIRST IMAGE REQUEST.  `svg start` at 13 GiB free,
    then `modchip start` (chat, tens of GiB), then `svg run x.png` used to be
    the plan's unguarded "OOM kill of the helper mid-trace" row.
    """
    floor = min_request_free_gib()
    if floor <= 0.0:
        return  # explicitly disabled via MODCHIP_SVG_MIN_FREE_GIB_REQUEST=0
    rss = _server_rss_gib()
    if rss is not None and rss >= REQUEST_GRAPH_GIB_DEFAULT:
        # The graph is ALREADY resident — measured RSS 5.20 GiB right after
        # load vs 11.23 GiB warm+busy, so an
        # RSS at or above the 6436 MiB buffer can only mean an earlier request
        # in this session already mapped it.  THIS request cannot allocate it
        # a second time, and refusing would be a lie.  The comparison is
        # deliberately against the MEASURED graph size, not against the
        # overridable floor: raising MODCHIP_SVG_MIN_FREE_GIB_REQUEST must not
        # turn a warm server into a "graph not allocated yet" false alarm.
        return
    free = mem_available_gib()
    if free < floor:
        raise HelperError(
            "RAM gate (request time): MemAvailable %.2f GiB < required %.2f "
            "GiB (MODCHIP_SVG_MIN_FREE_GIB_REQUEST). The first image request "
            "would allocate the 2048-px mtmd compute buffer: 6436 MiB "
            "(%.2f GiB) measured at the 2048 view on the pinned engine "
            "(017c3a785/b12981 + unlimited-svg-mtmd-v2.patch).\n%s"
            % (free, floor, REQUEST_GRAPH_GIB_DEFAULT, HELP_RECLAIM),
            EXIT_REFUSE)


def _adopt_port_up_server() -> str:
    """NIT B: the ABSENT-but-port-up adoption, with provenance. Identity is
    not enough — an UNPATCHED binary started with our alias would otherwise
    be adopted and silently run the 1024 overview, defeating the plan's
    central guard. If OUR workspace log is readable it belongs to whoever
    wrote it: assert 2048/tiles=0 or REFUSE (75). Only when no log is
    readable (a server started from another workspace) do we adopt anyway —
    with a warning that provenance could not be verified."""
    assert_server_identity(port())      # raises 75 naming the conflicting id
    log = log_path()
    try:
        with open(log, "rb"):
            pass
    except OSError:
        sys.stderr.write(
            "[!] WARNING: adopting the server already on port %d WITHOUT "
            "provenance verification: %s is not readable (started from "
            "another workspace?) — if it is not the 2048/tiles=0 patched "
            "path, results are silently degraded\n" % (port(), log))
        return "READY"
    assert_provenance(log)              # raises 75 unless 2048 / tiles=0
    return "READY"


def ensure_svg_server(autostart: bool = True, wait_s: float = 120.0) -> str:
    """§3.2: bring the helper to READY or REFUSE loudly (never attach to an
    unverified server, never start under the RAM floor).

    MAJOR 4: the ABSENT -> launch section runs under run/svg_server.start.lock
    and re-reads the state after taking it, so two overlapping `svg start`
    calls (or a start racing a run) cannot both spawn a server, cannot both
    write the pid file, and cannot leave an unstoppably-orphaned ~11 GiB server
    behind."""
    state = svg_server_status()
    if state == "BUSY":
        return "BUSY"
    if state == "READY":
        return "READY"
    if state == "DEAD":
        raise HelperError(
            "svg server is up but FAILED identity/provenance (state DEAD) — "
            "see %s; ./modchip svg stop, fix weights, retry" % log_path(),
            EXIT_REFUSE)
    if state == "STARTING":
        return _wait_ready(port(), wait_s)
    # ABSENT — someone else may merely hold the PORT (another workspace, an
    # install.sh chat server on 8790): identity-check AND provenance-check
    # BEFORE touching anything (NIT B).
    if is_port_up(port()):
        return _adopt_port_up_server()  # never launch a second server
    if not autostart:
        raise HelperError("svg server is ABSENT and autostart is disabled", EXIT_REFUSE)
    fd = _start_lock(wait_s)
    try:
        # Re-check under the lock: whoever held it before us may just have
        # launched the server while we queued.
        state = svg_server_status()
        if state == "BUSY" or state == "READY":
            return state
        if state == "STARTING":
            return _wait_ready(port(), wait_s)
        if state == "DEAD":
            raise HelperError(
                "svg server is up but FAILED identity/provenance (state DEAD) — "
                "see %s; ./modchip svg stop, fix weights, retry" % log_path(),
                EXIT_REFUSE)
        if is_port_up(port()):
            return _adopt_port_up_server()   # identity + provenance (NIT B)
        _check_binary()
        _verify_artefacts()
        free = mem_available_gib()
        floor = min_free_gib()
        if free < floor:
            raise HelperError(
                "RAM gate: MemAvailable %.2f GiB < required %.2f GiB "
                "(MODCHIP_SVG_MIN_FREE_GIB, measured helper footprint + margin).\n%s"
                % (free, floor, HELP_RECLAIM), EXIT_REFUSE)
        _launch_server()
        state = _wait_ready(port(), wait_s)
        _spawn_reaper()
        return state
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _kill_server(pid: int, grace_s: float = 10.0) -> None:
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline and is_pid_alive(pid):
            time.sleep(0.2)
        if is_pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    for pf in (pid_file(), reaper_pid_file()):
        try:
            os.unlink(pf)
        except OSError:
            pass


def stop_svg_server(force: bool = False) -> int:
    """Stop server+reaper via their OWN pid files (modchip's pkill regex must
    never be what stops the helper — plan M1(e)).  Refuses while a request
    holds the single-flight lock unless force.

    MINOR 4: the lock is TAKEN before anything is signalled — the idle
    reaper's sequence — instead of being tested and then dropped.  Testing
    lock_held() and killing afterwards left a window in which a request that
    started in between was cut off mid-trace."""
    os.makedirs(pid_dir(), exist_ok=True)
    try:
        fd = os.open(lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:  # pragma: no cover - unwritable run dir
        sys.stderr.write("[!] cannot open %s (%s)\n" % (lock_file(), exc))
        return 1
    held = False
    if not force:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = True
        except OSError:
            os.close(fd)
            sys.stderr.write(
                "[!] svg server is BUSY (run/svg_server.lock held — an agent is "
                "mid-trace). Re-run with --force to kill it anyway.\n")
            return 1
    try:
        # the reaper first: it must not resurrect (or re-stamp) what we stop
        rpid = read_pid(reaper_pid_file())
        if rpid is not None and is_pid_alive(rpid):
            try:
                os.kill(rpid, signal.SIGTERM)
            except OSError:
                pass
        pid = read_pid(pid_file())
        if pid is not None and is_pid_alive(pid):
            _kill_server_locked(pid)      # TERM, grace, KILL, unlink pid file
        for pf in (pid_file(), reaper_pid_file(), reaper_pid_file() + ".live"):
            try:
                os.unlink(pf)
            except OSError:
                pass
        return 0
    finally:
        try:
            if held:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _reaper_loop(idle: float) -> int:
    """Idle unload (plan §3.2 READY -> STOPPING).  A BUSY server (flock held)
    refreshes the activity stamp instead of being stopped.  Stops itself when
    the server dies.  Kills the server while HOLDING the lock, so a request
    racing in just after the check either sees the server gone (and restarts
    it via ensure_svg_server) or waits — it can never be cut off mid-trace."""
    _touch(reaper_pid_file() + ".live")
    with open(reaper_pid_file(), "w", encoding="utf-8") as f:
        f.write("%d\n" % os.getpid())
    while True:
        time.sleep(5.0)
        pid = read_pid(pid_file())
        if pid is None or not is_pid_alive(pid):
            return 0  # server already gone
        if lock_held():
            _touch(activity_file())  # BUSY: reaper skips it (§3.2)
            continue
        try:
            last = os.stat(activity_file()).st_mtime
        except OSError:
            _touch(activity_file())
            continue
        if time.time() - last < idle:
            continue
        # idle long enough — take the lock so nobody starts during the kill
        try:
            fd = os.open(lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return 0
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                pass  # became BUSY between check and here: fall through to UNLOCK
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)  # wait out a just-started request
                    pid = read_pid(pid_file())
                    if pid is not None and is_pid_alive(pid):
                        _kill_server_locked(pid)
                finally:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                return 0
        finally:
            os.close(fd)


def _kill_server_locked(pid: int, grace_s: float = 10.0) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and is_pid_alive(pid):
        time.sleep(0.2)
    if is_pid_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    for pf in (pid_file(),):
        try:
            os.unlink(pf)
        except OSError:
            pass


# ---------------------------------------------------------- preprocessing --

def _resample_name(value: str) -> str:
    """Validate one resample name (``auto`` + the five PIL filters we name).

    An explicit ``_prepare_raster(resample=...)`` gets the same refusal as the
    environment knob, so a bad value cannot reach ``ImageOps.pad`` as ``None``.
    """
    name = str(value or "").strip().lower()
    if name not in PREP_RESAMPLE_CHOICES:
        raise HelperError(
            "resample=%r is not one of %s" % (value, "|".join(PREP_RESAMPLE_CHOICES)),
            EXIT_REFUSE)
    return name


def block_grid_scales(rgb, candidates=PREP_BLOCK_GRID_CANDIDATES) -> List[int]:
    """EVERY candidate k for which the source is EXACTLY a k-px block grid.

    The predicate is falsifiable, not a heuristic: NEAREST-downscale to
    ``(w//k, h//k)`` then NEAREST-upscale back to ``(w, h)`` and compare to the
    source BYTE FOR BYTE.  PIL's NEAREST resize samples the source pixel
    ``i*k + k//2`` (verified on this Pillow: an 8->2 round trip reads x=2 and
    x=6), so a grid of flat ``k``-px blocks aligned to the origin reproduces
    exactly, and anything with a ramp — a bicubic edge, antialiasing, a
    photograph, a 1-px border that the sample point skips — does not.

    Returns the list because a k0-px grid also matches every candidate DIVISOR
    of k0 (a 16-px grid round-trips at 4 and 8 too): the true block edge is the
    LARGEST match, the smallest is the finest claim that still holds exactly.
    """
    from PIL import Image  # lazy: the module import stays PIL-free
    nearest = Image.Resampling.NEAREST
    w, h = rgb.size
    src = rgb.tobytes()
    hits: List[int] = []
    for k in candidates:
        if k < 4 or w % k or h % k:
            continue                      # k < 4 is not a claim, it is a tautology
        small = rgb.resize((w // k, h // k), nearest)
        if small.resize((w, h), nearest).tobytes() == src:
            hits.append(k)
    return hits


def detect_block_grid(rgb, candidates=PREP_BLOCK_GRID_CANDIDATES) -> Optional[int]:
    """The smallest proven k >= 4 if the source is exactly on a k-px block grid,
    else None.  Truthy == "NEAREST would not invent a single pixel"."""
    hits = block_grid_scales(rgb, candidates)
    return hits[0] if hits else None


def _prepare_raster(path: str, *, work_dir: str,
                    resample: Optional[str] = None) -> str:
    """Vendor preprocessing F6: composite alpha onto WHITE, ImageOps.pad long
    edge -> 2048 preserving aspect, centre on a gray (127,127,127) 2048x2048
    canvas.  Returns the prepared PNG path.

    The runtime (mtmd) pads/resizes AGAIN to its own 2048 view — that is the
    accepted double-pad of plan §10 finding 22 (square-in, square-out is a
    bicubic round-trip on an exact-size image; aspect_err_ink would expose
    any real drift).  Do NOT 'optimise' it away.

    ``resample`` is the filter of that ONE pad/resize (Pillow's keyword is
    ``method=``; ``ImageOps.pad`` is the single place it lands).  ``None``
    defers to MODCHIP_SVG_PREP_RESAMPLE, whose default is ``bicubic`` — the
    vendor's behaviour.

    WHY A FILTER POLICY EXISTS AT ALL — MEASURED, not assumed (bench harness,
    ``--repeats``, fresh server session per repeat, metric ``iou_ink``):

      * the first probe (5 samples non-bicubic vs 3 samples bicubic, fresh
        sessions): ``pixelated_icon`` 0.884 vs 0.635, one-sided exact p = 0.018,
        because bicubic lays a ramp of overshoot pixels along EVERY block edge
        and the model traces the ramps instead of the blocks — while
        ``geometric_logo`` (antialiased beziers) went the OTHER way with the
        SAME switch: 0.622 vs 0.882.  One global filter cannot win, so the
        choice has to be made per input: that is what ``auto`` is.
      * the paired confirmation (this session, 6 images x 3 repeats x 2
        settings = 36 generations, shipping artefacts, V_A only, per-image
        median, paired on the images Tier-1 clean in BOTH arms): pixel set
        (pixel_icon_32/64 + pixelated_icon) mean delta **+0.0232**, 2/3 wins,
        one-sided bootstrap p = **0.261**; the controls (wordmark) +0.0286; all
        paired images +0.0245, p = 0.209.  The within-arm repeat spread was
        0.0773-0.4615 (mean 0.187 auto / 0.133 bicubic) — i.e. every delta sits
        INSIDE the noise floor of its own arm, and ``pixel_icon_64`` scored
        WORSE under auto (-0.0553).  The detector works (the four pixel images
        got a different prepared raster, the two controls a byte-identical one:
        see the ``prepared_sha256`` fairness rows), the SCORE benefit did not
        survive pairing.  So ``auto`` ships as an option, not as the default.

      * the decisive paired re-test (gate-v2 corpus2, pixel subset only,
        4 images x 3 repeats x {V_A, V_U, V_UM}, ``--resample auto``, stored
        under ``${MODCHIP_SVG_DIST}/bench/pixelauto``): the hypothesis that
        NEAREST preparation removes OUR pixel-art disadvantage FAILED.  The
        V_A - V_U paired median-iou delta crossed to >= 0 on 1 of 4 images
        (pixelated_icon 0.0000; pixel_icon_64 improved -0.213 -> -0.132 but
        stayed negative; pixel_icon_32 -0.054 -> -0.101; pixel_icon_16 flipped
        +0.062 -> -0.067), the auto-run paired mean vs V_U was -0.075 with
        0/4 wins, and the filter did not spare the opponent either: under
        auto V_U itself gained where V_A lost (pixel_icon_16: V_A -0.075 vs
        V_U +0.053 versus the bicubic run).  The pixel-art loss is therefore
        a REAL cost of the 2048 single-view design (the upstream 640-px tiles
        still win pixel art even when NEAREST removes every interpolation
        ramp we add), not a prepare-step artefact; ``bicubic`` stays the
        shipping default.

    What ``auto`` does when asked: ``detect_block_grid`` on the source, NEAREST
    for a source that is provably on a block grid (where NEAREST reproduces the
    artist's pixels instead of inventing ramps), BICUBIC — untouched vendor
    behaviour — for everything else.

    HONEST CAVEAT: ``auto`` deviates from the vendor recipe on exactly ONE axis,
    the resample filter of the 512 -> 2048 pad, and only for inputs the vendor's
    own ``Image.open()`` + ``ImageOps.pad()`` would have been fed the same way
    (it upscales a 512-px raster with bicubic regardless of what is on it).
    Nothing else changes: alpha compositing, the 2048 canvas, the gray-127 pad
    colour, the aspect handling and the mtmd double-pad are untouched, and with
    the shipped default — or for any input ``auto`` does not flag — the prepared
    raster is byte-identical to the old code.
    """
    name = prep_resample() if resample is None else _resample_name(resample)
    try:
        from PIL import Image, ImageOps  # lazy: CI has stdlib+numpy only
    except ImportError as exc:  # pragma: no cover
        raise HelperError(
            "Pillow is required to rasterise (%s); install with "
            "'%s -m pip install pillow'" % (exc, sys.executable), 1)
    src = Image.open(path)
    if src.mode in ("RGBA", "LA") or (src.mode == "P" and "transparency" in src.info):
        rgba = src.convert("RGBA")
        base = Image.new("RGB", rgba.size, (255, 255, 255))  # alpha -> white
        base.paste(rgba, mask=rgba.split()[-1])
        rgb = base
    else:
        rgb = src.convert("RGB")
    if name == "auto":
        name = "nearest" if detect_block_grid(rgb) else "bicubic"
    else:
        name = _resample_name(name)
    methods = {"nearest": Image.Resampling.NEAREST, "box": Image.Resampling.BOX,
               "bilinear": Image.Resampling.BILINEAR,
               "bicubic": Image.Resampling.BICUBIC,
               "lanczos": Image.Resampling.LANCZOS}
    canvas = ImageOps.pad(rgb, (PREP[0], PREP[1]), color=PREP[2],
                          method=methods[name])
    os.makedirs(work_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"[^A-Za-z0-9._-]", "-", stem)[:80] or "image"
    # BLOCKER 1: the stem is NOT an identity — two callers in two directories
    # (or two corpus revisions) share it, and the second _prepare_raster()
    # used to overwrite the first one's file, so caller A sent B's raster.
    # The sha8 of (abspath, size, mtime_ns) makes the name unique per source
    # file version; the stem stays only so a human can tell the leftovers
    # apart (and there are none: unlink_prepared() runs in the caller).
    out = os.path.join(work_dir, "%s-2048-%s.png" % (stem, prepared_tag(path)))
    canvas.save(out, format="PNG")
    return out


def prepared_tag(path: str) -> str:
    """sha8 of (abspath, size, mtime_ns) — BLOCKER 1.

    Unique per (abspath, size, mtime) as required: two DIFFERENT files with the
    same basename never collide, and the same file re-prepared while its size
    and mtime are unchanged maps to the same name (a hit, not a hazard — the
    prepare itself runs under the request lock).
    """
    try:
        st = os.stat(path)
        key = "%s\x00%d\x00%d" % (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    except OSError:
        key = "path\x00%s" % os.path.abspath(path)
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:8]


def unlink_prepared(prepared: str, source: str = "") -> None:
    """MAJOR 1: run/prepared/ is inside WORKSPACE_DIR, which defaults to a
    volume with a few GB free; a 2048^2 photographic PNG is ~11 MB (measured:
    photo_2048-2048.png = 10807167 B on this host), so ~450 traces used to
    fill a 24 G volume.  Every prepared raster is therefore deleted by the
    caller that made it, in a finally.  The CALLER'S OWN file is never
    touched, even when a caller passes the source path straight through."""
    if not prepared:
        return
    try:
        if source and os.path.abspath(prepared) == os.path.abspath(source):
            return
        os.unlink(prepared)
    except OSError:
        pass  # best effort: never mask the generation result


# ------------------------------------------------- input normalisation ------

def rsvg_bin() -> str:
    return os.environ.get(RSVG_ENV) or shutil.which("rsvg-convert") or ""


def svg_input_px() -> int:
    return int(os.environ.get("MODCHIP_SVG_SVG_INPUT_PX") or SVG_INPUT_PX_DEFAULT)


def inbox_dir() -> str:
    """Downloaded / rendered intermediates (gitignored, inside WORKSPACE_DIR)."""
    p = os.path.join(pid_dir(), "inbox")
    os.makedirs(p, exist_ok=True)
    return p


def _rsvg_convert(svg_path: str, png_path: str, width: int, bg: str = "") -> str:
    """rsvg-convert --format=png -w <width> (height stays proportional).
    `bg` (e.g. "white") flattens transparency; without it rsvg keeps the alpha.
    Raises HelperError(1) with the one line the agent needs to fix it."""
    binp = rsvg_bin()
    if not binp:
        raise HelperError("no SVG renderer: install librsvg2-bin (rsvg-convert) "
                          "or set %s" % RSVG_ENV, 1)
    cmd = [binp, "--format=png"]
    if bg:
        cmd += ["-b", bg]
    cmd += ["-w", str(int(width)), svg_path, "-o", png_path]
    try:
        subprocess.run(cmd, check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise HelperError("rsvg-convert failed: %s" % (
            (exc.stderr or b"").decode("utf-8", "replace").strip()[:160]), 1)
    except subprocess.TimeoutExpired:
        raise HelperError("rsvg-convert timed out on %s" % svg_path, 1)
    if not os.path.isfile(png_path) or os.path.getsize(png_path) == 0:
        raise HelperError("rsvg-convert produced nothing for %s" % svg_path, 1)
    return png_path


def _is_svg(path: str) -> bool:
    if path.lower().endswith(".svg"):
        return True
    try:
        with open(path, "rb") as f:
            return b"<svg" in f.read(4096).lstrip(b"\xef\xbb\xbf").lstrip()
    except OSError:
        return False


#: largest font-size pango still draws a CBDT/CBLC colour emoji at (measured on
#: this host: ink 158 px @136, 233 @200, 297 @256, 372 @320, NOTHING @512+).
#: Anything bigger silently renders blank, which the model then traces as if it
#: were there — see _center_content's blank guard.
TEXT_FONT_PX = 300


def _text_document(text: str, font_px: int = TEXT_FONT_PX) -> Tuple[str, int]:
    """Wrap a glyph/word in an SVG so pango resolves it; escaping is XML, never
    shell.  Returns (path, canvas width in px).

    MONOCHROME by measurement: this librsvg (2.63.4) resolves `Noto Color Emoji`
    but rasterises the CBDT layer as a grey glyph (13-15 distinct colours, all
    R==G==B at font-size 136/200/300), so `text:` gives you a MARK, not a colour
    emoji.  Colour comes from an input that already has it (a .png/.svg).

    The canvas is the text's natural size, NOT the model's: the caller crops to
    the ink and re-centres, which is what makes a 136-px emoji bitmap and a
    five-letter word both end up as one well-framed subject."""
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    w = max(1024, int(len(text) * font_px * 0.62))
    h = int(font_px * 2)
    # pango draws a CBDT emoji ABOVE the baseline by ~one em, so the ink sits at
    # [cy - font_px, cy - 0.35*font_px] (measured).  Centring `cy` on the canvas
    # puts the glyph half off the top and the crop then measures a clipped stub.
    cy = int(h / 2 + 0.65 * font_px)
    doc = ('<svg xmlns="http://www.w3.org/2000/svg" width="%(w)d" height="%(h)d">'
           '<text x="%(cx)d" y="%(cy)d" font-size="%(f)d" text-anchor="middle" '
           'dominant-baseline="central">%(t)s</text></svg>'
           % {"w": w, "h": h, "cx": w // 2, "cy": cy, "f": font_px, "t": esc})
    dest = os.path.join(inbox_dir(), "text-%s.svg" % hashlib.sha256(
        text.encode("utf-8", "surrogatepass")).hexdigest()[:8])
    with open(dest, "w", encoding="utf-8") as f:
        f.write(doc)
    return dest, w


def _download(url: str) -> str:
    """GET into the inbox, capped at MAX_IMAGE_BYTES; extension from the URL,
    content-sniffed for SVG so a ".svg" URL needs no extension at all."""
    req = urllib.request.Request(url, headers={"User-Agent": "modchip-svg/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_S) as r:  # noqa: S310
            data = r.read(MAX_IMAGE_BYTES + 1)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise HelperError("download failed for %s: %s" % (url, exc), 1)
    if not data:
        raise HelperError("download empty: %s" % url, 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HelperError("download too large: %s (>%d B)" % (url, MAX_IMAGE_BYTES), 1)
    name = re.sub(r"[^A-Za-z0-9._-]", "",
                  url.split("#")[0].split("?")[0].rsplit("/", 1)[-1])[:64]
    ext = os.path.splitext(name)[1].lower()
    if ext not in INPUT_RASTER_EXTS + (".svg",):
        head = data[:512].lstrip(b"\xef\xbb\xbf").lstrip()
        ext = ".svg" if head.startswith(b"<") else ".png"
    dest = os.path.join(inbox_dir(), "%s%s" % (
        hashlib.sha256(data).hexdigest()[:12], ext))
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def _center_content(png_path: str, px: int, margin: float = 0.06) -> str:
    """Crop to the ink, re-centre on a white square, in place.

    WHY: pango lays an emoji out at the font's own line height, and a CBDT/CBLC
    colour bitmap is NOT scaled past its embedded size — a `font-size="819"`
    crab landed ~136 px tall in a corner of a 1024 canvas, and the model
    faithfully traced that postage stamp (measured content_bbox
    [605,736,895,992] before this existed).  Whatever the source's canvas, the
    engine gets a centred subject at ~88 % of the frame.
    """
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return png_path                       # no Pillow: leave the raster alone
    flat = Image.open(png_path).convert("RGBA")
    base = Image.new("RGB", flat.size, (255, 255, 255))
    base.paste(flat, mask=flat.split()[-1])
    box = ImageChops.difference(
        base, Image.new("RGB", base.size, (255, 255, 255))).convert("L").getbbox()
    if not box:
        # a blank canvas is NOT "a picture of nothing": the model traces a
        # plausible icon anyway (measured: 294 B of confident nonsense from an
        # off-canvas emoji), so the digest would look fine.  Refuse instead.
        raise HelperError("input renders blank on white (nothing to trace): %s"
                          % png_path, 1)
    crop = base.crop(box)
    inner = max(1, int(px * (1.0 - 2 * margin)))
    scale = inner / float(max(crop.size))
    crop = crop.resize((max(1, int(round(crop.width * scale))),
                        max(1, int(round(crop.height * scale)))),
                       Image.Resampling.LANCZOS)
    out = Image.new("RGB", (px, px), (255, 255, 255))
    out.paste(crop, ((px - crop.width) // 2, (px - crop.height) // 2))
    out.save(png_path, format="PNG")
    return png_path


def resolve_input(src: str) -> str:
    """Any caller-side input -> a raster path the padding pipeline can eat.

    URL -> download; `.svg` -> rasterise; `text:<glyph>` -> pango -> rasterise;
    anything else is returned untouched (so `run` still reports
    `image_missing:<path>` for a typo, rather than silently tracing nothing).
    Downloaded bodies are sniffed for SVG, never trusted from a MIME type.
    The two normalised forms are re-centred as well (_center_content): what the
    model should reason about is the subject, not the source's canvas."""
    if src.startswith(TEXT_PREFIX):
        text = src[len(TEXT_PREFIX):].strip()
        if not text:
            raise HelperError("empty text: input", 1)
        # one glyph gets the biggest size pango still draws; a word shrinks so
        # it stays inside its own canvas (the crop re-frames either way)
        font_px = TEXT_FONT_PX if len(text) <= 3 else max(
            48, int(TEXT_FONT_PX * 3.0 / len(text)))
        doc, canvas_w = _text_document(text, font_px)
        png = os.path.join(inbox_dir(), "%s.png" % os.path.splitext(
            os.path.basename(doc))[0])
        _rsvg_convert(doc, png, canvas_w, bg="white")
        return _center_content(png, svg_input_px())
    if URL_RE.match(src):
        src = _download(src)
    if not os.path.isfile(src):
        return src
    if _is_svg(src):
        stem = re.sub(r"[^A-Za-z0-9._-]", "-",
                      os.path.splitext(os.path.basename(src))[0])[:48] or "svg"
        png = os.path.join(inbox_dir(), "%s-%s.png" % (stem, prepared_tag(src)))
        _rsvg_convert(src, png, svg_input_px(), bg="white")
        return _center_content(png, svg_input_px())
    return src


# ------------------------------------------------------ preview rendering ---

def _preview_png(svg_path: str, source_image: str, out_png: str, *,
                 px: int = PREVIEW_PX_DEFAULT, two_up: bool = True) -> str:
    """Write the PNG that makes the SVG body unnecessary in an agent context:
    `[source | trace]` (or the trace alone).  A subagent can LOOK at this and
    report a verdict; nobody has to read 3 KB of path coordinates.

    Same gray-127 canvas as `_prepare_raster`, so what the left panel shows is
    what the model saw.  Renderer absence / raster failure is the caller's
    warning, never a failed trace."""
    try:
        from PIL import Image  # lazy: CI has stdlib+numpy only
    except ImportError as exc:
        raise HelperError("Pillow required for --preview (%s)" % exc, 1)
    trace = os.path.join(inbox_dir(), "preview-%s.png" % prepared_tag(svg_path))
    _rsvg_convert(svg_path, trace, px)
    panels: List[Any] = []
    if two_up and source_image and os.path.isfile(source_image):
        try:
            src = Image.open(source_image).convert("RGBA")
            base = Image.new("RGB", src.size, (255, 255, 255))
            base.paste(src, mask=src.split()[-1])
            panels.append(_contain_square(base, px))
        except OSError:
            pass
    panels.append(Image.open(trace).convert("RGBA"))
    gap = 8
    h = max(p.height for p in panels)
    sheet = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1),
                             h + gap * 2), (127, 127, 127))
    x = gap
    for p in panels:
        sheet.paste(p.convert("RGB"), (x, (sheet.height - p.height) // 2))
        x += p.width + gap
    sheet.save(out_png, format="PNG")
    return out_png


def _contain_square(rgb: Any, px: int) -> Any:
    """contain -> (px, px) on the same gray-127 canvas _prepare_raster uses."""
    from PIL import Image, ImageOps
    return ImageOps.pad(rgb, (px, px), color=(127, 127, 127),
                        method=Image.Resampling.BILINEAR)


# ------------------------------------------------------------ generation ---

@dataclass
class SvgResult:
    ok: bool
    path: str = ""
    bytes: int = 0
    sha256: str = ""
    valid: bool = False
    warnings: List[str] = field(default_factory=list)
    gen_tokens: int = 0
    wall_ms: int = 0
    resume_used: bool = False
    mode: str = "icon"
    digest: Optional[dict] = None
    preview: str = ""
    source: str = ""

    def envelope(self, inline: str = "digest", text: str = "") -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ok": self.ok, "path": self.path, "preview": self.preview,
            "bytes": self.bytes, "sha256": self.sha256, "valid": self.valid,
            "warnings": self.warnings, "gen_tokens": self.gen_tokens,
            "wall_ms": self.wall_ms, "resume_used": self.resume_used,
            "mode": self.mode, "digest": self.digest,
        }
        # only when it differs from what the caller passed (URL / .svg / text:)
        if self.source:
            out["source"] = self.source
        if inline == "svg":
            out["svg"] = text
        return out


def _stream_sse(conn: http.client.HTTPConnection, resp: Any,
                deadline: float, on_text: Any) -> Dict[str, Any]:
    """Read an SSE stream, feeding each text delta to on_text. Returns the
    merged usage dict (prompt_tokens/completion_tokens when present).
    Honours the absolute deadline; a stalled/broken stream raises StreamAbort.
    NOTE: HTTPResponse.readline() decodes chunked transfer framing, so every
    'data:' line seen here is one complete SSE payload."""
    usage: Dict[str, Any] = {}
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise StreamAbort("stream deadline exceeded")
        if conn.sock is not None:
            conn.sock.settimeout(min(remaining, 30.0))
        try:
            line = resp.readline()
        except (socket.timeout, OSError, http.client.HTTPException) as exc:
            raise StreamAbort("stream read failed: %s" % exc)
        if not line:
            break  # server closed = end of stream
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        try:
            obj = json.loads(payload.decode("utf-8", "replace"))
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        use = obj.get("usage")
        if isinstance(use, dict):
            usage.update({k: v for k, v in use.items() if isinstance(v, int)})
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                on_text(delta["content"])
            elif isinstance(ch.get("text"), str):  # /completion partial shape
                on_text(ch["text"])
    return usage


class StreamAbort(RuntimeError):
    """Deadline hit or connection dropped mid-stream.  The caller keeps the
    partial text: plan §8 'Truncated <svg>' — the partial file is kept."""


def _request_body(prompt_text: str, b64: str, *, max_tokens: int,
                  temperature: float, endpoint: str, seed: Optional[int] = None,
                  marker: str = "") -> Tuple[str, Dict[str, Any]]:
    """Build (path, body) for one image request.  Kept separate from the wire
    so test_top_k_is_zeroed_not_default_40 can assert the exact payload."""
    common: Dict[str, Any] = {
        "temperature": temperature,
        "stream": True,
    }
    common.update(SAMPLING)  # top_k 0 / top_p 1.0 / min_p 0.0 (client half of F5)
    if seed is not None:
        common["seed"] = int(seed)
    if endpoint == "completion":
        body: Dict[str, Any] = dict(common)
        body["prompt"] = {
            "prompt_string": marker + prompt_text,
            "multimodal_data": [b64],
        }
        body["n_predict"] = int(max_tokens)
        body["cache_prompt"] = False
        return "/completion", body
    body = dict(common)
    body["messages"] = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        {"type": "text", "text": prompt_text},
    ]}]
    body["max_tokens"] = int(max_tokens)
    body["stream_options"] = {"include_usage": True}
    return "/v1/chat/completions", body


def _post_image(prompt_text: str, prepared_png: str, *, max_tokens: int,
                temperature: float, deadline: float, seed: Optional[int] = None,
                endpoint: Optional[str] = None, p: Optional[int] = None,
                on_chunk: Optional[Any] = None) -> Tuple[str, int, Dict[str, int]]:
    """One streaming generation over the prepared image.

    Returns (text, completion_tokens, usage).  ``endpoint``: "chat" (default,
    the MEASURED shape — see module docstring) or "completion" (documented
    fallback using the pinned media marker + multimodal_data).
    """
    p = p if p is not None else port()
    endpoint = endpoint or os.environ.get("MODCHIP_SVG_ENDPOINT", "chat")
    with open(prepared_png, "rb") as f:
        img_bytes = f.read()
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise HelperError(
            "prepared image body %d B exceeds MAX_IMAGE_BYTES %d — downsample "
            "the source" % (len(img_bytes), MAX_IMAGE_BYTES), 1)
    b64 = base64.b64encode(img_bytes).decode("ascii")
    if endpoint == "completion":
        req_path, body = _request_body(prompt_text, b64, max_tokens=max_tokens,
                                       temperature=temperature, seed=seed,
                                       endpoint="completion", marker=get_media_marker(p))
    else:
        req_path, body = _request_body(prompt_text, b64, max_tokens=max_tokens,
                                       temperature=temperature, seed=seed,
                                       endpoint="chat")
    payload = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", p, timeout=30)
    try:
        conn.putrequest("POST", req_path)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(payload)))
        conn.endheaders(payload)
        resp = conn.getresponse()
        if resp.status != 200:
            raise HelperError(
                "POST %s -> HTTP %d: %s" % (req_path, resp.status,
                                            resp.read(400).decode("utf-8", "replace")), 1)
        collected: List[str] = []

        def _cb(piece: str) -> None:
            collected.append(piece)
            if on_chunk is not None:
                on_chunk(piece)

        usage = _stream_sse(conn, resp, deadline, _cb)
    finally:
        conn.close()
    text = "".join(collected)
    gen = int(usage.get("completion_tokens", 0)) or len(collected)
    return text, gen, {k: int(v) for k, v in usage.items() if isinstance(v, int)}


def _resume(svg_sofar: str, prepared_png: str, *, deadline: float,
            temperature: float, max_tokens: int, seed: Optional[int] = None,
            on_chunk: Optional[Any] = None) -> Tuple[str, int]:
    """EXACTLY ONE continuation pass (plan §3.1): re-send the image with the
    partial document appended after the vendor prompt, so the model finishes
    the open element. Returns (continuation, tokens)."""
    text, gen, _ = _post_image(TEXT_AFTER_IMAGE + svg_sofar, prepared_png,
                               max_tokens=max_tokens, temperature=temperature,
                               deadline=deadline, seed=seed, on_chunk=on_chunk)
    return text, gen


def _check_prefix_tokens(usage: Dict[str, int], warnings: List[str]) -> None:
    """Runtime guard for the F12/F14 class of failures: the measured prefix is
    BOS + IMAGE_TOKENS + ~3 (' SVG:' = 3 tokens; a phantom 640-px tile would
    add ~110 -> prompt_tokens ~1171, step-4 notes item 1).

    MINOR 3: a MISSING usage block used to return silently, so a server (or a
    proxy) that stops reporting prompt_tokens would turn this guard into a
    no-op and still report ok:true.  Say so in the envelope instead."""
    pt = usage.get("prompt_tokens")
    if pt is None:
        warnings.append("no_prompt_tokens_reported")
        return
    if pt < IMAGE_TOKENS:
        warnings.append("image_not_consumed:prompt_tokens=%d<%d" % (pt, IMAGE_TOKENS))
    elif pt > IMAGE_TOKENS + 32:
        warnings.append("unexpected_prefix_tokens:%d(expected ~%d)" % (pt, IMAGE_TOKENS + 4))


def _finalize_text(text: str, do_tidy: bool) -> Tuple[str, Any, List[str]]:
    """tidy -> parse_and_validate; returns (text, report, warnings)."""
    warnings: List[str] = []
    if do_tidy:
        tr = svg_toolkit.tidy(text)
        text = tr.text
    rep = svg_toolkit.parse_and_validate(text)
    warnings.extend(rep.warnings)
    return text, rep, warnings


def raster_to_svg(image_path: str, out_path: str = "", *, mode: str = "icon",
                  temperature: Optional[float] = None, max_tokens: Optional[int] = None,
                  inline: str = "digest", tidy: bool = True,
                  timeout_s: float = TIMEOUT_S_DEFAULT, seed: Optional[int] = None,
                  preview: str = PREVIEW_MODE_DEFAULT,
                  preview_px: int = PREVIEW_PX_DEFAULT) -> SvgResult:
    """The §3.1 pipeline: verify+gate server, flock single-flight, vendor
    preprocessing, one generation + at most one resume, tidy/digest, atomic
    write under ${WORKSPACE_DIR}/svg/.  Returns a digest envelope — with
    inline='digest' the SVG BODY is never part of it (plan decision 7).

    `image_path` may be a raster, a URL, an existing `.svg` or `text:<glyph>`
    (see resolve_input); `result.source` names the raster actually sent when it
    was not a plain file.  `preview` writes a [source | trace] PNG next to the
    output so a subagent can LOOK at the result instead of anyone reading the
    path data into a context window."""
    t0 = time.monotonic()
    deadline = t0 + float(timeout_s)
    warnings: List[str] = []
    if mode not in MODES:
        raise HelperError("unknown mode %r (have: %s)" % (mode, ",".join(sorted(MODES))), 1)
    temp, mode_max = MODES[mode]
    if temperature is None:
        temperature = temp
    if max_tokens is None:
        max_tokens = mode_max
    clamped = clamp_max_tokens(max_tokens)
    if clamped != int(max_tokens):
        warnings.append("max_tokens_clamped:%d->%d" % (int(max_tokens), clamped))
    max_tokens = clamped

    result = SvgResult(ok=False, mode=mode)
    # one command, any input: normalise BEFORE the isfile/size gates so the URL,
    # .svg and text: forms hit exactly the same guards as a local PNG.  `source`
    # is recorded only when normalisation actually changed the input (a URL /
    # .svg / glyph becomes a raster in run/inbox/) — a plain PNG call stays lean.
    normalised = resolve_input(image_path)
    if normalised != image_path:
        result.source = normalised
    image_path = normalised
    if not os.path.isfile(image_path):
        result.warnings = ["image_missing:%s" % image_path]
        result.wall_ms = int((time.monotonic() - t0) * 1000)
        return result
    src_bytes = os.path.getsize(image_path)
    if src_bytes > MAX_IMAGE_BYTES:
        result.warnings = ["image_too_large:%dB>%dB" % (src_bytes, MAX_IMAGE_BYTES)]
        result.wall_ms = int((time.monotonic() - t0) * 1000)
        return result

    work_dir = prepared_dir()

    # single-flight (plan §8 'two agents stack a 30K-token request'): the lock
    # covers the WHOLE call; a waiter gives up at the deadline
    # (MODCHIP_SVG_TIMEOUT_S / --timeout) with ok:false, warnings:["locked"].
    # BLOCKER 1: vendor preprocessing happens INSIDE it, so two callers can
    # never see each other's raster (A used to send B's image and write the
    # result to A's out_path).
    os.makedirs(pid_dir(), exist_ok=True)
    lock_fd = os.open(lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
    got = False
    while time.monotonic() < deadline:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            got = True
            break
        except OSError:
            time.sleep(0.25)
    if not got:
        os.close(lock_fd)
        result.warnings = ["locked"]
        result.wall_ms = int((time.monotonic() - t0) * 1000)
        return result
    # MINOR 5: register the fd so lock_held(ignore_self=True) can tell our
    # own request from somebody else's (svg_server_status/ensure_svg_server).
    _HELD_LOCKS[lock_fd] = lock_file()
    _touch(activity_file())

    collected: List[str] = []          # every delta streamed so far (kept on abort)
    resume_used = False
    gen_tokens = 0
    aborted = ""
    prepared = ""
    try:
        # BLOCKER 1: prepared INSIDE the lock (see the note above the loop);
        # an exception here must not leave the request lock held, which is why
        # this is the first statement of the guarded block.
        prepared = _prepare_raster(image_path, work_dir=work_dir)
        ensure_svg_server()
        # MAJOR 5: the 2048-px vision graph is allocated by THIS request, not
        # by `svg start` — check the RAM before the first POST.
        request_ram_gate()
        try:
            text, gen_tokens, usage = _post_image(
                TEXT_AFTER_IMAGE, prepared, max_tokens=max_tokens,
                temperature=float(temperature), deadline=deadline, seed=seed,
                on_chunk=collected.append)
            _check_prefix_tokens(usage, warnings)
        except StreamAbort as exc:
            aborted = "timeout" if "deadline" in str(exc) else "stream_error"
        if not aborted and "</svg>" not in text.lower() and time.monotonic() < deadline:
            # EXACTLY ONE resume (§3.1): stitch and re-validate afterwards
            try:
                cont, cont_tokens = _resume(text, prepared, deadline=deadline,
                                             temperature=float(temperature),
                                             max_tokens=max_tokens, seed=seed,
                                             on_chunk=collected.append)
                gen_tokens += cont_tokens
                text = text + cont
            except StreamAbort as exc:
                aborted = "resume_" + ("timeout" if "deadline" in str(exc) else "stream_error")
            resume_used = True
        if aborted:
            warnings.append(aborted)
            text = "".join(collected)   # keep the PARTIAL document (§8 row)
        final_text, rep, w2 = _finalize_text(text, tidy)
        warnings.extend(w2)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)
            _HELD_LOCKS.pop(lock_fd, None)
        _touch(activity_file())
        # MAJOR 1: the padded 2048^2 raster (~11 MB for a photo) exists only
        # for the duration of this request — never in the workspace after it.
        unlink_prepared(prepared, image_path)

    # ---- persist atomically: ${WORKSPACE_DIR}/svg/<slug>-<sha8>.svg --------
    if final_text.strip():
        sha = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
        if out_path:
            dest = out_path
            os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]", "-",
                          os.path.splitext(os.path.basename(image_path))[0])[:64] or "image"
            dest = os.path.join(svg_out_dir(), "%s-%s.svg" % (slug, sha[:8]))
            os.makedirs(svg_out_dir(), exist_ok=True)
        tmp = "%s.tmp-%d" % (dest, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(final_text)
        os.replace(tmp, dest)
        result.path = dest
        result.bytes = os.path.getsize(dest)
        result.sha256 = sha
        # the verification artefact: cheap to make (one rsvg pass + one paste),
        # and it is what removes the "cat the .svg" temptation.  A missing
        # renderer costs a warning, never a trace.
        if preview != "off":
            try:
                result.preview = _preview_png(
                    dest, image_path, dest + ".png", px=int(preview_px),
                    two_up=(preview == "both"))
            except HelperError as exc:
                warnings.append("no_preview:%s" % str(exc).splitlines()[0][:120])

    result.valid = bool(rep.valid)
    result.resume_used = resume_used
    result.gen_tokens = int(gen_tokens)
    result.ok = (result.valid and not aborted
                 and not any(w.startswith(("image_not", "unexpected_prefix"))
                             for w in warnings))
    # digest: <=1280 B here so the JSON envelope stays <=1.6 KB (svg_toolkit
    # hard-caps at 1536 B for the standalone `digest` subcommand)
    result.digest = svg_toolkit.digest(final_text, rep, max_bytes=1280)
    result.warnings = warnings
    result.wall_ms = int((time.monotonic() - t0) * 1000)
    return result


# ------------------------------------------------------------------ CLI -----

def _print_json(obj: dict, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")


def _envelope_json(env: Dict[str, Any], limit: int = ENVELOPE_MAX_BYTES) -> str:
    """MINOR 7: serialise the `run --json` envelope so that it CANNOT exceed
    the documented 1.6 KB (1638 B) — measured in UTF-8 BYTES, not characters.

    The old code dropped the digest and re-dumped WITHOUT re-testing, so a long
    --out path (or a pile of validation warnings) still printed an envelope
    the docs promise cannot exist.  Every degradation step is therefore
    RE-TESTED, and each one is honest: what got dropped is named in
    `warnings`.  Order: digest body -> absolute path (basename is enough: the
    caller has it) -> warning list head -> fixed minimal shape (whose size is
    bounded by construction: 64-hex sha, <=64-char path tail, fixed strings).
    """
    env = dict(env)  # shallow: every step below REPLACES a value wholesale

    def dump() -> bytes:
        return json.dumps(env, separators=(",", ":")).encode("utf-8")

    data = dump()
    if len(data) <= limit:
        return data.decode("utf-8")

    def shrink(mutate) -> bool:
        """Apply one degradation step, RE-TEST, and keep it only if it made
        the envelope smaller — a step that does not help must not cost the
        caller information for nothing (e.g. dropping a small digest because
        the PATH is what blew the budget)."""
        nonlocal data
        backup = dict(env)
        mutate(env)
        cand = dump()
        if len(cand) < len(data):
            data = cand
            return len(data) <= limit
        env.clear()
        env.update(backup)
        return False

    def _drop_digest(e):
        e["digest"] = {"note": "digest_truncated_for_envelope"}

    def _shorten_path(e):
        for k in ("path", "preview", "source"):
            if e.get(k):
                e[k] = os.path.basename(str(e[k]))
        cur = e.get("warnings")
        e["warnings"] = (list(cur) if isinstance(cur, list) else []) + [
            "envelope_path_shortened"]

    def _fewer_warnings(e):
        e.pop("digest", None)
        w = e.get("warnings")
        if isinstance(w, list) and len(w) > 4:
            e["warnings"] = w[:3] + ["warnings_truncated:%d" % (len(w) - 3)]

    # the fat fields first: 1) the digest body, 2) the absolute path (the
    # basename is enough — the caller passed the path in), 3) the warning
    # list, 4) a fixed minimal shape whose size is bounded by construction
    # (64-hex sha, <=64-char path tail, fixed strings, small ints).
    for step in (_drop_digest, _shorten_path, _fewer_warnings):
        if shrink(step):
            return data.decode("utf-8")
    env = {"ok": bool(env.get("ok")),
           "path": str(env.get("path") or "")[-64:],
           "preview": str(env.get("preview") or "")[-64:],
           "bytes": int(env.get("bytes") or 0),
           "sha256": str(env.get("sha256") or ""),
           "valid": bool(env.get("valid")),
           "warnings": ["envelope_minimal", "envelope_path_shortened"],
           "gen_tokens": int(env.get("gen_tokens") or 0),
           "wall_ms": int(env.get("wall_ms") or 0),
           "resume_used": bool(env.get("resume_used")),
           "mode": str(env.get("mode") or "")}
    data = dump()
    if len(data) <= limit:
        return data.decode("utf-8")
    # 5) an int so large it cannot fit (gen_tokens from a lying server?) or a
    # hostile field: keep the booleans, which are provably tiny.
    return json.dumps({"ok": bool(env["ok"]), "valid": bool(env["valid"]),
                       "sha256": env["sha256"][:64],
                       "warnings": ["envelope_minimal"]}, separators=(",", ":"))


def _cmd_run(args: argparse.Namespace) -> int:
    # the envelope is the DEFAULT output: one capped JSON line, no body, no
    # flag to remember.  `--text` is the old human 2-4 line form; `--json` is
    # accepted and ignored because every caller already passes it.
    as_json = not getattr(args, "text", False)
    try:
        res = raster_to_svg(
            args.image, args.out, mode=args.mode,
            temperature=args.temperature, max_tokens=args.max_tokens,
            inline="svg" if args.inline == "svg" else "digest",
            tidy=not args.no_tidy, timeout_s=args.timeout, seed=args.seed,
            preview=args.preview, preview_px=args.preview_px)
    except HelperError as exc:
        if as_json:
            print(json.dumps({"ok": False, "error": str(exc), "warnings": [str(exc)]},
                             separators=(",", ":")))
        else:
            sys.stderr.write("[!] %s\n" % exc)
        return exc.exit_code
    env = res.envelope(inline="digest")
    if args.inline == "path":
        env.pop("digest", None)      # same contract as the MCP tool's inline=path
    if args.inline == "svg" and res.path:
        try:
            with open(res.path, "r", encoding="utf-8") as f:
                env["svg"] = f.read()
        except OSError:
            pass
    if as_json:
        if args.inline == "svg":
            # human debugging: the body rides along and no cap is claimed
            print(json.dumps(env, separators=(",", ":")))
        else:
            # keep the promise: the digest envelope is <=1.6 KB (MINOR 7)
            print(_envelope_json(env))
    else:
        print("ok=%s valid=%s path=%s bytes=%d gen_tokens=%d wall_ms=%d resume=%s"
              % (res.ok, res.valid, res.path, res.bytes, res.gen_tokens,
                 res.wall_ms, res.resume_used))
        if res.preview:
            print("preview=%s  <- let a subagent LOOK at this; do not read the svg"
                  % res.preview)
        if res.warnings:
            print("warnings: %s" % ", ".join(res.warnings))
        if res.digest is not None:
            print(json.dumps(res.digest, separators=(",", ":")))
        if args.inline == "svg":
            print(env.get("svg", ""))
    return 0 if res.ok else 1

def _cmd_start(args: argparse.Namespace) -> int:
    try:
        state = ensure_svg_server(wait_s=args.wait)
    except HelperError as exc:
        sys.stderr.write("[!] %s\n" % exc)
        return exc.exit_code
    print("svg helper :%d %s" % (port(), state))
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    rc = stop_svg_server(force=args.force)
    if rc == 0:
        print("svg helper stopped")
    return rc


def _cmd_status(args: argparse.Namespace) -> int:
    state = svg_server_status()
    pid = read_pid(pid_file())
    prov = read_provenance()
    line = "svg helper :%d %s" % (port(), state)
    if pid is not None and state != "ABSENT":
        line += " (pid %d)" % pid
    if prov["image_size"] is not None:
        line += " image_size %d tiles %d" % (prov["image_size"], prov["tiles"])
    print(line)
    return 0  # 'absent' is a normal answer (M1(f): modchip status must exit 0)


def _cmd_digest(args: argparse.Namespace) -> int:
    try:
        with open(args.svg_file, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as exc:
        sys.stderr.write("[!] %s\n" % exc)
        return 1
    rep = svg_toolkit.parse_and_validate(text)
    d = svg_toolkit.digest(text, rep)
    print(json.dumps(d, indent=None, separators=(",", ":")))
    return 0


def _cmd_reaper(args: argparse.Namespace) -> int:
    return _reaper_loop(float(args.idle))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="svg_helper.py",
        description="Unlimited-SVG raster->vector helper (run|start|stop|status|digest)")
    sub = ap.add_subparsers(dest="cmd")

    run = sub.add_parser("run", help="trace one image into an SVG file")
    run.add_argument("image", help="raster | http(s)://URL | .svg | text:<glyph>")
    run.add_argument("-o", "--out", default="", help="output path (default: workspace/svg/<slug>-<sha8>.svg)")
    run.add_argument("--mode", choices=sorted(MODES), default="icon")
    run.add_argument("--temperature", type=float, default=None)
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--inline", choices=["digest", "path", "svg"], default="digest",
                     help="digest (default): structural summary, never the body; "
                          "path: no digest; svg: embed the body (human debugging)")
    run.add_argument("--preview", choices=["both", "trace", "off"],
                     default=os.environ.get("MODCHIP_SVG_PREVIEW", PREVIEW_MODE_DEFAULT),
                     help="write <out>.png = [source | trace] side by side (default: both)")
    run.add_argument("--preview-px", type=int, default=PREVIEW_PX_DEFAULT,
                     help="preview panel width in px (default: %d)" % PREVIEW_PX_DEFAULT)
    run.add_argument("--no-tidy", action="store_true", help="skip svg_toolkit.tidy()")
    run.add_argument("--timeout", type=float, default=timeout_s_default())
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--json", action="store_true",
                     help="(already the default) one JSON envelope <=1.6 KB on stdout")
    run.add_argument("--text", action="store_true",
                     help="human 2-4 line output instead of the JSON envelope")
    run.set_defaults(func=_cmd_run)

    st = sub.add_parser("start", help="verify + RAM-gate + launch the helper server")
    st.add_argument("--wait", type=float, default=120.0)
    st.set_defaults(func=_cmd_start)

    sp = sub.add_parser("stop", help="stop the helper server (refuses while BUSY)")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_cmd_stop)

    sb = sub.add_parser("status", help="print lifecycle state + provenance")
    sb.set_defaults(func=_cmd_status)

    dg = sub.add_parser("digest", help="print the structural digest of an .svg file")
    dg.add_argument("svg_file")
    dg.set_defaults(func=_cmd_digest)

    rp = sub.add_parser("_reaper")  # internal: idle-unload watchdog
    rp.add_argument("--idle", type=float, default=IDLE_SEC_DEFAULT)
    rp.set_defaults(func=_cmd_reaper)

    args = ap.parse_args(argv)
    if not getattr(args, "cmd", None):
        ap.print_help()
        return 1
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
