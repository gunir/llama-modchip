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
(single-flight; the idle reaper skips a BUSY server).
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

#: the literal text the vendor prompt puts after the image ("<image> SVG:")
TEXT_AFTER_IMAGE = " SVG:"

PORT_DEFAULT = 8790

#: RAM gate floor for AUTOSTART.  MEASURED on this host (step 8), from a
#: clean baseline: MemAvailable fell 48.7 GiB -> 43.7 GiB across a fully warm
#: mlocked start (scripts/start_svg_server.sh, -lm mlock; model + KV resident
#: = 5.0 GiB) and further to 25.8 GiB after the FIRST real image request
#: touched the 2048-px mtmd compute buffer (18868 MiB graph,
#: step-4 notes item 4).  Total warm+busy footprint = 22.9 GiB.
#: NOTE: the plan asked for a measurement *with the ~45-48 GiB chat server
#: resident*; that is impossible on this box (no chat model is installed
#: here), so the threshold is measured helper-only — the chat co-residency
#: case only changes whether the gate PASSES, never the helper's own need.
#: Threshold = 22.9 GiB measured + ~3.1 GiB margin (generation-phase slack:
#: thread stacks, 30 K-token batch buffers, page-cache churn) -> 26.0 GiB
#: (matches the 24-26 GiB the notes predicted).  Override: MODCHIP_SVG_MIN_FREE_GIB.
MIN_FREE_GIB_DEFAULT = 26.0

#: idle unload: `start` spawns a reaper that stops a server idle longer than
#: this (a BUSY server — flock held — is never touched).
IDLE_SEC_DEFAULT = 300

#: hard cap on the base64 request body (plan §8 row "2048^2 photo body size").
MAX_IMAGE_BYTES = 64 << 20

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

#: exit code for every "refuse, do not proceed" path (systemd EX_TEMPFAIL,
#: plan §8: RAM gate / identity / provenance refusals).
EXIT_REFUSE = 75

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


def lock_held(path: Optional[str] = None) -> bool:
    """True when some process holds run/svg_server.lock (BUSY, plan §3.2)."""
    path = path or lock_file()
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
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

def read_provenance(path: Optional[str] = None) -> Dict[str, Any]:
    """Parse logs/svg_server.log per §6.5 (adjusted regexes).

    Returns {"image_size": int|None, "tiles": int, "tiles_line_seen": bool}.
    tiles==0 is proven by the ABSENCE of the preproc_tiles line (step-4 note);
    if the line exists, its SECOND number (max) is the tile count.
    """
    path = path or log_path()
    out: Dict[str, Any] = {"image_size": None, "tiles": 0, "tiles_line_seen": False}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return out
    sizes = LOG_IMAGE_RE.findall(text)
    if sizes:
        out["image_size"] = int(sizes[-1])
    tiles = LOG_TILES_RE.findall(text)
    if tiles:
        out["tiles_line_seen"] = True
        out["tiles"] = int(tiles[-1][1])
    return out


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
    return "BUSY" if lock_held() else "READY"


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


def _launch_server() -> int:
    """Spawn scripts/start_svg_server.sh detached; OUR pid file records the
    server pid (the script execs, so bash's pid becomes llama-server's)."""
    os.makedirs(os.path.dirname(log_path()), exist_ok=True)
    os.makedirs(pid_dir(), exist_ok=True)
    env = dict(os.environ)
    env.setdefault("WORKSPACE_DIR", workspace_dir())
    # ensure_svg_server() is the verifier (it just ran install_svg_helper.sh
    # --verify-only, or the operator set MODCHIP_SVG_SKIP_VERIFY); do not make
    # the script re-hash 3.9 GiB a second time per start.
    env["MODCHIP_SVG_SKIP_VERIFY"] = "1"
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


def ensure_svg_server(autostart: bool = True, wait_s: float = 120.0) -> str:
    """§3.2: bring the helper to READY or REFUSE loudly (never attach to an
    unverified server, never start under the RAM floor)."""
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
    # install.sh chat server on 8790): identity-check BEFORE touching anything.
    if is_port_up(port()):
        assert_server_identity(port())  # raises 75 naming the conflicting id
        return "READY"
    if not autostart:
        raise HelperError("svg server is ABSENT and autostart is disabled", EXIT_REFUSE)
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
    holds the single-flight lock unless force."""
    if lock_held() and not force:
        sys.stderr.write(
            "[!] svg server is BUSY (run/svg_server.lock held — an agent is "
            "mid-trace). Re-run with --force to kill it anyway.\n")
        return 1
    for pf in (reaper_pid_file(), pid_file()):
        pid = read_pid(pf)
        if pid is not None and is_pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    pid = read_pid(pid_file())
    if pid is not None:
        deadline = time.monotonic() + 10.0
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
    return 0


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

def _prepare_raster(path: str, *, work_dir: str) -> str:
    """Vendor preprocessing F6, EXACTLY: composite alpha onto WHITE,
    ImageOps.pad long edge -> 2048 preserving aspect, centre on a gray
    (127,127,127) 2048x2048 canvas.  Returns the prepared PNG path.

    The runtime (mtmd) pads/resizes AGAIN to its own 2048 view — that is the
    accepted double-pad of plan §10 finding 22 (square-in, square-out is a
    bicubic round-trip on an exact-size image; aspect_err_ink would expose
    any real drift).  Do NOT 'optimise' it away.
    """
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
    canvas = ImageOps.pad(rgb, (PREP[0], PREP[1]), color=PREP[2])
    os.makedirs(work_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"[^A-Za-z0-9._-]", "-", stem)[:80] or "image"
    out = os.path.join(work_dir, "%s-2048.png" % stem)
    canvas.save(out, format="PNG")
    return out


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

    def envelope(self, inline: str = "digest", text: str = "") -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ok": self.ok, "path": self.path, "bytes": self.bytes,
            "sha256": self.sha256, "valid": self.valid,
            "warnings": self.warnings, "gen_tokens": self.gen_tokens,
            "wall_ms": self.wall_ms, "resume_used": self.resume_used,
            "mode": self.mode, "digest": self.digest,
        }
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
    add ~110 -> prompt_tokens ~1171, step-4 notes item 1)."""
    pt = usage.get("prompt_tokens")
    if pt is None:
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
                  timeout_s: float = TIMEOUT_S_DEFAULT, seed: Optional[int] = None
                  ) -> SvgResult:
    """The §3.1 pipeline: verify+gate server, flock single-flight, vendor
    preprocessing, one generation + at most one resume, tidy/digest, atomic
    write under ${WORKSPACE_DIR}/svg/.  Returns a digest envelope — with
    inline='digest' the SVG BODY is never part of it (plan decision 7)."""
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
    if not os.path.isfile(image_path):
        result.warnings = ["image_missing:%s" % image_path]
        result.wall_ms = int((time.monotonic() - t0) * 1000)
        return result
    src_bytes = os.path.getsize(image_path)
    if src_bytes > MAX_IMAGE_BYTES:
        result.warnings = ["image_too_large:%dB>%dB" % (src_bytes, MAX_IMAGE_BYTES)]
        result.wall_ms = int((time.monotonic() - t0) * 1000)
        return result

    work_dir = os.path.join(pid_dir(), "prepared")
    prepared = _prepare_raster(image_path, work_dir=work_dir)

    # single-flight (plan §8 'two agents stack a 30K-token request'): the lock
    # covers the WHOLE call; a waiter gives up at the deadline
    # (MODCHIP_SVG_TIMEOUT_S / --timeout) with ok:false, warnings:["locked"].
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
    _touch(activity_file())

    collected: List[str] = []          # every delta streamed so far (kept on abort)
    resume_used = False
    gen_tokens = 0
    aborted = ""
    try:
        ensure_svg_server()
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
        _touch(activity_file())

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


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        res = raster_to_svg(
            args.image, args.out, mode=args.mode,
            temperature=args.temperature, max_tokens=args.max_tokens,
            inline="svg" if args.inline == "svg" else "digest",
            tidy=not args.no_tidy, timeout_s=args.timeout, seed=args.seed)
    except HelperError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc), "warnings": [str(exc)]},
                             separators=(",", ":")))
        else:
            sys.stderr.write("[!] %s\n" % exc)
        return exc.exit_code
    env = res.envelope(inline="digest")
    if args.inline == "svg" and res.path:
        try:
            with open(res.path, "r", encoding="utf-8") as f:
                env["svg"] = f.read()
        except OSError:
            pass
    if args.json:
        blob = json.dumps(env, separators=(",", ":"))
        if args.inline != "svg" and len(blob.encode("utf-8")) > 1638:
            # keep the promise: the digest envelope is <=1.6 KB
            env["digest"] = {"note": "digest_truncated_for_envelope"}
            blob = json.dumps(env, separators=(",", ":"))
        print(blob)
    else:
        print("ok=%s valid=%s path=%s bytes=%d gen_tokens=%d wall_ms=%d resume=%s"
              % (res.ok, res.valid, res.path, res.bytes, res.gen_tokens,
                 res.wall_ms, res.resume_used))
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
    run.add_argument("image")
    run.add_argument("-o", "--out", default="", help="output path (default: workspace/svg/<slug>-<sha8>.svg)")
    run.add_argument("--mode", choices=sorted(MODES), default="icon")
    run.add_argument("--temperature", type=float, default=None)
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--inline", choices=["digest", "path", "svg"], default="digest",
                     help="digest (default): never the body; svg: include body (human debugging)")
    run.add_argument("--no-tidy", action="store_true", help="skip svg_toolkit.tidy()")
    run.add_argument("--timeout", type=float, default=timeout_s_default())
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--json", action="store_true", help="one JSON object <=1.6 KB on stdout")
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
