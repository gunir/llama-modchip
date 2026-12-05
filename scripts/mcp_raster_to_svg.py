#!/usr/bin/env python3
"""
mcp_raster_to_svg.py — MCP (Model Context Protocol) server for the
Unlimited-SVG raster->vector tracer (plan §4.1 N9, step 12).

Transport: **stdio, newline-delimited JSON-RPC 2.0** — the MCP default, so any
agent that can spawn a process can use the tracer.  Implemented directly:
**standard library only, no MCP SDK, no third-party imports** (the plan's
[3.11] rule; CI runs CPython 3.11 with numpy and nothing else installed).

Protocol surface (all of it):

    initialize                 -> protocolVersion / serverInfo / capabilities
    notifications/initialized  -> (no response; it is a notification)
    ping                       -> {}
    tools/list                 -> {"tools": [TOOL]}
    tools/call                 -> {"content":[{"type":"text","text": <envelope>}],
                                   "isError": <not ok>}
    anything else              -> JSON-RPC error -32601 (and the loop keeps serving)

Token economy (plan decision 7 + §3.1): one call returns the **path** of the
written .svg plus the <=1.5 KB structural **digest** — never the SVG body.
The body only appears if the caller explicitly asks for ``inline: "svg"``,
and even then it is capped (``MODCHIP_MCP_SVG_MAX_INLINE``, default 262144 B)
so a runaway 30 K-token trace cannot be dumped into an agent context by
accident.  Malformed JSON gets a -32700 error object, never an exception:
stdout is the protocol channel and the loop must survive a bad line.
Diagnostics therefore go to **stderr only**.

Everything heavy lives in scripts/svg_helper.py (N8), which is imported
LAZILY inside ``_helper()`` so that merely importing this module has no side
effects (no sys.path edits, no env reads, no server, no files).  The port
knob, RAM gate, lock and provenance checks are svg_helper's:
``SVG_PORT`` / ``MODCHIP_SVG_PORT`` (svg_helper.py:222) work through here
unchanged.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, Optional

# --------------------------------------------------------------- protocol ---

JSONRPC_VERSION = "2.0"

#: newest version we advertise when the client does not tell us its own
PROTOCOL_VERSION = "2025-06-18"

SERVER_NAME = "raster-to-svg"
SERVER_VERSION = "1.0"

#: what we were built against (documentation; the negotiation below is
#: structural, so a newer dated version is echoed instead of refused).
KNOWN_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
#: the oldest protocolVersion we will agree to
OLDEST_SUPPORTED_VERSION = "2024-11-05"
_VERSION_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")

METHOD_NOT_FOUND = -32601
INVALID_REQUEST = -32600
PARSE_ERROR = -32700
INTERNAL_ERROR = -32603

#: hard budget for the text content of one tools/call result.  The plan's
#: acceptance line is "<=1.6 KB of text content"; svg_helper caps its digest at
#: 1280 B precisely so this never has to be renegotiated.
MAX_ENVELOPE_BYTES = 1600

#: ceiling on an explicitly requested inline SVG body (see module docstring)
def _max_inline_bytes() -> int:
    raw = os.environ.get("MODCHIP_MCP_SVG_MAX_INLINE", "")
    try:
        return int(raw) if raw else 262144
    except ValueError:
        return 262144


#: The published schema.  gateway/tools/raster_to_svg.json (N16) carries the
#: IDENTICAL property set for clients that wire tools by hand;
#: test_svg_helper.py asserts the two never drift.
TOOL: Dict[str, Any] = {
    "name": "raster_to_svg",
    "description": (
        "Trace an image into an editable SVG file using the local "
        "Unlimited-SVG model. Returns a path + structural digest, never the "
        "SVG body. Edit the file at result.path to polish; to check the "
        "result, look at result.preview (a PNG sheet) or have a subagent "
        "describe it - never read the .svg source into context."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": (
                    "What to trace: a raster (png/jpg/webp/gif/bmp), an "
                    "http(s):// URL, an existing .svg (re-traced: simplified "
                    "hand-drawn paths), or text:<glyph> for an emoji/word "
                    "(rendered via pango). Non-raster inputs are normalised "
                    "into ${WORKSPACE_DIR}/run/inbox/ and named as `source`. "
                    "The helper pads the raster to the model's 2048x2048 "
                    "single view."),
            },
            "out_path": {
                "type": "string",
                "description": (
                    "Where to write the .svg. Default: "
                    "${WORKSPACE_DIR}/svg/<slug>-<sha8>.svg"),
            },
            "mode": {
                "type": "string",
                "enum": ["icon", "diagram", "photo"],
                "description": "Vendor sampling profile (icon/diagram greedy, photo 0.6).",
            },
            "max_tokens": {
                "type": "integer",
                "description": (
                    "Generation budget. Default 30000 (the vendor recipe); "
                    "clamped to ctx-size minus the image prefix."),
            },
            "inline": {
                "type": "string",
                "enum": ["digest", "path", "svg"],
                "description": (
                    "digest (default): path + <=1.5 KB structural digest. "
                    "path: path only. svg: also embed the body — costs "
                    "thousands of tokens, for humans only."),
            },
        },
        "required": ["image_path"],
    },
}


# ------------------------------------------------------------------ helpers --

_SVG_HELPER: Any = None            # lazy module cache (see module docstring)


def _helper() -> Any:
    """Import scripts/svg_helper.py on first use (never at import time)."""
    global _SVG_HELPER
    if _SVG_HELPER is None:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)      # side effect, but only on first call
        import svg_helper                 # noqa: E402  (N8: the whole pipeline)
        _SVG_HELPER = svg_helper
    return _SVG_HELPER


# The REAL module behind the envelope ladder, cached separately from
# _helper(): tests inject fakes through _helper(), and the <=1.6 KB guarantee
# must always be enforced by the SHIPPED svg_helper._envelope_json, never by
# whatever a caller injected.
_LADDER: Any = None


def _ladder() -> Any:
    global _LADDER
    if _LADDER is None:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)      # same tolerated side effect as _helper()
        import svg_helper                 # noqa: E402
        _LADDER = svg_helper
    return _LADDER


def _negotiate_version(requested: Any) -> str:
    """Echo the client's protocolVersion when it is a sane date-version at
    least as new as the oldest one we were built against; otherwise answer
    with our newest (MCP: a server never agrees to a version it does not
    know, and never answers a well-formed request with an error)."""
    if isinstance(requested, str) and _VERSION_RE.match(requested):
        if requested >= OLDEST_SUPPORTED_VERSION:
            return requested
    return PROTOCOL_VERSION


def _log(msg: str) -> None:
    """Diagnostics to stderr — stdout is the JSON-RPC channel."""
    sys.stderr.write("[mcp raster_to_svg] %s\n" % msg)
    sys.stderr.flush()


def _result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id,
            "error": {"code": code, "message": message}}


def _tool_error(reason: str) -> Dict[str, Any]:
    """MCP tool failure: a result (not a JSON-RPC error) with isError:true."""
    text = json.dumps({"ok": False, "error": " ".join(str(reason).split())[:400]},
                      separators=(",", ":"))
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _envelope_text(res: Any, inline: str) -> str:
    """Serialise an SvgResult into the <=MAX_ENVELOPE_BYTES text payload."""
    env: Dict[str, Any] = res.envelope(inline="svg" if inline == "svg" else "digest")
    if inline == "path":
        env.pop("digest", None)          # path-only mode: the cheapest answer
    elif inline == "svg":
        # the caller explicitly asked for the body; embed it (capped).  The
        # default ('digest') never reaches here, so the body stays on disk.
        body = ""
        try:
            with open(res.path, "r", encoding="utf-8", errors="replace") as f:
                body = f.read(_max_inline_bytes() + 1)
        except OSError:
            body = ""
        if len(body.encode("utf-8")) > _max_inline_bytes():
            body = body.encode("utf-8")[:_max_inline_bytes()].decode("utf-8", "ignore")
            env.setdefault("warnings", []).append("svg_inline_truncated")
        env["svg"] = body
    blob = json.dumps(env, separators=(",", ":"))
    if inline != "svg" and len(blob.encode("utf-8")) > MAX_ENVELOPE_BYTES:
        # MINOR 7 (MCP half): keep the promise rather than the detail, with
        # the SAME ladder the CLI uses: svg_helper._envelope_json re-tests the
        # byte length after every degradation step, REVERTS a step that did
        # not help, and ends in a minimal shape that fits by construction.
        # The old inline shrink here dropped the digest and trimmed warnings
        # and returned whatever came out WITHOUT re-testing, so a long --out
        # path could still break the documented "<=1.6 KB" cap.  Imported
        # lazily through _ladder() — the REAL module, not the mockable
        # _helper() seam (no import-time dependency, N9 rule).
        blob = _ladder()._envelope_json(env, limit=MAX_ENVELOPE_BYTES)
    return blob


# --------------------------------------------------------------- tool call ---

def call_tool(name: str, args: Optional[Dict[str, Any]] = None, *,
              helper: Any = None) -> Dict[str, Any]:
    """Run one tool and shape the answer the MCP way.

    Delegates the whole pipeline to svg_helper.raster_to_svg (N8): verify ->
    RAM gate -> flock -> vendor prep -> generate -> tidy/digest -> atomic
    write.  A server-side exception comes back as isError:true with a one-line
    reason, never as a crashed stdio loop.  ``helper`` is an injection point
    for tests; production callers use the lazy real module.
    """
    args = args or {}
    if name != TOOL["name"]:
        return _tool_error("unknown tool %r (this server offers %r)"
                           % (name, TOOL["name"]))
    image_path = args.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        return _tool_error("image_path is required and must be a non-empty string")

    inline = str(args.get("inline", "digest") or "digest")
    if inline not in ("digest", "path", "svg"):
        return _tool_error("inline must be one of digest|path|svg (got %r)" % inline)

    mode = str(args.get("mode", "icon") or "icon")
    helper = helper if helper is not None else _helper()
    max_tokens = args.get("max_tokens")
    if max_tokens is not None:
        try:
            max_tokens = int(max_tokens)
        except (TypeError, ValueError):
            return _tool_error("max_tokens must be an integer")
        if max_tokens <= 0:
            return _tool_error("max_tokens must be a positive integer")

    try:
        res = helper.raster_to_svg(
            image_path,
            str(args.get("out_path", "") or ""),
            mode=mode,
            max_tokens=max_tokens,
            inline=inline,
        )
    except Exception as exc:                       # noqa: BLE001 (never crash)
        # HelperError carries the refusal (RAM gate 75, sha 3, unknown mode 1);
        # the agent only needs the one-line reason.
        return _tool_error("%s: %s" % (type(exc).__name__, " ".join(str(exc).split())))

    try:
        text = _envelope_text(res, inline)
    except Exception as exc:                        # noqa: BLE001
        return _tool_error("envelope failed: %s" % " ".join(str(exc).split()))
    return {"content": [{"type": "text", "text": text}], "isError": not bool(res.ok)}


# ------------------------------------------------------------------ dispatch --

def handle(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One JSON-RPC request -> one response (or None for a notification)."""
    if not isinstance(req, dict):
        return _error(None, INVALID_REQUEST, "request must be a JSON object")
    method = req.get("method")
    req_id = req.get("id")
    if not isinstance(method, str) or not method:
        return _error(req_id, INVALID_REQUEST, "missing method")

    # notifications expect no answer at all (MCP: notifications/initialized,
    # notifications/cancelled, notifications/progress, ...)
    if method.startswith("notifications/"):
        return None

    params = req.get("params") or {}
    if not isinstance(params, dict):
        params = {}

    if method == "initialize":
        return _result(req_id, {
            "protocolVersion": _negotiate_version(params.get("protocolVersion")),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })
    if method == "ping":
        return _result(req_id, {})
    if method == "tools/list":
        return _result(req_id, {"tools": [TOOL]})
    if method == "tools/call":
        name = params.get("name", "")
        try:
            return _result(req_id, call_tool(name, params.get("arguments") or {}))
        except Exception as exc:                    # noqa: BLE001 last resort
            _log("tools/call crashed: %r" % (exc,))
            return _result(req_id, _tool_error("internal error: %s" % exc))
    return _error(req_id, METHOD_NOT_FOUND, "method not found: %s" % method)


def handle_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse and serve ONE stdin line.  Bad JSON -> -32700, never an exception."""
    try:
        req = json.loads(line)
    except ValueError as exc:
        return _error(None, PARSE_ERROR, "parse error: %s" % exc)
    if not isinstance(req, dict):
        return _error(None, INVALID_REQUEST, "request must be a JSON object")
    return handle(req)


# ----------------------------------------------------------------------- main --

def serve(stream: Any = None, out: Any = None) -> int:
    """Serve newline-delimited JSON-RPC until EOF.  Returns the exit code."""
    stream = stream if stream is not None else sys.stdin
    out = out if out is not None else sys.stdout
    served = 0
    while True:
        # readline(), not `for line in stream`: an MCP client sends one request
        # and waits for the answer, so the loop must act on a single line.
        try:
            line = stream.readline()
        except (EOFError, OSError):
            break
        if not line:                       # '' == EOF, None == closed pipe
            break
        line = line.strip()
        if not line:
            continue
        try:
            resp = handle_line(line)
        except Exception as exc:                    # noqa: BLE001
            # Nothing in handle_line may raise; if it ever does, say so on the
            # wire instead of dying with a broken pipe in the client.
            _log("unhandled error: %r" % (exc,))
            resp = _error(None, INTERNAL_ERROR, "internal error")
        if resp is None:                            # notification
            continue
        out.write(json.dumps(resp, separators=(",", ":")) + "\n")
        out.flush()
        served += 1
    _log("stdin closed after %d response(s)" % served)
    return 0


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--schema" in argv:      # human/doc convenience: print the published TOOL
        json.dump(TOOL, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    _log("serving MCP over stdio (tools/list -> %s)" % TOOL["name"])
    return serve()


if __name__ == "__main__":
    sys.exit(main())
