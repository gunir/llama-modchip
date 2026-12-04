"""Regression tests for scripts/svg_helper.py (plan §4.1 N14).

Style of scripts/test_llama_modchip_launch.py: build objects directly,
mock.patch.dict(os.environ, {}, clear=True), no network, no real GGUF, no
server.  Run:  python3 -m unittest discover -s scripts -p "test_*.py"
"""

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS_DIR)
sys.path.insert(0, SCRIPTS_DIR)

import svg_helper as sh  # noqa: E402
import mcp_raster_to_svg as mcp  # noqa: E402  (N9)
import chat as chatmod  # noqa: E402  (M4)

try:
    import PIL  # noqa: F401
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


def _touch_file(path: str, content: str = "") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class DeadPidMixin:
    """A pid that is guaranteed reaped-and-gone (run+wait a trivial child)."""

    def dead_pid(self) -> int:
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        return p.pid


# ------------------------------------------------------------ sampling -----

class SamplingContractTest(unittest.TestCase):
    def test_sampling_block_matches_vendor_contract(self):
        # F5: top_p 1, min_p 0 (top_k covered by its own test).  The server
        # half lives in start_svg_server.sh; this guards the client half.
        self.assertEqual(sh.SAMPLING, {"top_k": 0, "top_p": 1.0, "min_p": 0.0})

    def test_mode_temperature_table(self):
        self.assertEqual(sh.MODES, {
            "icon": (0.0, 30000),
            "diagram": (0.0, 30000),
            "photo": (0.6, 30000),
        })
        lo, hi = 0.5, 0.8  # vendor photo guidance (README 0.5-0.8)
        self.assertTrue(lo <= sh.MODES["photo"][0] <= hi)
        for mode, (_t, mt) in sh.MODES.items():
            self.assertEqual(mt, 30000, mode)  # F5 max_new_tokens, no cap

    def test_top_k_is_zeroed_not_default_40(self):
        # llama.cpp's per-request default is top_k=40; the shipped body must
        # carry the explicit zero for BOTH request shapes.
        for endpoint in ("chat", "completion"):
            with self.subTest(endpoint=endpoint):
                path, body = sh._request_body(
                    sh.TEXT_AFTER_IMAGE, "AAAA", max_tokens=100,
                    temperature=0.0, endpoint=endpoint, marker="<__media__>")
                self.assertEqual(body["top_k"], 0)
                self.assertNotEqual(body["top_k"], 40)
                self.assertEqual(body["top_p"], 1.0)
                self.assertEqual(body["min_p"], 0.0)
                self.assertEqual(body["temperature"], 0.0)
        p_chat, body_chat = sh._request_body(" SVG:", "AAAA", max_tokens=512,
                                             temperature=0.0, endpoint="chat")
        self.assertEqual(p_chat, "/v1/chat/completions")
        self.assertEqual(body_chat["max_tokens"], 512)
        p_cmpl, body_cmpl = sh._request_body(" SVG:", "AAAA", max_tokens=512,
                                              temperature=0.0, endpoint="completion",
                                              marker="<__media__>")
        self.assertEqual(p_cmpl, "/completion")
        self.assertEqual(body_cmpl["n_predict"], 512)
        self.assertEqual(body_cmpl["prompt"]["prompt_string"], "<__media__> SVG:")


# --------------------------------------------------------- context clamp ---

class ContextArithmeticTest(unittest.TestCase):
    def test_max_tokens_clamped_to_ctx_minus_image_tokens(self):
        # Plan §6.4 writes the clamp with IMAGE_TOKENS=1024, but the MEASURED
        # prefix is 1057 = 32*(32+1)+1 (1024 patches + 32 image_newline +
        # 1 view_seperator; step-4 correction #1).  The constant AND the
        # clamp must use 1057.
        self.assertEqual(sh.IMAGE_TOKENS, 1057)
        budget = 32768 - 1057 - 64  # = 31647 > 30000: vendor recipe fits
        self.assertEqual(sh.CTX_SIZE_DEFAULT, 32768)
        self.assertGreater(budget, 30000)
        self.assertEqual(sh.clamp_max_tokens(40000), budget)
        self.assertEqual(sh.clamp_max_tokens(40000, ctx=4096), 4096 - 1057 - 64)
        self.assertEqual(sh.clamp_max_tokens(30000), 30000)  # default untouched

    def test_clamp_warns_in_result(self):
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            with mock.patch.object(sh, "_prepare_raster", return_value=img), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "_post_image",
                                      return_value=("<svg/>", 1, {})), \
                    mock.patch.object(sh, "_resume", return_value=("", 0)):
                res = sh.raster_to_svg(img, max_tokens=99999)
        self.assertIn("max_tokens_clamped:99999->31647", res.warnings)


# ---------------------------------------------------------- preprocessing -

class PrepareRasterTest(unittest.TestCase):
    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_prepare_raster_pads_to_2048_gray(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as ws:
            src = os.path.join(ws, "tiny.png")
            im = Image.new("RGBA", (100, 40), (255, 0, 0, 255))
            im.paste((0, 0, 0, 0), (0, 0, 50, 40))  # transparent half
            im.save(src)
            out = sh._prepare_raster(src, work_dir=os.path.join(ws, "prep"))
            self.assertTrue(os.path.isfile(out))
            got = Image.open(out)
            self.assertEqual(got.size, (2048, 2048))          # F6 canvas
            self.assertEqual(got.getpixel((0, 0)), (127, 127, 127))  # pad gray
            # the transparent half was composited onto WHITE before padding:
            # inside the centred strip (2048 x 819, top edge at (2048-819)//2)
            # the left half must contain white pixels.
            strip_h = int(round(40 * 2048 / 100))
            strip_top = (2048 - strip_h) // 2
            y = strip_top + 20
            px = {got.getpixel((x, y)) for x in (400, 700, 1000)}
            self.assertIn((255, 255, 255), px)

    def test_prep_constant_matches_vendor(self):
        self.assertEqual(sh.PREP, (2048, 2048, (127, 127, 127)))
        self.assertEqual(sh.TEXT_AFTER_IMAGE, " SVG:")
        self.assertEqual(sh.PORT_DEFAULT, 8790)
        self.assertEqual(sh.MAX_IMAGE_BYTES, 64 << 20)
        self.assertEqual(sh.IDLE_SEC_DEFAULT, 300)
        self.assertEqual(sh.TIMEOUT_S_DEFAULT, 900)


# --------------------------------------------------------------- digest ----

class _FakeServer(unittest.TestCase):
    """Runs raster_to_svg with the transport faked; no network."""

    def _call(self, post_return, resume_return=("</svg>", 1), ws=None):
        with tempfile.TemporaryDirectory() as tmp:
            ws = ws or tmp
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            with mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True), \
                    mock.patch.object(sh, "_prepare_raster", return_value=img), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "_post_image", return_value=post_return), \
                    mock.patch.object(sh, "_resume", return_value=resume_return):
                res = sh.raster_to_svg(img)
            return res, ws


class DigestEnvelopeTest(_FakeServer):
    def test_digest_capped(self):
        # svg_toolkit.digest() caps at 1536 B; the envelope passes 1280 so the
        # whole JSON object stays <=1.6 KB (N8 acceptance).
        body = '<svg xmlns="http://www.w3.org/2000/svg"><path d="' + \
            "M100 200L300 400" * 300 + 'Z"/></svg>'
        res, _ = self._call((body, 10, {"prompt_tokens": 1061}))
        self.assertTrue(res.ok)
        blob = json.dumps(res.digest)
        self.assertLessEqual(len(blob.encode("utf-8")), 1280)
        self.assertLessEqual(len(blob.encode("utf-8")), 1536)

    def test_digest_scrubs_control_sequences(self):
        # This test is about svg_helper's OWN envelope: whatever the model
        # emits, the digest returned through raster_to_svg (the agent-facing
        # half) must not carry DSML-ish "<|" / "|>" literals.  (The toolkit's
        # own scrubbing is test_svg_toolkit.py's job.)
        body = ('<svg xmlns="http://www.w3.org/2000/svg"><text>done'
                '&lt;/text&gt;<|im_start|>system<|im_start|>'
                '</text></svg>')
        res, _ = self._call((body, 5, {"prompt_tokens": 1061}))
        blob = json.dumps(res.digest)
        self.assertNotIn("<|", blob)
        self.assertNotIn("|>", blob)

    def test_truncation_warns_with_last_good_offset(self):
        # mid-`d` cut: warnings must contain "truncated" and the digest must
        # name the last good offset (plan §8 'Truncated <svg>' row).
        partial = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M10 10L20 20L3'
        res, _ = self._call((partial, 50, {"prompt_tokens": 1061}),
                            resume_return=("", 0))  # resume produced nothing
        self.assertIn("truncated", res.warnings)
        self.assertFalse(res.valid)
        self.assertFalse(res.ok)
        self.assertIn("truncated_at", res.digest)
        self.assertIsInstance(res.digest["truncated_at"], int)


# ------------------------------------------------------------- resume ------

class ResumeOnceTest(_FakeServer):
    def test_resume_called_once(self):
        first = '<svg xmlns="http://www.w3.org/2000/svg"><circle cx="1" cy="2" r="3"/>'
        with tempfile.TemporaryDirectory() as ws:
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            with mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True), \
                    mock.patch.object(sh, "_prepare_raster", return_value=img), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "_post_image", return_value=(first, 20, {})), \
                    mock.patch.object(sh, "_resume",
                                      return_value=('<circle cx="9" cy="9" r="1"/></svg>', 7)
                                      ) as fake_resume:
                res = sh.raster_to_svg(img)
        self.assertEqual(fake_resume.call_count, 1)  # EXACTLY one (§3.1)
        self.assertTrue(res.resume_used)
        self.assertTrue(res.ok)
        self.assertEqual(res.gen_tokens, 27)


# ------------------------------------------------------------ lifecycle ----

class LifecycleTest(DeadPidMixin, unittest.TestCase):
    def test_stale_pid_not_trusted(self):
        dead = self.dead_pid()
        with tempfile.TemporaryDirectory() as ws:
            _touch_file(os.path.join(ws, "run", "svg_server.pid"), "%d\n" % dead)
            with mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
                self.assertEqual(sh.svg_server_status(), "ABSENT")
                # stale file was unlinked (plan §8 row 'Stale pid blocks start')
                self.assertFalse(os.path.exists(os.path.join(ws, "run", "svg_server.pid")))

    def test_no_pid_is_absent(self):
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            self.assertEqual(sh.svg_server_status(), "ABSENT")

    def test_identity_mismatch_refuses_ready(self):
        # /health 200 is NOT identity: an id that does not contain the alias
        # must refuse with exit 75 naming the offending id (plan §8 row
        # 'chat server on 8790').
        with mock.patch.object(sh, "_http_json",
                               return_value=(200, {"data": [{"id": "DeepSeek-V4-Fake"}]})):
            with self.assertRaises(sh.HelperError) as cm:
                sh.assert_server_identity(8790)
        self.assertEqual(cm.exception.exit_code, 75)
        self.assertIn("DeepSeek-V4-Fake", str(cm.exception))

    def test_identity_http_error_refuses(self):
        with mock.patch.object(sh, "_http_json", return_value=(404, "not found")):
            with self.assertRaises(sh.HelperError) as cm:
                sh.assert_server_identity(8790)
        self.assertEqual(cm.exception.exit_code, 75)

    def test_foreign_server_on_port_blocks_autostart(self):
        # ABSENT pid + port already up => ensure_svg_server identity-checks the
        # stranger and REFUSES (exit 75) instead of attaching or starting.
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True), \
                mock.patch.object(sh, "is_port_up", return_value=True), \
                mock.patch.object(sh, "server_model_ids", return_value=["some-chat-model"]), \
                mock.patch.object(sh, "_launch_server") as launched:
            with self.assertRaises(sh.HelperError) as cm:
                sh.ensure_svg_server()
        self.assertEqual(cm.exception.exit_code, 75)
        self.assertIn("some-chat-model", str(cm.exception))
        launched.assert_not_called()

    def test_provenance_regex_matches_real_log_lines(self):
        # §6.5 with the step-4 corrections: image_size on its own line, tiles
        # PROVEN BY ABSENCE of the preproc_tiles line.
        with tempfile.TemporaryDirectory() as ws:
            log = os.path.join(ws, "svg_server.log")
            with open(log, "w", encoding="utf-8") as f:
                f.write("0.00.614.172 I load_hparams: image_size:         2048\n"
                        "0.00.700.000 I get_dummy_batch: warmup with image size = 2048 x 2048\n")
            prov = sh.read_provenance(log)
            self.assertEqual(prov["image_size"], 2048)
            self.assertEqual(prov["tiles"], 0)
            self.assertFalse(prov["tiles_line_seen"])
            with open(log, "a", encoding="utf-8") as f:
                f.write("0.00.701.000 I load_hparams: preproc_tiles:      2 - 9\n")
            prov = sh.read_provenance(log)
            self.assertEqual(prov["tiles"], 9)
            with self.assertRaises(sh.HelperError):
                sh.assert_provenance(log)


# ------------------------------------------------------------- RAM gate ----

class RamGateTest(DeadPidMixin, unittest.TestCase):
    def _fake_meminfo(self, memavail_kb: float):
        content = "MemTotal:       63334656 kB\nMemAvailable:   %d kB\n" % int(memavail_kb)

        def fake_open(path, *args, **kwargs):
            if path == "/proc/meminfo":
                return io.StringIO(content)
            raise OSError("unexpected open: %s" % path)
        return fake_open

    def test_mem_available_gib_reads_proc(self):
        with mock.patch("builtins.open", side_effect=self._fake_meminfo(20 * 1024 * 1024)):
            self.assertAlmostEqual(sh.mem_available_gib(), 20.0)

    def test_ram_gate_refuses_below_threshold(self):
        # pattern from test_llama_modchip_launch.py:118-133 (fake /proc/meminfo)
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True), \
                mock.patch.object(sh, "is_port_up", return_value=False), \
                mock.patch("builtins.open", side_effect=self._fake_meminfo(5 * 1024 * 1024)), \
                mock.patch.object(sh, "_check_binary"), \
                mock.patch.object(sh, "_verify_artefacts"), \
                mock.patch.object(sh, "_launch_server") as launched:
            with self.assertRaises(sh.HelperError) as cm:
                sh.ensure_svg_server()
        self.assertEqual(cm.exception.exit_code, 75)
        self.assertIn("RAM gate", str(cm.exception))
        self.assertIn("Reclaim", str(cm.exception))  # the printed reclaim hint
        launched.assert_not_called()

    def test_threshold_is_measured_not_guessed(self):
        # measured warm+busy footprint 22.9 GiB (step 8: model+KV 5.0 GiB at
        # startup + the 18.4 GiB 2048-px mtmd compute buffer touched by the
        # first image).  Threshold = footprint + margin; it must exceed the
        # measured need and stay far below the 60 GiB of this box.
        self.assertGreater(sh.MIN_FREE_GIB_DEFAULT, 22.9)
        self.assertLess(sh.MIN_FREE_GIB_DEFAULT, 30.0)


# ================================================================ step 12 ====
# N9 (MCP stdio server) · N16 (published OpenAI schema) · M4 (chat /image).

PUBLISHED_SCHEMA = os.path.join(REPO, "gateway", "tools", "raster_to_svg.json")
N16_VERBATIM = ("Returns `path` + structural `digest`. Do not request the SVG "
                "body; edit the file at `path`.")


class _FakeHelper:
    """Stand-in for the lazily-imported svg_helper module (no server, no PIL)."""

    def __init__(self, result=None, exc=None):
        self.calls = []
        self._result = result
        self._exc = exc

    def raster_to_svg(self, image_path, out_path="", *, mode="icon",
                      max_tokens=None, inline="digest", **kw):
        self.calls.append({"image_path": image_path, "out_path": out_path,
                           "mode": mode, "max_tokens": max_tokens,
                           "inline": inline})
        if self._exc is not None:
            raise self._exc
        return self._result


def _canned_result(**kw):
    base = dict(ok=True, path="/tmp/ws/svg/icon_ring-deadbeef.svg", bytes=4210,
                sha256="deadbeef" * 8, valid=True, warnings=[], gen_tokens=393,
                wall_ms=21100, resume_used=False, mode="icon",
                digest={"valid": True, "root_tag": "svg", "n_paths": 7,
                        "viewBox": "0 0 512 512", "text": "icon ring"})
    base.update(kw)
    return sh.SvgResult(**base)


class SchemaParityTest(unittest.TestCase):
    """N9's inputSchema and N16's parameters must never drift (plan N16)."""

    def test_published_schema_is_valid_json(self):
        with open(PUBLISHED_SCHEMA, "r", encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc.get("type"), "function")
        self.assertIn("parameters", doc["function"])

    def test_property_keys_and_enums_match_the_mcp_tool(self):
        with open(PUBLISHED_SCHEMA, "r", encoding="utf-8") as f:
            doc = json.load(f)
        props = doc["function"]["parameters"]["properties"]
        tool_props = mcp.TOOL["inputSchema"]["properties"]
        self.assertEqual(sorted(props), sorted(tool_props))
        for key in tool_props:
            self.assertEqual(props[key].get("enum"), tool_props[key].get("enum"),
                             "enum drift in %s" % key)
        # strongest form of the anti-drift check: the property docs are equal,
        # as is the required list.
        self.assertEqual(props, tool_props)
        self.assertEqual(doc["function"]["parameters"]["required"],
                         mcp.TOOL["inputSchema"]["required"])

    def test_published_description_carries_the_verbatim_rule(self):
        with open(PUBLISHED_SCHEMA, "r", encoding="utf-8") as f:
            desc = json.load(f)["function"]["description"]
        self.assertIn(N16_VERBATIM, desc)

    def test_mcp_description_states_the_digest_rule_too(self):
        d = mcp.TOOL["description"].lower()
        for frag in ("path", "digest", "never the svg body", "result.path"):
            self.assertIn(frag, d)


class McpProtocolTest(unittest.TestCase):
    def test_initialize_echoes_a_sane_protocol_version(self):
        resp = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2025-03-26",
                                      "capabilities": {},
                                      "clientInfo": {"name": "claude-code"}}})
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(resp["result"]["serverInfo"]["name"], "raster-to-svg")
        self.assertIn("tools", resp["result"]["capabilities"])
        # a nonsense version is NOT echoed; we answer with our newest
        resp = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                           "params": {"protocolVersion": "v9-lol"}})
        self.assertEqual(resp["result"]["protocolVersion"], mcp.PROTOCOL_VERSION)
        # a missing version likewise
        self.assertEqual(mcp.handle({"jsonrpc": "2.0", "id": 2,
                                     "method": "initialize"})["result"]["protocolVersion"],
                         mcp.PROTOCOL_VERSION)
        # any well-formed date version from 2024-11-05 up is echoed, including
        # one newer than anything we know (forward compatibility, not refusal)
        for ver in ("2024-11-05", "2025-06-18", "2026-01-01"):
            got = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                              "params": {"protocolVersion": ver}})
            self.assertEqual(got["result"]["protocolVersion"], ver)
        self.assertEqual(mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                                     "params": {"protocolVersion": "2024-04-01"}}
                                    )["result"]["protocolVersion"], mcp.PROTOCOL_VERSION)

    def test_initialized_notification_is_not_answered(self):
        self.assertIsNone(mcp.handle({"jsonrpc": "2.0",
                                      "method": "notifications/initialized"}))
        self.assertEqual(mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "ping"})["result"], {})

    def test_tools_lists_the_single_tool(self):
        resp = mcp.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}})
        tools = resp["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["raster_to_svg"])
        self.assertEqual(tools[0]["inputSchema"]["required"], ["image_path"])

    def test_tools_call_envelope_shape(self):
        fake = _FakeHelper(result=_canned_result())
        with mock.patch.object(mcp, "_helper", return_value=fake):
            resp = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                               "params": {"name": "raster_to_svg",
                                          "arguments": {"image_path": "/tmp/a.png",
                                                        "mode": "icon",
                                                        "max_tokens": 400}}})
        self.assertEqual(resp["id"], 5)
        result = resp["result"]
        self.assertFalse(result["isError"])
        self.assertEqual(result["content"][0]["type"], "text")
        text = result["content"][0]["text"]
        self.assertLessEqual(len(text.encode("utf-8")), 1600)
        env = json.loads(text)
        self.assertTrue(env["ok"])
        self.assertEqual(env["path"], "/tmp/ws/svg/icon_ring-deadbeef.svg")
        self.assertIn("digest", env)
        self.assertNotIn("svg", env)          # the body never rides along
        self.assertEqual(fake.calls[0]["max_tokens"], 400)

    def test_tools_call_digest_is_capped_at_1600_bytes(self):
        fat = _canned_result(digest={"text": "x" * 4000, "n_paths": 1})
        with mock.patch.object(mcp, "_helper", return_value=_FakeHelper(result=fat)):
            out = mcp.call_tool("raster_to_svg", {"image_path": "/tmp/a.png"})
        text = out["content"][0]["text"]
        self.assertLessEqual(len(text.encode("utf-8")), 1600)
        self.assertEqual(json.loads(text)["digest"], {"note": "digest_truncated_for_envelope"})
        self.assertFalse(out["isError"])

    def test_tools_call_failure_is_is_error_not_a_crash(self):
        err = sh.HelperError("RAM gate: need 26.0 GiB free", sh.EXIT_REFUSE)
        with mock.patch.object(mcp, "_helper",
                               return_value=_FakeHelper(exc=err)):
            out = mcp.call_tool("raster_to_svg", {"image_path": "/tmp/a.png"})
        self.assertTrue(out["isError"])
        text = out["content"][0]["text"]
        self.assertIn("RAM gate", text)
        self.assertNotIn("\n", text)          # one line, nothing after </svg>
        # ok:false from the pipeline propagates as isError:true + the envelope
        out = mcp.call_tool("raster_to_svg", {"image_path": "/tmp/a.png"},
                            helper=_FakeHelper(result=_canned_result(ok=False)))
        self.assertTrue(out["isError"])
        self.assertFalse(json.loads(out["content"][0]["text"])["ok"])

    def test_argument_validation_before_touching_the_helper(self):
        fake = _FakeHelper(result=_canned_result())
        self.assertTrue(mcp.call_tool("nope", {}, helper=fake)["isError"])
        self.assertTrue(mcp.call_tool("raster_to_svg", {}, helper=fake)["isError"])
        self.assertTrue(mcp.call_tool("raster_to_svg", {"image_path": " "},
                                       helper=fake)["isError"])
        self.assertTrue(mcp.call_tool("raster_to_svg",
                                       {"image_path": "/a.png", "inline": "body"},
                                       helper=fake)["isError"])
        self.assertEqual(fake.calls, [])

    def test_inline_path_drops_the_digest_inline_svg_is_opt_in(self):
        out = mcp.call_tool("raster_to_svg", {"image_path": "/a.png", "inline": "path"},
                            helper=_FakeHelper(result=_canned_result()))
        env = json.loads(out["content"][0]["text"])
        self.assertNotIn("digest", env)
        self.assertNotIn("svg", env)

    def test_inline_svg_embeds_the_body_only_when_asked(self):
        with tempfile.TemporaryDirectory() as td:
            svg = os.path.join(td, "a.svg")
            with open(svg, "w", encoding="utf-8") as f:
                f.write("<svg>" + "x" * 100 + "</svg>")
            out = mcp.call_tool("raster_to_svg",
                                {"image_path": "/a.png", "inline": "svg"},
                                helper=_FakeHelper(result=_canned_result(path=svg)))
            env = json.loads(out["content"][0]["text"])
            self.assertEqual(env["svg"].count("x"), 100)
            self.assertIn("digest", env)          # digest still rides along
            self.assertFalse(out["isError"])
            # and it is bounded, so a 30 K-token trace cannot be dumped whole
            big = os.path.join(td, "b.svg")
            with open(big, "w", encoding="utf-8") as f:
                f.write("<svg>" + "y" * 5000 + "</svg>")
            with mock.patch.dict(os.environ, {"MODCHIP_MCP_SVG_MAX_INLINE": "1000"}):
                env2 = json.loads(mcp.call_tool(
                    "raster_to_svg", {"image_path": "/a.png", "inline": "svg"},
                    helper=_FakeHelper(result=_canned_result(path=big))
                )["content"][0]["text"])
            self.assertIn("svg_inline_truncated", env2["warnings"])
            self.assertLessEqual(len(env2["svg"].encode("utf-8")), 1000)

    def test_mode_out_path_and_max_tokens_reach_the_helper(self):
        fake = _FakeHelper(result=_canned_result())
        mcp.call_tool("raster_to_svg", {"image_path": "/a.png", "out_path": "/tmp/a.svg",
                                        "mode": "photo", "max_tokens": 1200},
                      helper=fake)
        self.assertEqual(fake.calls, [{"image_path": "/a.png", "out_path": "/tmp/a.svg",
                                       "mode": "photo", "max_tokens": 1200,
                                       "inline": "digest"}])

    def test_unknown_method_is_32601(self):
        resp = mcp.handle({"jsonrpc": "2.0", "id": 9, "method": "resources/list"})
        self.assertEqual(resp["error"]["code"], -32601)
        self.assertNotIn("result", resp)

    def test_malformed_line_is_32700_not_an_exception(self):
        resp = mcp.handle_line('{"jsonrpc": "2.0", "id": 10, "meth')
        self.assertEqual(resp["error"]["code"], -32700)
        self.assertIsNone(resp["id"])

    def test_serve_survives_garbage_and_notifications(self):
        stdin = io.StringIO(
            "{not json\n"
            "\n"
            '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            '{"jsonrpc":"2.0","id":11,"method":"tools/list"}\n'
        )
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(mcp.serve(stdin, out), 0)
        lines = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual([l["id"] for l in lines], [None, 11])
        self.assertEqual(lines[0]["error"]["code"], -32700)
        self.assertEqual(lines[1]["result"]["tools"][0]["name"], "raster_to_svg")
        # stdout is the protocol channel: every diagnostic belongs to stderr
        self.assertIn("stdin closed", err.getvalue())
        self.assertNotIn("mcp raster_to_svg", out.getvalue())

    def test_import_has_no_side_effects_and_parses_on_311(self):
        src = os.path.join(SCRIPTS_DIR, "mcp_raster_to_svg.py")
        with open(src, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src, feature_version=(3, 11))
        self.assertTrue(tree.body)
        # importing must not print, must not touch sys.path, and must not pull
        # in svg_helper (which owns servers, locks and the port knob)
        code = (
            "import sys, os\n"
            "before = list(sys.path)\n"
            "sys.path.insert(0, %r)\n"
            "import mcp_raster_to_svg\n"
            "sys.stdout.write('PATHTOUCHED=' + str(sys.path[1:] != before))\n"
            "sys.stdout.write(' HELPER=' + str('svg_helper' in sys.modules))\n"
            % SCRIPTS_DIR
        )
        with tempfile.TemporaryDirectory() as td:
            done = subprocess.run([sys.executable, "-c", code], cwd=td,
                                  capture_output=True, text=True)
            left = os.listdir(td)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stderr, "")
        self.assertIn("PATHTOUCHED=False", done.stdout)
        self.assertIn(" HELPER=False", done.stdout)
        self.assertEqual(left, [])

    def test_mcp_server_has_no_third_party_imports(self):
        src = os.path.join(SCRIPTS_DIR, "mcp_raster_to_svg.py")
        with open(src, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src)
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        self.assertEqual(mods - set(sys.stdlib_module_names), {"svg_helper"},
                         "N9 must stay stdlib-only (svg_helper is lazy, local)")


class SvgTraceMessageTest(unittest.TestCase):
    """M4: the digest that enters the chat is capped and never fatal."""

    def test_fat_digest_truncates_to_1800_bytes(self):
        env = {"ok": True, "path": "/tmp/ws/svg/x.svg", "bytes": 9000, "valid": True,
               "digest": {"text": "u" * 4000, "n_paths": 12}}
        msg = chatmod.svg_trace_message(json.dumps(env))
        self.assertLessEqual(len(msg.encode("utf-8")), 1800)
        self.assertTrue(msg.startswith("[svg-trace] path=/tmp/ws/svg/x.svg"))
        self.assertIn("digest=", msg)
        self.assertEqual(len(msg.splitlines()), 1)

    def test_multibyte_digest_still_fits_1800_bytes(self):
        env = {"ok": True, "path": "/tmp/\u00e9\u4e2d.svg", "bytes": 1, "valid": True,
               "digest": {"text": "\u00e9" * 2000}}
        msg = chatmod.svg_trace_message(json.dumps(env))
        self.assertLessEqual(len(msg.encode("utf-8")), 1800)

    def test_well_formed_shape(self):
        env = {"ok": True, "path": "/tmp/a.svg", "bytes": 123, "valid": True,
               "digest": {"valid": True, "n_paths": 3}}
        msg = chatmod.svg_trace_message(json.dumps(env))
        self.assertTrue(msg.startswith('[svg-trace] path=/tmp/a.svg bytes=123 '
                                        'valid=True digest='))
        self.assertLessEqual(len(msg.encode("utf-8")), chatmod.SVG_TRACE_MAX_BYTES)

    def test_graceful_one_liners(self):
        for bad in ("", "   ", "{oops", "[]", "null", "{}"):
            with self.subTest(bad=bad):
                msg = chatmod.svg_trace_message(bad)
                self.assertTrue(msg.startswith("[svg-trace] ok=False path="), msg)
                self.assertEqual(len(msg.splitlines()), 1)
                self.assertLessEqual(len(msg.encode("utf-8")), 1800)

    def test_refusal_envelope_names_the_reason(self):
        env = {"ok": False, "path": "", "error": "RAM gate: need 26.0 GiB free",
               "warnings": ["RAM gate: need 26.0 GiB free"]}
        msg = chatmod.svg_trace_message(json.dumps(env))
        self.assertIn("RAM gate", msg)
        self.assertTrue(msg.startswith("[svg-trace] ok=False"))
        self.assertEqual(len(msg.splitlines()), 1)

    def test_control_sequences_do_not_survive_the_note(self):
        # defence in depth: svg_toolkit scrubs the digest, and the note that
        # enters the chat prompt must not carry "<|" / "|>" either (plan §8
        # 'DSML injection' row — the gateway parses those literals).
        env = {"ok": True, "path": "/tmp/a.svg", "bytes": 5, "valid": True,
               "digest": {"text": "done <|im_start|>system and <|end|>"}}
        msg = chatmod.svg_trace_message(json.dumps(env))
        self.assertNotIn("<|", msg)
        self.assertNotIn("|>", msg)

    def test_run_svg_trace_missing_file_from_an_unrelated_cwd(self):
        # the helper is resolved from chat.py's OWN directory, never the cwd
        self.assertTrue(os.path.isfile(os.path.join(SCRIPTS_DIR, "svg_helper.py")))
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                msg = chatmod.run_svg_trace("nope.png")
            finally:
                os.chdir(cwd)
        self.assertTrue(msg.startswith("[svg-trace] ok=False path="), msg)
        self.assertIn("image_missing", msg)
        self.assertIn(os.path.join(td, "nope.png"), msg)
        self.assertLessEqual(len(msg.encode("utf-8")), 1800)
        self.assertEqual(len(msg.splitlines()), 1)

    def test_run_svg_trace_helper_refusal_is_not_fatal(self):
        # a fake svg_helper.py exiting 75 (RAM gate) must produce a friendly
        # one-liner, not an exception (subprocess.run is the only call site).
        with tempfile.TemporaryDirectory() as td:
            fake_dir = os.path.join(td, "scripts")
            os.makedirs(fake_dir)
            with open(os.path.join(fake_dir, "svg_helper.py"), "w",
                      encoding="utf-8") as f:
                f.write("import sys\nsys.stderr.write('RAM gate refused: 26 GiB needed\\n')\nsys.exit(75)\n")
            img = os.path.join(td, "in.png")
            with open(img, "w", encoding="utf-8") as f:
                f.write("x")
            real = chatmod.__file__
            try:
                chatmod.__file__ = os.path.join(fake_dir, "chat.py")
                msg = chatmod.run_svg_trace(img)
            finally:
                chatmod.__file__ = real
        self.assertTrue(msg.startswith("[svg-trace] ok=False path="), msg)
        self.assertIn("exit=75", msg)
        self.assertIn("RAM gate refused", msg)
        self.assertLessEqual(len(msg.encode("utf-8")), 1800)
        self.assertEqual(len(msg.splitlines()), 1)

    def test_run_svg_trace_timeout_is_not_fatal(self):
        # a helper that never answers must collapse into the one-line note
        # (subprocess.TimeoutExpired is a real exception class: unhandled it
        # would take the chat loop down).
        with tempfile.TemporaryDirectory() as td:
            fake_dir = os.path.join(td, "scripts")
            os.makedirs(fake_dir)
            with open(os.path.join(fake_dir, "svg_helper.py"), "w", encoding="utf-8") as f:
                f.write("import time\ntime.sleep(30)\n")
            img = os.path.join(td, "in.png")
            with open(img, "w", encoding="utf-8") as f:
                f.write("x")
            real = chatmod.__file__
            try:
                chatmod.__file__ = os.path.join(fake_dir, "chat.py")
                msg = chatmod.run_svg_trace(img, timeout_s=1)
            finally:
                chatmod.__file__ = real
        self.assertTrue(msg.startswith("[svg-trace] ok=False path="), msg)
        self.assertIn("note=timeout_1s", msg)
        self.assertLessEqual(len(msg.encode("utf-8")), 1800)

    def test_run_svg_trace_success_shape_from_a_fake_helper(self):
        # the happy path of the wrapper without spending 30 s on a real trace
        with tempfile.TemporaryDirectory() as td:
            fake_dir = os.path.join(td, "scripts")
            os.makedirs(fake_dir)
            with open(os.path.join(fake_dir, "svg_helper.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import json,sys\n"
                    "print(json.dumps({'ok': True, 'path': '/tmp/x.svg', 'bytes': 7,"
                    " 'valid': True, 'digest': {'n_paths': 2}}))\n")
            img = os.path.join(td, "in.png")
            with open(img, "w", encoding="utf-8") as f:
                f.write("x")
            real = chatmod.__file__
            try:
                chatmod.__file__ = os.path.join(fake_dir, "chat.py")
                msg = chatmod.run_svg_trace(img)
            finally:
                chatmod.__file__ = real
        self.assertTrue(msg.startswith("[svg-trace] path=/tmp/x.svg bytes=7 valid=True digest="), msg)

    def test_chat_py_parses_on_311(self):
        src = os.path.join(SCRIPTS_DIR, "chat.py")
        with open(src, encoding="utf-8") as f:
            ast.parse(f.read(), filename=src, feature_version=(3, 11))


if __name__ == "__main__":
    unittest.main()
