"""Regression tests for scripts/svg_helper.py (plan §4.1 N14).

Style of scripts/test_llama_modchip_launch.py: build objects directly,
mock.patch.dict(os.environ, {}, clear=True), no network, no real GGUF, no
server.  Run:  python3 -m unittest discover -s scripts -p "test_*.py"
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import svg_helper as sh  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
