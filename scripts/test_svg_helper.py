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
import shutil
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

#: svg_helper shells out to rsvg-convert for .svg/text: inputs and for the
#: preview PNG; tests that need a renderer skip when the box has none.
HAVE_RSVG = shutil.which("rsvg-convert") is not None

#: MEASURED, not transcribed: VmHWM (== peak VmRSS) of the svg server process
#: during one real `./modchip svg run` of a corpus raster on the pinned engine
#: (llama.cpp 017c3a785 / b12981 + patches/upstream/unlimited-svg-mtmd-v2.patch,
#: portable -march=skylake-avx512 -mavx512vbmi -mavx512vnni, GGML_NATIVE=OFF),
#: /proc/<pid>/status sampled at 0.25 s: 5.20 GiB after the mlocked load, then
#: 11,779,188 kB once the first image request touched the 6436 MiB 2048-px mtmd
#: compute buffer.  The RAM-gate tests derive their expectations from THIS
#: number, so changing the measurement means changing this constant, and every
#: gate assertion moves with it (plan §7 step 8, "measured, not guessed").
MEASURED_WARM_BUSY_KB = 11779188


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


def _rgb_set(img):
    """The set of RGB triples in an image (no getdata(): deprecated in Pillow 13)."""
    raw = img.convert("RGB").tobytes()
    return set(zip(raw[0::3], raw[1::3], raw[2::3]))


class PrepareResamplePolicyTest(unittest.TestCase):
    """The ``resample`` axis of the prepare step: the detector, the policy and
    the bytes it produces.  Everything here is lazy-PIL: the module itself must
    import without Pillow (test_svg_helper_imports_are_stdlib_only)."""

    @staticmethod
    def _block_png(path, sprite=8, block=16):
        """Deterministic flat-colour block art: an 8x8 sprite NEAREST-upscaled by
        ``block`` (the corpus situation: pixel art on a known grid)."""
        from PIL import Image
        art = Image.new("RGB", (sprite, sprite))
        px = art.load()
        for y in range(sprite):
            for x in range(sprite):
                px[x, y] = ((x * 37) % 256, (y * 71) % 256, ((x + y) * 53) % 256)
        big = art.resize((sprite * block, sprite * block), Image.Resampling.NEAREST)
        big.save(path)
        return big.size

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_detector_fires_on_exact_block_grid(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "blocks.png")
            self._block_png(p, sprite=8, block=16)
            rgb = Image.open(p).convert("RGB")
            self.assertEqual(sh.detect_block_grid(rgb), 4)   # smallest match wins
            self.assertEqual(sh.block_grid_scales(rgb), [4, 8, 16])
            self.assertEqual(sh.block_grid_scales(rgb, candidates=(16, 32)), [16])
            # 512-px canvas, 32-px blocks: the corpus pixel_icon_32 situation
            self.assertEqual(sh.block_grid_scales(rgb, candidates=(8, 16, 32)),
                             [8, 16])

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_detector_refuses_the_same_art_upscaled_with_bicubic(self):
        """THE falsifiability test: same sprite, same size, BICUBIC upscale.
        The ramps along every block edge make the round trip non-exact, so the
        predicate must say "not block art"."""
        from PIL import Image
        art = Image.new("RGB", (8, 8))
        px = art.load()
        for y in range(8):
            for x in range(8):
                px[x, y] = ((x * 37) % 256, (y * 71) % 256, ((x + y) * 53) % 256)
        ramped = art.resize((128, 128), Image.Resampling.BICUBIC)
        self.assertIsNone(sh.detect_block_grid(ramped))
        self.assertEqual(sh.block_grid_scales(ramped), [])
        # and it is genuinely the ramps, not the size: the NEAREST twin fires
        self.assertEqual(sh.detect_block_grid(
            art.resize((128, 128), Image.Resampling.NEAREST)), 4)

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_detector_refuses_noise(self):
        from PIL import Image
        rng = __import__("random").Random(1234)          # seeded, not wall clock
        im = Image.new("RGB", (64, 64))
        px = im.load()
        for y in range(64):
            for x in range(64):
                px[x, y] = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        self.assertIsNone(sh.detect_block_grid(im))

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_detector_refuses_block_art_with_a_one_pixel_border(self):
        """A 1-px off-grid border is exactly the detail NEAREST cannot carry:
        the sample point skips it, so the source is NOT on the grid."""
        from PIL import Image
        art = Image.new("RGB", (8, 8), (10, 120, 200))
        big = art.resize((64, 64), Image.Resampling.NEAREST)
        self.assertEqual(sh.detect_block_grid(big), 4)
        big.paste((255, 0, 0), (0, 0, 64, 1))              # 1-px top border
        self.assertIsNone(sh.detect_block_grid(big))

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_prepare_raster_resample_nearest_bytes_are_pinned(self):
        """``resample='nearest'`` produces the documented raster: the 16 block
        colours and NOTHING else (bicubic would add a ramp of intermediates),
        plus the byte-exact sha256 of the prepared PNG."""
        import hashlib
        from PIL import Image
        # MEASURED with Pillow 13.0.0 (this host); regenerate deliberately.
        pinned = "704b4046129dd5406dae7f0e61765fe83662198067bf9c9d6f209c38fa3cdee6"
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "blocks.png")
            self._block_png(src, sprite=8, block=16)
            out = sh._prepare_raster(src, work_dir=os.path.join(td, "prep"),
                                     resample="nearest")
            got = Image.open(out)
            self.assertEqual(got.size, (2048, 2048))
            colours = _rgb_set(got)
            art = {(x * 37 % 256, y * 71 % 256, (x + y) * 53 % 256)
                   for x in range(8) for y in range(8)}
            self.assertTrue(colours.issubset(art | {(127, 127, 127)}),
                            "nearest leaked interpolated colours: %d extra"
                            % len(colours - art - {(127, 127, 127)}))
            digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
            if Image.__version__.split(".")[0] == "13":
                self.assertEqual(digest, pinned)
            # and the explicit filter differs from the vendor default, which is
            # the whole point of the knob
            bic = sh._prepare_raster(src, work_dir=os.path.join(td, "prep"),
                                     resample="bicubic")
            self.assertNotEqual(digest,
                                hashlib.sha256(open(bic, "rb").read()).hexdigest())
            self.assertGreater(len(_rgb_set(Image.open(bic))), len(colours))

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_auto_picks_nearest_for_block_art_and_bicubic_otherwise(self):
        import hashlib
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            blocks = os.path.join(td, "blocks.png")
            self._block_png(blocks, sprite=8, block=16)
            ramped = os.path.join(td, "ramped.png")
            art = Image.new("RGB", (8, 8))
            px = art.load()
            for y in range(8):
                for x in range(8):
                    px[x, y] = ((x * 37) % 256, (y * 71) % 256, ((x + y) * 53) % 256)
            art.resize((128, 128), Image.Resampling.BICUBIC).save(ramped)  # ramps
            prep = os.path.join(td, "prep")

            def sha(path, **kw):
                return hashlib.sha256(open(sh._prepare_raster(path, work_dir=prep,
                                                               **kw), "rb").read()).hexdigest()
            self.assertEqual(sha(blocks, resample="auto"), sha(blocks, resample="nearest"))
            self.assertNotEqual(sha(blocks, resample="auto"),
                                sha(blocks, resample="bicubic"))
            self.assertEqual(sha(ramped, resample="auto"), sha(ramped, resample="bicubic"))

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_the_shipped_default_is_the_untouched_vendor_path(self):
        """No env, no argument == the old ``ImageOps.pad(rgb, ..., color=...)``
        call, even for a source the detector WOULD flag: the default is
        bicubic, so nobody's artefacts move unless they ask."""
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "blocks.png")
            self._block_png(src, sprite=8, block=16)
            prep = os.path.join(td, "prep")

            def sha(**kw):
                with mock.patch.dict(os.environ, {}, clear=True):
                    p = sh._prepare_raster(src, work_dir=prep, **kw)
                    return hashlib.sha256(open(p, "rb").read()).hexdigest()
            self.assertEqual(sh.prep_resample(), "bicubic")
            self.assertEqual(sha(), sha(resample="bicubic"))
            self.assertNotEqual(sha(), sha(resample="nearest"))
            with mock.patch.dict(os.environ, {"MODCHIP_SVG_PREP_RESAMPLE": "auto"}):
                auto = hashlib.sha256(open(sh._prepare_raster(src, work_dir=prep),
                                           "rb").read()).hexdigest()
            self.assertNotEqual(auto, sha())     # opt-in changes block art only

    def test_resample_policy_is_validated(self):
        # explicit argument
        for bad in ("bicube", "NEAREST-ISH", "", "auto-"):
            with self.assertRaises(sh.HelperError):
                sh._resample_name(bad)
        self.assertEqual(sh._resample_name("Nearest"), "nearest")
        self.assertEqual(sh._resample_name("auto"), "auto")
        # environment
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(sh.prep_resample(), sh.PREP_RESAMPLE_DEFAULT)
        with mock.patch.dict(os.environ, {"MODCHIP_SVG_PREP_RESAMPLE": "lanczos"}):
            self.assertEqual(sh.prep_resample(), "lanczos")
        with mock.patch.dict(os.environ, {"MODCHIP_SVG_PREP_RESAMPLE": "bicube"}):
            with self.assertRaises(sh.HelperError) as cm:
                sh.prep_resample()
            self.assertEqual(cm.exception.exit_code, sh.EXIT_REFUSE)
            self.assertIn("MODCHIP_SVG_PREP_RESAMPLE", str(cm.exception))
        # and _prepare_raster refuses through the policy, before touching PIL
        with mock.patch.dict(os.environ, {"MODCHIP_SVG_PREP_RESAMPLE": "nope"}):
            with self.assertRaises(sh.HelperError):
                sh._prepare_raster("/nonexistent.png", work_dir="/nonexistent")
        self.assertEqual(sorted(sh.PREP_RESAMPLE_CHOICES),
                         sorted(["auto", "bicubic", "bilinear", "lanczos",
                                 "nearest", "box"]))

    def test_svg_helper_imports_stay_stdlib_only(self):
        """The module must import on a box with no PIL and no numpy: every PIL
        use is inside a function (``detect_block_grid`` included)."""
        src = os.path.join(SCRIPTS_DIR, "svg_helper.py")
        with open(src, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src, feature_version=(3, 11))
        top = set()
        for node in tree.body:                      # module scope ONLY
            if isinstance(node, ast.Import):
                top.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top.add(node.module.split(".")[0])
        self.assertEqual(top - set(sys.stdlib_module_names) - {"svg_toolkit"}, set(),
                         "svg_helper grew a non-stdlib module-scope import: %s"
                         % sorted(top - set(sys.stdlib_module_names)))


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
                # preview off: these tests are about the pipeline, and the
                # preview renderer is an external binary (see InputContractTest)
                res = sh.raster_to_svg(img, preview="off")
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

    def test_min_free_covers_warm_plus_busy_measured_footprint_11_23_GiB_at_the_2048_view(self):
        # THE POINT OF THIS TEST: the floor is derived from a real measurement,
        # so it is re-derived here from the raw VmHWM of that run, in kB.
        # `./modchip svg run` of a corpus raster on the pinned engine
        # (llama.cpp 017c3a785 / b12981 + unlimited-svg-mtmd-v2.patch, whose
        # f16 rel-pos mask shrank the 2048-px mtmd compute buffer from
        # 18868 MiB to 6436 MiB): 5.20 GiB resident after the mlocked load,
        # VmRSS == VmHWM == 11,779,188 kB once the first image request touched
        # the graph.  Threshold = footprint + margin: it must EXCEED the
        # measured need, and it must not drift far above it either (an
        # over-sized floor hides a regrown graph).
        measured_gib = MEASURED_WARM_BUSY_KB / 1024.0 / 1024.0
        self.assertAlmostEqual(measured_gib, 11.2335, places=4)
        self.assertGreater(sh.MIN_FREE_GIB_DEFAULT, measured_gib)
        self.assertLessEqual(sh.MIN_FREE_GIB_DEFAULT, measured_gib * 1.20)
        self.assertLess(sh.MIN_FREE_GIB_DEFAULT, 30.0)   # far below this 60 GiB box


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

    def test_schemas_advertise_every_input_form(self):
        # `run <input>` normalises all of these (svg_helper.resolve_input).  A
        # client that is not told keeps doing the download/rasterise dance by
        # hand — which is the token cost this whole surface exists to remove.
        forms = ("http(s)://", ".svg", "text:<glyph>")
        with open(PUBLISHED_SCHEMA, "r", encoding="utf-8") as f:
            doc = json.load(f)
        texts = [doc["function"]["parameters"]["properties"]["image_path"]["description"],
                 mcp.TOOL["inputSchema"]["properties"]["image_path"]["description"]]
        for text in texts:
            for form in forms:
                self.assertIn(form, text)
        # and the look-at-the-PNG rule, on both sides
        self.assertIn("preview", doc["function"]["description"])
        self.assertIn("result.preview", mcp.TOOL["description"])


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
        err = sh.HelperError("RAM gate: need 13.0 GiB free", sh.EXIT_REFUSE)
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
        env = {"ok": False, "path": "", "error": "RAM gate: need 13.0 GiB free",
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


# ============================================================ review fixes ===
# Tests for the reviewed defect list on this branch: BLOCKER 1 (prepared-name
# collision), BLOCKER 2 / MAJOR 2 (provenance window + bounded log read),
# MAJOR 1 (prepared rasters are deleted), MAJOR 5 (request-time RAM gate),
# MINOR 3 (silent usage), MINOR 5 (lock_held ignore_self), MINOR 7 (envelope
# cap re-tested after every degradation step).

def _log_1024_block() -> str:
    """A degraded (unpatched / SVG_MMPROJ= experiment) session's hparams block:
    image_size 1024 AND the preproc_tiles line, which mtmd-model.cpp:1410-1413
    prints only when max_tiles > 0."""
    return ("0.00.100.000 I load_hparams: image_size:         1024\n"
            "0.00.100.100 I load_hparams: preproc_tiles:      2 - 9\n")


def _log_2048_block() -> str:
    """The shipped path: image_size 2048 and NO preproc_tiles line (tiles 0 is
    proven by that absence)."""
    return ("0.00.200.000 I load_hparams: image_size:         2048\n"
            "0.00.200.100 I get_dummy_batch: warmup with image size = 2048 x 2048\n")


class ProvenanceWindowTest(unittest.TestCase):
    """BLOCKER 2: `preproc_tiles:` is only believed AFTER the last
    `image_size:` line, i.e. within the session that is running now."""

    def _log(self, text: str) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False,
                                         encoding="utf-8") as f:
            f.write(text)
            return f.name

    def test_old_tiles_line_does_not_refuse_a_2048_session(self):
        # the exact reproduction from the review: a 1024/tiled session in the
        # SAME appended log, then a clean 2048 session.
        log = self._log(_log_1024_block() + _log_2048_block())
        try:
            prov = sh.read_provenance(log)
            self.assertEqual(prov["image_size"], 2048)
            self.assertEqual(prov["tiles"], 0)
            self.assertFalse(prov["tiles_line_seen"])
            self.assertEqual(sh.assert_provenance(log)["tiles"], 0)  # must NOT raise
        finally:
            os.unlink(log)

    def test_tiles_line_after_the_last_image_size_is_believed(self):
        # the guard must stay armed for the CURRENT session: image_size then
        # preproc_tiles come from one contiguous hparams block, in that order.
        log = self._log(_log_2048_block() + _log_1024_block())
        try:
            prov = sh.read_provenance(log)
            self.assertEqual(prov["image_size"], 1024)
            self.assertEqual(prov["tiles"], 9)
            with self.assertRaises(sh.HelperError) as cm:
                sh.assert_provenance(log)
            self.assertEqual(cm.exception.exit_code, 75)
        finally:
            os.unlink(log)

    def test_tiles_on_the_image_size_line_window(self):
        # a tiles line BEFORE the last image_size line is history, even when a
        # later session prints nothing else (2048 last -> tiles 0).
        log = self._log(_log_1024_block() + "noise\n" + _log_2048_block() + "noise\n")
        try:
            self.assertEqual(sh.read_provenance(log)["tiles"], 0)
        finally:
            os.unlink(log)

    def test_bounded_read_falls_back_to_the_head(self):
        # MAJOR 2: the parse reads a bounded window, not the file.  A session
        # whose log outgrew the window keeps its hparams block at the HEAD
        # (the log was rotated at launch), and must still read 2048/tiles 0.
        big = "0.00.300.000 D decode: ....................................\n" * 40000
        self.assertGreater(len(big), 2 * sh.LOG_TAIL_BYTES_DEFAULT)
        log = self._log(_log_2048_block() + big)
        try:
            prov = sh.read_provenance(log)
            self.assertEqual(prov["image_size"], 2048)
            self.assertEqual(prov["tiles"], 0)
            sh.assert_provenance(log)
        finally:
            os.unlink(log)

    def test_tail_window_wins_over_a_stale_head(self):
        # and the newest session still wins: 1024/tiled AFTER a 2048 block and
        # after the noise must refuse (the head is never preferred when the
        # tail answers).
        big = "0.00.300.000 D decode: ....................................\n" * 40000
        log = self._log(_log_2048_block() + big + _log_1024_block())
        try:
            prov = sh.read_provenance(log)
            self.assertEqual(prov["image_size"], 1024)
            self.assertEqual(prov["tiles"], 9)
            with self.assertRaises(sh.HelperError):
                sh.assert_provenance(log)
        finally:
            os.unlink(log)

    def test_missing_log_is_not_an_error(self):
        prov = sh.read_provenance(os.path.join(tempfile.gettempdir(), "no-such-svg.log"))
        self.assertEqual(prov, {"image_size": None, "tiles": 0, "tiles_line_seen": False})


class LogRotationTest(unittest.TestCase):
    """BLOCKER 2 / MAJOR 2: a fresh launch bounds the log (single generation)."""

    def test_launch_rotates_the_old_log_to_1(self):
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            os.makedirs(os.path.join(ws, "logs"))
            log = sh.log_path()
            with open(log, "w", encoding="utf-8") as f:
                f.write(_log_1024_block())
            sh._rotate_log()
            self.assertFalse(os.path.exists(log))          # fresh for the new session
            with open(log + ".1", encoding="utf-8") as f:
                self.assertIn("preproc_tiles", f.read())   # one generation kept
            # a second rotation replaces .1 (never .2, .3, ...)
            with open(log, "w", encoding="utf-8") as f:
                f.write("session two noise\n")
            sh._rotate_log()
            with open(log + ".1", encoding="utf-8") as f:
                self.assertEqual(f.read(), "session two noise\n")
            self.assertEqual(sorted(os.listdir(os.path.join(ws, "logs"))),
                             ["svg_server.log.1"])

    def test_missing_log_rotates_to_nothing(self):
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            sh._rotate_log()   # must not raise
            self.assertFalse(os.path.exists(sh.log_path() + ".1"))


class PreparedNameTest(unittest.TestCase):
    """BLOCKER 1: the prepared raster is named per (abspath, size, mtime)."""

    def _touch_png(self, dirpath: str, name: str, payload: bytes) -> str:
        os.makedirs(dirpath, exist_ok=True)
        p = os.path.join(dirpath, name)
        with open(p, "wb") as f:
            f.write(payload)
        return p

    def test_tag_is_unique_per_abspath_size_mtime(self):
        with tempfile.TemporaryDirectory() as td:
            a = self._touch_png(os.path.join(td, "a"), "logo.png", b"one")
            b = self._touch_png(os.path.join(td, "b"), "logo.png", b"two")
            self.assertEqual(os.path.basename(a), os.path.basename(b))
            self.assertNotEqual(sh.prepared_tag(a), sh.prepared_tag(b))
            # same file, unchanged -> same tag (and the same file, resized ->
            # a different tag)
            self.assertEqual(sh.prepared_tag(a), sh.prepared_tag(a))
            with open(a, "wb") as f:
                f.write(b"one-two-three")
            self.assertNotEqual(sh.prepared_tag(a), sh.prepared_tag(b))

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_two_same_basename_files_get_different_paths(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            prep = os.path.join(td, "prep")
            paths = []
            for i, sub in enumerate(("a", "b")):
                src = self._touch_png(os.path.join(td, sub), "logo.png", b"x" * (i + 1))
                im = Image.new("RGB", (64, 64), (i * 40, 0, 0))
                im.save(src)
                paths.append(sh._prepare_raster(src, work_dir=prep))
            self.assertNotEqual(paths[0], paths[1])
            self.assertTrue(all(os.path.isfile(p) for p in paths))
            # the reviewer's assertion, in one line:
            self.assertNotEqual(os.path.abspath(paths[0]), os.path.abspath(paths[1]))

    def test_prepare_runs_under_the_request_lock(self):
        # BLOCKER 1's second half: the prepare itself must be serialised, not
        # just uniquely named (a name collision is also a write race).
        seen = {}
        real_held = sh.lock_held

        def spy_prepare(path, *, work_dir):
            seen["lock_held"] = real_held()
            seen["exists"] = os.path.isfile(path)
            return path

        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            with mock.patch.object(sh, "_prepare_raster", side_effect=spy_prepare), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "request_ram_gate"), \
                    mock.patch.object(sh, "_post_image",
                                      return_value=("<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>", 1, {})):
                res = sh.raster_to_svg(img)
        self.assertTrue(seen.get("lock_held"), "prepared outside the single-flight lock")
        self.assertTrue(seen.get("exists"))
        self.assertTrue(res.ok)

    def test_prepared_raster_is_deleted(self):
        # MAJOR 1: run/prepared/ must not accumulate 11 MB rasters.
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            made = os.path.join(sh.prepared_dir(), "in-2048-deadbeef.png")

            def fake_prepare(path, *, work_dir):
                os.makedirs(work_dir, exist_ok=True)
                with open(made, "wb") as f:
                    f.write(b"png")
                return made

            with mock.patch.object(sh, "_prepare_raster", side_effect=fake_prepare), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "request_ram_gate"), \
                    mock.patch.object(sh, "_post_image",
                                      return_value=("<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>", 1, {})):
                res = sh.raster_to_svg(img)
            self.assertTrue(res.ok)
            self.assertFalse(os.path.exists(made), "prepared raster left behind")
            self.assertTrue(os.path.isfile(img), "the CALLER'S file must survive")
            self.assertEqual(os.listdir(sh.prepared_dir()), [])

    def test_prepared_raster_is_deleted_when_the_stream_fails(self):
        # the unlink lives in a finally: an aborted trace must not leak it
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            made = os.path.join(sh.prepared_dir(), "in-2048-cafebabes.png")

            def fake_prepare(path, *, work_dir):
                os.makedirs(work_dir, exist_ok=True)
                with open(made, "wb") as f:
                    f.write(b"png")
                return made

            with mock.patch.object(sh, "_prepare_raster", side_effect=fake_prepare), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "request_ram_gate"), \
                    mock.patch.object(sh, "_post_image", side_effect=sh.StreamAbort("x")):
                res = sh.raster_to_svg(img)
            self.assertFalse(os.path.exists(made))
            self.assertFalse(res.ok)


class RequestRamGateTest(unittest.TestCase):
    """MAJOR 5: the RAM floor is re-checked before the FIRST POST, because the
    2048-px mtmd compute buffer (6436 MiB measured on the pinned engine) is
    touched there, not at `svg start`."""

    def _meminfo(self, memavail_kb: int):
        content = ("MemTotal:       63334656 kB\n"
                   "MemAvailable:   %d kB\n" % memavail_kb)
        real_open = open

        def fake_open(path, *args, **kwargs):
            if path == "/proc/meminfo":
                return io.StringIO(content)
            return real_open(path, *args, **kwargs)
        return fake_open

    def test_constant_names_the_measured_graph(self):
        # 6436.22 MiB is the `mtmd_context: CPU compute buffer size` line the
        # patched engine prints at the 2048 view (017c3a785/b12981 +
        # unlimited-svg-mtmd-v2.patch) = 6.285 GiB
        self.assertAlmostEqual(6436.22 / 1024.0, 6.2854, places=3)
        self.assertGreaterEqual(sh.REQUEST_GRAPH_GIB_DEFAULT, 6436.22 / 1024.0)
        # ...but only just above it: a floor grown past 1.2x the measured
        # graph would refuse warm servers and hide a regrown graph.
        self.assertLessEqual(sh.REQUEST_GRAPH_GIB_DEFAULT, 6436.22 / 1024.0 * 1.2)
        self.assertLess(sh.REQUEST_GRAPH_GIB_DEFAULT, 8.0)
        self.assertEqual(sh.min_request_free_gib(), sh.REQUEST_GRAPH_GIB_DEFAULT)
        with mock.patch.dict(os.environ, {"MODCHIP_SVG_MIN_FREE_GIB_REQUEST": "7"}):
            self.assertEqual(sh.min_request_free_gib(), 7.0)

    def _run(self, ws, mem_gib, rss=None, env=None):
        post = mock.Mock(return_value=("<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>",
                                       1, {"prompt_tokens": 1061}))
        img = _touch_file(os.path.join(ws, "in.png"), "x")
        environ = {"WORKSPACE_DIR": ws}
        environ.update(env or {})
        patches = [
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch.object(sh, "_prepare_raster", return_value=img),
            mock.patch.object(sh, "ensure_svg_server", return_value="READY"),
            mock.patch.object(sh, "_post_image", post),
            mock.patch.object(sh, "_server_rss_gib", return_value=rss),
            mock.patch("builtins.open", side_effect=self._meminfo(int(mem_gib * 1024 * 1024))),
        ]
        for p in patches:
            p.start()
        try:
            err = None
            try:
                sh.raster_to_svg(img)
            except sh.HelperError as exc:
                err = exc
        finally:
            for p in patches:
                p.stop()
        return err, post

    def test_request_time_refusal_below_the_graph_size(self):
        with tempfile.TemporaryDirectory() as ws:
            err, post = self._run(ws, mem_gib=5.0, rss=4.9)
            self.assertIsNotNone(err, "a 5 GiB-free box must refuse the request")
            self.assertEqual(err.exit_code, 75)
            self.assertIn("RAM gate", str(err))
            self.assertIn("6436", str(err))      # what would be allocated
            self.assertIn("Reclaim", str(err))    # the reclaim hint
            post.assert_not_called()              # refused BEFORE the first POST
            self.assertFalse(sh.lock_held(), "the single-flight lock was leaked")

    def test_request_time_pass_above_the_floor(self):
        with tempfile.TemporaryDirectory() as ws:
            err, post = self._run(ws, mem_gib=8.0, rss=4.9)
            self.assertIsNone(err)
            post.assert_called_once()

    def test_graph_already_resident_does_not_refuse(self):
        # warm server: MemAvailable is low BECAUSE the graph is already up;
        # refusing here would be a lie, so RSS decides.  rss = the measured
        # warm VmHWM (11.23 GiB), mem = what is left on the box afterwards.
        with tempfile.TemporaryDirectory() as ws:
            err, post = self._run(ws, mem_gib=5.0, rss=MEASURED_WARM_BUSY_KB / 1024.0 / 1024.0)
            self.assertIsNone(err)
            post.assert_called_once()

    def test_env_override_disables_the_request_gate(self):
        with tempfile.TemporaryDirectory() as ws:
            err, post = self._run(ws, mem_gib=1.0, rss=None,
                                  env={"MODCHIP_SVG_MIN_FREE_GIB_REQUEST": "0"})
            self.assertIsNone(err)
            post.assert_called_once()

    def test_residency_test_uses_the_graph_size_not_the_floor(self):
        # warm server (RSS = the measured 11.23 GiB) + an operator who RAISES
        # the floor: the
        # graph is provably already mapped, so the request must go through.
        # (Comparing RSS against the overridable floor would refuse here —
        # exactly the false alarm this test guards.)
        with tempfile.TemporaryDirectory() as ws:
            err, post = self._run(ws, mem_gib=8.0, rss=MEASURED_WARM_BUSY_KB / 1024.0 / 1024.0,
                                  env={"MODCHIP_SVG_MIN_FREE_GIB_REQUEST": "60"})
            self.assertIsNone(err)
            post.assert_called_once()

    def test_cold_server_still_refuses_against_a_raised_floor(self):
        # cold server (RSS 5.20 GiB = model + KV only, measured right after the
        # mlocked load): the buffer is
        # still unallocated, so the raised floor applies.
        with tempfile.TemporaryDirectory() as ws:
            err, post = self._run(ws, mem_gib=8.0, rss=5.2,
                                  env={"MODCHIP_SVG_MIN_FREE_GIB_REQUEST": "60"})
            self.assertIsNotNone(err)
            self.assertEqual(err.exit_code, 75)
            post.assert_not_called()


class NoPromptTokensWarningTest(unittest.TestCase):
    """MINOR 3: a server that stops reporting usage must not silence the guard."""

    def test_missing_prompt_tokens_is_reported(self):
        w: list = []
        sh._check_prefix_tokens({}, w)
        self.assertEqual(w, ["no_prompt_tokens_reported"])
        w2: list = []
        sh._check_prefix_tokens({"completion_tokens": 5}, w2)
        self.assertEqual(w2, ["no_prompt_tokens_reported"])

    def test_reported_prompt_tokens_behave_as_before(self):
        w: list = []
        sh._check_prefix_tokens({"prompt_tokens": 1061}, w)
        self.assertEqual(w, [])
        sh._check_prefix_tokens({"prompt_tokens": 1171}, w)   # phantom 640 tile
        self.assertTrue(any(x.startswith("unexpected_prefix_tokens") for x in w), w)
        w3: list = []
        sh._check_prefix_tokens({"prompt_tokens": 100}, w3)   # image dropped
        self.assertTrue(any(x.startswith("image_not_consumed") for x in w3), w3)

    def test_envelope_carries_the_warning(self):
        with tempfile.TemporaryDirectory() as ws:
            img = _touch_file(os.path.join(ws, "in.png"), "x")
            with mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True), \
                    mock.patch.object(sh, "_prepare_raster", return_value=img), \
                    mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                    mock.patch.object(sh, "request_ram_gate"), \
                    mock.patch.object(sh, "_post_image",
                                      return_value=("<svg xmlns='x'/></svg>", 1, {})):
                res = sh.raster_to_svg(img)
            self.assertIn("no_prompt_tokens_reported", res.warnings)


class LockHeldIgnoreSelfTest(DeadPidMixin, unittest.TestCase):
    """MINOR 5: status must not report BUSY for the lock its own caller holds."""

    def test_ignore_self(self):
        with tempfile.TemporaryDirectory() as ws, \
                mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True):
            os.makedirs(sh.pid_dir(), exist_ok=True)
            fd = os.open(sh.lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                self.assertFalse(sh.lock_held())          # free
                import fcntl as _fcntl
                _fcntl.flock(fd, _fcntl.LOCK_EX)
                sh._HELD_LOCKS[fd] = sh.lock_file()
                try:
                    self.assertTrue(sh.lock_held())        # someone holds it: us
                    self.assertFalse(sh.lock_held(ignore_self=True))
                    # and the status of OUR server is READY, not BUSY
                    pid = os.getpid()                      # a pid that is alive
                    with open(sh.pid_file(), "w", encoding="utf-8") as f:
                        f.write("%d\n" % pid)
                    with mock.patch.object(sh, "is_port_up", return_value=True), \
                            mock.patch.object(sh, "assert_server_identity",
                                              return_value=sh.ALIAS), \
                            mock.patch.object(sh, "read_provenance",
                                              return_value={"image_size": 2048,
                                                            "tiles": 0,
                                                            "tiles_line_seen": False}):
                        self.assertEqual(sh.svg_server_status(), "READY")
                finally:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                    sh._HELD_LOCKS.pop(fd, None)
            finally:
                os.close(fd)
            self.assertFalse(sh.lock_held())


class EnvelopeCapTest(unittest.TestCase):
    """MINOR 7: `run --json` cannot exceed the documented 1.6 KB."""

    def _env(self, path="", digest=None, warnings=None):
        return {"ok": True, "path": path, "bytes": 4210, "sha256": "ab" * 32,
                "valid": True, "warnings": warnings or [], "gen_tokens": 393,
                "wall_ms": 21100, "resume_used": False, "mode": "icon",
                "digest": digest if digest is not None else {"valid": True}}

    def test_small_envelope_untouched(self):
        blob = sh._envelope_json(self._env("/tmp/ws/x.svg"))
        self.assertLessEqual(len(blob.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        self.assertEqual(json.loads(blob)["digest"], {"valid": True})
        self.assertEqual(json.loads(blob)["warnings"], [])

    def test_long_path_shortens_the_path_not_the_promise(self):
        # the digest is NOT the problem here: a long --out path must not break
        # the documented cap, and the step that fixes it is the one that is
        # taken (and named in warnings) — the digest survives untouched.
        env = self._env("/tmp/" + "d" * 1700 + "/out.svg")
        blob = sh._envelope_json(env)
        self.assertLessEqual(len(blob.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        got = json.loads(blob)
        self.assertEqual(got["path"], "out.svg")
        self.assertIn("envelope_path_shortened", got["warnings"])
        self.assertEqual(got["digest"], {"valid": True})

    def test_a_step_that_does_not_help_is_not_applied(self):
        # a slightly-over envelope with a SMALL digest: dropping the digest
        # would make it bigger, so the code must not trade information for
        # nothing — it shortens the path instead.
        env = self._env("/tmp/" + "e" * 1600 + "/out.svg")
        got = json.loads(sh._envelope_json(env))
        self.assertEqual(got["digest"], {"valid": True})
        self.assertEqual(got["path"], "out.svg")

    def test_fat_digest_is_dropped_first(self):
        env = self._env("/tmp/out.svg", digest={"text": "x" * 4000})
        got = json.loads(sh._envelope_json(env))
        self.assertEqual(got["digest"], {"note": "digest_truncated_for_envelope"})
        self.assertEqual(got["path"], "/tmp/out.svg")     # untouched
        self.assertEqual(got["warnings"], [])

    def test_both_fat_is_re_tested_after_the_shrink(self):
        # the reviewed bug: drop the digest, re-dump, and NEVER RE-TEST.  Here
        # that alone is not enough (path + warnings are fat too).
        env = self._env("/tmp/" + "p" * 1200 + "/out.svg", digest={"text": "x" * 4000},
                        warnings=["w" * 200 for _ in range(6)])
        blob = sh._envelope_json(env)
        self.assertLessEqual(len(blob.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        self.assertTrue(json.loads(blob))                 # still valid JSON

    def test_multibyte_path_counted_in_bytes(self):
        env = self._env("/tmp/" + "\u00e9" * 900 + "/out.svg")
        blob = sh._envelope_json(env)
        self.assertLessEqual(len(blob.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        self.assertTrue(json.loads(blob)["ok"])

    def test_pathological_envelope_still_bounded(self):
        # every field hostile: the minimal shape must hold the line
        env = self._env("/tmp/" + "q" * 5000 + "/out.svg", digest={"t": "x" * 5000},
                        warnings=["w" * 500 for _ in range(50)])
        env["mode"] = "m" * 200
        blob = sh._envelope_json(env)
        self.assertLessEqual(len(blob.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        self.assertIn("envelope_minimal", json.loads(blob)["warnings"])

    def test_cli_run_json_is_capped(self):
        # the promise the --help text makes, through the real CLI path
        fat = sh.SvgResult(ok=True, path="/tmp/" + "z" * 2000 + "/out.svg", bytes=7,
                           sha256="cd" * 32, valid=True, warnings=[], gen_tokens=1,
                           wall_ms=1, resume_used=False, mode="icon",
                           digest={"text": "y" * 4000})
        out = io.StringIO()
        with mock.patch.object(sh, "raster_to_svg", return_value=fat), \
                contextlib.redirect_stdout(out):
            rc = sh.main(["run", "in.png", "--json"])
        self.assertEqual(rc, 0)
        line = out.getvalue().strip()
        self.assertLessEqual(len(line.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        got = json.loads(line)
        self.assertEqual(got["path"], "out.svg")
        self.assertIn("envelope_path_shortened", got["warnings"])


# ------------------------------------------- one command, any input -------

class InputContractTest(unittest.TestCase):
    """`run <input>` normalises URL / .svg / text:<glyph> to the raster the
    model actually sees, so the agent needs ONE command and no decisions.

    NOTE: these tests shell out to rsvg-convert (fontconfig), so the ambient
    environment is kept — `clear=True` here once produced an all-white render
    and a confidently wrong trace."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(os.environ, {"WORKSPACE_DIR": self.tmp.name,
                                                "MODCHIP_SVG_SVG_INPUT_PX": "256"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_plain_raster_passes_through_untouched(self):
        p = _touch_file(os.path.join(self.tmp.name, "a.png"), "\x89PNG")
        self.assertEqual(sh.resolve_input(p), p)

    def test_typo_is_not_silently_traced(self):
        # resolve_input must NOT invent a raster for a missing file: the caller
        # still gets image_missing:<path> from raster_to_svg's own guard.
        self.assertEqual(sh.resolve_input("/no/such/x.png"), "/no/such/x.png")

    @unittest.skipUnless(HAVE_RSVG, "needs rsvg-convert")
    def test_svg_input_is_rasterised_into_the_inbox(self):
        p = _touch_file(os.path.join(self.tmp.name, "logo.svg"),
                        '<svg xmlns="http://www.w3.org/2000/svg" width="10" '
                        'height="10"><rect width="10" height="10"/></svg>')
        out = sh.resolve_input(p)
        self.assertNotEqual(out, p)
        self.assertTrue(out.endswith(".png"))
        self.assertIn("inbox", out)                       # never next to the source
        self.assertTrue(os.path.isfile(out))

    @unittest.skipUnless(HAVE_RSVG, "needs rsvg-convert")
    def test_svg_is_sniffed_not_trusted_from_the_extension(self):
        p = _touch_file(os.path.join(self.tmp.name, "asset.bin"),
                        '<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" '
                        'width="4" height="4"><rect width="4" height="4"/></svg>')
        self.assertTrue(sh._is_svg(p))
        self.assertTrue(sh.resolve_input(p).endswith(".png"))

    @unittest.skipUnless(HAVE_RSVG and HAVE_PIL, "needs rsvg-convert + Pillow")
    def test_text_prefix_renders_a_colour_glyph(self):
        out = sh.resolve_input("text:\U0001F980")          # crab
        self.assertTrue(os.path.isfile(out))
        from PIL import Image, ImageChops
        im = Image.open(out)
        self.assertEqual(im.size, (sh.svg_input_px(), sh.svg_input_px()))
        # centred: the ink bbox must sit in the middle of the frame, whatever
        # size pango chose for the embedded bitmap (measured regression: the
        # glyph landed at [605,736,895,992] and the trace followed it there)
        ink = ImageChops.difference(im.convert("RGB"),
                                    Image.new("RGB", im.size, (255, 255, 255))
                                    ).convert("L").getbbox()
        cx = (ink[0] + ink[2]) / 2.0
        cy = (ink[1] + ink[3]) / 2.0
        self.assertLess(abs(cx - im.width / 2), im.width * 0.05)
        self.assertLess(abs(cy - im.height / 2), im.height * 0.05)
        self.assertGreater(min(ink[2] - ink[0], ink[3] - ink[1]), im.width * 0.5)

    def test_missing_renderer_names_the_fix(self):
        p = _touch_file(os.path.join(self.tmp.name, "a.svg"),
                        '<svg xmlns="http://www.w3.org/2000/svg"/>')
        with mock.patch.object(sh, "rsvg_bin", return_value=""):
            with self.assertRaises(sh.HelperError) as cm:
                sh.resolve_input(p)
        self.assertEqual(cm.exception.exit_code, 1)
        self.assertIn("rsvg-convert", str(cm.exception))

    def test_unreachable_url_fails_once_with_the_url(self):
        # port 1 on loopback: refused immediately, no network in the suite
        with self.assertRaises(sh.HelperError) as cm:
            sh.resolve_input("http://127.0.0.1:1/logo.svg")
        self.assertIn("download failed", str(cm.exception))

    def test_download_sniffs_svg_and_names_by_content_hash(self):
        body = b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>'
        fake = mock.MagicMock()
        fake.__enter__ = lambda s: fake
        fake.__exit__ = lambda *a: False
        fake.read = lambda n: body
        with mock.patch.object(sh.urllib.request, "urlopen", return_value=fake):
            got = sh._download("https://host/path/whatever")   # no extension
        self.assertTrue(got.endswith(".svg"))
        self.assertEqual(open(got, "rb").read(), body)

    def test_download_honours_the_body_cap(self):
        big = b"x" * (sh.MAX_IMAGE_BYTES + 1)
        fake = mock.MagicMock()
        fake.__enter__ = lambda s: fake
        fake.__exit__ = lambda *a: False
        fake.read = lambda n: big
        with mock.patch.object(sh.urllib.request, "urlopen", return_value=fake):
            with self.assertRaises(sh.HelperError) as cm:
                sh._download("https://host/a.png")
        self.assertIn("too large", str(cm.exception))


# ------------------------------------------------------------ preview ------

class PreviewTest(unittest.TestCase):
    """The PNG is what makes reading the SVG body unnecessary — a subagent can
    look at it, so 3 KB of coordinates never enter anybody's context."""

    SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
           '<rect width="100" height="100" fill="#f00"/></svg>')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(os.environ, {"WORKSPACE_DIR": self.tmp.name,
                                                "MODCHIP_SVG_SVG_INPUT_PX": "256"})
        self.env.start()
        self.addCleanup(self.env.stop)

    @unittest.skipUnless(HAVE_RSVG and HAVE_PIL, "needs rsvg-convert + Pillow")
    def test_two_up_sheet_is_source_and_trace_side_by_side(self):
        from PIL import Image
        svg = _touch_file(os.path.join(self.tmp.name, "t.svg"), self.SVG)
        src = os.path.join(self.tmp.name, "src.png")
        Image.new("RGB", (100, 100), (0, 0, 255)).save(src)
        out = sh._preview_png(svg, src, svg + ".png", px=64, two_up=True)
        self.assertEqual(out, svg + ".png")
        im = Image.open(out)
        # two 64-px panels + one inter-panel gap, gray canvas height + 2 gaps
        self.assertEqual(im.size, (2 * 64 + 8, 64 + 16))
        self.assertEqual(im.getpixel((32, 32)), (0, 0, 255))      # left = source
        self.assertEqual(im.getpixel((64 + 8 + 32, 32)), (255, 0, 0))  # right = trace

    @unittest.skipUnless(HAVE_RSVG and HAVE_PIL, "needs rsvg-convert + Pillow")
    def test_trace_only_panel(self):
        from PIL import Image
        svg = _touch_file(os.path.join(self.tmp.name, "t.svg"), self.SVG)
        out = sh._preview_png(svg, "/no/such.png", svg + ".png", px=32, two_up=False)
        self.assertEqual(Image.open(out).size, (32, 32 + 16))

    def test_preview_failure_never_costs_the_trace(self):
        with mock.patch.object(sh, "_preview_png",
                               side_effect=sh.HelperError("no renderer", 1)):
            res = _call_pipeline(self.SVG)
        self.assertTrue(res.ok)                       # the SVG is still written
        self.assertTrue(any(w.startswith("no_preview:") for w in res.warnings),
                        res.warnings)
        self.assertEqual(res.preview, "")

    def test_envelope_carries_preview_and_omits_empty_source(self):
        r = sh.SvgResult(ok=True, path="/ws/x.svg", preview="/ws/x.svg.png")
        env = r.envelope()
        self.assertEqual(env["preview"], "/ws/x.svg.png")
        self.assertNotIn("source", env)               # plain file input stays lean
        r.source = "/ws/run/inbox/deadbeef0.png"
        self.assertEqual(r.envelope()["source"], r.source)

    def test_long_paths_shorten_together(self):
        # preview/source must not be able to break the 1.6 KB promise
        env = sh.SvgResult(ok=True, path="/ws/" + "a" * 900 + "/x.svg",
                           preview="/ws/" + "b" * 900 + "/x.svg.png",
                           source="/ws/" + "c" * 900 + "/r.png",
                           sha256="ab" * 32, bytes=1, valid=True,
                           digest={"valid": True}).envelope()
        blob = sh._envelope_json(env)
        self.assertLessEqual(len(blob.encode("utf-8")), sh.ENVELOPE_MAX_BYTES)
        got = json.loads(blob)
        self.assertEqual(got["preview"], "x.svg.png")

    def test_center_content_recentres_a_corner_subject(self):
        if not (HAVE_RSVG and HAVE_PIL):
            self.skipTest("needs rsvg-convert + Pillow")
        from PIL import Image, ImageChops
        p = os.path.join(self.tmp.name, "corner.png")
        im = Image.new("RGB", (200, 200), (255, 255, 255))
        for x in range(150, 180):                    # 30x30 block, bottom-right
            for y in range(150, 180):
                im.putpixel((x, y), (0, 0, 0))
        im.save(p)
        sh._center_content(p, 200)
        back = Image.open(p).convert("RGB")
        box = ImageChops.difference(back, Image.new("RGB", back.size, (255,) * 3)
                                    ).convert("L").getbbox()
        self.assertAlmostEqual((box[0] + box[2]) / 2, 100, delta=2)
        self.assertAlmostEqual((box[1] + box[3]) / 2, 100, delta=2)
        self.assertEqual(box[2] - box[0], int(200 * (1 - 2 * 0.06)))   # ~88 %

    def test_center_content_refuses_a_blank_canvas(self):
        # the model traces a plausible icon on white anyway; the normaliser
        # must be the one that says "nothing to trace"
        if not HAVE_PIL:
            self.skipTest("needs Pillow")
        from PIL import Image
        p = os.path.join(self.tmp.name, "blank.png")
        Image.new("RGB", (64, 64), (255, 255, 255)).save(p)
        with self.assertRaises(sh.HelperError) as cm:
            sh._center_content(p, 64)
        self.assertIn("blank", str(cm.exception))

    def test_empty_text_input_is_refused(self):
        with self.assertRaises(sh.HelperError):
            sh.resolve_input("text:   ")


def _call_pipeline(body, **kw):
    """raster_to_svg with the transport faked (same shape as _FakeServer)."""
    with tempfile.TemporaryDirectory() as ws:
        img = _touch_file(os.path.join(ws, "in.png"), "x")
        with mock.patch.dict(os.environ, {"WORKSPACE_DIR": ws}, clear=True), \
                mock.patch.object(sh, "_prepare_raster", return_value=img), \
                mock.patch.object(sh, "ensure_svg_server", return_value="READY"), \
                mock.patch.object(sh, "_post_image", return_value=(body, 5, {})), \
                mock.patch.object(sh, "_resume", return_value=("</svg>", 1)):
            return sh.raster_to_svg(img, **kw)


# ------------------------------------------------------------- CLI shape ----

class CliDefaultTest(unittest.TestCase):
    """The envelope is the DEFAULT: no --json to remember, no body to cat."""

    def _run(self, argv, preview="/ws/x.svg.png"):
        res = sh.SvgResult(ok=True, path="/ws/x.svg", bytes=3085, sha256="ab" * 32,
                           valid=True, gen_tokens=1483, wall_ms=52000, mode="icon",
                           digest={"n_paths": 12}, preview=preview)
        out = io.StringIO()
        with mock.patch.object(sh, "raster_to_svg", return_value=res), \
                contextlib.redirect_stdout(out):
            rc = sh.main(argv)
        return rc, out.getvalue()

    def test_default_stdout_is_one_json_line(self):
        rc, txt = self._run(["run", "in.png"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(txt.strip().splitlines()), 1)
        got = json.loads(txt)
        self.assertEqual(got["path"], "/ws/x.svg")
        self.assertEqual(got["preview"], "/ws/x.svg.png")
        self.assertNotIn("svg", got)

    def test_inline_path_drops_the_digest(self):
        # was a silent no-op in the CLI while the MCP tool honoured it
        _, got = self._run(["run", "in.png", "--inline", "path"])
        self.assertNotIn("digest", json.loads(got))

    def test_text_flag_is_the_human_form(self):
        rc, txt = self._run(["run", "in.png", "--text"])
        self.assertEqual(rc, 0)
        self.assertIn("ok=True", txt)
        self.assertIn("preview=/ws/x.svg.png", txt)
        self.assertRaises(json.JSONDecodeError, json.loads, txt.strip().splitlines()[0])

    def test_run_help_advertises_every_input_form(self):
        out = subprocess.run([sys.executable, os.path.join(SCRIPTS_DIR, "svg_helper.py"),
                              "run", "--help"], stdout=subprocess.PIPE,
                             check=True).stdout.decode()
        for form in ("http", ".svg", "text:", "--preview"):
            self.assertIn(form, out)


if __name__ == "__main__":
    unittest.main()
