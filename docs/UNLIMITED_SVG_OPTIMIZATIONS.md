# Unlimited-SVG (`baidu/Unlimited-SVG`) — Raster→Vector Helper Guide

> **Back to:** [Main Overview](../README.md) · [Technical Paper](../ARCHITECTURE.md) · [Quality Gate](../benchmarks/QUALITY_GATE_UNLIMITED_SVG.md) · Release Procedure (`docs/RELEASE_PROCEDURE.md`)
> *(`ARCHITECTURE_PLAN_unlimited-svg-helper.md`, the 93 KB design plan this guide was
> written against, is archived in `.scratch/` and no longer published — where the text
> below cites "plan §N / F-number / N-number", that is its section numbering.)*

Everything below was written from the **code and the measurements on this host**,
not from the plan's prose. Where the plan (F-numbers refer to
`ARCHITECTURE_PLAN_unlimited-svg-helper.md` §1) was corrected in flight, the correction is stated where it matters. Paths use
`${WORKSPACE_DIR}` / `${MODCHIP_SVG_DIST}` / `${BUILD_ROOT}` notation; no absolute
host path is part of this design.

---

## 1. What it is

[`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (MIT, ungated,
rev `b639846504cd82058351bd2db65da17c4a848b6c`) is a **3,336,106,240-parameter,
~0.5 B-active** autoregressive SVG tracer: a DeepSeek-V2 MoE text side
(`12 L × 1280`, 64 routed + 2 shared experts, top-6) driven by a **DeepEncoder**
vision tower (SAM-ViT-B ⊕ CLIP-L-14-224) that compresses a whole `2048 × 2048`
raster view into a single image prefix, then emits complete `<svg>` documents.

In this repo it is an **additive, locally built, locally used tracing helper** —
sitting alongside upstream's `--preset unlimited-svg` **chat** tier (menu entry
`10`, FAQ Q18), which this branch does not modify or shadow:

| Component | File | Role |
| :--- | :--- | :--- |
| Engine builder | [`scripts/build_svg_engine.sh`](../scripts/build_svg_engine.sh) | builds `llama-server-baseline` (pristine `017c3a785`/b12981) and `llama-server-modchip-svg` (+ `llama-modchip-v3.3` + the 3-hunk mtmd patch) under `${WORKSPACE_DIR}/bin`; `--print-pins` reports the pin it will build |
| Upstream patch | [`patches/upstream/unlimited-svg-mtmd-v2.patch`](../patches/upstream/unlimited-svg-mtmd-v2.patch) | 3 hunks that make the engine honour a 2048 px view, skip the tile branch, and build the vision attention mask in f16 (§3). The superseded 2-hunk `v1` lives in [`patches/archive/`](../patches/archive/) |
| Converter | [`scripts/convert_unlimited_svg.py`](../scripts/convert_unlimited_svg.py) | HF→GGUF: `deepseek2-ocr` text GGUF + 2048-baked mmproj (§4) |
| Build pipeline | [`scripts/build_unlimited_svg_gguf.sh`](../scripts/build_unlimited_svg_gguf.sh) | download → convert → quantise → reproducibility check; **single writer** of the pins manifest |
| Pins | [`scripts/svg_helper_manifest.json`](../scripts/svg_helper_manifest.json) | `local` / `ref` / `oracle` channels: rev + bytes + sha256 |
| Installer | [`scripts/install_svg_helper.sh`](../scripts/install_svg_helper.sh) | channel-pinned install + `--verify-only` sha gate |
| Helper core | [`scripts/svg_helper.py`](../scripts/svg_helper.py) | lifecycle, RAM gate, vendor preprocessing, generation, digest (§5, §8) |
| SVG toolkit | [`scripts/svg_toolkit.py`](../scripts/svg_toolkit.py) | stdlib validate / tidy / structural digest |
| Server argv | [`scripts/start_svg_server.sh`](../scripts/start_svg_server.sh) | the **one** place helper server flags exist (§5, §6) |
| MCP tool | [`scripts/mcp_raster_to_svg.py`](../scripts/mcp_raster_to_svg.py) | stdio JSON-RPC server an agent can spawn (§8) |
| Published schema | [`gateway/tools/raster_to_svg.json`](../gateway/tools/raster_to_svg.json) | documentation for clients wired by hand — nothing in the repo loads it |
| Gate harness | [`scripts/bench_unlimited_svg.py`](../scripts/bench_unlimited_svg.py), [`scripts/svg_corpus.py`](../scripts/svg_corpus.py), [`scripts/svg_fidelity.py`](../scripts/svg_fidelity.py) | the bake-off of §9 |
| CLI | `cmd_svg` in [`modchip`](../modchip) | `./modchip svg install\|verify\|start\|stop\|status\|run\|digest` |

**What the *helper* is *not*:** not upstream's preset `10` (its weights live in
`${WORKSPACE_DIR}/models/unlimited-svg/`, installed through `install.sh`; the
helper's local-channel artefacts live in `${WORKSPACE_DIR}/models/svg/` and
never enter `resolve_default_model()`, `cmd_claude`'s chat family chain, or the
chat endpoint port scans — port `8790` is deliberately absent), not in
`release_manifest.json` (nothing it describes was rebuilt — see §11 for what a
real release must fold in). Since upstream shipped `--preset unlimited-svg`, [`scripts/llama_modchip.py`](../scripts/llama_modchip.py)
profiles `deepseek2-ocr` as the first-class chat arch it is (FAQ Q18); the
helper never goes through that profiler — `./modchip svg run` talks to
[`scripts/start_svg_server.sh`](../scripts/start_svg_server.sh)'s own server directly.

---

## 2. The `image_size` override, precisely (F11–F15)

At the pinned sha `017c3a785` (b12981; the finding was made at `46eb1742d` and
re-verified at the new pin — same case, the body just moved 14 lines down), the
mtmd loader case
`case PROJECTOR_TYPE_DEEPSEEKOCR:` (`tools/mtmd/mtmd-model.cpp:1221`, **shared**
with `PROJECTOR_TYPE_DEEPSEEKOCR2`) hard-assigns the deepseek-ocr defaults —
`patch_size=16; image_size=1024; warmup_image_size=1024; image_pad_color={127,127,127};
preproc_min_tiles=2; preproc_max_tiles=9; preproc_tile_size=640` — and then reads
back **only two** of them from GGUF metadata:

```c
get_u32(KEY_PREPROC_MIN_TILES, hparams.preproc_min_tiles, false);   // mtmd-model.cpp:1249
get_u32(KEY_PREPROC_MAX_TILES, hparams.preproc_max_tiles, false);   // mtmd-model.cpp:1250
GGML_ASSERT(min >= 0 && min <= max && max <= 256);                  // → min=0,max=0 is legal
```

**The bug (F12):** `KEY_PREPROC_IMAGE_SIZE` (`"clip.vision.preproc_image_size"`)
*exists* (`tools/mtmd/mtmd-impl.h:59`) but is **never read anywhere in that
case** — the two generic key reads that are performed cover only the tile
counts, so `image_size=1024` is assigned and stays assigned regardless of the
GGUF. Consequently **no GGUF can express the vendor's 2048 px view** on an
unpatched engine: write whatever keys you like, the overview is 1024 px and the
image is tiled `2..9 × 640 px`. That is exactly
the degraded path `markldn/Unlimited-SVG-GGUF` ships (F17/F18: it writes no
`preproc_*` keys and its position tables are 1024-sized).

**The second trap (F14):** setting `max_tiles=0` through the keys that *are* read
does **not** disable tiling. `mtmd_image_preprocessor_deepseekocr::preprocess`
(`tools/mtmd/mtmd-image.cpp:1673`) enters the tile branch on *image size alone*
(`img_size.width > tile_size || img_size.height > tile_size`, no `max_tiles` test);
inside it, `get_target_ratios()` (`:1408-1432`) returns an **empty** vector when
`max_tiles == 0`, `find_closest_aspect_ratio` (`:1435-1457`) then falls back to
its default `{1,1}`, and the code resizes the input to `tile_size × 1 = 640×640`
and **appends that as an extra tile**. `max_tiles=0` alone therefore silently
injects a phantom 640 px tile (~110 extra LLM tokens) instead of meaning
"overview only". Two independent fixes are required, and a third one the plan
did not foresee (the f16 mask, §3) is what actually made the 2048 view
affordable — hence three hunks (§3).

**Corrected in flight — `IMAGE_TOKENS` is 1057, not 1024.** F7's "1024 vision
tokens" counts *patches only*. The LLM stream for one 2048 px view is

```
32×32 patches + 32 per-row image_newline + 1 view_seperator = 32·(32+1)+1 = 1057
```

proven twice on the real server: the log line `decoding image batch 1/1,
n_tokens_batch = 1057`, and `usage.prompt_tokens = 1061` = BOS + 1057 + `" SVG:"`
(3 tokens). The context arithmetic of plan §6.4 was recomputed with the measured
value and still holds:

```
-c 32768  −  IMAGE_TOKENS 1057  −  64 safety  =  31647  >  30000 (vendor max_new_tokens)
```

so the vendor recipe fits one context window and the clamp
`max_tokens = min(max_tokens, ctx − IMAGE_TOKENS − 64)`
([`svg_helper.clamp_max_tokens`](../scripts/svg_helper.py)) never bites at defaults.
A runtime guard (`_check_prefix_tokens`) re-checks every response: `prompt_tokens
< 1057` means the image was silently dropped; `> 1057 + 32` means an unexpected
prefix — e.g. F14's phantom tile (`≈ 1171`).

**Provenance is log-derived, and needs `-lv 4`.** The `load_hparams: image_size:  2048`
line is `LOG_INF` (`mtmd-model.cpp:1392`) but is **filtered at default verbosity**
(`common/log.cpp:548-556`); the server therefore always runs with `-lv 4`. With
`max_tiles == 0` the companion `preproc_tiles:  %d - %d` line (`:1410-1413`) is
printed **only if `max > 0`** — so `tiles == 0` is proven by the *absence* of that
line while the `image_size` line is present. A/B proof: the patched binary logs
`image_size: 2048` and the pristine baseline logs `image_size: 1024` on the *same*
two GGUF files.

---

## 3. The 3-hunk patch

[`patches/upstream/unlimited-svg-mtmd-v2.patch`](../patches/upstream/unlimited-svg-mtmd-v2.patch)
— three hunks, upstream paths only, **no new GGUF key names** (it only *reads* keys
the engine already defines), nothing under `src/` or `ggml/`,
`grep -c '^+++' == 3` / `grep -c '^@@' == 3`. It applies clean to a pristine
`017c3a785` tree, to `llama-modchip-v3.3` applied on top of it, and (as
`v1` did) to the previous pin `46eb1742d`.

**Hunk 1 — stop the phantom tile** (`tools/mtmd/mtmd-image.cpp`, the F14 guard):

```diff
     output.overview.add_viewsep = true;
 
     // if this condition doesn't hold, the output is overview only, no tiles
-    if (img_size.width > tile_size || img_size.height > tile_size) {
+    if (max_tiles > 0 && (img_size.width > tile_size || img_size.height > tile_size)) {
         const float           aspect_ratio  = static_cast<float>(img_size.width) / img_size.height;
         const auto            target_ratios = get_target_ratios();
```

**Hunk 2 — let a GGUF express the 2048 view** (`tools/mtmd/mtmd-model.cpp`, inside
`case PROJECTOR_TYPE_DEEPSEEKOCR`, after the existing `preproc_min/max_tiles` key
reads and **before** the closing `GGML_ASSERT`, so a bogus override still trips it):

```diff
                         get_u32(KEY_PREPROC_MIN_TILES, hparams.preproc_min_tiles, false);
                         get_u32(KEY_PREPROC_MAX_TILES, hparams.preproc_max_tiles, false);
+                        get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.image_size, false);
+                        hparams.warmup_image_size = hparams.image_size;
                         GGML_ASSERT(hparams.preproc_min_tiles >= 0
                                     && hparams.preproc_min_tiles <= hparams.preproc_max_tiles
                                     && hparams.preproc_max_tiles <= 256);
```

Both use `get_u32(..., false)` — *required=false* — so an artefact **without** the
key (markldn's, or any deepseek-ocr GGUF) keeps the hard-coded `1024/2/9/640`
behaviour bit-for-bit: the patch is strictly additive. `warmup_image_size`
(`int32_t`, `mtmd-model.h:114`, consumed by the warmup image in
`mtmd-subcontext.cpp:154`) is bumped in lockstep so the pre-allocated warmup graph
matches the real view. A third hunk the plan once considered (aliasing the
`unlimitedsvg` projector name used by the `oracle` channel) was **dropped**: our
converter writes `deepseekocr`, and the oracle artefact is never executed (F20).

**Hunk 3 — build the rel-pos mask in f16** (`tools/mtmd/models/deepseekocr.cpp`,
added after the pin move; this one is a *RAM* fix, not a correctness fix): the
SAM relative-position mask is `ggml_repeat`'d up to `[W*H, W*H, n_heads, B]`
**before** it is consumed, i.e. `16384*16384*16*4` B = **16 GiB of f32** at the
2048 view — that one tensor *was* the entire vision compute buffer. Flash-attn
consumes the mask as f16 (`mtmd-graph.cpp` `build_inp_attn_mask`), so the two
rel-pos matmul outputs are cast to f16 *before* the repeat, and the f32 tensor is
never materialised: `mtmd_context: CPU compute buffer size` goes
**18868.22 MiB → 6436.22 MiB**. The cast is guarded on
`flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED`, so the non-FA path keeps its f32
mask. Our argv always has FA enabled: `--flash-attn auto` resolves to *enabled* on
the CPU backend (`mtmd-subcontext.cpp:179-189` tries ENABLED and keeps it), and
`--cache-type-v q8_0` *requires* flash-attn (`--flash-attn off` refuses to start —
verified on the b12981 binary: `failed to create context with model`).

The patch lives in its own file, not in `patches/llama-modchip-v3.3.patch`, so the
release manifest's `patch_sha256` and the 12 artefact hashes stay byte-honest
(plan decision 11). [`scripts/build_svg_engine.sh`](../scripts/build_svg_engine.sh)
applies the modchip patch and then this one onto a pristine `017c3a785` tree, in
two separate build directories, and **never writes `llama-server-nemotron`** — the
baseline binary the bake-off hashes stays independent of the patched build.

---

## 4. Conversion + provenance chain

**Why a bespoke converter:** at b12604, `conversion/deepseek.py` registers
`DeepseekOCRForCausalLM`/`UnlimitedOCRForCausalLM` — but this checkpoint's
`architectures[0]` is `UnlimitedSVGForCausalLM`, which upstream does not know.
[`scripts/convert_unlimited_svg.py`](../scripts/convert_unlimited_svg.py) therefore
reads the checkpoint directly (safetensors index + HTTP-range-style reads; the
6.67 GB file is never materialised) and writes:

1. **`Unlimited-SVG-Q8_0.gguf`** — a `deepseek2-ocr` text GGUF (f32, then
   quantised with `llama-quantize-modchip-svg`), KV set verified key-for-key
   against the `ref` artefact; and
2. **`mmproj-Unlimited-SVG-2048-F16.gguf`** — `clip.projector_type=deepseekocr`
   plus the three keys hunk 2 reads: `clip.vision.preproc_image_size=2048`,
   `preproc_min_tiles=0`, `preproc_max_tiles=0`, **and the two position tables
   pre-baked for the 2048 grid**: `v.sam.pos_embd.weight [768,128,128,1]`
   (2048/SAM-patch-16) and `v.position_embd.weight [1024,1025]` (32×32 + cls).

The interpolation is **not invented**: it is a port of the checkpoint's own
`deepencoder.py` at the pinned rev — `get_abs_pos` (CLIP side: keep row 0 as
`cls_token`, `F.interpolate(mode='bicubic', antialias=True, align_corners=False)`
on the rest) and `get_abs_pos_sam` (SAM side: same call, no cls). This was then
**proved bit-exact against the independent 2048 implementation** (`Xylolabs` =
the `oracle` channel, which stores those two tables as f32); straw-men
(no-antialias, bilinear) are measurably worse, so the antialias flag is not
cosmetic. Why baking matters is in §7.

The provenance chain a maintainer can re-walk, end to end:

```
checkpoint  baidu/Unlimited-SVG @ b6398465…  sha256 50b172bc…          ┐
converter   scripts/convert_unlimited_svg.py @ repo rev stamped in     │ written by
            svg_helper_manifest.json (converter.repo_rev)              │ build_unlimited_svg_gguf.sh
quantise    bin/llama-quantize-modchip-svg q8_0                        │ (the SINGLE writer —
pin         local: Unlimited-SVG-Q8_0.gguf 3,126,505,888 B f041a419…   │  never hand-transcribed)
            local: mmproj-…-2048-F16.gguf    866,140,640 B e4864ace…    │
            pin_source: "verified_reproducible" (--verify-reproducible  │
            re-ran convert+quantise into ${MODCHIP_SVG_DIST}/recheck/ → │
            byte-identical)                                             ┘
install     scripts/install_svg_helper.sh --channel local → ${WORKSPACE_DIR}/models/svg
            (allow-listed destination; symlink escape exits 4)
run-time    install_svg_helper.sh --channel local --verify-only runs BEFORE every
            autostart; the log-derived image_size/tiles check (§2) runs before every
            generation; the gate JSON (§9) records binary/model/mmproj sha256 per arm
```

Corrections vs the plan's N3/N5 prose: the GGUF keys `general.source_repo` /
`general.source_rev` **do not exist** at b12604 — the converter writes
`general.source.huggingface.repository`, `general.version`, `general.url`,
`general.source.url` instead. (Our Q8_0 is `3,126,505,888 B` vs markldn's
`3,125,988,384 B`: a few-KB difference from the quantiser build, with tensor
parity otherwise proven against `ref`.)

---

## 5. Runtime: lifecycle, RAM gate, cores, single-flight

### Lifecycle (`svg_helper.py` state machine, plan §3.2)

`ABSENT → STARTING → READY ⇄ BUSY → STOPPING → ABSENT` (plus `DEAD`). Carriers:
`${WORKSPACE_DIR}/run/svg_server.pid` (always validated with `kill -0` — a stale
file **never** blocks a restart), `run/svg_server.lock` (`flock`), and
`logs/svg_server.log`, which is the *runtime proof* of the 2048/0-tile path.
"READY" is never `/health` alone: it requires the `/v1/models` id to contain the
`--alias Unlimited-SVG-Q8_0-2048` identity **and** `read_provenance()` to report
`image_size=2048, tiles=0`; a server that comes up on the degraded vision path is
killed and refused (exit 75). `ensure_svg_server()` checks port `8790` identity
*before* touching anything, so a foreign server on the port is refused by name.
`modchip svg run|start|stop|status|digest` and the MCP server all drive this one
state machine; `modchip stop` cannot kill the helper (its `pkill` is anchored to
`llama-server-nemotron( |$)`), and `cmd_svg stop` refuses while the lock is held.

### RAM gate — 13 GiB, measured, not guessed

The plan's placeholder was 8 GiB; a measurement on the pinned engine
(`017c3a785`/b12981 + `unlimited-svg-mtmd-v2.patch`, portable build flags) sets
the floor at **`MIN_FREE_GIB_DEFAULT = 13.0`** (`MODCHIP_SVG_MIN_FREE_GIB`
overrides). Method: one real `./modchip svg run` of a corpus raster, `/proc/<server>/status`
sampled at 0.25 s. The number is the real warm+busy footprint, **VmHWM =
11,779,188 kB = 11.23 GiB**, plus ~1.8 GiB slack (≈15 %, the same slack the
f32-mask figure carried). *Units:* 11,779,188 kB is 11.23 **GiB** (and 12.06 GB
decimal); session notes that quote "11.79 GiB" for this same VmHWM divided the kB
figure by 1e6. The floors below are in true GiB, because `mem_available_gib()`
compares them against `/proc/meminfo`, which is kB-based:

| Phase | Cost | Note |
| :--- | :--- | :--- |
| Model + KV resident (`-lm mlock`) | ~5.2 GiB | VmRSS right after the load: 3.0 GiB Q8_0 model + ~1 GiB KV @ 32 K `q8_0` + engine |
| First image request → mtmd compute buffer | **+6.3 GiB** | the 2048 px CPU graph is **6436.22 MiB** with hunk 3 (`mtmd_context: CPU compute buffer size`); 1213.02 MiB at the unpatched 1024 view, and **18868.22 MiB** for the same 2048 view when the rel-pos mask was still f32 |
| Measured peak (VmRSS == VmHWM) | **11.23 GiB** | 11,779,188 kB, reached on the first image and held to the end of the trace; re-sampled across the 42-generation v2 gate run (3 s `/proc` polling), the shipping arm's worst-session `VmHWM` was **12,155,224 kB = 11.59 GiB** — same footprint, page-cache/mmap churn on top; the 13.0 GiB floor still clears it with ~1.4 GiB (~12 %) slack |
| Generation slack | ~1.8 GiB | thread stacks, 30 K-token buffers, page-cache churn |

Below the floor the helper **refuses** (exit 75) with the reclaim command printed,
instead of OOM-killing a mid-trace request. The gate is checked **twice**, because
the two phases that allocate are separate: once before launch (13.0 GiB, above)
and once again **before the first POST** (`REQUEST_GRAPH_GIB_DEFAULT = 7.0`,
`MODCHIP_SVG_MIN_FREE_GIB_REQUEST`) — the +6.3 GiB graph arrives at *request*
time, so `svg start` → `modchip start` (a chat model, tens of GiB) → `svg run`
is exactly the plan's "OOM kill of the helper while a chat model is resident"
row. The request gate is skipped once the running server's RSS already proves the
graph is allocated (it cannot be allocated twice) — which is why 7.0 is a useful
residency test too: 5.20 GiB cold vs 11.23 GiB warm straddle it cleanly. Two honest caveats:
(a) the plan asked for the measurement *with the ~45–48 GiB chat server resident*,
which this box cannot do (no chat model installed) — the threshold is helper-only,
and chat co-residency only changes whether the gate *passes*, never the helper's
own need; (b) `ulimit -l` is 8 MiB on this host, so the kernel refuses the actual
mlock (logged, non-fatal) — `-lm mlock` still selects the non-mmap load mode the
gate's arithmetic assumes.

The previous floors (**26.0** / **18.5**) were not conservative padding: they were
the honest f32-mask numbers, measured the same way at the previous pin. Halving
the graph halved the floor; `scripts/test_svg_helper.py` re-derives both floors
from the raw measured bytes so a future re-measurement has to move the constant
*and* the test together.

### Cores

`scripts/start_svg_server.sh` pins the server with `taskset -c ${MODCHIP_SVG_CORES}`;
when that env var is unset the default comes from
[`scripts/_cpu_topology.py`](../scripts/_cpu_topology.py): the **other** L3 domain
when the PC exposes more than one (chat servers conventionally pin to the
lowest-numbered one), else the top 4 logical CPUs. `-t 4 -tb 4` by default
(`SVG_THREADS`).

### Single-flight + idle unload

One server, `--parallel 1`, and an agent-level `flock run/svg_server.lock`:
concurrent callers serialise, and a waiter that exceeds `MODCHIP_SVG_TIMEOUT_S`
(900 s) gets `ok:false, warnings:["locked"]` rather than queueing behind a
30 K-token stall. Starting is serialised too, under a **second** lock
(`run/svg_server.start.lock`): the launcher already holds the request lock on the
`run` path and `flock` ownership is per open file descriptor, so re-locking the
same file would deadlock a process against itself. Two overlapping `svg start`
calls now leave one server and one honest pid file; a live pid is never
overwritten, and a server already answering on the port with our alias is adopted
— but only after its provenance is verified from the log (a foreign or unpatched
server carrying our alias is refused, exit 75; if no log is readable because it
belongs to another workspace, the adoption is allowed with an explicit warning).
A reaper spawned by `start` unloads a server idle longer than
`MODCHIP_SVG_IDLE_SEC` (300 s) — and always skips a BUSY (lock-held) server.
`stop` takes the lock and holds it across the kill, so a request that arrives
between the check and the signal cannot be hit by surprise.

Each fresh launch rotates `logs/svg_server.log` to `.1`. That is not housekeeping
for its own sake: `-lv 4` is mandatory for provenance, and "tiles = 0" is proven
by the *absence* of the `preproc_tiles` line, so an unbounded log would let one
historical 1024/9 start (e.g. the patch-revert check of build step 2) poison
every later correct start.

### Measured throughput (corrects the plan's 90 t/s projection)

On the 8C Zen 5 host at 4 pinned threads, measured across the 126-generation
v2 gate (§9): **~49–54 t/s decode** (arm means 49.3–54.4; per-image
48.8–58.7 on the shipping arm), prompt evaluation (image encode + the
1057-token prefix, or ~1.9 k vision tokens on the upstream tile path)
**~20–21 s on every arm** (V_A 20.0 s, V_U 20.2 s, V_UM 21.1 s), so a corpus
image costs **~32–34 s wall** on average (per-image 21.9–91.7 s across arms).
The plan's ~90 t/s was optimistic: at ~55 t/s a full 30 K-token loop is a
**~20-minute stall**, which is why the bake-off enforces a per-image deadline
and the helper's `TIMEOUT_S_DEFAULT = 900` is a budget, not an expectation.

### Media marker

`llama-server` picks a **random media marker per process** unless
`LLAMA_MEDIA_MARKER` is set (`tools/server/server-common.cpp:196-204`, exposed at
`GET /props`). `start_svg_server.sh` always pins it (`MODCHIP_SVG_MEDIA_MARKER`,
default `<__media__>`). The shipped `/v1/chat/completions` content-array path does
not need to name the marker (the part list *is* the placement); only the
`MODCHIP_SVG_ENDPOINT=completion` fallback embeds it, and it reads the effective
value back from `/props` rather than assuming it.

---

## 6. Sampling contract (verbatim F5)

The vendor's generation contract, reproduced verbatim from the model card:

| Parameter | Vendor value |
| :--- | :--- |
| decoding | **greedy by default** (`do_sample=False` / `temperature=0`) |
| `max_new_tokens` | **30000** |
| `no_repeat_ngram_size` | **0** |
| `repetition_penalty` | **1** |
| `top_p` | **1** |
| `top_k` | **0** |
| temperature guidance | **0–0.3** CAD / diagram / chart · **0.5–0.8** photo ("avoid repetitive loops and encourage more varied strokes") |

llama.cpp's *request* defaults violate three of these (`top_k=40`, `min_p=0.1`,
DRY sampling on), so the contract is honoured in **both** halves:

1. **Per request** ([`svg_helper.py`](../scripts/svg_helper.py)): `MODES =
  {"icon": (0.0, 30000), "diagram": (0.0, 30000), "photo": (0.6, 30000)}` (0.6 is
  the midpoint of the vendor photo band) and `SAMPLING = {"top_k": 0, "top_p":
  1.0, "min_p": 0.0}` — the explicit `top_k: 0` defeats b12604's request default
  of 40 (`test_top_k_is_zeroed_not_default_40` asserts the shipped body for both
  request shapes; `test_sampling_block_matches_vendor_contract` pins the dict).
2. **On the server** ([`start_svg_server.sh`](../scripts/start_svg_server.sh)):
  `--samplers top_k,top_p,min_p,temperature` plus server defaults `--temp 0
  --top-k 0 --top-p 1 --min-p 0 --repeat-penalty 1`. The sampler **chain
  deliberately excludes `dry`, `penalty`, `top_z`, `in_suffix` (and mirostat)** —
  so even a client that forgot a field cannot re-introduce a non-vendor sampler,
  and repetition penalty is *structurally off*, not just set to 1.

Correction vs plan §8: the plan claimed the request body keeps *inert*
`repeat_penalty`/`dry_multiplier` fields "only to make llama.cpp log an
ignored-param line". The shipped code does **not** send them — `SAMPLING` is
exactly `{top_k, top_p, min_p}` (a test pins this), because vendor
`repetition_penalty=1`/`no_repeat_ngram_size=0` are the no-op values and the
server chain above already guarantees them. Greedy-when-omitted is covered by
`--temp 0` on the server.

---

## 7. Vendor-parity checklist

Every row states the vendor recipe (F5/F6/F7), *how this build matches it*, and
the **evidence** — the test or log line that proves it, not a claim.

| # | Vendor contract | How we match | Evidence |
| :--- | :--- | :--- | :--- |
| 1 | alpha composited onto **white** | `_prepare_raster` pastes RGBA onto `(255,255,255)` with the alpha mask | `test_prepare_raster_pads_to_2048_gray` (`scripts/test_svg_helper.py`) |
| 2 | `ImageOps.pad` long edge → **2048**, aspect preserved | same function, `ImageOps.pad(rgb, (2048,2048), color=(127,127,127))` | same test (checks a non-square input's long edge and letterbox colour) |
| 3 | centred on **gray-127 2048² canvas** | `PREP = (2048, 2048, (127,127,127))`; mtmd's own `image_pad_color` is already `{127,127,127}` | `test_prep_constant_matches_vendor`; `PREP[2] == (127,127,127)` |
| 4 | **no tiling** | mmproj writes `preproc_min/max_tiles=0`; patch hunk 1 makes `0` mean "overview only" | absence of the `preproc_tiles:` log line (`assert_provenance`); gate JSON `tiles: 0` per arm (§9) |
| 5 | prompt literally `" SVG:"` after `<image>` | `TEXT_AFTER_IMAGE = " SVG:"` + the `passthrough` template the bake-off measured, now superseded in the shipping GGUF by the `vendor` template (`{% for message in messages %}` + per-part `image`/`image_url`/`media_marker`/`text` rendering), which renders the *same* literal string and additionally renders a content ARRAY instead of a Python repr | `usage.prompt_tokens = 1061` = BOS + 1057 + 3; vendor `modeling_unlimitedsvg.py:741` calls `format_messages(..., sft_format='plain')` — passthrough **is** the vendor form (this is why the plan's arm labels were swapped, §9) |
| 6 | **one 2048 px global view** | `clip.vision.preproc_image_size=2048` read by patch hunk 2 | log line `load_hparams: image_size:         2048` (needs `-lv 4`), parsed by `read_provenance()` |
| 7 | the view occupies **1057 LLM positions** (F7's "1024" = patches only) | mmproj tables + `view_seperator`; runtime `_check_prefix_tokens` re-checks every call | log `decoding image batch 1/1, n_tokens_batch = 1057`; gate JSON `image_tokens: 1057` |
| 8 | position tables use the checkpoint's **own** interpolation (`F.interpolate` bicubic, **antialias=True**, `align_corners=False`) | `interp_clip_pos` / `interp_sam_pos_emb` in the converter port `get_abs_pos`/`get_abs_pos_sam` and bake `[1024,1025]` / `[768,128,128,1]` into the mmproj | `compare_pos_tables` vs the oracle: **bit-exact**; no-antialias and bilinear straw-men measurably worse (step-4 record) |
| 9 | **greedy** sampling, `max_new_tokens=30000`, no ngram/rep penalties (§6) | per-request `SAMPLING` + server `--samplers` chain | `test_sampling_block_matches_vendor_contract`; `start_svg_server.sh --print-args` (the argv the bench captures) |

**Three known, deliberate deviations from the vendor** (the third is
opt-in, so the shipped default path is the vendor's, byte for byte):

1. **We bake the position tables instead of resampling per forward.** b12604's
   deepseekocr graph *would* resample both tables at runtime
   (`src/models/deepseekocr.cpp:137-147` and `:321-338`) with
   `ggml_interpolate` BICUBIC **without antialias** whenever grid ≠ table size —
   so a 1024-table mmproj *runs* at 2048, but with per-forward cost and values
   that are not what the checkpoint produced. Baking removes both the cost and
   the mismatch (row 8). This is also why the `ref` channel cannot be "fixed" by
   keys alone: its tables are 1024-sized.
2. **The image is padded twice.** `_prepare_raster` pads to 2048², then mtmd's own
   preprocessor re-derives its view from that already-square image (`base_size =
   hparams.image_size`). For a square-in/square-out 2048 image this is a bicubic
   round-trip at identical size — accepted noise (plan §10 finding 22); real
   drift would show up as `aspect_err_ink`, which it does not (§9).
3. **Opt-in only: the resample filter of that pad**
   (`MODCHIP_SVG_PREP_RESAMPLE=auto|bicubic|bilinear|lanczos|nearest|box`,
   default **bicubic** = the vendor's `Image.open` + `ImageOps.pad`). `auto` runs
   `svg_helper.detect_block_grid()` on the source — NEAREST down/up-round-trip,
   byte-exact comparison, so it is a falsifiable predicate and not a guess — and
   uses NEAREST only for a source that is provably on a k-px block grid
   (the four `pixel*` corpus images: k = 8/16/32/64; the other ten corpus images,
   a photograph and the anti-aliased bench renders: no match, so bicubic).
   Measured, 6 images × 3 repeats × 2 settings = 36 generations on the shipping
   artefacts, paired per-image medians (`iou_ink`): pixel set **+0.0232**
   (2/3 wins, one-sided bootstrap p = **0.261**), and `pixel_icon_64` got *worse*
   (−0.0553) — all inside the within-arm repeat spread of 0.077–0.4615. The
   earlier 5-vs-3-sample probe had shown `pixelated_icon` 0.884 vs 0.635
   (p = 0.018) and `geometric_logo` 0.622 vs 0.882 in the same switch, which is
   why a *detector* rather than a global filter. The paired run did not carry
   that far enough, so **the default is the vendor's bicubic** and `auto` is
   opt-in; the two control images' prepared rasters are byte-identical between
   the arms either way (`prepared_sha256` fairness rows in the run JSON).

---

## 8. Using it as an agent (token economy)

A trace is **100–3006 tokens** of raw SVG text (v2 gate range, all arms;
103–2001 on the shipping arm; per-image counts in the gate doc). The
agent should never pay that twice: the helper writes the file and returns a
**structural digest, never the SVG body** — the agent then *edits* the file at
`result.path` instead of re-reading it whole. `digest` = root tag, element
counts, path count, viewBox, content bbox, warnings — hard-capped (the helper
calls `svg_toolkit.digest(..., max_bytes=1280)`; the envelope stays ≤1.6 KB), and
every string scrubbed of `<|`-family control sequences so a traced screenshot of
an agent transcript cannot inject the gateway's DSML/tool literals
(`test_digest_scrubs_control_sequences`).

Three surfaces, one core:

```bash
# 1. CLI — ONE command, one JSON envelope on stdout (no --json flag to remember)
./modchip svg install                    # sha-verified weights → ${WORKSPACE_DIR}/models/svg
./modchip svg run icon.png -o icon.svg   # → {"ok":true,"path":…,"preview":…,"digest":{…}}
./modchip svg digest some.svg            # digest of an existing file, no GPU/server needed

# The input is anything the caller has: a raster, an http(s) URL, an existing
# .svg (re-traced into simplified hand-drawn paths) or text:<glyph> for an
# emoji/word. All of them are normalised to a centred raster under run/inbox/
# (MODCHIP_SVG_SVG_INPUT_PX, rsvg-convert). Every run also writes <out>.png:
# [source | trace] side by side. LOOK at that, or have a subagent describe it —
# reading the .svg costs ~900 tokens and proves nothing about the pixels.

# 2. MCP stdio server — add to any MCP-capable agent
{"mcpServers": {"raster-to-svg": {"command": "python3",
  "args": ["<repo>/scripts/mcp_raster_to_svg.py"]}}}
# (./modchip svg install publishes exactly this file as run/mcp_svg.json, and
#  ./modchip claude auto-attaches it via --mcp-config when the helper is installed)

# 3. Published tool schema — for clients that wire tools by hand
#    gateway/tools/raster_to_svg.json (documentation only; nothing loads it)
```

In the chat TUI, `/image <path>` (`scripts/chat.py`) runs the tracer and appends
only the ≤1800-byte `[svg-trace] path=… bytes=… valid=… digest=…` note as the user
message. Concurrency is single-flight (§5): while one agent traces, others queue
or get `warnings:["locked"]`. If the model is cut off mid-document, the helper
does **exactly one** resume+stitch pass; the envelope then says `resume_used`
and the digest names the last closed element.

---

## 9. Measured results (the bake-off gate)

**The definitive record is the v2 gate**: `benchmarks/results/unlimited_svg_preproc_gate_v2.json`, generated from `scripts/bench_unlimited_svg.py` on the 8C/16T Zen 5 host with **14 deterministic corpus images** (`corpus2`: the six published images, byte-identical, plus `pixel_icon_16/32/64`, `wordmark_small/large`, `barchart_dense`, `thin_strokes`, `document_layout`), **3 fresh-server-session repeats per arm** (14 × 3 × 3 = **126 generations**), `mode=icon`, `temp 0`, `max_tokens 30000`, per-image deadline 900 s, Tier-2 renderer `rsvg-convert`, paired/median rule (§6.3 as rewritten). The arms are the shipping artefact **V_A** and upstream's two shipped presets **V_U**/`V_UM` (their Q8_0 and their default MaxQ, on the engine build upstream actually releases, `--jinja`, hash-verified against upstream's published `SHA256SUMS.txt`); the fairness assertion is in the JSON notes: all 14 `prepared_sha256` digests are byte-equal across all three arms. `V_B`/`V_C` (the markldn reference channel) were not re-run; the original 6-image/1-sample `v1` gate that measured them is kept below as history.

### Arms (log-derived provenance + sha pins, from the v2 JSON)

| Arm | binary (`sha256[:12]`) | weights (`sha256[:12]`) | template | port | provenance from the arm's own server log |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V_A** (ships) | `llama-server-modchip-svg` `4e8c28d7700e` | local Q8_0 `de96fc744bad` + 2048 mmproj `e4864acef2c7` (manifest: **ok**, 2/2 pins matched) | baked `vendor` template, no `--jinja` | 8790 | `load_hparams: image_size:  2048`, **no `preproc_tiles:` line → tiles 0** |
| **V_U** | `llama-server-modchip-v33-portable` `e859d714b405` | upstream Q8_0 `40aea257868f` + upstream mmproj `082dc073ece4` | `jinja` (GGUF template re-rendered from `/slots`: `'<｜begin▁of▁sentence｜>\n SVG:'` — the vendor literal) | 8794 | `image_size: 1024` **and** `preproc_tiles:  2 - 32` |
| **V_UM** | same `e859d714b405` | upstream MaxQ `282a9b9baa0b` + same upstream mmproj `082dc073ece4` | `jinja` (same rendered prompt) | 8795 | `image_size: 1024`, `preproc_tiles:  2 - 32` |

### Means across the 14-image corpus (42 rows per arm)

| Arm | `valid_xml` / `truncated` / `n_image_elems` | mean `aspect_err_ink` | mean `iou_ink` | mean `mae_luma` | decode t/s | prompt tok | prompt s | wall s | mean tokens |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **V_A** | 42 / 0 / 0 | 0.2396 | **0.7044** | **0.0565** | 54.4 | 1060.1 | 20.00 | 32.3 | 631.7 |
| V_U | 42 / 0 / 0 | 0.2486 | 0.6408 | 0.0656 | 49.3 | 1916.1 | 20.16 | 33.6 | 621.7 |
| V_UM | 42 / 0 / 0 | 0.2207 | 0.6224 | 0.0746 | 52.0 | 1916.1 | 21.12 | 33.2 | 589.7 |

Tier-1 is clean for every arm on every repeat (42/42 `valid_xml`, 0 truncated,
0 `<image>` elements), and no row was excluded from the pairing: **all 14 images
paired against both baselines** (`rows_excluded: []`).

### Verdict: `FALLBACK_REF` (exit 10, `passed: true`, winner `V_A`) — NOT RESOLVED at 14 images

The §6.3 rule blocked on the **best** baseline actually run (`V_U`, quant-matched
upstream Q8_0):

| paired `iou_ink` (median over 3 repeats) | mean Δ | wins | bootstrap p (1-sided) | 95% CI | verdict clause |
| :--- | :--- | :--- | :--- | :--- | :--- |
| V_A vs **V_U** | **+0.0581** | 11/14 | **0.058** | [−0.0161, +0.1283] | Δ > 0 ✓, Δ ≥ 0.02 ✓, **p < 0.05 ✗** |
| V_A vs **V_UM** | +0.0710 | 11/14 | 0.064 | [−0.0212, +0.1681] | same: fails only the bootstrap |

The paired `aspect_err_ink` guard (blocking, vs the best baseline V_U) **held**:
mean paired Δ **−0.0223** (ours better on average). Against `V_UM` it is
+0.0115 — reported, not blocking, because the rule blocks on the best baseline
and MaxQ is not it. Noise quant (within-arm repeat spread of `iou_ink`, worst
image): **V_A 0.2946**, V_U 0.3551, V_UM 0.3648 — a per-image delta inside that
band is not evidence, which is why the paired bootstrap, not the per-image
table, decides.

**Sensitivity of the verdict (the honest headline).** The *same* 14 images gave
`SHIP_LOCAL` at 2 repeats × all arms (mean Δ +0.0607, p = 0.0317; archived at
commit `32acf55`), `FALLBACK_REF` after a third repeat for V_A/V_UM only
(+0.0537, p = 0.067 — asymmetric medians), and `FALLBACK_REF` at the symmetric
3×3 state above (+0.0581, p = 0.058). The direction is stable (Δ > 0, 11/14
image wins, guard held, in every state); the significance sits exactly on the
0.05 boundary and flips with single samples. Per the rule, **OURS vs upstream
Q8 is NOT RESOLVED at 14 images** — and vs upstream MaxQ neither (+0.0710 is
the largest margin but its bootstrap is weaker, p = 0.064). The rule's answer
is `FALLBACK_REF`, *a legitimate passing outcome*: the vendor-faithful 2048
single view is not yet *statistically* shown to beat upstream's shipped preset
at this image count, even though it leads on every summary the old gate
reported. `paper_promotion: true` is set mechanically (mean Δ +0.058 ≥ 0.05)
— that clause is met only at the same borderline number, so **M9 paper
promotion is NOT taken** while the ship verdict is `FALLBACK_REF`; what the
run asks for is *more images*, not more repeats.

### Where the win comes from (per-image medians, 3 repeats)

| image | `iou_ink` V_A | V_U | V_UM | Δ vs V_U | `aspect_err_ink` V_A | V_U | V_UM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| barchart | 0.9782 | 0.7766 | 0.8075 | **+0.2016** | 0.0025 | 0.0038 | 0.0051 |
| barchart_dense | 0.9800 | 0.8920 | 0.8612 | +0.0880 | 0.0000 | 0.0024 | 0.0049 |
| document_layout | 0.5989 | 0.5718 | 0.5827 | +0.0271 | 1.2334 | 1.3941 | 0.8789 |
| geometric_logo | 0.8882 | 0.8678 | 0.8228 | +0.0204 | 0.0186 | 0.0262 | 0.0366 |
| icon_ring | 0.8101 | 0.5502 | 0.5684 | **+0.2599** | 0.0000 | 0.0897 | 0.0987 |
| nested_shapes | 0.8480 | 0.7459 | 0.7603 | +0.1020 | 0.0434 | 0.0335 | 0.0121 |
| pixel_icon_16 | 0.8867 | 0.8249 | 0.8838 | +0.0618 | 0.0333 | 0.0333 | 0.0000 |
| pixel_icon_32 | 0.8806 | 0.9342 | 0.8333 | −0.0536 | 0.0000 | 0.0714 | 0.0312 |
| pixel_icon_64 | 0.5263 | 0.7391 | 0.7115 | **−0.2128** | 0.0909 | 0.0000 | 0.0833 |
| pixelated_icon | 0.6572 | 0.8339 | 0.9244 | **−0.1768** | 0.0039 | 0.0000 | 0.0312 |
| thin_strokes | 0.1415 | 0.0410 | 0.0620 | +0.1004 | 0.0093 | 0.0593 | 0.0316 |
| wordmark | 0.3049 | 0.3027 | 0.3081 | +0.0022 | 0.7612 | 0.7612 | 0.7612 |
| wordmark_large | 0.9396 | 0.6398 | 0.3930 | **+0.2998** | 0.0057 | 0.0402 | 0.0664 |
| wordmark_small | 0.3615 | 0.2688 | 0.2883 | +0.0927 | 0.9004 | 0.9004 | 0.9004 |

The mean margin is carried by `barchart`, `icon_ring`, `wordmark_large` and
`nested_shapes` (+0.10 … +0.30) and is dragged down almost entirely by the
coarse pixel-art images: **`pixel_icon_64` (−0.21) and `pixelated_icon`
(−0.18) lose to both upstream presets** — the same asymmetry the resample
probe saw (§7 deviation 3: `auto` helping `pixelated_icon`, hurting
`pixel_icon_64`); at the shipped bicubic default the single view now *loses*
these two images, which is exactly the kind of per-image trade a mean used to
hide. Text is no longer the weak case it was: `wordmark_large` is our biggest
single win (+0.30 vs V_U, +0.55 vs V_UM — MaxQ collapses to a `<text>` trace
on 2 of 3 samples there).

**`wordmark`'s 0.7612 is explained — it is a metric artefact, not a model
failure.** For `wordmark` and `wordmark_small` *every arm on every repeat*
traces the word as a `<text>` element (correctly: `data-ocr="vector"`) instead
of letter paths. `svg_toolkit.content_bbox` counts geometry, drops the
full-canvas background path (≥ 99.5 % rule), and with no geometry left falls
back to the **square canvas** — so `aspect_err_ink = |1 − 4.188|/4.188 =
0.7612` for `wordmark` (corpus ink aspect 4.188) and `|1 −
10.043|/10.043 = 0.9004` for `wordmark_small` (verified: the function returns
`(0, 0, 1024, 1024)` for the stored traces). Identical across arms and repeats
(spread 0.0) by construction. The low `iou_ink` on those two images *is* real:
`rsvg-convert` renders the text at its natural aspect (~1) while the corpus
ink is stretched to 4.2:1 / 10:1.

### Cost (means over the 42 rows per arm; peak RSS from `/proc/<pid>/status` `VmHWM` sampled at 3 s across the whole gate)

| Arm | prompt tok | prompt eval s | decode t/s | wall s | gen tok | peak VmHWM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| V_A | 1060.1 | 20.00 | 54.4 | 32.3 | 631.7 | **12,155,224 kB = 11.59 GiB** |
| V_U | 1916.1 | 20.16 | 49.3 | 33.6 | 621.7 | 9,876,328 kB = 9.42 GiB |
| V_UM | 1916.1 | 21.12 | 52.0 | 33.2 | 589.7 | 9,134,464 kB = 8.71 GiB |

Our 2048 single view sends ~0.86 k fewer vision prompt tokens than upstream's
1024-overview-plus-tiles path (1060 vs 1916) for the same ~20 s prompt eval,
and costs ~2.2 GiB more peak RSS (11.59 vs 9.42) — the price of the
vendor-faithful view is now mostly the 6436 MiB graph, not prompt bytes.

### History: the original 6-image gate (`v1`, superseded as the gate record)

The first published gate (`unlimited_svg_preproc_gate_v1.json`,
`generated_at 2026-12-04T20:47:25Z`) ran 6 corpus images × 1 sample against
the markldn `V_B` reference with the pre-rewrite unpaired rule. Its numbers —
mean `iou_ink` **0.7952** (V_A) vs **0.6142** (V_B), margin +0.181,
`SHIP_LOCAL` — are **superseded**: the same command re-run flipped the verdict
(a 6-image mean is noise at temp 0, see the repeat-swing table above), which is
what forced the paired/median/best-baseline rewrite. Its `V_B`/`V_C` arms were
not re-run in `v2`. The v1 arms and means, for provenance:

| Arm | binary (`sha256[:12]`) | weights | template | port | provenance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| V_A (then: no baked template) | `llama-server-modchip-svg` `a3e8b816fe28` | local Q8_0 `f041a4199cf4` + 2048 mmproj `e4864acef2c7` | `passthrough` | 8790 | `image_size: 2048`, tiles 0 |
| V_A2 | same | sft Q8_0 `89cd597b5328` + same mmproj | `sft` | 8791 | `image_size: 2048`, tiles 0 |
| V_B (ref) | `llama-server-baseline` `3b4e4b58339a` | markldn Q8_0 `e35778a7dd13` + mmproj `e227ad3627b1` | `passthrough` | 8792 | `image_size: 1024`, `preproc_tiles: 2 - 9` |

| Arm (v1) | aspect_err | iou | mae | decode t/s | prompt s | wall s | tokens |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| V_A | 0.1369 | 0.7952 | 0.0480 | 55.30 | 24.59 | 34.61 | 536.3 |
| V_A2 | 0.1501 | 0.5871 | 0.0855 | 57.50 | 24.06 | 34.42 | 572.2 |
| V_B | 0.1484 | 0.6142 | 0.0851 | 53.67 | 13.26 | 24.32 | 561.7 |

The v1 `decision.rule` text (unpaired mean, literal `V_B`) and the
**label correction** it carries stay valid as history: the vendor prompt is the
literal `"<image> SVG:"` (`modeling_unlimitedsvg.py:741` uses
`sft_format='plain'`), which *is* what the `passthrough` template writes — so
**V_A = the shipping artefact and V_A2 = `--template sft` = the hypothesis
arm** (the plan's §6.2 table has these two swapped; the names are kept).

**Template result (v1 gate; V_A vs V_A2, decision 14 settled by measurement):** identical
Tier-1 behaviour, but the SFT-wrapped model's mean `iou_ink` is **0.5871** vs the
passthrough model's **0.7952** (and `mae_luma` 0.0855 vs 0.0480) — the
`<|User|>…<|Assistant|>` wrapping *degrades* traces, consistent with the vendor
calling `model.infer()` with the plain format. `passthrough` ships.

**What `passthrough` ships today is the `vendor` template** (upstream `6f5b3a8`
adopted): same prompt for every request the helper makes, but it renders a
content *array* part-by-part (image → media marker, text → text, in order)
instead of `{{ m['content'] }}`, which under Jinja turns an array into a Python
repr. `passthrough` stays the converter's `--template` default; N4 builds the
shipping artefacts with `--template vendor` and stamps `converter.chat_template`
in the manifest. `scripts/test_svg_chat_template.py` renders all of them.

### Two `content_bbox` bugs the first gate run exposed (and what they did to the verdict)

`aspect_err_ink` is the Tier-1 discriminator, so these parser bugs sat *inside
the gate*. Both were found by running the gate, and the numbers above are from
the **fixed** metric (commit *“the content box must be the trace, not the canvas”*):

1. **The backdrop was counted as content.** Unlimited-SVG opens every document
   with a full-canvas white path (`<g id="background"><path d="M0 0H1024V1024H0Z"`).
   Merged into the content box it made that box the canvas *for every arm*, so
   the first run's `aspect_err_ink` was **identical across V_A/V_A2/V_B to 15
   significant digits** (all `0.14149305070800997`) — the metric was measuring
   the vendor's 2048 padding, not the trace, and the rule
   `aspect_err_ink(V_A) ≤ aspect_err_ink(V_B)` had degenerated into an
   equality-of-noise test. Fix: drop elements covering ≥ 99.5 % of the canvas,
   unless that is all there is.
2. **Arcs were boxed by their endpoints only, understating geometry.** The
   `icon_ring` donut is `M512 142A370 370 0 1 1 512 882 …` — two 180° arcs
   sharing an x — so a perfect circle boxed as 20 px wide: `aspect_err_ink` 0.97
   for a *correct* trace, and V_A would have lost the `≤ V_B` clause to a parser
   bug. Fix: the endpoint-to-centre reparametrisation of SVG 1.1 F.6.5/F.6.6
   adds the axis extremes the sweep actually passes through (bounding-box
   geometry, not a rasteriser — §5 of the plan's renderer objection still
   stands). `icon_ring` went 0.97 → 0.0.

### Reproduce

```
SVG_BENCH_BIN_V33=<workspace>/bin/llama-server-modchip-v33-portable WORKSPACE_DIR=<workspace> MODCHIP_SVG_DIST=<dist> python3 scripts/bench_unlimited_svg.py --variants V_A,V_U,V_UM --corpus ${MODCHIP_SVG_DIST}/bench/corpus2 --repeats 3 --max-tokens 30000 --image-deadline 900 --mode icon --temp 0 --out benchmarks/results/unlimited_svg_preproc_gate_v2.json --md benchmarks/QUALITY_GATE_UNLIMITED_SVG.md
```

(The command is the v2 JSON's `reproduce` field verbatim; `<workspace>`/`<dist>`
are placeholders for the OPSEC-safe substitution of `${WORKSPACE_DIR}` /
`${MODCHIP_SVG_DIST}`; `SVG_BENCH_BIN_V33` pins the upstream arms to the
portable engine build their recorded sha identifies.) Per-image means are
stable to the displayed digits only across the same weights; greedy `temp=0` on
CPU is not bit-reproducible token output — measured within-arm repeat spread up
to 0.29 `iou_ink` on a single image — which is why the gate is a *paired
margin rule against the best baseline actually run*, decided by a bootstrap
over images, not against frozen numbers.

---

## 10. Not yet ported (Windows / Apple Silicon / Fedora)

Linux x86-64 (AVX-512, Zen 5) only. Everything here is deliberately structured
so a port is a *build + re-gate*, not a redesign — but nobody has done one, and
plan decision 16 explicitly kept the ports out of this pass:

- **Engine**: [`scripts/build_svg_engine.sh`](../scripts/build_svg_engine.sh) uses
  the same `-march=skylake-avx512` flag block as
  [`scripts/build_zen5_llama.sh`](../scripts/build_zen5_llama.sh). The 3-hunk patch
  is pure upstream C++ in `tools/mtmd/` and should apply anywhere the pinned
  engine builds —
  but the F12/F14 fix needs **per-platform empirical confirmation** (the same
  `-lv 4` log check), which only exists here. The `windows/`, `apple-silicon/`,
  and `fedora/` trees of this repo are untouched by this helper.
- **Runtime**: `svg_helper.py` assumes `/proc/meminfo` (RAM gate), `flock`, and
  `taskset`/`_cpu_topology.py` core pinning — Linux idioms. A port needs
  platform twins (`sysctl hw.memsize`, `posix` locks, macOS/Windows affinity),
  and the RAM-gate number (13 GiB, §5) was measured with **this** box's 6.3 GiB
  CPU mtmd graph — a Metal/CUDA offload changes it completely.
- **Weights**: the converter and the mmproj are platform-neutral (pure CPU torch
  + numpy); the `${MODCHIP_SVG_DIST}` artefacts ship as-is.

---

## 11. To absorb at the next real release

Nothing in this list can be done "in passing" — each item is release-critical
mechanics from [`docs/RELEASE_PROCEDURE.md`](RELEASE_PROCEDURE.md). **M9 of the
plan is a documented deferral**; the concrete pending edits are:

1. **Issue template**: add `unlimited-svg` to the preset placeholder in
   [`.github/ISSUE_TEMPLATE/bug_report.yml`](../.github/ISSUE_TEMPLATE/bug_report.yml)
   (`model_preset` input, ~line 33) — required by Gate 3's template row.
2. **README / FAQ rows**: this doc, the README section and the FAQ Q&A are in
   place; a version bump must re-sync the matrix/banner mentions per Gate 3's
   Mandatory Sync Matrix (they currently introduce **no** version string on
   purpose, so `check_version_and_build_parity` stays green pre-release).
3. **Paper promotion decision (plan §6.3 rule)**: `paper/main.tex` has no
   Unlimited-SVG section yet. The rule is promote iff mean `iou_ink` margin over
   `V_B` ≥ 0.05 **or** `aspect_err_ink` improvement ≥ 3×; §9 records that the
   measured `iou_ink` margin satisfies the first clause (`paper_promotion: true`
   in the gate JSON), so the promotion is **owed** — the owner still decides at
   release time (LaTeX → PDF → `arxiv-submission.tar.gz` rebuild chain).
4. **Fold the hunks** into the unified `patches/llama-modchip-v3.3.patch` (Gate 1:
   regenerate cleanly, re-hash, update `release_manifest.json:patch_sha256`,
   README, RELEASE_NOTES, `cmd_checksums`) — until then the helper patch lives in
   `patches/upstream/` precisely so the *current* manifest stays byte-honest.
5. **Re-pin the model channel**: publishing a `Synchopate` GGUF repo of the two
   local artefacts (an **open owner decision**, plan §11) would replace the
   "build from source" instruction with a pinned `MODEL_REV` + sha triple
   (Gate 0), turning `scripts/svg_helper_manifest.json`'s `local` channel into an
   ordinary downloadable preset. Until it happens, `local` (this conversion) is
   the only shipping channel and the M5 preflight checks stand in for the
   `MODEL_REV` rule.
6. **Per-platform ports** (§10) — the other open owner decision from plan §11.
