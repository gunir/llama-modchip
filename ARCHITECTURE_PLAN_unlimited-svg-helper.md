# ARCHITECTURE PLAN — `Unlimited-SVG` raster→vector helper (local-first, lands on `main`, manifest stays v3.2.5)

**Revision:** v3 (post red-team; §10 records every critique and its disposition)

## 0. Summary

We add [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) — MIT, ungated, 3,336,106,240 params total / **~0.5 B active** (DeepSeek-V2 MoE text, 12 L × 1280 × 64 routed + shared experts, top-6) with a DeepEncoder vision tower (SAM-ViT-B ⊕ CLIP-L-14-224) that autoregressively emits complete `<svg>` documents — to llama-modchip as an **additive, locally built, locally used raster→vector helper component**, never as a chat-model menu entry. Three pieces make it usable. (1) A **local HF→GGUF conversion** of the vendor checkpoint producing a `deepseek2-ocr` text GGUF (Q8_0) plus an **mmproj whose SAM/CLIP position tables are baked for the vendor's 2048 px single-view recipe** and which declares `clip.vision.preproc_image_size=2048` / `preproc_min_tiles=0` / `preproc_max_tiles=0`. (2) A **2-hunk upstream patch** (`patches/upstream/unlimited-svg-mtmd-v1.patch`) that makes llama.cpp b12604 *honour* that resolution and *skip* the tiling branch — because at that commit `hparams.image_size` is hard-assigned to `1024` inside the deepseekocr case and `KEY_PREPROC_IMAGE_SIZE` (which already exists, `tools/mtmd/mtmd-impl.h:59`) is never read there, while the tiling branch fires on image size alone. (3) A **helper runtime** (`scripts/svg_helper.py`, `modchip svg`, an MCP stdio server) that an **agent** calls with a file path and from which it receives a ≤1.5 KB structural digest plus the output path — never the vector body. Why this shape: the specialist is ~10× cheaper per token than the chat model it assists, so it should pay the 10 K-token cost once, and the expensive context should only ever see a summary and then surgically edit the file. No publishing: `release_manifest.json` and the v3.2.5 patch/artifact hash parity remain untouched and green.

---

## 1. Verified ground truth

Everything below was read from source or a live endpoint at the cited ref. Items marked **[corrected in v3]** were wrong in v2.

### 1.1 Target model (vendor contract — treat as normative)

| # | Fact | Evidence |
|---|---|---|
| F1 | Host = AMD Ryzen 7 9700X, Zen 5, 8C/16T; `avx512f/bw/vbmi/vbmi2/vnni/bf16/vpopcntdq` present | `/proc/cpuinfo` |
| F2 | **[corrected in v3]** `MemTotal` = **60.43 GiB**, `MemAvailable` ≈ 41.5 GiB at review time | `/proc/meminfo` |
| F2b | Repo volume (`/dev/sdb3`, holds `${REPO_ROOT}`) = 24 G total, **5.7 G free**; secondary volume (`/dev/sda1`) = 477 G, **442 G free** | `df -h` |
| F3 | Checkpoint `baidu/Unlimited-SVG`: HTTP 200, ungated, **MIT**, `pipeline_tag: image-text-to-text`, `model_type: deepseek_vl_v2`, single `model-00001-of-000001.safetensors` = **6,672,547,088 B**; custom code files `modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`, `conversation.py`, `processor_config.json` (no `preprocessor_config.json`) | `https://huggingface.co/api/models/baidu/Unlimited-SVG?blobs=true` |
| F4 | Text side: 12 L, `hidden 1280`, 64 routed + shared experts, `top-6`, `moe_intermediate 896`, `ffn_intermediate 6848`, `vocab 129280`, `max_position_embeddings 32768`, MHA (no MLA), 10 heads | `…/raw/main/config.json` |
| F5 | **Sampling contract (verbatim)**: greedy by default (`do_sample=False` / `temperature=0`), `max_new_tokens=30000`, `no_repeat_ngram_size=0`, `repetition_penalty=1`, `top_p=1`, `top_k=0`; temperature guidance **CAD/diagram/chart `0–0.3`**, **photo `0.5–0.8`** ("to avoid repetitive loops and encourage more varied strokes") | vendor README lines 69–83, 146–147, 266–267 |
| F6 | **Preprocessing contract (verbatim)**: composite alpha onto white; `ImageOps.pad` long edge → 2048 preserving aspect; centre on **gray 2048×2048** canvas; **no tiling**; prompt literally `"<image> SVG:"`; call args `base_size=2048, image_size=2048, crop_mode=False, eval_mode=True` | vendor README lines 64–67, 160–162, 264 |
| F7 | **The 2048 view compresses to exactly 1024 LLM tokens** ("DeepEncoder compresses an entire 2048 × 2048 image into just 1024 vision tokens") | vendor README line 56 |
| F8 | Vendor's own serving recipe: `--limit-mm-per-prompt '{"image":1}'`, `--max-model-len 32768`, **`--max-num-seqs 1`**; request `temperature=0, top_p=1, max_tokens=30000, top_k=0, repetition_penalty=1` | vendor README lines 221, 266–267 |
| F9 | Vendor pins an old stack (`torch==2.6.0 transformers==4.46.3 tokenizers==0.20.3 pillow==13.0.0`) under `uv venv --python 3.12` | vendor README lines 90–95 |

### 1.2 llama.cpp `46eb1742d` (b12604 — our pinned runtime base, `release_manifest.json:upstream_llama_cpp.commit`)

| # | Fact | Evidence |
|---|---|---|
| F10 | Arch support is **native**: `src/llama-arch.cpp:89` `LLM_ARCH_DEEPSEEK2OCR ↔ "deepseek2-ocr"`, `src/models/deepseek2ocr.cpp` present; mtmd projector table `tools/mtmd/mtmd-impl.h:685` `{ PROJECTOR_TYPE_DEEPSEEKOCR, "deepseekocr" }` | raw source at the full sha `46eb1742db6d2caec1bfa848c5702b1bdcc815e5` |
| F11 | **[corrected in v3]** Preproc key macros **already exist in underscore form**: `mtmd-impl.h:57` `KEY_PREPROC_MIN_TILES "clip.vision.preproc_min_tiles"`, `:58` `KEY_PREPROC_MAX_TILES "clip.vision.preproc_max_tiles"`, `:59` `KEY_PREPROC_IMAGE_SIZE "clip.vision.preproc_image_size"`, `:60` `KEY_PREPROC_TILE_SIZE "clip.vision.preproc_tile_size"` | same |
| F12 | **[corrected in v3 — this is the actual bug]** Inside `case PROJECTOR_TYPE_DEEPSEEKOCR` (`tools/mtmd/mtmd-model.cpp:1207-1238`) the code hard-assigns `patch_size=16; image_size=1024; warmup_image_size=1024; image_pad_color={127,127,127}; preproc_min_tiles=2; preproc_max_tiles=9; preproc_tile_size=640; eps=1e-5f;` and then reads **only** `KEY_PREPROC_MIN_TILES` and `KEY_PREPROC_MAX_TILES` — `KEY_PREPROC_IMAGE_SIZE` and `KEY_PREPROC_TILE_SIZE` are *not* read in that case, so a GGUF cannot express a 2048 global view. Ends with `GGML_ASSERT(min>=0 && min<=max && max<=256)` → **`min=0,max=0` is legal** | same, lines 1207–1238 |
| F13 | The preprocessor binds `base_size(hparams.image_size)`, `tile_size(hparams.preproc_tile_size)`, `min_tiles`, `max_tiles` at construction (`tools/mtmd/mtmd-image.h:286-293`) | same |
| F14 | **[the reason a second hunk is needed]** `mtmd_image_preprocessor_deepseekocr::preprocess` emits the overview at `base_size`, then **unconditionally** enters the tile branch when `img_size.width > tile_size \|\| img_size.height > tile_size` (`mtmd-image.cpp:1673`, no `max_tiles > 0` test). With `max_tiles=0`, `get_target_ratios()` (`:1408-1432`) returns an **empty** vector, `find_closest_aspect_ratio` (`:1435-1457`) then returns its default `{1,1}`, and the code resizes the input to `tile_size × 1 = 640×640` and appends that as an extra tile — i.e. `max_tiles=0` alone silently injects a 640 px tile, it does not disable tiling | same |
| F15 | `common/arg.cpp` at this sha contains **zero** occurrences of `tiles` → no CLI flag can substitute for the patch | grep over raw `common/arg.cpp` |
| F16 | mtmd is compiled into the server: `tools/CMakeLists.txt` `add_subdirectory(mtmd)` under the tools tree, `tools/server/CMakeLists.txt:40` links `mtmd`; root `CMakeLists.txt:263-270`'s `LLAMA_BUILD_MTMD` is only a *standalone packaging* switch (default OFF, irrelevant) | raw CMakeLists at b12604 |

### 1.3 Third-party artefacts (read from GGUF headers over HTTP `Range`, HTTP 206)

| # | Fact |
|---|---|
| F17 | `markldn/Unlimited-SVG-GGUF` @ `f54081eec87ea8d3d93a6103e026ef5bdd2ee8f8`: `Unlimited-SVG-Q8_0.gguf` **3,125,988,384 B**, sha256 `e35778a7dd13d9cf1fa2a506e918c3d665d90226a5054f36d1a410db0dcfcaa1`, `general.architecture = deepseek2-ocr`, tensor types `f32`+`q8_0` only. `mmproj-Unlimited-SVG-F16.gguf` **825,245,696 B**, sha256 `e227ad3627b131b3cf6b3a97d15135f30cacd45df3925b377bfbd15d1805f13a`, `clip.projector_type = deepseekocr`, **no `preproc_*` keys at all**, `v.sam.pos_embd.weight [768,64,64,1]` (= 64×16 = **1024 px view**), `v.position_embd.weight [1024,257]` |
| F18 | **Why markldn is the degraded path** — it writes no `preproc_*` keys, so F12's hard-coded `1024 / 2 / 9 / 640` stand, and its own position tables are 1024-sized. Not a key-name mismatch (v2 claimed that; wrong) |
| F19 | `Xylolabs/Unlimited-SVG-GGUF`: `mmproj-Unlimited-SVG-BF16.gguf` 867,582,080 B, `clip.projector_type = unlimitedsvg` (**unknown to b12604** → `PROJECTOR_TYPE_UNKNOWN`), `preproc_min_tiles=0`, `preproc_max_tiles=0`, `preproc_image_size=2048`, `v.sam.pos_embd.weight [768,128,128,1]`, `v.position_embd.weight [1024,1025]`. Q8_0 3,125,988,640 B. Their README requires `llama.cpp @ ce94c09` + their own patch |
| F20 | We therefore copy from Xylolabs **only the numeric fact that a 2048-grid mmproj is `[768,128,128,1]` + `[1024,1025]`**, and use their file as a *value oracle* for our interpolation (step 4). We never run their artefact |

### 1.4 Host environment

| # | Fact |
|---|---|
| F21 | **Absent:** `cmake`, `ninja`, `docker`, `podman`, `git-lfs`. **Present:** `gcc 16.2.1`, `git`, `curl`, `rsvg-convert` (librsvg-2 + libcairo + pangocairo), `firefox` |
| F22 | `python3` resolves to a **pre-existing user venv** (first on `PATH`) whose `bin/python3` → `/usr/bin/python3` → **CPython 3.14**; its `lib/python3.14/site-packages` has `numpy 2.5.5`, `pillow 13.0.0`, `pip 26.2.2`; **`torch 2.11.0+cpu` sits under `lib/python3.12/site-packages` and `/usr/bin/python3.12` no longer exists**; that venv's `bin/pip` shebang points at a path that no longer exists (`bad interpreter`) ⇒ all pip use must be `"$PY" -m pip` |
| F23 | `"$PY" -m pip install --dry-run torch` against the PyTorch CPU index resolves **`torch 2.15.0+cpu`** for CPython 3.14 ⇒ installable |
| F24 | `rsvg-convert` present, but external binaries are **not** to be depended upon (owner constraint: portable across PCs) |

### 1.5 Repo invariants that constrain the design (all re-checked)

- `modchip`: help = its own comment header via `cmd_help` `:810-812` (`awk 'NR>1 && /^#/{…;next} NR>1{exit}'` → prints *until the first non-comment*, so **adding header lines is safe, no range bump needed**); model path/SHA vars `:62-91`; `resolve_default_model()` `:94-132` (fallback `QWEN38_32GB_MODEL` `:130`); `cmd_setup` `:203-215`; `cmd_start` `:217-431` (launch `:329`, pid `:330`, `printf … > "$DEFAULT_MODEL_FILE"` `:319`/`:332`); `cmd_stop` `:433-478` — pid loop `:436` `for pf in "$GATEWAY_PID_FILE" "$SERVER_PID_FILE"`, and **`:453` `pkill -u "$(id -u)" -f "${esc_ws}/bin/llama-server"` is an unanchored full-argv regex**; `cmd_status` `:480-497`; endpoint scans `:174`/`:194` (`for p in "$GATEWAY_PORT" "$SERVER_PORT" 8080 8001`); `cmd_chat` `:533-536` (`exec python3 "${REPO_ROOT}/scripts/chat.py" "$@"` — **cwd is the user's, not the repo's**); `cmd_claude` `:561-647` (family chain `:577-631`; `extra_flags` is **reassigned** at `:636-638`); `cmd_checksums` `:770-803`; dispatch `:817-838`; chat binary path `${WORKSPACE_DIR}/bin/llama-server-nemotron` `:228`/`:511`; `PID_DIR="${WORKSPACE_DIR}/run"` `:31`.
- `install.sh`: usage header is **exactly lines 2–28** (line 28 = the closing `# ====` rule) and `-h` prints `sed -n '2,28p' "$0"` at **`:158`**; arg parse `:108-166`; RAM→default `:303-315`; menu `:317-371` (prompt `:350`, case `:353-366`, error `:364`); preset case `:393-575` (`1|qwen38-64gb` `:394` … `9|monza` `:514`; stale valid-list `:570-574`); mmproj append `:576-581`; download loop `:748-870` (`SHARD_URL` `:826`); one generated `start_server.sh` `:943-1205` (its own `taskset`/`-c`/`-t`/`--flash-attn` at `:1167-1200`, `FLASH_ATTN_MODE` `:1040`/`:1071`/`:1097`); next-steps print `:1224-1235`; free-RAM read `awk '/MemAvailable:/ {print $2}' /proc/meminfo` at `:1097`.
- `scripts/llama_modchip.py`: `inspect_gguf` def `:233`, `general.architecture` read `:269` — **never raises on an unknown arch** (all `.get(...)`); `LLAMACPP_HARDCODED_NORM_W_ARCHS` `:355-358` contains `"deepseek2"` but **not** `"deepseek2-ocr"`; `compute_modchip_profile` `:833` with cert thresholds `84,92,96`/`80,90,95`/`78,88,94` at `:855-861`; `build_launch_command` `:1094` emits `--mmproj`/`--jinja` **only** under `arch == "qwen4exp"` `:1194-1202`. `inspect_gguf` is called by `--audit` and the TUI, so it must not exit.
- `scripts/preflight_release_check.py`: `check_version_and_build_parity` `:115`; `check_hashes_and_pinned_revs` `:292-348` (`MODEL_REV` 40-hex `:300-305`, triple-SHA enforcement `:336-348`); `check_links_and_dead_refs` `:521-556`; `check_syntax_and_tests` `:581-660` (`bash -n` `:587-592`; AST-parses **every tracked `.py` with `sys.executable`**; `unittest discover` for `gateway`/`kv_cache`/`scripts`, `Ran 0 tests` = fail); `check_opsec` `:664-701` with `OPSEC_FORBIDDEN_PATTERNS` `:52-64` — the home-dir regex is `/(?:home|Users)/(?!user|youruser|ubuntu|runner|llama|dev|alice|bob)[A-Za-z0-9._-]+/`, which **matches `/media/x/home/<name>/` too**; `check_clean_git` `:824-827` (wired unless `--allow-dirty`).
- `.github/workflows/preflight.yml`: `python-version: "3.11"`, apt `poppler-utils g++`, `pip install numpy`, runs `--strict --run-cpp-tests` **on push to `main`**. ⇒ **Every tracked `.py` in this plan must parse and import under CPython 3.11 with numpy only.**
- `gateway/sse_gateway.py`: `UPSTREAM_BASE` `:19`; tool schemas built **only** from the client `tools` array `:2145-2149`; DSML/`<tool_call>` parsing `:310-500`; `gateway/test_dsml_tool_calls.py:116-121` greps literal prompt strings out of that file.
- `scripts/chat.py`: slash commands are an `if` chain at `:911-936` (`/exit` `:911`, `/reset` `:913`, `/model` `:918`, `/think` `:929`), user text appended at `:936`, request payload `:579-586`. There is **no** TUI command table and **no** image/vision handling anywhere.

---

## 2. System boundaries

```mermaid
graph TB
  subgraph AGENT["Agent side — the token-cheap caller"]
    A1["coding agent (MCP client / shell)"]
    A2["scripts/chat.py TUI (/image)"]
  end

  subgraph CORE["scripts/svg_helper.py — single entry point"]
    B1["_prepare_raster(): alpha→white, pad→2048² gray (F6)"]
    B2["ensure_svg_server(): identity + RAM gate + flock + autostart"]
    B3["POST /v1/chat/completions (data-URL image), vendor sampling (F5)"]
    B4["validate + tidy + digest (≤1536 B, control-seq scrubbed)"]
  end

  subgraph SVC["scripts/start_svg_server.sh — one literal argv list (N20)"]
    S1["llama-server-modchip-svg :8790<br/>-c 32768 --mmproj … --no-mmproj-offload"]
  end

  subgraph BIN["workspace/bin"]
    E1["llama-server-modchip-svg = b12604 + modchip-v3.2 patch + svg 2-hunk patch"]
    E2["llama-server-baseline = pristine b12604 (bake-off V_B/V_C only)"]
    E3["llama-server-nemotron — EXISTING chat binary, NOT rebuilt"]
  end

  subgraph OFF["Offline build + gate"]
    O1["build_unlimited_svg_gguf.sh → convert_unlimited_svg.py"]
    O2["bench_unlimited_svg.py → benchmarks/results/*.json"]
  end

  A1 -->|"raster_to_svg(image_path)"| B1 --> B2 --> B3 --> S1 --> E1
  E1 -->|"raw <svg> text"| B4 -->|"digest + path (never the body)"| A1
  A2 --> B1
  O1 --> E1
  O2 --> E1
  O2 --> E2
  A1 -.->|"chat (unchanged path)"| C2["gateway :8787"] --> E3
```

**Boundary rules**

1. **Never a chat model.** The SVG artefacts are absent from `resolve_default_model()` (`modchip:94-132`), from the `install.sh:317-371` menu, from `cmd_claude`'s family chain (`modchip:577-631`), from `run/default_model` (`modchip:319`), and port `8790` is deliberately **not** added to the endpoint scans at `modchip:174`/`:194` (those answer "which chat endpoint is live?").
2. **Separate binary, separate patch file.** `patches/upstream/unlimited-svg-mtmd-v1.patch` does not match Gate 1's `llama-modchip-v*.patch` naming, and the helper never runs `llama-server-nemotron`. `release_manifest.json` (`patch_sha256 9c1e8815…`, 12 artefact hashes) stays byte-honest because nothing it describes is rebuilt.
3. **Gateway stays a translator.** No execution loop, no upstream change (`:19`). `gateway/tools/raster_to_svg.json` is a *published document* for clients that wire tools by hand; nothing in the repo loads it programmatically.
4. **Three weight channels, one default.** `local` (our conversion — the only shipping channel), `ref` (markldn — bake-off baseline only), `oracle` (Xylolabs mmproj — numeric oracle for position-table interpolation only, never executed).
5. **pkill safety.** The helper binary name is chosen and the kill regex narrowed (`M1e`) so that `modchip stop` cannot SIGTERM a mid-trace helper, and so that no process merely *mentioning* the helper path in its argv is collateral damage (F: `modchip:453` is an unanchored regex).

---

## 3. Data flow and state

### 3.1 One tool call

```mermaid
sequenceDiagram
  participant AG as Agent
  participant SH as svg_helper.py
  participant SR as svg server :8790
  participant FS as workspace/svg/

  AG->>SH: raster_to_svg("/tmp/hf_emoji.png", mode="icon")
  SH->>SH: assert artefacts pass sha verify (install_svg_helper --verify-only)
  SH->>SH: assert BIN exists AND --help|grep mmproj AND strings|grep preproc_image_size
  SH->>SH: _prepare_raster(): alpha→white, ImageOps.pad → 2048² on (127,127,127)
  SH->>SH: flock run/svg_server.lock (single-flight, F8 --max-num-seqs 1)
  alt svg_server_status() != READY
    SH->>SH: mem_available_gib() >= MODCHIP_SVG_MIN_FREE_GIB ? else exit 75
    SH->>SR: exec scripts/start_svg_server.sh (N20 — the only flag list)
    SR-->>SH: /health 200 (≤ 120 s)
    SH->>SR: GET /v1/models → id must contain "Unlimited"  (identity, not just liveness)
  end
  SH->>SR: POST /v1/chat/completions  {content:[{type:image_url,data-URL},{type:text,text:" SVG:"}]}
  Note over SH,SR: temperature = MODES[mode]; top_k=0, top_p=1, min_p=0<br/>max_tokens=30000; stream=true
  SR-->>SH: streamed tokens (~90–110 t/s projected; the gate measures)
  alt no </svg> before stream end
    SH->>SR: exactly ONE resume: prompt = image + svg_sofar
    SH->>SH: stitch, re-validate, resume_used=true
  end
  SH->>SH: validate → tidy (drop post-</svg> chatter, whitespace) → digest(≤1536 B)
  SH->>FS: atomic write <slug>-<sha8>.svg
  SH-->>AG: one JSON object ≤1.6 KB: {ok,path,bytes,sha256,valid,warnings,gen_tokens,wall_ms,digest}
```

### 3.2 Helper-server lifecycle (owned by `ensure_svg_server()` / `modchip svg`)

```mermaid
stateDiagram-v2
  [*] --> ABSENT: no pid file, or pid not alive (kill -0)
  ABSENT --> STARTING: start, RAM gate pass
  ABSENT --> REFUSED: mem_available_gib() < MIN_FREE_GIB  (exit 75)
  STARTING --> READY: /health 200 AND /v1/models id contains "Unlimited"
  STARTING --> DEAD: timeout / non-zero exit / OOM-kill / identity mismatch
  READY --> BUSY: holds run/svg_server.lock
  BUSY --> READY: request completed
  READY --> STOPPING: idle > MODCHIP_SVG_IDLE_SEC (300)
  BUSY --> BUSY: idle reaper skips a BUSY server
  STOPPING --> ABSENT: TERM, 10 s grace, KILL
  DEAD --> ABSENT: stale pid unlinked
  REFUSED --> [*]
```

| State | Carrier | Lifetime | Note |
|---|---|---|---|
| `run/svg_server.pid` | file | until reaped | always validated with `kill -0`; a stale file never blocks a start |
| `run/svg_server.lock` | `flock` fd | per request | serialises agents; waiters give up at `MODCHIP_SVG_TIMEOUT_S` |
| `logs/svg_server.log` | append | persistent | the **runtime proof** of the 2048/0-tile path; `svg_server_status()` parses it (§6.5 regex) |
| `workspace/models/svg/*.gguf` | files | persistent | `install_svg_helper.sh --verify-only` runs before every autostart |
| `workspace/svg/<slug>-<sha8>.svg` | files | persistent | the only place SVG bytes land |
| chat HARP/`/dev/shm` profile (`write_modchip_shm` `llama_modchip.py:1000`) | `/dev/shm` | chat path | **deliberately not written for the helper** — a non-speculative batch-of-one model has no RouteCrack telemetry to report |

---

## 4. Implementation Blueprint

Signatures are contracts; bodies are `TODO`. `[3.11]` = must parse and import under CPython 3.11 with numpy only (F22/§1.5) — no `match`, no 3.12-only syntax, and `PIL`/`cairosvg`/`torch`/`numpy.linalg` imported **lazily inside functions**.

### 4.1 New files

| # | File path | Action | Concrete signature / schema | Depends on | Acceptance ("done when…") |
|---|---|---|---|---|---|
| **N1** | `patches/upstream/unlimited-svg-mtmd-v1.patch` | create | **Exactly 2 hunks, upstream paths only, no new GGUF key names** (F11 supplies them): **H-A** in `tools/mtmd/mtmd-model.cpp`, inside `case PROJECTOR_TYPE_DEEPSEEKOCR` after the existing `get_u32(KEY_PREPROC_MAX_TILES, …)` (line ~1235) and **before** the closing `GGML_ASSERT`: add `get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.image_size, false);` then `hparams.warmup_image_size = hparams.image_size;` (so a GGUF can express the vendor's 2048 view; hard-coded default preserved when the key is absent). **H-B** in `tools/mtmd/mtmd-image.cpp:1673`: change the tile-branch condition to `if (max_tiles > 0 && (img_size.width > tile_size \|\| img_size.height > tile_size))` so `max_tiles = 0` yields **overview-only** instead of the F14 phantom 640 px tile. Hunk C (alias `unlimitedsvg`) **removed** — our converter writes `deepseekocr`, and no Xylolabs artefact is ever executed. | — | `git apply --check --verbose` clean on a pristine `46eb1742d` worktree; `grep -c '^+++' == 2`; no `src/` or `ggml/` path in the diff; after building: the log line from §6.5 reports `image_size=2048 tiles=0` for our mmproj, and reverting the patch reproduces `1024/9` |
| **N2** | `scripts/build_svg_engine.sh` | create | Bash. Flags `--env-check \| --rebuild \| --no-patch \| --out <dir>`. Constants `LLAMA_REPO=ggml-org/llama.cpp`, `LLAMA_SHA=46eb1742db6d2caec1bfa848c5702b1bdcc815e5`, `MODCHIP_PATCH=${REPO_ROOT}/patches/llama-modchip-v3.2.patch`, `SVG_PATCH=${REPO_ROOT}/patches/upstream/unlimited-svg-mtmd-v1.patch`, `BUILD_ROOT=${MODCHIP_BUILD_DIR:-${NVME:-$HOME}/modchip-build}` (**never** the repo volume, F2b), `OUT_BIN_PATCHED=${WORKSPACE_DIR}/bin/llama-server-modchip-svg`, `OUT_BIN_BASELINE=${WORKSPACE_DIR}/bin/llama-server-baseline`, `OUT_QNT=${WORKSPACE_DIR}/bin/llama-quantize-modchip-svg`. Functions `env_check() -> int`, `ensure_cmake_ninja() -> path` (into a private venv via `"$PY" -m pip install cmake ninja`; F21 says both are missing and bare `pip` is broken), `require_free_space(gib) -> rc` (default **25 GiB** at `$BUILD_ROOT`), `clone_at_sha() -> path`, `apply_patches(tree) -> rc`, `cmake_args() -> list` = the **full** avx512 block from `scripts/build_zen5_llama.sh:154-170` (`-DGGML_NATIVE=OFF -DGGML_OPENMP=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DCMAKE_C(XX)_FLAGS="-march=skylake-avx512 -mavx512vbmi -mavx512vnni"`) **plus** `-DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=12604`, `build(target) -> rc`, `install_artefacts()` | — | `bash -n`; `--env-check` prints one `OK\|MISSING→FIX\|FAIL` line for `cmake`, `ninja`, `python`, `torch`, `disk(≥25G at BUILD_ROOT)`, `repo-volume-free`, `rsvg/cairo (optional)` and exits 0 only if all fixable; `--no-patch` produces `bin/llama-server-baseline` whose `--help` lists `--mmproj` (F16); patched build produces `bin/llama-server-modchip-svg`; **`bin/llama-server-nemotron` is never written** |
| **N3** | `scripts/convert_unlimited_svg.py` | create | `[3.11]`. CLI `--checkpoint <dir> --rev <40hex> --out-dir <dir> [--template passthrough\|sft] [--dry-run]`. Functions: `read_safetensors_index(p) -> dict[str,TensorRef]`; `load_tensor(ref, dtype) -> np.ndarray` (**range-read**; never materialises 6.67 GB); `text_gguf_kv(cfg) -> list[KV]` — exactly the `deepseek2-ocr.*` key set observed live in F17 (`block_count, context_length, embedding_length, feed_forward_length, attention.head_count, attention.head_count_kv, attention.layer_norm_rms_epsilon, rope.dimension_count, expert_count, expert_used_count, expert_shared_count, expert_group_count, expert_group_used_count, expert_feed_forward_length, leading_dense_block_count, vocab_size`) + `tokenizer.ggml.*` (`model=gpt2`, `pre=deepseek-v3`, `bos=0`, `eos=1`, `pad=2`, `add_bos_token`, `chat_template` per `--template`) + `general.{architecture="deepseek2-ocr",name="Unlimited SVG",author,source_repo,source_rev,url,file_type,quantization_version}`; `vision_gguf_kv(cfg) -> list[KV]` — the F17 `clip.*` set **plus** `clip.projector_type="deepseekocr"`, `clip.vision.preproc_image_size=2048`, `clip.vision.preproc_min_tiles=0`, `clip.vision.preproc_max_tiles=0` (the F11/F12 key names, underscore form); `interp_sam_pos_emb(src: np.ndarray, n: int = 128) -> np.ndarray` and `interp_clip_pos(src: np.ndarray, n: int = 32) -> np.ndarray` — **must port the interpolation actually used by the checkpoint's own `deepencoder.py`** (read that file from the pinned rev; do not invent a resize); `write_gguf(out, kvs, tensors) -> None`; `assert_contract(model, mmproj) -> None`; `assert_tensor_parity(ours, ref) -> list[Diff]`; `compare_pos_tables(ours, oracle, *, tol=2**-11) -> list[Diff]`; `pos_table_shapes = {"v.sam.pos_embd.weight": (768,128,128,1), "v.position_embd.weight": (1024,1025)}` (from F19) | N2 (venv only) | `assert_contract` passes and fails closed naming each key; `assert_tensor_parity` vs the markldn mmproj reports **0** name/shape diffs except the two position tables, whose shapes must equal `pos_table_shapes`; `compare_pos_tables` vs the **oracle** channel agrees element-wise within F16 rounding (this is the only check that our interpolation matches an independent 2048 implementation) |
| **N4** | `scripts/build_unlimited_svg_gguf.sh` | create | Bash orchestrator. Flags `--env-check \| --from <dir> \| --skip-download \| --quant q8_0 \| --verify-reproducible \| --emit-manifest`. Constants `CKPT_REPO=baidu/Unlimited-SVG`, `CKPT_REV=<40hex resolved once, then recorded>`, `CKPT_FILE=model-00001-of-000001.safetensors`, `CKPT_BYTES=6672547088`, `DIST=${MODCHIP_SVG_DIST:-${NVME:-$HOME}/modchip-svg-dist}` (F2b: **not** the 5.7 G repo volume), `VENV=${BUILD_ROOT}/venv-convert`, `OUT_MODEL=${DIST}/Unlimited-SVG-Q8_0.gguf`, `OUT_MMPROJ=${DIST}/mmproj-Unlimited-SVG-2048-F16.gguf`. Flow `venv_bootstrap()` (`"$PY" -m venv`, `"$PY" -m pip install numpy torch --index-url <cpu>`) → `download_ckpt()` (`curl -L …/resolve/<rev>/<file>`, size+F3-derived sha) → `convert()` (N3) → `quantize()` (`llama-quantize-modchip-svg … q8_0`) → `emit_pins()` which **writes `scripts/svg_helper_manifest.json` itself** (single writer) → `--verify-reproducible` repeats convert+quantize into `${DIST}/recheck/` and requires identical hashes | N2, N3 | Both artefacts exist; `--verify-reproducible` prints `REPRODUCIBLE ok` or, if not byte-identical, writes `toolchain_versions` + `pin_source: "first_run"` into the manifest and still exits 0 — never ambiguous, because the writer is the tool |
| **N5** | `scripts/svg_helper_manifest.json` | create (written by N4, hand-completed for `ref`/`oracle`) | `{"schema":1,"artifact_set":"unlimited-svg-q8-2048-v1","source":{"repo":"baidu/Unlimited-SVG","rev":"<40hex>","license":"mit","checkpoint_sha256":"<hex>"},"converter":{"script":"scripts/convert_unlimited_svg.py","repo_rev":"<40hex>","engine_patch":"patches/upstream/unlimited-svg-mtmd-v1.patch","b12604":"46eb1742db6d2caec1bfa848c5702b1bdcc815e5"},"channels":{"local":{"files":[{"file":"Unlimited-SVG-Q8_0.gguf","bytes":<n>,"sha256":"<hex>"},{"file":"mmproj-Unlimited-SVG-2048-F16.gguf","bytes":<n>,"sha256":"<hex>"}]},"ref":{"repo":"markldn/Unlimited-SVG-GGUF","rev":"f54081eec87ea8d3d93a6103e026ef5bdd2ee8f8","files":[…verbatim F17…] },"oracle":{"repo":"Xylolabs/Unlimited-SVG-GGUF","rev":"<40hex>","files":[{"file":"mmproj-Unlimited-SVG-BF16.gguf","bytes":867582080,"sha256":"<hex>"}],"usage":"numeric oracle for position tables; never executed"}}}` | N4 | Valid JSON; `source.rev`, `converter.repo_rev`, `ref.rev`, `oracle.rev` all `^[0-9a-f]{40}$`; every `sha256` `^[0-9a-f]{64}$`; `ref`/`oracle` byte sizes equal F17/F19 |
| **N6** | `scripts/install_svg_helper.sh` | create | Bash. `install_svg_helper.sh [--channel local\|ref\|oracle] [--dist-only] [--force] [--verify-only]`. `DEST_DIR` allow-list: `local → ${WORKSPACE_DIR}/models/svg`, `ref → ${DIST}/ref`, `oracle → ${DIST}/oracle`; **function `resolve_dest(channel)` aborts (exit 4) if `DEST_DIR` is a symlink or `realpath` escapes the allow-list** (this is the enforcement mechanism: the `ref` channel physically cannot land in `models/svg/`). Functions `verify(path, sha, bytes) -> rc`, `install_local()`, `fetch(channel)` (curl `-L …/resolve/<rev>/<file>` + hash), `verify_only() -> rc` | N5 | `--verify-only` exits 0 good / 3 mismatch (prints expected+actual 12-hex); `--channel oracle --dist-only` writes only under `${DIST}/oracle`; symlinking `models/svg → dist/ref` then `--channel ref` exits 4 |
| **N7** | `scripts/svg_toolkit.py` | create | `[3.11]`. **Merged module** (v2's separate `svg_validate.py` + `svg_minify.py` collapsed; the red-team showed the minify proof-burden outweighs a capped digest, while coordinate whitespace/chatter trimming still cuts the agent's edit surface — so we keep only the provably-safe subset). `@dataclass class SvgReport: valid, closed, root_tag, n_elements: dict, n_paths, n_image_elems, has_viewBox, viewBox, content_bbox, warnings: list, last_good_offset, control_seq_scrubbed` <br>`def parse_and_validate(svg_text: str) -> SvgReport`<br>`def content_bbox(svg_text: str) -> tuple[float,float,float,float] \| None` (control-point box from `d` commands; stdlib only — Tier-1 purity, §5)<br>`def tidy(svg_text: str) -> TidyResult(text, bytes_before, bytes_after, trimmed)` — **only**: strip anything after the last `</svg>`, drop `<!-- -->`, collapse inter-tag whitespace; **must not** re-emit `d` geometry<br>`def digest(svg_text: str, rep: SvgReport, *, max_bytes: int = 1536) -> dict` — hard-truncated, and every string value passed through `_scrub_control_seqs()` <br>`def _scrub_control_seqs(s: str) -> str` — neutralises `<\|`, `>`, and any `U+FF5C`-family token so a traced screenshot of an agent transcript cannot inject the gateway's DSML/tool literals | — | `parse_and_validate` flags `warnings ∋ "truncated"` on a mid-`d` cut and reports `last_good_offset`; `tidy` reduces bytes and `parse_and_validate(tidy(x)).valid == parse_and_validate(x).valid`; `digest(...)` ≤ 1536 B and its output contains no `<\|` substring for a fixture containing one |
| **N8** | `scripts/svg_helper.py` | create | `[3.11]` core (CLI + library; **no HTTP server of its own** — v2's `serve-http`/`SvgHttpHandler` deleted). Constants: `MODES = {"icon": (0.0, 30000), "diagram": (0.0, 30000), "photo": (0.6, 30000)}` (temperature, max_tokens — vendor F5/F7, no invented caps), `CTX_SIZE_DEFAULT = 32768`, `IMAGE_TOKENS = 1024` (F7; asserted against a measured value, §6.5), `TIMEOUT_S_DEFAULT = 900`, `SAMPLING = {"top_k":0,"top_p":1.0,"min_p":0.0}`, `PREP = (2048,2048,(127,127,127))`, `TEXT_AFTER_IMAGE = " SVG:"`, `PORT_DEFAULT = 8790`, `MIN_FREE_GIB_DEFAULT` = **measured in step 8** (placeholder 8.0 until then), `IDLE_SEC_DEFAULT = 300`, `MAX_IMAGE_BYTES = 64 << 20`<br>`@dataclass class SvgResult: ok, path, bytes, sha256, valid, warnings, gen_tokens, wall_ms, resume_used, mode, digest`<br>`def _prepare_raster(path: str, *, work_dir: str) -> str` (PIL imported lazily)<br>`def svg_server_status() -> Literal["ABSENT","STARTING","READY","BUSY","DEAD"]`<br>`def assert_server_identity(port: int) -> str` (`GET /v1/models`; abort unless id contains `Unlimited`)<br>`def ensure_svg_server(*, autostart=True, wait_s=120) -> str`<br>`def stop_svg_server(*, force=False) -> int`<br>`def mem_available_gib() -> float` (Python twin of `install.sh:1097`)<br>`def raster_to_svg(image_path, out_path="", *, mode="icon", temperature=None, max_tokens=None, inline="digest", tidy=True, timeout_s=TIMEOUT_S_DEFAULT, seed=None) -> SvgResult`<br>`def _post_image(prompt_text, prepared_png, *, max_tokens, temperature, deadline) -> tuple[str,int]`<br>`def _resume(svg_sofar, prepared_png, *, deadline) -> str`<br>`def main() -> int` — subcommands `run \| start \| stop \| status \| digest` | N6, N7 | §3.1 end-to-end on a corpus PNG: `run x.png --json` prints one object ≤1.6 KB with `ok:true,valid:true`; concurrency serialised by the lock; server log shows the F7/§6.5 provenance line; a 2048² photo-sized request (worst-case body) succeeds |
| **N9** | `scripts/mcp_raster_to_svg.py` | create | `[3.11]` MCP stdio, JSON-RPC 2.0 newline-delimited, **stdlib only, no SDK**. `TOOL = {"name":"raster_to_svg","description":"Trace a raster image into an editable SVG file using the local Unlimited-SVG model. Returns a path + structural digest, never the SVG body. Edit the file at result.path to polish.","inputSchema":{"type":"object","properties":{"image_path":{"type":"string"},"out_path":{"type":"string"},"mode":{"enum":["icon","diagram","photo"]},"max_tokens":{"type":"integer"},"inline":{"enum":["digest","path","svg"]}},"required":["image_path"]}}`<br>`def handle(req: dict) -> dict \| None` (`initialize`, `tools/list`, `tools/call`)<br>`def call_tool(name, args) -> dict` → `svg_helper.raster_to_svg` | N8 | A scripted stdio handshake (`initialize`→`tools/list`→`tools/call` with a corpus PNG) returns `isError:false` and ≤1.6 KB of text content |
| **N10** | `scripts/start_svg_server.sh` | create | Bash; **the only place helper server flags exist**. `exec` list, literal: `taskset -c "${MODCHIP_SVG_CORES}" "${WORKSPACE_DIR}/bin/llama-server-modchip-svg" --model "$SVG_MODEL" --mmproj "$SVG_MMPROJ" --no-mmproj-offload --host 127.0.0.1 --port "${SVG_PORT:-8790}" --alias Unlimited-SVG-Q8_0-2048 --ctx-size "${SVG_CTX:-32768}" --parallel 1 --n-prompts 1 --threads "${SVG_THREADS:-4}" --threads-batch "${SVG_THREADS:-4}" --batch-id 8 --ubatch-size 512 --flash-attn auto --cache-type-k q8_0 --cache-type-v q8_0 --samplers top_k,top_p,min_p,temperature --temp 0 --top-k 0 --top-p 1 --min-p 0 --repeat-penalty 1 --poll 0 --poll-batch 0 --no-webui --offline --mlock` and `--spec-type none`. Reads `${WORKSPACE_DIR}/models/svg/*` (sha-verified first) and exports `MODCHIP_SVG_CORES` derived from `scripts/_cpu_topology.py` (the *other* L3 domain when one exists, else the top 4 logical CPUs). `--alias` is what `assert_server_identity()` matches. `--mlock` because the RAM gate must reflect real committed bytes (F: mmap pages are reclaimable page cache until touched) | N1, N6 | `SVG_PORT=8790 scripts/start_svg_server.sh &` then `curl -s 127.0.0.1:8790/v1/models` contains `Unlimited-SVG-Q8_0-2048`; `bash -n` clean; the flag list appears in exactly one file (`grep -rl -- '--no-mmproj-offload'` → 1) |
| **N11** | `scripts/svg_corpus.py` | create | `[3.11]` (PIL lazy) `def build_corpus(out_dir: str, size: int = 512) -> list[Path]`; `def manifest(corpus) -> list[dict]` (`name, sha256, ink_bbox, aspect`); the 6 images of §6.1 | — | Two runs into different dirs → identical file hashes; nothing committed to git |
| **N12** | `scripts/svg_fidelity.py` | create | `[3.11]` `@dataclass class Score: valid_xml, has_close, viewBox, n_paths, n_image_elems, aspect_err_ink: float\|None, iou_ink: float\|None, mae_luma: float\|None, renderer: str, gen_tokens: int, wall_s: float`; `def resolve_renderer() -> tuple[str, Callable\|None]` (`cairosvg` → `rsvg-convert` → `svglib+reportlab` → `("none", None)`, §5); `def ink_bbox_and_mask(png) -> (bbox, mask)`; `def score(src_png, out_svg, *, renderer="auto") -> Score` (delegates bbox to `svg_toolkit.content_bbox`) | N7, N11 | With **no** renderer resolvable: `renderer=="none"`, `iou_ink is None`, `aspect_err_ink` non-null, exit code 0 |
| **N13** | `scripts/bench_unlimited_svg.py` | create | `[3.11]` `@dataclass class Arm: variant, binary, model, mmproj, template, tiles, image, temp, score` ; `VARIANTS = {"V_A": (local_patched, "sft"), "V_A2": (local_patched, "passthrough"), "V_B": (ref, "passthrough", baseline binary), "V_C": (mixed, "passthrough", baseline binary, CONDITIONAL)}` ; `def run_arm(a) -> Arm` ; `def decide(arms) -> Decision` implementing §6.3 verbatim (incl. the `iou_ink is None` tie-break) ; `def main() -> int` — `--variants V_A,V_A2,V_B[,V_C] --corpus DIR --out benchmarks/results/unlimited_svg_preproc_gate_v1.json --md benchmarks/QUALITY_GATE_UNLIMITED_SVG.md --drafter none,ngram-map` | N8, N10, N11, N12 | Writes JSON+MD from the same dict; `decide()` returns `SHIP_LOCAL`/`FALLBACK_REF`/`ABORT_CONVERTER`/`TIE_TIER1_ONLY` mapped to exit 0/10/20/30; V_C is executed **only** when the tier-1 result would otherwise be `FALLBACK_REF` or `ABORT_CONVERTER` |
| **N14** | `scripts/test_svg_helper.py` | create | `[3.11]`, unittest, style of `scripts/test_llama_modchip_launch.py` (build objects directly, `mock.patch.dict(os.environ, {}, clear=True)`, no network, no real GGUF). Cases: `test_sampling_block_matches_vendor_contract`, `test_mode_temperature_table`, `test_top_k_is_zeroed_not_default_40`, `test_prepare_raster_pads_to_2048_gray` (PIL skipped if absent, `@unittest.skipUnless`), `test_digest_capped`, `test_digest_scrubs_control_sequences`, `test_truncation_warns_with_last_good_offset`, `test_resume_called_once`, `test_stale_pid_not_trusted`, `test_identity_mismatch_refuses_ready`, `test_ram_gate_refuses_below_threshold` (fake `/proc/meminfo`, pattern from `test_llama_modchip_launch.py:118-133`), `test_max_tokens_clamped_to_ctx_minus_image_tokens` (uses `IMAGE_TOKENS=1024`) | N8 | `python3 -m unittest discover -s scripts -p "test_*.py"` gains ≥11 tests, passes under 3.11 **and** 3.14 |
| **N15** | `scripts/test_svg_toolkit.py` | create | `[3.11]` `test_valid_svg`, `test_unclosed_is_invalid`, `test_image_element_flagged`, `test_content_bbox_control_points`, `test_aspect_err_detects_half_scale`, `test_tidy_preserves_validity`, `test_corpus_determinism`, `test_score_without_renderer`, `test_inspect_gguf_does_not_exit_on_svg_arch` (guards finding 14) | N7, N11, N12, M2 | Same discovery command passes |
| **N16** | `gateway/tools/raster_to_svg.json` | create | OpenAI function schema, identical property set to N9's `inputSchema`; `description` states verbatim *"Returns `path` + structural `digest`. Do not request the SVG body; edit the file at `path`."* Referenced from `docs/UNLIMITED_SVG_OPTIMIZATIONS.md` §8 only (nothing in code loads it) | N9 | `json.load` ok; a test asserts `properties` keys ⊕ enums equal N9's `TOOL["inputSchema"]` so the two never drift |
| **N17** | `docs/UNLIMITED_SVG_OPTIMIZATIONS.md` | create | Sections `1 What it is (F3–F9)` · `2 The image_size override, precisely (F11–F15)` · `3 The 2-hunk patch` · `4 Conversion + provenance chain` · `5 Runtime: lifecycle, RAM gate, cores, single-flight` · `6 Sampling contract (verbatim F5)` · `7 Vendor-parity checklist` · `8 Using it as an agent (token economy; links gateway/tools/raster_to_svg.json)` · `9 Measured results (gate JSON)` · `10 Not yet ported (Windows / Apple Silicon / Fedora)` · `11 To absorb at the next real release` (fold hunks into the unified patch; re-pin `MODEL_REV`+SHAs once a `Synchopate` repo exists; paper §3.16 decision per the §6.3 promotion rule; README/FAQ/issue-template rows of `docs/RELEASE_PROCEDURE.md:45-58`) | all | Link check `:521-556` clean; **OPSEC regex `:52-64` clean** — no `…/home/<name>/…` literal anywhere in the file; `${WORKSPACE_DIR}` / `${MODCHIP_SVG_DIST}` notation only |
| **N18** | `benchmarks/QUALITY_GATE_UNLIMITED_SVG.md` | create (generated by N13) | Variants table; per-image Tier-1 metrics; Tier-2 metrics or `renderer=none`; the `decide()` rule text; the exact reproduce command; the §6.5 log-derived `image_size`/`tiles` per arm | N13 | Numbers equal the JSON key-for-key (one generator writes both) |
| **N19** | `benchmarks/results/unlimited_svg_preproc_gate_v1.json` | create (generated) | **`model_label` and `model_path` are mandatory** (`docs/RELEASE_PROCEDURE.md:55` applies to `results/*_vXY.json`, which this filename matches): `{"schema":1,"model_label":"Unlimited-SVG-Q8_0-2048","model_path":"Unlimited-SVG-Q8_0.gguf","generated_by":"scripts/bench_unlimited_svg.py","renderer":"…","verdict":"SHIP_LOCAL","provenance":{"log_regex":"…","image_size":2048,"tiles":0,"image_tokens":1024},"arms":[{"variant":"V_A","binary":"workspace/bin/llama-server-modchip-svg","binary_sha256":"…","model_sha256":"…","mmproj_sha256":"…","template":"sft","images":[{"name":"icon_ring","temp":0.0,"valid_xml":true,"truncated":false,"n_image_elems":0,"aspect_err_ink":0.013,"iou_ink":0.91,"mae_luma":0.04,"gen_tokens":1840,"wall_s":21.4}]}],"means":{…},"decision":{"rule":"…","passed":true}}` | N13 | `json.load` ok; `model_label`/`model_path` present; **no** `…/home/<name>/…` substring (OPSEC-safe `model_path` basename only) |

### 4.2 Modified files

| # | File path | Action | Concrete change (anchor → new) | Depends on | Acceptance |
|---|---|---|---|---|---|
| **M1** | `modchip` | modify | **(a)** header comment `modchip:2-17`: add `#   ./modchip svg <install\|start\|stop\|status\|run\|digest> [args]  # Unlimited-SVG raster→vector helper (:8790)` — `cmd_help:810-812` prints until the first non-comment, so **no range bump**. **(b)** after `modchip:91`: `SVG_MODEL="${WORKSPACE_DIR}/models/svg/Unlimited-SVG-Q8_0.gguf"`, `SVG_MMPROJ="${WORKSPACE_DIR}/models/svg/mmproj-Unlimited-SVG-2048-F16.gguf"`, `SVG_BIN_N="${WORKSPACE_DIR}/bin/llama-server-modchip-svg"`, `SVG_PORT="${SVG_PORT:-8790}"`, `SVG_PID_FILE="${PID_DIR}/svg_server.pid"`, `SVG_LOCK_FILE="${PID_DIR}/svg_server.lock"`, `MCP_SVG_CONFIG="${PID_DIR}/mcp_svg.json"`. **(c)** `cmd_svg()` → delegates to `scripts/svg_helper.py` / `scripts/install_svg_helper.sh`. **(d)** dispatch `:817-838`: `svg) shift; cmd_svg "$@" ;;`. **(e)** `cmd_stop:436` loop becomes `for pf in "$GATEWAY_PID_FILE" "$SERVER_PID_FILE" "$SVG_PID_FILE"` **and `:453` is narrowed** from `-f "${esc_ws}/bin/llama-server"` to `-f "${esc_ws}/bin/llama-server-nemotron( \|\$)"` so (i) the helper is not matched by the chat pkill and (ii) a shell/editor whose argv merely *names* the helper path is not killed; the helper is stopped only through its own pid file, and `cmd_svg stop` refuses (warns + requires `--force`) while `run/svg_server.lock` is held. **(f)** `cmd_status:480-497` adds `SVG helper : <port> <state>` via `is_port_up "$SVG_PORT"` + `svg_helper.py status`. **(g)** `cmd_claude`: **before** the `extra_flags` reassignment at `:636-638`, append `--mcp-config "$MCP_SVG_CONFIG"` when both `SVG_BIN_N` and `SVG_MODEL` exist; `MCP_SVG_CONFIG` is written by `cmd_svg install` as `{"mcpServers":{"raster-to-svg":{"command":"python3","args":["<repo>/scripts/mcp_raster_to_svg.py"]}}}` with `<repo>` = the resolved absolute repo path at write time | N6, N8, N10 | `bash -n`; `./modchip help` lists `svg`; helper-down → `./modchip status` prints `absent`, exits 0; `pgrep -f "${WS}/bin/llama-server-nemotron"` matches nothing when only the helper runs (inverse test for (e)); `resolve_default_model` output captured before/after to two files and `cmp`-identical (no fragile greps) |
| **M2** | `scripts/llama_modchip.py` | modify | Add `SVG_ARCHS = {"deepseek2-ocr"}` next to `LLAMACPP_HARDCODED_NORM_W_ARCHS` `:355-358`. `inspect_gguf` stays a **pure inspector**: it gains arch recognition only (e.g. `GGUFModelInfo.is_svg_helper` property) and **must not** `sys.exit`. The refusal lives in **`main()`** (after the model is inspected, before `compute_modchip_profile`): if `model.arch in SVG_ARCHS` → print `"[!] deepseek2-ocr is the raster→vector helper arch, not a chat model. Use ./modchip svg run <image>"` and `return 2` | — | `test_inspect_gguf_does_not_exit_on_svg_arch` asserts `inspect_gguf` on such a header raises nothing; CLI on an SVG path exits 2; `--audit` over the fleet unchanged |
| **M3** | `install.sh` | modify | **(a)** insert the `--with-svg` usage line **before line 28** (the `# ====` terminator) and change `:158` from `sed -n '2,28p'` to `sed -n '2,29p'` **in the same commit** — the two are one change, not an option. **(b)** arg parse `:108-166`: `--with-svg) WITH_SVG=1 ;;`. **(c)** next-steps block `:1224-1235`: `Tip: ./modchip svg install` and, when `WITH_SVG=1`, `bash "${REPO_ROOT}/scripts/install_svg_helper.sh" --channel local`. **No change** to the menu `:317-371`, the preset case `:393-575`, or the download loop `:748-870` | N6 | `bash -n`; `./install.sh -h` output still ends with the `# ====` rule line; `grep -c 'Select model \[1-9' install.sh` == 1 |
| **M4** | `scripts/chat.py` | modify | Add `/image <path>` to the command `if` chain — **anchor: after the `/think` handler at `chat.py:929-935`, before the user-text append at `:936`** — implemented as `subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "svg_helper.py"), "run", path, "--json"], …)` (**absolute**, because `modchip:536` execs `chat.py` with the user's cwd), then append a `user` message `"[svg-trace] path=… bytes=… valid=… digest=<json>"` truncated to 1800 B. Payload `:579-586` stays `content: <str>` | N8 | `/image missing.png` errors without killing the session; appended message length ≤1800 B asserted in a test; works when invoked from an unrelated cwd |
| **M5** | `scripts/preflight_release_check.py` | modify | In `check_hashes_and_pinned_revs` (`:292`, ends `:348`) append a call to a new `def check_svg_helper_pins(repo: Path, g: Gate) -> None`: fail unless (i) `source.rev`, `converter.repo_rev`, `channels.ref.rev`, `channels.oracle.rev` match `^[0-9a-f]{40}$`; (ii) every `sha256` matches `^[0-9a-f]{64}$`; (iii) `channels.ref.files[*].bytes` and `channels.oracle.files[*].bytes` equal the constants hard-coded in the checker (third-party drift detector); (iv) `channels.local.files[*].file` names match `scripts/install_svg_helper.sh`'s expected names. No `check_svg_engine_patch_applies` (a check that SKIPs whenever its precondition is missing can never fail — step 2 runs the real thing) | N5, N6 | `python3 scripts/preflight_release_check.py --strict --allow-dirty` → 0 errors; corrupting one manifest hash yields exactly one error naming file+key |
| **M6** | `README.md` | modify | New `## Raster → Vector helper (`Unlimited-SVG`)` section **after** the "3-Tier MaxQ RAM Matrix" (not a matrix row — it is not a chat tier): 0.5 B active, MIT, `./modchip svg install && ./modchip svg run icon.png -o icon.svg`, the agent/MCP one-liner, port `:8790`, the "returns a digest, not the SVG" rule, link to `docs/UNLIMITED_SVG_OPTIMIZATIONS.md`. No version-string change | N17 | Link check clean; count of the literal `v3.2.5` unchanged so `check_version_and_build_parity:115` cannot trip |
| **M7** | `FAQ.md` | modify | One Q&A: *"Why isn't Unlimited-SVG in the model menu (`1-9`)?"* → helper-not-chat-model, plus the concrete hazard (`cmd_claude`'s served-name matching at `modchip:577-631` would advertise a tracer as `DeepSeek-V4`) | — | `grep -c Unlimited-SVG FAQ.md` ≥ 1 |
| **M8** | `ARCHITECTURE.md` | modify | Short subsection after `### 3.15`: *"Optimization 16 (local-first): a 2048 px single-view vector encoder on CPU"* — the F12/F14 story (`image_size` hard-assigned after the generic key read; `max_tiles=0` injecting a 640 px tile), plus the gate JSON link. No version string introduced | N13 | Link check clean |
| **M9** | `.github/ISSUE_TEMPLATE/bug_report.yml`, `paper/main.tex`, `release_manifest.json` | **deferred**, documented in N17 §11 | At the next real release: add `unlimited-svg` to the preset placeholder (`bug_report.yml:33`); decide paper promotion per §6.3; and only then re-pin model presets/SHAs. Explicitly out of this pass because touching them implies a release that is not happening | N18 | N/A by design; N17 §11 lists the exact edits |

---

## 5. Measurement policy: the gate can never be blocked by a PC's packages

**Tier-1 (hard gate; stdlib + numpy only, no renderer, no external binary):** `valid_xml`, `truncated`, `n_image_elems`, `has_close_tag`, and **`aspect_err_ink`** = `|aspect(svg content bbox) − aspect(source ink bbox)|`, from `svg_toolkit.content_bbox()` operating on the `d="…"` command coordinates. Wrong-scale output from tiling shows up here, which makes it the primary discriminator.

**Tier-2 (reported, optional):** `iou_ink`, `mae_luma`, via `resolve_renderer()` trying `cairosvg` (pip, well-known, needs `libcairo` which F21 shows present) → `rsvg-convert` (opportunistic, never required, never installed by us) → `svglib+reportlab` → `none`. The backend name is recorded in the JSON and the Markdown; when it is `none`, those metrics are `null` and §6.3's tie-break applies.

Rejected: a home-grown `PIL.ImageDraw` SVG rasterizer (bezier flattening, arc→cubic, `fill-rule`, stroke expansion, `transform` matrices, `<g>` nesting = a rendering engine in disguise; a subtly wrong one measures our parser, not the model). Rejected: making `rsvg-convert` mandatory (owner constraint: a gate that only runs on boxes with one distro package is a gate people skip).

---

## 6. Bake-off, corpus, and the decision rule

### 6.1 Corpus (deterministic, generated by N11, never committed)

`icon_ring` (donut + 12 radial ticks → exact radii, stroke width) · `wordmark` (48 px sans word → text-as-paths, thin strokes) · `geometric_logo` (nested triangles + 3 arcs → bezier fidelity, fill rules) · `barchart` (6 bars, axis, 2 series → the vendor's "exact spatial coordinates" claim) · `nested_shapes` (30 shapes, 5 colours, overlaps → z-order) · `pixelated_icon` (64² upscaled 8× nearest + dither → small-input efficiency). `--corpus DIR` adds real photos without code changes.

> **ANNOTATION (measured).** Six images is six observations: the image-level
> bootstrap CI for our `iou_ink` advantage vs upstream's quant-matched Q8 was
> **[−0.05, +0.38]**, i.e. unresolved, and no number of repeats can narrow it
> (a per-image median already averages the repeat swing — see §6.3a). The
> corpus is therefore **14 images**: the six above (bytes FROZEN — their sha256
> is published in `benchmarks/results/unlimited_svg_preproc_gate_v1.json` and a
> test re-derives them) plus `pixel_icon_16/32/64` (flat-colour pixel art with a
> KNOWN block edge, the class the resample-policy probe kept asking about),
> `wordmark_large` / `wordmark_small` (is `wordmark`'s ~0.31 iou and 0.76
> aspect_err a scale artefact or a corpus artefact?), `barchart_dense` (12 bars),
> `thin_strokes` (1–2 px curves) and `document_layout` (text + rule + shape).

### 6.2 Arms

| Arm | Weights | Binary | Vision path | Purpose |
|---|---|---|---|---|
| **V_A** | our Q8_0 + our 2048 mmproj | `llama-server-modchip-svg` | 2048 overview, **0 tiles** (needs N1) | what we ship |
| **V_A2** | same | same | same, **other chat template** | settles the template question in N3 — the vendor calls `model.infer(prompt="<image> SVG:")` through `conversation.py` (`sft_format="deepseek"`), whereas markldn's GGUF carries a bare passthrough template; which one llama.cpp must emulate is *measured*, not assumed |
| **V_B** | markldn Q8_0 + markldn mmproj (F17) | `llama-server-baseline` | 1024 overview + up to 9 tiles | the honest "just use their artefact" baseline |
| **V_C** | our Q8_0 + markldn mmproj | `llama-server-baseline` | 1024 tiled | **conditional** diagnostic, run only when the tier-1 verdict would be `FALLBACK_REF`/`ABORT_CONVERTER`, to separate "text conversion wrong" from "mmproj/metadata wrong" |

`--drafter none,ngram-map` runs on V_A only, reporting accept-rate and net tok/s; per Q13 it informs a follow-up, it does not gate.

### 6.3 Ship rule (implemented by `decide()`)

Ship **V_A** (or **V_A2**, whichever wins) iff, across the corpus:
`valid_xml == all` **and** `truncated == 0` **and** `n_image_elems == 0` **and** `mean aspect_err_ink ≤ mean aspect_err_ink(V_B)` **and** the §6.5 log check reports `image_size=2048 tiles=0` for the shipping arm **and** (if a renderer resolved) `mean iou_ink ≥ mean iou_ink(V_B) + 0.02` **and** (if V_C ran) `iou_ink ≥ iou_ink(V_C) − 0.01`.

- Renderer is `none` (Tier-2 null for **both** arms): the verdict is **`TIE_TIER1_ONLY`** (exit 30) — ship iff `aspect_err_ink(V_A) ≤ 0.5 × aspect_err_ink(V_B)` (a 2× improvement is the expected signature of a 1024→2048 view change), and the Markdown records `fidelity: unmeasured`.
- Fails only the Tier-2 margin → **`FALLBACK_REF`** (exit 10): delete N1 from the build, pin the `ref` channel in N5/N6, document why. This is a **legitimate passing outcome**, which is what Q1b.4 asked for.
- Tier-1 failure, or the log check shows `tiles != 0`, or V_C ≠ V_B → **`ABORT_CONVERTER`** (exit 20): our conversion/patch is wrong; fix N3/N1, do not ship.
- Paper promotion (M9) triggers only if `iou_ink` margin ≥ 0.05 **or** `aspect_err_ink` improves ≥ 3×.

#### 6.3a ANNOTATION (measured after the rule above ran twice and disagreed)

> **This annotates §6.3, it does not rewrite its history.** The text above is what
> `decide()` implemented for the published gate, and `benchmarks/results/unlimited_svg_preproc_gate_v1.json`
> was decided by it. It is superseded in the code by the paired rule below,
> because of three measurements made on this host:
>
> 1. **A single sample is not evidence.** Same binary, same image, same server
>    session, `--temp 0`: `iou_ink` for one image swings up to **0.46** (0.8818,
>    then 0.4422); across three fresh sessions the within-arm repeat swing is
>    0.006–0.304 per image (`benchmarks/results/unlimited_svg_upstream_vs_local_v2.json`
>    → `noise_quant`). A rule that compares MEANS of single samples therefore
>    compares noise, and did: the published run said `SHIP_LOCAL`, a re-run of
>    the identical command said `ABORT_CONVERTER`.
> 2. **A mean over 6 images is not resolvable.** The image-level bootstrap CI
>    for our advantage vs upstream's quant-matched Q8 was **[−0.05, +0.38]** at
>    6 images. More *repeats* cannot fix that (a per-image median already
>    averages them out); more *images* can — hence the corpus expansion to 14.
> 3. **`aspect_err_ink` compared across unpaired means is not a discriminator.**
>    A malformed XML row (a truncated path set has a tiny content box) scores a
>    *small* aspect error, so one bad document in the baseline can make the
>    shipping arm look worse than it is. That is exactly the flip in (1).
>
> **The rule `decide()` implements now** (`--repeats`, `--baseline`, `--min-margin`):
> trace every image N times, one **fresh server session per repeat** (a repeat
> inside a live session is a prefix-cache hit: measured prompt eval 21.0 s →
> 0.02 s); take the **per-image median**; compare the arms on the **paired
> deltas over the images that are Tier-1 clean in both arms**; block on the
> **best non-shipping arm actually run**, not on `V_B` by name; require
> `mean(paired iou_ink delta) > 0` **and** a **one-sided bootstrap over images**
> `p < 0.05` **and** `mean ≥ --min-margin` (0.02). `aspect_err_ink` stays
> blocking, but as a paired guard on clean rows only, with the excluded rows
> printed. Both arms' within-arm repeat swing (the noise quant) is reported next
> to every delta, and `statistical_power` records what the run could resolve: at
> `--repeats 1` it says `single-sample — not decisive` and the rule will not
> ship on it. Tier-1, the §6.5 log check, `TIE_TIER1_ONLY`, `FALLBACK_REF` as a
> legitimate passing outcome and the exit codes are unchanged; only Tier-1
> metrics and the paired aspect guard may block (§5).

### 6.4 Token and latency budget (why `-c 32768`, not 16384)

Vendor prefix is exactly **1024 image tokens** (F7) + `" SVG:"`; vendor generation is **30000** (F5). `32768 − 1024 − ~40 ≈ 31,700 > 30,000`, so the vendor recipe fits in one context window and `truncated == 0` in §6.3 is *achievable*, not aspirational. KV at 12 L × 10 kv-heads × head_dim 128 is ≈ 60 KB/token at F16, ≈ 30 KB/token at `q8_0` ⇒ ≈ 1.0 GiB for the full window — negligible against 60 GiB (F2), which is why no invented 8192-token cap survives into v3. Clamp: `max_tokens = min(max_tokens, ctx − IMAGE_TOKENS − 64)`; `IMAGE_TOKENS` is a named constant asserted equal to the measured value (§6.5). Worst case at ~90 t/s ⇒ ~333 s; `TIMEOUT_S_DEFAULT = 900` leaves margin at 40 t/s.

### 6.5 The runtime provenance check (the string we actually parse)

`svg_server_status()` and `bench_unlimited_svg.py` both read `logs/svg_server.log` with one shared regex, exported from `svg_helper`:

```
LOG_IMAGE_RE = r"image_size[= ](?P<image_size>\d+).*?(?:max_)?tiles[= ](?P<tiles>\d+)"
```
and, for the token count, the server's own prefix report (`n_tokens` for the multimodal batch, or `POST /tokenize` on the exact prompt) must equal `IMAGE_TOKENS = 1024`. If the regex does not match at b12604's log format, step 10's acceptance is to **adjust the pattern to the real log line, not to relax the check** — the check is the proof that the shipped artefact really runs 2048/0-tiles, and it is the only thing standing between this plan and F14's silent 640 px tile.

---

## 7. Ordered, atomic build steps

1. **Engine builder + environment gate.** Create `scripts/build_svg_engine.sh` (N2). Depends: nothing. Done when: `bash -n`; `--env-check` reports `cmake/ninja MISSING→install`, `disk ≥25 G at BUILD_ROOT` (and **FAILS** if the default would land on the 5.7 G repo volume, F2b), `python 3.14 + installable torch`; `--no-patch` clones `46eb1742d`, builds, and emits `workspace/bin/llama-server-baseline` whose `--help` lists `--mmproj` (F16).
2. **The 2-hunk patch.** Create `patches/upstream/unlimited-svg-mtmd-v1.patch` (N1); wire into N2 after the modchip patch. Depends: 1. Done when: `git apply --check` clean on a pristine worktree; the patched build produces `llama-server-modchip-svg`; `strings` finds `clip.vision.preproc_image_size`; the **baseline binary still exists at its own path** and is left untouched by the patched build.
3. **Reference + oracle artefacts.** Extend `scripts/install_svg_helper.sh` (N6) `--channel ref|oracle --dist-only`. Depends: 1. Done when markldn's two hashes equal F17 verbatim and the Xylolabs mmproj hash/size equal F19, all under `${DIST}/{ref,oracle}`.
4. **Converter.** Create `scripts/convert_unlimited_svg.py` (N3). Depends: 3 (both oracles are downloaded by then). Done when: `assert_contract` passes; `assert_tensor_parity` vs markldn = 0 diffs except the two position tables matching `pos_table_shapes`; `compare_pos_tables` vs the **oracle** mmproj agrees within F16 rounding (this proves our interpolation matches an independent 2048 implementation, which name-parity cannot).
5. **Full build pipeline.** Create `scripts/build_unlimited_svg_gguf.sh` (N4); run it end-to-end. Depends: 2, 3, 4. Done when both artefacts exist under `${DIST}` (not the repo volume), `--verify-reproducible` prints `REPRODUCIBLE ok`, and the script has **written** `scripts/svg_helper_manifest.json` itself.
6. **Pins + install verification.** Complete the `ref`/`oracle` sections of `scripts/svg_helper_manifest.json` (N5) and finish N6's `local` channel. Depends: 5 (hashes come from N4's writer, never transcribed by hand). Done when `--channel local --verify-only` exits 0, corrupting one byte makes it exit 3, and `--channel ref` into a symlinked `models/svg` exits 4.
7. **Validate + tidy + digest.** Create `scripts/svg_toolkit.py` (N7), `scripts/test_svg_toolkit.py` (N15). Depends: nothing but 1 (pure Python). Done when `python3 -m unittest discover -s scripts` passes, including `test_aspect_err_detects_half_scale` and `test_digest_scrubs_control_sequences`.
8. **Helper core + server script + thresholds.** Create `scripts/start_svg_server.sh` (N10) and `scripts/svg_helper.py` (N8) + `scripts/test_svg_helper.py` (N14). Depends: 6, 7, and the patched binary from 2. Done when: `start → status → stop` round-trips; after a `kill -9` the stale pid does not block restart; `run <corpus png> --json` returns `ok:true valid:true`; **§6.5's log check reports `image_size=2048 tiles=0`** for one corpus image; the largest 2048² photo request in the corpus succeeds (body-size proof); `MemAvailable` is recorded before/after a real start **with the chat server resident**, and `MIN_FREE_GIB_DEFAULT` is set from that measurement; `--alias` identity check rejects a foreign server on `:8790` (exit 75).
9. **CLI surface.** Modify `modchip` (M1). Depends: 8. Done when M1's acceptance list passes, including the narrowed-`pkill` inverse test and the `cmp` of `resolve_default_model` output.
10. **Gate harness.** Create `scripts/svg_corpus.py` (N11), `scripts/svg_fidelity.py` (N12). Depends: 7. Done when corpus determinism passes and `score()` with `renderer="none"` still returns Tier-1 metrics with exit 0.
11. **The bake-off.** Create `scripts/bench_unlimited_svg.py` (N13); run `--variants V_A,V_A2,V_B` (plus `V_C` only if the verdict demands it). Depends: 2, 5, 6, 8, 9, 10 — and on the **baseline** binary from step 1, whose sha256 is recorded in the JSON. Done when N19 + N18 exist and `decide()` prints one of the four verdicts with the mapped exit code. **This step may legitimately conclude `FALLBACK_REF`; that is the answer Q1b.4 asked for, not a failure.**
12. **Agent surfaces.** Create `scripts/mcp_raster_to_svg.py` (N9) and `gateway/tools/raster_to_svg.json` (N16); apply M4 (`chat.py /image`) and M1(g) (`--mcp-config`, inserted before the `extra_flags` reassignment at `modchip:636-638`). Depends: 8, 9. Done when the stdio handshake test passes, the schema-parity test passes, and `/image <png>` from an unrelated cwd appends a ≤1800 B message.
13. **Guard the chat profiler.** Modify `scripts/llama_modchip.py` (M2). Depends: 7 (needs the toolkit test only; a synthetic 64-byte GGUF header fixture stands in for a real model, so this step does **not** wait for step 5/6). Done when `main()` on an SVG-arch path exits 2 with the helper message, `inspect_gguf()` itself raises nothing, and `--audit` over the existing fleet is unchanged.
14. **Preflight extension.** Modify `scripts/preflight_release_check.py` (M5). Depends: 6. Done when `python3 scripts/preflight_release_check.py --strict --allow-dirty` is 0 errors / 0 warnings, and one corrupted hash produces exactly one named error.
15. **Documentation + commit-readiness.** Create N17, apply M6/M7/M8, prepare M9 as a documented deferral. Depends: 11, 12. Done when: links + OPSEC clean; `--strict --allow-dirty` green **during** the work, and one final `python3 scripts/preflight_release_check.py --strict` **after `git add -A`** is green (Gate 12 `:824-827` fails a dirty tree, so the pre-commit run must be the clean one).

---

## 8. Failure modes and the guard that catches each

| Failure mode | Guard (file :: symbol) | Behaviour |
|---|---|---|
| Silent downscale to 1024 overview (F12: `image_size` hard-assigned after the generic key read) | N1 **H-A** + N3 `assert_contract` (`preproc_image_size=2048`) + N8/N13 §6.5 log check | Startup refuses when the log shows `image_size != 2048`; the gate cannot emit `SHIP_LOCAL` without `image_size=2048` in the JSON |
| `max_tiles=0` injecting a phantom **640 px tile** (F14: empty ratio list → `{1,1}` default) | N1 **H-B** + §6.5 `tiles=0` assertion | Same: the arm is disqualified, not warned |
| Chat-template drift (vendor `<image> SVG:` via the deepseek conversation format vs markldn's passthrough) | N3 `--template`, arms **V_A vs V_A2**, decided by §6.3 | The winning template is pinned in N5's `artifact_set` name; nothing is assumed |
| Vendor sampling drift (llama.cpp defaults `top_k=40`, `min_p=0.1`, DRY on) | `SAMPLING` sent per request **and** N10 `--samplers top_k,top_p,min_p,temperature --temp 0 --top-k 0 --top-p 1 --min_p 0 --repeat-penalty 1` | The chain **deliberately excludes** `dry`, `penalty`, `top_z`, `in_suffix`, ` mirostat`; the per-request `repeat_penalty`/`dry_multiplier` in `SAMPLING` are therefore inert and are kept **only** to make llama.cpp log an ignored-param line. Test `test_top_k_is_zeroed_not_default_40` guards the client half; the log-parsed sampler line guards the server half |
| Truncated `<svg>` after minutes of CPU | N7 `parse_and_validate` (`warnings ∋ "truncated"`, `last_good_offset`) + N8 `_resume` | One resume+stitch; otherwise keep the partial file, `ok:false`, digest naming the last closed element and its byte offset |
| OOM kill of the helper while a 45–48 GiB chat model is resident | N8 `ensure_svg_server` → `mem_available_gib()` vs `MIN_FREE_GIB_DEFAULT` (**measured in step 8**, not guessed) | Exit 75 with the reclaim command printed; a refusal, not a warning. `--mlock` in N10 makes the gate's arithmetic honest (touched, not reclaimable) |
| **`modchip stop` SIGTERMs a mid-trace helper** (`modchip:453` unanchored regex) | M1(e) narrows the pattern to `llama-server-nemotron( \|$)`; `cmd_svg stop` checks the flock | The helper is stopped only via its own pid file; stopping a BUSY helper requires `--force` and warns |
| A shell/editor/grep naming the helper path is killed by that same `pkill -f` | M1(e) anchoring | Not matched after the change; inverse `pgrep` test in step 9 |
| Stale `run/svg_server.pid` blocks start | N8 `svg_server_status()` `kill -0` | Cleared, state `ABSENT`, restart proceeds |
| Port 8790 held by another workspace's helper, or a chat server on 8790 (`install.sh --port 8790`) | N8 `assert_server_identity()` on `/v1/models` (must match `--alias Unlimited-SVG-Q8_0-2048`) | Exit 75 naming the conflicting id; never attaches to an unverified server, never reports success while the port stays up |
| Two agents stack a 30 K-token request onto a batch-of-one server | `run/svg_server.lock` `flock` | Serialised; waiter times out with `ok:false, warnings:["locked"]` |
| `max_tokens` exceeds context | N8 clamp `ctx − IMAGE_TOKENS − 64` | Recorded in `warnings:["max_tokens_clamped"]` |
| 2048² photo body size over HTTP | step 8 acceptance with the largest corpus artefact; `MAX_IMAGE_BYTES = 64 << 20` | A too-large or rejected body fails the step, not a production trace. Chosen over `file://` + `--allow-paths`, which would widen the server's read surface |
| Model emits `<\|im_start\|>` / DSML-ish markup inside `<text>` (a traced screenshot of an agent transcript) → the digest, echoed into chat, is parsed by `gateway/sse_gateway.py:310-500` | N7 `_scrub_control_seqs()` applied to every digest string; M4 caps and truncates | The raw `.svg` on disk is untouched (it must stay faithful); only the **agent-facing digest** is neutralised. `test_digest_scrubs_control_sequences` |
| Interpolated position tables shape-right but value-wrong | N3 `compare_pos_tables` vs the **oracle** channel (step 4) | Numeric mismatch aborts before any inference is spent |
| Conversion non-determinism | N4 `--verify-reproducible`, which itself writes the manifest and the `pin_source` field | No human transcription; the tool records what it pinned |
| Third-party repos re-uploaded / vanish (`ref`, `oracle`) | N5 pins rev+bytes+sha; M5(iii) drift check; N6 hash verify | Those channels fail loudly. They affect **only** the bake-off and the oracle, never shipping (`local` is the shipping channel) |
| Wrong binary (chat engine, or unpatched mtmd) | N8 gate on `SVG_BIN_N` existence, `--help \| grep -- --mmproj`, and the §6.5 log check | Refuses with "run `scripts/build_svg_engine.sh`"; never falls back to `llama-server-nemotron` |
| Mixed channels in `models/svg/` | N6 `--verify-only` before autostart + allow-list | Exit 3 naming expected/got |
| The helper becomes the chat model by accident | M1 (absent from `resolve_default_model`), M2 (profiler refuses the arch in `main()`), M3 (menu untouched) | Proven by the `cmp` in step 9 and M2's tests |
| CI (`python 3.11`, numpy only) breaks on our new files | `[3.11]` rule on every tracked `.py`; lazy `PIL`/`torch`/`cairosvg`/`numpy`; `@unittest.skipUnless` guards | `check_syntax_and_tests:581-660` passes on 3.11; tests skip instead of erroring |
| This plan file itself fails the OPSEC gate | F22/F23 referred to as "the pre-existing user venv on `PATH`", never as a `…/home/<name>/…` literal; verified against `OPSEC_FORBIDDEN_PATTERNS:52-64` | Step 15's post-`git add` `--strict` run is the enforcement |
| Build fills the 5.7 G repo volume | N2 `require_free_space()` default target `${NVME}`/`$HOME/modchip-build`; `--env-check` **FAILS** below 25 G | The build refuses before it can half-complete |
| Chat `inspect_gguf` exits on the new arch, killing `--audit` | M2 (refusal confined to `main()`) | `test_inspect_gguf_does_not_exit_on_svg_arch` |

---

## 9. Decisions, alternatives, rejection rationale

| # | Decision | Alternatives considered | Why rejected |
|---|---|---|---|
| 1 | Convert the checkpoint locally (owner's choice) | pin markldn Q8_0; `--model` self-serve | Their mmproj is the 1024-px artefact with no `preproc_*` keys (F17/F18) → exactly the F12/F14 downscale+tile path; `--model` yields no provenance chain and no repeatable quantization |
| 2 | Reuse arch `deepseek2-ocr`; convert at b12604 | new `unlimited-svg` arch; convert at a newer ref (`ce94c09`) | New arch = `llama-arch.{h,cpp}` + `src/models/*` + Gate-1 ABI-review friction for zero functional gain; a converter newer than the loader is how you ship "loads fine, draws half scale" |
| 3 | **Patch scope = 2 hunks** (v3) | v2's 3 hunks incl. tile-key reads and an `unlimitedsvg` alias | Verified at `mtmd-impl.h:57-60` / `mtmd-model.cpp:1234-1235`: b12604 **already reads the underscore `preproc_min/max_tiles`**; only `KEY_PREPROC_IMAGE_SIZE` is unread (F12), and no artefact we execute uses `unlimitedsvg` (F19). Smaller patch, smaller rebase debt |
| 4 | Additive component, not menu entry 10 | `--preset unlimited-svg` as choice 10; a second interactive prompt | Entry 10 renumbers `1..9` in three places + a duplicated stale error list at `install.sh:570-574` that preflight does not verify, and lets a tracer be advertised to `cmd_claude` as a chat model |
| 5 | Separate download/verify script, not inside `install.sh`'s loop | extend `install.sh:748-870` | That loop is single-model/single-`MODEL_SHARDS` shaped; a second component inside it couples an orthogonal feature to the release-critical path |
| 6 | Agent is the primary caller; MCP + published schema + CLI over one core | gateway-injected, gateway-executed tool | Would graft an agent loop (retries, timeouts, 6 GiB concurrency) onto a protocol translator and edit the file whose prompt strings `test_dsml_tool_calls.py:116-121` greps |
| 7 | Return a ≤1.5 KB digest, never the body | inline SVG; path-only envelope | Inline defeats the token goal (a trace is 1–3 K tokens); path-only forces whole-file reads that cost more than the digest |
| 8 | On-demand + autostart + idle unload + hard RAM gate + own cores + single-flight | always co-resident; ephemeral per-request process | Co-residency adds ~5–6 GiB to a path already at 45–48 GiB; ephemeral spawn pays 3.1 GiB mmap per call and needs new release artefacts |
| 9 | Q8_0 text, F16 mmproj, no quantized vision, no sub-Q8 arm | IQ4_XS arm; mmproj Q8_0 | Q8 is the owner's quality floor; a quantized vision tower adds a second variable to a single-variable experiment and CPU dequant cost in a compute-bound stage |
| 10 | Tier-1 renderer-free metrics are the only blockers | require `rsvg-convert`; write our own rasterizer | Owner constraint on external binaries; a home-grown rasterizer measures our parser |
| 11 | Land on `main`; manifest stays v3.2.5; separate patch file + separate binary | fold into `patches/llama-modchip-v3.2.patch` and re-release | Editing that patch in place desynchronises `release_manifest.json:patch_sha256` and the 12 artefact hashes enforced at `:336-348` across README/RELEASE_NOTES/`cmd_checksums` — and we cannot re-upload binaries |
| 12 | No publish step (owner does not control the org) | pin a future repo; pin markldn temporarily and swap later | A placeholder rev fails the 40-hex rule; a temporary pin can be forgotten and would ship 1024-px weights; `local`+manifest gives the same verification power offline |
| 13 | Vendor-faithful generation: `-c 32768`, `max_tokens=30000` (v3, supersedes v2's 8192) | keep an 8192 default "for agent latency" | The owner asked to follow the vendor's recommended values; F7's 1024-token prefix means the vendor recipe *fits* in 32768 (v2's 16384 + 8192 made §6.3's `truncated == 0` unreachable, i.e. the gate could abort a correct converter for arithmetic reasons). Latency is guarded by `TIMEOUT_S_DEFAULT`, not by a silent cap |
| 14 | Template (`sft` vs `passthrough`) decided by measurement (V_A2) | assume markldn's passthrough template; assume deepseek SFT wrapping | The vendor calls `model.infer(prompt=…)` through `conversation.py`; neither community GGUF proves what llama.cpp must reproduce. A 6-image arm is cheaper than a wrong assumption |
| 15 | No RouteCrack/AVX-512 kernel work; `--spec-type none` + a measured `ngram-map` arm | full RouteCrack 2.0 (corpus, probes, arbiter cert) | `compute_modchip_profile:855-861` would grade it on *dense* thresholds `78,88,94`; at ~90 t/s the model is ~10× faster than the chat model it assists, so drafting is not the bottleneck |
| 16 | Linux only | Windows/macOS/Fedora in the same pass | Gate 3's matrix would demand engine testing we cannot execute here; the preproc fix needs per-platform empirical confirmation |
| 17 | Paper gets a deferred, conditional mention | full §3.16 + figure now; paper untouched | Untouched violates `docs/RELEASE_PROCEDURE.md:45-58` at release time; a full section now buys LaTeX/PDF churn before the numbers exist |

---

## 10. Red-team critique summary (subagent `review`, full pass)

| # | Finding (severity) | Disposition |
|---|---|---|
| 1 | F8/F10 inverted: b12604 reads **underscore** `clip.vision.preproc_min/_max_tiles` (`mtmd-impl.h:57-58`, `mtmd-model.cpp:1234-1235`); hunk A's tile half unnecessary; "metadata-name-mismatch" narrative false — the real bug is `image_size` hard-assigned after the generic read **[BLOCKER]** | **Folded.** Verified myself at the pinned sha (F11/F12). N1 reduced to 2 hunks; F8/F10 rewritten as F12/F18; §0/§2/M8/N17 narratives rewritten; V_B's rationale restated as "no `preproc_*` keys at all" |
| 2 | The plan document itself trips `OPSEC_FORBIDDEN_PATTERNS` (`/home/<name>/` nested inside `/media/…/home/…`) and CI runs `--strict` on push to `main` **[BLOCKER]** | **Folded.** All `…/home/<name>/…` literals removed (F22 now says "the pre-existing user venv on `PATH`"); N17 and step 15 gain explicit OPSEC acceptance |
| 3 | `start_svg_server.sh` referenced but never created; every server flag undefined **[BLOCKER]** | **Folded.** New **N10** `scripts/start_svg_server.sh` with the literal argv list (`--no-mmproj-offload`, `-np/-parallel 1`, `-t`, `--flash-attn auto`, the `--samplers` chain, `--mlock`, `--alias`); N9's `CTX_SIZE_DEFAULT` now reads `SVG_CTX` rather than duplicating it; §8/§6.4 anchored to it |
| 4 | Default build/dist paths need ~16 GiB on a filesystem with **5.7 G free** **[BLOCKER]** | **Folded.** Verified (`/dev/sdb3` 5.7 G). N2/N4 default to the 442 G volume via `MODCHIP_BUILD_DIR`/`MODCHIP_SVG_DIST`, and `--env-check` adds a numeric `require_free_space(25)` FAIL |
| 5 | `modchip stop` (`:453` unanchored `pkill -f …/bin/llama-server`) kills a BUSY helper mid-trace and can kill any process merely naming that path; empirically reproduced **[BLOCKER]** | **Folded.** M1(e) narrows to `llama-server-nemotron( \|$)`; helper stops only via its own pid file; flock-aware refusal without `--force`; §8 rows + step-9 inverse `pgrep` test |
| 6 | Context arithmetic impossible: vendor = 1024-token prefix + 30 000 output vs `CTX 16384`/`max_tokens 8192`, while §6.3 required `truncated == 0` **[BLOCKER]** | **Folded.** F7 added (README:56), §6.4 rewritten, `-c 32768`, `MODES` carry `max_tokens=30000`, `IMAGE_TOKENS=1024` named + asserted, clamp formula anchored; decision 13 records the reversal of v2's 8192 default |
| 7 | Build-order breaks: step 4 depended on an Xylolabs artefact nothing downloaded; step 11 needed a pristine binary that step 2 overwrites; step 13 depended on a file from step 6; manifest hand-transcription; `--strict` unachievable on a dirty tree **[BLOCKER]** | **Folded** all five: new `oracle` channel (N5/N6/step 3); `--no-patch` → `bin/llama-server-baseline` (N2, recorded sha256 in the gate JSON); step 13 uses a synthetic header fixture; N4 is the single writer of N5; steps 14/15 use `--allow-dirty` then one post-`git add` clean run |
| 8 | CI is CPython 3.11 with numpy only; every tracked `.py` is AST-parsed and `unittest`-discovered **[MAJOR]** | **Folded.** `[3.11]` contract on all new Python, lazy `PIL`/`torch`/`cairosvg` imports, `skipUnless` guards, and N3's header changed from "3.12+" |
| 9 | `/health` 200 is not an identity check; two workspaces / a chat server on 8790 attach silently **[MAJOR]** | **Folded.** N8 `assert_server_identity()` against `--alias Unlimited-SVG-Q8_0-2048`, exit 75; §8 row; step-8 acceptance |
| 10 | Chat template + array-content path unproven; vendor prompt is a literal string **[MAJOR]** | **Folded** by measurement: N3 `--template passthrough\|sft`, arm **V_A2**, decision 14; step 8 must show the image was consumed (§6.5) |
| 11 | Sampler story inconsistent (`--samplers` excludes the samplers whose request fields we claim to send) **[MAJOR]** | **Folded.** §8 states the chain excludes `dry/penalty/top_z/in_suffix`, that the request fields are inert-by-design and kept only to surface llama.cpp's ignored-param log, and that the *server-side* chain is asserted from the log, not just the client payload |
| 12 | M4 relative path + "TUI command table" does not exist (real anchors: `chat.py:911-936`) **[MAJOR]** | **Folded.** M4 now names the insertion point after `/think` `:929-935` before the append at `:936`, and an `abspath`-derived `svg_helper.py` path |
| 13 | M3(a) "keep the header within 2–28" is impossible; `:158` must become `2,29` **[MAJOR]** | **Folded.** M3(a) is now one atomic two-part change; confirmed `cmd_help`'s awk form needs no range bump (contrast drawn in §1.5) |
| 14 | `exit 2` inside `inspect_gguf` would kill `--audit`/TUI **[MAJOR]** | **Folded.** Refusal moved to `main()`; `inspect_gguf` gains recognition only; new test asserts no `SystemExit` |
| 15 | No defence against `<\|im_start\|>`/DSML markup inside traced content reaching the gateway parsers **[MAJOR]** | **Folded.** N7 `_scrubs_control_seqs` on every digest string, named test, and the explicit rule that the on-disk `.svg` stays faithful while only the agent-facing digest is neutralised |
| 16 | Base64 2048² body size untested; suggests passing file paths **[MAJOR]** | **Partially folded.** Base64 data-URL retained (a `file://` + `--allow-paths` route widens the server's read surface for no functional gain — **rejected**), plus a mandatory largest-body acceptance test in step 8 and `MAX_IMAGE_BYTES` raised to 64 MiB |
| 17 | RAM gate's 8.0 GiB is a guess; F1's RAM figure wrong **[MAJOR]** | **Folded.** F2 corrected to 60.43 GiB; `MIN_FREE_GIB_DEFAULT` set from a step-8 measurement with the chat server resident; `--mlock` added to N10 so the number means committed bytes |
| 18 | M5's "don't add `MODEL_REV` scanning of `scripts/*.sh`" guards a check that doesn't exist **[MINOR]** | **Folded.** Sentence deleted; the real hook point (`:292-348`) confirmed |
| 19 | M1 acceptance greps fragile/self-contradictory **[MINOR]** | **Folded.** Replaced with `cmp` of captured `resolve_default_model` output; the `diff ./modchip status` clause removed |
| 20 | Gate JSON filename matches `results/*_vXY.json`, which `docs/RELEASE_PROCEDURE.md:55` requires to carry `model_label`/sanitised `model_path`; `_v33` also contradicts "no `v3.3` string" **[MINOR]** | **Folded.** Renamed `unlimited_svg_preproc_gate_v1.json`; both keys added to N19's schema (basename only, OPSEC-safe) |
| 21 | `ninja` also missing; broken `pip` shebang ⇒ use `"$PY" -m pip` **[MINOR]** | **Folded.** F21/F22 record both; N2 `ensure_cmake_ninja()` and a `ninja` line in `--env-check` |
| 22 | Double padding asserted, not proven (`base_size` provenance; mtmd resizes again) **[MINOR]** | **Folded (as far as source allows).** F13 records `base_size(hparams.image_size)`; §6.5's log assertion requires `2048` end-to-end rather than trusting "already square ⇒ no-op"; the residual (bicubic round-trip on an exact-size image) is accepted as measurable noise, and `aspect_err_ink` would expose it |
| O1 | Over-engineering: drop `gateway/tools/raster_to_svg.json` **[review suggestion]** | **Rejected (kept, demoted).** The owner explicitly asked for surface "3" (published schema + plain call path); it is one JSON file, and N16 now states plainly that nothing loads it programmatically so it cannot be mistaken for wiring |
| O2 | Over-engineering: drop N1 hunk C **[review suggestion]** | **Folded.** Deleted (see finding 1) |
| O3 | Over-engineering: drop `svg_minify.py` | **Folded as a merge.** N7 `tidy()` keeps only the provably safe subset (strip after `</svg>`, comments, inter-tag whitespace) and drops geometry rewriting; no separate module, no `MinifyResult` telemetry |
| O4 | Over-engineering: drop the V_C arm | **Folded as conditional.** Kept but executed only when the verdict would otherwise be a false negative; it is the only arm that separates "our text conversion is wrong" from "the mmproj/metadata is wrong" |
| O5 | Over-engineering: drop `serve-http` / `SvgHttpHandler` | **Folded.** Deleted from N8; subcommands are `run\|start\|stop\|status\|digest` |
| O6 | Over-engineering: drop `mem_available_gib()`, `renderer_free`, `sha256`, `bytes_before/after` | **Partially folded.** `renderer_free`, `bytes_before/after` deleted; `mem_available_gib()` **retained** (the reviewer's "duplicate of `install.sh:1097`" is an `awk` in a different language — Python needs its own reader) and `sha256` retained (it is the artefact identity the digest returns and the tests assert) |
| O7 | Over-engineering: drop `check_svg_engine_patch_applies` | **Folded.** Deleted from M5 — a check that SKIPs when its precondition is absent can never fail |

---

## 11. Open questions

None that block execution. Deferred **by explicit owner decision**, recorded so a later agent does not re-open them:

- **Publishing a `Synchopate` GGUF repo** — deferred ("we don't own Synchopate; local-first; works perfectly on this machine is the goal"). Until it happens, `local` is the shipping channel and M5's manifest checks stand in for Gate 0's `MODEL_REV` rule. Owner action; N17 §11 lists it.
- **Windows / Apple Silicon / Fedora** — deferred (Q11). N17 §10.
- **`iou_ink` absolute values** — unknowable until step 11 runs, which is why §6.3 states the ship rule as a *margin against V_B* and provides `TIE_TIER1_ONLY` for the renderer-less case.
- **Chat template ground truth** — unknowable from the card alone (it calls `model.infer()`, not llama.cpp); resolved by arm **V_A2** rather than by an assumption (decision 14).

---

## 12. Execution record (branch `unlimited-svg`, c89002f..HEAD)

All 15 steps landed, one commit per phase (`git log --oneline c89002f..HEAD`). The
first published gate (v1, 6 images × 1 sample) returned **`SHIP_LOCAL`**: V_A
(ours, 2048 single view, 0 tiles) mean `iou_ink` **0.7952** vs V_B (markldn on
pristine b12604, 1024 + up to 9 tiles) **0.6142**, margin +0.181 against the 0.02
the rule asks for; Tier-1 clean for every arm; per-arm `image_size`/`tiles` read
from each arm's own server log (`benchmarks/results/unlimited_svg_preproc_gate_v1.json`).
**Superseded as the gate record by the v2 gate at the end of this section.**
Plan decision 14 was settled by measurement: the vendor form (`passthrough`,
i.e. the literal `<image> SVG:`) beats the deepseek-sft wrapping 0.795 vs 0.587,
so the template the manifest pins is the one that ships.

**What the plan got wrong, measured on this host (each one is obeyed in the code):**

| # | Plan said | Reality at `46eb1742d` / on this box |
|---|---|---|
| 1 | `IMAGE_TOKENS = 1024` (§6.4, N8) | **1057** LLM positions = `32*(32+1)+1` (1024 patches + 32 `image_newline` + 1 `view_seperator`); a phantom 640 tile adds ~110 more. Clamp recomputed: `32768-1057-64 = 31647 > 30000`, so the vendor recipe still fits one window. |
| 2 | §6.5's single `image_size…tiles` regex | The two facts are on **different** lines, the tiles line is **absent** when `max_tiles==0`, and mtmd's whole `LOG_INF` hparams block is filtered unless the server runs **`-lv 4`**. Shipped check: `image_size:\s+(\d+)` + tiles-by-absence, windowed to the current load (an unbounded scan let one historical 1024/9 start brick every later correct start). |
| 3 | N10 argv `--mlock`, `--n-prompts`, `--batch-id` | None of these exist at b12604: it is **`-lm mlock`** (`common/arg.cpp:2666`), and `--n-prompts`/`--batch-id` are absent from the parser entirely. `ulimit -l` is 8 MiB here, so the kernel refuses the actual mlock (logged); the non-mmap load mode the gate's arithmetic assumes is still selected. |
| 4 | `MIN_FREE_GIB_DEFAULT` ≈ 8.0 | Warm+busy **22.9 GiB** → gate **26.0**, because the 2048 mtmd CPU graph is **18868 MiB** (vs 1213 MiB at 1024 — the direct RAM price of the vendor-faithful view). The graph lands at *request* time, so a second gate (18.5 GiB) runs before the first POST. **Superseded by the f16-mask correction below: the graph is 6436 MiB and the gates are 13.0 / 7.0 on the `017c3a785` pin.** |
| 5 | V_A = sft, V_A2 = passthrough (§6.2) | Inverted: `modeling_unlimitedsvg.py:741` calls `format_messages(..., sft_format='plain')`, so `passthrough` **is** the vendor prompt (with a prepended BOS id 0 at `:882`). The plan's names were kept; the contents were corrected in the harness and in `decision.rule`. |
| 6 | ~90–110 t/s | **~55 t/s** decode at 4 pinned threads (48.8–60.6 per image; v2 gate arm means 49.3–54.4); prompt evaluation on the 2048 view ~20 s (20.0 s in the v2 gate; ~24 s in the first v1 run). A 30 K-token loop is a ~20-minute stall, hence the bench's per-image deadline and `TIMEOUT_S_DEFAULT=900`. |
| 7 | `general.source_repo`/`source_rev`, `tokenizer.ggml.added_tokens`/`byte_scores`, `*.add_token_sep` | Not GGUF keys at this sha. Real spellings used: `general.source.huggingface.repository`, `general.version`, `general.url`, `general.source.url`, `tokenizer.ggml.add_sep_token`, `tokenizer.ggml.padding_token_id`. `deepseek2-ocr.rope.dimension_count = 0` and `clip.vision.feed_forward_length = 64` (heads×4 convention) match the one working third-party GGUF. |
| 8 | `aspect_err_ink` is "the primary discriminator" | True only after two `content_bbox` bugs were fixed: the vendor opens every document with a **full-canvas white path** (so the content box was the canvas, and all three arms scored identical values to 15 digits), and arcs were boxed by **endpoints only** (the donut's two 180° arcs share an x, so a circle measured 20 px wide and V_A nearly lost the gate to a parser bug). |
| 9 | §8's row "inert `repeat_penalty`/`dry_multiplier` in `SAMPLING`" | The shipped request body carries exactly `{top_k, top_p, min_p}`; the inert fields were never added. The server-side chain is asserted from the log, as the plan wanted. |
| 10 | N3's `compare_pos_tables(tol=2**-11)` | The Xylolabs oracle stores **those two tables as f32**, so bit-exactness was the honest criterion. Result: **0.0 error** against an independent 2048 implementation, while bicubic-without-antialias and bilinear are ~1e-3 off — the vendor's `F.interpolate(mode='bicubic', antialias=True, align_corners=False)` is reproduced, not approximated. |
| 11 | step 8 "measure with the chat server resident" | Impossible here (no chat model on this box). The floor is helper-only; said so in the code comment and in the doc. |

**Additions the plan did not ask for** (both from the pre-merge review, both guards
the plan's §8 table implicitly needed): a second `flock` (`run/svg_server.start.lock`)
around ABSENT→launch, because two starts used to leave an orphaned ~11 GiB server
whose pid file had been overwritten by the loser's dead pid; and a request-time RAM
gate (row 4). The prepared 2048 raster is now keyed on `(abspath, size, mtime)` and
written inside the request lock — with the old basename-only name, two agents
tracing different `logo.png` files could be served each other's image.

**Deferred (M9, unchanged from §11):** `bug_report.yml` preset placeholder, paper
§3.16 promotion (the §6.3 trigger *is* met now — margin 0.181 ≥ 0.05,
`paper_promotion: true` in the gate JSON), README/FAQ rows required by
`docs/RELEASE_PROCEDURE.md:45-58` at the next real release, folding the three hunks
into `patches/llama-modchip-v3.3.patch`, and the `Synchopate` publishing decision.
`release_manifest.json` and `patches/llama-modchip-v3.3.patch` are untouched
anywhere in the range, and `python3 scripts/preflight_release_check.py --strict
--run-cpp-tests` passes on the clean tree.

**Correction, measured after the v3.3.0 merge (engine pin now `017c3a785` /
b12981):** row 4's numbers were real but they were the **f32-mask** reality, and
the pin move found out why the 2048 view cost 18.4 GiB. The SAM rel-pos mask in
`tools/mtmd/models/deepseekocr.cpp` is `ggml_repeat`'d to
`[W*H, W*H, n_heads, B]` *before* it is consumed — at 2048 px that is
`16384*16384*16*4` B = **16 GiB of f32**, one tensor that was effectively the
whole vision compute buffer. Flash-attn consumes the mask as f16, and our argv has
FA enabled whether we ask or not (`--flash-attn auto` resolves to *enabled* on
the CPU backend, `mtmd-subcontext.cpp:179-189`, and `--cache-type-v q8_0` makes it
mandatory: `--flash-attn off` refuses to start on the b12981 binary), so the third
hunk of `patches/upstream/unlimited-svg-mtmd-v2.patch` casts the two rel-pos
matmul outputs to f16 *before* the repeat. Measured on this host, same method as
row 4 (one real `./modchip svg run` of a corpus raster, `/proc/<pid>/status` at
0.25 s): `mtmd_context: CPU compute buffer size` **18868.22 → 6436.22 MiB**
(1213.02 MiB is what the unpatched 1024 view prints), and the process peak
**VmRSS == VmHWM == 11,779,188 kB = 11.23 GiB** (5.20 GiB after the mlocked load).
The gates moved with the measurement: `MIN_FREE_GIB_DEFAULT` **26.0 → 13.0**
(11.23 + ~15 % slack) and `REQUEST_GRAPH_GIB_DEFAULT` **18.5 → 7.0** (6.29 GiB
rounded up, which also keeps it a usable "graph already resident" test between
5.20 and 11.23 GiB). Nothing about the old figures was padding — halve the graph,
half the floor; `v1` is archived at `patches/archive/` and the tests now re-derive
both floors from the raw measured kB.

**v2 gate (the definitive published quality-gate record, this branch):** the §6.3
rule was rewritten to be *paired* (per-image median over fresh-server-session
repeats, deltas over the images clean in both arms), *noise-aware* (one-sided
bootstrap over images + the within-arm repeat swing reported next to every
delta) and *baseline-flexible* (block on the best non-shipping arm actually
run). The run: **14 deterministic images** (`corpus2` — the six published,
byte-identical, plus the eight expansion images) × **3 repeats** × 3 arms =
126 generations at temp 0: V_A (shipping artefact, engine pin `017c3a785`/b12981
+ the 3-hunk `unlimited-svg-mtmd-v2.patch` incl. the f16 rel-pos mask → 6436
MiB graph) vs **V_U** (upstream's shipped Q8_0 preset: their GGUFs, sha-verified
against their published `SHA256SUMS.txt`, on the portable engine build upstream
releases, `--jinja`, 1024 overview + up to 32 tiles) and **V_UM** (their default
MaxQ preset). Fairness: all 14 `prepared_sha256` rasters byte-identical across
arms; Tier-1 clean 42/42 every arm; no rows excluded. Result: paired mean
`iou_ink` **+0.0581 vs V_U** (11/14 wins, bootstrap p = **0.058**, CI
[−0.016, +0.128]) and +0.0710 vs V_UM (p = 0.064); aspect guard vs V_U held
(−0.0223). **Verdict `FALLBACK_REF` (exit 10): NOT RESOLVED at 14 images** —
the 2-repeat stage of the same corpus said `SHIP_LOCAL` (p = 0.0317, archived
at commit `32acf55`) and the third repeat moved the bootstrap back across the
boundary; the direction is consistent in every state, the significance sits on
the 0.05 line, and the `paper_promotion` clause (≥ 0.05) is met only at that
same borderline number, so M9 promotion is *not* taken while the verdict is
`FALLBACK_REF`. Where the margin lives: `barchart` +0.20, `icon_ring` +0.26,
`wordmark_large` +0.30; where it leaks: the coarse pixel-art images lose
(`pixel_icon_64` −0.21, `pixelated_icon` −0.18 vs both upstream presets — the
resample-probe asymmetry of §7-deviation-3 stands at the bicubic default).
`wordmark`'s 0.7612 aspect error is now explained: all arms trace it as a
`<text>` element, `content_bbox` falls back to the square canvas, and
|1 − 4.188|/4.188 = 0.7612 identically for every arm and repeat. Cost: our
1060-prompt-token single view vs upstream's 1916, same ~20 s prompt eval,
+2.2 GiB peak RSS (11.59 vs 9.42 GiB gate-run `VmHWM`). Data:
`benchmarks/results/unlimited_svg_preproc_gate_v2.json` +
`benchmarks/QUALITY_GATE_UNLIMITED_SVG.md`. Next lever: more corpus *images*,
not more repeats.
