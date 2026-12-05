# WHAT NEXT — Unlimited-SVG helper, next session

**Goals, in priority order**

1. **Quality**: turn "directionally better, not significant" into a resolved verdict, and fix the
   one class where we are measurably *worse* than upstream (coarse pixel art).
2. **Memory**: get the helper's peak resident size under ~10 GiB (it is 11.6 GiB today) without
   giving up the 2048 single view, which is where the quality comes from.
3. **Iteration cost**: the published gate is 126 generations (~40-90 min). Most of a session went
   into waiting for it. Make the loop minutes, not hours, and keep the long run for publication only.

---

## 0. Working layout (agreed, verify at the start of the session)

| path | what it is | keep? |
| --- | --- | --- |
| `<repo checkout on main>` | upstream sync only: `git fetch upstream && git merge --ff-only upstream/main`. Do NOT edit here. | yes |
| `${NVME}/modchip-wt-svg` | git **worktree** holding branch `unlimited-svg` — this is where the helper work happens (`git worktree list` to see it) | yes |
| `${NVME}/modchip-workspace` | `WORKSPACE_DIR`: engines in `bin/`, verified weights in `models/svg/`, `run/`, `logs/`, output `svg/`. Both checkouts point here via their gitignored `.modchip_workspace` file | yes |
| `${NVME}/models/svg` | `MODCHIP_SVG_DIST`: the HF checkpoint (6.3 GB), upstream's downloaded GGUFs (~6 GB), reference + oracle channels, and all bench workspaces | yes (see GC in §3.6) |
| `${NVME}/modchip-build` | llama.cpp clones + cmake build dirs + `venv-convert` (has `cmake`, `ninja`, `torch`, `numpy`) — needed because `cmake`/`ninja` are not on the system PATH | yes |

Start with:

```bash
cd ${NVME}/modchip-wt-svg          # branch unlimited-svg
source "${WORKSPACE_DIR}/host-env.sh"   # NVME, WORKSPACE_DIR, MODCHIP_SVG_DIST, PY, VENV, PATH(cmake/ninja)
./modchip svg status && python3 -m unittest discover -s scripts -p 'test_*.py'
```

`host-env.sh` is written by hand (it contains host paths, so it lives **outside** the repo, next to
the workspace). Recreate it if it is missing — `docs/UNLIMITED_SVG_OPTIMIZATIONS.md` §Reproduce
lists what each variable must point at.

### 0.1 What the folders hold, and what deleting each one costs

23.1 GiB of *unique* data across the four (measured after de-duplication; the volume is btrfs with
`compress=zstd`, so `df` and `du` disagree by design — trust the unique-bytes number).

| bytes | what | cost of deleting |
| --- | --- | --- |
| 6.3 GB | `models/svg/ckpt/` — the pinned HF checkpoint | must re-download (~2 h on a bad day) to re-convert; keep |
| 4.0 GB | `models/svg/*.gguf` — our Q8_0 + 2048 mmproj | rebuild: ~10 min. **These same bytes are also at `modchip-workspace/models/svg/` as hardlinks, not copies** (see the installer note below) |
| 5.9 GB | `models/svg/upstream/` — upstream's Q8_0 + MaxQ + mmproj (the V_U/V_UM arms) | the arms stop working. If WHAT_NEXT §3 retires V_U, their 2.9 GB Q8_0 is the first thing to drop (their default MaxQ preset is the baseline that matters) |
| 3.7 GB | `models/svg/ref/` — markldn's channel | the converter's tensor-parity gate and the retired V_B arm |
| 0.8 GB | `models/svg/oracle/` — position-table oracle | the bit-exactness check in `convert_unlimited_svg.py` |
| 2.6 GB | `modchip-build/` — llama.cpp clones + cmake build dirs + `venv-convert` (has **cmake**, **ninja**, torch: the converter imports it lazily for the interpolation helpers) | cold rebuild ~20 min, plus reinstalling cmake/ninja (they are **not** system-wide on this box) |
| 13 MB | `modchip-wt-svg/` — the git worktree (branch `unlimited-svg`) | nothing: `git worktree add` again |

Two permanent-looking wastes that are now gone, so nobody re-does them:

- **The runtime model copy.** `install_local()` used to `cp` 3.8 GB from `models/svg/` into
  `WORKSPACE_DIR/models/svg/`. Both live on one filesystem, so the runtime path is now a **hardlink**
  to the same inode (`--copy` forces a real copy, e.g. before moving a workspace between volumes).
  The unlink-before-link is deliberate: `cp -f A B` where `B` is a hardlink of `A` is GNU cp's
  "are the same file" case, and a rebuilt artefact must get a fresh inode, never an in-place write.
- **`Unlimited-SVG-f32.gguf` (11 GB).** The pipeline's documented intermediate, left behind by a
  re-run. If you re-run `build_unlimited_svg_gguf.sh`, expect it to reappear: delete it after, or
  teach the script a `--keep-f32` flag (default off) — small, worth doing next time you are in there.

Still reclaimable if the volume gets tight, in order: upstream's Q8_0 (2.9 GB, only V_U needs it),
`ref/` (3.7 GB, only the parity gate), `ckpt/` (6.3 GB, re-downloadable).

---

## 1. Memory: get under 10 GiB

Measured today (gate run, `-lm mlock`, 4 threads):

| phase | size |
| --- | --- |
| after model load (mlocked) | 5.20 GiB |
| after first image request | **11.6 GiB** (VmHWM) |
| of which mtmd compute buffer | **6.34 GiB** |

The buffer is one tensor: the decomposed relative-position mask `[n_kv, n_q, sam_heads, B]`
at 16384 patches × 12 heads in f16 ≈ 6.1 GiB. Hunk 3 of
`patches/upstream/unlimited-svg-mtmd-v2.patch` already removed the f32 copy (18.9 → 6.4 GiB).

**Candidate: hunk 4 — row-chunk the mask (best expected win).**
`build_attn` already calls `ggml_flash_attn_ext` per layer; the mask's `n_q` rows are
independent, so `tools/mtmd/models/deepseekocr.cpp` could build the mask for `n_q / C` rows at a
time, call `build_attn` on that row block, and concatenate the outputs. With C = 2 the peak mask
halves (≈3 GiB), C = 4 quarters it. Values are bit-identical, just fewer alive at once.
*Do it behind `MODCHIP_SVG_MASK_CHUNKS` (default 1 = today), measure C = 1/2/4 for VmHWM,
prompt-eval seconds and per-image iou, and require the iou medians to match C=1 before shipping.*

Also worth measuring, cheaper but smaller:

- `-c 32768 → 20480`: the KV cache is q8_0; ~0.5 GiB back, at the cost of max output length.
- `--cache-type-k/v q8_0` is already on; `-ct q8_0` for the **model** weights is not ours to choose
  (we ship Q8_0), but a 2048-view + Q4/Q5-K text quant of our own conversion would save ~0.6-0.9 GiB
  at a quality cost we have not measured (upstream's own Q8-vs-MaxQ showed quant is noise on
  *this* task — −0.034 ± 0.066 iou — so a smaller quant may be nearly free; measure it, don't assume).
- `--warmup` off: the first request allocates the graph anyway; warmup only moves the cost earlier.
  Only relevant if we want a lower *transient* peak for the RAM gate message.

If hunk 4 lands, re-measure and lower `MIN_FREE_GIB_DEFAULT` (13.0) and
`REQUEST_GRAPH_GIB_DEFAULT` (7.0) — and update the tests that derive the floors from the recorded
measurement (`scripts/test_svg_helper.py`, `MEASURED_WARM_BUSY_KB`).

---

## 2. Quality: resolve the verdict, and fix pixel art

Current published record: `benchmarks/results/unlimited_svg_preproc_gate_v2.json` (14 images × 3
repeats × 3 arms) → `FALLBACK_REF`, mean paired iou **+0.058** vs upstream Q8, **11/14 wins**,
bootstrap **p = 0.058** (bar is 0.05). Direction stable, significance is the missing piece.

**2.1 More images, not more repeats.** The within-arm repeat spread of a single image is up to
±0.29 (same binary, same pixels, temp 0 — multi-threaded reduction order), so repeats cannot resolve
it; the bootstrap runs over *images*. Target: ~24-30 images, with the 14 existing ones byte-stable
(their sha256s are referenced by published records; `scripts/svg_corpus.py` must keep them).
Suggested additions: 4 pixel-art variants (different block grids/palettes), 3 text-heavy samples
(different lengths, aspect far from 1.0), 2 dense charts, 2 icon-with-detail, 2 diagrams with thin
strokes and 2 mixed layouts. Keep class balance ~even so the paired mean does not hinge on one class.

**2.2 Pixel art is where we lose.** `pixel_icon_64` −0.21, `pixelated_icon` −0.18 against both
upstream presets, and the resample experiment says it is *not* the prepare filter: `auto` (nearest
for proven block grids) helped `pixelated_icon` (+0.225) but hurt `pixel_icon_16/32` (−0.075/−0.158)
and upstream gained more than we did on one of them. So the loss is intrinsic to a single full-frame
view at 2048 vs 1024 overview + native 640-px tiles. Ideas, cheapest first:

- **Stop upscaling block art.** We pad/resize every input to a 2048² canvas; for a 512² source that
  invents detail the source never had. Try a "native + pad" mode for detected block grids (keep the
  artist's pixels, let the engine's own resize do the rest) and A/B it on the four block images.
- **Padding colour.** We centre on gray 127 (the vendor's `image_pad_color`). For pixel art the gray
  border is extra colours the model must not trace; try white (the composite colour) and edge-replicate.
- **Hybrid**: if a block grid is detected, run the *tiled* path (which upstream proves is better for
  that class) — i.e. honour a per-image policy instead of one global view. Costs a second code path;
  only do it if the two above fail and pixel art matters for the real workloads.

**2.3 Text.** `wordmark` (24-px phrase) is our worst image (~0.31 iou) in every arm. The 0.7612
aspect error there was an instrument artefact, now fixed (`bbox_source: fallback-canvas` ⇒ not
measurable). Remaining questions: is the low iou a real model weakness at small text, or the ink-IoU
metric punishing thin glyphs? A cheap discriminator: compare per-image iou against the *stroke-level*
F1 on a rasterised render, or look at the traces directly (`${MODCHIP_SVG_DIST}/bench/gate14/V_*/svg/`).

**2.4 `document_layout` scores aspect error > 1 in every arm** — either the metric or the corpus
sample is wrong; it is the last unexplained number in the table.

**2.5 Paper promotion** (plan §6.3 / M9): needs mean Δ ≥ 0.05 *and* 3× better aspect. Δ is 0.058 but
the aspect part is not close, so do not claim it yet.

---

## 3. Make the loop fast (the actual time sink)

1. **Delete the dead arms.** `V_A2` (sft template — lost on measurement, and its artefact dir
   `${MODCHIP_SVG_DIST}/sft/` was deleted, so running it today just errors) and `V_C` (conditional,
   never triggered since our text conversion matched). Remove them from `VARIANTS` and the default
   list; the decision is recorded in `ARCHITECTURE_PLAN_unlimited-svg-helper.md` §12. History lives
   in git.
2. **Two tiers.** `--quick` = 6 fixed images × 1 repeat × `V_A,V_UM` (12 generations, ~7 min) whose
   output is explicitly labelled *directional* (the rule already refuses to decide on one repeat).
   Publication run = full corpus × 3 repeats × 3 arms. Document both commands in
   `docs/UNLIMITED_SVG_OPTIMIZATIONS.md` §Reproduce.
3. **Never re-generate to re-score.** `--rescore <json> --rescore-svg <dir>` recomputed the whole
   v2 gate from stored SVGs in ~2 seconds. Any metric/threshold change should start there.
4. **Parallel arms.** 16 cores, 60 GiB. Arms currently run one at a time; two servers
   (~11.6 + ~9.4 GiB) fit, and 4 threads on disjoint cores each keeps them honest. A `--parallel 2`
   on the arm loop would nearly halve the published run. Keep the *repeats inside one arm* serial —
   they share a session's page cache and would contaminate the RSS samples.
5. **Shorten the tail.** Long generations dominate: `gen_tokens` means are ~600 but the tail hits the
   30 K cap. `--max-tokens 4096` for the quick tier; for the published tier, check how often
   `truncated_by == max_tokens` on the full budget before assuming 30 K is needed.
6. **GC the bench volume.** `${MODCHIP_SVG_DIST}/bench/*` accumulates a workspace per run
   (`gate14`, `pixelauto`, `h2h_r*`, `corpus`, `corpus2`, `review`). Keep each run's SVGs + JSON (they
   are the evidence, ~1.4 MB each), delete the per-arm `ws/` directories (logs/pids/locks only). Add a
   `--gc` to the harness or a documented one-liner.
7. **Tests are not the problem**: 169 tests in ~3 s. Keep adding to them; only the bench is slow.

---

## 4. Loose ends worth deciding, not measuring

- **Upstream PR?** `patches/upstream/unlimited-svg-mtmd-v2.patch` is a general improvement
  (`preproc_image_size` honoured for DEEPSEEKOCR, `max_tiles = 0` meaning "no tiles", and −12 GiB
  of vision graph). Offer it as a fix; if they take it, our patch shrinks to nothing and the helper
  rides their release engine.
- **Ask upstream for the MaxQ imatrix** so a small quant of *our* conversion is comparable to theirs.
- **Fold the hunks into `patches/llama-modchip-v3.4.patch`?** plan M9 says "at release time"; it
  changes `patch_sha256`, so it is a release decision for the maintainer, not a helper decision.
- **`install.sh --with-svg`** currently installs *our* channel. Once upstream's preset is the chat
  surface, decide whether `--with-svg` should also be the thing `./modchip svg` uses by default (it is
  now) and whether their preset and ours should share one weights directory (they do not:
  `models/unlimited-svg/` vs `models/svg/`) — deliberate, keep, and it is documented in FAQ Q19.
- Push state: `origin/unlimited-svg` and `origin/main` are up to date as of this session's end
  (`4fc3a9e`, `6f5b3a8`).

---

## 5. Do-not-break list (the guards that paid for themselves this session)

- `preflight_release_check.py --strict` must stay at 0 errors on a clean tree; `check_svg_helper_pins`
  watches the manifest against upstream re-uploads.
- Provenance is read from **the arm's own server log** (`image_size` / tiles-by-absence, `-lv 4`,
  log rotated at launch). A verdict without log lines is not a verdict.
- Fairness digests (`prepared_sha256`) must be equal across arms in every published run.
- The gate is `git apply --check` + hunk count + portable flag block — a `-march=znver5` build
  produces 3/12 malformed SVGs and +50 % prompt-eval, so build flags are part of a measurement.
- Do not edit a test to match a number that moved, unless the move is explained by a measurement
  (this session's RAM-floor change and the aspect-metric fix both carry the proof in the test body).
