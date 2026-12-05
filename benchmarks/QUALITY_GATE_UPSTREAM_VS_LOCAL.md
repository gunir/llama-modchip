# Quality gate - our helper vs upstream's shipped Unlimited-SVG preset

Data: `benchmarks/results/unlimited_svg_upstream_vs_local_v2.json` (6 corpus images x 3 fresh sessions x 3 arms = 54 generations, temp 0).

Both sides ran the engine **upstream actually ships** (`017c3a785`/b12981, portable `-march=skylake-avx512 -mavx512vbmi -mavx512vnni`, `GGML_NATIVE=OFF` - the same flag block `install.sh --prebuilt` selects), on byte-identical prepared rasters.

## Arms

- **V_A** - A ours (B4 + our 2048 mmproj, no --jinja)
- **V_U** - U upstream Q8 (B3p portable + upstream mmproj, --jinja)
- **V_UM** - UM upstream MaxQ (B3p portable + upstream mmproj, --jinja)

## Provenance, read from each arm's own server log

| arm | image_size | preproc_tiles | mtmd buffer MiB | valid_xml / 18 | binary sha |
|---|---|---|---|---|---|
| V_A | 2048 | absent (= 0) | 6436.22 | 18 | 383565284e11 |
| V_U | 1024 | 2 - 32 | 1213.02 | 18 | e859d714b405 |
| V_UM | 1024 | 2 - 32 | 1213.02 | 18 | e859d714b405 |

## Outcome

| arm | iou (mean of medians) | iou (mean of 18) | aspect_err | peak RSS GiB | prompt tok | prompt eval s | wall s |
|---|---|---|---|---|---|---|---|
| OURS | 0.769 | 0.764 | 0.147 | 11.72 | 1060 | 21.0 | 34.2 |
| upstream Q8 | 0.597 | 0.625 | 0.151 | 7.87 | 1916 | 20.2 | 33.5 |
| upstream MaxQ (their default) | 0.652 | 0.659 | 0.163 | 7.18 | 1916 | 21.1 | 33.9 |

- OURS vs upstream Q8 (quant-matched): paired mean over the 18 rows **0.139** +/- 0.071 (t=2.0, wins 12/18), mean-of-medians 0.172. **Not resolved** - the arms' own repeat swing is up to 0.540 per image, and the per-image median deltas are barchart +0.49, geometric_logo +0.43, icon_ring +0.37, nested_shapes +0.02, pixelated_icon -0.26, wordmark -0.02.
- OURS vs upstream MaxQ (their DEFAULT preset): paired mean **0.105** +/- 0.042 (t=2.5, wins 15/18), mean-of-medians 0.116. **Resolved, small**: the bootstrap CI excludes zero at 6 images, but no single per-image delta (-0.03, +0.09, +0.12, +0.12, +0.16, +0.24) exceeds MaxQ's own per-image swing (0.679).
- upstream Q8 vs upstream MaxQ (their own two presets): -0.034 +/- 0.066 - nothing. Quantisation is not where the quality difference lives.

## Noise quant - why a single sample is not evidence

| image | |d| OURS | |d| upstream Q8 | |d| upstream MaxQ |
|---|---|---|---|
| barchart | 0.006 | 0.540 | 0.187 |
| geometric_logo | 0.092 | 0.419 | 0.225 |
| icon_ring | 0.164 | 0.278 | 0.679 |
| nested_shapes | 0.089 | 0.124 | 0.144 |
| pixelated_icon | 0.304 | 0.112 | 0.324 |
| wordmark | 0.057 | 0.370 | 0.297 |
| **worst** | 0.304 | 0.540 | 0.679 |

## Cost of our 2048 view, and where the bytes went

- without the f16 rel-pos-mask hunk: `18868.22 MiB`
- with it: `6436.22 MiB` (-12432 MiB)
- mechanism: the mask is `[W*H, W*H, sam heads, B]`; casting the two rel-pos matmul outputs to f16 *before* `ggml_repeat_4d` expands them means the f32 per-head tensor is never materialised. `--flash-attn auto` already resolves to enabled on CPU (`mtmd-subcontext.cpp:179-189`) and `--cache-type-v q8_0` requires it, so the branch is always live for us - the saving needs no flag change.
- prompt eval is a wash against upstream (their path sends ~1.9 k vision tokens for our ~1.1 k); the residual cost of the 2048 view is ~5.2 GiB of graph, not 18.4.

## Resample-filter probe (the pixel-art case)

- `pixelated_icon`: non-bicubic upscale mean 0.884 (n=5) vs shipped bicubic 0.635 (n=3) -> 0.249, exact one-sided p=0.018; every non-bicubic sample beat every bicubic one.
- `geometric_logo`: the same knob moves the other way (-0.260), so it is a per-image trade, not a free win. NEAREST and BOX produce byte-identical rasters on integer upscales, so they are one option, not two.
- `svg_helper._prepare_raster` has NO resample parameter today (`def _prepare_raster(path: str, *, work_dir: str) -> str (scripts/svg_helper.py:1057) — NO resample kwarg`).

## Unresolved

- OURS vs upstream Q8 needs more *images*, not more repeats: the image-level bootstrap CI crosses zero at 6 images while repeat noise is already averaged out. **(Update, v2 gate: 14 images × 3 fresh-session repeats now in [`QUALITY_GATE_UNLIMITED_SVG.md`](QUALITY_GATE_UNLIMITED_SVG.md) - the paired mean delta holds at +0.058 (11/14 image wins) but p = 0.058, still on the boundary: direction consistent, significance still not resolved; more corpus images remain the ask.)**
- `wordmark` scores ~0.31 iou and 0.7612 aspect_err for **every** arm - a corpus or metric artefact, or a shared model failure. Unexplained. **(Explained by the v2 gate: every arm traces `wordmark`/`wordmark_small` as a `<text>` element; `content_bbox` has no geometry to box and falls back to the square canvas, so the metric reports |1−4.188|/4.188 = 0.7612 (and |1−10.043|/10.043 = 0.9004) identically for all arms. The low iou is real - rendered text keeps its natural ~1 aspect while the corpus ink is stretched 4.2:1 / 10:1.)**
- intermediate view sizes (1280/1536/1792) measured much worse than both 1024 and 2048 (mean iou ~0.30, wordmark exactly 0.0): only the two trained recipes work, so 'a slightly smaller view' is not an escape route for the mask memory.
