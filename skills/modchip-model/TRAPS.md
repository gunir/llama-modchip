# Traps

Each entry: the assumption you will arrive with → what the pinned runtime or the
measurement said → where that is proved in this repo. Numbers are from the reference
addition (Unlimited-SVG, `46eb1742d`, 8C/60 GiB host) — **the shape is the lesson, the
value is not**. Re-measure the value for your model.

## The pinned runtime contradicts the plan

- **Flag names.** "Add `--mlock`" fails: that flag does not exist at that build
  (`-lm mlock` is the real one), and two of the plan's argv came from a newer release.
  Evidence: `scripts/start_svg_server.sh` header comment records what was replaced and
  why; `scripts/bench_unlimited_svg.py` maps a requested drafter name to the two the
  parser accepts, because the *plan's* name made the server refuse to start.
- **GGUF key names.** Keys the plan invented (`general.source_repo`,
  `tokenizer.ggml.added_tokens`, `*.add_token_sep`) are silently dropped, not rejected —
  you get a file that loads and lies about its provenance. Use the real spellings
  (`general.source.huggingface.repository`, `tokenizer.ggml.add_sep_token`, …) and check
  by dumping the written file, not the code that wrote it. Also expect convention
  surprises (`clip.vision.feed_forward_length = heads*4`).
- **Token count per image.** Counting patches is wrong: the grid contributes per-row
  newlines and a view separator, so a "1024-token" view costs **1057** LLM positions —
  and one extra tile adds ~110 more. Compute it from the merger's structure, then
  confirm with the server log (`n_tokens_batch`) and `usage.prompt_tokens`. The clamp
  you derive from it decides whether the plan's context budget fits at all.
- **Log-based provenance needs the right verbosity.** mtmd's `load_hparams` block is
  `LOG_INF`, filtered below `-lv 4`; the two facts you wanted to grep are on **separate**
  lines; and the tiling line is printed **only when `max_tiles > 0`**. The plan's
  instruction was "adjust the pattern to the real log line, not the check", and that is
  what saved it. Evidence: `scripts/start_svg_server.sh:61-64`, `scripts/svg_helper.py`
  two-regex parse, `mtmd-model.cpp`'s conditional `preproc_tiles`.
- **Vendor prompt templates invert your assumption.** The plan's "sft" arm was the
  *plain/passthrough* form — the vendor's own call site passes `sft_format='plain'`.
  Read the model file's formatting function, and make the template an **arm** rather
  than a belief; the measurement settled it (0.795 vs 0.587).
- **`llama-server` picks a random media marker per process** unless
  `LLAMA_MEDIA_MARKER` is set. Pin it, and read the effective value back from `/props`
  instead of assuming it.
- **Vacuous guard.** A check that returns early when its checkout, model or artefact is
  absent passes on every machine that lacks the thing it protects. Two planned acceptance
  checks were deleted for this reason and replaced by `cmp` on captured output — a check
  that compares bytes cannot skip.

## The metric betrays you

- **A parser bug nearly lost a real gate.** `content_bbox` was wrong **three** times.
  (1) The vendor opens every document with a full-canvas background path (so the
  "content" box equalled the canvas and every arm scored **identical to 15 digits**).
  (2) Arcs were boxed by their endpoints (so a circle drawn as two 180° arcs measured
  20 px wide). Both made a correct answer look wrong. (3) The *fix* to (1) opened (2)'s
  sibling: after backdrops are dropped, a trace whose only content is `<text>` (or
  `<image>`) has nothing left, and the "keep the backdrop rather than return None"
  rule quietly re-included the canvas as the content box — so gate v2 scored
  `wordmark` 0.7612 and `wordmark_small` 0.9004 **in every arm to 15 digits again**,
  because `|1.0 − image aspect| / image aspect` does not contain the trace. The rule
  that generalises: a box you *fall back to* is not a box you *measured* — carry the
  provenance (`content_bbox_info().source`, `fallback-canvas`) and make the scorer
  return **None** (not the naive number) for a fallback; keep the naive number in a
  separate, clearly-named field (`aspect_err_unverified`) for records. Re-scored gate
  v2 with the fix (`--rescore`, no regeneration): the 19 fallback rows left the aspect
  pairing (guard 14 → 12 images), the iou pairing and the `FALLBACK_REF` verdict did
  **not** move — the instrument was wrong but this time it was not load-bearing, and
  you only get to say that because you re-ran the gate after fixing it. When a metric
  contradicts your eyes, **fix the instrument and re-run the gate**; do not explain
  the number away — and re-check that the published record still matches after the
  fix. Evidence: `scripts/svg_toolkit.py` (`content_bbox_info`, `BBOX_SOURCE_*`),
  `scripts/svg_fidelity.py` (`aspect_err_unverified`),
  `benchmarks/results/unlimited_svg_preproc_gate_v2_metricfix.json`.
- **Coverage metrics punish thin features.** IoU of ink overlap scored a legible,
  correct word conversion at ~0.3 because a 1-px stroke offset on an 8-px glyph loses
  most of its area. Report per-sample numbers so a reader can see where the metric is
  harsh, and decide on the corpus mean, not the sample.
- **Greedy CPU decoding is not bit-reproducible.** On one 8-thread CPU run, per-sample
  `iou_ink` moved ±0.08 at `temperature 0` (threaded logit jitter). Hence: mean over the
  corpus, margin against a live baseline arm, and never a ship rule that compares against
  a frozen number. Measure the jitter for your model before you set the margin.
- **Throughput projections are optimistic.** The plan's ~90–110 t/s measured ~55 t/s,
  and prompt evaluation on the big view was ~20–24 s per image — which changes the worst
  case from "annoying" to "a 20-minute stall", and therefore the timeout, the
  deadline-in-the-harness, and the default `max_tokens`.

## Resources

- **RAM arrives in two places.** Model+KV is charged at launch; the vision projector's
  compute buffer is charged at the **first request** (on this host, RSS 4.8 → 23.4 GiB on
  the first image). One gate at launch is not enough, and the re-check must skip itself
  only when the process's RSS proves the buffer is already allocated — comparing against
  the *measured* size, not the overridable floor, or a raised floor turns a warm server
  into a false "not allocated yet".
- **`-lm mlock` does not mean mlocked.** With `ulimit -l` in the MiB the kernel refuses
  it and logs; the load *mode* is still what your arithmetic assumed. Verify the limit
  rather than trusting the flag.
- **Free-space gating belongs on the destination, at the moment of writing.** The
  builders had it; the fetcher didn't — so "install 4 GB of weights" could run on a 24 GB
  volume with 5.7 GB free. The two decisions worth remembering: gate on *bytes still to
  be written* (a fully cached run needs nothing), and `rm -f` the fragment on a failed
  copy **or** a failed post-copy verify — otherwise an ENOSPC half-file trips the next
  run's "refusing to overwrite, use --force".
- **Log files that are append-only and verbose need rotation you own.** "Absence of a
  line proves the setting" is unsound across sessions: one historical tiled start made
  every later *correct* start look broken, and the helper then killed its own fresh
  server. Window the parse to the current load and rotate at launch.
- **Temp files named by their source basename collide.** Two agents tracing different
  `logo.png` were served each other's prepared raster. Key the name on content identity
  (`sha256(abspath|size|mtime_ns)[:8]`) and create it **inside** the lock. Unlink what
  you generate: a 2048-px PNG is ~11 MB and nothing reclaimed them.
- **`flock` ownership is per open file descriptor.** A nested acquisition of the *same*
  lock file deadlocks a process against itself, so the launch sequence needed its own
  lock file. And take the lock before you inspect, not after: stop-test-then-kill raced
  a request between the check and the signal. Two overlapping starts used to leave an
  orphaned ~23 GiB server whose pid file had been overwritten by the loser.
- **Never overwrite a pid file whose pid is alive.** Adopt the running server instead —
  but only after checking its **provenance**; a server carrying your alias but not your
  patch would otherwise run the whole session at the wrong resolution. If the log
  belongs to another workspace and is unreadable, adopt *and warn loudly*.

## Third-party artefacts

- **Pin your own first observation.** A community GGUF named `…-BF16.gguf` stored the two
  tables that mattered as **f32**, so the planned `tol=2**-11` was the wrong yardstick
  (bit-exactness was right), and its sha256 was not published anywhere — the manifest's
  pin is this repo's own measurement. Expect upstream re-uploads: byte-size drift is
  what the preflight warning watches for.
- **Fetch the reference before you write the converter.** Name/shape parity against an
  existing GGUF is the cheapest possible bug detector for a conversion, and the
  pristine-baseline artefacts are the honest arm for "just use theirs".

## Process

- **Order by dependency, not by the plan's list.** In the reference run the pure-python
  instrument went second, the corpus+scorer before the runtime, and the two *guards*
  landed between the harness and the run whose output they certify.
- **One commit per phase, with the number in the message.** `type(scope): what and why`
  + the measured values + the verification command + the test-count delta, so a
  regression in coverage is visible from `git log` alone. Deviations from the plan are
  named in the message.
- **Agent-facing payloads are capped and scrubbed.** A tool result the size of an SVG is
  a context accident: return a small structural digest, never the body; strip control
  sequences; re-assert the byte cap **after** each degradation step (a shrink that does
  not shrink is not a fallback). The on-disk artefact stays byte-faithful.
- **Refusals are exit codes, and the CLI passes them through verbatim** — `0` ok, `1`
  error/missing, `3` verification mismatch, `4` destination refused, `75` policy
  refusal. A wrapper that turns 75 into 0 turns a guard into decoration; a wrapper that
  turns 3 into 1 sends the next agent to re-download over a corrupt file.
