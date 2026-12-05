---
name: modchip-model
description: "Add a new model to llama-modchip, as a selectable chat preset, as an unadvertised helper capability, or as both when upstream already ships a preset for the model. Use when wiring a HuggingFace checkpoint or GGUF into ./modchip, install.sh and the release gates; when deciding whether the work is already upstream, measured on the flags upstream ships; when a model needs its own llama.cpp patch and its conversion proven against an existing reference GGUF; or when a bake-off has to decide which artefact, template or parameter set ships — and whether its verdict has the power to mean it."
framework: "llama-modchip"
trigger: add model, new model, helper model, bake-off, modchip preset
---

Adding a model to `llama-modchip` is a **sequencing** task before it is a coding task.
The repo is a published release with hard invariants — pinned binary hashes, a
byte-honest patch sha, numbers that must agree between JSON, README and paper — so the
work is a ladder of **gates**: a check that can make a claim false. A **measurement**
records a number; a gate can stop you. Every phase below closes on a gate you can run,
and the plan document is what lets you run them in order without re-deriving why.

## Pick the branch first

*Will a user select this model in `install.sh`, will the agent call it as a tool, or
**both**?* Decide in phase 0 and write the answer in the plan; the branches disagree about
`release_manifest.json`, the model menu, the systemd units and every numeric doc sync,
and discovering that after phase 8 means unwinding it.

| | **helper** (a capability, not a preset) | **fleet** (a selectable chat preset) |
|---|---|---|
| `release_manifest.json` | never | new `benchmarks[]` / `artifacts` entry, which then **forces** doc numbers |
| `install.sh` | opt-in `--with-<family>`, best-effort | a menu preset: text, prompt, case, RAM tier |
| `resolve_default_model()`, endpoint scans | never | intended slot, own port included |
| upstream patch | own file in `patches/upstream/` | folded into `patches/llama-modchip-vX.Y.patch` (`patch_sha256` changes) |
| docs | prose section, no release-version literal | RAM-matrix row, RELEASE_NOTES, FAQ, ARCHITECTURE §3.N |
| phases 2–5 | artefact story: channels, converter, pipeline, corpus | published shards, then PPL/KLD against reference logits |

**Both** is a state, not a compromise: upstream ships the chat preset for the model your
branch tool-wraps; the helper column governs **your diff**, their menu entry stays
because upstream chose it, and their preset becomes phase 7's baseline arm.

## The ladder

Phases tagged **(both)** apply whichever branch you picked; **(helper)** / **(fleet)**
name the branch, and the other branch's counterpart follows in one clause. Do not start
a phase whose input gate has not closed. Skim [`TRAPS.md`](TRAPS.md) first — most of the
cost of a model addition is assumptions the pinned runtime contradicts.

**0. Plan (both).** Write `ARCHITECTURE_PLAN_<topic>.md` at the repo root: the branch
answer, boundaries (each naming the invariant it protects), data flow, artefact
lifecycle, the ordered step list, a failure-mode table, the open questions, plus the
measured answer to *is this already upstream?*
*Gate:* every step names the command that closes it; every boundary names the invariant
it protects; questions answerable from the pinned source are answered **there**, so the
run later spends no time relitigating them.

**1. Engine (both).** A builder for the pinned upstream commit + build number carrying
your patch, producing **two** binaries: patched and pristine baseline. Free-space check
on the resolved build root before any write (the same check belongs on every later
writer — see TRAPS: *Resources*).
*Gate:* `git apply --check` passes on the pristine checkout; `grep -c '^@@'` equals the
planned hunk count; the pristine binary exists and is built with the flag block the
published build ships (TRAPS: *upstream's shipped answer*), because it is the
bake-off's baseline arm. *Feeds:* everything, and phase 7's "just use theirs" arm.

**2. Artefacts (helper) / shards (fleet).** Fetch what you will compare against, as one
**channel** per source with a distinct job: the channel that *ships* (your conversion),
the channel that is the *baseline arm* (their artefact on the pristine binary),
and the channel that is a *value oracle* (used for numbers only, never executed). A
fleet model has one channel — its published shards, at a pinned rev.
Each channel is fetched by a tool that pins `sha256` **you measured yourself** and writes
only inside an allow-listed destination.
*Gate:* `--verify-only` fails on an appended byte **and** on a size-preserving byte
flip; a symlinked destination is refused (exit `4`); a hash you did not measure is a
claim, so measure it before it becomes an oracle.
*Feeds:* phase 3's parity target, phase 7's baseline weights.

**3. Converter (helper) / preset (fleet).** Local `HF → GGUF` at the pinned runtime.
Fleet: the `install.sh` preset body instead — repo, 40-hex rev, shard list, sizes, shas.
*Gate (a blocking measurement):* **tensor name/shape parity** against the reference
GGUF (0 diffs) and **numeric parity** against the value oracle at the tolerance the
oracle's real storage format allows — if the "BF16" file stores f32, bit-exactness is the
honest criterion, and a deliberate straw man (wrong interpolation) must miss visibly.

**4. Pipeline + manifest (helper) / registry entry (fleet).** One script does
convert→quantise→verify and is the **only writer** of `<family>_manifest.json`;
third-party pins are shelled out from the fetcher, never transcribed. Fleet: the
`release_manifest.json` + `modchip cmd_checksums()` entries that play that role.
*Gate:* re-run into a scratch dir → byte-identical `sha256` per artefact, and the
manifest's `pin_source` flips to the verified value. A reproducibility claim you have
not executed is a guess.

**5. Instrument (helper) / quality harness (fleet).** A deterministic corpus (seed
derived from each sample's name, so the set reproduces without a seed file) and a
scorer split into **Tier-1** — dependency-free, blocking — and **Tier-2** — fidelity,
reported, needing a backend whose name gets recorded. Fleet: the existing
perplexity/KLD harness against reference logits, and its `QUALITY_GATE_*.md`.
*Gate:* two runs → identical corpus hashes; `--renderer none` still yields a verdict;
and **every metric separates a correct artefact from a wrong one** — score a known-bad
sample and require the bad one to lose, because a metric that cannot go wrong cannot
go right. Phase 7 is worthless if the instrument is wrong (TRAPS: *The metric*).

**6. Runtime (both).** Server launcher + client helper: the launch argv built in
**one** place; the memory floor checked twice; heavy dependencies imported lazily;
**provenance** read from the process's own log, not from the config you sent.
*Gate:* a live server's log proves the configuration that actually loaded; every
refusal path returns its contracted code verbatim, with a message naming the command to
run instead; two concurrent callers cannot be served each other's work.

**7a. The gate that decides — build it, and build its guards (both).** A harness with
one **arm** per hypothesis: the shipping artefact, the same weights under the competing
assumption, their artefact on the pristine binary, mixed artefacts.
**Tier-1** metrics block (a broken artefact disqualifies the arm); **Tier-2** metrics
decide the margin. Statistical power is designed **here, before the run**: greedy CPU
decoding is not reproducible per sample, so fix the image and repeat counts now — more
**images** buy power, more repeats buy little. Ship rule = a **paired margin against
the best baseline actually run** (per-image medians, bootstrap over images), never
against a frozen number; "fall back to theirs" and "not resolved" are verdicts that
pass (TRAPS: *Statistics*). The preflight pin check and the profiler's answer for the
new arch land **here**, because their whole job is to certify this measurement.
*Gate:* every arm's verdict is one of the named outcomes with its own exit code (`0`
reserved for "ship ours", so the shell can branch on it); `--repeats 1` marks the run
`not decisive` and cannot ship; the pin/profiler guards fail loudly on a deliberately
bad pin instead of skipping.

**7b. Run it, record it (both).** Run the arms; commit
`benchmarks/results/<model>_<topic>_v1.json` plus the generated report.
*Gate:* the verdict command exits 0; the verdict names its n, its p, and both arms'
**noise quant** (their own repeat spread) next to every delta; every arm's row carries
the sha256 of the prepared raster it sent and the harness asserts the digests match —
arms that differ in weights and flags, never in pixels; each repeat opens a fresh server
session (TRAPS: *Statistics*); the record carries per-arm provenance read from each
arm's own server log, every binary/artefact sha, host roots stripped, and is rewritten
after every sample so a crash costs minutes (`--resume` continues).

**8. Surfaces (both).** CLI subcommand; an agent-facing tool (MCP + published schema);
a chat slash-command where the surface wants one; `install.sh --with-<family>` that
cannot fail a completed chat install; README/FAQ/ARCHITECTURE prose. The per-place list
is in [`INTEGRATION.md`](INTEGRATION.md).
*Gate:* `python3 scripts/preflight_release_check.py --strict --allow-dirty` → 0 errors;
the unit-test count went **up**; the cheap "chat install untouched" proofs still hold
(the menu-prompt count, the release-literal count, `cmp` of `resolve_default_model`
output before/after).

**9. Adversarial review (both).** Read the whole range as someone trying to break it:
concurrency, disk, memory, adopting a wrong-binary server, unbounded growth, metric
integrity.
*Gate:* every finding **reproduced** before it is fixed, and each lands with a test —
or is recorded as declined, with the reason. In the reference run this phase found the
two real blockers, after the run itself had gone green.

**10. Execution record (both).** Append a section to the plan file: what shipped, the
verdict with its numbers, and **every place the plan was wrong**, each with the
measurement that overruled it.
*Gate:* `git add -A && python3 scripts/preflight_release_check.py --strict
--run-cpp-tests` → the CI command, on a clean tree; and each plan-was-wrong entry cites
the file:line or log line that proves it. Skipping this phase is how the next model
pays the same tuition — and where superseded numbers die (this session's record retired
90 t/s, 18868 MiB, 0.7952).

## Contracts that bind every phase

- **The runtime contract.** CI AST-parses every tracked `.py` with CPython **3.11** and
  runs `unittest discover` over `gateway/`, `kv_cache/`, `scripts/` (0 tests found =
  fail). So: no syntax newer than 3.11, stdlib only at import (heavy deps lazily),
  tests guarded by `skipUnless` so a missing dependency skips rather than errors.
- **The exit-code contract.** `0` ok, `1` error/missing, `3` verification mismatch,
  `4` destination refused, `75` policy refusal (RAM floor, identity, provenance).
  A wrapper that maps `75` to `0` turns a guard into decoration.
- **Measured constants.** Every hard-coded number was measured by an agent who could
  have been wrong. Put the measurement in the constant's comment: what was run, what it
  printed, which env var overrides it. When it is superseded, re-measure the gates
  calibrated to it (TRAPS: *find the tensor*).

```python
# 32*(32+1)+1 = 1057 LLM positions for one view: 1024 patches + 32 per-row
# newlines + 1 view separator. Confirmed against server log
# `n_tokens_batch = 1057` and `usage.prompt_tokens = 1061` (BOS + 3 text).
IMAGE_TOKENS = 1057
```

Measure, never inherit from the plan: positions per view; RAM **by phase** (RSS before
load, after load, after the first request); decode t/s and prompt-eval seconds at the
chosen thread count; the flag names and GGUF key names of the pinned build (read its
`arg.cpp` and its loader — do not recall them); and the exact log line a provenance
check will grep (run the server once, grep the output, then write the pattern to match
what exists).

## Pointers

- [`INTEGRATION.md`](INTEGRATION.md) — per-branch touch lists with a proof per row, the
  invariants that must stay green, naming and layout.
- [`TRAPS.md`](TRAPS.md) — assumption → reality → evidence, and the reusable lessons
  (vacuous guard, absence-as-proof, statistical power, lock discipline, payload caps).
