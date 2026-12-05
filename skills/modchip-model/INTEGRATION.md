# Integration checklist

Anchors, not line numbers — these files move. Line numbers are as of the
Unlimited-SVG addition; the anchor text is what to grep.

## Which list applies

The branch question and its consequences are decided in `SKILL.md` ("Pick the branch
first"); the table there is the single source of truth for what a branch may touch, and
in the **both** state the helper list governs your diff — upstream's preset rows are
upstream's. Below are only the places to edit and the proof that each edit worked.

## Helper — touch list

Each row: place → what goes there → the one-line proof.

1. `modchip` help header (`# ./modchip …` comment block) — one line for the new
   subcommand. *Proof:* `./modchip help | tail -3` shows it. The help printer is
   `awk 'NR > 1 && /^#/ … NR > 1 { exit }'`, so it prints until the first non-comment —
   no range to bump (unlike `install.sh`).
2. `modchip` config block (`SVG_MODEL`, `SVG_MMPROJ`, `SVG_PORT`, `SVG_PID_FILE`,
   `SVG_LOCK_FILE`, `MCP_<FAMILY>_CONFIG`) — deliberately **absent** from
   `resolve_default_model()`. *Proof:* `cmp` of captured resolve output before/after.
3. `modchip stop` loop — add the helper pid file, routed to `<family>_helper.py stop`
   rather than a raw `kill`, so a BUSY helper refuses without `--force`.
   *Proof:* with a request in flight, `./modchip stop` leaves the helper running.
4. `modchip` `pkill` patterns — anchor them (`"${ws}/bin/llama-server-<name>( |$)"`).
   The old unanchored `…/bin/llama-server` matched a mid-trace helper and any process
   whose argv merely *named* the path. *Proof:* a decoy `pgrep -f` whose argv contains
   the path must not match; and the anchored pattern must match the live server.
5. `modchip status` — one display line for the helper; keep its port out of the
   endpoint scan list. *Proof:* `grep -n '"\$GATEWAY_PORT"\|"\$SERVER_PORT"' modchip`
   still lists only the chat endpoints, and `modchip status` prints the helper line.
6. `modchip` subcommand — `cmd_<family>()` + `case` entry; the dispatcher already
   `shift`es, so a second `shift` eats the subcommand's own first argument.
   *Proof:* `./modchip <family> status` and a `bash -x` trace showing one shift.
7. `install.sh` — usage header line **and** the `sed -n '2,Np'` range in one commit
   (`./install.sh -h | tail -1` must still print the `# ====` rule), a `--with-<family>`
   parse case, and a best-effort call to the installer whose failure is a warning, never
   a failed chat install. *Proof:* `grep -c 'Select model \[1-' install.sh` == 1 and
   the prompt's bound (`1-10` since upstream added the Unlimited-SVG chat preset as
   entry `10`) is identical before and after the helper's diff — the helper never
   renumbers it.
8. `scripts/llama_modchip.py` — recognise the new arch so the profiler does not choke.
   Keep any refusal out of the inspector (`--audit` dies over the whole fleet if
   `inspect_gguf` exits); if a refusal is genuinely needed it goes in `main()` **as a
   return code**. In the **both** state there is no arch-based refusal at all — upstream
   ships the arch as a chat preset, so the profiler profiles it (that is how the
   `deepseek2-ocr` refusal died when upstream added `--preset unlimited-svg`).
   *Proof:* a test that writes a minimal synthetic GGUF header of the new arch —
   `inspect_gguf` raises nothing, and `main()` does what the merged contract promises
   (profile it, or refuse with the documented code) without a multi-GB artefact.
9. `scripts/preflight_release_check.py` — a `check_<family>_pins()` called from the
   hash/pinned-rev gate: format-check every pin, and cross-check the manifest's local
   file names against the installer's list so the two cannot drift. Third-party byte
   sizes are the useful warning: an upstream re-upload changes them.
10. `scripts/chat.py` (optional) — a slash command whose whole output budget is capped
    and control-sequence-scrubbed; derive paths absolutely, because `modchip chat`
    execs `scripts/chat.py` from the **user's cwd**.
11. `gateway/tools/<tool>.json` — a published OpenAI-style schema. Nothing in the repo
    loads it (the gateway builds tool schemas from the client's own array); its purpose
    is documentation, so keep it element-equal to the MCP `inputSchema` **by test**.
12. `README.md` / `FAQ.md` / `ARCHITECTURE.md` — prose section after the RAM matrix, a
    FAQ entry for the tool-vs-chat split ("why a menu entry AND a `./modchip <family>`
    surface?" — it was "why isn't this menu entry 10" until upstream made it entry 10),
    and the next free
    `### 3.<N>. Optimization <N>` heading. Give the new prose no release-version literal:
    the parity gate checks that README, RELEASE_NOTES, ARCHITECTURE, `install.sh` and
    `modchip` *mention* the current tag, so a version written into helper prose is a
    second claim that the next release bump has to find and rewrite.

Never touched by a **helper**, by design: `release_manifest.json`,
`patches/llama-modchip-v<X.Y>.patch`, `RELEASE_NOTES.md`, `systemd/*`, `windows/*`,
`apple-silicon/*`, `fedora/*`, `.github/ISSUE_TEMPLATE/*`. *Proof:*
`git log --diff-filter=M --name-only <range> | grep -E 'release_manifest|v3\.2\.patch'`
→ empty, and `grep -c 'v<X\.Y\.Z>' install.sh` unchanged.

## Fleet chat model — touch list

Everything in `install.sh` is duplicated in three places on purpose and each duplicate
is a lie waiting to happen; check them together:

1. usage header preset list **and** the `sed -n '2,Np'` range in `-h`.
2. RAM → `DEFAULT_PRESET` / `DEFAULT_MENU_CHOICE` tiers.
3. menu text block, the `Select model [1-10` prompt, the `case` arm, and the
   "1 to 10" error string — the prompt bound is a literal, so N presets means editing it.
4. the preset `case` body: `MODEL_FAMILY/LABEL/REPO/REV/SUBDIR/SHARDS/SIZES/SHA256S`.
   `MODEL_REV` is a 40-hex pin — a branch name fails the pinned-rev gate.
5. the **stale** `"Valid v3.2.5 presets:"` error list in the unknown-preset branch — a
   second copy of the menu, carrying the version in its text; update it or the message
   lies. *Proof:* `./install.sh --preset nope` prints your new preset as valid.
6. mmproj handling if the model is multimodal — the append is hard-coded to one family
   and one file name today. *Proof:* install the preset into a scratch `WORKSPACE_DIR`
   and check the mmproj lands beside the shards.
7. the generated `start_server.sh` **arch branch** (cache types, ctx/ubatch guards,
   `--jinja`, sampling, mmproj candidates). *Proof:* `./start_server.sh` prints
   `Arch: <arch>`.
8. `modchip`: `X_MODEL` paths + `X_*_SHA256` constants, `resolve_default_model()` slot,
   `cmd_checksums()` (a manifest artefact whose sha is missing from that function fails
   the hash gate), `cmd_claude`'s family chain — **note the fall-through**: any
   non-empty unmatched served name becomes Claude's `--model` verbatim, so a new family
   without a branch silently gets the wrong agent identity.
9. `scripts/llama_modchip.py`: arch + KV math in `inspect_gguf`, the
   hard-coded-norm-weights arch set, the certified profile thresholds, `build_launch_command`.
10. `scripts/check_cpu_readiness.py` preset recommendation strings.
11. platform launchers: `fedora/*.sh`, `apple-silicon/run-server.sh`,
    `windows/modchip_win.ps1` (model table, alias, vocabulary isolation).
    Separately, the version-parity gate reads a fixed list of **build** scripts —
    `scripts/build_zen5_llama.sh`, `fedora/nemotron.sh`,
    `apple-silicon/build-dsv4-engine.sh`, `windows/build_patched_engine.ps1` — and
    requires each to contain the pinned commit's first 9 hex chars **and** the build
    number, as `-DLLAMA_BUILD_NUMBER=<N>` or as `LLAMA_BUILD_NUM="<N>"` paired with
    `-DLLAMA_BUILD_NUMBER="${LLAMA_BUILD_NUM}"`. Editing a launch script that is not on
    that list satisfies nothing.
12. `systemd/<model>.service` + the gateway unit's `After=`/`Wants=` lines.
13. `release_manifest.json`: an `artifacts` entry and/or a `benchmarks[]` entry with
    `docs[]` + `key_metrics` — this is the entry point of the numeric-sync gate: every
    rounded metric must then appear in every listed doc within ±0.015.
14. docs: `benchmarks/QUALITY_GATE_<TOPIC>.md`, `docs/<MODEL>_OPTIMIZATIONS.md`,
    README matrix row + checksums block, RELEASE_NOTES section, FAQ, ARCHITECTURE
    `### 3.<N>`, and both issue-template dropdown option lists.

<a id="invariants"></a>
## Invariants that must stay green

```bash
python3 scripts/preflight_release_check.py --strict --allow-dirty   # local work
python3 scripts/preflight_release_check.py --strict                 # after `git add -A` (clean-tree gate)
python3 scripts/preflight_release_check.py --strict --run-cpp-tests # what CI runs (CPython 3.11)
python3 -m unittest discover -s scripts -p 'test_*.py'              # tests are discovered in gateway/, kv_cache/, scripts/
bash -n install.sh modchip scripts/*.sh                             # every tracked shell script is syntax-checked by the gate
```

CI's own command is the `--run-cpp-tests` line; the clean-tree gate means the final run
is after `git add -A`. The language-level consequences of that CI job are in `SKILL.md`
(*Contracts that bind every phase*).

The OPSEC gate's home-directory pattern is, verbatim:

```python
r"/(?:home|Users)/(?!user\b|youruser\b|ubuntu\b|runner\b|llama\b|dev\b|alice\b|bob\b)[a-zA-Z0-9._-]+/"
```

It is unanchored, so `/media/<disk>/home/<name>/` matches just as `/home/<name>/` does,
and a *document* that merely names such a path fails CI: the allow-list covers only the
placeholders above. A plan, log excerpt or example config committed to the repo has its
host roots stripped.

## Naming and layout

- `scripts/` is flat: `build_<target>.sh`, `convert_<model>.py`,
  `install_<family>_helper.sh`, `start_<family>_server.sh`, `bench_<model>.py`,
  `<family>_toolkit.py` / `_helper.py` / `_fidelity.py` / `_corpus.py` /
  `_manifest.json`, `test_<module>.py`.
- `docs/<MODEL>_OPTIMIZATIONS.md`, one per family; plans at repo root as
  `ARCHITECTURE_PLAN_<topic>.md`.
- `benchmarks/QUALITY_GATE_<TOPIC>.md` (generated) +
  `benchmarks/results/<model>_<topic>_v<N>.json`. The release procedure tells a releaser
  to check every `results/*_v*.json`, but the *gate* only walks the JSONs listed in
  `release_manifest.json` → `benchmarks[]` — and a helper's gate JSON is deliberately
  not listed there, so its `model_label`/`model_path` hygiene is your discipline, not CI's.
- `patches/upstream/<model>-<area>-v<N>.patch` for additive patches; superseded ones go
  to `patches/archive/`.
- Runtime state under `${WORKSPACE_DIR}` (`run/`, `logs/`, `bin/`, `models/`, plus one
  directory per artefact type) and never in the repo. Its default chain is
  env → `.modchip_workspace` → `${REPO_ROOT}/workspace`; multi-GB `BUILD_ROOT`/`DIST`
  may live elsewhere. Writers free-space-gate the resolved destination (TRAPS,
  *Resources*).
