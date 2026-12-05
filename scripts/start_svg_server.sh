#!/usr/bin/env bash
# ==============================================================================
# start_svg_server.sh — the ONE place Unlimited-SVG helper server flags exist
#                       (plan §4.1 N10; acceptance: grep -rl -- '--no-mmproj-offload'
#                       over scripts/ modchip install.sh returns exactly this file)
# ==============================================================================
# exec's the patched engine on the local-channel weights. It is exec'd (not
# backgrounded) so the pid that started it IS the server pid: scripts/svg_helper.py
# owns redirection (logs/svg_server.log), the pid file (run/svg_server.pid) and
# the lifetime (stop/reaper). `modchip start`/`stop` can therefore never launch
# a differently-configured helper than the bake-off measured.
#
# Usage:
#   scripts/start_svg_server.sh [--help] [--print-args] [--dry-run]
#
#   --print-args   print the exact argv list (one token per line) and exit 0.
#                  NO sha verification, NO existence checks — this is what
#                  tests and scripts/bench_unlimited_svg.py capture.
#   --dry-run      run every check (including the manifest sha verification),
#                  then print the argv list and exit 0 without exec'ing.
#   --help, -h     this text
#
# Environment (no path is hard-coded here; WORKSPACE_DIR resolution matches
# modchip:20-25 — env, then ${REPO_ROOT}/.modchip_workspace, then repo workspace):
#   WORKSPACE_DIR            modchip workspace root   (default: see modchip)
#   SVG_MODEL                default ${WORKSPACE_DIR}/models/svg/Unlimited-SVG-Q8_0.gguf
#   SVG_MMPROJ               default ${WORKSPACE_DIR}/models/svg/mmproj-Unlimited-SVG-2048-F16.gguf
#   SVG_BIN                  default ${WORKSPACE_DIR}/bin/llama-server-modchip-svg
#   SVG_PORT                 listening port           (default: 8790)
#   SVG_CTX                  --ctx-size               (default: 32768)
#   SVG_THREADS              --threads/--threads-batch(default: 4)
#   SVG_SPEC_TYPE        --spec-type value          (default: none)
#   SVG_FLASH_ATTN           --flash-attn value: auto|on|off (default: auto)
#                            Measurement knob for the vision-attention mask.  On
#                            the CPU build "auto" ALREADY resolves to enabled
#                            (mtmd-subcontext.cpp:179-189 tries ENABLED and keeps
#                            it if the backend has the op), so auto and on draw the
#                            same graph; and "off" cannot even start with our argv,
#                            because --cache-type-v q8_0 requires flash-attn.  The
#                            12 GiB saving therefore does NOT come from this flag:
#                            it comes from patches/upstream/unlimited-svg-mtmd-v2.patch
#                            emitting the rel-pos mask as f16 before the per-head
#                            repeat.  Default unset == today's argv byte-for-byte.
#   SVG_JINJA                =1 appends --jinja so the GGUF's own chat_template is
#                            rendered by the jinja engine (bake-off V_U/V_UM arms
#                            measure upstream GGUFs that ship a REAL chat template;
#                            the built-in mini-parser cannot render it).
#                            Default unset == today's argv list byte-for-byte.
#                              Plan §4.1 N13 / §6.2 decision 15 want the
#                              drafter measured WITHOUT duplicating this flag
#                              list: scripts/bench_unlimited_svg.py --drafter
#                              re-runs this one script once per setting through
#                              this env var. Default `none` keeps today's
#                              behaviour byte-for-byte.
#   MODCHIP_SVG_CORES        taskset CPU list (e.g. "12,13,14,15"); when unset
#                            it is derived from scripts/_cpu_topology.py: the
#                            *other* L3 domain when the PC has more than one,
#                            else the top 4 logical CPUs.
#   MODCHIP_SVG_MEDIA_MARKER value exported as LLAMA_MEDIA_MARKER for the server
#                            (default: <__media__> — see the note below).
#   MODCHIP_SVG_SKIP_VERIFY  =1 skips the manifest sha gate (bake-off arms that
#                            intentionally point SVG_MODEL at another channel;
#                            svg_helper/bench verify their own channel instead).
#
# Media marker (measured correction, step 4 / notes "CORRECTIONS" item 3):
#   llama-server picks a RANDOM media marker per process unless LLAMA_MEDIA_MARKER
#   is set (tools/server/server-common.cpp:196-204, exposed at GET /props). The
#   /completion multimodal prompt shape must embed that exact string, so this
#   script pins it to a value svg_helper.py and the bench agree on. The default
#   <__media__> is the string the step-4 end-to-end proof ran with; it cannot
#   occur in model-generated SVG text. It is matched as a *raw string* by
#   process_mtmd_prompt() BEFORE tokenization (server-common.cpp:1195-1229), so
#   "single special token in the deepseek-v3 vocab" is neither required nor
#   possible — what matters (and what the tests assert) is that the marker
#   survives verbatim into the prompt and the image is consumed (1057 tokens).
#
# Log verbosity (measured correction, notes item 2):
#   -lv 4 is REQUIRED for the §6.5 provenance line ("load_hparams: image_size:
#   2048") to be emitted at all: mtmd's LOG_INF block is filtered at the default
#   verbosity (common/log.cpp:548-556). svg_server_status() greps for it.
#
# Deviations from the plan's literal flag list (each forced by the real binary
# at the pinned sha 017c3a785 / b12981 (found at b12604 and re-checked here;
# `--help` output is the evidence):
#   --mlock        does not exist; the equivalent is -lm mlock
#                  (common/arg.cpp:2669-2686 — LLAMA_LOAD_MODE_MLOCK).
#   --n-prompts    does not exist; --parallel 1 is the slot-count flag (-np).
#   --batch-id     does not exist in common/arg.cpp nor in --help; dropped.
#   Added (measured necessities): -lv 4.
#
# Exit codes:
#   0   --print-args / --dry-run (argv printed)
#   1   usage error / missing binary or weights / verifier missing
#   3   manifest sha verification failed (mixed or corrupt channel) — refuse
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# same resolution order as modchip:20-25 (env → .modchip_workspace → repo workspace)
if [[ -z "${WORKSPACE_DIR:-}" && -f "${REPO_ROOT}/.modchip_workspace" ]]; then
    _saved_ws="$(head -n 1 "${REPO_ROOT}/.modchip_workspace" 2>/dev/null | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true)"
    [[ -n "$_saved_ws" ]] && WORKSPACE_DIR="$_saved_ws"
fi
WORKSPACE_DIR="${WORKSPACE_DIR:-${REPO_ROOT}/workspace}"

SVG_PORT_DEFAULT="8790"
SVG_CTX_DEFAULT="32768"
SVG_THREADS_DEFAULT="4"
SVG_ALIAS="Unlimited-SVG-Q8_0-2048"          # assert_server_identity() matches this
MEDIA_MARKER_DEFAULT="<__media__>"

SVG_BIN_DEFAULT="${WORKSPACE_DIR}/bin/llama-server-modchip-svg"
SVG_MODEL_DEFAULT="${WORKSPACE_DIR}/models/svg/Unlimited-SVG-Q8_0.gguf"
SVG_MMPROJ_DEFAULT="${WORKSPACE_DIR}/models/svg/mmproj-Unlimited-SVG-2048-F16.gguf"

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; }
err() { printf '%s\n' "$*" >&2; }

PRINT_ARGS=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --print-args) PRINT_ARGS=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) err "[!] ERROR: unknown argument: $1 (see --help)"; exit 1 ;;
    esac
done

# ------------------------------------------------------ core pinning (N10) --
# Derived with scripts/_cpu_topology.py — do NOT re-implement topology logic
# here. Rules: when the PC exposes more than one L3 domain, take the *other*
# one (chat servers conventionally pin to the lowest-numbered domain) and use
# its first 4 logical CPUs; otherwise take the top 4 logical CPUs online.
_svg_default_cores() {
    SVG_TOPO_REPO="$REPO_ROOT" python3 - <<'PYEOF'
import os, sys
sys.path.insert(0, os.path.join(os.environ["SVG_TOPO_REPO"], "scripts"))
from _cpu_topology import discover_l3_domains, parse_cpu_list, format_cpu_list

domains = discover_l3_domains()
if len(domains) >= 2:
    ordered = sorted(domains.keys(), key=lambda s: min(parse_cpu_list(s)))
    cpus = sorted(parse_cpu_list(ordered[-1]))          # the other (non-chat) L3 domain
    print(format_cpu_list(cpus[:4]))
    sys.exit(0)
try:
    with open("/sys/devices/system/cpu/online", "r", encoding="utf-8") as f:
        cpus = sorted(parse_cpu_list(f.read().strip()))
except OSError:
    cpus = list(range(os.cpu_count() or 4))
print(format_cpu_list(cpus[-4:]))                       # top 4 logical CPUs
PYEOF
}

CORES="${MODCHIP_SVG_CORES:-}"
if [[ -z "$CORES" ]]; then
    CORES="$(_svg_default_cores 2>/dev/null || true)"
fi

BIN="${SVG_BIN:-$SVG_BIN_DEFAULT}"
MODEL="${SVG_MODEL:-$SVG_MODEL_DEFAULT}"
MMPROJ="${SVG_MMPROJ:-$SVG_MMPROJ_DEFAULT}"
PORT="${SVG_PORT:-$SVG_PORT_DEFAULT}"
CTX="${SVG_CTX:-$SVG_CTX_DEFAULT}"
THREADS="${SVG_THREADS:-$SVG_THREADS_DEFAULT}"

# ------------------------------------------------------------------- argv ----
ARGV=()
if [[ -n "$CORES" ]] && command -v taskset >/dev/null 2>&1; then
    ARGV+=(taskset -c "$CORES")
fi
ARGV+=(
    "$BIN"
    --model "$MODEL"
    --mmproj "$MMPROJ"
    --no-mmproj-offload
    --host 127.0.0.1
    --port "$PORT"
    --alias "$SVG_ALIAS"
    --ctx-size "$CTX"
    --parallel 1
    --threads "$THREADS"
    --threads-batch "$THREADS"
    --ubatch-size 512
    # N10 again (SVG_SPEC_TYPE pattern): default "auto" is the literal flag
    # this script has always passed.  MEASURED on the pinned engine
    # (017c3a785/b12981), two facts nobody should "optimise" away:
    #   1. on the CPU backend "auto" already RESOLVES TO ENABLED
    #      (tools/mtmd/mtmd-subcontext.cpp:179-189 tries ENABLED in warmup()
    #      and keeps it when the backend has the op), so auto and on draw the
    #      same graph -- the f16-mask saving does not come from this flag;
    #   2. --cache-type-v q8_0 (three lines down) MAKES flash-attn mandatory:
    #      llama_init_from_model logs "enabling flash_attn since it is required
    #      for quantized V cache", and passing --flash-attn off with -ctv q8_0
    #      REFUSES to start (verified: "failed to create context with model",
    #      exit 1).  "off" is therefore not a legal value for us, and the f32
    #      decomposed-mask path the earlier comment claimed for AUTO does not
    #      exist in this argv.
    --flash-attn "${SVG_FLASH_ATTN:-auto}"
    --cache-type-k q8_0
    --cache-type-v q8_0
    --samplers top_k,top_p,min_p,temperature
    --temp 0
    --top-k 0
    --top-p 1
    --min-p 0
    --repeat-penalty 1
    --poll 0
    --poll-batch 0
    --no-webui
    --offline
    -lm mlock
    # N13: the drafter is measured via SVG_SPEC_TYPE (default none == the
    # literal list this script has always used); the bench --drafter probe
    # re-runs THIS list per setting instead of writing a second flag list,
    # which N10 forbids. Value is passed through verbatim — the server
    # binary validates it (e.g. ngram-map-k, ngram-simple; NOT "ngram-map",
    # which does not exist at the pinned sha).
    --spec-type "${SVG_SPEC_TYPE:-none}"
    -lv 4
)

# Same SVG_SPEC_TYPE pattern (N10: ONE flag list, env-selected): the bake-off's
# jinja arms (V_U/V_UM, upstream's shipped GGUFs) render the GGUF's baked
# tokenizer.chat_template via --jinja.  Default OFF keeps the shipping argv list
# byte-for-byte identical for every existing arm.
if [[ "${SVG_JINJA:-0}" == "1" ]]; then
    ARGV+=(--jinja)
fi

print_argv() { local a; for a in "${ARGV[@]}"; do printf '%s\n' "$a"; done; }

if [[ "$PRINT_ARGS" -eq 1 ]]; then
    print_argv
    exit 0
fi

# ------------------------------------------------- existence + sha gate -----
[[ -x "$BIN" ]] || { err "[!] ERROR: engine binary missing: $BIN (run scripts/build_svg_engine.sh)"; exit 1; }
[[ -f "$MODEL" ]]   || { err "[!] ERROR: model missing: $MODEL (run ./modchip svg install)"; exit 1; }
[[ -f "$MMPROJ" ]]  || { err "[!] ERROR: mmproj missing: $MMPROJ (run ./modchip svg install)"; exit 1; }

# sha-verify the two GGUFs against scripts/svg_helper_manifest.json FIRST, so a
# `modchip stop`/`start` cycle can never bring up a mixed channel (plan §8 row
# "Mixed channels in models/svg/"). Skippable only when the caller points at a
# non-default (bake-off) channel and verifies it itself.
verify_channel() {
    if [[ "${MODCHIP_SVG_SKIP_VERIFY:-0}" == "1" ]]; then
        err "[i] MODCHIP_SVG_SKIP_VERIFY=1 — manifest sha gate skipped"
        return 0
    fi
    if [[ "$MODEL" != "$SVG_MODEL_DEFAULT" || "$MMPROJ" != "$SVG_MMPROJ_DEFAULT" ]]; then
        err "[i] non-default weights (bake-off channel?) — local-channel sha gate skipped"
        return 0
    fi
    local installer="${REPO_ROOT}/scripts/install_svg_helper.sh"
    [[ -x "$installer" || -f "$installer" ]] || { err "[!] ERROR: verifier missing: $installer"; exit 1; }
    if ! WORKSPACE_DIR="$WORKSPACE_DIR" bash "$installer" --channel local --verify-only; then
        err "[!] ERROR: local-channel sha verification failed — refusing to start (exit 3)"
        exit 3
    fi
}
verify_channel

if [[ "$DRY_RUN" -eq 1 ]]; then
    print_argv
    exit 0
fi

# Pin the media marker for the exec'd process (svg_helper agrees via the same
# env var; the server also exposes the effective value at GET /props).
export LLAMA_MEDIA_MARKER="${MODCHIP_SVG_MEDIA_MARKER:-$MEDIA_MARKER_DEFAULT}"

# exec: the pid that started this script becomes the server pid; stdout/stderr
# redirection and pid-file ownership stay with the caller (svg_helper.py).
exec "${ARGV[@]}"
