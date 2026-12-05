#!/usr/bin/env bash
# ==============================================================================
# build_unlimited_svg_gguf.sh — Unlimited-SVG HF->GGUF build pipeline (N4)
# ==============================================================================
# The single orchestrator between the pinned HF checkpoint and the shipping
# artefacts, and the SINGLE WRITER of scripts/svg_helper_manifest.json (N5).
# Every step is verify-then-skip: re-running this script never redoes work a
# hash check proves already correct, and every skip is printed with its reason.
#
#   ${DIST}/Unlimited-SVG-Q8_0.gguf            the shipping text model
#   ${DIST}/mmproj-Unlimited-SVG-2048-F16.gguf the shipping 2048-px mmproj
#   ${DIST}/Unlimited-SVG-f32.gguf             intermediate (10.9 GiB); it is
#                                              never a shipping file, stays out
#                                              of models/svg, and its size is
#                                              printed so small-disk users see
#                                              what it costs
#   scripts/svg_helper_manifest.json           pins, written ONLY here
#
# Flow (plan §4.1 N4): venv_bootstrap -> download_ckpt -> convert
# (scripts/convert_unlimited_svg.py, --components split so only a missing half
# is rebuilt) -> quantize (bin/llama-quantize-modchip-svg) -> ensure_channels
# (ref/oracle via install_svg_helper.sh --channel <c> --dist-only) ->
# verify_reproducible (full re-convert + re-quantise into ${DIST}/recheck/)
# -> emit_manifest.
#
# Manifest truth rule: `converter.repo_rev` is `git rev-parse HEAD` of THIS
# repo at write time — the engine/converter rev at build time (an uncommitted
# working tree is NOT stamped; commit your converter change, then rebuild the
# manifest).  `converter.pin_source` records how much to trust that stamp:
# "verified_reproducible" when --verify-reproducible re-produced both
# artefacts byte-identically, "first_run" otherwise (and a NOT REPRODUCIBLE
# verdict additionally records top-level `toolchain_versions`).
#
# Usage:
#   ./scripts/build_unlimited_svg_gguf.sh [--env-check] [--from <dir>]
#       [--skip-download] [--quant q8_0] [--verify-reproducible]
#       [--emit-manifest]
#
#   --env-check            one OK|MISSING→FIX|FAIL line per dependency; exit
#                          0 unless a line is FAIL
#   --from <dir>           adopt existing intermediate GGUFs from <dir>
#                          before converting anything (default search after
#                          the ${DIST} root: ${DIST}/build-n3)
#   --skip-download        never hit the network for the checkpoint; fail if a
#                          required checkpoint file is missing or does not
#                          verify
#   --quant <type>         quantisation for the text model (default q8_0; the
#                          artefact names below are pinned for q8_0)
#   --verify-reproducible  re-run convert+quantize into ${DIST}/recheck/ and
#                          require identical sha256 for both shipping
#                          artefacts; prints "REPRODUCIBLE ok" or
#                          "NOT REPRODUCIBLE ..." — the latter still exits 0
#                          and is recorded in the manifest (the writer is the
#                          tool, never a human)
#   --emit-manifest        rewrite scripts/svg_helper_manifest.json from the
#                          artefacts on disk and exit (no download/convert)
#
# Environment — no path is hard-coded in this file:
#   MODCHIP_SVG_DIST   dist volume for checkpoint + artefacts
#                      default ${NVME:-$HOME}/modchip-svg-dist  (F2b: NOT the
#                      small repo volume)
#   NVME               roomy volume mount                 default $HOME
#   MODCHIP_BUILD_DIR  build root holding the venv        default ${NVME:-$HOME}/modchip-build
#   VENV               convert venv (numpy + torch)       default ${BUILD_ROOT}/venv-convert
#   WORKSPACE_DIR      modchip workspace holding bin/llama-quantize-modchip-svg
#                      default: modchip's own — env, then .modchip_workspace,
#                      then ${REPO_ROOT}/workspace (MINOR 6: same resolution
#                      as modchip:20-27; the multi-GB DIST stays on
#                      ${NVME:-$HOME})
#   PY                 python used to CREATE the venv (never bare pip, F22)
#   SVG_REQUIRED_FREE_GIB  minimum free GiB at DIST       default 25
#
# Exit codes:
#   0  success (including a NOT REPRODUCIBLE verdict: recorded, not a failure)
#   1  usage error, missing tool, failed download/convert/quantise, space gate
# ==============================================================================
set -euo pipefail

log() { printf '%s\n' "$*" >&2; }
die() { printf '[!] ERROR: %s\n' "$*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# ----------------------------------------------------------------- constants --
CKPT_REPO="baidu/Unlimited-SVG"
CKPT_REV="b639846504cd82058351bd2db65da17c4a848b6c"
CKPT_FILE="model-00001-of-000001.safetensors"
CKPT_BYTES=6672547088
CKPT_SHA256="50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc"
CKPT_LICENSE="mit"
# files scripts/convert_unlimited_svg.py reads next to the weights; fetched
# into ${DIST}/ckpt and re-used when already present.
CKPT_AUX_FILES=(
    config.json
    model.safetensors.index.json
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
    deepencoder.py
    conversation.py
    modeling_unlimitedsvg.py
)

HF_BASE="https://huggingface.co"
CONVERTER="${SCRIPT_DIR}/convert_unlimited_svg.py"
INSTALLER="${SCRIPT_DIR}/install_svg_helper.sh"
MANIFEST="${SCRIPT_DIR}/svg_helper_manifest.json"
ENGINE_BUILDER="${SCRIPT_DIR}/build_svg_engine.sh"
# the engine pin (base commit + which SVG patch) is NOT repeated here: it is
# read from `bash scripts/build_svg_engine.sh --print-pins` in emit_manifest(),
# so the manifest can never stamp a patch the builder does not apply.
ARTIFACT_SET="unlimited-svg-q8-2048-v1"

BUILD_ROOT="${MODCHIP_BUILD_DIR:-${NVME:-$HOME}/modchip-build}"
DIST="${MODCHIP_SVG_DIST:-${NVME:-$HOME}/modchip-svg-dist}"
VENV_PATH="${VENV:-${BUILD_ROOT}/venv-convert}"
# MINOR 6: the WORKSPACE_DIR default is intentionally modchip's own
# (env → .modchip_workspace → ${REPO_ROOT}/workspace, modchip:20-27) so the
# quantizer installed under ${WORKSPACE_DIR}/bin is exactly where the engine
# builder and svg_helper look.  BUILD_ROOT/DIST (the multi-GB trees) stay on
# ${NVME:-$HOME} with their require_free_space guards; the multi-GB artefact
# INSTALL path is protected by the free-space guard in install_svg_helper.sh
# (MAJOR 3).
if [[ -z "${WORKSPACE_DIR:-}" && -f "${REPO_ROOT}/.modchip_workspace" ]]; then
    _saved_ws="$(head -n 1 "${REPO_ROOT}/.modchip_workspace" 2>/dev/null | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true)"
    [[ -n "$_saved_ws" ]] && WORKSPACE_DIR="$_saved_ws"
fi
WORKSPACE_DIR_RESOLVED="${WORKSPACE_DIR:-${REPO_ROOT}/workspace}"
QUANTIZER_BIN="${WORKSPACE_DIR_RESOLVED}/bin/llama-quantize-modchip-svg"

CKPT_DIR="${DIST}/ckpt"
OUT_MODEL="${DIST}/Unlimited-SVG-Q8_0.gguf"
OUT_MMPROJ="${DIST}/mmproj-Unlimited-SVG-2048-F16.gguf"
F32_MODEL="${DIST}/Unlimited-SVG-f32.gguf"          # N3 intermediate name
RECHECK_DIR="${DIST}/recheck"
FROM_DIR=""

REQUIRED_FREE_GIB="${SVG_REQUIRED_FREE_GIB:-25}"

ENV_CHECK=0
SKIP_DOWNLOAD=0
QUANT="q8_0"
VERIFY_REPRODUCIBLE=0
EMIT_MANIFEST=0

# the two names the local channel may ever have (install_svg_helper.sh expects
# exactly these; M5(iv) checks the manifest against them)
Q8_NAME="Unlimited-SVG-Q8_0.gguf"
MMPROJ_NAME="mmproj-Unlimited-SVG-2048-F16.gguf"
F32_NAME="Unlimited-SVG-f32.gguf"

usage() {
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"
}

# -------------------------------------------------------------------- flags ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-check)   ENV_CHECK=1;   shift ;;
        --from)
            [[ $# -ge 2 ]] || die "--from needs a directory"
            [[ -d "$2" ]] || die "--from '$2' is not a directory"
            FROM_DIR="$(cd -- "$2" && pwd -P)"; shift 2 ;;
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        --quant)
            [[ $# -ge 2 ]] || die "--quant needs a type (e.g. q8_0)"
            QUANT="$2"; shift 2 ;;
        --verify-reproducible) VERIFY_REPRODUCIBLE=1; shift ;;
        --emit-manifest)     EMIT_MANIFEST=1; shift ;;
        --help|-h)     usage; exit 0 ;;
        *) printf '[!] ERROR: unknown argument: %s\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done
QUANT_TYPE="$(printf '%s' "$QUANT" | tr '[:lower:]' '[:upper:]')"
if [[ "$QUANT_TYPE" != "Q8_0" ]]; then
    log "[!] note: --quant ${QUANT}: OUT_MODEL/OUT_MMPROJ names are pinned for q8_0 (plan N5); the artefact set id stays ${ARTIFACT_SET}"
fi

# ------------------------------------------------------------- path helpers ---
existing_prefix() {
    local p="$1"
    while [[ -n "$p" && ! -e "$p" ]]; do
        p="$(dirname -- "$p")"
    done
    [[ -n "$p" ]] || p="/"
    ( cd -- "$p" 2>/dev/null && pwd -P ) || printf '/\n'
}

free_gib_at() {
    local target avail
    target="$(existing_prefix "$1")"
    avail="$(df -Pk -- "$target" 2>/dev/null | awk 'NR==2 {print $4}')" || avail=""
    [[ -n "$avail" ]] || return 1
    awk -v k="$avail" 'BEGIN { printf "%.1f", k / 1048576 }'
}

fs_source_at() {
    local target
    target="$(existing_prefix "$1")"
    df -Pk -- "$target" 2>/dev/null | awk 'NR==2 {print $1}'
}

gib_ge() {
    awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'
}

inside_repo_volume() {
    local candidate abs_repo
    abs_repo="$(cd -- "$REPO_ROOT" && pwd -P)"
    candidate="$(existing_prefix "$1")"
    [[ "$candidate" == "$abs_repo" || "$candidate" == "$abs_repo"/* ]]
}

file_bytes() {
    wc -c < "$1" | tr -d '[:space:]'
}

compute_sha256() {
    local f="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$f" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -- "$f" | awk '{print $1}'
    else
        python3 - "$f" <<'PYEOF_SHA'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fp:
    for chunk in iter(lambda: fp.read(1048576), b""):
        h.update(chunk)
print(h.hexdigest())
PYEOF_SHA
    fi
}

human_size() {
    awk -v b="$1" 'BEGIN { printf "%.2f GiB", b / 1073741824 }'
}

# python for the converter + manifest composition: the venv's when it exists
# (it carries torch), else python3 on PATH.  venv_bootstrap() guarantees the
# venv before this is needed on a build path.
CONV_PY=""
resolve_conv_py() {
    local cand
    for cand in "${VENV_PATH}/bin/python" "${VENV_PATH}/bin/python3" "${PY:-}" "python3" "python"; do
        [[ -n "$cand" ]] || continue
        if command -v "$cand" >/dev/null 2>&1; then
            CONV_PY="$(command -v "$cand")"
            return 0
        fi
    done
    CONV_PY=""
    return 1
}

# ---------------------------------------------------------------- env_check ---
# stdout: exactly one line per checked item -> "OK|MISSING→FIX|FAIL  item  detail"
ENV_FAILS=0
env_ok()   { printf 'OK  %s  %s\n' "$1" "$2"; }
env_fix()  { printf 'MISSING\xe2\x86\x92FIX  %s  %s\n' "$1" "$2"; }
env_fail() { printf 'FAIL  %s  %s\n' "$1" "$2"; ENV_FAILS=$((ENV_FAILS + 1)); }

env_check() {
    ENV_FAILS=0
    local py="" tool ver free

    py=""
    if [[ -x "${VENV_PATH}/bin/python" ]]; then
        py="${VENV_PATH}/bin/python"
    elif [[ -n "${PY:-}" ]] && command -v "$PY" >/dev/null 2>&1; then
        py="$(command -v "$PY")"
    elif command -v python3 >/dev/null 2>&1; then
        py="$(command -v python3)"
    fi
    if [[ -n "$py" ]]; then
        env_ok "python" "$("$py" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || echo 'unrunnable') (${py})"
    else
        env_fail "python" "no python interpreter (set PY, or install python3); venv_bootstrap() needs one"
        py=""
    fi
    if [[ -n "$py" ]] && "$py" -c 'import numpy' 2>/dev/null; then
        env_ok "numpy" "$("$py" -c 'import numpy; print(numpy.__version__)') (${py})"
    elif [[ -n "$py" ]]; then
        env_fix "numpy" "import numpy failed under ${py}; venv_bootstrap() pip-installs it (never bare pip, F22)"
    else
        env_fail "numpy" "no python interpreter"
    fi
    if [[ -n "$py" ]] && "$py" -c 'import torch' 2>/dev/null; then
        env_ok "torch" "$("$py" -c 'import torch; print(torch.__version__)') (${py})"
    elif [[ -n "$py" ]]; then
        env_fix "torch" "import torch failed under ${py}; venv_bootstrap() installs the CPU wheel (F23)"
    else
        env_fail "torch" "no python interpreter"
    fi

    for tool in curl sha256sum git; do
        if command -v "$tool" >/dev/null 2>&1; then
            ver="$("$tool" --version 2>&1 | head -n 1)"
            env_ok "$tool" "${ver:-present} ($(command -v "$tool"))"
        elif [[ "$tool" == "sha256sum" ]]; then
            env_ok "$tool" "absent; compute_sha256() falls back to shasum -a 256 / python hashlib"
        elif [[ "$tool" == "curl" ]]; then
            env_fail "$tool" "required by download_ckpt() (a fully local build needs the checkpoint already in place)"
        else
            env_fail "$tool" "required to stamp converter.repo_rev (git rev-parse HEAD)"
        fi
    done

    if [[ -f "$CONVERTER" ]]; then
        env_ok "converter" "${CONVERTER}"
    else
        env_fail "converter" "missing ${CONVERTER} (plan step 4, N3)"
    fi
    if [[ -f "$INSTALLER" ]]; then
        env_ok "installer" "${INSTALLER} (ref/oracle pins + --print-pins, its single source of truth)"
    else
        env_fail "installer" "missing ${INSTALLER} (plan step 3, N6) — --print-pins is the manifest's ref/oracle pin source"
    fi
    if [[ -x "$QUANTIZER_BIN" ]]; then
        env_ok "quantizer" "${QUANTIZER_BIN}"
    else
        env_fix "quantizer" "missing ${QUANTIZER_BIN}; build it with: bash ${ENGINE_BUILDER}"
    fi

    free=""
    if free="$(free_gib_at "$DIST")" && [[ -n "$free" ]]; then
        if gib_ge "$free" "$REQUIRED_FREE_GIB"; then
            env_ok "disk(>=${REQUIRED_FREE_GIB}G at DIST)" "${free} GiB free at ${DIST}"
        else
            env_fail "disk(>=${REQUIRED_FREE_GIB}G at DIST)" "${free} GiB free at ${DIST}, need >= ${REQUIRED_FREE_GIB} GiB (checkpoint + f32 + q8_0 + recheck copy); set MODCHIP_SVG_DIST to a roomy volume"
        fi
    else
        env_fail "disk(>=${REQUIRED_FREE_GIB}G at DIST)" "cannot read free space at ${DIST}"
    fi
    if inside_repo_volume "$DIST"; then
        env_fail "DIST-not-in-repo-volume" "MODCHIP_SVG_DIST (${DIST}) resolves inside the repo volume ${REPO_ROOT} ($(free_gib_at "$REPO_ROOT" || echo '?') GiB free) — F2b"
    else
        env_ok "DIST-not-in-repo-volume" "${DIST} on $(fs_source_at "$DIST" || echo 'a separate volume'); repo volume has $(free_gib_at "$REPO_ROOT" || echo '?') GiB free"
    fi

    if [[ -f "${CKPT_DIR}/${CKPT_FILE}" ]]; then
        if [[ "$(file_bytes "${CKPT_DIR}/${CKPT_FILE}")" == "$CKPT_BYTES" ]]; then
            env_ok "checkpoint" "present at ${CKPT_DIR}/${CKPT_FILE} (${CKPT_BYTES} B; sha256 re-verified by download_ckpt)"
        else
            env_fix "checkpoint" "wrong size at ${CKPT_DIR}/${CKPT_FILE}; download_ckpt() re-verifies against CKPT_SHA256"
        fi
    elif [[ "$SKIP_DOWNLOAD" == 1 ]]; then
        env_fail "checkpoint" "${CKPT_DIR}/${CKPT_FILE} absent and --skip-download given"
    else
        env_fix "checkpoint" "not in ${CKPT_DIR}; download_ckpt() fetches ${CKPT_BYTES} B from ${CKPT_REPO}@${CKPT_REV:0:9}"
    fi

    if [[ -f "$MANIFEST" ]]; then
        env_ok "manifest" "exists; this script is its only writer: ${MANIFEST}"
    else
        env_fix "manifest" "not yet written: ${MANIFEST} (emit_manifest writes it at the end of a successful run)"
    fi

    if [[ "$ENV_FAILS" -gt 0 ]]; then
        return 1
    fi
    return 0
}

# ------------------------------------------------------------- require_space --
require_free_space() {
    local free
    if ! free="$(free_gib_at "$DIST")" || [[ -z "$free" ]]; then
        die "cannot read free space at ${DIST}"
    fi
    if ! gib_ge "$free" "$REQUIRED_FREE_GIB"; then
        die "${DIST} has ${free} GiB free, the pipeline needs >= ${REQUIRED_FREE_GIB} GiB (6.7 GiB checkpoint + 10.9 GiB f32 + q8_0 + the recheck copy). Set MODCHIP_SVG_DIST or NVME to a roomy volume (F2b)."
    fi
    if inside_repo_volume "$DIST"; then
        die "MODCHIP_SVG_DIST (${DIST}) resolves inside the repo volume ${REPO_ROOT} ($(free_gib_at "$REPO_ROOT" || echo '?') GiB free). Refusing to build there (F2b)."
    fi
    log "[+] ${free} GiB free at ${DIST} (>= ${REQUIRED_FREE_GIB} GiB)"
}

# ------------------------------------------------------------ venv_bootstrap --
# Reuse ${VENV} when it already imports numpy+torch; else create it and install
# both with "<venv python> -m pip" (never bare pip: dead shebang on this host,
# F22).  torch comes from the CPU wheel index (F23).
venv_bootstrap() {
    if [[ -x "${VENV_PATH}/bin/python" ]] \
        && "${VENV_PATH}/bin/python" -c 'import numpy, torch' 2>/dev/null; then
        log "[i] skip venv: ${VENV_PATH} already has numpy $("$VENV_PATH/bin/python" -c 'import numpy;print(numpy.__version__)') + torch $("$VENV_PATH/bin/python" -c 'import torch;print(torch.__version__)')"
        return 0
    fi
    if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
        local seed_py="${PY:-python3}"
        command -v "$seed_py" >/dev/null 2>&1 || die "no python to create ${VENV_PATH} with (set PY)"
        log "[*] creating ${VENV_PATH} (with ${seed_py})..."
        mkdir -p -- "$(dirname -- "$VENV_PATH")"
        "$seed_py" -m venv "$VENV_PATH" || die "could not create ${VENV_PATH}"
    fi
    log "[*] installing numpy into ${VENV_PATH} (python -m pip, never bare pip)..."
    "${VENV_PATH}/bin/python" -m pip install --disable-pip-version-check --no-input numpy \
        || die "pip install numpy failed in ${VENV_PATH}"
    log "[*] installing torch (CPU wheel) into ${VENV_PATH}..."
    "${VENV_PATH}/bin/python" -m pip install --disable-pip-version-check --no-input \
        torch --index-url https://download.pytorch.org/whl/cpu \
        || die "pip install torch failed in ${VENV_PATH} (no network?)"
    "${VENV_PATH}/bin/python" -c 'import numpy, torch' 2>/dev/null \
        || die "${VENV_PATH} still cannot import numpy+torch"
    log "[+] venv ready: ${VENV_PATH}"
}

# ---------------------------------------------------------------- pin lookup --
# channels.local.files[] of the manifest -> "<bytes>\t<sha256>"; rc 1 when the
# manifest, the python, or the entry is absent.
manifest_local_pin() {
    local name="$1"
    [[ -f "$MANIFEST" ]] || return 1
    resolve_conv_py || return 1
    "$CONV_PY" - "$MANIFEST" "$name" <<'PYEOF_PIN' 2>/dev/null || return 1
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    manifest = json.load(fh)
for entry in manifest["channels"]["local"]["files"]:
    if entry["file"] == sys.argv[2]:
        print("%d\t%s" % (int(entry["bytes"]), entry["sha256"]))
        raise SystemExit(0)
raise SystemExit(1)
PYEOF_PIN
}

# verify_against_manifest <path> <manifest-name> -> 0 only when the manifest
# has a pin for the file and path matches its bytes + sha256 exactly.
verify_against_manifest() {
    local path="$1" name="$2" pin bytes sha
    [[ -f "$path" ]] || return 1
    pin="$(manifest_local_pin "$name")" || return 1
    IFS=$'\t' read -r bytes sha <<< "$pin"
    if [[ "$(file_bytes "$path")" != "$bytes" ]]; then
        return 1
    fi
    [[ "$(compute_sha256 "$path")" == "$sha" ]]
}

# --------------------------------------------------------------- download_ckpt
verify_ckpt_file() {
    local path="$1"
    [[ -f "$path" ]] || return 1
    if [[ "$(file_bytes "$path")" != "$CKPT_BYTES" ]]; then
        return 1
    fi
    [[ "$(compute_sha256 "$path")" == "$CKPT_SHA256" ]]
}

download_one() {
    local name="$1" url part
    url="${HF_BASE}/${CKPT_REPO}/resolve/${CKPT_REV}/${name}"
    part="${CKPT_DIR}/.${name}.part"
    log "[fetch] ${url}"
    mkdir -p -- "$CKPT_DIR"
    if ! curl -fL --retry 3 -o "$part" "$url"; then
        rm -f -- "$part"
        die "download failed: ${url}"
    fi
    mv -f -- "$part" "${CKPT_DIR}/${name}"
}

download_ckpt() {
    local name
    mkdir -p -- "$CKPT_DIR"
    if verify_ckpt_file "${CKPT_DIR}/${CKPT_FILE}"; then
        log "[i] skip download: ${CKPT_DIR}/${CKPT_FILE} is ${CKPT_BYTES} B and sha256 ${CKPT_SHA256:0:12}… — just re-verified, not re-downloading"
    elif [[ "$SKIP_DOWNLOAD" == 1 ]]; then
        if [[ -f "${CKPT_DIR}/${CKPT_FILE}" ]]; then
            die "--skip-download: ${CKPT_DIR}/${CKPT_FILE} exists but failed the bytes/sha256 verification — remove it or drop --skip-download"
        fi
        die "--skip-download: ${CKPT_DIR}/${CKPT_FILE} is missing and downloading was disabled"
    else
        log "[*] ${CKPT_FILE} absent or does not verify — downloading ${CKPT_BYTES} B"
        rm -f -- "${CKPT_DIR}/${CKPT_FILE}"
        download_one "$CKPT_FILE"
        verify_ckpt_file "${CKPT_DIR}/${CKPT_FILE}" \
            || die "downloaded ${CKPT_FILE} failed bytes/sha256 verification (expected ${CKPT_SHA256})"
        log "[+] downloaded + verified ${CKPT_DIR}/${CKPT_FILE}"
    fi
    for name in "${CKPT_AUX_FILES[@]}"; do
        if [[ -s "${CKPT_DIR}/${name}" ]]; then
            log "[i] skip download: ${name} already present ($(file_bytes "${CKPT_DIR}/${name}") B)"
        elif [[ "$SKIP_DOWNLOAD" == 1 ]]; then
            die "--skip-download: converter aux file ${CKPT_DIR}/${name} is missing"
        else
            download_one "$name"
        fi
    done
}

# ----------------------------------------------------------- adopt_candidate --
# If a needed GGUF is missing from ${DIST}, take the same-named candidate from
# --from / ${DIST}/build-n3 instead of re-converting.  With a manifest the
# candidate must hash-match the pin; without one it is adopted as-is and
# --verify-reproducible is what later proves it.
adopt_candidate() {
    local name="$1" dir src
    for dir in "$FROM_DIR" "${DIST}/build-n3"; do
        [[ -n "$dir" ]] || continue
        [[ -f "${dir}/${name}" ]] || continue
        src="${dir}/${name}"
        if [[ -f "$MANIFEST" ]] && ! verify_against_manifest "$src" "$name"; then
            log "[i] not adopting ${src}: the manifest pin does not match it"
            continue
        fi
        if mv -f -- "$src" "${DIST}/${name}" 2>/dev/null; then
            log "[=] adopted ${name} from ${dir} (moved; same volume)"
        else
            cp -f -- "$src" "${DIST}/${name}" || die "adopt copy failed: ${src}"
            log "[=] adopted ${name} from ${dir} (copied)"
        fi
        if [[ ! -f "$MANIFEST" ]]; then
            log "[!] ${name} is UNPINNED (no manifest yet): its hash becomes truth only via --verify-reproducible"
        fi
        return 0
    done
    return 1
}

# ------------------------------------------------------------------ convert ---
# convert <text|vision|both> <out-dir> — the command line proven in step 4.
#
# The chat_template the SHIPPED (``local`` channel) artefact bakes is passed
# explicitly: the converter's own ``--template`` DEFAULT stays ``passthrough``
# (nobody's behaviour changes unless they ask), but a GGUF that will be handed
# to ``--jinja`` or to a generic loader needs a template that renders a
# CONTENT ARRAY the vendor way, which is ``vendor``.  The name is read from the
# converter (convert_unlimited_svg.SHIPPED_TEMPLATE), never repeated here, and
# emit_manifest() stamps the same resolved value into the manifest.
CONVERT_TEMPLATE="${SVG_CONVERT_TEMPLATE:-}"
resolve_convert_template() {
    [[ -n "$CONVERT_TEMPLATE" ]] && return 0
    resolve_conv_py || die "no python to read the shipped chat_template name from"
    CONVERT_TEMPLATE="$("$CONV_PY" - "$SCRIPT_DIR" "${SVG_CONVERT_TEMPLATE:-}" <<'PYEOF_TMPL'
import sys
sys.path.insert(0, sys.argv[1])
import convert_unlimited_svg as conv
want = sys.argv[2] or conv.SHIPPED_TEMPLATE
if want not in conv.CHAT_TEMPLATES:
    sys.exit("unknown chat_template %r" % want)
print(want)
PYEOF_TMPL
    )" || die "SVG_CONVERT_TEMPLATE='${SVG_CONVERT_TEMPLATE:-}' is not one of the converter's --template choices (see ${CONVERTER} --help)"
    log "[i] chat_template for the local channel: ${CONVERT_TEMPLATE} (the converter's own default stays 'passthrough')"
}

convert() {
    local component="$1" out_dir="$2"
    resolve_conv_py || die "no python to run the converter with"
    resolve_convert_template
    mkdir -p -- "$out_dir"
    log "[*] converting (${component}, --template ${CONVERT_TEMPLATE}) -> ${out_dir}"
    "$CONV_PY" "$CONVERTER" --checkpoint "$CKPT_DIR" --rev "$CKPT_REV" \
        --out-dir "$out_dir" --components "$component" \
        --template "$CONVERT_TEMPLATE" \
        || die "converter failed for --components ${component} (see ${CONVERTER})"
}

# ----------------------------------------------------------------- quantize ---
quantize() {
    local f32="$1" out="$2"
    if [[ ! -x "$QUANTIZER_BIN" ]]; then
        die "quantizer missing: ${QUANTIZER_BIN} — build it first with: bash ${ENGINE_BUILDER}"
    fi
    mkdir -p -- "$(dirname -- "$out")"
    log "[*] quantising ${f32} -> ${out} (${QUANT_TYPE})"
    "$QUANTIZER_BIN" "$f32" "$out" "$QUANT_TYPE" \
        || die "llama-quantize-modchip-svg failed: ${f32} -> ${out}"
}

# ------------------------------------------------------------ ensure_ship_ready
# Brings the two shipping artefacts into ${DIST} under their pinned names,
# skipping every step a hash check (or the upcoming recheck) proves correct.
ensure_ship_ready() {
    mkdir -p -- "$DIST"

    # -- mmproj ----------------------------------------------------------------
    if verify_against_manifest "$OUT_MMPROJ" "$MMPROJ_NAME"; then
        log "[i] skip mmproj: ${OUT_MMPROJ} matches the manifest pin"
    elif [[ -f "$OUT_MMPROJ" && ! -f "$MANIFEST" ]]; then
        log "[i] skip mmproj convert: ${OUT_MMPROJ} is already on disk and no manifest pin exists yet — --verify-reproducible is the check for this file"
    elif ! adopt_candidate "$MMPROJ_NAME"; then
        convert vision "$DIST"
        [[ -f "$OUT_MMPROJ" ]] || die "converter did not write ${OUT_MMPROJ}"
    fi

    # -- text model --------------------------------------------------------------
    if verify_against_manifest "$OUT_MODEL" "$Q8_NAME"; then
        log "[i] skip text convert + quantise: ${OUT_MODEL} matches the manifest pin"
        if [[ ! -f "$F32_MODEL" ]]; then
            log "[i] note: ${F32_MODEL} is absent — not needed while the q8_0 pin verifies"
        fi
    elif [[ -f "$OUT_MODEL" && ! -f "$MANIFEST" ]]; then
        log "[i] skip quantise: ${OUT_MODEL} is already on disk and no manifest pin exists yet — --verify-reproducible is the check for this file"
    elif adopt_candidate "$Q8_NAME"; then
        log "[i] skip quantise: q8_0 adopted from an existing build dir (its f32 stays where it is)"
    else
        if [[ ! -f "$F32_MODEL" ]] && ! adopt_candidate "$F32_NAME"; then
            convert text "$DIST"
            [[ -f "$F32_MODEL" ]] || die "converter did not write ${F32_MODEL}"
        fi
        quantize "$F32_MODEL" "$OUT_MODEL"
    fi

    [[ -f "$OUT_MODEL" ]]  || die "shipping artefact missing: ${OUT_MODEL}"
    [[ -f "$OUT_MMPROJ" ]] || die "shipping artefact missing: ${OUT_MMPROJ}"
    report_f32
}

# report_f32 — the intermediate is never a shipping file; print every copy
# that exists under ${DIST} with its size so a user on a small disk knows.
report_f32() {
    local f
    for f in "$F32_MODEL" "${DIST}/build-n3/${F32_NAME}" "${RECHECK_DIR}/${F32_NAME}"; do
        if [[ -f "$f" ]]; then
            log "[i] intermediate f32 (NOT a shipping file): ${f} is $(file_bytes "$f") B ($(human_size "$(file_bytes "$f")")) — safe to delete once the q8_0 pin verifies if your disk is tight"
        fi
    done
    return 0
}

# ------------------------------------------------------------- ensure_channels -
# ref/oracle artefacts under ${DIST} via N6 — the only place their URLs and
# pins live; already-downloaded files are reported "[cached]" by that script.
ensure_channels() {
    local channel rc
    for channel in ref oracle; do
        log "[*] channel ${channel}: bash install_svg_helper.sh --channel ${channel} --dist-only"
        rc=0
        bash "$INSTALLER" --channel "$channel" --dist-only || rc=$?
        if [[ "$rc" != 0 ]]; then
            if [[ "$rc" == 3 ]]; then
                die "channel ${channel} FAILED verification against its pin (exit 3): the third-party bytes changed upstream"
            fi
            die "install_svg_helper.sh --channel ${channel} --dist-only exited ${rc}"
        fi
    done
}

# ---------------------------------------------------------- verify_reproducible
PIN_SOURCE="first_run"
NOT_REPRODUCIBLE=0
verify_reproducible() {
    local ours_q8 ours_mm re_q8 re_mm
    ours_q8="$(compute_sha256 "$OUT_MODEL")"
    ours_mm="$(compute_sha256 "$OUT_MMPROJ")"

    # idempotent: a recheck that already matches the shipping artefacts stands
    if [[ -f "${RECHECK_DIR}/${Q8_NAME}" && -f "${RECHECK_DIR}/${MMPROJ_NAME}" ]] \
        && [[ "$(compute_sha256 "${RECHECK_DIR}/${Q8_NAME}")" == "$ours_q8" ]] \
        && [[ "$(compute_sha256 "${RECHECK_DIR}/${MMPROJ_NAME}")" == "$ours_mm" ]]; then
        log "[i] skip recheck: ${RECHECK_DIR} already holds byte-identical copies of both shipping artefacts"
        PIN_SOURCE="verified_reproducible"
        log "REPRODUCIBLE ok (mmproj sha ${ours_mm:0:12}…, q8_0 sha ${ours_q8:0:12}…)"
        return 0
    fi

    log "[*] recheck: full convert + quantise into ${RECHECK_DIR}"
    rm -rf -- "${RECHECK_DIR:?}"
    convert both "$RECHECK_DIR"
    quantize "${RECHECK_DIR}/${F32_NAME}" "${RECHECK_DIR}/${Q8_NAME}"

    re_q8="$(compute_sha256 "${RECHECK_DIR}/${Q8_NAME}")"
    re_mm="$(compute_sha256 "${RECHECK_DIR}/${MMPROJ_NAME}")"
    if [[ "$re_q8" == "$ours_q8" && "$re_mm" == "$ours_mm" ]]; then
        PIN_SOURCE="verified_reproducible"
        log "REPRODUCIBLE ok (mmproj sha ${ours_mm:0:12}…, q8_0 sha ${ours_q8:0:12}…)"
    else
        NOT_REPRODUCIBLE=1
        if [[ "$re_mm" != "$ours_mm" ]]; then
            log "[!] NOT REPRODUCIBLE: mmproj shipping ${ours_mm:0:12}… != recheck ${re_mm:0:12}…"
        fi
        if [[ "$re_q8" != "$ours_q8" ]]; then
            log "[!] NOT REPRODUCIBLE: q8_0   shipping ${ours_q8:0:12}… != recheck ${re_q8:0:12}…"
        fi
        log "[!] the converter/quantiser is not deterministic for the file(s) above; the manifest records pin_source=first_run + toolchain_versions (exit stays 0 — the tool reports, never hides)"
    fi
    return 0
}

# ---------------------------------------------------------------- emit_manifest
# THE ONLY WRITER of scripts/svg_helper_manifest.json.  ref/oracle pins come
# from install_svg_helper.sh --print-pins (single source of truth, never
# transcribed); local pins are hashed from the artefacts on disk right now.
# The JSON carries file names only — no absolute paths (it is committed).
emit_manifest() {
    resolve_conv_py || die "no python available to compose the manifest"
    [[ -f "$OUT_MODEL" ]]  || die "cannot emit manifest: ${OUT_MODEL} missing (run the pipeline first)"
    [[ -f "$OUT_MMPROJ" ]] || die "cannot emit manifest: ${OUT_MMPROJ} missing (run the pipeline first)"

    local repo_rev pins_ref pins_oracle pin_source f q8_b q8_s mm_b mm_s tmp
    local engine_pins engine_patch engine_commit
    resolve_convert_template
    repo_rev="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
    [[ "$repo_rev" =~ ^[0-9a-f]{40}$ ]] || die "cannot read this repo's HEAD sha (git is required to stamp converter.repo_rev)"
    pins_ref="$(bash "$INSTALLER" --print-pins ref)"
    pins_oracle="$(bash "$INSTALLER" --print-pins oracle)"

    # engine provenance comes from the builder itself (the single source of
    # truth for the pin); never transcribed into this file
    [[ -f "$ENGINE_BUILDER" ]] || die "cannot stamp the engine pin: ${ENGINE_BUILDER} missing"
    engine_pins="$(bash "$ENGINE_BUILDER" --print-pins)" \
        || die "could not read the engine pin from: bash ${ENGINE_BUILDER} --print-pins"
    engine_patch="$(printf '%s' "$engine_pins" | "$CONV_PY" -c 'import json,sys; print(json.load(sys.stdin)["svg_patch"])')" \
        || die "--print-pins did not report svg_patch"
    engine_commit="$(printf '%s' "$engine_pins" | "$CONV_PY" -c 'import json,sys; print(json.load(sys.stdin)["commit"])')" \
        || die "--print-pins did not report commit"
    [[ -f "${REPO_ROOT}/${engine_patch}" ]] \
        || die "the engine builder pins ${engine_patch}, which is not in the tree"

    # --emit-manifest alone cannot mint a reproducibility verdict: keep the
    # last truth from an existing manifest, else say first_run.
    pin_source="$PIN_SOURCE"
    if [[ "$EMIT_MANIFEST" == 1 && "$VERIFY_REPRODUCIBLE" == 0 && -f "$MANIFEST" ]]; then
        pin_source="$("$CONV_PY" - "$MANIFEST" <<'PYEOF_PS' 2>/dev/null || true
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        print(json.load(fh)["converter"].get("pin_source", "first_run"))
except Exception:
    print("first_run")
PYEOF_PS
)"
        [[ -n "$pin_source" ]] || pin_source="first_run"
    fi

    q8_b="$(file_bytes "$OUT_MODEL")";  q8_s="$(compute_sha256 "$OUT_MODEL")"
    mm_b="$(file_bytes "$OUT_MMPROJ")"; mm_s="$(compute_sha256 "$OUT_MMPROJ")"

    tmp="${MANIFEST}.tmp.$$"
    "$CONV_PY" - "$pins_ref" "$pins_oracle" "$repo_rev" "$ARTIFACT_SET" \
        "$CKPT_REPO" "$CKPT_REV" "$CKPT_LICENSE" "$CKPT_SHA256" \
        "$pin_source" "$NOT_REPRODUCIBLE" "$engine_commit" "$engine_patch" \
        "$Q8_NAME" "$q8_b" "$q8_s" "$MMPROJ_NAME" "$mm_b" "$mm_s" \
        "$CONVERT_TEMPLATE" \
        > "$tmp" <<'PYEOF_MANIFEST'
import json, sys

a = sys.argv[1:]
ref = json.loads(a[0])
oracle = json.loads(a[1])
(repo_rev, artifact_set, ckpt_repo, ckpt_rev, ckpt_license, ckpt_sha,
 pin_source, not_repro, engine_commit, engine_patch) = a[2:12]
local = [
    {"file": a[12], "bytes": int(a[13]), "sha256": a[14]},
    {"file": a[15], "bytes": int(a[16]), "sha256": a[17]},
]
chat_template = a[18]


def channel_block(pin):
    return {"repo": pin["repo"], "rev": pin["rev"], "files": pin["files"]}


manifest = {
    "schema": 1,
    "artifact_set": artifact_set,
    "source": {
        "repo": ckpt_repo,
        "rev": ckpt_rev,
        "license": ckpt_license,
        "checkpoint_sha256": ckpt_sha,
    },
    "converter": {
        "script": "scripts/convert_unlimited_svg.py",
        "repo_rev": repo_rev,
        "engine_patch": engine_patch,
        # the chat_template name baked into channels.local's text GGUF, i.e.
        # the --template THIS run passed (or would pass) to the converter: the
        # pin and the metadata it describes can then never disagree.
        "chat_template": chat_template,
        # the llama.cpp base commit the engine (and therefore the mmproj's
        # honoured image_size) was built at; formerly keyed "b12604", which
        # renamed itself every time the pin moved
        "engine_commit": engine_commit,
        # pin_source: converter/engine rev taken at build time (git HEAD, not
        # the working tree); "verified_reproducible" = a --verify-reproducible
        # run re-produced both artefacts byte-identically.
        "pin_source": pin_source,
    },
    "channels": {
        "local": {"files": local},
        "ref": channel_block(ref),
        "oracle": dict(channel_block(oracle),
                       usage="numeric oracle for position tables; never executed"),
    },
}
if not_repro == "1":
    # the run that was supposed to prove determinism failed: record exactly
    # what produced the bytes (plan §8 "Conversion non-determinism").
    import subprocess
    versions = {"python": sys.version.split()[0]}
    for mod in ("numpy", "torch"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = "absent"
    try:
        versions["cmake"] = subprocess.run(
            ["cmake", "--version"], capture_output=True, text=True,
        ).stdout.splitlines()[0]
    except Exception:
        versions["cmake"] = "absent"
    versions["llama_cpp"] = engine_commit
    versions["repo_rev"] = repo_rev
    manifest["toolchain_versions"] = versions
    manifest["converter"]["pin_source"] = "first_run"

print(json.dumps(manifest, indent=2))
PYEOF_MANIFEST
    if [[ ! -s "$tmp" ]]; then
        rm -f -- "$tmp"
        die "manifest composition produced no output"
    fi
    if ! "$CONV_PY" -c 'import json,sys; json.load(open(sys.argv[1]))' "$tmp"; then
        rm -f -- "$tmp"
        die "refusing to write an unparseable manifest"
    fi
    mv -f -- "$tmp" "$MANIFEST"
    log "[+] wrote ${MANIFEST} (pin_source=${pin_source}) — this script is the only writer of that file"
}

# ----------------------------------------------------------------------- main --
if [[ "$ENV_CHECK" == 1 ]]; then
    env_rc=0
    env_check || env_rc=$?
    exit "$env_rc"
fi

require_free_space

if [[ "$EMIT_MANIFEST" == 1 ]]; then
    emit_manifest
    exit 0
fi

venv_bootstrap
download_ckpt
ensure_ship_ready
ensure_channels
if [[ "$VERIFY_REPRODUCIBLE" == 1 ]]; then
    verify_reproducible
else
    log "[i] skip recheck: --verify-reproducible was not given; pin_source stays first_run unless the manifest already says otherwise"
fi
emit_manifest

log "[+] shipping artefacts (names pinned by N5/N6):"
for f in "$Q8_NAME" "$MMPROJ_NAME"; do
    log "      ${DIST}/${f}  $(file_bytes "${DIST}/${f}") B  sha256 $(compute_sha256 "${DIST}/${f}")"
done
printf 'NEXT: bash %s --channel local   # hash-verified install into ${WORKSPACE_DIR}/models/svg\n' "$INSTALLER"
exit 0
