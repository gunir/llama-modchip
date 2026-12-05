#!/usr/bin/env bash
# ==============================================================================
# build_svg_engine.sh — Unlimited-SVG helper engine builder (plan §4.1 N2)
# ==============================================================================
# Builds the two llama.cpp binaries the raster->vector helper needs from the
# pinned upstream base commit, on a host where cmake / ninja / git-lfs are not
# installed (F21) and where the repo volume is far too small to hold a build
# tree (F2b: 5.7 G free).  Nothing here is optional guessing:
#
#   ${WORKSPACE_DIR}/bin/llama-server-baseline       pristine 017c3a785
#                                                    (bake-off arms V_B / V_C only)
#   ${WORKSPACE_DIR}/bin/llama-server-modchip-svg    pristine + llama-modchip-v3.3
#                                                    + patches/upstream/unlimited-svg-mtmd-v2.patch
#   ${WORKSPACE_DIR}/bin/llama-quantize-modchip-svg  from the PATCHED build only
#
# bin/llama-server-nemotron (the chat engine, §2 boundary rule 5) is NEVER
# written by this script, and the two builds live in two separate build dirs so
# the patched build cannot touch the baseline binary step 11 hashes.
#
# Usage:
#   ./scripts/build_svg_engine.sh [--env-check] [--rebuild] [--no-patch] [--out <dir>]
#
#   --env-check   print one status line per prerequisite and exit 0 unless a
#                 line is FAIL (MISSING→FIX items are fixable by this script)
#   --rebuild     reset a tree that sits at the wrong sha, un-dirty the
#                 baseline tree, and overwrite already-installed binaries
#   --no-patch    build the PRISTINE tree only -> bin/llama-server-baseline
#                 (a run without --no-patch builds the patched tree)
#   --out <dir>   install directory (default: ${WORKSPACE_DIR}/bin)
#   --print-pins  print the pinned engine provenance as one JSON object on
#                 stdout (base commit, build number, both patches) and exit 0.
#                 Nothing is built, nothing is checked; this is what the docs
#                 and the bake-off report quote instead of transcribing by hand.
#
# Environment — every path comes from the environment, none is hard-coded here:
#   MODCHIP_BUILD_DIR   build root            default ${NVME:-$HOME}/modchip-build
#   NVME                roomy volume mount    default $HOME
#   WORKSPACE_DIR       modchip workspace     default: modchip's own — env,
#                       then .modchip_workspace, then ${REPO_ROOT}/workspace
#                       (MINOR 6: same resolution as modchip:20-27, so the
#                       engine lands exactly where svg_helper looks; the
#                       multi-GB BUILD_ROOT stays on ${NVME:-$HOME})
#   VENV                python venv holding cmake/ninja/torch
#                       default ${BUILD_ROOT}/venv-convert (created on demand)
#   PY                  python used to create that venv (default: python3 on PATH)
#   BUILD_SHARED_LIBS   llama.cpp linkage     default OFF (self-contained binaries)
#   SVG_BUILD_JOBS      -j for cmake --build  default nproc
#   SVG_REQUIRED_FREE_GIB  minimum free space at BUILD_ROOT  default 25
#
# Both build directories are incremental (ninja resumes an interrupted build)
# and an already-installed binary is skipped unless --rebuild is given.
# ==============================================================================
set -euo pipefail

log() { printf '%s\n' "$*" >&2; }
die() { printf '[!] ERROR: %s\n' "$*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ----------------------------------------------------------------- constants --
# The engine pin follows release_manifest.json (upstream_llama_cpp +
# patch_file): v3.3.0 is `017c3a785` / b12981 + llama-modchip-v3.3.  The SVG
# patch is the v2 3-hunk set (image_size override, tiles gate, f16 rel-pos
# mask); it applies to the pristine v3.3 base AND on top of llama-modchip-v3.3
# (both verified with `git apply --check`).
LLAMA_REPO="ggml-org/llama.cpp"
LLAMA_SHA="017c3a785bf2118947b3593f5f7696d4225f0306"
LLAMA_BUILD_NUM="12981"
MODCHIP_PATCH="${REPO_ROOT}/patches/llama-modchip-v3.3.patch"
SVG_PATCH="${REPO_ROOT}/patches/upstream/unlimited-svg-mtmd-v2.patch"

BUILD_ROOT="${MODCHIP_BUILD_DIR:-${NVME:-$HOME}/modchip-build}"
# MINOR 6: the WORKSPACE_DIR default is intentionally modchip's own
# (env → .modchip_workspace → ${REPO_ROOT}/workspace, modchip:20-27) so the
# engine in ${WORKSPACE_DIR}/bin is exactly where svg_helper._check_binary
# looks.  BUILD_ROOT/DIST (the multi-GB trees) deliberately stay on
# ${NVME:-$HOME} with their require_free_space guards; only the ~23 MB of
# binaries follow the workspace.  The multi-GB artefact INSTALL path is
# protected by the free-space guard in install_svg_helper.sh (MAJOR 3).
if [[ -z "${WORKSPACE_DIR:-}" && -f "${REPO_ROOT}/.modchip_workspace" ]]; then
    _saved_ws="$(head -n 1 "${REPO_ROOT}/.modchip_workspace" 2>/dev/null | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true)"
    [[ -n "$_saved_ws" ]] && WORKSPACE_DIR="$_saved_ws"
fi
WORKSPACE_DIR="${WORKSPACE_DIR:-${REPO_ROOT}/workspace}"
VENV="${VENV:-${BUILD_ROOT}/venv-convert}"

# two separate source trees and two separate build directories (§7 finding 7)
TREE_BASELINE_DIR="${BUILD_ROOT}/llama.cpp"
TREE_PATCHED_DIR="${BUILD_ROOT}/llama.cpp-patched"
BUILD_BASELINE="${BUILD_ROOT}/build-baseline"
BUILD_PATCHED="${BUILD_ROOT}/build-patched"

OUT_DIR="${WORKSPACE_DIR}/bin"
OUT_BIN_PATCHED="${OUT_DIR}/llama-server-modchip-svg"
OUT_BIN_BASELINE="${OUT_DIR}/llama-server-baseline"
OUT_QNT="${OUT_DIR}/llama-quantize-modchip-svg"

# the chat binary: this name must never be produced from this script
FORBIDDEN_OUT="llama-server-nemotron"

REQUIRED_FREE_GIB="${SVG_REQUIRED_FREE_GIB:-25}"
MIN_REPO_FREE_GIB=1
NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
JOBS="${SVG_BUILD_JOBS:-$NPROC}"

ENV_CHECK=0
REBUILD=0
NO_PATCH=0

usage() {
    # same header-printing idiom as install_svg_helper.sh / the gguf builder:
    # stops at the first non-comment line, so growing the header cannot
    # silently truncate --help
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"
}

# -------------------------------------------------------------------- flags ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-check) ENV_CHECK=1; shift ;;
        --rebuild)   REBUILD=1;   shift ;;
        --no-patch)  NO_PATCH=1;  shift ;;
        --out)
            [[ $# -ge 2 ]] || die "--out needs a directory"
            OUT_DIR="$2"; shift 2 ;;
        --print-pins)
            # repo-relative patch paths: this line is quoted into reports and
            # must not leak a host path
            printf '{"repo":"%s","commit":"%s","build_number":"%s","modchip_patch":"%s","svg_patch":"%s"}\n' \
                "$LLAMA_REPO" "$LLAMA_SHA" "$LLAMA_BUILD_NUM" \
                "${MODCHIP_PATCH#"$REPO_ROOT"/}" "${SVG_PATCH#"$REPO_ROOT"/}"
            exit 0 ;;
        --help|-h)   usage; exit 0 ;;
        *) printf '[!] ERROR: unknown argument: %s\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done
# re-derive the installed artefact names after --out (defaults are unchanged)
OUT_BIN_PATCHED="${OUT_DIR}/llama-server-modchip-svg"
OUT_BIN_BASELINE="${OUT_DIR}/llama-server-baseline"
OUT_QNT="${OUT_DIR}/llama-quantize-modchip-svg"

# ------------------------------------------------------------- path helpers ---
# nearest existing ancestor, fully resolved (BUILD_ROOT may not exist yet)
existing_prefix() {
    local p="$1"
    while [[ -n "$p" && ! -e "$p" ]]; do
        p="$(dirname -- "$p")"
    done
    [[ -n "$p" ]] || p="/"
    # subshell: the cd below must not move the caller's working directory
    ( cd -- "$p" 2>/dev/null && pwd -P ) || printf '/\n'
}

# resolve as far as the path exists, keep the not-yet-created remainder
abs_path() {
    local p="$1" rest="" pre=""
    while [[ "$p" != "/" && ! -e "$p" ]]; do
        rest="/$(basename -- "$p")${rest}"
        p="$(dirname -- "$p")"
    done
    pre="$(existing_prefix "$p")"
    printf '%s%s\n' "$pre" "$rest"
}

# free space in GiB (one decimal) on the filesystem holding $1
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

# integer/decimal-safe ">=" for the GiB figures printed by free_gib_at
gib_ge() {
    awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'
}

inside_repo_volume() {
    local candidate abs_repo
    abs_repo="$(cd -- "$REPO_ROOT" && pwd -P)"
    candidate="$(abs_path "$1")"
    [[ "$candidate" == "$abs_repo" || "$candidate" == "$abs_repo"/* ]]
}

# ------------------------------------------------------------------ py tools --
# python of the build venv when it exists, else $PY, else python3/python on PATH
resolve_python() {
    local cand
    for cand in "${VENV}/bin/python" "${VENV}/bin/python3" "${PY:-}" "python3" "python"; do
        [[ -n "$cand" ]] || continue
        if command -v "$cand" >/dev/null 2>&1; then
            command -v "$cand"
            return 0
        fi
    done
    return 0
}

# python able to CREATE the build venv (never the venv itself)
bootstrap_python() {
    local cand
    for cand in "${PY:-}" "python3" "python"; do
        [[ -n "$cand" ]] || continue
        if command -v "$cand" >/dev/null 2>&1; then
            command -v "$cand"
            return 0
        fi
    done
    return 0
}

resolve_tool() {
    local name="$1" cand
    for cand in "$(command -v "$name" 2>/dev/null || true)" "${VENV}/bin/$name"; do
        [[ -n "$cand" ]] || continue
        if [[ -x "$cand" ]]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 0
}

# ---------------------------------------------------------------- env_check ---
# stdout: exactly one line per checked item  ->  "OK|MISSING→FIX|FAIL  item  detail"
# exit 0 unless some line is FAIL.  MISSING→FIX never fails the gate: those
# items are installed by ensure_cmake_ninja() before the build runs.
ENV_FAILS=0
env_ok()   { printf 'OK  %s  %s\n' "$1" "$2"; }
env_fix()  { printf 'MISSING\xe2\x86\x92FIX  %s  %s\n' "$1" "$2"; }
env_fail() { printf 'FAIL  %s  %s\n' "$1" "$2"; ENV_FAILS=$((ENV_FAILS + 1)); }

env_check() {
    ENV_FAILS=0
    local py="" py_ver="" tool ver free

    # cmake ------------------------------------------------------------------
    tool="$(resolve_tool cmake)"
    if [[ -n "$tool" ]]; then
        ver="$("$tool" --version 2>/dev/null | head -n 1)"
        env_ok "cmake" "${ver:-present} (${tool})"
    else
        env_fix "cmake" "not on PATH; ensure_cmake_ninja() installs it into ${VENV} (F21)"
    fi

    # ninja ------------------------------------------------------------------
    tool="$(resolve_tool ninja)"
    if [[ -n "$tool" ]]; then
        ver="$("$tool" --version 2>/dev/null | head -n 1)"
        env_ok "ninja" "${ver:-present} (${tool})"
    else
        env_fix "ninja" "not on PATH; ensure_cmake_ninja() installs it into ${VENV} (F21)"
    fi

    # python + torch ---------------------------------------------------------
    py="$(resolve_python)"
    if [[ -z "$py" ]]; then
        env_fail "python" "no python interpreter (set PY or put python3 on PATH)"
        env_fail "torch" "no python interpreter"
    else
        py_ver="$("$py" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || true)"
        if [[ -n "$py_ver" ]]; then
            env_ok "python" "python ${py_ver} (${py})"
        else
            env_fail "python" "not runnable (${py})"
        fi
        ver="$("$py" -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
        if [[ -n "$ver" ]]; then
            env_ok "torch" "torch ${ver} (${py})"
        else
            env_fix "torch" "import torch failed under ${py}; the convert venv installs the CPU wheel (F23)"
        fi
    fi

    # disk at BUILD_ROOT -----------------------------------------------------
    local disk_item="disk(>=${REQUIRED_FREE_GIB}G at BUILD_ROOT)"
    free=""
    if free="$(free_gib_at "$BUILD_ROOT")" && [[ -n "$free" ]]; then
        if gib_ge "$free" "$REQUIRED_FREE_GIB"; then
            env_ok "$disk_item" "${free} GiB free at ${BUILD_ROOT}"
        else
            env_fail "$disk_item" "${free} GiB free at ${BUILD_ROOT}, need >= ${REQUIRED_FREE_GIB} GiB; set MODCHIP_BUILD_DIR to a roomy volume"
        fi
    else
        env_fail "$disk_item" "cannot read free space at ${BUILD_ROOT}"
    fi

    # repo volume ------------------------------------------------------------
    local repo_free repo_abs
    repo_free="$(free_gib_at "$REPO_ROOT" || true)"
    repo_abs="$(cd -- "$REPO_ROOT" && pwd -P)"
    if inside_repo_volume "$BUILD_ROOT"; then
        env_fail "repo-volume-free" "BUILD_ROOT resolves inside the repo volume (${repo_abs}); the build would land on ${repo_free:-?} GiB free (F2b)"
    elif [[ -z "$repo_free" ]]; then
        env_fail "repo-volume-free" "cannot read free space at ${repo_abs}"
    elif [[ "$(fs_source_at "$BUILD_ROOT" || true)" == "$(fs_source_at "$REPO_ROOT" || true)" ]]; then
        # same filesystem as the repo: the 25 GiB rule still has to hold there
        if gib_ge "$repo_free" "$REQUIRED_FREE_GIB"; then
            env_ok "repo-volume-free" "${repo_free} GiB free on the volume holding ${repo_abs} (shared with BUILD_ROOT)"
        else
            env_fail "repo-volume-free" "BUILD_ROOT shares the repo volume (${repo_free} GiB free at ${repo_abs}); move MODCHIP_BUILD_DIR off it (F2b)"
        fi
    elif gib_ge "$repo_free" "$MIN_REPO_FREE_GIB"; then
        env_ok "repo-volume-free" "${repo_free} GiB free at ${repo_abs}; BUILD_ROOT is on a separate volume"
    else
        env_fail "repo-volume-free" "only ${repo_free} GiB free at ${repo_abs}; git operations will fail"
    fi

    # optional renderers (never a FAIL, §5) ----------------------------------
    tool="$(command -v rsvg-convert 2>/dev/null || true)"
    if [[ -n "$tool" ]]; then
        ver="$("$tool" --version 2>&1 | head -n 1)"
        env_ok "rsvg/cairo (optional)" "${ver:-rsvg-convert present} (${tool})"
    elif [[ -n "$py" ]] && "$py" -c 'import cairosvg' 2>/dev/null; then
        env_ok "rsvg/cairo (optional)" "python cairosvg under ${py}"
    else
        env_fix "rsvg/cairo (optional)" "no rsvg-convert / cairosvg: tier-2 metrics report renderer=none (§5); never blocks a build"
    fi

    if [[ "$ENV_FAILS" -gt 0 ]]; then
        return 1
    fi
    return 0
}

# --------------------------------------------------------- require_free_space --
# require_free_space [gib]  (default ${REQUIRED_FREE_GIB})  -> rc
require_free_space() {
    local need="${1:-$REQUIRED_FREE_GIB}" free
    if ! free="$(free_gib_at "$BUILD_ROOT")" || [[ -z "$free" ]]; then
        log "[!] ERROR: cannot read free space at ${BUILD_ROOT}"
        return 1
    fi
    if ! gib_ge "$free" "$need"; then
        log "[!] ERROR: ${BUILD_ROOT} has ${free} GiB free, the engine build needs >= ${need} GiB. Set MODCHIP_BUILD_DIR (or NVME) to a roomy volume (F2b)."
        return 1
    fi
    if inside_repo_volume "$BUILD_ROOT"; then
        log "[!] ERROR: BUILD_ROOT (${BUILD_ROOT}) resolves inside the repo volume ${REPO_ROOT}. Refusing to build there: it holds only $(free_gib_at "$REPO_ROOT" || echo '?') GiB free (F2b)."
        return 1
    fi
    log "[+] ${free} GiB free at ${BUILD_ROOT} (>= ${need} GiB)"
    return 0
}

# ----------------------------------------------------------- cmake + ninja ----
# Installs cmake + ninja into the build venv when they are absent and puts that
# venv's bin/ on PATH.  The venv's own interpreter runs pip: bare `pip` on this
# host has a dead shebang (F22), and `--target` installs would not put the
# console scripts on PATH, so: <venv>/bin/python -m pip install cmake ninja.
# The resolved tool directory is returned in ${TOOLCHAIN_BIN}.
TOOLCHAIN_BIN=""
ensure_cmake_ninja() {
    local seed_py have_cmake=0 have_ninja=0
    command -v cmake >/dev/null 2>&1 && have_cmake=1
    command -v ninja >/dev/null 2>&1 && have_ninja=1

    if [[ "$have_cmake" == "1" && "$have_ninja" == "1" ]]; then
        TOOLCHAIN_BIN="$(dirname -- "$(command -v cmake)")"
        log "[+] cmake + ninja already on PATH (${TOOLCHAIN_BIN})"
        return 0
    fi
    if [[ -x "${VENV}/bin/cmake" && -x "${VENV}/bin/ninja" ]]; then
        PATH="${VENV}/bin:$PATH"
        hash -r 2>/dev/null || true
        TOOLCHAIN_BIN="${VENV}/bin"
        log "[+] reusing cmake + ninja from ${TOOLCHAIN_BIN}"
        return 0
    fi

    if [[ ! -x "${VENV}/bin/python" ]]; then
        seed_py="$(bootstrap_python)"
        [[ -n "$seed_py" ]] || die "no python to create ${VENV} with (set PY, or install python3)"
        log "[*] creating the build venv at ${VENV} (with ${seed_py})..."
        mkdir -p -- "$(dirname -- "$VENV")"
        "$seed_py" -m venv "$VENV" || die "could not create the venv at ${VENV}"
    fi
    log "[*] installing cmake + ninja into ${VENV} (F21: neither is on PATH; always 'python -m pip', F22)..."
    "${VENV}/bin/python" -m pip install --disable-pip-version-check --no-input cmake ninja \
        || die "pip install cmake ninja failed in ${VENV} (no network?)"

    PATH="${VENV}/bin:$PATH"
    hash -r 2>/dev/null || true
    command -v cmake >/dev/null 2>&1 || die "cmake still missing after installing into ${VENV}"
    command -v ninja >/dev/null 2>&1 || die "ninja still missing after installing into ${VENV}"
    TOOLCHAIN_BIN="${VENV}/bin"
    log "[+] cmake $("${VENV}/bin/cmake" --version | head -n 1 | awk '{print $3}') + ninja $("${VENV}/bin/ninja" --version) from ${TOOLCHAIN_BIN}"
    return 0
}

# -------------------------------------------------------------- clone_at_sha ---
# clone_at_sha <dest> -> path (echoed).  Idempotent: an existing checkout at
# ${LLAMA_SHA} is reused untouched; a checkout at any other sha is a hard error
# unless --rebuild.  Secondary trees are created as detached git worktrees of
# ${TREE_BASELINE_DIR} so the pinned object store is downloaded only once and
# the pristine tree can never be dirtied by the patched build.
clone_at_sha() {
    local dest="$1" cur="" base=""
    command -v git >/dev/null 2>&1 || die "git is required to check out ${LLAMA_REPO}"
    mkdir -p -- "$(dirname -- "$dest")"

    if [[ -e "$dest" ]]; then
        if [[ ! -d "${dest}/.git" && ! -f "${dest}/.git" ]]; then
            die "${dest} exists but is not a git checkout of ${LLAMA_REPO}; remove it or point MODCHIP_BUILD_DIR elsewhere"
        fi
        cur="$(git -C "$dest" rev-parse HEAD 2>/dev/null || true)"
        if [[ "$cur" == "$LLAMA_SHA" ]]; then
            log "[i] ${dest} is already at ${LLAMA_SHA:0:9} - skipping the clone"
        elif [[ "$REBUILD" == "1" ]]; then
            log "[*] --rebuild: resetting ${dest} (${cur:-unknown sha}) to ${LLAMA_SHA:0:9}..."
            fetch_pinned_sha "$dest"
            git -C "$dest" checkout --force "$LLAMA_SHA" || die "could not check out ${LLAMA_SHA} in ${dest}"
            remove_generated_files "$dest"
        else
            die "${dest} is at ${cur:-an unreadable sha}, expected ${LLAMA_SHA}. Re-run with --rebuild to reset it, or set MODCHIP_BUILD_DIR to an empty build root."
        fi
    else
        base="$TREE_BASELINE_DIR"
        if [[ "$dest" != "$base" && -d "${base}/.git" ]] \
            && git -C "$base" rev-parse --verify "${LLAMA_SHA}^{commit}" >/dev/null 2>&1; then
            log "[*] checking out ${LLAMA_SHA:0:9} into ${dest} as a worktree of ${base}..."
            git -C "$base" worktree prune >/dev/null 2>&1 || true
            if git -C "$base" worktree add --detach "$dest" "$LLAMA_SHA" >/dev/null; then
                log "[+] ${dest} is a detached worktree of ${base} (no second download)"
            else
                log "[!] worktree checkout failed; falling back to a full clone"
                case "$dest" in
                    "${BUILD_ROOT}"/*) rm -rf -- "$dest" ;;
                    *) die "refusing to clean up ${dest}: not under BUILD_ROOT" ;;
                esac
                fresh_clone "$dest"
            fi
        else
            fresh_clone "$dest"
        fi
    fi
    printf '%s\n' "$dest"
}

fresh_clone() {
    local dest="$1"
    log "[*] cloning ${LLAMA_REPO} into ${dest} (one-time)..."
    git clone "https://github.com/${LLAMA_REPO}.git" "$dest" \
        || die "git clone of ${LLAMA_REPO} into ${dest} failed (no network?)"
    git -C "$dest" checkout --force "$LLAMA_SHA" \
        || die "could not check out ${LLAMA_SHA} in ${dest}"
}

fetch_pinned_sha() {
    local tree="$1"
    git -C "$tree" fetch --depth=1 origin "$LLAMA_SHA" >/dev/null 2>&1 \
        || git -C "$tree" fetch origin "$LLAMA_SHA" >/dev/null \
        || die "could not fetch ${LLAMA_SHA} in ${tree}"
}

# drop files a patch created (tracked edits are restored by checkout --force)
remove_generated_files() {
    local tree="$1" patch created
    for patch in "$MODCHIP_PATCH" "$SVG_PATCH"; do
        [[ -f "$patch" ]] || continue
        while read -r created; do
            [[ -n "$created" ]] && rm -f -- "${tree}/${created}"
        done < <(git apply --summary "$patch" 2>/dev/null | awk '/create mode/ {print $4}')
    done
    return 0
}

# the baseline build must come from a PRISTINE tree (§4.1 N2 acceptance)
assert_pristine() {
    local tree="$1" dirty
    dirty="$(git -C "$tree" status --porcelain 2>/dev/null || true)"
    if [[ -n "$dirty" && "$REBUILD" == "1" ]]; then
        log "[*] --rebuild: restoring ${tree} to a pristine ${LLAMA_SHA:0:9}..."
        git -C "$tree" checkout --force . || true
        remove_generated_files "$tree"
        dirty="$(git -C "$tree" status --porcelain 2>/dev/null || true)"
    fi
    if [[ -n "$dirty" ]]; then
        die "${tree} is not pristine (it carries changes from another build, e.g. scripts/build_zen5_llama.sh). The baseline binary must come from an untouched ${LLAMA_SHA:0:9}; re-run with --rebuild to reset it."
    fi
    log "[i] ${tree} is pristine at ${LLAMA_SHA:0:9}"
}

# -------------------------------------------------------------- apply_patches --
# apply_patches <tree>  — modchip v3.3 first, then the 3-hunk SVG patch.
# Already-applied patches are detected with --reverse --check and skipped.
apply_patches() {
    local tree="$1"
    if [[ "$NO_PATCH" == "1" ]]; then
        return 0
    fi
    [[ -f "$MODCHIP_PATCH" ]] || die "modchip patch missing at ${MODCHIP_PATCH}"
    if [[ ! -f "$SVG_PATCH" ]]; then
        die "SVG engine patch missing at ${SVG_PATCH}. It is written by plan step 2 (N1); until it exists only the pristine build is available: bash ${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}") --no-patch"
    fi
    apply_one "$tree" "$MODCHIP_PATCH"
    apply_one "$tree" "$SVG_PATCH"
}

apply_one() {
    local tree="$1" patch="$2" name
    name="$(basename -- "$patch")"
    if git -C "$tree" apply --reverse --check "$patch" >/dev/null 2>&1; then
        log "[i] ${name} is already applied in ${tree} - skipping"
    elif git -C "$tree" apply --check "$patch" >/dev/null 2>&1; then
        git -C "$tree" apply "$patch"
        log "[+] applied ${name} in ${tree}"
    else
        die "${name} does not apply to ${tree} (expected ${LLAMA_REPO}@${LLAMA_SHA:0:9}). Re-run with --rebuild for a clean tree."
    fi
}

# ----------------------------------------------------------------- cmake_args -
# The FULL portable AVX-512 block from scripts/build_zen5_llama.sh:152-170
# (Zen 4/5 + Ice Lake+; AVX512-BF16 and AVX-VNNI deliberately OFF) plus the
# server/curl/openssl/build-number flags N2 names.  One argument per line.
cmake_args() {
    printf '%s\n' \
        "-DGGML_NATIVE=OFF" \
        "-DGGML_OPENMP=ON" \
        "-DGGML_AVX512=ON" \
        "-DGGML_AVX512_VBMI=ON" \
        "-DGGML_AVX512_VNNI=ON" \
        "-DGGML_AVX512_BF16=OFF" \
        "-DGGML_AVX_VNNI=OFF" \
        "-DGGML_AVX2=ON" \
        "-DGGML_FMA=ON" \
        "-DGGML_F16C=ON" \
        "-DGGML_BMI2=ON" \
        "-DCMAKE_C_FLAGS=-march=skylake-avx512 -mavx512vbmi -mavx512vnni" \
        "-DCMAKE_CXX_FLAGS=-march=skylake-avx512 -mavx512vbmi -mavx512vnni" \
        "-DBUILD_SHARED_LIBS=${BUILD_SHARED_LIBS:-OFF}" \
        "-DLLAMA_BUILD_SERVER=ON" \
        "-DLLAMA_CURL=OFF" \
        "-DLLAMA_OPENSSL=OFF" \
        "-DLLAMA_BUILD_NUMBER=${LLAMA_BUILD_NUM}"
}

# ---------------------------------------------------------------------- build --
# build <target>   — configures + builds ${ACTIVE_BUILD_DIR} from ${ACTIVE_TREE}
ACTIVE_TREE=""
ACTIVE_BUILD_DIR=""
ACTIVE_FLAVOUR=""
build() {
    local target="$1" args=() gen=()
    [[ -n "$ACTIVE_TREE" && -d "$ACTIVE_TREE" ]] || die "no source tree selected (${ACTIVE_TREE})"
    [[ -n "$ACTIVE_BUILD_DIR" ]] || die "no build directory selected"
    mkdir -p -- "$ACTIVE_BUILD_DIR"
    mapfile -t args < <(cmake_args)
    if command -v ninja >/dev/null 2>&1; then
        gen=(-G Ninja)
    fi
    log "[*] configuring ${ACTIVE_BUILD_DIR} (${target})..."
    cmake -S "$ACTIVE_TREE" -B "$ACTIVE_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "${gen[@]}" "${args[@]}" \
        || die "cmake configure failed in ${ACTIVE_BUILD_DIR}"
    log "[*] building ${target} in ${ACTIVE_BUILD_DIR} (-j ${JOBS})..."
    cmake --build "$ACTIVE_BUILD_DIR" -j "$JOBS" --target "$target" \
        || die "build of ${target} failed in ${ACTIVE_BUILD_DIR} (interrupted builds resume: re-run the same command)"
}

# ------------------------------------------------------------ install_artefacts
# Copies out of the ACTIVE_BUILD_DIR into ${OUT_DIR} and prints the sha256 of
# every installed binary.  The baseline binary is only ever written by the
# baseline flavour; nothing is ever named ${FORBIDDEN_OUT}.
print_sha256() {
    local f="$1" h
    h="$(sha256sum -- "$f" | awk '{print $1}')"
    log "[+] sha256 ${h}  ${f}"
}

refuse_forbidden_name() {
    local f="$1"
    if [[ "$(basename -- "$f")" == "$FORBIDDEN_OUT" ]]; then
        die "refusing to write ${FORBIDDEN_OUT}: the chat engine is not this script's output (§2 boundary rule 5)"
    fi
}

install_artefacts() {
    local dir="$ACTIVE_BUILD_DIR" flavour="$ACTIVE_FLAVOUR" dest="" qsrc=""
    case "$flavour" in
        patched)  dest="$OUT_BIN_PATCHED" ;;
        baseline) dest="$OUT_BIN_BASELINE" ;;
        *) die "unknown build flavour '${flavour}'" ;;
    esac
    refuse_forbidden_name "$dest"
    [[ -f "${dir}/bin/llama-server" ]] || die "no llama-server in ${dir}/bin (build did not finish?)"
    mkdir -p -- "$OUT_DIR"
    log "[*] installing ${flavour} engine -> ${dest}"
    cp -f -- "${dir}/bin/llama-server" "$dest"
    chmod 0755 "$dest"
    print_sha256 "$dest"
    qsrc="${dir}/bin/llama-quantize"
    if [[ "$flavour" == "patched" ]]; then
        [[ -f "$qsrc" ]] || die "no llama-quantize in ${dir}/bin (build did not finish?)"
        refuse_forbidden_name "$OUT_QNT"
        cp -f -- "$qsrc" "$OUT_QNT"
        chmod 0755 "$OUT_QNT"
        print_sha256 "$OUT_QNT"
    else
        log "[i] the baseline llama-quantize stays in ${qsrc}: only the patched build installs ${OUT_QNT}"
    fi
}

# ----------------------------------------------------------- one flavour build -
BUILT=()
SKIPPED=()
build_flavour() {
    local flavour="$1" tree="" dir="" out=""
    case "$flavour" in
        patched)  tree="$TREE_PATCHED_DIR";  dir="$BUILD_PATCHED";  out="$OUT_BIN_PATCHED" ;;
        baseline) tree="$TREE_BASELINE_DIR"; dir="$BUILD_BASELINE"; out="$OUT_BIN_BASELINE" ;;
        *) die "unknown build flavour '${flavour}'" ;;
    esac

    if [[ -x "$out" && "$REBUILD" == "0" ]]; then
        log "[i] ${out} already exists - skipping the ${flavour} build (use --rebuild to force it)"
        SKIPPED+=("$out")
        return 0
    fi

    clone_at_sha "$tree" >/dev/null
    if [[ "$flavour" == "baseline" ]]; then
        # the baseline binary is the bake-off control: untouched ${LLAMA_SHA}
        assert_pristine "$tree"
        log "[i] baseline build: ${tree} stays pristine (no patch is applied)"
    else
        apply_patches "$tree"
    fi

    ACTIVE_TREE="$tree"
    ACTIVE_BUILD_DIR="$dir"
    ACTIVE_FLAVOUR="$flavour"
    build "llama-server"
    build "llama-quantize"
    install_artefacts
    BUILT+=("$out")
    ACTIVE_TREE=""
    ACTIVE_BUILD_DIR=""
    ACTIVE_FLAVOUR=""
}

# ------------------------------------------------------------------- next hint -
# One line, exactly the command to run next (copy-pasteable).
next_hint() {
    local engine="${SCRIPT_DIR}/build_svg_engine.sh"
    local gguf="${SCRIPT_DIR}/build_unlimited_svg_gguf.sh"
    if [[ ! -f "$SVG_PATCH" ]]; then
        log "[i] the patched engine needs ${SVG_PATCH}, which plan step 2 (N1) writes"
        printf 'NEXT: bash %s\n' "$engine"
    elif [[ ! -x "$OUT_BIN_PATCHED" ]]; then
        printf 'NEXT: bash %s\n' "$engine"
    elif [[ -f "$gguf" ]]; then
        printf 'NEXT: bash %s\n' "$gguf"
    else
        log "[i] patched engine is installed; plan step 5 (build_unlimited_svg_gguf.sh) is not in the tree yet"
        printf 'NEXT: %s --help | grep -- --mmproj\n' "$OUT_BIN_PATCHED"
    fi
}

# ----------------------------------------------------------------------- main --
if [[ "$ENV_CHECK" == "1" ]]; then
    env_rc=0
    env_check || env_rc=$?
    exit "$env_rc"
fi

require_free_space "$REQUIRED_FREE_GIB" || die "environment gate failed: not enough space to build (see --env-check)"
ensure_cmake_ninja

if [[ "$NO_PATCH" == "1" ]]; then
    log "[*] --no-patch: building the pristine engine -> ${OUT_BIN_BASELINE}"
    build_flavour "baseline"
else
    log "[*] building the patched engine -> ${OUT_BIN_PATCHED}"
    build_flavour "patched"
fi

for f in ${SKIPPED[@]+"${SKIPPED[@]}"}; do
    log "[=] skipped (already installed): $f"
done
for f in ${BUILT[@]+"${BUILT[@]}"}; do
    log "[+] installed: $f"
done
if [[ ${#BUILT[@]} -eq 0 && ${#SKIPPED[@]} -eq 0 ]]; then
    log "[!] nothing was built"
fi
next_hint
exit 0
