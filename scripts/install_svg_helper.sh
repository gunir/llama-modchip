#!/usr/bin/env bash
# ==============================================================================
# install_svg_helper.sh — Unlimited-SVG weight-channel installer (plan §4.1 N6)
# ==============================================================================
# Installs and verifies the raster->vector helper weights for the three
# channels of plan §2 boundary rule 4, with ONE destination per channel and a
# hard allow-list around it:
#
#   local   ${WORKSPACE_DIR}/models/svg    our own conversion — the ONLY
#                                          shipping channel; files are produced
#                                          by scripts/build_unlimited_svg_gguf.sh
#                                          and their pins are read from
#                                          scripts/svg_helper_manifest.json
#                                          (that script is the single writer;
#                                          this script never hard-codes them)
#   ref     ${DIST}/ref                    markldn/Unlimited-SVG-GGUF bake-off
#                                          baseline — physically unable to land
#                                          in models/svg/ (see resolve_dest)
#   oracle  ${DIST}/oracle                 Xylolabs mmproj — numeric oracle for
#                                          position-table interpolation only,
#                                          never executed
#
# resolve_dest() aborts with exit 4 when the destination is a symlink or its
# realpath escapes the channel's allow-list prefix, and — for ref/oracle write
# paths — when the destination would be visible through
# ${WORKSPACE_DIR}/models/svg (e.g. someone symlinked models/svg -> ${DIST}/ref
# and then ran a ref download: writing there WOULD put ref weights in the
# shipping directory, so we refuse instead).
#
# Usage:
#   ./scripts/install_svg_helper.sh [--channel local|ref|oracle] [--dist-only]
#                                   [--force] [--verify-only] [--print-pins [channel]]
#
#   --channel <c>        which channel to act on (default: local)
#   --dist-only          only ever touch ${DIST} (ref/oracle already do; with
#                        --channel local on a write path this is an error,
#                        because the local write path is models/svg)
#   --force              allow install_local() to overwrite a DIFFERENT file
#   --copy               copy into the runtime dir even when ${DIST} is on the same
#                        filesystem (default: hardlink, so installing 3.8 GB of
#                        already-present weights writes no bytes)
#   --verify-only        check every expected file of the channel against the
#                        pins and exit; writes nothing
#   --print-pins [c]     print the channel pins as one JSON object on stdout
#                        ({"repo":…,"rev":…,"files":[{"file":…,"bytes":…,"sha256":…}]})
#                        and exit 0; all logging goes to stderr so the stdout of
#                        this mode is machine-readable.  This is how
#                        scripts/build_unlimited_svg_gguf.sh (the manifest
#                        writer) reads the ref/oracle pins without duplicating
#                        the constants below.
#   --help, -h           this text
#
# Environment — no path is hard-coded in this file:
#   MODCHIP_SVG_DIST   dist volume for ref/oracle channels
#                      default ${NVME:-$HOME}/modchip-svg-dist
#   NVME               roomy volume mount                 default $HOME
#   WORKSPACE_DIR      modchip workspace root
#                      default: modchip's own — env, then .modchip_workspace,
#                      then ${REPO_ROOT}/workspace (MINOR 6: identical to
#                      modchip:20-27 / start_svg_server.sh / svg_helper.py,
#                      so an install always lands where the helper looks).
#                      The multi-GB local install into it is protected by the
#                      free-space gate in install_local() (MAJOR 3).
#
# Pinned artefacts (plan §1.3 F17/F19; read from the HF API at the cited revs —
# a third-party re-upload therefore fails LOUDLY here, plan §8 "Third-party
# repos re-uploaded"; the shipping channel is always local):
#   ref     markldn/Unlimited-SVG-GGUF @ f54081eec87ea8d3d93a6103e026ef5bdd2ee8f8
#           Unlimited-SVG-Q8_0.gguf        3,125,988,384 B  (F17)
#           mmproj-Unlimited-SVG-F16.gguf    825,245,696 B  (F17)
#   oracle  Xylolabs/Unlimited-SVG-GGUF @ 8c07179d6640d0fbd4c38e603d65e4a99ca2d3a2
#           mmproj-Unlimited-SVG-BF16.gguf   867,582,080 B  (F19; the bytes are
#           pinned, the sha256 was NOT published upstream — the value below is
#           the first observed hash, computed by this script's own verify())
#
# Exit codes:
#   0  everything verified / installed
#   1  usage error, download failure, missing source, refused overwrite,
#      free-space gate refused (MAJOR 3)
#   3  verification mismatch (prints file + expected/actual first 12 hex)
#   4  destination allow-list violation (symlink or realpath escape)
# ==============================================================================
set -euo pipefail

log() { printf '%s\n' "$*" >&2; }
die() { printf '[!] ERROR: %s\n' "$*" >&2; exit 1; }
die_verify() { printf '[!] VERIFY: %s\n' "$*" >&2; exit 3; }
die_dest() { printf '[!] ALLOW-LIST: %s\n' "$*" >&2; exit 4; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ----------------------------------------------------------------- constants --
HF_BASE="https://huggingface.co"
MANIFEST="${REPO_ROOT}/scripts/svg_helper_manifest.json"
MANIFEST_WRITER="scripts/build_unlimited_svg_gguf.sh"

# channel pins: one entry per file, "<name>\t<bytes>\t<sha256>"  ("" sha = size-only)
REF_REPO="markldn/Unlimited-SVG-GGUF"
REF_REV="f54081eec87ea8d3d93a6103e026ef5bdd2ee8f8"
REF_FILES=(
    "Unlimited-SVG-Q8_0.gguf	3125988384	e35778a7dd13d9cf1fa2a506e918c3d665d90226a5054f36d1a410db0dcfcaa1"
    "mmproj-Unlimited-SVG-F16.gguf	825245696	e227ad3627b131b3cf6b3a97d15135f30cacd45df3925b377bfbd15d1805f13a"
)
ORACLE_REPO="Xylolabs/Unlimited-SVG-GGUF"
ORACLE_REV="8c07179d6640d0fbd4c38e603d65e4a99ca2d3a2"
ORACLE_FILES=(
    "mmproj-Unlimited-SVG-BF16.gguf	867582080	b2dbddb377e0da59512e471fa47851b0da8a4e684be088a2079146b2527831d8"
)
# expected file names of the local channel (M5(iv) checks the manifest against
# these); bytes+sha256 come from ${MANIFEST} at runtime — never transcribed.
LOCAL_FILE_NAMES=(
    "Unlimited-SVG-Q8_0.gguf"
    "mmproj-Unlimited-SVG-2048-F16.gguf"
)

DIST="${MODCHIP_SVG_DIST:-${NVME:-$HOME}/modchip-svg-dist}"
# MINOR 6: the WORKSPACE_DIR default is intentionally modchip's own
# (env → .modchip_workspace → ${REPO_ROOT}/workspace, modchip:20-27) so that
# `install --channel local` writes exactly where svg_helper.workspace_dir()
# and start_svg_server.sh look.  The multi-GB artefact paths (DIST, and the
# builders' BUILD_ROOT) stay on ${NVME:-$HOME}; the multi-GB *install* into
# the workspace is guarded by the free-space gate in install_local() (MAJOR 3).
if [[ -z "${WORKSPACE_DIR:-}" && -f "${REPO_ROOT}/.modchip_workspace" ]]; then
    _saved_ws="$(head -n 1 "${REPO_ROOT}/.modchip_workspace" 2>/dev/null | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true)"
    [[ -n "$_saved_ws" ]] && WORKSPACE_DIR="$_saved_ws"
fi
WORKSPACE_DIR="${WORKSPACE_DIR:-${REPO_ROOT}/workspace}"

CHANNEL="local"
DIST_ONLY=0
FORCE=0
COPY_MODE=0
VERIFY_ONLY=0
PRINT_PINS=0

# active-channel globals, filled by set_channel()
CHANNEL_REPO=""
CHANNEL_REV=""
CHANNEL_FILES=()
DEST_DIR=""

usage() {
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"
}

# -------------------------------------------------------------------- flags ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --channel)
            [[ $# -ge 2 ]] || die "--channel needs one of: local|ref|oracle"
            case "$2" in
                local|ref|oracle) CHANNEL="$2" ;;
                *) die "invalid --channel '$2' (expected local|ref|oracle)" ;;
            esac
            shift 2 ;;
        --dist-only)  DIST_ONLY=1;  shift ;;
        --force)      FORCE=1;      shift ;;
        --copy)       COPY_MODE=1;  shift ;;
        --verify-only) VERIFY_ONLY=1; shift ;;
        --print-pins)
            PRINT_PINS=1
            if [[ $# -ge 2 && "$2" != -* ]]; then
                case "$2" in
                    local|ref|oracle) CHANNEL="$2"; shift ;;
                    *) die "invalid --print-pins channel '$2' (expected local|ref|oracle)" ;;
                esac
            fi
            shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf '[!] ERROR: unknown argument: %s\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done

# -------------------------------------------------------------- path helpers ---
# nearest existing ancestor, fully resolved (the target may not exist yet);
# same helpers as build_svg_engine.sh / build_unlimited_svg_gguf.sh (MAJOR 3)
existing_prefix() {
    local p="$1"
    while [[ -n "$p" && ! -e "$p" ]]; do
        p="$(dirname -- "$p")"
    done
    [[ -n "$p" ]] || p="/"
    # subshell: the cd below must not move the caller's working directory
    ( cd -- "$p" 2>/dev/null && pwd -P ) || printf '/\n'
}

# free space in GiB (one decimal) on the filesystem holding $1
free_gib_at() {
    local target avail
    target="$(existing_prefix "$1")"
    avail="$(df -Pk -- "$target" 2>/dev/null | awk 'NR==2 {print $4}')" || avail=""
    [[ -n "$avail" ]] || return 1
    awk -v k="$avail" 'BEGIN { printf "%.1f", k / 1048576 }'
}

# integer/decimal-safe ">=" for the GiB figures printed by free_gib_at
gib_ge() {
    awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'
}

inside_repo_volume() {
    local candidate abs_repo
    abs_repo="$(cd -- "$REPO_ROOT" && pwd -P)"
    candidate="$(existing_prefix "$1")"
    [[ "$candidate" == "$abs_repo" || "$candidate" == "$abs_repo"/* ]]
}

# fully resolve a path, tolerating missing trailing components (GNU realpath
# -m; python3 fallback for hosts without it)
abspath_canonical() {
    local p="$1"
    if command -v realpath >/dev/null 2>&1; then
        realpath -m -- "$p"
    else
        python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$p"
    fi
}

# ----------------------------------------------------------------- pin lookup --
set_channel() {
    local channel="$1"
    CHANNEL="$channel"
    case "$channel" in
        ref)
            CHANNEL_REPO="$REF_REPO"; CHANNEL_REV="$REF_REV"; CHANNEL_FILES=("${REF_FILES[@]}") ;;
        oracle)
            CHANNEL_REPO="$ORACLE_REPO"; CHANNEL_REV="$ORACLE_REV"; CHANNEL_FILES=("${ORACLE_FILES[@]}") ;;
        local)
            CHANNEL_REPO=""; CHANNEL_REV=""; CHANNEL_FILES=()
            load_local_pins ;;
        *) die "internal: unknown channel '$channel'" ;;
    esac
}

# channels.local.files[] of the manifest -> "<name>\t<bytes>\t<sha>" lines.
# stdlib json only (no jq).  Absent manifest: the message names its writer.
manifest_local_pins() {
    [[ -f "$MANIFEST" ]] || return 1
    python3 - "$MANIFEST" <<'PYEOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    manifest = json.load(fh)
files = manifest["channels"]["local"]["files"]
for entry in files:
    print("%s\t%d\t%s" % (entry["file"], int(entry["bytes"]), entry["sha256"]))
PYEOF
}

load_local_pins() {
    local lines entry name
    if ! lines="$(manifest_local_pins 2>/dev/null)"; then
        if [[ ! -f "$MANIFEST" ]]; then
            die_verify "manifest not found: ${MANIFEST} — the 'local' channel pins are written by ${MANIFEST_WRITER} (run it first, or use --channel ref|oracle)"
        fi
        die "cannot read channels.local.files from ${MANIFEST} (writer: ${MANIFEST_WRITER})"
    fi
    while IFS= read -r entry; do
        [[ -n "$entry" ]] && CHANNEL_FILES+=("$entry")
    done <<< "$lines"
    [[ ${#CHANNEL_FILES[@]} -gt 0 ]] || die "channels.local.files is empty in ${MANIFEST} (writer: ${MANIFEST_WRITER})"
    for name in "${LOCAL_FILE_NAMES[@]}"; do
        local found=0
        for entry in "${CHANNEL_FILES[@]}"; do
            [[ "${entry%%$'\t'*}" == "$name" ]] && found=1 && break
        done
        [[ $found -eq 1 ]] || die "manifest ${MANIFEST} has no entry for expected local file '$name' (writer: ${MANIFEST_WRITER})"
    done
}

# ------------------------------------------------------------- dest allow-list --
# Sets DEST_DIR to the canonical destination or aborts with exit 4.
resolve_dest() {
    local channel="$1" template allow_dir resolved base
    case "$channel" in
        local)  template="${WORKSPACE_DIR}/models/svg" ;;
        ref)    template="${DIST}/ref" ;;
        oracle) template="${DIST}/oracle" ;;
        *) die "internal: unknown channel '$channel'" ;;
    esac
    if [[ -L "$template" ]]; then
        die_dest "destination for channel '$channel' is a symlink: ${template} -> $(readlink -- "$template" 2>/dev/null || echo '?')"
    fi
    resolved="$(abspath_canonical "$template")"
    allow_dir="$(abspath_canonical "$(dirname -- "$template")")"
    base="$(basename -- "$template")"
    if [[ "$resolved" != "${allow_dir}/${base}" ]]; then
        die_dest "destination realpath escapes the allow-list for channel '$channel': ${resolved} (allowed: ${allow_dir}/${base})"
    fi
    DEST_DIR="$resolved"
    # Enforcement of §2 rule 4 on the WRITE paths of ref/oracle: the resolved
    # destination must never be inside (or be) the directory the helper server
    # loads shipping weights from — covers BOTH models/svg -> ${DIST}/ref and a
    # ${DIST} that resolves into models/svg.  --dist-only does not exempt this:
    # a download into ${DIST}/ref IS a write into models/svg when it is such a
    # symlink.  (verify-only writes nothing and is exempt.)
    if [[ "$channel" != "local" ]]; then
        local ws_resolved
        ws_resolved="$(abspath_canonical "${WORKSPACE_DIR}/models/svg")"
        if [[ "$DEST_DIR" == "$ws_resolved" || "$DEST_DIR" == "$ws_resolved/"* ]]; then
            die_dest "channel '$channel' destination ${DEST_DIR} is visible through ${WORKSPACE_DIR}/models/svg — only the 'local' channel may land there (remove the symlink)"
        fi
    fi
}

# -------------------------------------------------------------------- verify --
# streamed sha256 (modchip's compute_sha256 idiom)
compute_sha256() {
    local f="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$f" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -- "$f" | awk '{print $1}'
    else
        python3 - "$f" <<'PYEOF'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fp:
    for chunk in iter(lambda: fp.read(1048576), b""):
        h.update(chunk)
print(h.hexdigest())
PYEOF
    fi
}

file_bytes() {
    wc -c < "$1" | tr -d '[:space:]'
}

# quiet-able logging used by verify()
VERIFY_QUIET=0
vlog() { [[ "$VERIFY_QUIET" == 1 ]] || log "$*"; }

# verify(path, expected_bytes, expected_sha256) -> rc  (0 = matches)
verify() {
    local path="$1" expected_bytes="$2" expected_sha="$3"
    if [[ ! -f "$path" ]]; then
        vlog "[!] MISSING  ${path}"
        return 1
    fi
    local actual_bytes
    actual_bytes="$(file_bytes "$path")"
    if [[ "$actual_bytes" != "$expected_bytes" ]]; then
        vlog "[!] SIZE MISMATCH  ${path}"
        vlog "      expected bytes:  ${expected_bytes}"
        vlog "      actual bytes:    ${actual_bytes}"
        return 1
    fi
    if [[ -z "$expected_sha" ]]; then
        local observed_sha
        observed_sha="$(compute_sha256 "$path")"
        vlog "[i] UNPINNED sha256 for ${path} — size-only check; observed ${observed_sha} (pin it)"
        return 0
    fi
    local actual_sha
    actual_sha="$(compute_sha256 "$path")"
    if [[ "$actual_sha" == "$expected_sha" ]]; then
        vlog "[ok] ${path} (${actual_bytes} B, sha256 ${actual_sha:0:12}…)"
        return 0
    fi
    vlog "[!] HASH MISMATCH  ${path}"
    vlog "      expected sha256: ${expected_sha:0:12}…"
    vlog "      actual sha256:   ${actual_sha:0:12}…"
    return 1
}

# on_same_fs A B - true when both paths sit on the same mounted filesystem.
# Compares st_dev of the nearest EXISTING ancestor, because DEST_DIR may not have
# been created yet. Hardlinks are only possible in that case - and only there is
# an "install" of already-present weights genuinely free.
on_same_fs() {
    local a b d
    for d in "$1" "$2"; do
        local probe="$d"
        while [[ ! -e "$probe" && "$probe" != "/" ]]; do probe="$(dirname "$probe")"; done
        [[ -e "$probe" ]] || return 1
        local got
        got="$(stat -c %d -- "$probe" 2>/dev/null)" || return 1
        if [[ -z "${a:-}" ]]; then a="$got"; else b="$got"; fi
    done
    [[ -n "$b" && "$a" == "$b" ]]
}

# --------------------------------------------------------------------- fetch ---
fetch() {
    local entry name bytes sha target part url
    mkdir -p -- "$DEST_DIR" || die "cannot create destination: ${DEST_DIR}"
    for entry in "${CHANNEL_FILES[@]}"; do
        IFS=$'\t' read -r name bytes sha <<< "$entry"
        target="${DEST_DIR}/${name}"
        # cached? (a corrupt/stale file falls through and is re-fetched)
        if [[ -f "$target" ]]; then
            VERIFY_QUIET=1
            if verify "$target" "$bytes" "$sha"; then
                VERIFY_QUIET=0
                log "[cached] ${target}"
                continue
            fi
            VERIFY_QUIET=0
            log "[i] existing file failed verification, re-downloading: ${target}"
        fi
        url="${HF_BASE}/${CHANNEL_REPO}/resolve/${CHANNEL_REV}/${name}"
        part="${DEST_DIR}/.${name}.part"
        log "[fetch] ${url}"
        if ! curl -fL --retry 3 -o "$part" "$url"; then
            rm -f -- "$part"
            die "download failed: ${url}"
        fi
        # verify BEFORE the rename; a bad download never becomes the artefact
        if ! verify "$part" "$bytes" "$sha"; then
            rm -f -- "$part"
            die_verify "downloaded file failed verification: ${name} (channel '${CHANNEL}' from ${CHANNEL_REPO}@${CHANNEL_REV:0:12}…)"
        fi
        mv -f -- "$part" "$target"
        log "[ok] installed ${target}"
    done
}

# ------------------------------------------------------------- install local ---
# MAJOR 3: sum of the pinned `bytes` of the channel, in bytes.  The local
# channel's pins come from the manifest (load_local_pins), so this is the
# exact size the install needs — nothing estimated.
pinned_total_bytes() {
    local entry name bytes sum=0
    for entry in "${CHANNEL_FILES[@]}"; do
        IFS=$'\t' read -r name bytes _ <<< "$entry"
        [[ "$bytes" =~ ^[0-9]+$ ]] \
            || die "pinned entry for '${name}' has a non-numeric size: '${bytes}'"
        sum=$((sum + bytes))
    done
    printf '%s\n' "$sum"
}

# require_free_space <dest> <need_bytes> — the MAJOR 3 gate, same idiom as
# build_svg_engine.sh / build_unlimited_svg_gguf.sh require_free_space():
# refuse BEFORE the first write when the destination volume cannot hold the
# payload, and name the 24 G repo volume (F2b) when the destination sits on
# it.  Returns 1 (caller dies) — never writes anything.
require_free_space() {
    local dest="${1%/}" need_bytes="$2"
    local need_gib free
    need_gib="$(awk -v b="$need_bytes" 'BEGIN { printf "%.2f", b / 1073741824 }')"
    if ! free="$(free_gib_at "$dest")" || [[ -z "$free" ]]; then
        log "[!] ERROR: cannot read free space at ${dest} — refusing to start a ${need_gib} GiB install blind"
        return 1
    fi
    local note=""
    if inside_repo_volume "$dest"; then
        note=" NOTE: ${dest} is on the repo volume ${REPO_ROOT} — that is the 24 G volume of plan F2b; if this install leaves it too tight, point WORKSPACE_DIR at a roomy volume."
    fi
    if ! gib_ge "$free" "$need_gib"; then
        log "[!] ERROR: free-space gate: ${dest} has ${free} GiB free, the pinned files need ${need_gib} GiB.${note}"
        log "[!] ERROR: nothing was copied. Set WORKSPACE_DIR (or NVME) to a roomy volume and re-run."
        return 1
    fi
    log "[+] ${free} GiB free at ${dest} (>= ${need_gib} GiB of pinned bytes)"$'\n'"[i] remaining after a full install: ~$(awk -v f="$free" -v b="$need_bytes" 'BEGIN { printf "%.1f", f - b / 1073741824 }') GiB free.${note}"
    return 0
}

# Copies the locally-built channel artefacts from ${DIST} into models/svg,
# verifying at the destination after the copy.
install_local() {
    local entry name bytes sha src target rc
    local -a todo=()
    local need_bytes=0
    local bytes_left=0
    # pass 1: classify every pinned file (cached / to-copy) and total the
    # bytes that still have to be written — BEFORE anything is copied.
    for entry in "${CHANNEL_FILES[@]}"; do
        IFS=$'\t' read -r name bytes sha <<< "$entry"
        src="${DIST}/${name}"
        target="${DEST_DIR}/${name}"
        [[ -f "$src" ]] || die "local channel source missing: ${src} — it is produced by ${MANIFEST_WRITER}"
        rc=0
        if [[ -f "$target" ]]; then
            VERIFY_QUIET=1
            verify "$target" "$bytes" "$sha" || rc=$?
            VERIFY_QUIET=0
            if [[ $rc -eq 0 ]]; then
                log "[cached] ${target} (already matches pins)"
                continue
            fi
            if [[ "$FORCE" != 1 ]]; then
                verify "$target" "$bytes" "$sha" || true   # print expected/actual
                die "refusing to overwrite a DIFFERENT file: ${target} (use --force)"
            fi
            log "[i] --force: replacing ${target}"
        fi
        todo+=("$entry")
        need_bytes=$((need_bytes + bytes))
        bytes_left=$((bytes_left + bytes))
    done
    # Deciding link-vs-copy BEFORE the free-space gate matters: a link writes no
    # bytes, so requiring the full pinned size to be free would refuse an install
    # that costs nothing (and on the 24 G volume that difference is the whole
    # point of MAJOR 3). --copy forces the expensive path.
    local mode=copy
    if [[ "$COPY_MODE" == "0" ]] && on_same_fs "$DIST" "$DEST_DIR"; then
        mode=link
        log "[i] ${DIST} and ${DEST_DIR} share a filesystem: installing by hardlink (writes no bytes; --copy to force)"
    fi
    # MAJOR 3: free-space gate for exactly what is still to be written, on
    # the RESOLVED destination, before the first placement.  A fully linked run
    # needs nothing, so it is skipped with a note.
    if [[ ${#todo[@]} -gt 0 ]]; then
        log "[i] local channel pins total $(pinned_total_bytes) B; still to place: ${need_bytes} B"
        if [[ "$mode" == "link" ]]; then
            log "[i] free-space gate not applicable: nothing will be written"
        else
            require_free_space "$DEST_DIR" "$need_bytes" \
                || die "environment gate failed: not enough space for the local channel (see above)"
        fi
    fi
    # pass 2: place + verify.  A failed placement or a failed post-placement
    # verify LEAVES A DIFFERENT FILE at the target, which would make the next run
    # refuse without --force — exactly the ENOSPC fragment MAJOR 3 names. Remove it.
    #
    # The weights already exist on this volume (built into ${DIST}), so copying
    # them here duplicated 3.8 GB of bytes for no reason. When ${DIST} and the
    # destination share a filesystem the runtime path becomes a second NAME for
    # the same inode (`ln`), which costs nothing and stays byte-identical by
    # construction; otherwise it is a copy. Unlinking the target FIRST is not
    # cosmetic: `cp -f A B` where B is a hardlink of A is GNU cp's "are the same
    # file" case, and a rebuilt artefact must get a fresh inode rather than an
    # in-place write through a shared one. Verification is unchanged - it hashes
    # whatever bytes the runtime path resolves to.
    for entry in ${todo[@]+"${todo[@]}"}; do
        IFS=$'\t' read -r name bytes sha <<< "$entry"
        bytes_left=$((bytes_left - bytes))
        src="${DIST}/${name}"
        target="${DEST_DIR}/${name}"
        mkdir -p -- "$DEST_DIR" || die "cannot create destination: ${DEST_DIR}"
        rm -f -- "$target"
        if [[ "$mode" == "link" ]]; then
            if ln -- "$src" "$target"; then
                :  # no bytes written; verify below still reads the real bytes
            else
                log "[i] hardlink refused (${name}); falling back to copy"
                mode=copy
                # the gate was skipped for the link path; run it now, sized to
                # this file plus everything still queued after it
                if ! require_free_space "$DEST_DIR" "$((bytes_left + bytes))"; then
                    rm -f -- "$target"
                    die "environment gate failed after the hardlink was refused"
                fi
            fi
        fi
        if [[ "$mode" == "copy" ]] && ! cp -f -- "$src" "$target"; then
            rm -f -- "$target"
            die "copy failed: ${src} -> ${target} (partial target removed — re-run once the volume has space)"
        fi
        if ! verify "$target" "$bytes" "$sha"; then
            rm -f -- "$target"
            die_verify "post-copy verification failed: ${target} (source ${src}) — bad target removed, re-run the install"
        fi
        log "[ok] installed ${target} (${mode})"
    done
}

# ------------------------------------------------------------- verify_only() ---
verify_only() {
    local entry name bytes sha ok=0
    for entry in "${CHANNEL_FILES[@]}"; do
        IFS=$'\t' read -r name bytes sha <<< "$entry"
        verify "${DEST_DIR}/${name}" "$bytes" "$sha" || ok=1
    done
    if [[ $ok -eq 0 ]]; then
        log "[ok] channel '${CHANNEL}': all ${#CHANNEL_FILES[@]} file(s) verified in ${DEST_DIR}"
    else
        log "[!] channel '${CHANNEL}': verification FAILED in ${DEST_DIR}"
    fi
    return $ok
}

# ------------------------------------------------------------- print-pins() ---
print_pins() {
    local entry
    {
        printf '%s\n' "$CHANNEL" "$CHANNEL_REPO" "$CHANNEL_REV"
        for entry in "${CHANNEL_FILES[@]}"; do printf '%s\n' "$entry"; done
    } | python3 -c '
import json, sys
lines = sys.stdin.read().splitlines()
channel, repo, rev = lines[0], lines[1], lines[2]
files = []
for line in lines[3:]:
    name, size, digest = line.split("\t")
    files.append({"file": name, "bytes": int(size), "sha256": digest})
out = {"channel": channel, "files": files}
if repo:
    out["repo"] = repo
if rev:
    out["rev"] = rev
print(json.dumps(out, indent=None, sort_keys=False))
'
}

# --------------------------------------------------------------------- main ---
if [[ "$PRINT_PINS" == 1 ]]; then
    set_channel "$CHANNEL"
    print_pins
    exit 0
fi

set_channel "$CHANNEL"

if [[ "$VERIFY_ONLY" == 1 ]]; then
    resolve_dest "$CHANNEL"
    verify_only || exit 3
    exit 0
fi

if [[ "$DIST_ONLY" == 1 && "$CHANNEL" == "local" ]]; then
    die "--dist-only never touches models/svg, which IS the local channel's destination (use it with --channel ref|oracle)"
fi

resolve_dest "$CHANNEL"
case "$CHANNEL" in
    local)  install_local ;;
    ref|oracle) fetch ;;
esac
