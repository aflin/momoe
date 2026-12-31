#!/bin/sh
# publish-release.sh <tag> [--publish] -- a GitHub release of MoMoE from the builds in dist/.
#
#   release/publish-release.sh momoe-0.1.0             # check everything and say what would be published (nothing sent)
#   release/publish-release.sh momoe-0.1.0 --publish   # push the tag and create the release with its files (public)
#
# MoMoE's tags are momoe-<version>: the v0.x.y tags in a clone are upstream Strata's (fetched from it), so a plain
# v0.1.0 would be theirs.  The files carry the version alone (momoe-0.1.0-linux-x86_64-cu13.tar.gz).
#
# Before it: tag main's commit (git tag momoe-0.1.0) and build every file from that commit with MOMOE_VERSION=0.1.0: Linux
# x86_64 with MOMOE_CU=13 and 12 (release/build.sh), Linux aarch64 with MOMOE_CU=13 on an ARM machine, macOS with
# release/build-macos.sh on a Mac, Windows with MOMOE_CU=13 and 12 (release/build-windows.py); copy them all into this
# dist/ (from Windows: scp -O). The release holds the six files, their .sha256 files, install-manifest.txt (every
# .sha256 line: the installers pick their file and check it from there), install-momoe.sh and install-momoe.ps1, so that
#     curl -fsSL https://rampart.dev/install-momoe.sh | sh          (Linux, macOS)
#     irm https://rampart.dev/install-momoe.ps1 | iex               (Windows)
# install it (rampart.dev's copies of the two scripts are the repository's; they download from the latest release).
# design/binary-releases.md has the plan. Needs gh (GitHub's command line), logged in, and python3.
set -eu

TAG="${1:?usage: publish-release.sh <tag, e.g. momoe-0.1.0> [--publish]}"
case "$TAG" in momoe-[0-9]*) ;; *) echo "publish-release: the tag is momoe-<version> (e.g. momoe-0.1.0), not $TAG" >&2; exit 1 ;; esac
VERSION="${TAG#momoe-}"
MODE="${2:-}"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
DIST="$REPO/dist"
BUILDS="linux-x86_64-cu13.tar.gz linux-x86_64-cu12.tar.gz linux-aarch64-cu13.tar.gz macos12-arm64.tar.gz
        windows-x86_64-cu13.zip windows-x86_64-cu12.zip"          # (no ARM CUDA 12: design/binary-releases.md)

die() { printf 'publish-release: %s\n' "$*" >&2; exit 1; }
cd "$REPO"

# ---- the tag: on main's commit, the one the files were built from
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null || die "there is no tag $TAG: tag the commit first (git tag $TAG)"
commit=$(git rev-list -n 1 "$TAG")
git merge-base --is-ancestor "$commit" origin/main 2>/dev/null || git merge-base --is-ancestor "$commit" main || \
    die "$TAG ($commit) is not on main"

# ---- upgrades: every file the tag's setup pins is in its record of released files (data/released_files.json), so
# a version that changed a pin still takes the earlier file where a user already has it (tools/released_files.py)
chk=$(mktemp -d)
git archive "$commit" setup.py tools data strata_control serve | tar -x -C "$chk" || die "cannot unpack $TAG to check it"
(cd "$chk" && "${PYTHON:-python3}" tools/released_files.py --check) || \
    { rm -rf "$chk"; die "$TAG pins a file its data/released_files.json does not hold: run python tools/released_files.py, commit it, and tag again"; }
rm -rf "$chk"

# ---- the files: one per build, built from that commit, each matching its .sha256
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT INT TERM
: > "$work/install-manifest.txt"
files=""
for b in $BUILDS; do
    f="momoe-$VERSION-$b"
    [ -f "$DIST/$f" ] || die "missing $DIST/$f (build it with MOMOE_VERSION=$VERSION)"
    [ -f "$DIST/$f.sha256" ] || die "missing $DIST/$f.sha256"
    (cd "$DIST" && sha256sum -c --quiet "$f.sha256") || die "$f does not match its .sha256"
    built=$(python3 - "$DIST/$f" "momoe-$VERSION/RELEASE.json" <<'EOF'
import json, sys, tarfile, zipfile
path, name = sys.argv[1:]
try:
    data = zipfile.ZipFile(path).read(name) if path.endswith(".zip") else tarfile.open(path).extractfile(name).read()
    print(json.loads(data).get("commit", ""))
except Exception:
    print("")
EOF
)
    [ "$built" = "$commit" ] || die "$f was built from ${built:-an unknown commit}, not $TAG ($commit)"
    size=$(wc -c < "$DIST/$f" | tr -d ' ')
    [ "$size" -lt 2000000000 ] || die "$f is $size bytes: GitHub takes files under 2 GB (design/binary-releases.md: split it)"
    cat "$DIST/$f.sha256" >> "$work/install-manifest.txt"
    files="$files $DIST/$f $DIST/$f.sha256"
    printf '  %-48s %6d MB  ok\n' "$f" $((size / 1000000))
done
cp "$REPO/install-momoe.sh" "$REPO/install-momoe.ps1" "$work/"
sh -n "$work/install-momoe.sh" || die "install-momoe.sh does not parse"

notes="$work/notes.md"
cat > "$notes" <<EOF
MoMoE $VERSION: ready-made builds (nothing to compile) for Linux and Windows with an NVIDIA card, and for Apple
Silicon Macs.

Install or update, on Linux or a Mac:

    curl -fsSL https://rampart.dev/install-momoe.sh | sh

On Windows, in PowerShell:

    irm https://rampart.dev/install-momoe.ps1 | iex

The installer picks the CUDA 13 build with NVIDIA driver 580 or newer, else the CUDA 12 build, checks its SHA-256 and
runs setup. Builds: Linux x86-64 (CUDA 12.8 and 13.0, glibc 2.28 or newer), Linux ARM64 (CUDA 13.0: DGX Spark, GH200,
GB200, Jetson Orin and Thor with a CUDA 13 driver), Windows x86-64 (CUDA 12.9 and 13.0), macOS 12 or newer on Apple
Silicon. Other systems or cards (AMD): clone the repository and run ./setup.sh or START-HERE.bat.

Known limits:
- macOS 12, 13 and 14 are untested (tested on macOS 15 and 27).
- On Windows, a model that does not fit on the card with momoe-cuda (for example Gemma 4 26B on a 12 GB card) runs
  several times slower than on Linux.
- RTX 50 cards with a driver older than 580 get the CUDA 12 build, which upstream Strata reports crashing on long
  prompts there (not checked by us); the installer warns.
EOF

if [ "$MODE" != "--publish" ]; then
    echo "dry run: would push tag $TAG ($commit) and create the release \"MoMoE $VERSION\" with:"
    for f in $files "$work/install-manifest.txt" "$work/install-momoe.sh" "$work/install-momoe.ps1"; do echo "    $(basename "$f")"; done
    echo "run it again with --publish to do it"
    exit 0
fi
command -v gh >/dev/null 2>&1 || die "gh (GitHub's command line) is not installed"
git push origin "refs/tags/$TAG"
# shellcheck disable=SC2086  # ($files: one argument per file, split on purpose)
gh release create "$TAG" --title "MoMoE $VERSION" --notes-file "$notes" --verify-tag \
    $files "$work/install-manifest.txt" "$work/install-momoe.sh" "$work/install-momoe.ps1"
echo "published: https://github.com/aflin/momoe/releases/tag/$TAG"
