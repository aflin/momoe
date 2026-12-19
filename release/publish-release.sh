#!/bin/sh
# publish-release.sh <version> [--publish] -- a GitHub release of MoMoE from the builds in dist/.
#
#   release/publish-release.sh v0.3.0             # check everything and say what would be published (nothing is sent)
#   release/publish-release.sh v0.3.0 --publish   # push the tag and create the release with its files (public)
#
# Before it: tag main's commit (git tag v0.3.0), build every Linux file from that commit with MOMOE_VERSION=v0.3.0
# (MOMOE_CU=13 and 12 for x86_64 here; MOMOE_CU=13 for aarch64 on an ARM machine, its dist/ files copied into this dist/). The release
# holds the three tar.gz files, their .sha256 files, install-manifest.txt (every .sha256 line: the installer picks its
# file and checks it from there) and install-momoe.sh, so that
#     curl -fsSL https://github.com/aflin/momoe/releases/latest/download/install-momoe.sh | sh
# installs it. design/binary-releases.md has the plan. Needs gh (GitHub's command line), logged in.
set -eu

VERSION="${1:?usage: publish-release.sh <version> [--publish]}"
MODE="${2:-}"
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
DIST="$REPO/dist"
BUILDS="linux-x86_64-cu13 linux-x86_64-cu12 linux-aarch64-cu13"   # (no ARM CUDA 12: design/binary-releases.md)

die() { printf 'publish-release: %s\n' "$*" >&2; exit 1; }
cd "$REPO"

# ---- the tag: on main's commit, the one the files were built from
git rev-parse -q --verify "refs/tags/$VERSION" >/dev/null || die "there is no tag $VERSION: tag the commit first (git tag $VERSION)"
commit=$(git rev-list -n 1 "$VERSION")
git merge-base --is-ancestor "$commit" origin/main 2>/dev/null || git merge-base --is-ancestor "$commit" main || \
    die "$VERSION ($commit) is not on main"

# ---- the files: one per build, built from that commit, each matching its .sha256
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT INT TERM
: > "$work/install-manifest.txt"
files=""
for b in $BUILDS; do
    f="momoe-$VERSION-$b.tar.gz"
    [ -f "$DIST/$f" ] || die "missing $DIST/$f (build it with MOMOE_VERSION=$VERSION)"
    [ -f "$DIST/$f.sha256" ] || die "missing $DIST/$f.sha256"
    (cd "$DIST" && sha256sum -c --quiet "$f.sha256") || die "$f does not match its .sha256"
    built=$(tar -xzOf "$DIST/$f" "momoe-$VERSION/RELEASE.json" | sed -n 's/.*"commit": *"\([0-9a-f]*\)".*/\1/p')
    [ "$built" = "$commit" ] || die "$f was built from ${built:-an unknown commit}, not $VERSION ($commit)"
    size=$(stat -c %s "$DIST/$f")
    [ "$size" -lt 2000000000 ] || die "$f is $size bytes: GitHub takes files under 2 GB (design/binary-releases.md: split it)"
    cat "$DIST/$f.sha256" >> "$work/install-manifest.txt"
    files="$files $DIST/$f $DIST/$f.sha256"
    printf '  %-48s %6d MB  ok\n' "$f" $((size / 1000000))
done
cp "$REPO/install-momoe.sh" "$work/install-momoe.sh"
sh -n "$work/install-momoe.sh" || die "install-momoe.sh does not parse"

notes="$work/notes.md"
cat > "$notes" <<EOF
MoMoE $VERSION: ready-made builds for Linux with an NVIDIA card (nothing to compile).

Install or update:

    curl -fsSL https://github.com/aflin/momoe/releases/latest/download/install-momoe.sh | sh

The installer picks the CUDA 13 build with NVIDIA driver 580 or newer, else the CUDA 12 build, checks its SHA-256 and
runs setup. Builds: Linux x86-64 (CUDA 12.8 and 13.0) and ARM64 (CUDA 13.0: DGX Spark, GH200, GB200, Jetson Orin
and Thor with a CUDA 13 driver), glibc 2.28 or newer.
Other systems: clone the repository and run ./setup.sh (Linux, macOS) or START-HERE.bat (Windows).
EOF

if [ "$MODE" != "--publish" ]; then
    echo "dry run: would push tag $VERSION ($commit) and create the release with:"
    for f in $files "$work/install-manifest.txt" "$work/install-momoe.sh"; do echo "    $(basename "$f")"; done
    echo "run it again with --publish to do it"
    exit 0
fi
command -v gh >/dev/null 2>&1 || die "gh (GitHub's command line) is not installed"
git push origin "refs/tags/$VERSION"
# shellcheck disable=SC2086  # ($files: one argument per file, split on purpose)
gh release create "$VERSION" --title "MoMoE $VERSION" --notes-file "$notes" --verify-tag \
    $files "$work/install-manifest.txt" "$work/install-momoe.sh"
echo "published: https://github.com/aflin/momoe/releases/tag/$VERSION"
