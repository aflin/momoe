#!/bin/sh
# build.sh <stage> -- Momoe's Linux release, built in a manylinux_2_28 + CUDA 12 or 13 "oven" (release/Dockerfile).
#
#   build.sh build        # the committed HEAD -> oven/linux-<arch>-cu<12|13>/momoe/, every engine compiled there
#   build.sh package      # that build -> dist/momoe-<version>-linux-<arch>-cu<12|13>.tar.gz
#   build.sh shell        # an interactive shell in the oven
#   build.sh save-image   # the oven image -> oven/momoe-oven-cu<12|13>-<arch>.image.tar.gz
#
#   Flags:
#      --rebuild-image <stage>   # build the oven image afresh first (after a Dockerfile edit)
#
#   Environment:
#      MOMOE_CU              the CUDA version: 13 (default) or 12; the image, the build and the file are named by it
#      MOMOE_RELEASE_ARCHS   the CUDA architectures (default: rampart-langtools' list for the CUDA version and the processor,
#                            e.g. 75-real;...;120-real;120-virtual for x86_64 and CUDA 13; design/binary-releases.md)
#      MOMOE_VERSION         the version in the file name (default: git describe)
#      JOBS                  momoe-cuda's parallel compiles (default: all cores)
#      OVEN_NETWORK          docker's network for the image build and the oven, e.g. host where containers on the
#                            default bridge cannot resolve names (mo)
#
# Only what is committed is built (git archive HEAD); a dirty tree is named, not included.  The tar.gz holds no NVIDIA
# file: setup.py finds the CUDA runtime on the PC, else installs NVIDIA's pip packages, else says what to install.

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

ARCH=$(uname -m)
CU="${MOMOE_CU:-13}"                                   # the CUDA version of the build: 12 or 13
# The architectures: rampart-langtools' lists (its docker/build-in-oven.sh), real code for each card and PTX for the
# newest (a newer card runs it once the driver compiles it); design/binary-releases.md
case "$ARCH-$CU" in
    x86_64-12)  CUDA_ARCHDIR=x86_64; ARCHS_DEFAULT="80-real;86-real;89-real;90-real;100-real;120-real;120-virtual" ;;
    x86_64-13)  CUDA_ARCHDIR=x86_64; ARCHS_DEFAULT="75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual" ;;
    aarch64-13) CUDA_ARCHDIR=sbsa;   ARCHS_DEFAULT="87-real;90-real;100-real;110-real;120-real;121-real;121-virtual" ;;
    aarch64-12) echo "no ARM CUDA 12 release (design/binary-releases.md): an ARM machine with an older driver compiles from source" >&2; exit 1 ;;
    *)          echo "no release for $ARCH with CUDA $CU (MOMOE_CU: 12 or 13)" >&2; exit 1 ;;
esac
case "$CU" in
    12) CUDA_PKGS="cuda-toolkit-12-8" ;;
    13) CUDA_PKGS="cuda-toolkit-13-0" ;;
esac
IMG="momoe-oven-cu$CU-$ARCH"
NAME="linux-$ARCH-cu$CU"
WORK="$REPO/oven/$NAME"

build_image() {
    echo "==> building the oven image '$IMG' (manylinux_2_28 + $CUDA_PKGS, $ARCH)..."
    docker build ${OVEN_NETWORK:+--network "$OVEN_NETWORK"} --build-arg ARCH="$ARCH" --build-arg CUDA_ARCHDIR="$CUDA_ARCHDIR" \
        --build-arg CUDA_PKGS="$CUDA_PKGS" -t "$IMG" "$HERE"
}
ensure_image() {
    docker image inspect "$IMG" >/dev/null 2>&1 && { echo "==> using the oven image '$IMG'"; return; }
    tar="$REPO/oven/$IMG.image.tar.gz"
    [ -f "$tar" ] && { echo "==> restoring '$IMG' from $tar"; docker load -i "$tar" && return; }
    build_image
}

# the committed tree into $WORK/momoe; files whose content did not change keep their time, so only what changed is
# compiled again (the build folders, engines and llama.cpp downloads stay)
export_source() {
    cd "$REPO"
    [ -z "$(git status --porcelain --untracked-files=no)" ] || \
        echo "==> note: uncommitted changes are not in the release (it is built from HEAD $(git rev-parse --short HEAD))"
    stage="$WORK/stage"
    rm -rf "$stage" && mkdir -p "$stage" "$WORK/momoe"
    git archive HEAD | tar -x -C "$stage"
    rsync -rlc --delete \
        --exclude '/build*/' --exclude '/engine/' --exclude '/engine-cuda12/' --exclude '/engine-dsv41/' \
        --exclude '/third_party/llama.cpp/' --exclude '/third_party/llama.cpp-vision/' --exclude '/third_party/*.zip*' \
        "$stage/" "$WORK/momoe/"
    rm -rf "$stage"
    git describe --tags --always > "$WORK/describe"
    git rev-parse HEAD > "$WORK/commit"
}

oven_run() {  # $@: the command in the oven
    docker run --rm $DOCKER_TTY ${OVEN_NETWORK:+--network "$OVEN_NETWORK"} \
        --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -e MOMOE_RELEASE_ARCHS="${MOMOE_RELEASE_ARCHS:-$ARCHS_DEFAULT}" \
        -e MOMOE_VERSION="${MOMOE_VERSION:-}" -e MOMOE_ARCH="$ARCH" -e JOBS="${JOBS:-}" \
        -v "$REPO:/momoe" -w /momoe \
        "$IMG" "$@"
}

if [ "${1:-}" = "--rebuild-image" ]; then
    shift
    build_image
fi

case "${1:-}" in
    build)
        ensure_image
        export_source
        oven_run /momoe/release/build-in-oven.sh build "$NAME" ;;
    package)
        ensure_image
        [ -f "$WORK/momoe/RELEASE.json" ] || { echo "no finished build in $WORK: run 'release/build.sh build' first" >&2; exit 1; }
        mkdir -p "$REPO/dist"
        oven_run /momoe/release/build-in-oven.sh package "$NAME" ;;
    save-image)
        docker image inspect "$IMG" >/dev/null 2>&1 || { echo "image '$IMG' is not built yet" >&2; exit 1; }
        mkdir -p "$REPO/oven"
        echo "==> saving $IMG to oven/$IMG.image.tar.gz"
        docker save "$IMG" | gzip > "$REPO/oven/$IMG.image.tar.gz" ;;
    shell)
        ensure_image
        DOCKER_TTY=-it oven_run /bin/bash ;;
    ""|-h|--help)
        sed -n '2,/^set -e/{/^set -e/!p}' "$0" | sed 's/^# \{0,1\}//' ;;
    *)
        echo "unknown stage: $1  (build | package | shell | save-image)" >&2
        exit 1 ;;
esac
