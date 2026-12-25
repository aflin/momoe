#!/bin/sh
# MoMoE: one-line installer for Linux with an NVIDIA graphics card (x86-64, or ARM64: DGX Spark, GH200, Jetson Orin)
# and for Apple Silicon Macs (macOS 12 or newer). On Windows: install-momoe.ps1.
#
#     curl -fsSL https://rampart.dev/install-momoe.sh | sh
#
# What it does, in order (and nothing else):
#   1. finds out which computer this is (processor, graphics card, driver) to pick the right download: on Linux the
#      CUDA 13 build with driver 580 or newer, the CUDA 12 build with an older one (x86-64 only; an ARM machine needs
#      driver 580); on a Mac the one macOS build;
#   2. downloads that file from the release (its name and SHA-256 are in the release's install-manifest.txt) and checks it;
#   3. unpacks it into ~/momoe (MOMOE_DIR to choose another folder). A MoMoE installed there before by this script is
#      updated: the new version is unpacked beside it and your models, packs, configs, logs and Python environment
#      are moved into it; the previous version's folder stays as ~/momoe.previous until you remove it.  Its
#      ./update.sh does the same for the newest release;
#   4. runs MoMoE's setup (./momoe setup), which asks which model to install. MOMOE_NO_SETUP=1 skips it.
#
# Nothing needs administrator rights and nothing is written outside that folder, except what setup itself does (its
# settings in ~/.config/momoe, and NVIDIA's CUDA libraries in its Python environment when the PC has none; on a Mac,
# Python when it has none, as ./setup.sh does).
#
# Settings (all optional): MOMOE_DIR (default ~/momoe), MOMOE_CUDA (12 or 13: overrides the choice from the driver),
# MOMOE_NO_SETUP=1, MOMOE_SETUP_ARGS (options for setup, e.g. "--family ornith --yes"), MOMOE_FEED (the release
# folder's address; default GitHub's latest release of aflin/momoe).
set -eu

FEED="${MOMOE_FEED:-https://github.com/aflin/momoe/releases/latest/download}"
FEED="${FEED%/}"
DIR="${MOMOE_DIR:-$HOME/momoe}"
DIR="${DIR%/}"

say() { printf '%s\n' "$*"; }
warn() { printf '\n  !! %s\n\n' "$*" >&2; }
die() { printf 'momoe installer: %s\n' "$*" >&2; exit 1; }

# Everything below is one function, called on the last line: a download that stops half-way runs nothing.
main() {
  # ---- tools
  if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fSL --connect-timeout 15 --speed-limit 1 --speed-time 60 --retry 1 --retry-delay 2 ${2:+-o "$2"} "$1"; }
  elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -q --show-progress --connect-timeout=15 --read-timeout=60 --tries=2 -O "${2:--}" "$1"; }
  else
    die "neither curl nor wget is installed, so nothing can be downloaded. Install one (for example: sudo apt install curl) and run this again."
  fi
  if command -v sha256sum >/dev/null 2>&1; then sha256() { sha256sum "$1" | cut -d' ' -f1; }
  elif command -v shasum >/dev/null 2>&1; then sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
  else die "sha256sum is missing, so the download cannot be checked. Install coreutils and run this again."; fi
  command -v tar >/dev/null 2>&1 || die "tar is not installed; install it and run this again."

  # ---- 1. this computer
  os=$(uname -s); arch=$(uname -m)
  if [ "$os" = Darwin ]; then
    [ "$arch" = arm64 ] || die "MoMoE on a Mac needs Apple Silicon (M1 or newer); this Mac has an Intel processor."
    macos=$(sw_vers -productVersion); mmajor=${macos%%.*}
    [ "$mmajor" -ge 12 ] || die "MoMoE's Mac build needs macOS 12 or newer (this Mac has $macos). Clone https://github.com/aflin/momoe and run ./setup.sh to compile it here."
    say "This computer: macOS $macos, $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon'), $(($(sysctl -n hw.memsize) / 1073741824)) GB"
    want="macos12-arm64.tar.gz"; what="macOS"
  else
  [ "$os" = Linux ] || die "this installer is for Linux and macOS. On Windows, open PowerShell and run: irm https://rampart.dev/install-momoe.ps1 | iex"
  case "$arch" in
    x86_64|aarch64) ;;
    arm64) arch=aarch64 ;;
    *) die "there is no ready-made MoMoE for this processor ($arch). Clone https://github.com/aflin/momoe and run ./setup.sh (it compiles)." ;;
  esac
  command -v nvidia-smi >/dev/null 2>&1 || die "no NVIDIA driver was found (nvidia-smi). MoMoE's ready-made Linux build needs an NVIDIA card and its driver. For an AMD card, clone https://github.com/aflin/momoe and run ./setup.sh (it compiles)."
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ')
  caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -n | tr '\n' ' ')
  [ -n "$driver" ] || die "nvidia-smi gave no driver version; is the NVIDIA driver working? (run nvidia-smi to see)"
  major=${driver%%.*}
  newest=0; oldest=999
  for c in $caps; do [ "$c" -gt "$newest" ] && newest=$c; [ "$c" -lt "$oldest" ] && oldest=$c; done
  say "This computer: Linux $arch, NVIDIA driver $driver, cards: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd, -)"

  cu="${MOMOE_CUDA:-}"
  if [ -z "$cu" ]; then
    if [ "$major" -ge 580 ]; then cu=13; else cu=12; fi
  fi
  case "$cu" in 12|13) ;; *) die "MOMOE_CUDA is 12 or 13 (it is '$cu')";; esac
  if [ "$cu" = 12 ] && [ "$arch" = aarch64 ]; then
    die "there is no ready-made ARM build for driver $driver (the ARM build needs NVIDIA driver 580 or newer, CUDA 13). Update the driver, or clone https://github.com/aflin/momoe and run ./setup.sh (it compiles for this machine)."
  fi
  if [ "$cu" = 12 ] && [ "$major" -lt 570 ]; then
    die "driver $driver is too old: MoMoE's builds need NVIDIA driver 570 or newer (580 or newer for the CUDA 13 build). Update the driver and run this again."
  fi
  if [ "$cu" = 13 ] && [ "$major" -lt 580 ]; then
    die "the CUDA 13 build needs NVIDIA driver 580 or newer (this one is $driver). Update the driver, or set MOMOE_CUDA=12."
  fi
  if [ "$oldest" -lt 75 ] || { [ "$cu" = 12 ] && [ "$oldest" -lt 80 ]; }; then
    die "a card here (compute capability ${oldest}) is not in the CUDA $cu build. $( [ "$oldest" -ge 75 ] && echo 'With driver 580 or newer the CUDA 13 build has it.' || echo 'Clone https://github.com/aflin/momoe and run ./setup.sh: it compiles an engine for older cards.')"
  fi
  if [ "$cu" = 12 ] && [ "$newest" -ge 120 ]; then
    warn "WARNING: this is an RTX 50 / Blackwell card with a driver older than 580, so it gets the CUDA 12 build.
     Upstream Strata reports that its engines built with CUDA 12.8 crashed on long prompts on these cards
     (its issues #220 and #224). We have not checked this ourselves. Updating the NVIDIA driver to 580 or
     newer gets the CUDA 13 build, which does not have this problem."
  fi
  if [ "$cu" = 12 ] && [ "$newest" -ge 100 ]; then
    warn "WARNING: Qwen4-35B-A3B on this card with the CUDA 12 build: upstream Strata reports it about 9 times
     slower than with the CUDA 13 build (we have not measured it). Driver 580 or newer gets the CUDA 13 build."
  fi
  want="linux-$arch-cu$cu.tar.gz"; what="CUDA $cu"
  fi

  # ---- 2. the download
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/momoe-install.XXXXXX")
  trap 'rm -rf "$tmp"' EXIT INT TERM
  fetch "$FEED/install-manifest.txt" "$tmp/manifest" 2>/dev/null || die "cannot read $FEED/install-manifest.txt (no network, or no release there yet)."
  line=$(grep -E "[[:space:]]momoe-[^[:space:]]*-$want\$" "$tmp/manifest" | head -n 1 || true)
  [ -n "$line" ] || die "the release has no $want. Its files: $(awk '{print $2}' "$tmp/manifest" | paste -sd' ' -)"
  sum=${line%% *}; file=${line##* }
  say "Downloading $file ..."
  fetch "$FEED/$file" "$tmp/$file" || die "the download of $file failed; run this again (it starts afresh)."
  [ "$(sha256 "$tmp/$file")" = "$sum" ] || die "$file does not match its SHA-256 in the release: not installed. Run this again."

  # ---- 3. unpack (an update keeps the models, packs, configs and logs)
  mkdir -p "$(dirname "$DIR")"
  new="$DIR.new"
  rm -rf "${new:?}" && mkdir -p "$new"
  say "Unpacking into $DIR ..."
  tar -xzf "$tmp/$file" -C "$new" --strip-components=1
  if [ -e "$DIR" ]; then
    [ -f "$DIR/RELEASE.json" ] || { rm -rf "$new"; die "$DIR exists and was not installed by this script (a git clone?): nothing was changed. Update a clone with ./update.sh, or set MOMOE_DIR to another folder."; }
    if [ -x "$DIR/momoe" ] && "$DIR/momoe" status 2>/dev/null | grep -q "^State: *ready"; then
      rm -rf "$new"; die "a model is running from $DIR: stop it first ($DIR/momoe stop) and run this again."
    fi
    for d in models packs mtp marks config logs .venv; do   # (.venv: its Python packages, NVIDIA's CUDA libraries; marks:
                                                            #  --leave-model-folder's finish marks, the SHA-256 results)
      [ -e "$DIR/$d" ] || continue
      rm -rf "${new:?}/${d:?}"
      mv "$DIR/$d" "$new/$d"
    done
    rm -rf "${DIR:?}.previous"
    mv "$DIR" "$DIR.previous"
    say "The previous version is in $DIR.previous (your models, packs and configs moved to the new one); remove it when this one works."
  fi
  mv "$new" "$DIR"
  say "MoMoE $(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$DIR/RELEASE.json" | head -n 1) is in $DIR ($what)."

  # ---- 4. setup
  if [ -n "${MOMOE_NO_SETUP:-}" ]; then
    say "Next: $DIR/momoe setup"
  elif (: < /dev/tty) 2>/dev/null; then              # (a terminal to ask on: curl | sh reads the script on stdin)
    say "Starting MoMoE's setup ..."
    # shellcheck disable=SC2086  # (MOMOE_SETUP_ARGS holds several options: split on purpose)
    "$DIR/momoe" setup ${MOMOE_SETUP_ARGS:-} < /dev/tty
  else
    say "Next (no terminal to ask questions here): $DIR/momoe setup"
  fi
}

main "$@"
