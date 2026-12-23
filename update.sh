#!/bin/sh
# Update Momoe without starting a model: the newest code (git pull in a git clone; in a ready-made release the newest
# release, installed here by its own installer), then what a start
# would refresh - the engines compiled again where their source changed (engine/, and momoe-metal / momoe-cuda in
# build-metal/ / build-cuda/), the Python packages, each installed model's settings and draft subset. The model files are
# not touched. Start a model later with ./momoe start NAME. Options are passed on to setup.py.
cd "$(dirname "$0")" || exit 1
# all of it in a function, read before it runs: the git pull below can change this very file
main() {
  if [ -e .git ]; then
    if ! command -v git >/dev/null 2>&1; then
      echo "This folder is a git clone, but git is not installed: install it (sudo apt install git, or on a Mac"
      echo "xcode-select --install) or run \"git pull\" here yourself, then run ./update.sh again."
      exit 1
    fi
    echo "Getting the newest Momoe (git pull) ..."
    if ! git pull --ff-only; then
      echo
      echo "git pull did not succeed (the reason is above): nothing was updated. Files you changed here can stop it:"
      echo "\"git status\" lists them."
      exit 1
    fi
  elif [ -f RELEASE.json ]; then
    # a ready-made release (install-momoe.sh): the newest release installed into this folder by its own installer
    # (the models, packs, configs, logs and Python environment move into the new version), then setup's update
    cur=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' RELEASE.json | head -n 1)
    feed="${MOMOE_FEED:-https://github.com/aflin/momoe/releases/latest/download}"
    feed="${feed%/}"
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/momoe-update.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT INT TERM
    if command -v curl >/dev/null 2>&1; then get() { curl -fsSL --connect-timeout 15 -o "$2" "$1"; }
    else get() { wget -q -O "$2" "$1"; }; fi
    latest=""
    if get "$feed/install-manifest.txt" "$tmp/manifest" 2>/dev/null; then
      latest=$(awk '{print $2}' "$tmp/manifest" | sed -n 's/^momoe-\([^-]*\)-.*/\1/p' | head -n 1)
    fi
    if [ -z "$latest" ]; then
      echo "Could not read the newest release's version (no network?): checking this copy's settings only."
    elif [ "$latest" = "$cur" ]; then
      echo "MoMoE $cur is the newest release."
    else
      echo "MoMoE $latest is out (this is $cur): installing it into $(pwd) ..."
      if ./momoe status 2>/dev/null | grep -q "^State: *ready"; then
        echo "Stopping the model that is running (start it again afterwards with ./momoe start NAME) ..."
        ./momoe stop || exit 1
      fi
      get "$feed/install-momoe.sh" "$tmp/install.sh" 2>/dev/null || cp install-momoe.sh "$tmp/install.sh"
      here=$(pwd)
      MOMOE_DIR="$here" MOMOE_NO_SETUP=1 MOMOE_FEED="$feed" sh "$tmp/install.sh" || exit 1
      cd "$here" || exit 1                               # (the folder is the new version's now)
    fi
  else
    echo "This copy of Momoe was not made with git, so it cannot fetch new files itself. Download the newest one:"
    echo "  https://github.com/aflin/momoe/archive/refs/heads/main.zip"
    echo "unzip it anywhere and run ./momoe setup in it: it finds the model files this copy uses (its data folder is"
    echo "recorded in ~/.config/momoe) and sets itself up the same way - nothing big is downloaded again."
    echo "Checking this copy's engines and settings meanwhile ..."
  fi
  exec sh ./setup.sh --update "$@"
}
main "$@"
