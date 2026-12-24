#!/usr/bin/env python3
"""release/lean.py <built tree> <package folder> [--os linux|macos|windows] -- the release, lean: what a user runs, not
what MoMoE is developed with.  Called by build-in-oven.sh, build-macos.sh and build-windows.py after the package
folder holds the tree and the engines.

1. Each engine's source hash (setup.py's *_SOURCES, from the built tree) goes into the package's RELEASE.json
   ("sources"): setup.py reads them there (source_hash), so a release's engines count as built from this source with
   the source files left out.
2. Out of the package: the engines' C++/CUDA sources (a release does not compile: AMD, Intel and cards past its list
   install from source), benchmarks and their results, the design notes, the tests, the docs (on GitHub; the five the
   server benchmark reads stay), the CI, Docker and Nix files, and the other system's launchers.  Every LICENSE /
   NOTICE / COPYING file stays.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

DROP = ["bench", "design", "tests", ".github", "release", "ref", "apps", "src", "include", "cmake", "CMakeLists.txt",
        "sycl", "metal", "Dockerfile", "docker-entrypoint.sh", ".dockerignore", "flake.nix", "flake.lock", "AGENTS.md",
        "conftest.py", "build-strata-tests.bat",
        # engine-q4: its preparation tools, data and gguf library stay (setup runs them for Qwen4 on a PC)
        "engine-q4/src", "engine-q4/tests", "engine-q4/include", "engine-q4/cmake", "engine-q4/CMakeLists.txt",
        "engine-q4/third_party/strata-ggml", "engine-q4/third_party/zstd-dec", "engine-q4/third_party/stb",
        "engine-q4/third_party/ggml", "engine-q4/third_party/sfnx", "engine-q4/third_party/libstrix",
        "engine-q4/third_party/gufo"]
CLEAR = ["third_party"]                      # its sources out, its licenses kept (setup downloads into it)
DOCS_KEPT = {"HOW_IT_WORKS.md", "DETAILS.md", "INSTALL.md", "MODELS.md", "COMMUNITY_BENCHMARKS.md"}   # strata_bench's
TEST_GLOBS = ["tools/test_*.py", "serve/test_*.py", "strata_control/test_*.py", "**/__pycache__"]
NOT_ON = {"windows": ["setup.sh", "update.sh", "bench.sh", "install-momoe.sh", "momoe"],
          "posix": ["START-HERE.bat", "SETUP.bat", "UPDATE.bat", "BENCH.bat", "momoe.bat", "install-momoe.ps1"]}


def is_license(p: Path) -> bool:
    return p.name.upper().startswith(("LICENSE", "NOTICE", "COPYING"))


def remove(path: Path, keep_licenses: bool) -> None:
    """path out of the package; with keep_licenses, the license files in it stay (and the folders that hold them)."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        if keep_licenses and any(is_license(f) for f in path.rglob("*") if f.is_file()):
            for f in sorted(path.rglob("*"), reverse=True):
                if f.is_file() and not is_license(f):
                    f.unlink()
                elif f.is_dir() and not any(f.iterdir()):
                    f.rmdir()
            return
        shutil.rmtree(path)
    elif not (keep_licenses and is_license(path)):
        path.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("package")
    ap.add_argument("--os", choices=["linux", "macos", "windows"], default="linux")
    a = ap.parse_args(argv)
    tree, pkg = Path(a.tree).resolve(), Path(a.package).resolve()
    rel = pkg / "RELEASE.json"
    if not rel.is_file():
        sys.exit(f"lean.py: {rel} is missing (the package needs its RELEASE.json first)")

    sys.path.insert(0, str(tree))
    import setup  # noqa: E402  (the built tree's: its ROOT is the tree, so the hashes are of the source built)
    sources = {"|".join(v): setup.source_hash(v) for k, v in vars(setup).items()
               if k.endswith("_SOURCES") and isinstance(v, tuple) and all(isinstance(x, str) for x in v)}
    info = json.loads(rel.read_text(encoding="utf-8"))
    info["sources"] = sources
    info["source_version"] = setup.source_version()     # (CMakeLists.txt's project version: setup's stale_binary)
    rel.write_text(json.dumps(info, indent=1), encoding="utf-8")

    before = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file())
    for d in DROP:
        remove(pkg / d, keep_licenses=True)
    for d in CLEAR:
        remove(pkg / d, keep_licenses=True)
    docs = pkg / "docs"
    if docs.is_dir():
        for f in docs.iterdir():
            if f.name not in DOCS_KEPT:
                remove(f, keep_licenses=True)
    for g in TEST_GLOBS:
        for f in list(pkg.glob(g)):
            remove(f, keep_licenses=False)
    for f in NOT_ON["windows" if a.os == "windows" else "posix"]:
        remove(pkg / f, keep_licenses=False)
    after = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file())
    print(f"==> lean: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB; {len(sources)} engine source hashes in RELEASE.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
