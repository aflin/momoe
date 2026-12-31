#!/usr/bin/env python3
"""The files any MoMoE commit has pinned (name, size, SHA-256), so that an upgrade never refuses, deletes or
downloads again a file an earlier version installed: setup reads data/released_files.json and takes every version
in it that no family pins now as an earlier version of that file (setup.py PREVIOUS_FILES).

    python tools/released_files.py            # every commit of main that changed setup.py -> data/released_files.json
    python tools/released_files.py --check    # exit 1 if a file pinned now is missing from it (release/publish-release.sh)

Each commit's setup.py is imported in a scratch folder (tools/released_files_scan.py) and every (name, size, sha)
found in its module-level values is kept, with the releases (momoe-* tags) that had it."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "released_files.json"
SCAN = ROOT / "tools" / "released_files_scan.py"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def scan(tree: Path) -> list[dict]:
    r = subprocess.run([sys.executable, str(SCAN), str(tree)], cwd=tempfile.gettempdir(), capture_output=True,
                       text=True, timeout=180)
    return [json.loads(x) for x in r.stdout.splitlines() if x.strip()]


def scan_commit(c: str, tmp: Path) -> list[dict]:
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (tmp / "setup.py").write_text(git("show", f"{c}:setup.py"), encoding="utf-8")
    for d in ("strata_control", "serve", "tools"):
        a = subprocess.run(["git", "archive", c, d], cwd=ROOT, capture_output=True)
        if a.returncode == 0:
            subprocess.run(["tar", "-x", "-C", str(tmp)], input=a.stdout, capture_output=True)
    return scan(tmp)


def offered_now() -> set:
    """(name, bytes, sha) of every file setup offers for download now: the catalog's (momoe models --json, every
    family), the files an earlier version is not."""
    code = ("import json, sys; sys.path.insert(0, '.'); import setup; d = setup.catalog_json(None, True); "
            "print(json.dumps([[x['name'], x['bytes'], x['sha256']] for f in d['families'] for z in f['sizes'] "
            "for x in z['files'] if x.get('sha256')]))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    return {tuple(x) for x in json.loads(r.stdout.splitlines()[-1])}


def build() -> dict:
    files: dict[tuple, set] = {}
    tags = {}
    for t in git("tag", "-l", "momoe-*").split():
        tags.setdefault(git("rev-list", "-n", "1", t).strip(), []).append(t)
    commits = git("log", "--format=%H", "main", "--", "setup.py").split()
    with tempfile.TemporaryDirectory() as d:
        for i, c in enumerate(commits):
            for f in scan_commit(c, Path(d) / "tree"):
                files.setdefault((f["name"], f["size"], f["sha256"]), set())
            if (i + 1) % 50 == 0 or i + 1 == len(commits):
                print(f"{i + 1} of {len(commits)} commits", file=sys.stderr, flush=True)
        for c, ts in tags.items():                           # (a release's own commit, whatever touched setup.py)
            for f in scan_commit(c, Path(d) / "tree"):
                files.setdefault((f["name"], f["size"], f["sha256"]), set()).update(ts)
        for f in scan(ROOT):                                 # (the working tree's pins too)
            files.setdefault((f["name"], f["size"], f["sha256"]), set())
    print(file=sys.stderr)
    now = offered_now()
    out: dict[str, list] = {}
    for (n, s, h), ts in sorted(files.items()):
        out.setdefault(n, []).append({"bytes": s, "sha256": h, "offered_now": (n, s, h) in now,
                                      "releases": sorted(ts, key=lambda t: [int(x) for x in t[6:].split(".")])})
    return {"schema": 1, "about": "every file a MoMoE commit has pinned (tools/released_files.py)", "files": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only check that every file pinned now is in the record")
    a = ap.parse_args()
    if a.check:
        have = json.loads(OUT.read_text(encoding="utf-8"))["files"]
        missing = [f for f in scan(ROOT) if not any(v["bytes"] == f["size"] and v["sha256"] == f["sha256"]
                                                    for v in have.get(f["name"], ()))]
        for f in missing:
            print(f"not in {OUT.name}: {f['name']} ({f['size']:,} bytes, {f['sha256'][:12]})")
        if missing:
            print("run: python tools/released_files.py (and commit data/released_files.json)")
        return 1 if missing else 0
    doc = build()
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    n = sum(len(v) for v in doc["files"].values())
    print(f"{OUT}: {len(doc['files'])} names, {n} versions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
