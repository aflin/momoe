#!/usr/bin/env python3
"""check_hf_pins.py: every Hugging Face file setup's catalog names (setup.py --catalog-json: each size's files with
their repository, pinned revision and path) is asked for at that revision, as a downloader that follows the catalog
does (rampart-studio's).  A 404 there means the pin is too old for the file (a size added after it) or the repository
rewrote its history (the pinned commit is gone).  Needs the internet; run it before a release.

    python tools/check_hf_pins.py             (exit 1 when a file is not served)
"""
import concurrent.futures as cf
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    out = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--catalog-json"], capture_output=True, text=True,
                         timeout=600)
    files = {}
    for fam in json.loads(out.stdout)["families"]:
        for size in fam.get("sizes") or []:
            for f in size.get("files") or []:
                if f.get("repo") and f.get("revision") and f.get("path"):
                    files.setdefault((f["repo"], f["revision"], f["path"]), (fam["id"], size["id"]))

    def head(k):
        repo, rev, path = k
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "momoe-pin-check"})
            urllib.request.urlopen(req, timeout=60).close()
            return k, 200
        except urllib.error.HTTPError as e:
            return k, e.code
        except OSError as e:
            return k, str(e)[:60]

    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(head, files))
    bad = sorted((k, c) for k, c in res if c != 200)
    print(f"{len(res)} pinned files asked for, {len(bad)} not served")
    for (repo, rev, path), c in bad:
        fam, size = files[(repo, rev, path)]
        print(f"  {c}  {fam} {size}: {repo} at {rev[:9]}: {path}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
