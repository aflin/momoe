#!/usr/bin/env python3
"""check_hf_pins.py: every download setup can make, asked for as setup or a downloader that follows its catalog would.
- every Hugging Face file setup's catalog names (setup.py --catalog-json: each size's files with their repository,
  pinned revision and path), at that revision, as rampart-studio's downloader does; a 404 means the pin is too old for
  the file (a size added after it) or the repository rewrote its history (the pinned commit is gone);
- every pinned revision setup and its tools know (HF_REVISIONS, the image models', mtp_fetch.py's);
- the files outside the catalog: EXTRA_FILES, Inkling's picture reader and drafter, the checkpoint shards
  mtp_fetch.py reads, the image models, the source zips (llama.cpp, stable-diffusion.cpp), the Vulkan SDK, NVIDIA's
  CUDA keyrings;
- every pip package pinned with == (requirements.txt, setup.py) on PyPI.
Needs the internet; run it before a release.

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
    print(f"{len(res)} pinned files of the catalog asked for, {len(bad)} not served")
    for (repo, rev, path), c in bad:
        fam, size = files[(repo, rev, path)]
        print(f"  {c}  {fam} {size}: {repo} at {rev[:9]}: {path}")
    return (1 if bad else 0) | others() | pip_pins()


def ask(what, url, method="HEAD"):
    try:
        urllib.request.urlopen(urllib.request.Request(url, method=method, headers={"User-Agent": "momoe-pin-check"}),
                               timeout=60).close()
        return what, 200, url
    except urllib.error.HTTPError as e:
        return what, e.code, url
    except OSError as e:
        return what, str(e)[:60], url


def others() -> int:
    """The pinned revisions and the downloads outside the catalog."""
    import importlib.util
    sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "image")]
    import qimage as QI
    import setup as S
    spec = importlib.util.spec_from_file_location("mtp_fetch", ROOT / "tools" / "mtp_fetch.py")
    MF = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(MF)
    H = "https://huggingface.co"
    revs = {**S.HF_REVISIONS, **QI.REVISIONS, "Qwen/Qwen3.8-Flash-Next": MF.PINNED_REVISION}
    checks = [(f"revision {r}@{v[:9]}", f"{H}/api/models/{r}/revision/{v}", "GET") for r, v in revs.items()]
    checks += [(f"extra file {n}", S.hf(repo) + n, "HEAD") for n, (repo, *_) in S.EXTRA_FILES.items()]
    checks += [("Inkling picture reader", S.hf(S.INKLING_VISION_REPO) + S.INKLING_VISION_FILE, "HEAD"),
               ("Inkling drafter", S.hf(S.INKLING_DRAFTER_REPO) + S.INKLING_DRAFTER_SRC, "HEAD")]
    idx = json.loads(urllib.request.urlopen(urllib.request.Request(MF.PINNED + "model.safetensors.index.json",
                                                                   headers={"User-Agent": "momoe-pin-check"}),
                                            timeout=60).read())
    checks += [(f"MTP checkpoint shard {f}", MF.PINNED + f, "HEAD")
               for f in sorted({f for t, f in idx["weight_map"].items() if "mtp" in t})]
    checks += [(f"image model {k}", QI.file_url(k), "HEAD") for k in QI.FILES]
    checks += [("stable-diffusion.cpp zip", QI.SD_CPP_ZIP, "HEAD"), ("its ggml zip", QI.SD_GGML_ZIP, "HEAD"),
               ("Vulkan SDK", QI.VULKAN_SDK_URL, "HEAD"), ("llama.cpp zip", S.LLAMA_CPP_ZIP, "HEAD"),
               ("llama.cpp zip (image encoder)",
                f"https://github.com/ggml-org/llama.cpp/archive/{S.VISION_LLAMA_COMMIT}.zip", "HEAD")]
    checks += [(f"CUDA keyring {r}", f"https://developer.download.nvidia.com/compute/cuda/repos/{r}/x86_64/"
                "cuda-keyring_1.1-1_all.deb", "HEAD") for r in ("ubuntu2204", "ubuntu2404", "debian12", "debian13")]
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda c: ask(*c), checks))
    bad = [r for r in res if r[1] != 200]
    print(f"{len(res)} pinned revisions and other downloads asked for, {len(bad)} not served")
    for what, c, url in bad:
        print(f"  {c}  {what}: {url}")
    return 1 if bad else 0


def pip_pins() -> int:
    """Every pip package pinned with == in requirements.txt and setup.py, on PyPI."""
    import re
    src = (ROOT / "requirements.txt").read_text() + (ROOT / "setup.py").read_text()
    pins = sorted(set(re.findall(r"\b([A-Za-z][A-Za-z0-9_.\-]*)==([0-9][0-9A-Za-z.\-+]*)", src)))
    res = [ask(f"pip {n}=={v}", f"https://pypi.org/pypi/{n}/{v}/json", "GET") for n, v in pins]
    bad = [r for r in res if r[1] != 200]
    print(f"{len(res)} pinned pip packages asked for on PyPI, {len(bad)} not there")
    for what, c, _ in bad:
        print(f"  {c}  {what}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
