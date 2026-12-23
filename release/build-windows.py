"""build-windows.py <stage> -- Momoe's Windows release (x86-64, NVIDIA), built on a Windows PC (no Docker).

  py release\\build-windows.py build     # the committed HEAD -> oven\\windows-x86_64-cu<N>\\momoe\\, every engine compiled
  py release\\build-windows.py package   # that build -> dist\\momoe-<version>-windows-x86_64-cu<N>.zip (+ .sha256)

  Environment:
     MOMOE_CU        12 or 13 (default 13): the CUDA toolkit the engines are built with (12.9 or 13.0, as installed
                     under C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA), and the cards they are built for
     MOMOE_VERSION   the version in the file name (default: git describe)
     MOMOE_RELEASE_ARCHS  the CMake list of cards (default: rampart-langtools' list for that toolkit, as the Linux
                     oven's release/build.sh)

Needs Visual Studio's C++ tools, the CUDA toolkit, git, cmake and ninja (as setup does on a PC).  Only what is
committed is built (git archive HEAD); files whose content did not change keep their time, so a second build compiles
only what changed.  No NVIDIA file goes into the zip: setup finds the CUDA runtime on the PC or installs NVIDIA's pip
packages, as on Linux.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CU = os.environ.get("MOMOE_CU", "13")
ARCHS = {"12": "80-real;86-real;89-real;90-real;100-real;120-real;120-virtual",
         "13": "75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"}
TOOLKIT = {"12": "v12.9", "13": "v13.0"}
NAME = f"windows-x86_64-cu{CU}"
WORK = REPO / "oven" / NAME
TREE = WORK / "momoe"
# kept in the build tree between builds (setup's own build folders and downloads); never part of the source sync
KEEP_TOP = ("engine", "engine-cuda12", "engine-dsv41", ".venv", ".python")      # (engine-q4 is source)
KEEP_THIRD = ("llama.cpp",)
# what the zip holds of the build: each engine with its BUILD.json stamp, where it was built
ENGINE_FILES = ["engine/BUILD.json", "engine/momoe.exe", "engine/momoe-vision.exe", "engine/strata_kq.dll",
                "engine/BUILD-q4.json", "engine/momoe-q4.exe",
                "engine-cuda12/BUILD.json", "engine-cuda12/momoe.exe", "engine-cuda12/momoe-vision.exe",
                "engine-cuda12/strata_kq.dll",
                "engine-dsv41/BUILD.json", "engine-dsv41/strata-dsv41.exe",
                "build-cuda/BUILD.json", "build-cuda/momoe-cuda.exe",
                "build-vision-momoe/BUILD.json", "build-vision-momoe/bin/momoe-vision.exe"]


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def kept(rel: Path) -> bool:
    top = rel.parts[0]
    if top in KEEP_TOP or (top.startswith("build") and len(rel.parts) > 1):     # build*/ folders, not build-*.bat
        return True
    return top == "third_party" and len(rel.parts) > 1 and rel.parts[1].startswith(KEEP_THIRD)


def sync_source():
    """The committed tree into TREE: changed files written, removed ones deleted, the build folders left alone."""
    data = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=REPO, check=True, capture_output=True).stdout
    TREE.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar:
            rel = Path(m.name)
            if kept(rel):
                continue
            dst = TREE / rel
            if m.isdir():
                dst.mkdir(parents=True, exist_ok=True)
                continue
            seen.add(rel.as_posix())
            body = tar.extractfile(m).read() if m.isfile() else m.linkname.encode()
            if not dst.exists() or dst.read_bytes() != body:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(body)
    for p in sorted(TREE.rglob("*"), reverse=True):    # what HEAD no longer has
        rel = p.relative_to(TREE)
        if kept(rel) or rel.parts[0] == "RELEASE.json":
            continue
        if p.is_file() and rel.as_posix() not in seen:
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()


def build():
    if CU not in ARCHS:
        die(f"MOMOE_CU={CU}: 12 or 13")
    nvcc = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") / TOOLKIT[CU] / "bin" / "nvcc.exe"
    if not nvcc.exists():
        die(f"no CUDA {TOOLKIT[CU][1:]} toolkit: {nvcc}")
    if git("status", "--porcelain", "--untracked-files=no"):
        print(f"==> note: uncommitted changes are not in the release (it is built from HEAD {git('rev-parse', '--short', 'HEAD')})")
    sync_source()
    describe, commit = git("describe", "--tags", "--always"), git("rev-parse", "HEAD")
    archs = os.environ.get("MOMOE_RELEASE_ARCHS", ARCHS[CU])
    release_json = TREE / "RELEASE.json"
    release_json.unlink(missing_ok=True)
    print(f"==> {subprocess.run([str(nvcc), '--version'], capture_output=True, text=True).stdout.splitlines()[-2]}; "
          f"archs {archs}", flush=True)
    env = dict(os.environ, STRATA_RELEASE_BUILD="1", MOMOE_RELEASE_ARCHS=archs, STRATA_NVCC=str(nvcc),
               CUDA_PATH=str(nvcc.parent.parent))
    subprocess.run([sys.executable, "setup.py", "--build-release"], cwd=TREE, env=env, check=True)
    cuda = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True).stdout
    cuda = cuda.split("release ")[1].split(",")[0] if "release " in cuda else TOOLKIT[CU][1:]
    json.dump({"version": os.environ.get("MOMOE_VERSION", describe), "commit": commit, "build": NAME, "cuda": cuda,
               "archs": sorted({int(x.split("-")[0]) for x in archs.split(";") if x}), "cuda_archs": archs},
              open(release_json, "w"), indent=1)
    print(f"==> build OK: {TREE}")


def package():
    release_json = TREE / "RELEASE.json"
    if not release_json.exists():
        die(f"no finished build in {TREE}: run 'py release\\build-windows.py build' first")
    version = json.load(open(release_json))["version"]
    top = f"momoe-{version}"
    dist = REPO / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / f"{top}-{NAME}.zip"
    notices = ["# Third-party notices", "",
               "Momoe's engines in this package are compiled from Momoe's source (LICENSE, MIT) together with the code",
               "below, also MIT.  No NVIDIA file is in this package: the CUDA runtime (cudart, cuBLAS) comes from your",
               "system or from NVIDIA's pip packages, under NVIDIA's license.  The Microsoft C++ runtime the engines use",
               "is part of Windows or of the Visual C++ Redistributable."]
    for f in ["src/metal/ggml/LICENSE", "third_party/ggml/LICENSE", "third_party/project-maya/LICENSE",
              "third_party/libstrix/NOTICE.md"]:
        if (TREE / f).exists():
            notices += ["", f"## {f}", "", "```", (TREE / f).read_text(encoding="utf-8").rstrip(), "```"]
    llama = sorted(TREE.glob("third_party/llama.cpp*/LICENSE"))
    if llama:
        notices += ["", "## llama.cpp (ggml-org/llama.cpp, the image encoders and the tools)", "", "```",
                    llama[0].read_text(encoding="utf-8").rstrip(), "```"]
    # the package's files staged (the tree without its build folders, the engines, the notices), made lean
    # (release/lean.py: the engines' source hashes into RELEASE.json, the sources, benchmarks, notes, tests out), zipped
    stage = TREE.parent / "package" / top
    if stage.parent.exists():
        shutil.rmtree(stage.parent)
    for p in sorted(TREE.rglob("*")):
        rel = p.relative_to(TREE)
        if p.is_file() and not kept(rel):
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, stage / rel)
    for f in ENGINE_FILES:
        if (TREE / f).exists():
            (stage / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(TREE / f, stage / f)
    (stage / "THIRD_PARTY_NOTICES.md").write_text("\n".join(notices) + "\n", encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, str(REPO / "release" / "lean.py"), str(TREE), str(stage), "--os", "windows"], check=True)
    tmp = out.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, f"{top}/{p.relative_to(stage).as_posix()}")
    tmp.replace(out)
    shutil.rmtree(stage.parent)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (dist / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n", encoding="utf-8", newline="\n")
    print(f"{out.stat().st_size / 1e6:.1f} MB  {out}")
    print(f"==> package OK: {out}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "build":
        build()
    elif stage == "package":
        package()
    else:
        print(__doc__)
        sys.exit(0 if stage in ("", "-h", "--help") else 1)
