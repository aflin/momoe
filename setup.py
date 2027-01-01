#!/usr/bin/env python3
"""Strata one-click setup and start (Windows and Linux, NVIDIA or AMD GPUs).

    START-HERE.bat  (Windows)   /   ./setup.sh  (Linux)      - they install Python if needed and run this file

The first time it asks four questions - which model (the original Qwen3.8-Flash-Next or the Swift 1.5 fine-tune),
which size, how much context, and whether the model should also read images - then installs everything and starts the model on http://127.0.0.1:8080 (OpenAI- and Anthropic-compatible
API; a small page there shows that it runs). Every later start skips straight to running the model: nothing that
is already downloaded, installed or prepared is done again.

What the first run does (each step is skipped when it is already done):

  1. checks your PC: NVIDIA or AMD GPU and driver, RAM, CPU, free disk space
  2. asks the questions
  3. installs the Python packages it needs into .venv (numpy, jinja2, ..., and NVIDIA's CUDA libraries)
  4. compiles the Momoe engine for your GPU, installing the build tools first if they are missing (asks first).  AMD
     (--backend hip, chosen by itself on a PC with no usable NVIDIA card): compiled here, Linux only for now
  5. downloads the model from Hugging Face (resumable), and the vision encoder if you want images
  6. prepares the model for Strata and fetches the MTP draft layer (~5 GB, from the original Qwen checkpoint)
  7. writes run-<model>.bat / run-<model>.sh and starts the model

Options: --family qwen|swift|coder|unsloth|qwen36|ornith|qwen36-bartowski|kat-coder, --model Q2_0|IQ2_XS|IQ3_XXS|IQ3_S
(qwen36: UD-IQ4_XS|UD-IQ3_S, and the other files of docs/QWEN35MOE_GGUFS.md),
--context 32768, --rope-scaling none|linear|yarn
(--rope-scale F; past the trained 262144 the setup adds yarn and the factor is the final context over 262144,
at least 1 - an explicit --rope-scaling none is refused for such a context), --vision yes|no|gpu|cpu, --port
8080, --yes (recommended
answers, no questions), --setup (install another model / change settings instead of starting), --no-start,
--host 0.0.0.0 --api-key KEY (reach it over IPv4; use --host :: for IPv6), --experimental-speed-projection on|off
(EXPERIMENTAL, off by default),
--models-dir DIR, --gguf-dir DIR (use GGUF files you already have), --check (only check this PC), --resident-budget-gib N (UD-Q4_K_XL's or UD-IQ4_XS's experts in RAM),
--kv-streaming on|off|auto.

Setup recommends, it never forces: the recommended answers are the defaults (--yes, or Enter), and a bigger choice
than it recommends - a longer context, more GPUs, a bigger RAM budget, a size it thinks will not fit - is kept, with
what it risks.  With --yes, an explicit flag (--model, --gpus, ...) is the consent to a risk setup would otherwise
stop at; --yes alone is not.
"""
from __future__ import annotations

import argparse
import calendar
import ctypes
import glob
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
# #214: every Hugging Face file comes from a fixed commit of its repository (the `sha` of
# https://huggingface.co/api/models/<repo> when this was pinned), so a checkout installs the same files on any
# day.  A revision the repository no longer has falls back to its current files, with a message (download()).
HF_REVISIONS = {
    "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF": "ed59f92082b1e93c0e96d60a8b11aab089b52f09",        # 2026-09-29
    # 2026-12-18: its IQ3_S tier (#1651) is only at this commit (at 2026-09-24's b22d729e: 404); every older file the same
    "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF": "fee88f678e715e18089c2587d20e644d33014756",
    "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF": "bba88856f8c3c0c9e40e45f82d05e228b814ac43",  # 2026-10-19 (the new expert-pruned shard 1, #3445)
    "unsloth/Qwen3.8-Flash-Next-GGUF": "38bb39ee97821de2c9009abb7e93950eec396e66",                   # 2026-09-30
    "unsloth/Qwen3.6-35B-A3B-MTP-GGUF": "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d",
    "bartowski/Ornith-1.5-35B-A3B-GGUF": "64b0493d34a5ca4c1b4ad67bb99b41d74b4f07d6",
    "ahtx/AH-Ornith-1.5-35B-A3B-Q3K-GGUF": "0518e1206903c6619b696daa87a250460f012d80",        # 2026-12-02
    "unsloth/Ornith-1.5-122B-GGUF": "3842d003341507c216295c6f28dfcd30349925c6",
    "unsloth/flint-GGUF": "9167d02e3b32c8592d94d17e2316f0be8d7caab8",
    "unsloth/Qwen4-35B-A3B-GGUF": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",   # 2026-12-28: Unsloth Dynamic v3.5 and the updated MTP layer
    "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF": "4f5a39be8f0a9e9a573ac9824251830a8f4096d9",            # 2026-12-23
    "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF": "f2d3fe3694501008786e81e5f20360cbf715496a",   # 2026-10-21
    "unsloth/gemma-4-26B-A4B-it-GGUF": "c099eb48e663fd284577b04978a94ffccb261841",                     # 2026-10-21
    "bartowski/Ling-3.0-flash-GGUF": "7e1a1243566501d52af98e9aa7a7a61986279c6d",                       # 2026-08-18
    "bartowski/Ling-3.0-flash-Sante-GGUF": "d59f495f375857452f47ee56b1b0a37f4491f93c",                 # 2026-10-25
    "bartowski/Ling-3.2-air-GGUF": "2073edb5da4296cb37b334584b858aa6141e352f",                          # 2026-11-23
    "unsloth/MiMo-V2.5-GGUF": "f7aff7868d5f79da58b505f84626d7a807393c37",                              # 2026-11-02
    "AesSedai/MiMo-V2.6-Flash-MOPD-GGUF": "b6e95d58c343b59b48a1dcbe98815d19abcae001",                  # 2026-09-29
    "unsloth/MiniMax-M3.1-Flash-GGUF": "b17b7f5459c0b8f127ea12ee774409b282521d6a",                     # 2026-11-03
    "ai-sage/GigaChat4-37B-A4B-GGUF": "67a25353c47fd2900865916af388a0cc6ff94699",                      # 2026-11-20
    "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF": "230bd63684ec5070de38c6feecec8ce2767de429",
    "peasantsmith/Hy4-Flash-Maya-GGUF": "61b46da72d98a5227bfb5fd41505d4ca337af1d3",                    # Project Maya's
    "AngelSlim/Hy4-flash-GGUF": "c50d4dd30be42f2b91138e5731de0e2f32ad56b2",   # (its Q4_K_M_MTP_Q8_0: Hy4's MTP block)
    "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF": "5c2410d71524f4f72b023ce8daf7a80528226d5f",   # its mmproj (images)
    "Myric/KAT-Coder-V2.5-Dev-MTP-APEX-GGUF": "e4ae9970325413d582ba2c294122fc5567ec1dd7",
    "unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF": "34841e360524d421c564cc3ed247aa04a865473b",   # 2026-10-16
    "unsloth/GLM-5.3-Flash-GGUF": "a38483c8cd5df544f53d70fb281afe97369d5ab6",   # 2026-10-17
    "unsloth/LFM2.5-24B-A2B-GGUF": "aacc77834f6aa568c93b4dbd6d295059736be98c",  # 2026-10-20 (faa77113 is gone; the same files)
    "unsloth/LFM2.5-8B-A1B-GGUF": "37563684c4a625e9958906fd924e15095cf9c896",
    "unsloth/DeepSeek-V4.1-Flash-1017-GGUF": "f924b94f19c1fea02c06a65c8475b0a45e2b88b1",             # 2026-10-20 (upstream's port reference)
    "unsloth/Inkling-2-Mini-GGUF": "8078d149286eec7193795413b9e0643da6d11fa1",                       # 2026-11-23 (every GGUF re-uploaded)
    "strata-engine/Inkling-2-Mini-Strata": "5623ceb47d7a01db827460ce1c23e7818a75661b",               # 2026-11-26 (upstream's picture reader file)
    "incoai/Inkling-2-Mini-DFlash2": "4f9088ea66c21f2b99ed657d1941c306b03e84d2",                     # its DFlash 2 drafter
    # 2026-12-27: the repository's history was rewritten that day; 2026-10-24's cb02422c (the four-shard sets) is gone.
    # What it holds is the six-shard layout of 2026-10-27 (DSV41_ISTA6_FILES, every file the same) and the converted Engram
    "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF": "5e042f7dedce05f1e0acc940ada7a72e4d100ea9",
    "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF": "02631ea947c2548e52b520d72a8fe63d43804bf5",    # 2026-12-22 (the first and only commit with the sets)
}


HF_DEFAULT = "https://huggingface.co"


def hf_endpoint() -> str:
    """#495: the Hugging Face host - HF_ENDPOINT as huggingface_hub reads it (a mirror, e.g. https://hf-mirror.com),
    else huggingface.co.  The pinned revisions and the SHA-256 checks are the same whichever host serves the files."""
    return (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or HF_DEFAULT


def hf(repo: str) -> str:
    """The download folder of a Hugging Face repository at its pinned revision."""
    return f"{hf_endpoint()}/{repo}/resolve/{HF_REVISIONS[repo]}/"


def hf_unpinned(url: str) -> str:
    """The same file at the repository's current revision (main)."""
    return re.sub(r"^(https?://[^/]+/.+?/resolve/)[0-9a-f]{40}/", r"\1main/", url, count=1)


# ModelScope (www.modelscope.cn) hosts every repository above under the same name, with the same file paths and
# sizes, and is reachable from mainland China where huggingface.co often is not.  It serves a repository's current
# files (no pinned revision), so a file from it is checked against the SHA-256 ModelScope publishes for it, and the
# MTP tensors against the pinned checkpoint's own hashes (tools/mtp_fetch.py).
# --source / STRATA_SOURCE: huggingface (what auto means), or modelscope: only when asked for (a different host
# serving current files, not our pinned revision: setup never switches to it by itself, it recommends it, #908).
MS_DEFAULT = "https://www.modelscope.cn"
SOURCES = ("auto", "modelscope", "huggingface")
HF_FILE = re.compile(r"^https?://[^/]+/(?P<repo>[^/]+/[^/]+)/resolve/[^/]+/(?P<path>.+)$")
_sources = {}                                      # model_source()'s answer per (STRATA_SOURCE, HF_ENDPOINT, host)
_ms_files = {}


def ms_endpoint() -> str:
    return (os.environ.get("MODELSCOPE_ENDPOINT") or "").strip().rstrip("/") or MS_DEFAULT


def reachable(url: str, timeout: float = 5.0) -> bool:
    """Whether `url` answers a HEAD request with success (2xx, after redirects) within `timeout` seconds."""
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "strata-setup"}),
                               timeout=timeout).close()
        return True
    except OSError:                                    # HTTPError too: an error page is not the file
        return False


def model_source() -> str:
    """"modelscope" or "huggingface".  ModelScope only when --source modelscope / STRATA_SOURCE=modelscope asks for it;
    everything else (auto, a HF_ENDPOINT mirror chosen on purpose, #495) is Hugging Face.  Setup does not switch hosts
    by itself (#908): ModelScope serves a repository's current files, not our pinned revision."""
    want = (os.environ.get("STRATA_SOURCE") or "auto").strip().lower()
    key = (want, os.environ.get("HF_ENDPOINT") or "", ms_endpoint())
    if key not in _sources:
        _sources[key] = "modelscope" if want in ("ms", "modelscope") else "huggingface"
    return _sources[key]


def source_hint(url: str) -> str:
    """The recommendation that goes with a failed download from Hugging Face: ModelScope, by an explicit choice."""
    if "huggingface" in url or "hf-mirror" in url:
        return ("; if huggingface.co does not reach you (mainland China), the same files are on ModelScope: run setup "
                "with --source modelscope (docs/INSTALL.md)")
    return ""


def ms_file(url: str):
    """(repo, path) when `url` is a Hugging Face file of a repository setup knows (HF_REVISIONS), else None."""
    m = HF_FILE.match(url)
    if m is None or m.group("repo") not in HF_REVISIONS:
        return None
    return m.group("repo"), m.group("path")


def ms_url(repo: str, path: str) -> str:
    return f"{ms_endpoint()}/models/{repo}/resolve/master/{path}"


def ms_meta(repo: str, path: str):
    """(size, sha256) ModelScope publishes for a file, or None when it cannot be asked."""
    if repo not in _ms_files:
        try:
            api = f"{ms_endpoint()}/api/v1/models/{repo}/repo/files?Recursive=true"
            with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "strata-setup"}),
                                        timeout=60) as r:
                files = json.loads(r.read())["Data"]["Files"]
            _ms_files[repo] = {f["Path"]: (int(f.get("Size") or 0), (f.get("Sha256") or "").lower()) for f in files}
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return _ms_files[repo].get(path)


HF = hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF")
LLAMA_CPP_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"
# Pictures on Momoe's ggml engine (opt-in): the image encoder (tools/vision, llama.cpp's mtmd) from a newer llama.cpp than
# the one above, whose mtmd also reads GLM-5's (glm5v) and Nemotron 3.5's (nemotron_omni) image encoders.  Checked on the
# RTX 4070 Ti with Qwen3.6, Ornith-1.5 (35B and 122B), KAT-Coder, Flash-Next, Gemma 4 and Nemotron 3.5 Bolt
# 2026-10-25 "model: DSV4.1 flash" (#31086): llama.cpp's deepseek41v encoder (DeepSeek-V4.1-Flash-1214's pictures),
# the last mtmd before its 2026-11-08 reorganization (clip.h folded into mtmd).  Was 7182ef71 (2026-10-16)
VISION_LLAMA_COMMIT = "74bca3950054eed1795f525cb9cf06bfe796492d"
LLAMA_FOLDER_COMMITS = {"llama.cpp": "3cf03257f219afbe7334045ff7c6a06ac68c627d",   # what a folder unpacked before its
                        "llama.cpp-vision": "7182ef71e6d5dd0c8ea76486fac134fcd25025d4"}   # .commit mark holds
# The Qwen3.6 architecture's families (qwen35moe): a picture of at least 1,024 tokens (llama.cpp's encoder warns that
# Qwen-VL needs it).  At 300, Qwen3.6, Ornith-1.5 (35B and 122B) and KAT-Coder misread a 2x2 grid of words (so did
# llama.cpp with the same files); at 1,024 all read it, on the RTX 4070 Ti (CPU encoder: ~9 s a picture against 1-2),
# the DGX Spark and the M1 Ultra.  The Flash-Next families read it at 300
QWEN35_VISION = ("qwen36", "qwen36-bartowski", "ornith", "kat-coder", "ornith122")
QWEN35_VISION_TOKENS = 1024


def qwen35_vision(family: str) -> bool:
    """The Qwen3.6 family's image tokens (QWEN35_VISION): a listed one, or your own GGUF made from it (--gguf; its family
    is "byo", its base "qwen36": at the default 300 tokens it read "MOMOE 42" in a small picture as "MOVE")."""
    # Qwen4-35B-A3B too: at 300 it read "MOMOE 42" as "MOMOIE 42", at 1,024 right (momoe-cuda, its own mmproj-BF16)
    return family in QWEN35_VISION or family == "qwen4" or \
        family == "byo" and (_byo_record or {}).get("base") in QWEN35_VISION

MIN_DRIVER = 580                       # CUDA 13.0
# Older NVIDIA GPUs (experimental): CUDA 13 dropped Pascal (sm_60/61) and Volta (sm_70), so a model whose GPUs include
# one runs a second engine, compiled with a CUDA 12.x toolkit (-DSTRATA_EXPERIMENTAL_SM60=ON) and kept in its own
# folder.  One engine runs per model, so the choice is per model config, by its oldest GPU; --cuda 12|13 overrides it (docs/OLDER_GPUS.md).
CUDA13_MIN_ARCH = 75                   # the oldest compute capability CUDA 13 compiles for (sm_75, RTX 20)
# CUDA 12.x minor-version compatibility (NVIDIA's table: Linux 525.60.13, Windows 527.41).  Not tested on such an old
# driver here.
CUDA12_MIN_DRIVER = 528 if WIN else 525
ENGINE12_DIR = "engine-cuda12"
# The Linux release (docker/: a tar.gz with the engines compiled in the oven; RELEASE_FILE names it).  The CUDA 13 runtime
# they load is this PC's own (ldconfig, or a CUDA 13 toolkit), else NVIDIA's pip packages into .venv (the tar.gz holds no
# NVIDIA file), else setup says what to install: release_cuda_dirs.  STRATA_RELEASE_BUILD=1: setup's builds are the
# release's (any AVX2 CPU, every card in MOMOE_RELEASE_ARCHS), run by release/build-in-oven.sh through --build-release.
RELEASE_FILE = "RELEASE.json"
CUDA_WHEELS = ["nvidia-cublas==13.1.1.3", "nvidia-cuda-runtime==13.0.96"]   # the oven's own (cuda-toolkit-13-0)
CUDA_RUNTIME_LIBS = ("libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13")
# Momoe: the CUDA 12 release (release/build.sh MOMOE_CU=12, cuda-toolkit-12-8): its runtime, the same versions as pip packages,
# and the driver CUDA 12.8 needs
CUDA12_WHEELS = ["nvidia-cublas-cu12==12.8.5.5", "nvidia-cuda-runtime-cu12==12.8.90"]
CUDA12_RUNTIME_LIBS = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
MIN_DRIVER_12 = 570
if WIN:   # Momoe: the Windows releases are built with the CUDA 12.9 / 13.0 toolkits on Windows: their DLLs, and the same
    #     versions as pip packages (12.9's driver: 576 or newer)
    CUDA12_WHEELS = ["nvidia-cublas-cu12==12.9.1.4", "nvidia-cuda-runtime-cu12==12.9.79"]
    CUDA12_RUNTIME_LIBS = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    MIN_DRIVER_12 = 576
    CUDA_RUNTIME_LIBS = ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")
RELEASE_BUILD = os.environ.get("STRATA_RELEASE_BUILD") == "1"
MIN_ENGINE = (0, 1, 45)                # versions compare all numbers; v0.1.45: Qwen3.6 parallel requests and pictures, fixes #2346 #2372 #2396; v0.1.44.1: CPUs without AVX2 start again (#2324: an illegal instruction before main in the NVFP4 CPU rows), the CUDA 12.0/12.1 toolkits build (#2322), a crashed engine start is named instead of retried as a GPU runtime start, Mac M2 (#2323); v0.1.44: UD-Q4/Q5/Q6_K_XL and Q8_0 Unsloth files in setup (K-quant experts, MMQ prompt library strata_kq), NVFP4 packs, Qwen3.6-35B-A3B, Intel Arc A-series kernels, the pipelined-decode and latency work; v0.1.43.1: the adaptive overlap no longer collapses decode on pinned-host desktops (#1964 #1975), Windows PLE mmap stall (#1984), pinned prompt uploads (#1996), the I/O watchdog allowance; v0.1.43: adaptive-tier copies overlap on CUDA, P100 (sm_60) kernel tables, RDNA4 (gfx1200/gfx1201) defaults (route tail skip, measured PCIe share, 16K prompt chunks, fused IQ3 prompt experts); v0.1.42.1: the GGUF-in-place file tier on Windows unmaps every shard, dual-socket starts judge each NUMA node and STRATA_DROP_CACHE_ON_EXIT, tools/strata_bench.py; v0.1.42: STRATA_ROUTE_TAIL_SKIP=7 default on CUDA (+13-16% decode), the AMD 2-GPU checkpoint fix (H13), Phase 2 fixes and opt-ins; v0.1.41.1 (folded into 0.1.42): the #1576 card order, #1616 stage size, #1595 CPU share, #1630/#1607 Windows HIP chunk cap and commit-limit warning, #1603 parallel-request bookkeeping; v0.1.41: CPU prefill share on by default (NVIDIA, chunks < 1024), --batch-groups auto, the file tier read in batches on Windows, Pascal decode fix, per-arch tables; v0.1.40.3: the #1357 MTP router guard, the #1376 Windows HIP cache floor, #461 runtime DLLs, Intel A750 first-request fix; v0.1.40.2: F4 verify windows, the Linux file tier (#1194), the stager wait (#1057), #1264/#1201/#1139 fixes, opt-in CPU share (#1282), Intel Arc; v0.1.40: --resident-experts on a layer split with the split+resident variant (#848), --kv k8v4 with KV streaming (#711); v0.1.39: the #577 file-tier regression fixed, the OpenAI Responses API (#451, Codex), a reply stuck on one token ended (#606), the head before the arena (#620), effort_position (#458), --vram-reserve hot resize opt-in (#533), PR batch; v0.1.38: prompts faster (one gather per expert group #372, the first chunk's PLE rows beside layer 0 #374, DeltaNet three heads per thread #413), --kv q4_0 prompts on tensor cores (#452), Q5_0 experts on the GPU (#473), IQ4_XS on AVX-2 (#415), unbuffered expert loading on Windows (#357 #362), --peer-device (#531), a 6 GB card starts (#496), PR batch; v0.1.37: a silent engine is restarted (#481), Windows AMD counts the desktop's VRAM (#380 #377 #497), a steadier PCIe probe (#485), fixes #496 #495 #498 #505 #493; v0.1.36: a cancelled prompt logged as read so far (#471), the draft-head hint (#474), UPDATE.bat (#475), --expert-profile-save (#477); v0.1.35: Windows AMD uses its bundled HIP runtime (#468 #461), the low-RAM resident mode on Windows 32 GB (#467), fixes #460 #459 #446 #447 #457 #448 #444; v0.1.34: AMD on Windows (a ready-made HIP engine), an MCP server for AI assistants (tools/strata_mcp.py), a shorter README; v0.1.33: a portable image encoder again (#411 #412), setup recommends instead of forcing (#406 #403 #364 #384), fixes #352 #365 #369 #371 #375 #393 #408 #414; v0.1.32: split prompts faster (#340), AMD router +12%, Unsloth Q4 in setup, faster Q4 prompts, #326/#327/#342/#344 fixes, PR batch; v0.1.31: Unsloth UD-Q4_K_XL (experimental), GGUF-in-place low-RAM mode, Windows GGUF load 2x, server race + tokenizer fixes, AMD intrinsics; v0.1.30: short prompts faster (streaming from 1024 tokens), resident low-RAM variant, multi-GPU session carve, RDNA4; v0.1.29: sampled answers faster (split top-k), #154 correctness fixes; v0.1.28: the expert cache reserves the draft head, a cancelled request no longer fails the next; v0.1.27: RTX 20 (sm_75) in the ready-made engine, the HIP build without CUDA headers; v0.1.26: the draft layer's prompt pass in batches; v0.1.25: faster prompts (grouping off the copy engine, fused hyper-connection kernels), AMD HIP backend, --kv k8v4; v0.1.24: long prompts faster (QSA select on tensor cores); v0.1.23: image requests honor sampling, 8 GB cards start, batched verify window; v0.1.22: faster prompts (tensor-core attention), multi-GPU across images/steering/KV streaming; v0.1.21: multi-GPU layer split (--gpus); v0.1.20: system-prompt checkpoint, PCIe probe, hit rate; v0.1.19: penalties
# KV bytes per context token and attention layer: 8-bit 1056, rotated 4-bit 576, hybrid K8V4 (8-bit K, 4-bit V) 816
KV_CELL_BYTES = {"q4_0": 576, "k8v4": 816}
PY_PACKAGES = ["numpy", "jinja2", "regex", "pyyaml", "tqdm", "requests", "cmake", "ninja", "pillow", "psutil"]
REQUIREMENTS = ROOT / "requirements.txt"   # the same packages and their dependencies, pinned (#214)

# The first engine that runs Qwen3.6-35B-A3B (general.architecture qwen35moe): this source tree's version
# (CMakeLists.txt).  Strata's ready-made 0.1.40 engines were built before the qwen35moe support, so the version alone
# does not tell them apart: setup looks for SMALL_ENGINE_MARK in the engine itself (engine_runs_small).
QWEN36_ENGINE = (0, 1, 44, 1)
# A GGUF key only the engine's own qwen35moe support names (src/core/layout.cpp).  Not the bare architecture name: the
# image encoder links llama.cpp, whose table of architectures has it.
SMALL_ENGINE_MARK = b"qwen35moe.block_count"
# Text only an engine with the expert formats of MORE_SIZES names (src/program/generate.cpp, STRATA_FORMATS_MARK):
# Q6_K, IQ4_NL, MXFP4 and BF16 gate/up, IQ2_XS, IQ2_S, IQ3_S and Q2_K down, Q4_1 and Q2_K dense weights.
FORMATS_ENGINE_MARK = b"expert formats 2:"
# NVFP4 experts (MODEL-UPDATE Phase 4; the engine path is ported from sergqwer/strata-nvfp4, MIT).  Ready-made Strata
# packs on Hugging Face by the fork's author: nothing is converted here.  Every file is pinned by its upload's commit,
# size and SHA-256 (the fork's setup.py NVFP4_REPOS, checked against the Hub's LFS pointers 2026-10-12).  The FP8 n-gram
# table and the BF16 token embedding are the same files in both repositories (a second install links them).  The
# MTP draft layer is setup's own, as for every other model, so the repositories' mtp/ folder is not downloaded.
# role: pack = the experts pack folder (index.txt, experts.bin, ...), dense = the dense GGUF (--native and
# --native-dense-gguf), ple = the FP8 n-gram table (--ple-gguf), embd = the BF16 token embedding (--embd-gguf)
NVFP4_GPTQ_REPO = "Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata"     # Qwen's BF16 experts by GPTQ (the fork)
NVFP4_NVIDIA_REPO = "Maximilian228/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Strata"  # nvidia/Qwen3.8-Flash-Next-NVFP4, converted
_NVFP4_TOKENIZER = {
    "pack/tokenizer/chat_template.jinja": ("pack", 8952, "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"),
    "pack/tokenizer/merges.txt": ("pack", 3600844, "080cf95432173729d160346b7882bd2a644b07f7a3813a3eb73f4e66787bfde9"),
    "pack/tokenizer/token_type.json": ("pack", 744960, "5088c8c298fc06af8382ddb3b76c888703ac2634e82263b97eedcc2ad202738b"),
    "pack/tokenizer/tokenizer.json": ("pack", 554, "87be2ac47d8bc7393b7435df6ccd276740019a393941a2585d5edce59f450c54"),
    "pack/tokenizer/vocab.json": ("pack", 5737005, "4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4"),
}
_NVFP4_SHARED = {
    "ple-fp8.gguf": ("ple", 51200246176, "37f89b8ce5a3425932763257c40229ec02723ad2ab14b4bbfc26a486f4725c9c"),
    "token-embd-bf16.gguf": ("embd", 1271398656, "386203af9070c7b43acb24ded8922876721d97bbad1a709b25cb49d694a7f51d"),
}
NVFP4_REPOS = {
    NVFP4_GPTQ_REPO: {"revision": "640a1db97446ddd5e89d2b70ecd0297987192c93", "files": {
        "pack/dense.bin": ("pack", 1538035200, "974df6dcefcae85e3fd2c19fcc12eeaacaadde8261ab732d5af5af6ce2e25a7a"),
        "pack/experts.bin": ("pack", 67948118016, "325e5e0d85c262a8d8278daf73b20696ec877d9a3ff584e57391fa69ad10bc64"),
        "pack/index.txt": ("pack", 93663, "f62dc71e1c74a72794db54d3917bc71131cc6eae6f3dcdc3fdada48ff70f93ab"),
        "pack/native_experts.txt": ("pack", 1599, "615f655fb28bf60b243664860b135710bf4177b111c6be89073e780a35de1018"),
        **_NVFP4_TOKENIZER,
        "qwen-nvfp4-gptq-dense.gguf": ("dense", 5991569472, "abdf74336b53d8f7ca3d99947f1eac8f19b8a544966750127cb61e561b127e3b"),
        **_NVFP4_SHARED}},
    NVFP4_NVIDIA_REPO: {"revision": "cca8f7fee5ce0af932097340a75e06df25c4e57d", "files": {
        "pack/dense.bin": ("pack", 1538625024, "1f1c2422069de292673ae6cee7d69f7090732dec69f3f125612a0de456279714"),
        "pack/experts.bin": ("pack", 67948118016, "bb42080bb7585505b64d091d5a734c05376bbd6171406fa9688a46fbc261b957"),
        "pack/index.txt": ("pack", 117490, "17793d1c5b187a73d3c1dc1677af4d4c9b23845394dd7e88bfa53396b41b77e3"),
        "pack/native_experts.txt": ("pack", 1590, "d7f8b4372bb122f3d711030e5d522bff1c8746ac7d133a59a2cc7277283e59b6"),
        **_NVFP4_TOKENIZER,
        "qwen-nvidia-nvfp4-dense.gguf": ("dense", 5992176896, "0f795ca0cbb908e0cf2b894b30103e21455b5a05346a7ef79da208540cfd2be3"),
        **_NVFP4_SHARED}},
}
# the first release engine with NVFP4 experts (a source build of this checkout has them whatever its number says)
NVFP4_ENGINE = (0, 1, 44)

MODELS = {
    # the original model only for now: Swift 1.5's Q2_0 files split one layer's experts across the two shards, which
    # the pack tool (tools/iq_pack.py) cannot prepare yet (#171)
    "Q2_0": {"about": "2-bit, the fastest", "download_gb": 66.4, "ram_gb": 48, "arena_gb": 34.0, "families": ("qwen",)},
    "IQ2_XS": {"about": "2-bit i-quant, a little better quality, close in speed", "download_gb": 68.0, "ram_gb": 48,
               "arena_gb": 35.5},
    "IQ3_XXS": {"about": "3-bit i-quant, better quality, slower (more CPU work per token)", "download_gb": 75.8,
                "ram_gb": 60, "arena_gb": 42.9},
    # matches the full BF16 model on the published benchmarks; Swift 1.5 got an IQ3_S tier of its own (#1651)
    "IQ3_S": {"about": "3.5-bit i-quant, the best quality (matches the full model), the slowest; needs a 64 GB PC "
                       "with little else running", "download_gb": 83.6, "ram_gb": 62, "arena_gb": 50.3},
    # the Coder release: 256 of the 512 experts kept (the ones code, tools and vision use), IQ2_S-IQ4_XS like IQ3_S
    "IQ1_M": {"about": "the Coder's only size: half the experts, stored like IQ3_S (3.5 bits)", "download_gb": 58.4,
              "ram_gb": 32, "arena_gb": 23.4, "families": ("coder",)},
    # #621: Unsloth's UD-IQ4_XS - IQ3_S gate/up experts with IQ4_NL (43 layers) or Q8_0 (5) downs, the dense side as
    # UD-Q4_K_XL's; three shards.  A regular choice from 0.1.39 (no longer experimental).  Its 59.5 GB of experts: a
    # RAM budget of them, like UD-Q4_K_XL, but far fewer read from the SSD on a 64 GB PC and none from ~80 GB of RAM.
    # Images: the vision path has no restriction for this pack (the same base model and image encoder), so setup asks
    "UD-IQ4_XS": {"about": "~4-bit i-quant (Unsloth Dynamic), between IQ3_S and UD-Q4_K_XL in quality; on a PC with "
                           "less than ~80 GB of RAM part of its experts are read from the SSD",
                  "download_gb": 93.7, "ram_gb": 48, "arena_gb": 59.5, "families": ("unsloth",), "budget": True,
                  "shards": 3, "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00003.gguf", "engine": (0, 1, 38),
                  "vision": True},
    # Qwen3.6-35B-A3B (family "qwen36", a smaller model for 8-12 GB cards and 16-32 GB of RAM): Unsloth's single-file
    # GGUFs with the MTP draft layer inside.  Its sizes share their names with other files (UD-IQ4_XS is also an
    # Unsloth Flash-Next size), so their keys here carry the model and "size" is the published name: --model
    # UD-IQ4_XS with --family qwen36 is this entry (model_key), and the folder, pack and config names use the size.
    "Qwen3.6-UD-IQ4_XS": {"size": "UD-IQ4_XS", "about": "~4-bit i-quant (Unsloth Dynamic), the recommended size: "
                                                        "~14 GiB of experts in RAM, comfortable on 32 GB",
                          # 18,209,036,576 bytes; experts 14.17 GiB = 15.2 GB (measured: the engine's "loaded 14.17 GiB")
                          "download_gb": 18.2, "ram_gb": 26, "arena_gb": 15.2, "families": ("qwen36",),
                          "engine": QWEN36_ENGINE},
    "Qwen3.6-UD-IQ3_S": {"size": "UD-IQ3_S", "about": "~3.5-bit i-quant (Unsloth Dynamic), smaller: for 16-24 GB of "
                                                      "RAM (16 GB: a 12 GB card, the low-RAM mode)",
                         # 15,346,432,288 bytes; experts 11.99 GiB = 12.9 GB (measured: the engine's "loaded 11.99 GiB")
                         "download_gb": 15.3, "ram_gb": 24, "arena_gb": 12.9, "families": ("qwen36",),
                         "engine": QWEN36_ENGINE},
    # Ornith-1.5-35B-A3B (family "ornith"): ornith-ai's fine-tune of the same architecture (qwen35moe), for agentic
    # coding.  No Unsloth files exist for it; bartowski's single-file GGUFs (with the MTP layer, stored Q4_0) are the
    # closest to the Qwen3.6 sizes.  Its draft layer is accepted less often than Qwen3.6's (61% vs 80% of the drafts
    # on a chat prompt, measured; a Q8_0 copy of it, mudler's APEX-MTP-Compact file, 44%), so
    # it writes ~10-20% slower on the same PC - the answers are the main model's either way.  Experts: measured.
    "Ornith-1.5-IQ4_XS": {"size": "IQ4_XS", "about": "~4-bit i-quant (bartowski), the recommended size: "
                                                    "~16 GiB of experts in RAM, comfortable on 32 GB",
                          # 19,278,554,784 bytes; experts 15.94 GiB = 17.1 GB (measured)
                          "download_gb": 19.3, "ram_gb": 28, "arena_gb": 17.1, "families": ("ornith",),
                          "engine": QWEN36_ENGINE},
    "Ornith-1.5-IQ3_XXS": {"size": "IQ3_XXS", "about": "~3-bit i-quant (bartowski), smaller: for 16-24 GB of RAM "
                                                      "(16 GB: a 12 GB card, the low-RAM mode)",
                           # 15,340,447,392 bytes; experts 12.38 GiB = 13.3 GB (measured)
                           "download_gb": 15.3, "ram_gb": 24, "arena_gb": 13.3, "families": ("ornith",),
                           "engine": QWEN36_ENGINE},
    # Momoe: ahtx's AH-Ornith Q3K (Q3_K experts, the rest Q4_K / Q6_K, imatrix; its own draft layer), from its own
    # repo.  Measured on firefly's RTX 4070 Ti against bartowski's Q8_0 (2026-12-09): the same top token 85.3% of the
    # quality set's positions (IQ4_XS 88.3%, IQ3_XXS 83.5%; llama.cpp on wikitext: 85.9 / 89.0 / 84.1), writing 152 /
    # agent 165 tok/s (IQ4_XS 112 / 126, IQ3_XXS 146 / 157).  An extra size ("more"): offered by name, never suggested.
    "Ornith-1.5-AH-Q3K": {"size": "AH-Q3K", "about": "3-bit K-quant (ahtx's), between IQ3_XXS and IQ4_XS in quality "
                                                    "and faster than both on a 12 GB card",
                          # 15,961,769,568 bytes; experts 13.84 GB (blk 0-39, read from the GGUF header)
                          "download_gb": 16.0, "ram_gb": 24, "arena_gb": 13.8, "families": ("ornith",),
                          "engine": QWEN36_ENGINE, "more": True, "file": "AH-Ornith-1.5-35B-A3B-Q3K-imat.gguf",
                          "hf": "ahtx/AH-Ornith-1.5-35B-A3B-Q3K-GGUF"},
    # Unsloth's 4-bit file (docs/UNSLOTH_Q4.md); experimental until MODEL-UPDATE Phase 2.  Its 77 GB of experts stay in
    # RAM from ~94 GB of RAM (unsloth_budget); on a 64 GB PC the engine keeps a RAM budget of them
    # (--resident-budget-gib, chosen below) and reads the rest from the GGUF on the SSD.  It runs on AMD too (R9700:
    # the quality yardstick and the decode/prompt numbers in docs/QUANTS.md), so it is no longer NVIDIA-only (#429).
    "UD-Q4_K_XL": {"about": "4-bit (Unsloth Dynamic): K-quant experts, between UD-IQ4_XS and UD-Q5_K_XL in quality",
                   "download_gb": 111.3, "ram_gb": 48, "arena_gb": 77.0, "families": ("unsloth",), "budget": True,
                   # #967 / MODEL-UPDATE: images run end to end with this file (CUDA: RTX A4000, GPU encoder; HIP:
                   # R9700, CPU encoder; the test picture's text and shapes as the IQ3_XXS pack answers them)
                   "vision": True},
    # MODEL-UPDATE: Unsloth's larger files (docs/QUANTS.md).  The same GGUF-in-place mode: every expert in RAM where it
    # fits with UNSLOTH_RESIDENT_BESIDE_GB more (unsloth_budget), else a RAM budget of them and the rest read from the
    # SSD while it answers - so "ram_gb" is the all-in-RAM need, and below it setup asks first (default no).  Their
    # shards 2 (the head) and 3 (the 54 GB Q8_0 PLE table) are the same bytes in all three files.  UD-Q5_K_XL and
    # UD-Q6_K_XL need the Q6_K expert kernels every engine has from MODEL-UPDATE Phase 1 on (Q5: layer 2's gate/up).
    "UD-Q5_K_XL": {"about": "5-bit (Unsloth Dynamic): Q5_K experts with Q8_0 downs, close to Q8_0 in quality",
                   "download_gb": 158.3, "ram_gb": 108, "arena_gb": 98.4, "families": ("unsloth",), "budget": True,
                   "shards": 6, "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00006.gguf", "engine": (0, 1, 44),
                   "vision": True},
    "UD-Q6_K_XL": {"about": "6-bit (Unsloth Dynamic): Q6_K experts with Q8_0 downs",
                   "download_gb": 169.2, "ram_gb": 118, "arena_gb": 109.2, "families": ("unsloth",), "budget": True,
                   "shards": 6, "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00006.gguf", "engine": (0, 1, 44),
                   "vision": True},
    "Q8_0": {"about": "8-bit, the reference quality (every expert Q8_0); for a 192 GB PC",
             "download_gb": 188.2, "ram_gb": 136, "arena_gb": 128.3, "families": ("unsloth",), "budget": True,
             "shards": 6, "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00006.gguf", "engine": (0, 1, 38),
             "vision": True},
    # MODEL-UPDATE Phase 4: NVFP4 experts, ready-made packs (NVFP4_REPOS).  63.3 GiB (68.0 GB) of experts in the
    # pack's experts.bin; the low-RAM mode reads them from there on a PC whose RAM does not hold them.  NVIDIA only
    # (the HIP and SYCL engines have no NVFP4 kernels).  Images: both packs keep Qwen's vision tower unquantized, so the
    # original's image encoder (ISTA's mmproj, the same file as for every Flash-Next model) reads pictures for them;
    # checked end to end on an RTX 5070 and an RTX 3060 against IQ3_XXS's answers on the same picture.
    "NVFP4": {"about": "4-bit NVFP4 experts, GPTQ (sergqwer's strata-nvfp4 pack); RTX 50 has FP4 tensor cores, other "
                       "NVIDIA cards run it at 8-bit precision", "download_gb": 128.0, "ram_gb": 80, "arena_gb": 68.0,
              "families": ("nvfp4",), "nvidia_only": True, "vision": True, "repo": NVFP4_GPTQ_REPO,
              "engine": NVFP4_ENGINE,
              "license": "Qwen Community License 1.0 (Qwen3.8-Flash-Next's): https://huggingface.co/Qwen/Qwen3.8-Flash-Next"},
    "NVFP4-NVIDIA": {"about": "NVIDIA's own NVFP4 checkpoint (plain rounding), converted by sergqwer; the same size "
                              "and speed as NVFP4", "download_gb": 128.0, "ram_gb": 80, "arena_gb": 68.0,
                     "families": ("nvfp4",), "nvidia_only": True, "vision": True, "repo": NVFP4_NVIDIA_REPO,
                     "engine": NVFP4_ENGINE,
                     "license": "NVIDIA Open Model License (Licensed by NVIDIA Corporation under the NVIDIA Open Model "
                                "License) with Qwen3.8-Flash-Next's Qwen Community License 1.0: "
                                "https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4"},
}
# Qwen3.6-35B-A3B's two files at the pinned revision: name -> (bytes, sha256), checked after the download
QWEN36_FILES = {
    "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf": (18209036576, "df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf"),
    "Qwen3.6-35B-A3B-UD-IQ3_S.gguf": (15346432288, "ab639a7f330f96c47d3e6c2dd2d6445182e7b763e17e6048dc850a71bbc9f27f"),
}
# Ornith-1.5-35B-A3B's files at the pinned revision: name -> (bytes, sha256)
ORNITH_FILES = {
    "Ornith-1.5-35B-A3B-IQ4_XS.gguf": (19278554784, "d6aef57fa948e9bba3ca4959b3c237ed898c605471f48c73a32cedbd24aabe70"),
    "Ornith-1.5-35B-A3B-IQ3_XXS.gguf": (15340447392, "8918ccb9ee29abe3875efec0c3e86f0e35ef0b8a03e3f0e1c422869859a518d0"),
    "AH-Ornith-1.5-35B-A3B-Q3K-imat.gguf": (15961769568, "55ef445303e3baebdecc5bc888ca30809178578115917d7135d39b9123d58cdc"),
}
# The other GGUFs of Qwen3.6-35B-A3B and its KAT-Coder fine-tune, each tested against llama.cpp on the same file
# (docs/QWEN35MOE_GGUFS.md): offered by name (--family qwen36|qwen36-bartowski|kat-coder --model SIZE) and listed after
# a family's regular sizes, never suggested over them.  They need an engine with the expert formats added for them
# (FORMATS_ENGINE_MARK).  Per file: family, size, bytes, SHA-256 (the Hub's LFS pointers at the pinned revision), the
# bytes of its routed experts without the draft layer's (read from the GGUF header), and the tokens/s it wrote on an
# RTX 4070 Ti 12 GB (a 128-token answer, MTP drafts on).  Unsloth's UD-Q8_K_XL does not load (BF16 attention weights).
MORE_SIZES = [
    ("qwen36", "UD-IQ1_M", 11366414624, "223db8b347ebe3d75f43a0fd998eb86148c9744635066c6782662208ddc14867", 9347006464, 213),
    ("qwen36", "UD-IQ2_XXS", 11819399456, "627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203", 9799991296, 204),
    ("qwen36", "UD-IQ2_M", 11882969376, "b989da14b63b29bd469cb1fab5bd16b422ab921787569b4b2bb4fd61e26129b8", 9799991296, 202),
    ("qwen36", "UD-Q2_K_XL", 12574128416, "ed7cda7e38985b4fcff76475865135039641d2bfbac3c169df15ca770f37fb0c", 10487857152, 186),
    ("qwen36", "UD-IQ3_XXS", 14069266720, "36f9ec0e4c775f6efd3a61c1ea76f0875128469c3d012e3d9e2495a90e7a7150", 11632902144, 154),
    ("qwen36", "UD-Q3_K_M", 17104402720, "8966dd0cd8c543c4228490a2a8b0e0814fc4f1e6a8e199ceed4de6754ae7b8e1", 14237564928, 119),
    ("qwen36", "UD-Q3_K_XL", 17227569440, "3fba9ab57290b34726837521335bf9268397174f3dd662880e2d0c5264d17b81", 14237564928, 118),
    ("qwen36", "UD-IQ4_NL", 18536192288, "d0ad78047bd0a583bfcb484e9defc63112c5f1f856e310dcf88dc48f2ebeae5b", 15546187776, 100),
    ("qwen36", "UD-Q4_K_S", 21388319008, "2bee952b218e4a481430c59d8d3bdc7bae20bed0eb501326340c5fca7ae95d42", 18327011328, 91),
    ("qwen36", "UD-Q4_K_M", 22663387424, "0b21525e972670ed59e1812e170b27c26355381f0656ecc4e25617ece7dac58b", 19568525312, 86),
    ("qwen36", "UD-Q4_K_XL", 22853663008, "55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1", 19635634176, 84),
    ("qwen36", "MXFP4_MOE", 22182574368, "e1a4925d2ea132576daa9cb980b1102b970d919d896936b7b6e681ef5bc3d3f6", 18981322752, 83),
    ("qwen36", "UD-Q5_K_S", 25538017568, "b773526fab7e47cd2da8f51c20f986f7912f0aee56811265839650c4bfd1a098", 22252879872, 66),
    ("qwen36", "UD-Q5_K_M", 27087812896, "8ca8224c5519b50f286b9739f9ab1c2bc0759e02cfb6cbf48a09f0759eb2d319", 23767023616, 61),
    ("qwen36", "UD-Q5_K_XL", 27159116064, "9de9a9420f61a0bb59bb2ca1ea170a6a57f6821fa1deec915bcaef523730a919", 23838326784, 60),
    ("qwen36", "UD-Q6_K", 30011242784, "49935b04ad883c2f3d4da61f65b609d447dad67d0b08453b90abb09a1bb35464", 26619150336, 57),
    ("qwen36", "UD-Q6_K_XL", 32611711264, "35fce994cd36104a7dc1bd8a4bdf13778145664c00fdef6773aebc9246e5019c", 29154607104, 52),
    ("qwen36", "Q8_0", 37801097504, "c1283d8b80c3e38b2735ddbc9766d3b3126f44d6c484be419d4e101d09a76131", 34225520640, 45),
    # bartowski's: IQ4_XS and IQ3_XXS first, as Ornith's (the sizes setup suggests by RAM in this family), then by size
    ("qwen36-bartowski", "IQ4_XS", 19699553920, "afc7238af403ed454b7846454091b5e38b07575bdbb64c3e86777414dde4193c", 17112760320, 97),
    ("qwen36-bartowski", "IQ3_XXS", 15761446528, "4eb30af2df0dde76fe8d0a60f0e88f285ee668dcb1b8da892ee5c13dd6b00399", 13295943680, 129),
    ("qwen36-bartowski", "IQ2_XS", 11694831232, "a873df6cd354f49c87d4ab0382d5301b3fe9bb16ba68577a70efe6a57a2bd23d", 9386852352, 199),
    ("qwen36-bartowski", "IQ2_M", 12964402816, "faae766ad5d1e09551a0f4deff9a3e8aa49618515d10e9fcae79f4e96ad4c178", 10582228992, 177),
    ("qwen36-bartowski", "Q2_K", 13506778752, "673142cca6255bbb19774c8d438220d9ecfc3c8b215bc619d5e801bc37a35405", 11114905600, 170),
    ("qwen36-bartowski", "Q3_K_M", 17117951616, "17350b1355d32397cffe7d4b446fd9361dbb01aa26bbf41fc950aa595033794f", 14554234880, 120),
    ("qwen36-bartowski", "IQ3_XS", 17110087296, "815607fc5ce720f30552d6aa901633629560daaeb76dc14ddaab3c14628559e7", 14554234880, 118),
    ("qwen36-bartowski", "IQ3_M", 17791661696, "aedaa7010e09065d3a4129a624e45804ccfa1950838e67ee935b87d1e71a3d1f", 15225323520, 114),
    ("qwen36-bartowski", "Q3_K_XL", 18222888576, "1451710903a99bfe99edb7b4de3f12ae80e0ef4d90cd6c64c774a4bde8b7f8ad", 15225323520, 107),
    ("qwen36-bartowski", "IQ4_NL", 20754978432, "41e9f836690bde9619928538cb4dd170472d2e851243637f7092937a151297ad", 18119393280, 96),
    ("qwen36-bartowski", "Q4_0", 20836243072, "52312daa5b2190c1f5723d33c3315c01c55af4206f6c6e6eb63f3d8dd52bb85e", 18203279360, 93),
    ("qwen36-bartowski", "Q4_K_M", 22285080192, "b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772", 19503513600, 88),
    ("qwen36-bartowski", "Q4_1", 22868448896, "8babe2c6f46b43815cae7ec2b970be8508d6867234ebf16c376bd9cc79477354", 20132659200, 84),
    ("qwen36-bartowski", "Q5_K_M", 25913185920, "ec438d1326eb11d8bb94785c54739cd4b60b01ae32bd8532e232a046b19d296d", 22858956800, 71),
    ("qwen36-bartowski", "Q6_K", 30947309184, "a97ef79439194d8ec722bc0b6c316f0c41c0b477b35bbae8177c772ecbb0eb91", 27724349440, 58),
    ("qwen36-bartowski", "Q8_0", 37812647552, "bc57de096ec30e45773aa86103f35a8a32cea01f2193a53a3c636d618e4434e9", 34225520640, 44),
    # Myric's i-quality APEX mixes, Qwen3.6's draft layer transplanted onto KAT-Coder: the newer upload first
    ("kat-coder", "i-quality-v2", 20666451296, "f4501b4f54577da43a1d088bd3b81ce4df900a553f5407bc5d29bcbe54af66ef", 18056478720, 86),
    ("kat-coder", "i-quality", 20724843904, "16fd4d26da3ac67957c2b785973654c3c78b8ea91fce350d18a8cad7675379e9", 18056478720, 81),
]
MORE_KEY_PREFIX = {"qwen36": "Qwen3.6-", "qwen36-bartowski": "Qwen3.6-bartowski-", "kat-coder": "KAT-Coder-"}
MORE_FILE = {"qwen36": "Qwen3.6-35B-A3B-{q}.gguf", "qwen36-bartowski": "Qwen_Qwen3.6-35B-A3B-{q}.gguf",
             "kat-coder": "KAT-Coder-V2.5-Dev-MTP-APEX-{q}.gguf"}
BARTOWSKI36_FILES, KAT_FILES = {}, {}
for _fam, _size, _bytes, _sha, _experts, _tps in MORE_SIZES:
    _arena = round(_experts / 1e9, 1)
    MODELS[MORE_KEY_PREFIX[_fam] + _size] = {
        "size": _size, "about": f"tested against llama.cpp, {_tps} tokens/s on a 12 GB RTX 4070 Ti"
                               + (" (just over the quality line: docs/QWEN35MOE_GGUFS.md)" if _size == "UD-Q5_K_XL" else ""),
        # RAM: the experts and ~11 GB beside them, as the regular sizes' measured lines (26 GB for 15.2 GB of experts)
        "download_gb": round(_bytes / 1e9, 1), "ram_gb": 2 * round((_arena + 11) / 2), "arena_gb": _arena,
        "families": (_fam,), "engine": QWEN36_ENGINE, "more": True}
    {"qwen36": QWEN36_FILES, "qwen36-bartowski": BARTOWSKI36_FILES, "kat-coder": KAT_FILES}[_fam][
        MORE_FILE[_fam].format(q=_size)] = (_bytes, _sha)
# The experimental Unsloth file's four shards at the pinned revision: name -> (bytes, sha256), checked after the
# download (setup trusts no other model file by name and size alone either: check_shards reads their directories).
UNSLOTH_SHARDS = {
    "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf":
        (10946624, "4448186216b3af4cc558bbce2c3213f01608f8f8b2e5267a9767971dd3ec8082"),
    "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf":
        (49859583136, "3f342f1c1580473f1ee94ddd5b28206e8c07a70fa1a366f59d1d6c922919a6c9"),
    "Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf":
        (49376141504, "56758f40269cad5cd9b0d3d6fbae0f40f6d5be6de49e4ab392dbe83157d9cbd3"),
    "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf":
        (12087983520, "753bda48b98ba4f1636134a90a967de1b2d3908a236c026e464777342e53510a"),
}
# #621: UD-IQ4_XS's three shards at the same revision (sizes and SHA-256: the Hub's LFS pointers)
UNSLOTH_IQ4_XS_SHARDS = {
    "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf":
        (10946624, "5ce89370720f8bf90890f439361282104c1aa1482d4013bb9a50923e758e71a4"),
    "Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf":
        (49835229856, "577a38a2392b40ca2193cea502e1d92f60b8cd370675d308e0ec21885d9daaa7"),
    "Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf":
        (43836407744, "d4634e6d84f0ebb0940be15c90d3790bf6464e3dea3a1cddc567dc0e83ad8833"),
}
# MODEL-UPDATE: UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 at the same revision (sizes and SHA-256: the Hub's LFS pointers; shards
# 2 and 3 are byte-identical across the three)
UNSLOTH_BIG_SHARDS = {
    "Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf":
        (10946618, "610922cdb1afe1094e95d7a3e86b12ee33317ebbf7320ac9344e21b6ae4bb69f"),
    "Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00006.gguf":
        (682434912, "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e"),
    "Qwen3.8-Flash-Next-UD-Q5_K_XL-00003-of-00006.gguf":
        (54400261312, "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20"),
    "Qwen3.8-Flash-Next-UD-Q5_K_XL-00004-of-00006.gguf":
        (49990245824, "9ee6bbe462e6830864382d629101490625b1c95afa15492b7ad550c7bed2dd13"),
    "Qwen3.8-Flash-Next-UD-Q5_K_XL-00005-of-00006.gguf":
        (49882416192, "0b2437f661f584030cb5aeb8fb1bb70f6422518a6746bfcc0304167c7b6b8beb"),
    "Qwen3.8-Flash-Next-UD-Q5_K_XL-00006-of-00006.gguf":
        (3320101792, "55dd96c5ad0863b06b6393151b9ad0ac727b8d58a62e02a296ca5d5ddbfee4a3"),
    "Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf":
        (10946624, "8bdc6bad55b6699f46f60708829932ff4018d7ac9bd309c388534fa31753bdb7"),
    "Qwen3.8-Flash-Next-UD-Q6_K_XL-00002-of-00006.gguf":
        (682434912, "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e"),
    "Qwen3.8-Flash-Next-UD-Q6_K_XL-00003-of-00006.gguf":
        (54400261312, "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20"),
    "Qwen3.8-Flash-Next-UD-Q6_K_XL-00004-of-00006.gguf":
        (49814108512, "0ea4b599880a5a52fcd9c188ba1443f646c69c96571904ddbd6a79246a01a997"),
    "Qwen3.8-Flash-Next-UD-Q6_K_XL-00005-of-00006.gguf":
        (49419317344, "9948e81ae8368144b135a7403d8c0f2cf9a6c2f9f692313865855b2832e696c9"),
    "Qwen3.8-Flash-Next-UD-Q6_K_XL-00006-of-00006.gguf":
        (14838313984, "e4ae255234f42b18012f6d6eec5bf615b57479b7e0a0233c47436a321ffeec3f"),
    "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf":
        (10946624, "2dabcbb53ca537a7947bc7d20414fd464eeaf4d66d43021b5b2556cc87544ad2"),
    "Qwen3.8-Flash-Next-Q8_0-00002-of-00006.gguf":
        (682434912, "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e"),
    "Qwen3.8-Flash-Next-Q8_0-00003-of-00006.gguf":
        (54400261312, "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20"),
    "Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf":
        (49446841216, "bfa634025fabbd2658bf7694bc80b90e571699c768723f844c934c7ef06c691a"),
    "Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf":
        (49668930400, "232a8f14cc0fa4262e7efe8593774b136fe40909e39c7a020342ddaa27259a97"),
    "Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf":
        (34015618784, "538a93bca918064983409a41187ad4c68640f9aced6f29564da8f551bf86d7a5"),
}
UNSLOTH_ENGINE = (0, 1, 32)     # the first engine setup configures for UD-Q4_K_XL (0.1.31 ran it by hand)
UNSLOTH_RAM_LEFT_GB = 24        # RAM beside the budget: the OS, the engine, and the file cache the rest is read through
UNSLOTH_MIN_RAM_GB = 48         # the RAM-budget mode below which setup says an Unsloth file does not fit (UD-Q4_K_XL's floor)
# Contexts past 262144 (the model's trained length) extend it by rope scaling: for the context it will
# serve the setup resolves the method (yarn, or one question when interactive) and derives the factor
# from the final context (final / 262144, at least 1) itself (below), keeps an explicit
# --rope-scaling/--rope-scale, and refuses an explicit --rope-scaling none there - the stock angles past
# the trained range are out of spec.
# 204800 (200K) sits between 128K and 256K: it is inside the trained 262144, so it needs no rope scaling and
# costs ~2.8 GB of 8-bit KV with IQ3_S (vs ~3.6 GB at 256K) - a middle step for PCs that cannot hold 256K.
CONTEXTS = [8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288]
# The model families: the same architecture, weights in the same three GSQ-RCO sizes, different files.
# drafter files beside the models (their sizes and SHA-256 in EXTRA_FILES, below)
QWEN4_MTP_FILE = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
FN_DFLASH_FILE = "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf"
FAMILIES = {
    "qwen": {"title": "Qwen3.8-Flash-Next", "by": "Qwen; GSQ-RCO quants by ISTA-DASLab",
             "about": "the original model",
             "hf": hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF") + "{q}/",
             "file": "Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf", "tag": "",
             "mmproj_hf": hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
             "mmproj": "mmproj-Qwen3.8-Flash-Next-BF16.gguf", "name": "qwen3.8-flash-next",
             # the DGX Spark: the DFlash 2 drafter and copy drafting, as Unsloth's family (measured with IQ3_XXS, 0.1.3:
             # the README's prompt 35.2 -> 82.4 tok/s, new code 34.3 -> 91.9, rewriting 33.5 -> 276.7, prose 34.2 -> 43.5)
             "drafter": (FN_DFLASH_FILE, "flash-next-dflash2", "--dflash", 0.4),
             "draft_args": ["--dflash-draft", "7", "--dflash-pmin", "0.5", "--lookup", "64", "--lookup-min", "12"],
             "drafter_unified_only": True},
    "swift": {"title": "Swift 1.5", "by": "UkisAI's fine-tune of Qwen3.8-Flash-Next",
              "about": "thinks much shorter (-63% thinking tokens, 1.8x sooner answers by its authors' numbers)",
              "hf": hf("ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
              "file": "Swift-Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf", "tag": "swift-",
              "mmproj_hf": hf("ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
              "mmproj": "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf", "name": "swift-1.5",
              "license": "Swift Open License 1.0: https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
              # the DGX Spark: the same drafting (Swift IQ3_XXS: the README's prompt 34.9 -> 78.3 tok/s, new code 30.0 ->
              # 72.8, rewriting 33.3 -> 288.2, prose 29.2 -> 35.5; the drafter is Flash-Next's, Swift a fine-tune of it)
              "drafter": (FN_DFLASH_FILE, "flash-next-dflash2", "--dflash", 0.4),
              "draft_args": ["--dflash-draft", "7", "--dflash-pmin", "0.5", "--lookup", "64", "--lookup-min", "12"],
              "drafter_unified_only": True},
    # ISTA-DASLab's expert-pruned release: half of each layer's experts removed, chosen for code, agentic tool use and
    # vision; its shard 2 (the n-gram table) and vision encoder are the original's files, shared with it
    "coder": {"title": "Qwen3.8-Flash-Next Coder", "by": "ISTA-DASLab's coding version",
              "about": "half the experts (code, tools, images kept): needs ~32 GB of RAM, faster; weaker outside coding",
              "hf": hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF") + "{q}/",
              "file": "Qwen3.8-Flash-Next-GSQ-RCO-{q}-0000{i}-of-00002.gguf", "tag": "coder-",
              "mmproj_hf": hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF"),
              "mmproj": "mmproj-Qwen3.8-Flash-Next-BF16.gguf", "name": "qwen3.8-flash-next-coder",
              "profile": "expert-profile-coder.bin",
              # the DGX Spark: the same drafting (IQ1_M, 0.1.3: the README's prompt 33.7 -> 74.4 tok/s, new code 33.6 ->
              # 83.8, rewriting 32.2 -> 313.5, prose 33.6 -> 40.4; the drafter is Flash-Next's, unchanged by the pruning)
              "drafter": (FN_DFLASH_FILE, "flash-next-dflash2", "--dflash", 0.4),
              "draft_args": ["--dflash-draft", "7", "--dflash-pmin", "0.5", "--lookup", "64", "--lookup-min", "12"],
              "drafter_unified_only": True},
    # Unsloth's UD-IQ4_XS (three shards, #621), UD-Q4_K_XL (four), UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 (six) of the original
    # model (docs/QUANTS.md): regular choices since f-quants; the shard count and "vision" are per model (MODELS)
    "unsloth": {"title": "Qwen3.8-Flash-Next (Unsloth)", "by": "Unsloth's 4- to 8-bit quantizations",
                "about": "UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL or Q8_0 (94 to 188 GB downloads): every expert in "
                         "RAM from ~80 GB (UD-IQ4_XS) to ~136 GB (Q8_0) of RAM, else part of them read from the SSD",
                "hf": hf("unsloth/Qwen3.8-Flash-Next-GGUF") + "{q}/",
                "file": "Qwen3.8-Flash-Next-{q}-0000{i}-of-00004.gguf", "shards": 4, "tag": "unsloth-",
                "mmproj_hf": hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"),
                "mmproj": "mmproj-Qwen3.8-Flash-Next-BF16.gguf", "name": "qwen3.8-flash-next-unsloth",
                "vision": True, "pack_args": ["--compat-bf16"],
                # where the GPU shares the memory (the DGX Spark): the DFlash 2 drafter and copy drafting; measured with
                # UD-IQ4_XS: writing new code 27 -> 69 tok/s, rewriting 28 -> 238, prose 27 -> 40; the server benchmark's
                # chat 29.5 -> 41.9, agent turns 26.0 -> 32.2 (its prompt speed the same)
                "drafter": (FN_DFLASH_FILE, "flash-next-dflash2", "--dflash", 0.4),
                "draft_args": ["--dflash-draft", "7", "--dflash-pmin", "0.5", "--lookup", "64", "--lookup-min", "12"],
                "drafter_unified_only": True,
                "sha256": {**UNSLOTH_SHARDS, **UNSLOTH_IQ4_XS_SHARDS, **UNSLOTH_BIG_SHARDS}},
    # Qwen3.6-35B-A3B (general.architecture qwen35moe): one GGUF file, no PLE table (no --ple-gguf), its MTP draft
    # layer inside the file (blk.40: --mtp is the model file, nothing else is fetched), the pack built like Unsloth's
    # (--compat-bf16).  Images: the stock encoder (tools/vision) reads Qwen3.6's mmproj, bartowski's copy for its
    # distinct name (Unsloth's is "mmproj-BF16.gguf"); two cards only when asked (QWEN36_TWO_GPUS); its batched prompt path is
    # NVIDIA-only (sm_75+) and it has not been run on AMD.  Suggested where no Flash-Next size fits the RAM (qwen36_recommended).
    "qwen36": {"title": "Qwen3.6-35B-A3B", "by": "Qwen's smaller MoE; Unsloth's GGUFs with its MTP layer",
               "about": "a smaller model for 16-32 GB of RAM and 8-12 GB cards (18 GB download)",
               "hf": hf("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"), "file": "Qwen3.6-35B-A3B-{q}.gguf", "shards": 1,
               "tag": "qwen36-", "mmproj_hf": hf("bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"),
               "mmproj": "mmproj-Qwen_Qwen3.6-35B-A3B-bf16.gguf", "name": "qwen3.6-35b-a3b",
               "pack_args": ["--compat-bf16"], "sha256": QWEN36_FILES, "profile": "expert-profile-qwen36.bin",
               "license": "Apache 2.0: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
               "own_mtp": True, "ple": False, "two_gpus_opt_in": True, "nvidia_only": True},
    # Ornith-1.5-35B-A3B: a fine-tune of the same architecture (agentic coding), the same engine path as qwen36 (its
    # draft layer in the file, no PLE, two cards opt-in, NVIDIA's batched prompt path); the Qwen3.6 expert profile and draft
    # vocabulary apply (the same geometry and tokenizer).  Images: bartowski's mmproj of it.
    "ornith": {"title": "Ornith-1.5-35B-A3B", "by": "ornith-ai's agentic-coding fine-tune of the same 35B-A3B model",
               "about": "Qwen3.6-35B-A3B's size, tuned for coding agents (19 GB download)",
               "hf": hf("bartowski/Ornith-1.5-35B-A3B-GGUF"), "file": "Ornith-1.5-35B-A3B-{q}.gguf", "shards": 1,
               "tag": "ornith15-", "mmproj_hf": hf("bartowski/Ornith-1.5-35B-A3B-GGUF"),
               "mmproj": "mmproj-Ornith-1.5-35B-A3B-bf16.gguf", "name": "ornith-1.5-35b-a3b",
               "pack_args": ["--compat-bf16"], "sha256": ORNITH_FILES, "profile": "expert-profile-qwen36.bin",
               "license": "MIT: https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B",
               "own_mtp": True, "ple": False, "two_gpus_opt_in": True, "nvidia_only": True},
    # Qwen3.6-35B-A3B in bartowski's GGUFs (each with the MTP layer, stored Q8_0) and KAT-Coder-V2.5-Dev, Kwaipilot's
    # coding fine-tune of it, in Myric's APEX GGUFs with Qwen3.6's draft layer: the same engine path as qwen36.  Their
    # sizes are MORE_SIZES (docs/QWEN35MOE_GGUFS.md).  Their tags must not start with another family's ("qwen36-").
    # Images: Qwen3.6's mmproj for both (Myric publishes none; KAT i-quality-v2 read pictures right with it).
    "qwen36-bartowski": {"title": "Qwen3.6-35B-A3B (bartowski)", "by": "the same model in bartowski's GGUFs",
                         "about": "16 sizes, 12-38 GB downloads, each tested against llama.cpp",
                         "hf": hf("bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"), "file": "Qwen_Qwen3.6-35B-A3B-{q}.gguf",
                         "shards": 1, "tag": "bartowski-qwen36-", "mmproj_hf": hf("bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"),
                         "mmproj": "mmproj-Qwen_Qwen3.6-35B-A3B-bf16.gguf", "name": "qwen3.6-35b-a3b-bartowski",
                         "pack_args": ["--compat-bf16"], "sha256": BARTOWSKI36_FILES,
                         "profile": "expert-profile-qwen36.bin",
                         "license": "Apache 2.0: https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
                         "own_mtp": True, "ple": False, "two_gpus_opt_in": True, "nvidia_only": True},
    "kat-coder": {"title": "KAT-Coder-V2.5-Dev", "by": "Kwaipilot's agentic-coding fine-tune of Qwen3.6-35B-A3B",
                  "about": "Myric's APEX GGUFs with Qwen3.6's draft layer (21 GB download)",
                  "hf": hf("Myric/KAT-Coder-V2.5-Dev-MTP-APEX-GGUF"), "file": "KAT-Coder-V2.5-Dev-MTP-APEX-{q}.gguf",
                  "shards": 1, "tag": "kat-coder-", "mmproj_hf": hf("bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"),
                  "mmproj": "mmproj-Qwen_Qwen3.6-35B-A3B-bf16.gguf", "name": "kat-coder-v2.5-dev",
                  "pack_args": ["--compat-bf16"], "sha256": KAT_FILES, "profile": "expert-profile-qwen36.bin",
                  "license": "Apache 2.0: https://huggingface.co/Myric/KAT-Coder-V2.5-Dev-MTP-APEX-GGUF",
                  "own_mtp": True, "ple": False, "two_gpus_opt_in": True, "nvidia_only": True},
    # MODEL-UPDATE Phase 4: the original model with NVFP4 experts, as ready-made packs (NVFP4_REPOS): the files come
    # as the engine reads them (no GGUF to pack), each size has its own repository ("repo" in MODELS)
    "nvfp4": {"title": "Qwen3.8-Flash-Next (NVFP4)", "by": "NVFP4 packs by sergqwer (strata-nvfp4)",
              "about": "4-bit NVFP4 experts, NVIDIA cards; a 128 GB download, ~80 GB of RAM to keep every expert in RAM",
              "tag": "nvfp4-", "name": "qwen3.8-flash-next-nvfp4", "ready": True,
              "mmproj_hf": hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"), "mmproj": "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
              "mmproj_sha256": (907543008, "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0")},
}
MMPROJ = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
# Momoe: families on Momoe's ggml engine (src/metal; momoe-cuda on Linux with an NVIDIA card): architectures Strata's
# engine does not run.  One GGUF, no pack (only its tokenizer), the routed experts in a VRAM pool the engine sizes
# itself and the rest computed on the CPU from the mapped file (docs: src/metal/README.md).
BOLT_FILES = {
    "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-IQ3_XXS.gguf":
        (31561116672, "ab8be730b85721d32aca61a81252cc95e682efd93cb8363fee425e4a90bc5cf5"),
    "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q3_K_XL.gguf":
        (39027158016, "51077d511c769efb299073cc7b33d31bb007eb4fdaed60938dc1133146b708e3"),
}
# LFM2.5-24B-A2B (Liquid AI; Unsloth's GGUFs): 24B, 2.4B active, one file per size (bytes, SHA-256)
LFM25_FILES = {
    "LFM2.5-24B-A2B-UD-IQ2_M.gguf": (7535313152, "54d861a1245d460389e971112e07f9313d75778ba96e12880594f2352a83a992"),
    "LFM2.5-24B-A2B-UD-IQ3_XXS.gguf": (8959328480, "e06694b1f0bb322ecfde6bf9af260d2f2047ed1b30bbfdd04d97bf55472bfeec"),
    "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf": (14876901632, "a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8"),
}
# LFM2.5-8B-A1B (Liquid AI; Unsloth's GGUFs): 8.3B, 1.5B active
LFM25_8B_FILES = {
    "LFM2.5-8B-A1B-UD-IQ3_XXS.gguf": (3272339040, "f460496b7cf64a2cadc951e89884eb7509c0aae32f9f62062d42ebb415cfa675"),
    "LFM2.5-8B-A1B-UD-Q4_K_XL.gguf": (5351583328, "ee7c5e925a04cd672868959e48d199b66d6dcb9f90afe64f219856189e83b27e"),
    "LFM2.5-8B-A1B-Q8_0.gguf": (9010196064, "ec11666b6129f0b4fe893760b66797f22e1c478a561b40e365f2b6930729b8d2"),
}
# GLM-5.3-Flash (zai-org, MIT; Unsloth's GGUFs): 320B, 18B active.  Split files in a folder per size: (path in the
# repository, bytes, SHA-256).  Momoe's engine runs it on a GPU that shares the system's memory (the DGX Spark: the
# experts it cannot hold read from the SSD directly, --direct-io) or, on a separate card, from the file cache (the whole
# file in RAM)
GLM53_FILES = {
    "UD-IQ2_XXS": [
        ("UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf", 9429984, "337870cefce5fb34b2aa3ade54a0fbf61676697f7f9a906670c20edde74561f4"),
        ("UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00002-of-00004.gguf", 49896298080, "d51a3d9ca05022d53e71753df75ee64ed5fd4e47655650ae023e9717b3ec158d"),
        ("UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00003-of-00004.gguf", 49248507840, "89180f13784dc1128586b98adf1ca876279881a20bc4f01747703ce352563372"),
        ("UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00004-of-00004.gguf", 2690716000, "9e0ef47daa1fdffce3cf2ac1594ce4634d176ad018be6e692729757f38d5fbf6")],
    "UD-IQ4_XS": [
        ("UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf", 9429984, "c2f3b6ab98d3df844f322ea376059202d2eaeedcee1f0eff455345b86a137dbd"),
        ("UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00002-of-00005.gguf", 49989334176, "7d64cf0395672c4322012841abec502ea7e20518299bb5e3069003f06f9e6de9"),
        ("UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00003-of-00005.gguf", 49607025280, "7c2c63c9c30f8060428fdf2ac935dbf2ee9ad8f771d62b6ae47a7f7f2c1520e7"),
        ("UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00004-of-00005.gguf", 49486530144, "06c90f191871317c92dd9d25a353b687aed44c50f3ac6c713e9fe410bc2d26dd"),
        ("UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00005-of-00005.gguf", 7729791616, "66ebf9ec85e04d3f44af674ae4f694acbc89cc53db75e42f2f4d3646bf321c0d")],
    "UD-Q3_K_XL": [
        ("UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf", 9429984, "be89305a221c1449cf9a5a84b5c492520a7fb23a3af1b2178a20ecf0b6ecae76"),
        ("UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00002-of-00004.gguf", 49609243584, "310b5bef056c5cc61d98e1845feac97e35d0a5aa412fca354b6cd597d66b486e"),
        ("UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00003-of-00004.gguf", 49623486016, "eacaab11505a25f00e78b4dce64795cc38bc25839372ec586745af0261673a0c"),
        ("UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00004-of-00004.gguf", 48293762496, "c650640c9f94f5f1662ac84b803405db3265ee9fc24ffe56670bb0eafd632d00")],
    "UD-IQ3_XXS": [
        ("UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf", 9429984, "632f4fabe03ea73d20c299c8ef00c4a16e47dd9ab3f1750a8585b92eb70dfa74"),
        ("UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00002-of-00004.gguf", 49261511584, "a4dba331fe92ffbd71317839cc1452c57f0b5b3f971a9e96ee5107f9a615cdac"),
        ("UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00003-of-00004.gguf", 49075832480, "5b728b5b263c662201ef4a4a2b12fb509fe230d012418d0ed37c220a8a5aa230"),
        ("UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00004-of-00004.gguf", 22020797792, "4b6d16e0d1381e1b4b7eeb6c9799671bf98153a995be12e75e3da93cd97981d2")],
}
# Ornith-1.5-122B (ornith-ai, MIT; Unsloth's GGUFs): Qwen3.5-122B-A10B's architecture (qwen35moe), ~10B active.  Strata's
# engine cannot run it (n_embd 3072): Momoe's ggml engine does, the CPU computing the experts the card does not hold
# (momoe-cuda picks that or copying them in by a trial, src/metal/README.md)
ORNITH122_FILES = {
    "Ornith-1.5-122B-UD-IQ3_XXS.gguf": (49515667712, "027a9a480e8bcc6079fcf834e368467a169953561fb4b98dc9528d6185c8a438"),
}
# Ling-3.0-flash (inclusionAI, 124B-A5.1B; bartowski's GGUFs) and Sante, its healthcare fine-tune: KDA + MLA with RoPE
# + 512 experts in 8 groups, a shared one.  Momoe's ggml engine runs them as bailingmoe3 (src/metal: ling)
LING3_FILES = {
    "IQ3_XXS": [
        ("Ling-3.0-flash-IQ3_XXS/Ling-3.0-flash-IQ3_XXS-00001-of-00002.gguf", 39875464736,
         "047ab76de550f1b589278c5f0d2e7904f1f5f94a9d31188ab67f1e0185362a37"),
        ("Ling-3.0-flash-IQ3_XXS/Ling-3.0-flash-IQ3_XXS-00002-of-00002.gguf", 14243040800,
         "a72b6c41b0e7b9606612459d7d30d790e315c9840d130c624e2733811dff673d")],
}
LING3SANTE_FILES = {
    "IQ3_XXS": [
        ("Ling-3.0-flash-Sante-IQ3_XXS/Ling-3.0-flash-Sante-IQ3_XXS-00001-of-00002.gguf", 39474010144,
         "f5a7840771378e541981ea5250d0de0900b58413c3f5d653fcaf6a142c53a6b1"),
        ("Ling-3.0-flash-Sante-IQ3_XXS/Ling-3.0-flash-Sante-IQ3_XXS-00002-of-00002.gguf", 16195273472,
         "3e086f29e8c0e72f2e78653c41fbbdd4574c2cb978ec67d965711dd812e85966")],
}
# Ling-3.2-air (inclusionAI, 124B-A5.5B; bartowski's GGUFs): Ling-3.0-flash's architecture from the VL checkpoint (its
# M-RoPE, rotated NeoX-style for text; pictures not read)
LING32AIR_FILES = {
    "IQ2_M": [("Ling-3.2-air-IQ2_M.gguf", 47052940608, "00cfc0a9c1560ce54078eb115bc338b94a4234a28cfd831b7331f58c6a53aa13")],
    "IQ3_XXS": [
        ("Ling-3.2-air-IQ3_XXS/Ling-3.2-air-IQ3_XXS-00001-of-00002.gguf", 39474012960,
         "27d38237f31e73f4b0d15fd064f7a54d3a8c7ea671e41390bab7bd32341515c4"),
        ("Ling-3.2-air-IQ3_XXS/Ling-3.2-air-IQ3_XXS-00002-of-00002.gguf", 16195273472,
         "c2bb553b4e924aa3af5cad1348e9a11af9109342c610c0fed7c644e2cb3ef05e")],
    "IQ4_XS": [
        ("Ling-3.2-air-IQ4_XS/Ling-3.2-air-IQ4_XS-00001-of-00002.gguf", 40000056512,
         "b95da42626fd27d1b872ff96ee5f5ab21c5db060e9a4eb9536682140fb797050"),
        ("Ling-3.2-air-IQ4_XS/Ling-3.2-air-IQ4_XS-00002-of-00002.gguf", 31106890048,
         "268e750401618ef7cabe88fab747f3e61873d235103ddfaa245519a4a0d4330c")],
    "Q4_K_M": [
        ("Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf", 39487785152,
         "ff8db6ab125f99429e8b71b2deea8e7f874665bc0ac1d2f433bae0e26d645106"),
        ("Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00002-of-00003.gguf", 39759067840,
         "eb9d2589ed048177effddf9e81e8cdd396626f826871c269e610692b094bf1f5"),
        ("Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00003-of-00003.gguf", 1147331328,
         "a23be9904fc1186cd025801a6ac3877e5a478a93b2d743b4b5040308c6b7774f")],
}
# GigaChat4-37B-A4B (Giga / SberDevices, 37B-A4B; ai-sage's own GGUFs, one file each in a folder): Gated DeltaNet + MLA
# blocks with a lightning indexer (DeepSeek's sparse attention) + 192 experts, a shared one.  Momoe's ggml engine runs it
# as gigachat4 (src/metal: giga; llama.cpp's PR #32767 its reference)
GIGACHAT4_FILES = {
    "Q4_K_M": [("GigaChat4-37B-A4B-Q4_K_M/GigaChat4-37B-A4B-Q4_K_M.gguf", 23253070016,
                "336fd6c4e50494aa24f38efb50bee76a08052e664b691df67bc068eecbf6c80a")],
    "Q6_K": [("GigaChat4-37B-A4B-Q6_K/GigaChat4-37B-A4B-Q6_K.gguf", 31483633856,
              "3b0fe6573f2e4051ff10f30e5e5f01c900afc36359f3a31f0694320cee9f51e0")],
    "Q8_0": [("GigaChat4-37B-A4B-Q8_0/GigaChat4-37B-A4B-Q8_0.gguf", 40737835200,
              "7ad7fcf484bc02059e553128a99a0233d3a2dd16c93046c7307dd267dc8a1eac")],
}
# Mistral 5 NemoChonk Nano (95.2B, 6.7B active; Unsloth's GGUFs, rev 230bd636): three residual streams around gated
# delta-product and sparse MQA blocks, 512 latent experts (10 used) in MXFP4.  Momoe's ggml engine runs it as nemochonk
# (src/metal: nc)
NEMOCHONK_FILES = {
    "UD-IQ2_XXS": [("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", 26760020512,
                    "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839")],
    "UD-Q2_K_XL": [("NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf", 38325811744,
                    "fd09188dc98e3e33729367362be9d7287440c0c5a727de7b8f621d54efbad329")],
    "UD-IQ3_XXS": [("NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf", 41400149536,
                    "188ff74867fc4e4658269c961164232537bb8a7bc1666b6d91a780c1a5861e29")],
    "UD-Q3_K_XL": [("NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf", 49906151968,
                    "47fc2bff47fa9bfa7298aac15229bb436e843fd4d1340b29928a1d7f48687821")],
    "UD-Q4_K_XL": [("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", 49524185280,
                    "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d"),
                   ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", 3858659584,
                    "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4")],
}
# Hy4-flash (Tencent, 220B: 155.5B of trunk with 512 experts a block, 16 used, + 63.5B of Engram tables; Project
# Maya's GGUFs): iHC, gated MLA with sinks (sliding-window and sparse blocks, a pooled indexer), latent experts, the
# Engram.  Each size is its model file and the same FP8 Engram table (the second file), read from the SSD as needed.
# Momoe's ggml engine runs it as hy_v4_flash (src/metal: hy4)
HY4_TABLE = ("-00002-of-00002.gguf", 63360616160, "5819578b52eb1cda0945a716e0575331406d976b6eebc74db8544b3d478ad244")
HY4_FILES = {
    q: [(f"{q}/Hy4-Flash-{q}-{t}-00001-of-00002.gguf", n, h),
        (f"{q}/Hy4-Flash-{q}-{t}" + HY4_TABLE[0], HY4_TABLE[1], HY4_TABLE[2])]
    for q, t, n, h in (
        ("Maya-XS", "IQ2_XXS", 44786173984, "18fcc5224d5f882ed3f6e6619b508b9eeec87e88cb714557091bf6baf64e7d4d"),
        ("Maya-S", "IQ2_S", 52970756096, "80843b8df8e6ce4c1f4d768b42b717a6862ef1d91c06ae9083411b537d6b816e"),
        ("Maya-M", "IQ3_XXS", 68391812128, "9ef12ab340a06b631069f99b9faccc9e99b686cf9d98b74bb872c4923e4732af"),
        ("Maya-L", "IQ4_XS", 89512229920, "5f47ce10c0cb6186ec34036cd5eae47b662b780933abca9f1db0db2770799c17"))
}
# Hy4's MTP block: Maya's files have none; AngelSlim's Q4_K_M_MTP_Q8_0 first file carries it as blk.42 (3.7 GiB, its
# experts Q8_0), read from that file as it is (--mtp-gguf; the rest of the file is not used)
HY4_MTP_FILE = "Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf"
# Qwen4-35B-A3B's MTP layer (Unsloth's file beside the model's) and Qwen3.8-Flash-Next's DFlash 2 drafter (incoai's
# GGUF of its drafter: a third-party conversion), for momoe-cuda / momoe-metal where the GPU shares the memory
EXTRA_FILES = {HY4_MTP_FILE: ("AngelSlim/Hy4-flash-GGUF", 101480367104,
                              "7885e381b4b226e2bd7e709e3fd49685d24202f0836df83f5d0c43fd879cf4b0"),
               QWEN4_MTP_FILE: ("unsloth/Qwen4-35B-A3B-GGUF", 2006805984,
                                "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"),
               FN_DFLASH_FILE: ("incoai/Qwen3.8-Flash-Next-DFlash2-GGUF", 362124704,
                                "2f174e593998c77df0eb7ca13961915a26f25f7944d784a1838e1856e857ff0d")}
# Flint (Recursive, 40B-A2.5B, for coding agents; Unsloth's GGUFs): GQA attention with sinks (35 sliding-window blocks,
# 14 full), 256 experts + a shared one.  Momoe's ggml engine runs it as an lfm2moe variant (src/metal: flint)
# Qwen4-35B-A3B (qwen4exp, as Flash-Next): each size is the model's file and the per-layer n-gram table's (the same
# IQ4_NL table, byte for byte, in every size here: Unsloth's engram/README.md)
QWEN4_TABLE = ("Qwen4-35B-A3B-{q}-00002-of-00002.gguf", 11520258240,
               "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
QWEN4_FILES = {q: [(f"{q}/Qwen4-35B-A3B-{q}-00001-of-00002.gguf", n, h),
                   (f"{q}/" + QWEN4_TABLE[0].format(q=q), QWEN4_TABLE[1], QWEN4_TABLE[2])]
               for q, n, h in (
                   ("UD-IQ3_XXS", 17301864544, "0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4"),
                   ("UD-IQ4_XS", 20516282464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
                   ("UD-Q4_K_XL", 25096552544, "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"))}
# Files a newer pin replaced, still accepted where they are already on a disk: {local name: [(bytes, SHA-256, why)]}.
# Qwen4-35B-A3B: Unsloth's Dynamic v3.5 quants and the retrained MTP layer (2026-12-28, pin e1bd2361) replaced the files
# of the 2026-12-04 pin (85a51187).  A model file of the old pin is used as it is (measured on the RTX 4070 Ti against
# the Q8_0, the same top token at 4,995 positions: UD-Q4_K_XL 91.79% old / 91.57% new, UD-IQ3_XXS 88.19% / 88.91%).
# The old MTP file is replaced where setup downloaded it (2 GB: the retrained layer is what --mtp 3 needs) and used
# with --mtp 1 in a folder of the person's own (--gguf-dir, which setup never changes): QWEN4_OLD_MTP.
PREVIOUS_FILES = {
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf": [(17214963808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb", "Unsloth's 2026-12-04 file")],
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": [(20516282464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", "Unsloth's 2026-12-04 file")],
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": [(24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8", "Unsloth's 2026-12-04 file")],
    "mtp-Qwen4-35B-A3B-Q8_0.gguf": [(2006805984, "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89", "Unsloth's 2026-12-04 MTP layer")],
}
# ...and every other file any MoMoE commit pinned (data/released_files.json, tools/released_files.py) whose version
# setup does not offer now: an earlier version of that file, used as it is where it is already on a disk.  (A version
# another family offers now is never taken for an earlier one: five families' image encoders are all mmproj-BF16.gguf)
RELEASED_FILES = ROOT / "data" / "released_files.json"
try:
    for _n, _vs in json.loads(RELEASED_FILES.read_text(encoding="utf-8")).get("files", {}).items():
        _have = {(x[0], x[1]) for x in PREVIOUS_FILES.get(_n, ())}
        _old = [(v["bytes"], v["sha256"], "an earlier MoMoE version's file") for v in _vs
                if v.get("offered_now") is False and (v["bytes"], v["sha256"]) not in _have]
        if _old:
            PREVIOUS_FILES[_n] = [*PREVIOUS_FILES.get(_n, ()), *_old]
except (OSError, ValueError, KeyError, TypeError):
    pass                                               # (a copy without the record: the families' own allowances only)
REPLACE_PREVIOUS = {"mtp-Qwen4-35B-A3B-Q8_0.gguf"}    # (downloaded again where setup downloaded it)
QWEN4_OLD_MTP = "1"                                    # (the old layer's own drafts: --mtp 2 and 3 measured no faster)


def previous_by_hash(f: Path) -> tuple | None:
    """previous_version, else - a file of an earlier pin's size that no mark speaks for (--draft FILE: used where it is,
    not checked) - its SHA-256 against PREVIOUS_FILES, kept in its mark."""
    p = previous_version(f)
    if p is not None or f.name not in PREVIOUS_FILES or not f.is_file():
        return p
    m = mark_file(f)
    if m.exists():
        return None                                    # (checked before: not an earlier version)
    sizes = [x for x in PREVIOUS_FILES[f.name] if x[0] == f.stat().st_size]
    if not sizes:
        return None
    digest = _hash_file(f, sizes[0][0])
    try:
        mark(f, f"sha256 {digest}")
    except OSError:
        pass
    return next((x for x in sizes if x[1] == digest), None)


def previous_version(f: Path) -> tuple | None:
    """The PREVIOUS_FILES entry a file's finish mark names (a file already checked once), else None."""
    if f.name not in PREVIOUS_FILES:
        return None
    try:
        text = mark_file(f).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return next((p for p in PREVIOUS_FILES[f.name] if f"sha256 {p[1]}" in text), None)


FLINT_FILES = {
    "flint-UD-IQ3_XXS.gguf": (14535427520, "7a0a095dde1d931063a5d571e19497d997edbc783eb1ed6b86529bfab9d94804"),
    "flint-UD-Q4_K_XL.gguf": (25054688704, "63c2ecc461ca545134b670c660e76fa20f47240f8d39b6510bfd21c4dd6e072f"),
}
# Nemotron 3.5 Lightning 30B-A3B (NVIDIA; Unsloth's GGUFs): Bolt's Mamba-2 + attention + MoE without its latent
# projections, 128 experts, 3B active (src/metal: nemotron_h_moe)
LIGHTNING_FILES = {
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf": (19758307392, "f3e042bb0e6c0081d37b87aa97f24b645b20cd80459dc629ea1b71b5bb46bd10"),
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf": (25505724480, "112bf957489a497c18f60bf8bd44ee1dfa05e87368b8ed7f68998a4e38f275c9"),
}
# Gemma 4 26B-A4B (Google; Unsloth's GGUFs): sliding-window + full attention, a dense GELU FFN beside a 128-expert MoE,
# 4B active (src/metal: gemma4)
GEMMA4_FILES = {
    "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf": (11416548832, "3b7aec683e176e1d957d007e0fb590611d82aec4db358d99b7f9714b6bc7bfc2"),
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf": (17010980576, "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"),
}
# MiMo-V2.5 (Xiaomi, 310B-A15B; Unsloth's GGUFs): GQA attention (8 full blocks, 40 sliding-window, sinks) + 256 experts,
# 15B active.  Momoe's ggml engine runs it as a flint variant (src/metal: mimo)
MIMO25_FILES = {
    "UD-IQ2_XXS": [
        ("UD-IQ2_XXS/MiMo-V2.5-UD-IQ2_XXS-00001-of-00003.gguf", 5953760,
         "361f5fbffbff4b5273a3984f1a488ba8160adc4a0879420a2495b66f17d59f84"),
        ("UD-IQ2_XXS/MiMo-V2.5-UD-IQ2_XXS-00002-of-00003.gguf", 49525684032,
         "e67f0ccf61539d5ba21a9c60fd8c37cff9e58eda129d97a9f2ac53d99872ecf4"),
        ("UD-IQ2_XXS/MiMo-V2.5-UD-IQ2_XXS-00003-of-00003.gguf", 46948527360,
         "35a32af82acc03ef94c0baf9e8c1f21c2eb9a1ba13f2991162e9fb134acaba3b")],
}
# MiMo-V2.6-Flash-MOPD (Xiaomi, September 2026: V2.5's architecture and shapes, trained further; MOPD is its last stage,
# which also stops repeated tool calls), AesSedai's MoE quants (the experts per layer from IQ1_M to IQ3_XXS, the rest Q6_K /
# Q8_0; their measured perplexity against the MXFP4 original: BPW2.5 +10.5%, BPW3.0 +5.5%, BPW2.0 +27%)
MIMO26_FILES = {
    "BPW2.5": [
        ("BPW2.5/MiMo-V2.6-Flash-MOPD-BPW2.5-00001-of-00003.gguf", 5948960,
         "6df053289eda85149e675c9fea9ba4af686cc65d222c7aed32908b34ce046b07"),
        ("BPW2.5/MiMo-V2.6-Flash-MOPD-BPW2.5-00002-of-00003.gguf", 49505244992,
         "d9f0aaa92061139854a8b2d08efa1a02f468ba19aae11a762487f4111679d9c5"),
        ("BPW2.5/MiMo-V2.6-Flash-MOPD-BPW2.5-00003-of-00003.gguf", 47228677376,
         "b85b2fc09303ad08fb48137da832700f0bcf8e557fb8d09c0504fa1c167eb10b")],
}
# MiniMax M3.1 Flash (MiniMax, 428B-A23B; Unsloth's GGUFs): GQA attention with MiniMax Sparse Attention (an indexer picks a
# token's 16 best blocks of 128 positions), 128 experts (4 a token) + a shared one, swigluoai.  Momoe's ggml engine runs it as
# a flint variant (src/metal: mm3).  UD-IQ1_M is only 4% smaller (half the gate/up experts at 1 bit): not offered
MINIMAX31_FILES = {
    "UD-IQ2_XXS": [
        ("UD-IQ2_XXS/MiniMax-M3.1-Flash-UD-IQ2_XXS-00001-of-00004.gguf", 8243332,
         "1a8b46c0e135e72dfc38771f2391fee00e6b5450c968ad7c4798950be9f7e65a"),
        ("UD-IQ2_XXS/MiniMax-M3.1-Flash-UD-IQ2_XXS-00002-of-00004.gguf", 49926404000,
         "c6d04777476984e6b616f3a62c21f63e350ff7883dbbb9630fc04e847e4f04d7"),
        ("UD-IQ2_XXS/MiniMax-M3.1-Flash-UD-IQ2_XXS-00003-of-00004.gguf", 49118488576,
         "422869dd95af1dca6a91dc2a8d0f11da4e9b12a879cd3922dea241bf8c10b097"),
        ("UD-IQ2_XXS/MiniMax-M3.1-Flash-UD-IQ2_XXS-00004-of-00004.gguf", 35894753536,
         "bdb64203901f69cb706867e1b8f299169bb95cda0db7970876e9fe7d76f8275a")],
}
GGML_FAMILIES = {
    "bolt": {"title": "Nemotron 3.5 Bolt 74B-A9B", "by": "NVIDIA; Unsloth's GGUFs",
             "about": "Mamba-2 + attention + latent MoE, 9B active; a 32 GB download, ~56 GB of RAM",
             "hf": hf("unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF"),
             "file": "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-{q}.gguf", "tag": "bolt35-",
             "name": "nemotron-3.5-bolt-74b-a9b",
             # RAM: the file stays in the OS's file cache (the CPU reads the experts the GPU does not hold from it),
             # beside the server, the desktop and its programs.  Measured: UD-IQ3_XXS on 63 GB of RAM (a desktop with a
             # browser open); UD-Q4_K_XL (50 GB) did not fit there and is not offered
             "models": {"UD-IQ3_XXS": {"about": "3-bit (Unsloth Dynamic), measured", "ram_gb": 56},
                        "UD-Q3_K_XL": {"about": "3-bit, larger (not measured yet)", "ram_gb": 64}},
             "sha256": BOLT_FILES,
             "context": 65536, "min_vram_gb": 11,                        # measured on a 12 GB card
             # its image encoder (pictures, opt-in): name, bytes, SHA-256 at the pinned revision
             "mmproj": ("mmproj-BF16.gguf", 1733692672, "acad03175d80ce7caea6854795e9ecc978e86d4b4caae0125efba5f970216f4f"),
             "license": "OpenMDW-1.1: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16"},
    "glm53": {"title": "GLM-5.3-Flash 320B-A18B", "by": "Z.ai; Unsloth's GGUFs",
              "about": "KDA + sparse MLA + MoE, 18B active; for a DGX Spark (128 GB shared memory): 121-157 GB, "
                       "the experts it cannot hold read from the SSD",
              "hf": hf("unsloth/GLM-5.3-Flash-GGUF"), "tag": "glm53flash-", "name": "glm-5.3-flash",
              "parts": GLM53_FILES,
              # ram_gb: on a GPU that shares the system's memory (the store is the RAM, the rest read from the SSD:
              # measured on the DGX Spark, 121 GB); uma False: a separate card, the whole file in the file cache
              "models": {"UD-IQ4_XS": {"about": "4-bit (Unsloth Dynamic), measured on the DGX Spark", "ram_gb": 100},
                         "UD-Q3_K_XL": {"about": "3-bit, larger (not measured yet)", "ram_gb": 100},
                         # measured on the Spark (300 tokens, --mtp 3): 17.5 tok/s against UD-IQ4_XS's 11.6, the store
                         # holding ~98% of the experts it uses; its first 48 greedy tokens = llama.cpp's
                         "UD-IQ3_XXS": {"about": "3-bit, smaller and faster (Unsloth Dynamic), measured on the DGX Spark",
                                        "ram_gb": 100},
                         # a PC's size (glm53_size): its 5.9 GiB of other weights leave a 12 GB card room for the rest
                         "UD-IQ2_XXS": {"about": "2-bit (Unsloth Dynamic), smallest; measured on an RTX 4070 Ti + RTX 3060 "
                                                 "and the M1 Ultra (64 GB)",
                                        "ram_gb": 100, "auto": False}},
              # the size setup installs: faster on the Spark than UD-IQ4_XS (server, 400-token chats, --mtp 3: 15.0 / 14.6
              # tok/s greedy / sampled against 11.7 / 10.4), its first 48 greedy tokens = llama.cpp's
              "default": "UD-IQ3_XXS",
              # its own MTP block drafts 3 tokens a window (measured on the Spark, UD-IQ4_XS, greedy: 9.1 -> 10.9 tok/s,
              # 85% of the drafts accepted)
              "engine_args": ["--mtp", "3"],
              # a 12 GB card cannot start UD-IQ3_XXS alone (dense 7.2 GiB + pool + staging): two share its layers
              # (setup).  On separate cards (measured: an RTX 4070 Ti + RTX 3060, 63 GB of RAM, UD-IQ2_XXS from NVMe) the
              # pool's floor at 4 tokens' experts (16: the staging copy did not fit) and no drafting (--mtp 3: 4.4 tok/s
              # against 4.5 without, 76% of the drafts kept: a window of 4 cost 786 ms against 222 for one token)
              "context": 65536, "min_vram_gb": 16,
              "card_env": {"MOMOE_POOL_MIN_TOKENS": "4"}, "card_no_draft": True,
              # a Mac's pool this much smaller than mac_pool_gib's (33-34 GiB on a 64 GB Mac at 64K: with the other
              # weights, the staging copy, the KV cache and the compute buffers ~46-48 GiB of Metal memory, past the M1
              # Ultra's safe ~40): 25-26 there (measured on the M1 Ultra 2026-11-04 at 64K: UD-IQ2_XXS 26 GiB 5.4 tok/s,
              # UD-IQ3_XXS 25 GiB 4.6); and it drafts only from a pool of nearly every expert (the same day, a 24-31%
              # pool: --mtp 3 4.9 / 5.5 tok/s against 4.8 / 6.1 without on UD-IQ2_XXS, 3.6 / 4.0 against 3.7 / 4.9 on
              # UD-IQ3_XXS, code / medical; the Spark, whose memory holds them: 13.3 -> 19.7)
              "mac_margin_gib": 8, "mac_draft_min": 0.9,
              "mmproj": ("mmproj-BF16.gguf", 1164010176, "82b7adb44411dbb298b1c689567804e5ed0790d80f308ed8b5b6b8ac0527d2ac"),
              "license": "MIT: https://huggingface.co/zai-org/GLM-5.3-Flash"},
    "ornith122": {"title": "Ornith-1.5-122B-A10B", "by": "ornith-ai's agentic-coding model; Unsloth's GGUFs",
                  "about": "Ornith-1.5's large sibling, 10B active; a 50 GB download, ~60 GB of RAM",
                  "hf": hf("unsloth/Ornith-1.5-122B-GGUF"), "file": "Ornith-1.5-122B-{q}.gguf", "tag": "ornith122-",
                  "name": "ornith-1.5-122b-a10b",
                  # ram_gb: on a separate card the file stays in the file cache (measured: an RTX 4070 Ti, 63 GB of
                  # RAM, the X server off: 19-21 tok/s; with a desktop holding ~20 GB, 4.8): the rest from the SSD
                  "models": {"UD-IQ3_XXS": {"about": "3-bit (Unsloth Dynamic), measured; close other programs",
                                            "ram_gb": 60}},
                  "sha256": ORNITH122_FILES, "default": "UD-IQ3_XXS", "draft_args": ["--mtp", "3"],
                  "context": 32768, "min_vram_gb": 11,                    # measured on a 12 GB card
                  "mmproj": ("mmproj-BF16.gguf", 912263488, "a5ff159216cd31b8f0c034cae37fb875b6480bd96c62433b6a4109f6ed273904"),
                  "license": "MIT: https://huggingface.co/ornith-ai/Ornith-1.5-122B"},
    "ling3": {"title": "Ling-3.0-flash 124B-A5B", "by": "inclusionAI; bartowski's GGUFs",
              "about": "KDA + MLA + 512 experts, 5.1B active, a general model that thinks; a 54 GB download, ~60 GB "
                       "of RAM",
              "hf": hf("bartowski/Ling-3.0-flash-GGUF"), "tag": "ling3-", "name": "ling-3.0-flash",
              "parts": LING3_FILES,
              "models": {"IQ3_XXS": {"about": "3-bit (imatrix), measured; close other programs", "ram_gb": 60}},
              "default": "IQ3_XXS",
              # (the engine's settings as Sante's, the same architecture and shapes: see there)
              "context": 65536, "min_vram_gb": 11, "chunk": 4096, "mac_args": ["--mtp", "3"],
              "license": "MIT: https://huggingface.co/inclusionAI/Ling-3.0-flash"},
    "ling3sante": {"title": "Ling-3.0-flash Sante 124B-A5B", "by": "inclusionAI's healthcare fine-tune of Ling-3.0-flash; "
                                                                 "bartowski's GGUFs",
                   "about": "KDA + MLA + 512 experts, 5.1B active, for medical reasoning and research; a 56 GB "
                            "download, ~60 GB of RAM",
                   "hf": hf("bartowski/Ling-3.0-flash-Sante-GGUF"), "tag": "ling3sante-", "name": "ling-3.0-flash-sante",
                   "parts": LING3SANTE_FILES,
                   # ram_gb: on a separate card the file stays in the file cache (measured: an RTX 4070 Ti, 63 GB of RAM,
                   # 22.5 tok/s with ~45 GB available)
                   "models": {"IQ3_XXS": {"about": "3-bit (imatrix), measured; close other programs", "ram_gb": 60}},
                   "default": "IQ3_XXS",
                   "context": 65536, "min_vram_gb": 11,               # measured on a 12 GB card (7 MLA blocks: a small KV)
                   # its prompt chunks (measured on the RTX 4070 Ti, the server's benchmark: 16K prompts 882 / 1,192 /
                   # 1,494 tok/s at 1024 / 2048 / 4096, writing the same within the runs' spread)
                   "chunk": 4096,
                   # drafting on a Mac (measured on the M1 Ultra, a 34 GiB pool of 46.5: 16.7 -> 25.7 tok/s, the pauses
                   # spread over 2.8 tokens a window); on a 12 GB card it is slower (36.7 -> 28.0): not there
                   "mac_args": ["--mtp", "3"],
                   "license": "MIT: https://huggingface.co/inclusionAI/Ling-3.0-flash-Sante"},
    "ling32air": {"title": "Ling-3.2-air 124B-A5B", "by": "inclusionAI; bartowski's GGUFs",
                  "about": "Ling-3.0-flash's successor (KDA + MLA + 512 experts, 5.5B active), better at agent work "
                           "by its card; thinks or not per request; 47-80 GB",
                  "hf": hf("bartowski/Ling-3.2-air-GGUF"), "tag": "ling32air-", "name": "ling-3.2-air",
                  "parts": LING32AIR_FILES,
                  # ram_gb: as Ling-3.0-flash's (its 55.7 GB IQ3_XXS: 60), the file in the RAM's file cache
                  "models": {"IQ2_M": {"about": "2-bit (imatrix), the smallest; not measured", "ram_gb": 52},
                             # (measured on an RTX 4070 Ti with 63 GB of RAM: chat 30.6-32.2 tok/s, 16K prompts 1,498,
                             # agent sessions 29.7-35.1; KL against llama.cpp 0.0011-0.0068)
                             "IQ3_XXS": {"about": "3-bit (imatrix), measured; close other programs", "ram_gb": 60},
                             "IQ4_XS": {"about": "4-bit, larger; not measured", "ram_gb": 78},
                             "Q4_K_M": {"about": "4-bit, the largest offered; not measured", "ram_gb": 88}},
                  "default": "IQ3_XXS",
                  # (Ling-3.0-flash's engine settings: the same architecture and shapes; its MTP block measured slower on
                  # the RTX 4070 Ti here too: 32.2-33.1 tok/s, 26.6-27.9 with --mtp 2, 22.7-23.2 with --mtp 3)
                  "context": 65536, "min_vram_gb": 11, "chunk": 4096, "mac_args": ["--mtp", "3"],
                  "license": "MIT: https://huggingface.co/inclusionAI/Ling-3.2-air"},
    "gigachat4": {"title": "GigaChat4 37B-A4B", "by": "Giga (SberDevices); ai-sage's GGUFs", "arch": "gigachat4",
                  "about": "Gated DeltaNet + sparse MLA + 192 experts, 4B active, Russian and English, thinks or not "
                           "per request; 23-41 GB; non-commercial use by individuals only",
                  "hf": hf("ai-sage/GigaChat4-37B-A4B-GGUF"), "tag": "gigachat4-", "name": "gigachat4-37b-a4b",
                  "parts": GIGACHAT4_FILES,
                  "models": {"Q4_K_M": {"about": "4-bit, measured on a 12 GB card with 62 GB of RAM", "ram_gb": 32},
                             # (measured on the Spark: KL against Q8_0 0.008-0.028, Q4_K_M 0.028-0.116; writing 51.6 /
                             # 48.0 tok/s against Q4_K_M's 60.3)
                             "Q6_K": {"about": "6-bit, larger, measured on the DGX Spark", "ram_gb": 40},
                             "Q8_0": {"about": "8-bit, the largest, measured on the DGX Spark", "ram_gb": 48}},
                  "default": "Q4_K_M",
                  "context": 65536, "min_vram_gb": 11,               # measured on a 12 GB card
                  # its prompt chunks (measured on the RTX 4070 Ti, a 9,901-token prompt: 288 / 902 / 1,246 tok/s at
                  # 512 / 2048 / 4096)
                  "chunk": 4096,
                  # its MTP block (--draft on: setup's default leaves it out).  Where every expert is in memory it pays
                  # on answers that think (the code prompt, 199 tokens: the Spark 67.6 -> 83.1 / 87.7 / 81.1 tok/s with
                  # 1 / 2 / 3 drafts, the M1 Ultra 67.6 -> 77.5 / 81.3 / 80.0; the server's benchmark with thinking on,
                  # the Spark: chat 68.0 -> 79.4 with 1, 76.7 with 2) but not in an agent session (63.9 -> 57.9 / 58.9:
                  # its answers drafted worse, 69% of the drafts kept against 84%); with the CPU computing the experts a
                  # 12 GB card lacks it is slower everywhere (57.7 -> 44.9 / 46.7 / 39.3)
                  "draft_args": ["--mtp", "1"], "draft_opt_in": True,
                  "license": "Noncommercial License for individuals 1.0 (no commercial use, and no use by any "
                             "organization): https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/blob/main/LICENSE.txt"},
    "nemochonk": {"title": "NemoChonk Nano 95B-A7B", "by": "Mistral AI; Unsloth's GGUFs",
                  "about": "Mistral 5's preview: delta-product + sparse attention, 512 experts, 6.7B active; always "
                           "thinks (low, high or max); 27-53 GB",
                  "hf": hf("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"), "tag": "nemochonk-",
                  "name": "nemochonk-nano-95b-a7b", "parts": NEMOCHONK_FILES,
                  # ram_gb: the memory the size was measured with (UD-IQ2_XXS / UD-IQ3_XXS on a 12 GB card in 62 GB,
                  # UD-Q4_K_XL on the DGX Spark); the unmeasured larger ones need more than a 64 GB PC, so it gets the
                  # measured UD-IQ3_XXS (writing 33 tok/s there, UD-IQ2_XXS 50; llama.cpp's answers matched: KL
                  # 0.0002-0.0072 on the three machines, bench/results/2026-12-22-nemochonk)
                  "models": {"UD-IQ2_XXS": {"about": "2-bit, the smallest and fastest; measured on a 12 GB card with 62 GB "
                                                     "of RAM and on a 64 GB Mac", "ram_gb": 35},
                             "UD-Q2_K_XL": {"about": "2-bit, larger (not measured)", "ram_gb": 46},
                             "UD-IQ3_XXS": {"about": "3-bit, measured on a 12 GB card with 62 GB of RAM", "ram_gb": 50},
                             "UD-Q3_K_XL": {"about": "3-bit, larger (not measured)", "ram_gb": 66},
                             "UD-Q4_K_XL": {"about": "4-bit, measured on the DGX Spark (the experts are Mistral's own "
                                                     "4-bit MXFP4)", "ram_gb": 70}},
                  "context": 65536, "min_vram_gb": 11,
                  "license": "Mistral 5 Ecosystem Open-Weight License: "
                             "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview"},
    "hy4flash": {"title": "Hy4-flash 220B", "by": "Tencent; Project Maya's GGUFs", "arch": "hy_v4_flash",
                 "about": "sliding-window + sparse MLA, 512 experts (16 used), the Engram n-gram tables; thinks or "
                          "not per request; a 45-90 GB model file + a 63 GB table read from the SSD",
                 "hf": hf("peasantsmith/Hy4-Flash-Maya-GGUF"), "tag": "hy4flash-", "name": "hy4-flash",
                 "parts": HY4_FILES,
                 # ram_gb: Maya's card's total memory (RAM + VRAM) for each size, the table not counted
                 "models": {"Maya-XS": {"about": "2-bit, measured on a 12 GB card with 62 GB of RAM", "ram_gb": 56},
                            "Maya-S": {"about": "2-3 bit (not measured)", "ram_gb": 68},
                            # (measured on the Spark: 14.2-15.0 tok/s, 22.7 drafting; Maya-XS's KL against it 0.10-0.12)
                            "Maya-M": {"about": "3-bit, measured on the DGX Spark", "ram_gb": 80},
                            "Maya-L": {"about": "4-bit (not measured)", "ram_gb": 104}},
                 "default": "Maya-XS",
                 "context": 32768, "min_vram_gb": 11,               # measured on a 12 GB card (6 GiB of dense weights)
                 "chunk": 4096,
                 # drafting with AngelSlim's MTP block (--draft on: a 101.5 GB download for its 3.7 GiB; only where the
                 # GPU shares the memory, as measured).  The Spark, Maya-XS, every expert in memory, the server's
                 # benchmark: chat 20.6 -> 27.0 (thinking off) / 28.2 (on), agent session 18.7 -> 22.4 / 18.5 -> 20.0;
                 # the engine alone 21.9 -> 28.7 / 28.9 / 27.1 tok/s with 1 / 2 / 3 drafts (86% / 74% / 70% kept).
                 # Two drafts on the Spark (2026-12-05, the server's benchmark, two rounds each): agent session
                 # 21.6 / 22.6 -> 24.0 / 23.6 tok/s, chat and prompts the same; a Mac keeps one (two not measured there)
                 "drafter": (HY4_MTP_FILE, "hy4flash-mtp", "--mtp-gguf", 3.7), "draft_args": ["--mtp", "2"],
                 "mac_draft_args": ["--mtp", "1"],
                 "draft_opt_in": True, "drafter_unified_only": True,
                 # on a Mac its margin holds where every expert would just fit (64 GB: a 30 GiB pool, ~38 GiB of Metal)
                 "mac_margin_full_gib": 8,
                 "license": "Tencent Hy License 1.0: https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE"},
    "minimax31": {"title": "MiniMax M3.1 Flash 428B-A23B", "by": "MiniMax; Unsloth's GGUFs",
                  "about": "sparse attention over 128-token blocks, 128 experts + a shared one, 23B active, a model that "
                           "thinks; a 135 GB download, ~140 GB of memory to hold it",
                  "hf": hf("unsloth/MiniMax-M3.1-Flash-GGUF"), "tag": "minimax31-", "name": "minimax-m3.1-flash",
                  "parts": MINIMAX31_FILES,
                  # ram_gb: the file and the rest of the system in memory; with less, its experts are read from the SSD
                  "models": {"UD-IQ2_XXS": {"about": "2-bit (Unsloth Dynamic); checked against llama.cpp on two 12 GB cards "
                                                     "(~3 tok/s there, most experts computed by the CPU)", "ram_gb": 140}},
                  "default": "UD-IQ2_XXS",
                  # its other weights are 9.2 GiB: a 12 GB card cannot start it alone; two share its layers (setup), with
                  # the pool's floor at 4 tokens' experts (16: 4.5 GiB of its large experts) and 1.5 GiB of VRAM kept for
                  # cuBLAS (a 512 MiB margin ran a card out of memory at the indexer's first F32 GEMM); 512-token chunks
                  # (1024's compute buffers did not fit the second card, measured: an RTX 4070 Ti + RTX 3060); a 16K
                  # context on cards (card_context: at 32K the KV cache's 1.9 GiB more did not fit two 12 GB cards)
                  "context": 32768, "card_context": 16384, "min_vram_gb": 24, "chunk": 512,
                  "card_env": {"MOMOE_POOL_MIN_TOKENS": "4", "MOMOE_VRAM_MARGIN_MIB": "1536"},
                  # a Mac's pool this much smaller than mac_pool_gib's (32 GiB on a 64 GB Mac at 32K: with its 9.2 GiB of
                  # other weights, a 3.75 GiB KV cache and the prompt's staging copy ~49 GiB of Metal memory, past the M1
                  # Ultra's safe ~40): 20 there, which ran it (3.2 tok/s, 84% of the experts it used in the pool)
                  "mac_margin_gib": 12,
                  "license": "MiniMax Community License - free for non-commercial use; commercial use needs \"Built with MiniMax "
                             "M3.1-Flash\" shown with the product and a notice to MiniMax (above $20M a year in revenue, their "
                             "written permission): https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/LICENSE"},
    "mimo26": {"title": "MiMo-V2.6-Flash-MOPD 310B-A15B", "by": "Xiaomi; AesSedai's GGUFs",
               "about": "MiMo-V2.5's architecture trained further (September 2026), a model that thinks; a 97 GB download, "
                        "~110 GB of RAM to hold it",
               "hf": hf("AesSedai/MiMo-V2.6-Flash-MOPD-GGUF"), "tag": "mimo26-", "name": "mimo-v2.6-flash-mopd",
               "parts": MIMO26_FILES,
               # ram_gb: the file and the rest of the system in memory; with less, its experts are read from the SSD
               # (measured: an RTX 4070 Ti, 63 GB of RAM, the file on NVMe: 5.9 tok/s writing, 32.8 tok/s reading a
               # 5,402-token prompt; its first 200 greedy tokens = llama.cpp's on the code prompt)
               "models": {"BPW2.5": {"about": "2.5 bits a weight (AesSedai's MoE mix); measured on a 12 GB card with 63 GB "
                                              "of RAM (slow there: read from the SSD)", "ram_gb": 110}},
               "default": "BPW2.5",
               # the engine's settings as MiMo-V2.5's (the same blocks and shapes): see there.  Its other weights are
               # larger (5.8 GiB, Q6_K / Q8_0), so the same Mac margin leaves a 64 GB Mac a 25 GiB pool
               "context": 32768, "min_vram_gb": 11, "chunk": 1024, "mac_margin_gib": 12,
               "license": "MIT: https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD"},
    "mimo25": {"title": "MiMo-V2.5 310B-A15B", "by": "Xiaomi; Unsloth's GGUFs",
               "about": "sliding-window + full attention, 256 experts, 15B active, a model that thinks; a 97 GB "
                        "download, ~110 GB of RAM to hold it",
               "hf": hf("unsloth/MiMo-V2.5-GGUF"), "tag": "mimo25-", "name": "mimo-v2.5",
               "parts": MIMO25_FILES,
               # ram_gb: the file and the rest of the system in memory.  With less, its experts are read from the SSD
               # (measured: an RTX 4070 Ti, 63 GB of RAM, the file on NVMe: 5.9 tok/s writing, ~35 tok/s reading a prompt
               # at 1024-token chunks)
               "models": {"UD-IQ2_XXS": {"about": "2-bit (Unsloth Dynamic); measured on a 12 GB card with 63 GB of RAM "
                                                  "(slow there: read from the SSD)", "ram_gb": 110}},
               "default": "UD-IQ2_XXS",
               # its prompt chunks: each one reads most of a block's 256 experts from the SSD when the file is not in
               # memory (the engine alone, a 5,419-token prompt on the RTX 4070 Ti: 34.1 / 65.8 tok/s at 1024 / 2048).
               # 1024: at 2048 the 12 GB card's compute buffers leave less room than the pool's floor (three formats:
               # 3.1 GiB), and a long prompt after a few short requests ran out of VRAM (the server, 32K context)
               "context": 32768, "min_vram_gb": 11, "chunk": 1024,
               # a Mac's pool this much smaller than mac_pool_gib's (39 GiB on a 64 GB Mac at 32K, ~46 GiB of Metal memory
               # with the rest, the size that froze the M1 Ultra with DeepSeek): 27 there (28 ran it at 7.6 tok/s, 94% of
               # the experts it used in the pool, 2026-11-03)
               "mac_margin_gib": 12,
               "license": "MIT: https://huggingface.co/XiaomiMiMo/MiMo-V2.5"},
    # Qwen4-35B-A3B on momoe-cuda / momoe-metal (Strata's engine is compiled for Flash-Next's shape).  Its GGUFs fuse
    # pairs of qwen4exp's weights and name the tokenizer qwen4 (both handled); on a 12 GB card the CPU computes the
    # experts the card lacks.  Measured (UD-Q4_K_XL, 32K): the RTX 4070 Ti + Ryzen 9 5950X 46.0-47.3 tok/s, the DGX
    # Spark 46-55; KL against llama.cpp a4e5552db 0.0065-0.0095.  Drafting where the GPU shares the memory: its MTP
    # file (MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf, --mtp 1) and copy drafting (--lookup 64 --lookup-min 12).  Measured on the
    # Spark (UD-Q4_K_XL): the server benchmark's chat 52.5 -> 65.4 tok/s, agent turns 45.6 -> 54.0; writing new code 55
    # -> 79, rewriting a file 53 -> 448, prose 56 -> 67.  On a Mac when asked (the M1 Ultra: chat 59 -> 73, agent 56 -> 53)
    "qwen4": {"title": "Qwen4-35B-A3B", "by": "Qwen; Unsloth's GGUFs", "arch": "qwen4exp",
              "drafter": (QWEN4_MTP_FILE, "qwen4-35b-mtp", "--mtp-gguf", 2.0),
              # --mtp 3 with the retrained MTP layer of 2026-12-28 (three tasks, tok/s, new code / file rewrite / prose,
              # against --mtp 1 with the 2026-12-04 layer: the Spark 77.8 / 460.8 / 66.4 -> 97.9 / 496.4 / 59.1, the M1
              # Ultra 78.2 / 210.1 / 62.6 -> 96.7 / 225.1 / 54.8: code faster, prose slower); the old layer: QWEN4_OLD_MTP
              "draft_args": ["--mtp", "3", "--lookup", "64", "--lookup-min", "12"],
              "drafter_unified_only": True, "drafter_mac": True,
              "about": "Qwen4's 35B mixture of experts (3B active, 256 experts) with Flash-Next's architecture and a "
                       "20B n-gram table; 29-36 GB",
              "hf": hf("unsloth/Qwen4-35B-A3B-GGUF"), "tag": "qwen4-35b-", "name": "qwen4-35b-a3b",
              "parts": QWEN4_FILES,
              # ram_gb: the files in the OS's file cache (the CPU reads the experts and the table's rows from them) and
              # room for the rest; measured: UD-Q4_K_XL on the 63 GB PC and the 128 GB Spark
              "models": {"UD-Q4_K_XL": {"about": "4-bit (Unsloth Dynamic), measured on a 12 GB card and the DGX Spark",
                                        "ram_gb": 48},
                         "UD-IQ4_XS": {"about": "4-bit i-quant, smaller and faster, measured on a 12 GB card", "ram_gb": 42},
                         "UD-IQ3_XXS": {"about": "3-bit i-quant, the smallest and fastest, measured on a 12 GB card", "ram_gb": 38}},
              "default": "UD-Q4_K_XL",
              "context": 32768, "min_vram_gb": 0,
              "mmproj": ("mmproj-BF16.gguf", 902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"),
              "license": "Apache 2.0: https://huggingface.co/Qwen/Qwen4-35B-A3B"},
    "flint": {"title": "Flint 40B-A2.5B", "by": "Recursive's coding-agent model; Unsloth's GGUFs",
              "about": "a coding-agent MoE, 2.5B active; 14.5-25 GB",
              "hf": hf("unsloth/flint-GGUF"), "file": "flint-{q}.gguf", "tag": "flint-", "name": "flint-40b-a2.5b",
              # which size: flint_size (by the machine); ram_gb: the memory each was measured to run well with
              "models": {"UD-IQ3_XXS": {"about": "3-bit (Unsloth Dynamic), measured: for 12 GB cards and Macs under "
                                                 "48 GB", "ram_gb": 24},
                         "UD-Q4_K_XL": {"about": "4-bit, larger (Unsloth Dynamic), measured: where the GPU shares "
                                                 "48 GB or more", "ram_gb": 32}},
              "sha256": FLINT_FILES, "default": "UD-IQ3_XXS",
              "context": 32768, "min_vram_gb": 0,
              "license": "Apache 2.0: https://huggingface.co/RecursiveSI/flint"},
    "lightning": {"title": "Nemotron 3.5 Lightning 30B-A3B", "by": "NVIDIA; Unsloth's GGUFs",
                  "about": "Mamba-2 + attention + MoE, 3B active; 19.8-25.5 GB",
                  "hf": hf("unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF"),
                  "file": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-{q}.gguf", "tag": "nemotron35l-",
                  "name": "nemotron-3.5-lightning-30b-a3b",
                  # which size: lightning_size (by the machine); ram_gb: the memory each was measured to run well with
                  "models": {"UD-IQ3_XXS": {"about": "3-bit (Unsloth Dynamic), measured: for 12 GB cards and 32 GB Macs",
                                            "ram_gb": 28},
                             "UD-Q4_K_XL": {"about": "4-bit, larger (Unsloth Dynamic), measured", "ram_gb": 36}},
                  "sha256": LIGHTNING_FILES, "default": "UD-IQ3_XXS",
                  "context": 65536, "min_vram_gb": 0,
                  "license": "OpenMDW-1.1: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B"},
    "gemma4": {"title": "Gemma 4 26B-A4B", "by": "Google; Unsloth's GGUFs",
               "about": "sliding-window attention + a dense FFN beside 128 experts, 4B active; 11.4-17 GB",
               "hf": hf("unsloth/gemma-4-26B-A4B-it-GGUF"), "file": "gemma-4-26B-A4B-it-{q}.gguf", "tag": "gemma4-",
               "name": "gemma-4-26b-a4b",
               # which size: gemma4_size (by the machine); ram_gb: the memory each was measured to run well with
               "models": {"UD-IQ3_XXS": {"about": "3-bit (Unsloth Dynamic), measured: for 12 GB cards and 32 GB Macs",
                                         "ram_gb": 20},
                          "UD-Q4_K_XL": {"about": "4-bit, larger (Unsloth Dynamic), measured", "ram_gb": 28}},
               "sha256": GEMMA4_FILES, "default": "UD-IQ3_XXS",
               "context": 32768, "min_vram_gb": 0,
               "mmproj": ("mmproj-BF16.gguf", 1194828256, "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d"),
               "license": "Apache 2.0: https://ai.google.dev/gemma/docs/gemma_4_license"},
    "lfm25": {"title": "LFM2.5-24B-A2B", "by": "Liquid AI; Unsloth's GGUFs",
              "about": "short convolutions + attention + MoE, 2.4B active, an agent model that always thinks; "
                       "7.5-15 GB, for small machines (measured on an 8 GB Jetson Orin Nano Super)",
              "hf": hf("unsloth/LFM2.5-24B-A2B-GGUF"),
              "file": "LFM2.5-24B-A2B-{q}.gguf", "tag": "lfm25-", "name": "lfm2.5-24b-a2b",
              # ram_gb: the memory the size was measured with (on a GPU that shares it, the experts the store cannot
              # hold are copied from the file cache; on a separate card the whole file should fit in the file cache)
              "models": {"UD-IQ3_XXS": {"about": "3-bit (Unsloth Dynamic), measured on the Jetson Orin Nano Super "
                                                 "(7.3 GiB): its first 48 greedy tokens = llama.cpp's", "ram_gb": 7},
                         "UD-IQ2_M": {"about": "2-bit, smaller (not measured)", "ram_gb": 7},
                         "UD-Q4_K_XL": {"about": "4-bit, larger (not measured)", "ram_gb": 16}},
              "sha256": LFM25_FILES, "default": "UD-IQ3_XXS",
              "context": 32768, "min_vram_gb": 0,
              "license": "LFM Open License v1.0: https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/main/LICENSE"},
    "lfm25-8b": {"title": "LFM2.5-8B-A1B", "by": "Liquid AI; Unsloth's GGUFs",
                 "about": "LFM2.5-24B-A2B's small sibling, 1.5B active; 3.3-9 GB (measured on an 8 GB Jetson Orin Nano "
                          "Super)",
                 "hf": hf("unsloth/LFM2.5-8B-A1B-GGUF"),
                 "file": "LFM2.5-8B-A1B-{q}.gguf", "tag": "lfm25-8b-", "name": "lfm2.5-8b-a1b",
                 # ram_gb: as lfm25 (measured on the Jetson, 7.3 GiB: UD-Q4_K_XL 16.6 tok/s, its first 48 greedy
                 # tokens = llama.cpp's on two of three prompts; UD-IQ3_XXS 18.4, every expert in the pool; Q8_0 4.2,
                 # the file larger than the memory)
                 "models": {"UD-Q4_K_XL": {"about": "4-bit (Unsloth Dynamic), measured on the Jetson Orin Nano Super",
                                           "ram_gb": 7},
                            "UD-IQ3_XXS": {"about": "3-bit, smaller and a little faster, measured", "ram_gb": 7},
                            "Q8_0": {"about": "8-bit, for 16 GB and more (on the 8 GB Jetson: 4.2 tok/s)", "ram_gb": 16}},
                 "sha256": LFM25_8B_FILES, "default": "UD-Q4_K_XL",
                 "context": 32768, "min_vram_gb": 0,
                 "license": "LFM Open License v1.0: https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/LICENSE"},
}


def ggml_parts(fam: dict, q: str) -> list:
    """A size's files: [(path in the repository, local name, bytes, SHA-256)], the first one the model's."""
    if "parts" in fam:
        return [(p, p.rsplit("/", 1)[-1], n, h) for p, n, h in fam["parts"][q]]
    name = fam["file"].format(q=q)
    return [(name, name, *fam["sha256"][name])]
# Qwen3.6-35B-A3B (GGUF architecture qwen35moe), Unsloth's GGUFs with the MTP block: a family with an engine path of its
# own (src/qwen35; `strata` switches to it from the file's architecture).  No pack, no expert profile, no separate MTP
# draft layer: the engine reads the GGUF as it is, keeps every expert it can in VRAM and computes the rest on the CPU
# (the hybrid mode), and drafts with the file's own MTP block.  Not in FAMILIES (whose entries are Flash-Next files with
# packs): OWN_PATH_FAMILIES, offered in the same menu and installed by install_own_path.  NVIDIA (CUDA) and AMD (HIP)
# only: the Intel Arc (SYCL) engine refuses it.
UPSTREAM_QWEN36_FILES = {
    "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf": (22853663008, "55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1"),
    "Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf": (32611711264, "35fce994cd36104a7dc1bd8a4bdf13778145664c00fdef6773aebc9246e5019c"),
    "Qwen3.6-35B-A3B-Q8_0.gguf": (37801097504, "c1283d8b80c3e38b2735ddbc9766d3b3126f44d6c484be419d4e101d09a76131"),
    "mmproj-F16.gguf": (899283584, "71f3cbc1f7cc0f30d09d41cfa924c0060827ebc33bf15ace7e86661e856f0160"),
}
OWN_PATH_FAMILIES = {
    "qwen36": {"title": "Qwen3.6-35B-A3B", "by": "Qwen; GGUFs with the MTP layer by Unsloth", "arch": "qwen35moe",
               "about": "35B mixture of experts with 3B active (256 experts, top-8): a smaller cousin of "
                        "Qwen3.8-Flash-Next with the same tokenizer",
               "hf": hf("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"), "file": "Qwen3.6-35B-A3B-{q}.gguf", "tag": "qwen36-",
               "mmproj_hf": hf("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"), "mmproj": "mmproj-F16.gguf",
               "name": "qwen3.6-35b-a3b", "license": "Apache 2.0: https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
               # RAM: the engine keeps a copy of every expert in RAM when they do not all fit in VRAM (the hybrid mode),
               # so the file's size plus room for the OS and the rest (measured: UD-Q4_K_XL on a 46 GB PC with a 12 GB
               # card, 18.75 GiB of experts pinned)
               "models": {"UD-Q4_K_XL": {"about": "4-bit (Unsloth Dynamic), the smallest", "ram_gb": 32},
                          "UD-Q6_K_XL": {"about": "6-bit (Unsloth Dynamic), closer to the full model", "ram_gb": 44},
                          "Q8_0": {"about": "8-bit, the closest to the full model", "ram_gb": 52}},
               "sha256": UPSTREAM_QWEN36_FILES,
               # the engine's KV cache per context token: 10 attention layers + the MTP block, 2 KV heads x 256, K and
               # V in fp32 (strata-q36)
               "kv_bytes_per_token": 11 * 2 * 256 * 2 * 4,
               "mtp": 2,                     # drafts per step (greedy requests): measured best on the R9700
               # pictures: Unsloth's mmproj (the same projector family as Flash-Next's: qwen3vl_merger) through
               # strata-vision; a parallel slot's session: its KV cache (kv_bytes_per_token) and the recurrent state of
               # the 30 GDN layers (state_gb)
               "vision": True, "state_gb": 0.07}
}
UPSTREAM_OWN_PATH_FAMILIES = OWN_PATH_FAMILIES
OWN_PATH_FAMILIES = {}       # Momoe: Qwen3.6 runs on momoe's path (FAMILIES["qwen36"]); upstream's engine path is not offered
PREVIEW_FAMILIES = OWN_PATH_FAMILIES             # the earlier name (tools and tests that import it)
# EXPERIMENTAL, off by default (setup asks): a control vector shipped with the repository, see its README
ESP_VECTOR = ROOT / "data" / "experimental-speed-projection" / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
# the image encoder on the GPU (~1.2 GB at 1024 image tokens) warms up before the engine starts, so the engine
# sizes its expert slots around it and the default reserve (700 MiB) is enough; engines before 0.1.2 need more
# Qwen3.6's image encoder on the GPU (BF16 mmproj, CUDA): 1,254 MiB in nvidia-smi before any picture (4070 Ti)
VISION_GPU_QWEN36_MIB = 1254
VISION_GPU_SMALL_RESERVE_MIB = 1000    # the tip for images on a <= 12 GB card (the engine's LOW line asked ~1003)
VISION = {"gpu": {"max_tokens": 1024, "reserve_mib": 700},
          "cpu": {"max_tokens": 300, "reserve_mib": 700}}
EXE = "momoe.exe" if WIN else "momoe"
VEXE = "momoe-vision.exe" if WIN else "momoe-vision"
# Momoe: Strata's names for them, in an engine folder set up before the rename
STRATA_NAMES = {("strata.exe" if WIN else "strata"): EXE, ("strata-vision.exe" if WIN else "strata-vision"): VEXE}


def momoe_names(folder: Path) -> None:
    """Momoe: the engine and image encoder in `folder` under Momoe's names (a Strata-named file is renamed, unless the
    Momoe-named one is there already)."""
    for old, new in STRATA_NAMES.items():
        try:
            if (folder / old).is_file() and not (folder / new).exists():
                (folder / old).rename(folder / new)
        except OSError as e:
            warn(f"could not rename {folder / old} to {new} ({e.strerror or e})")
# MODEL-UPDATE Phase 1: the K-quant prompt kernels (Unsloth's UD-Q4/Q5/Q6_K_XL experts) are a library next to the CUDA
# engine, opened only for those models; an engine without it runs them on the FP16 prompt path
KQ_LIB = "strata_kq.dll" if WIN else "libstrata_kq.so"


# ------------------------------------------------------------------------------------------------ output
def say(msg=""):
    print(msg, flush=True)


def step(n, title):
    say()
    say(f"=== Step {n}: {title} ===")
    progress("step", step=n, name=title)


def ok(msg):
    say(f"  [ok] {msg}")


# --json (for a program: Rampart Studio): setup's messages go to stderr, and stdout gets one JSON document at the end -
# the result (json_result) or {"ok": false, "error", "hint"} from fail().  None: setup as always.
JSON_STDOUT = None
JSON_WARNINGS: list = []
JSON_SCHEMA = 1
_written_config = None                                 # (path, config): the last one write_setup_config wrote


PROGRESS = None                                        # --progress-file: setup's steps and byte counts, a JSON line each
_progress_at: dict = {}


def progress(event: str, **kw) -> None:
    """One JSON line in --progress-file: {"event": "step", "step", "name"} or {"event": "bytes", "what", "done",
    "total"} (at most once a second for each file, and at its end)."""
    if PROGRESS is None:
        return
    if event == "bytes":
        now, key = time.time(), kw.get("what")
        if kw.get("done") != kw.get("total") and now - _progress_at.get(key, 0) < 1.0:
            return
        _progress_at[key] = now
    try:
        with open(PROGRESS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": event, "time": round(time.time(), 1), **kw}) + "\n")
    except OSError:
        pass


def json_emit(doc: dict) -> None:
    if JSON_STDOUT is not None:
        print(json.dumps({"schema": JSON_SCHEMA, **doc}, indent=1), file=JSON_STDOUT, flush=True)


def warn(msg):
    say(f"  [!]  {msg}")
    if JSON_STDOUT is not None:
        JSON_WARNINGS.append(msg)


def fail(msg, hint=None):
    say(f"\n  [X]  {msg}")
    if hint:
        say(f"       {hint}")
    say("\nSetup stopped. Fix the item above and run it again - everything already done is kept and skipped.")
    json_emit({"ok": False, "error": msg, "hint": hint, "warnings": JSON_WARNINGS})
    sys.exit(1)


def dir_bytes(p: Path) -> int:
    try:
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file() and not f.is_symlink())
    except OSError:
        return 0


def json_result(rc: int) -> dict:
    """setup --json's result: the config it wrote and what it chose (from that config)."""
    if _written_config is None:
        return {"ok": rc == 0, "config": None, "warnings": JSON_WARNINGS,
                **({} if rc == 0 else {"error": "setup ended without writing a config", "hint": None})}
    path, c = _written_config
    args = [str(x) for x in c.get("args", [])]
    def val(*flags):
        for f in flags:
            if f in args and args.index(f) + 1 < len(args):
                return args[args.index(f) + 1]
        return None
    ctx = val("--ctx", "--max-context")
    pack = val("--pack") or (str(Path(c["tokenizer"]).parent) if c.get("tokenizer") else None)
    drafting = any(f in args for f in ("--mtp", "--mtp-gguf", "--dflash", "--dspark", "--lookup", "--draft", "--spec-draft"))
    return {"ok": rc == 0, "config": str(path), "config_name": Path(path).stem, "model": c.get("model_name"),
            "port": c.get("port"), "gpu": c.get("gpu"), "context": int(ctx) if ctx and ctx.isdigit() else None,
            "images": bool(c.get("vision")), "drafting": drafting, "engine": Path(str(c.get("exe") or "")).name,
            "prepared_bytes": dir_bytes(Path(pack)) if pack and Path(pack).is_dir() else None,
            "byo": c.get("byo"), "warnings": JSON_WARNINGS}


def flush_typed_ahead() -> None:
    """#841: keys pressed while setup was busy (a download, a build) are not answers to the next question: Enter pressed
    to "wake" a slow step answered "Go on anyway?" with its default.  Dropped before a question is asked, on a terminal
    only (a pipe or a test keeps its input)."""
    try:
        if not sys.stdin.isatty():
            return
        if WIN:
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except (ImportError, OSError, ValueError, AttributeError):
        pass


def ask(question, choices, default, yes):
    if yes:
        return default
    flush_typed_ahead()
    while True:
        try:
            a = input(f"{question} [{default}]: ").strip()
        except EOFError:
            fail("input ended before a setup answer was received",
                 "run setup in a terminal, or pass --yes to accept the recommended answers")
        if not a:
            return default
        if a.lower() in [c.lower() for c in choices]:
            return next(c for c in choices if c.lower() == a.lower())
        say(f"  please answer one of: {', '.join(choices)}")


def config_dir() -> Path:
    """Momoe: the model configs (and their .shared-settings.json) live in config/ of the Momoe folder."""
    return ROOT / "config"


def move_configs(root: Path | None = None) -> None:
    """Momoe: model configs left in the folder's top level (before config/) move into config/, with the Chat settings
    the server keeps beside each one."""
    root = root or ROOT
    dest = root / "config"
    for p in [*model_config_files(root, top=True)]:
        try:
            dest.mkdir(exist_ok=True)
            for f in (p, p.with_name(p.stem + ".shared-settings.json")):
                if f.is_file() and not (dest / f.name).exists():
                    f.rename(dest / f.name)
        except OSError as e:
            warn(f"could not move {p.name} into {dest} ({e.strerror or e})")


def config_file_name(name: str) -> str | None:
    """A config name typed at setup as a file in config/: ".json" added, None for one with a folder in it."""
    name = name.strip()
    if not name or "/" in name or "\\" in name or name in (".", "..") or name.endswith(".shared-settings.json"):
        return None
    return name if name.lower().endswith(".json") else name + ".json"


def config_path_for(name, tag: str) -> Path:
    """The config a setup of this model writes: --config-name, else the one it was set up as before, else
    strata-<tag>.json."""
    if name:
        n = config_file_name(name)
        if n is None:
            fail(f"--config-name {name!r}: give a file name without a folder, e.g. --config-name ornith-8gb.json")
        return config_dir() / n
    return tag_config(tag) or config_dir() / f"strata-{tag.lower()}.json"


def name_config(default: Path, a) -> Path:
    """Momoe: the config's file name, asked (the default: this model's own). Another model's config of that name is
    replaced only when confirmed."""
    if a.config_name or a.yes or not sys.stdin.isatty():
        return default
    flush_typed_ahead()
    while True:
        try:
            typed = input(f"Name for this config [{default.name}]: ").strip()
        except EOFError:
            return default
        if not typed:
            return default
        n = config_file_name(typed)
        if n is None:
            say("  a file name for config/, without a folder in it (e.g. ornith-8gb.json)")
            continue
        path = config_dir() / n
        if path.exists() and path != default and ask(f"  {n} already exists: replace it?", ["y", "n"], "n", False) != "y":
            continue
        return path


def run(cmd, cwd=None, env=None, check=True, quiet=False):
    say("  > " + " ".join(str(c) for c in cmd))
    env = dict(os.environ if env is None else env)
    env.setdefault("STRATA_EXIT_WITH_PARENT", "1")     # tools/mtp_fetch.py ends when setup ends (#3257: a cancel left it writing)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env,
                       stdout=subprocess.PIPE if quiet else None, stderr=subprocess.STDOUT if quiet else None,
                       text=True)
    if check and r.returncode != 0:
        if quiet and r.stdout:
            say(r.stdout[-4000:])
        fail(f"command failed (exit {r.returncode}): {Path(str(cmd[0])).name}")
    return r


def fetch_mtp(mtp: Path, env: dict, tries: int = 3):
    """The ~5 GB of MTP tensors (tools/mtp_fetch.py).  A timeout or a dropped connection stops one run, not the install (#3214 #3193):
    it is run again, and each run continues where the last one stopped.  The progress lines it prints are what the app shows."""
    cmd = [sys.executable, str(ROOT / "tools" / "mtp_fetch.py"), "fetch", "--out", str(mtp)]
    env = {**env, "STRATA_SOURCE": model_source()}
    for n in range(1, tries + 1):
        r = run(cmd, env=env, check=False)
        rc = 0 if r is None else r.returncode              # (a test double answers None)
        if rc == 0:
            return
        if n < tries:
            warn(f"the draft layer's download stopped (exit {rc}); trying again, it continues where it stopped "
                 f"({n + 1} of {tries})")
            time.sleep(5)
    fail(f"the draft layer's download keeps stopping (exit {rc}): the connection to Hugging Face is slow or drops",
         "run setup again - what is downloaded is kept. If it still stops, set STRATA_SOURCE=modelscope (setup --source modelscope) "
         "to read the same files from ModelScope")


def out(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


# --leave-model-folder: setup writes nothing outside its own folders (its install folder, the data folder, the models
# folder) - the finish marks of files elsewhere (--gguf, --gguf-dir, --mmproj, --draft FILE: an app's own model
# folder), which keep their SHA-256 results, go to <data folder>/marks/ instead of beside the files.  None: beside them.
MARKS_DIR: Path | None = None
SETUP_DIRS: tuple = ()


def left_alone(path: Path) -> bool:
    """--leave-model-folder: `path` is in a folder setup does not own (an app's model folder), so nothing is written
    beside it.  False without the option."""
    if MARKS_DIR is None:
        return False
    try:
        parent = Path(path).parent.resolve()
    except OSError:
        parent = Path(path).parent
    return not any(parent == d or d in parent.parents for d in SETUP_DIRS)


def mark_file(path: Path) -> Path:
    """Where a file's finish mark is: <path>.done beside it; with --leave-model-folder, for a file outside setup's own
    folders, <data folder>/marks/<its folder's hash>/<name>.done."""
    if left_alone(path):
        parent = Path(path).parent.resolve()
        return MARKS_DIR / hashlib.sha1(str(parent).encode("utf-8")).hexdigest()[:16] / (Path(path).name + ".done")
    return path.with_name(path.name + ".done")


def done(path: Path) -> bool:
    """A step's finish mark: <path>.done exists (written only after the step completed)."""
    return mark_file(path).exists()


def mark(path: Path, text=""):
    """Write the finish mark.  A folder that cannot be written (--gguf-dir on a read-only share, #570) only costs the
    mark: setup says so and goes on (the step is repeated on the next run), it does not stop."""
    try:
        m = mark_file(path)
        if MARKS_DIR is not None:
            m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(text or time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
    except OSError as e:
        warn(f"the finish mark of {path.name} cannot be written ({e}): the next run does this step again")


# ------------------------------------------------------------------------------------------------ the PC
def _memory_status():
    """Windows' GlobalMemoryStatusEx: RAM, and the commit limit (ullTotalPageFile = RAM + page file)."""
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m


def ram_gb():
    if WIN:
        return _memory_status().ullTotalPhys / 2**30
    if sys.platform == "darwin":
        try:
            value = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                   text=True, errors="replace", timeout=3, check=True).stdout.strip()
            return int(value) / 2**30
        except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return 0.0
    total = 0.0
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemTotal"):
                    total = int(line.split()[1]) * 1024 / 2**30
                    break
    except (OSError, ValueError):
        pass
    if total <= 0.0:
        return 0.0
    # In a container /proc/meminfo is the host's: the container's own limit is the RAM the engine gets.
    limit = _cgroup_memory_limit()
    if limit is not None and limit / 2**30 < total:
        return limit / 2**30
    return total


def _cgroup_levels(root, group):
    """The cgroup directories from the mount `root` down to `group` ("/a/b"), cut at the first one that is not there
    (a container without its own cgroup namespace sees its host path, but only its own subtree under the mount)."""
    levels = [root]
    at = root
    for part in [p for p in group.split("/") if p]:
        if part in (".", ".."):
            return []
        at = os.path.join(at, part)
        if not os.path.isdir(at):
            break
        levels.append(at)
    return levels if os.path.isdir(root) else []


def _cgroup_number(path, v1=False):
    """A cgroup limit file: its number of bytes, or None for "max", an absent or unreadable file, or v1's "unlimited"."""
    try:
        with open(path) as stream:
            text = stream.read().strip()
    except OSError:
        return None
    if not text.isdigit():
        return None
    value = int(text)
    if v1 and value >= 1 << 62:
        return None
    return value


def _cgroup_memory_limit(self_cgroup="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """The smallest memory limit (bytes) on this process's cgroup and its ancestors, as the engine's memory guard reads
    it: cgroup v2 memory.max and memory.high, or cgroup v1 memory.limit_in_bytes when there is no v2 memory controller.
    None when no level sets a limit or the files cannot be read."""
    try:
        with open(self_cgroup) as stream:
            lines = stream.read().splitlines()
    except OSError:
        lines = ["0::/"]
    v2_group = v1_group = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            v2_group = parts[2]
        elif "memory" in parts[1].split(","):
            v1_group = parts[2]
    limits = []
    v2_files = False
    if v2_group is not None:
        for level in _cgroup_levels(root, v2_group):
            if not os.path.exists(os.path.join(level, "memory.current")):
                continue
            v2_files = True
            for name in ("memory.max", "memory.high"):
                value = _cgroup_number(os.path.join(level, name))
                if value is not None:
                    limits.append(value)
    if not v2_files and v1_group is not None:
        for level in _cgroup_levels(os.path.join(root, "memory"), v1_group):
            value = _cgroup_number(os.path.join(level, "memory.limit_in_bytes"), v1=True)
            if value is not None:
                limits.append(value)
    return min(limits) if limits else None


_MM_KEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"


def _mm_multi_sz(name):
    """A REG_MULTI_SZ value of Memory Management, None when it cannot be read.  PagingFiles is what the Virtual memory
    dialog set; ExistingPageFiles is where the page files are now."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _MM_KEY) as k:
            v, _t = winreg.QueryValueEx(k, name)
    except (ImportError, OSError):
        return None
    return [x for x in v if x] if isinstance(v, list) else None


def parse_paging_file(line: str):
    """One PagingFiles entry ("C:\\pagefile.sys 16000 64000", "C:\\pagefile.sys 0 0", "?:\\pagefile.sys"): (drive,
    initial MB, maximum MB), both -1 when Windows manages the size and the drive '?' when it manages every drive;
    None for anything else."""
    s = line.strip()
    if len(s) < 2 or s[1] != ":":
        return None
    parts = s.split()
    try:
        initial, maximum = (int(parts[1]), int(parts[2])) if len(parts) >= 3 else (-1, -1)
    except ValueError:
        initial, maximum = -1, -1
    if maximum <= 0:
        initial, maximum = -1, -1
    return s[0].upper(), initial, maximum


PAGE_FILE_FIXED_MB = 65536   # the advice: a fixed size (initial = maximum) of 64 GB, the size #60's PC started with


def _drive_mb(drive: str):
    """(free MB, the page file's size now in MB) of a drive, None when it cannot be read.  The page file is locked:
    its size comes from the directory entry."""
    root = f"{drive}:\\"
    try:
        du = shutil.disk_usage(root)
    except OSError:
        return None
    current = 0
    try:
        with os.scandir(root) as it:
            for e in it:
                if e.name.lower() == "pagefile.sys":
                    current = e.stat(follow_symlinks=False).st_size
                    break
    except OSError:
        pass
    return du.free / 2**20, current / 2**20


def page_file_setting():
    """The page files Windows is set to use (PagingFiles, what the Virtual memory dialog writes): [(drive, initial MB,
    maximum MB, MB now, the drive's free MB)], the sizes -1 for a system-managed file; "?:" (every drive automatic) is
    the drive ExistingPageFiles names.  None off Windows or when the setting cannot be read."""
    if not WIN:
        return None
    lines = _mm_multi_sz("PagingFiles")
    if lines is None:
        return None
    auto = []                                          # "?:\pagefile.sys": where Windows keeps it now, else C:
    for s in _mm_multi_sz("ExistingPageFiles") or []:
        i = s.find(":")
        if i > 0:
            auto.append(s[i - 1].upper())
    auto = auto or [(os.environ.get("SystemDrive") or "C:")[0].upper()]
    files = []
    for line in lines:
        e = parse_paging_file(line)
        if e is None:
            continue
        drive, initial, maximum = e
        for d in (auto if drive == "?" else [drive]):
            free, now = _drive_mb(d) or (0.0, 0.0)
            files.append((d, initial, maximum, now, free))
    return files


def page_file_grows(files) -> bool:
    """Whether Windows grows one of these page files on demand: system-managed, or an initial size below the maximum."""
    return any(maximum <= 0 or initial < maximum for _d, initial, maximum, _now, _free in files or [])


def page_file_gb():
    """The page files' size (GB) that is there for sure on Windows, None elsewhere.  The graphics card's memory needs
    room there too: under Windows' driver model every allocation on the card is also charged to the commit (RAM + page
    file), so with the page file off or tiny the engine cannot use the free VRAM (issue #60).  What counts is the size
    the files have now (the commit limit minus RAM), or a file's configured initial size when that is larger (within
    its drive's free space) - never what a file may grow to: a page file Windows grows on demand may not grow in time
    while the card's memory is charged (#60: "System managed" and 4096-32768 MB still failed, a fixed 64 GB worked)."""
    if not WIN:
        return None
    m = _memory_status()
    mb = max(0.0, (m.ullTotalPageFile - m.ullTotalPhys) / 2**20)
    files = page_file_setting()
    if files:
        mb = max(mb, sum(max(now, min(max(initial, 0), now + free)) for _d, initial, _m, now, free in files))
    return mb / 1024


def page_file_advice(pf: float, files) -> str:
    """Step 1's warning for a page file below 4 GB (issue #60): a fixed size, and why when the setting (`files`,
    page_file_setting) has Windows grow it on demand."""
    grows = ("It is set to grow on demand (\"System managed\" or an initial size below the maximum), and a growing "
             "page file may not grow in time for the card's memory (#60: \"System managed\" and 4096-32768 MB still "
             "failed, a fixed 64 GB worked). ") if page_file_grows(files) else ""
    return (f"Windows' page file is {pf:.1f} GB: the graphics card's memory needs room there too (issue #60), so the "
            f"model may not start or may use less VRAM. {grows}Set a fixed size: System > About > Advanced system "
            "settings > Performance > Advanced > Virtual memory > Change, untick \"Automatically manage\", Custom size "
            f"with initial and maximum size {PAGE_FILE_FIXED_MB} MB, Set, then restart Windows")


def cpu_cores():
    """#642: (performance cores, efficiency cores) of a hybrid CPU (Intel 12th gen+, AMD Zen 5 + Zen 5c), counted
    as the engine's pool counts them (detect_cpu_topology: physical cores, by Windows' EfficiencyClass or Linux's
    cpu_capacity); None on a CPU whose cores are all alike, or when the OS does not say."""
    classes = []                                       # one entry per physical core: its efficiency/capacity class
    try:
        if WIN:
            k32 = ctypes.windll.kernel32
            n = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))   # RelationProcessorCore: the size
            if not n.value:
                return None
            buf = ctypes.create_string_buffer(n.value)
            if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
                return None
            raw, at = buf.raw[:n.value], 0
            while at + 10 <= len(raw):   # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship, Size, then
                rel, size = struct.unpack_from("<II", raw, at)               # PROCESSOR_RELATIONSHIP (Flags,
                if size <= 0:                                                # EfficiencyClass, ...)
                    break
                if rel == 0:
                    classes.append(raw[at + 9])
                at += size
        else:
            classes = linux_core_classes()
            if classes is None:
                return None
    except (OSError, ValueError, AttributeError):
        return None
    if not classes or max(classes) == min(classes):
        return None
    p = sum(1 for c in classes if c == max(classes))
    return p, len(classes) - p


def linux_core_classes(sys_root: str = "/sys"):
    """One class per physical core on Linux: 1 for a P-core, 0 for an E-core; None when the kernel does not say.
    #798: Intel's hybrid PMU lists (cpu_core/cpus, cpu_atom/cpus) when they exist; else cpu_capacity, where an E-core is
    one under 90% of the largest - Turbo Boost Max 3.0 gives the "favored" P-cores a slightly higher capacity (1024
    against 1012), so "below the maximum" counted 2 of a Core Ultra 7 270K Plus's 8 P-cores."""
    pmu = linux_hybrid_pmu(sys_root + "/devices")
    seen = {}
    for cpu in sorted((Path(sys_root) / "devices" / "system" / "cpu").glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        cap = cpu / "cpu_capacity"
        pkg, core = cpu / "topology" / "physical_package_id", cpu / "topology" / "core_id"
        if not cap.exists() and pmu is None:
            return None
        key = (pkg.read_text(encoding="utf-8").strip(), core.read_text(encoding="utf-8").strip()) \
            if pkg.exists() and core.exists() else cpu.name
        if pmu is not None:
            seen.setdefault(key, 0 if int(cpu.name[3:]) in pmu[1] else 1)
        else:
            seen.setdefault(key, int(cap.read_text(encoding="utf-8").strip()))
    classes = list(seen.values())
    if pmu is None:
        top = max(classes, default=0)
        classes = [1 if c * 10 >= top * 9 else 0 for c in classes]
    return classes


def cpulist(text: str) -> set:
    """A kernel cpulist ("0-7,16") as a set of CPU numbers."""
    out = set()
    for part in text.strip().split(","):
        lo, _, hi = part.strip().partition("-")
        if lo.isdigit():
            out.update(range(int(lo), int(hi or lo) + 1))
    return out


def linux_hybrid_pmu(root: str = "/sys/devices"):
    """#798: (P-core CPUs, E-core CPUs) from Intel's hybrid PMU lists (cpu_core/cpus, cpu_atom/cpus), or None on a CPU
    that has no such lists."""
    try:
        p = cpulist((Path(root) / "cpu_core" / "cpus").read_text(encoding="utf-8"))
        e = cpulist((Path(root) / "cpu_atom" / "cpus").read_text(encoding="utf-8"))
    except OSError:
        return None
    return (p, e) if p and e else None


def hybrid_pool_workers(cores) -> int | None:
    """#642 (Hardin22's measurement): on a hybrid CPU the expert pool runs best on the P-cores but the host loop's one
    plus HALF of the E-cores - an E-core runs the expert kernels ~2.2x slower and each layer waits for its slowest
    part (i9-14900KF, 8P + 16E: 15 workers decoded 165 / 116 tok/s against 106 / 84 with all 23).  Only on a CPU with
    more E-cores than P-cores: on an i7-13700KF (8P + 8E, docs/AMD_HIP.md's gfx1030 report) all 15 workers decoded
    38-42 tok/s against 36 with 8, so there the engine's own count stays.  None: the engine's own default (one worker
    per physical core but the host's) stays."""
    if not cores:
        return None
    p, e = cores
    if e <= p:
        return None
    return max(1, p - 1 + e // 2)


def recommend_pool_workers(args: list) -> list:
    """`args` with setup's recommended `--pool-workers` for a hybrid CPU, unless they set one already (the user's own).  A recommendation: the config line can be edited or removed."""
    n = hybrid_pool_workers(cpu_cores())
    if n is None or "--pool-workers" in args:
        return args
    p, e = cpu_cores()
    ok(f"hybrid CPU ({p} performance + {e} efficiency cores): {n} CPU expert workers - the performance cores and half "
       "of the efficiency cores (--pool-workers in the config)")
    return [*args, "--pool-workers", str(n)]


def linux_sockets(sys_root: str = "/sys"):
    """(sockets, physical cores per socket) from the kernel's topology files, or None when they do not say."""
    cores = {}
    for cpu in (Path(sys_root) / "devices" / "system" / "cpu").glob("cpu[0-9]*"):
        pkg, core = cpu / "topology" / "physical_package_id", cpu / "topology" / "core_id"
        try:
            cores.setdefault(pkg.read_text(encoding="utf-8").strip(), set()).add(core.read_text(encoding="utf-8").strip())
        except OSError:
            return None
    return (len(cores), min(len(c) for c in cores.values())) if cores else None


def cpu_sockets():
    """(sockets, physical cores per socket); None when unknown.  Windows: the packages and cores that
    GetLogicalProcessorInformationEx lists (RelationProcessorPackage 3, RelationProcessorCore 0)."""
    try:
        if not WIN:
            return linux_sockets()
        k32 = ctypes.windll.kernel32
        counts = {}
        for rel in (0, 3):
            n = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(rel, None, ctypes.byref(n))
            if not n.value:
                return None
            buf = ctypes.create_string_buffer(n.value)
            if not k32.GetLogicalProcessorInformationEx(rel, buf, ctypes.byref(n)):
                return None
            raw, at, c = buf.raw[:n.value], 0, 0
            while at + 8 <= len(raw):
                size = struct.unpack_from("<II", raw, at)[1]
                if size <= 0:
                    break
                c += 1
                at += size
            counts[rel] = c
        return (counts[3], counts[0] // counts[3]) if counts[3] else None
    except Exception:
        return None


def two_socket_note(sockets) -> list[str]:
    """Bench #674 #707 (2-socket Xeons: 17-18 workers beat 35 by ~20%): a tip to keep the expert pool on one socket's
    cores, one fewer for the host loop.  Nothing is written to the config."""
    if not sockets or sockets[0] < 2 or sockets[1] < 3:
        return []
    n = sockets[1] - 1
    return [f"tip: this PC has {sockets[0]} CPU sockets of {sockets[1]} cores. Expert workers on the other socket have "
            f"been measured slower than fewer, local ones (35 vs 17-18 on 2-socket Xeons): try --pool-workers {n} in "
            "the config's args"]


def cpu_info():
    """(name, avx2, avx512): avx512 means everything Strata's fast AVX-512 kernels use (F, BW, VL, VNNI, VBMI),
    the same test the engine makes (cpu_avx512_ok), not just AVX-512F."""
    name, avx2, avx512 = platform.processor() or "unknown CPU", False, False
    if WIN:
        pf = ctypes.windll.kernel32.IsProcessorFeaturePresent
        avx2 = bool(pf(40)) or _cpuid_avx2()      # PF_AVX2_INSTRUCTIONS_AVAILABLE, else the CPU itself (#159)
        n = out(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]).strip()
        name = n or name
        avx512 = bool(pf(41)) and _cpuid_avx512_full()
    else:
        try:
            txt = open("/proc/cpuinfo").read()
            mflags = re.search(r"^flags\s*:\s*(.*)$", txt, re.M)
            if mflags is None:
                # aarch64 lists Features, not the x86 flags line, and no "model name": lscpu names the cores (a DGX Spark:
                # Cortex-X925 + Cortex-A725). No AVX of any kind; the arm64 engine needs none.
                cores = re.findall(r"^\s*Model name:\s*(.+)$", out(["lscpu"]), re.M)
                name = " + ".join(dict.fromkeys(c.strip() for c in cores)) or (platform.processor() or "arm64 CPU")
                return name, False, False
            flags = set(mflags.group(1).split())
            avx2 = "avx2" in flags
            avx512 = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi"} <= flags
            m = re.search(r"^model name\s*:\s*(.*)$", txt, re.M)
            name = m.group(1) if m else name
        except OSError:
            pass
    return name, avx2, avx512


def _cpuid_floor() -> str:
    """Below AVX2 (Windows): "avx" when the CPU has AVX and the OS saves the YMM registers, "sse4.2" with SSE4.2 and
    POPCNT, else ""."""
    try:
        regs = (ctypes.c_uint32 * 4)()
        _run_stub(bytes([0x53, 0x49, 0x89, 0xC8, 0x89, 0xD0, 0x31, 0xC9, 0x0F, 0xA2,      # push rbx; r8=rcx; eax=edx; ecx=0; cpuid
                         0x41, 0x89, 0x00, 0x41, 0x89, 0x58, 0x04, 0x41, 0x89, 0x48, 0x08,  # [r8]=eax, [r8+4]=ebx, [r8+8]=ecx
                         0x41, 0x89, 0x50, 0x0C, 0x5B, 0xC3]),                             # [r8+12]=edx; pop rbx
                  ctypes.addressof(regs), 1)
        ecx1 = regs[2]
        if (ecx1 >> 27) & 1 and (ecx1 >> 28) & 1:                     # OSXSAVE, AVX
            xcr0 = (ctypes.c_uint32 * 2)()
            _run_stub(bytes([0x49, 0x89, 0xC8, 0x31, 0xC9, 0x0F, 0x01, 0xD0,                    # r8=rcx; ecx=0; xgetbv
                             0x41, 0x89, 0x00, 0x41, 0x89, 0x50, 0x04, 0xC3]), ctypes.addressof(xcr0))
            if xcr0[0] & 6 == 6:
                return "avx"
        return "sse4.2" if (ecx1 >> 20) & 1 and (ecx1 >> 23) & 1 else ""
    except Exception:
        return ""


def mac_major() -> int:
    """The macOS major version (11 for 11.7.10); 0 when it cannot be read or this is no Mac."""
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return 0


def is_arm64() -> bool:
    """An ARM64 CPU (DGX Spark / GB10, Grace): there is no AVX here."""
    return platform.machine().lower() in ("aarch64", "arm64")


def cpu_floor(avx2: bool) -> str:
    """The experimental older-CPU build this PC needs (#394 #595 #623): "" with AVX2 (the normal engine), "avx" (Sandy /
    Ivy Bridge, AMD Bulldozer), "none" (SSE4.2 + POPCNT: Nehalem, Westmere), or "unsupported".  STRATA_ISA_FLOOR=avx|
    none asks for that build on any PC (testing it on a newer one)."""
    forced = os.environ.get("STRATA_ISA_FLOOR", "").strip().lower()
    if forced in ("avx", "none"):
        return forced
    if is_arm64():
        return ""
    if avx2:
        return ""
    if WIN:
        f = _cpuid_floor()
    else:
        try:
            txt = open("/proc/cpuinfo").read()
            flags = set(re.search(r"^flags\s*:\s*(.*)$", txt, re.M).group(1).split())
        except (OSError, AttributeError):
            flags = set()
        f = "avx" if "avx" in flags else "sse4.2" if {"sse4_2", "popcnt"} <= flags else ""
    return {"avx": "avx", "sse4.2": "none"}.get(f, "unsupported")


def _cpuid_avx512_full() -> bool:
    """Windows has no feature bit for VNNI / VBMI: ask the CPU (CPUID leaf 7) through a tiny machine-code stub."""
    try:
        code = bytes([0x53, 0x49, 0x89, 0xC8, 0xB8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xC9, 0x0F, 0xA2,   # push rbx; r8=rcx; cpuid(7,0)
                      0x41, 0x89, 0x18, 0x41, 0x89, 0x48, 0x04, 0x5B, 0xC3])                   # [r8]=ebx,[r8+4]=ecx; pop rbx
        k32 = ctypes.windll.kernel32
        k32.VirtualAlloc.restype = ctypes.c_void_p
        buf = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
        if not buf:
            return False
        ctypes.memmove(buf, code, len(code))
        regs = (ctypes.c_uint32 * 2)()
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(buf)(ctypes.addressof(regs))
        ebx, ecx = regs[0], regs[1]
        need_ebx = (1 << 16) | (1 << 30) | (1 << 31)                   # F, BW, VL
        need_ecx = (1 << 1) | (1 << 11)                                # VBMI, VNNI
        return (ebx & need_ebx) == need_ebx and (ecx & need_ecx) == need_ecx
    except Exception:
        return False


def _run_stub(code: bytes, *args) -> None:
    """Runs a few bytes of x64 machine code (Windows calling convention: the arguments in rcx, rdx)."""
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32)
    buf = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
    if not buf:
        raise OSError("VirtualAlloc failed")
    try:
        ctypes.memmove(buf, code, len(code))
        ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * len(args))(buf)(*args)
    finally:
        k32.VirtualFree(buf, 0, 0x8000)


def _cpuid_avx2() -> bool:
    """AVX2 asked from the CPU (CPUID leaf 7 EBX bit 5), with the OS saving the YMM registers (OSXSAVE + XCR0):
    Windows' IsProcessorFeaturePresent(PF_AVX2) says no on some PCs whose CPU has it (a Ryzen 9 3950X, #159)."""
    try:
        def cpuid(leaf):
            regs = (ctypes.c_uint32 * 4)()
            _run_stub(bytes([0x53, 0x49, 0x89, 0xC8, 0x89, 0xD0, 0x31, 0xC9, 0x0F, 0xA2,      # push rbx; r8=rcx; eax=edx; ecx=0; cpuid
                             0x41, 0x89, 0x00, 0x41, 0x89, 0x58, 0x04, 0x41, 0x89, 0x48, 0x08,  # [r8]=eax, [r8+4]=ebx, [r8+8]=ecx
                             0x41, 0x89, 0x50, 0x0C, 0x5B, 0xC3]),                             # [r8+12]=edx; pop rbx
                      ctypes.addressof(regs), leaf)
            return list(regs)
        if cpuid(0)[0] < 7:
            return False
        ecx1 = cpuid(1)[2]
        if not (ecx1 >> 27) & 1 or not (ecx1 >> 28) & 1:             # OSXSAVE, AVX
            return False
        xcr0 = (ctypes.c_uint32 * 2)()
        _run_stub(bytes([0x49, 0x89, 0xC8, 0x31, 0xC9, 0x0F, 0x01, 0xD0,                        # r8=rcx; ecx=0; xgetbv
                         0x41, 0x89, 0x00, 0x41, 0x89, 0x50, 0x04, 0xC3]), ctypes.addressof(xcr0))
        if xcr0[0] & 6 != 6:                                           # the OS saves XMM and YMM
            return False
        return bool((cpuid(7)[1] >> 5) & 1)
    except Exception:
        return False


def gpus():
    """Every NVIDIA GPU, numbered as nvidia-smi numbers them (by PCI bus, the order the engine is told to use)."""
    s = out(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version",
             "--format=csv,noheader,nounits"])
    found = []
    for line in s.strip().splitlines():
        try:
            idx, name, mem, cc, drv = [x.strip() for x in line.split(",")]
            # a GPU that shares the system's memory (the DGX Spark's GB10) has no memory of its own: nvidia-smi says
            # [N/A]; its "VRAM" is the RAM ("unified")
            unified = mem.upper().strip("[]") == "N/A"
            found.append({"index": int(idx), "name": name, "vram_gb": ram_gb() if unified else float(mem) / 1024.0,
                          "arch": cc.replace(".", ""), "driver": drv, "unified": unified})
        except ValueError:
            continue
    return found


def gpu_free_gb(index: int):
    """The VRAM free on NVIDIA GPU `index` right now (nvidia-smi's memory.free; the desktop and other programs
    take theirs from it), or None when nvidia-smi cannot say."""
    s = out(["nvidia-smi", f"--id={index}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
    try:
        return float(s.strip().splitlines()[0]) / 1024.0
    except (ValueError, IndexError):
        return None


def gpu_drives_display(g) -> bool:
    """#779: True when nvidia-smi says this card has a display attached (display_active Enabled): its desktop needs
    VRAM too, and a full expert cache beside it has crashed laptops."""
    text = out(["nvidia-smi", "-i", str(g.get("index", 0)), "--query-gpu=display_active", "--format=csv,noheader"])
    return text.strip().lower() == "enabled"


def gpu_compute_mode(index: int) -> str:
    """#1445: nvidia-smi's compute mode for this card ("Default", "Exclusive_Process", "Prohibited", ...); "" when it
    does not say."""
    return out(["nvidia-smi", "-i", str(index), "--query-gpu=compute_mode", "--format=csv,noheader"]).strip()


def compute_mode_warning(index: int, mode: str) -> str | None:
    """#1445: the warning for a card that is not in the Default compute mode, or None.  In Exclusive_Process only one
    process may hold a CUDA context, so the engine, the vision encoder and the tuning run cannot share the card
    ("CUDA-capable device(s) is/are busy or unavailable"); Prohibited allows none.  A warning only: it is the
    administrator's setting, Strata never changes it."""
    if not mode or mode.lower() == "default" or mode.lower().startswith("n/a") or mode.lower().startswith("[n/a"):
        return None
    return (f"GPU {index} is in the compute mode {mode}, not Default: a second process cannot use the card while "
            "the first holds it, so the vision encoder or the tuning run can fail with \"CUDA-capable device(s) is/are "
            f"busy or unavailable\". If it does, set it back with: sudo nvidia-smi -i {index} -c DEFAULT")


def pcie_link(index: int) -> dict | None:
    """The NVIDIA card's PCIe link: {"gen": the generation card and board both run (an idle card drops to a lower
    one, so the current generation is not asked), "gpu_gen", "host_gen", "width", "max_width"}; None when nvidia-smi
    does not say."""
    s = out(["nvidia-smi", "-i", str(index), "--query-gpu=pcie.link.gen.max,pcie.link.gen.gpumax,pcie.link.gen.hostmax,"
             "pcie.link.width.current,pcie.link.width.max", "--format=csv,noheader,nounits"])
    try:
        gen, gpu_gen, host_gen, width, max_width = (int(x.strip()) for x in s.strip().splitlines()[0].split(","))
    except (ValueError, IndexError):
        return None
    return {"gen": gen, "gpu_gen": gpu_gen, "host_gen": host_gen, "width": width, "max_width": max_width}


PCIE_GBPS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.97, 5: 3.94}    # GB/s per lane, each direction


def pcie_lines(link: dict) -> tuple[str, str | None]:
    """(the ok line, a warning or None) for step 1.  The copy rate the engine measures is about 75% of the link's."""
    lim = []
    if link["gpu_gen"] > link["gen"]:
        lim.append(f"the card supports {link['gpu_gen']}.0, the board {link['host_gen']}.0")
    line = f"PCIe: {link['gen']}.0 x{link['width']}" + (f" ({'; '.join(lim)})" if lim else "")
    rate = PCIE_GBPS.get(link["gen"], 0) * link["width"]
    if 0 < rate < 12:
        line += (f" - up to ~{rate:.0f} GB/s to the GPU: long prompts are read slower than on a PCIe 4.0 x16 PC (their "
                 "experts are copied over it); the engine measures the link at start for the output speed")
    warn_line = None
    if link["width"] < link["max_width"]:
        # (#912) the width is read now, and some cards and laptops narrow the link while idle: a hint, not a verdict
        warn_line = (f"the GPU's PCIe link reads {link['width']} of its {link['max_width']} lanes right now (some cards "
                     "narrow it when idle); if it stays narrow under load: is it in the right slot (the one wired "
                     "x16), fully seated, and not sharing lanes with an M.2 drive? (the BIOS can say)")
    return line, warn_line


GPU_PICK = None                                         # --gpu N (issue #51); None: the card with the most VRAM
SPLIT_MIN_VRAM_GB = 8                                   # a card sharing a model holds the dense weights and its own
                                                        # prompt buffers too (docs/MULTI_GPU.md)
SPLIT_PROMPT_VRAM_GB = 12                               # #448: a split stage lends a prompt chunk's buffers from its
                                                        # own cache; below this one cannot fund a 4096-token chunk
                                                        # (a 10 GB RTX 3080 beside a 32 GB card: 512 tokens, prompts
                                                        # 6.2x slower), while the big card alone could


def cc(g) -> str:
    return f"{g['arch'][:-1]}.{g['arch'][-1]}"


OLD_GPUS = None       # why Pascal / Volta cards are admitted in this run (old_gpus_opt_in), None: they are not


def experimental_sm60() -> bool:
    """#295: STRATA_EXPERIMENTAL_SM60=1 admits Pascal (6.x) and Volta (7.0) cards, run by the experimental CUDA 12
    engine (-DSTRATA_EXPERIMENTAL_SM60=ON).  So does naming such a card (--gpu N / --gpus), --cuda 12, or a PC that
    has no newer card (old_gpus_opt_in)."""
    return os.environ.get("STRATA_EXPERIMENTAL_SM60", "").strip() == "1" or OLD_GPUS is not None


def sm60_card(arch) -> bool:
    return 60 <= int(arch) <= 70


def old_gpus_opt_in(found, named=(), cuda=None, other=False):
    """Why this run may use Pascal / Volta cards (the experimental CUDA 12 engine), or None.  The cards are an opt-in:
    the user named one (`named`: --gpu / --gpus), asked for --cuda 12, set STRATA_EXPERIMENTAL_SM60=1, or the PC has
    no card the CUDA 13 engine runs on and no supported AMD card (`other`; it used to stop there).  A PC with a
    newer card keeps recommending it."""
    old = [g for g in found if sm60_card(g["arch"])]
    if not old:
        return None
    if os.environ.get("STRATA_EXPERIMENTAL_SM60", "").strip() == "1":
        return "STRATA_EXPERIMENTAL_SM60=1"
    if str(cuda) == "12":
        return "--cuda 12"
    picked = [g for g in old if g["index"] in set(named)]
    if picked:
        return "you chose " + ", ".join(f"GPU {g['index']} ({g['name']})" for g in picked)
    if not other and not any(int(g["arch"]) >= CUDA13_MIN_ARCH for g in found):
        return "it is the only kind of NVIDIA GPU in this PC"
    return None


def named_gpus(gpu, gpus) -> list:
    """The card numbers --gpu / --gpus name (an unreadable value: none; parse_gpus says what is wrong later)."""
    try:
        if gpus and str(gpus).strip().lower() != "all":
            return [int(x) for x in str(gpus).split(",") if x.strip()]
        return [int(gpu)] if gpu is not None else []
    except ValueError:
        return []


def cuda_choice(archs, cuda=None, driver=None):
    """The CUDA toolkit of one model's engine: (12 or 13, why).  13 (the ready-made engine) unless a card is older
    than CUDA 13 supports (Pascal / Volta: CUDA 13 cannot compile for them) - one engine runs per model, so its oldest
    card decides.  `cuda` (--cuda 12|13) overrides it; setup recommends, it does not refuse (the caller warns)."""
    archs = sorted({int(x) for x in archs})
    old = [a for a in archs if a < CUDA13_MIN_ARCH]
    if str(cuda) == "13":
        return 13, ("--cuda 13 (as you chose)" + (f"; CUDA 13 has no code for sm_{old[0]}: the engine will not run "
                                                   "on that card" if old else ""))
    if str(cuda) == "12":
        return 12, "--cuda 12 (as you chose" + ("; RTX 50 (sm_120) engines built with CUDA 12.8 crashed on long "
                                                  "prompts, #220" if archs and archs[-1] >= 120 else "") + ")"
    if cuda is None and release_cuda_major() == 12:    # Momoe: the CUDA 12 release runs its CUDA 12 engines
        return 12, ("the CUDA 12 release (its RELEASE.json)" + (
            ". WARNING: upstream Strata reports that engines built with CUDA 12.8 crashed on long prompts on RTX 50 / "
            "Blackwell cards (sm_120; its issues #220, #224) - not checked by us; NVIDIA driver 580 or newer and the "
            "CUDA 13 release avoid it" if archs and archs[-1] >= 120 else ""))
    if old:
        return 12, (f"sm_{old[0]} is older than CUDA 13 supports (it dropped Pascal and Volta): this model runs the "
                    "experimental CUDA 12 engine")
    if driver and CUDA12_MIN_DRIVER <= int(driver) < MIN_DRIVER:      # #3843: a driver too old for CUDA 13 still runs the CUDA 12 engine
        return 12, (f"the NVIDIA driver {driver} is older than CUDA 13 needs ({MIN_DRIVER}): this model runs the CUDA 12 engine "
                    f"(it works with driver {CUDA12_MIN_DRIVER} or newer; a newer driver from https://www.nvidia.com/drivers gives the CUDA 13 engine)")
    return 13, None


def engine_dir(toolkit=13) -> Path:
    """The folder of the engine a model runs: engine/ (CUDA 13, or HIP), engine-cuda12/ (the experimental one)."""
    return ROOT / (ENGINE12_DIR if int(toolkit) == 12 else "engine")


def config_toolkit(cfg: dict) -> int:
    """12 when a model config runs the experimental CUDA 12 engine (its exe is in engine-cuda12/), else 13."""
    return 12 if cfg.get("cuda") == 12 or Path(str(cfg.get("exe", ""))).parent.name == ENGINE12_DIR else 13


def gpu_problem(g, together=False):
    """Why Strata cannot use this card, in plain words (None: it can)."""
    if int(g["arch"]) < 75 and not (sm60_card(g["arch"]) and experimental_sm60()):
        return (f"not supported - older than the RTX 20 series (compute capability {cc(g)}; Momoe needs 7.5 or "
                "newer" + ("; experimental: choose it with --gpu " + str(g["index"]) + " (the CUDA 12 engine, "
                          "docs/OLDER_GPUS.md)" if sm60_card(g["arch"]) else "") + ")")
    if together and g["vram_gb"] < SPLIT_MIN_VRAM_GB - 0.5:
        return (f"not supported together with other GPUs - {g['vram_gb']:.0f} GB of VRAM (a card sharing the model "
                f"needs {SPLIT_MIN_VRAM_GB} GB or more)")
    return None


def gpu_rank(g):
    """The order cards share a model in: the newest generation first (it gets the first layers and most of the
    work), then the most VRAM."""
    return (-int(g["arch"]), -round(g["vram_gb"]), g["index"])


def gpu_name(g) -> str:
    return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB)"


def gpu_table(found) -> None:
    say("  Your NVIDIA GPUs:")
    for g in found:
        p = gpu_problem(g)
        say(f"    GPU {g['index']}: {g['name']}, {g['vram_gb']:.0f} GB VRAM - " + ("can be used" if p is None else p))


def together_ok(found) -> list:
    """The cards that can share one model, in the order they would (empty if fewer than two)."""
    ok_ = sorted([g for g in found if gpu_problem(g, together=True) is None], key=gpu_rank)
    return ok_ if len(ok_) >= 2 else []


def split_short(cards) -> list:
    """#448: the later cards of a split that would cap its prompt chunk below what the first card alone reads (a card
    under SPLIT_PROMPT_VRAM_GB beside one that has it).  Empty: the split is recommended as before."""
    if len(cards) < 2 or cards[0]["vram_gb"] < SPLIT_PROMPT_VRAM_GB - 0.5:
        return []
    return [g for g in cards[1:] if g["vram_gb"] < SPLIT_PROMPT_VRAM_GB - 0.5]


def split_short_note(g) -> str:
    return (f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB) is too small to lend a split its prompt buffers: "
            "it would cap prompt reading at 512-2048-token chunks, several times slower than the first card alone "
            "(#448). It can serve as a helper expert cache instead (docs/SECOND_GPU.md)")


def parse_gpus(text, found) -> list:
    """--gpus / --gpu with several: "0,2" or "all" (every card that can share the model)."""
    if str(text).strip().lower() == "all":
        sel = [g["index"] for g in together_ok(found)]
        if not sel:
            gpu_table(found)
            fail("--gpus all: this PC does not have two GPUs Momoe can use together")
        return sel
    try:
        sel = [int(x) for x in str(text).split(",") if x.strip()]
    except ValueError:
        fail(f"--gpus takes GPU numbers as nvidia-smi numbers them, e.g. --gpus 0,2 (or --gpus all), not {text!r}")
    if len(sel) < 2 or len(set(sel)) != len(sel):
        fail("--gpus takes two or more different GPUs, e.g. --gpus 0,2 (one GPU: --gpu 0)")
    return sel


def check_gpus(sel, found, what="", yes=False, named=False) -> None:
    """Stops with a plain message when a chosen card is missing or cannot be used, and says what can.  named: the user
    named these cards (--gpus 0,1, or a config that has them): a card that is only short of VRAM for sharing the model
    is then a risk to confirm, not a stop (the owner's rule; --yes with the named cards is the consent)."""
    together = len(sel) > 1
    for i in sel:
        g = next((x for x in found if x["index"] == i), None)
        p = "not found on this PC" if g is None else gpu_problem(g, together)
        if p is None:
            continue
        if named and g is not None and gpu_problem(g) is None:     # it runs Strata; only its VRAM is small
            confirm_risk(f"GPU {i} ({g['name']}) has {g['vram_gb']:.0f} GB of VRAM: a card sharing the model needs "
                         f"{SPLIT_MIN_VRAM_GB} GB or more (it holds the dense weights of its layers and its own prompt "
                         "buffers), so the model may not start, or run slower than without it", True, yes,
                         f"GPU {i} ({g['name']}) {what}is not used together with other GPUs: {p}",
                         "leave it out of --gpus, or answer y to use it anyway", "  Use it anyway?")
            warn(f"GPU {i} ({g['name']}) is used together with the others, as you chose")
            continue
        say()
        gpu_table(found)
        can = together_ok(found)
        single = [x for x in found if gpu_problem(x) is None]
        ones = " or ".join(f"--gpu {x['index']}" for x in single)
        both = "--gpus " + ",".join(str(x["index"]) for x in can) if can else ""
        hint = ((f"use these together: {both}" + (f" (or one card: {ones})" if not together else "")) if can else
                f"use one card: {ones}" if single else "Momoe needs an NVIDIA RTX 20 series or newer card")
        fail(f"GPU {i}{'' if g is None else ' (' + g['name'] + ')'} {what}cannot be used: {p}", hint)


def engine_archs(toolkit=13):
    """The GPU generations the installed engine has code for: (archs, ptx), or None when there is none."""
    info = engine_dir(toolkit) / "BUILD.json"
    try:
        meta = json.loads(info.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return [int(x) for x in meta.get("archs", [])], bool(meta.get("ptx"))


def engine_archs_hip():
    """The AMD architectures the installed HIP engine was compiled for ("gfx1201", ...), or None."""
    try:
        meta = json.loads((ROOT / "engine" / "BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return [str(x) for x in meta.get("archs", [])] if meta.get("backend") == "hip" else None


def engine_runs_on(g, toolkit=13) -> bool:
    ea = engine_archs(toolkit)
    if ea is None or not ea[0]:
        return True
    archs, ptx = ea
    return int(g["arch"]) in archs or (ptx and int(g["arch"]) > max(archs))


def start_gpus(text):
    """--gpus when starting an installed model: NVIDIA cards as nvidia-smi numbers them, or on a PC whose AMD cards
    are the ones Strata can use, AMD cards as setup lists them ("all": every supported AMD card)."""
    if not text:
        return None
    found = gpus()
    if str(text).strip().lower() == "all" and not WIN and not together_ok(found):
        amd = amd_gpus()
        if len([g for g in amd if amd_problem(g) is None]) >= 2:
            return [g["index"] for g in amd_parse_gpus("all", amd)]
    if not found and not WIN:                          # #1594: no NVIDIA card, AMD ones: "1,0" names those, as setup lists them
        amd = amd_gpus()
        if amd:
            return [g["index"] for g in amd_parse_gpus(text, amd)]
    return parse_gpus(text, found)


def helper_pair(can) -> list:
    """The helper tier's pair (--helper-tier, docs/SECOND_GPU.md): the first two cards that can share a model when they
    are not the same card (another model or another amount of VRAM), the main one first.  Empty otherwise: two equal
    cards share a model better as a layer split."""
    if len(can) < 2:
        return []
    x, y = can[0], can[1]
    if x["name"] == y["name"] and round(x["vram_gb"]) == round(y["vram_gb"]):
        return []
    return [x, y]


def helper_tier_gb(g) -> float:
    """About how many GB of experts the helper card holds: its free VRAM less the 1.6 GB the tier keeps for its prompt
    buffers (measured: 8.0 GiB of experts on an RTX 3060 12 GB that also drives the desktop)."""
    free = gpu_free_gb(g["index"])
    return max(0.0, (free if free is not None else g["vram_gb"] - 0.5) - 1.6)


def helper_tier_lines(pair) -> list:
    x, y = pair
    text = (f"Or the helper tier: {gpu_name(x)} runs the model as it would alone, and {gpu_name(y)} holds a second "
            f"tier of experts under its cache - about {helper_tier_gb(y):.0f} GB of them that then need no RAM, so the "
            "PC keeps that much more memory free. Measured on an RTX 4070 Ti + RTX 3060 (Flash-Next IQ3_XXS): answers "
            "about as fast as the 4070 Ti alone, prompts up to ~4K tokens ~20% faster, 16K-token prompts ~12% slower. "
            "For two different cards (two equal ones share the model better). Details: docs/SECOND_GPU.md.")
    return textwrap.wrap(text, width=110, initial_indent="  ", subsequent_indent="  ")


def choose_gpus(a, found) -> list:
    """Which cards this install uses: --gpus / --gpu, or asked when two or more can share the model (the two best
    together recommended), else the supported card with the most VRAM.  Returns their numbers, the main one first."""
    if a.gpus:
        sel = parse_gpus(a.gpus, found)
        check_gpus(sel, found, yes=a.yes, named=str(a.gpus).strip().lower() != "all")
        if a.helper_tier and len(sel) != 2:
            fail("--helper-tier needs two GPUs", "name them with --gpus, the main one first: --gpus 1,0 --helper-tier")
        return sel
    if a.gpu is not None:
        check_gpus([a.gpu], found)
        return [a.gpu]
    single = sorted([g for g in found if gpu_problem(g) is None], key=lambda x: (-round(x["vram_gb"]), x["index"]))
    if not single:
        gpu_table(found)
        fail("none of your GPUs can run Momoe", "it needs an NVIDIA RTX 20 series or newer (compute capability 7.5+)")
    can = together_ok(found)
    if not can:
        if a.helper_tier:
            warn("--helper-tier: this PC has no two GPUs that can share a model; one GPU runs it")
            a.helper_tier = False
        return [single[0]["index"]]
    hp = helper_pair(can)
    if a.helper_tier:
        if hp:
            return [g["index"] for g in hp]
        warn("--helper-tier: the two GPUs are the same card - they share the model better as a layer split, which "
             "is offered instead (or name them: --gpus 0,1 --helper-tier)")
        a.helper_tier = False
    say()
    say(f"  Momoe can run the model on one GPU, or share it across {'these' if len(can) > 2 else 'both'}: then each"
        " card holds the")
    say("  experts of its own layers, so together they hold about twice as many, and prompts are read about 20%")
    say("  faster (details: docs/MULTI_GPU.md). A much slower extra card can also make it slower.")
    if hp:
        for line in helper_tier_lines(hp):
            say(line)
    opts = [can[:2]] + ([can] if len(can) > 2 else []) + ([hp] if hp else []) + [[g] for g in single]
    tier_at = 2 + (len(can) > 2) if hp else 0     # the helper tier's entry (1-based), 0: not offered
    # #448: a pair whose second card cannot lend a 4096-token chunk recommends the first card alone (still offered)
    short = split_short(can[:2])
    rec = next(i for i, o in enumerate(opts, 1) if o == [can[0]]) if short else 1
    for i, o in enumerate(opts, 1):
        if i == tier_at:
            label = f"{gpu_name(o[0])} + {gpu_name(o[1])} as its second expert tier (helper tier: less RAM)"
        else:
            label = (" + ".join(gpu_name(g) for g in o) + " together") if len(o) > 1 else gpu_name(o[0]) + " only"
        say(f"  {i}) {label}" + ("   (recommended)" if i == rec else ""))
    for g in found:
        if gpu_problem(g, together=True) is not None:
            say(f"     (GPU {g['index']}, {g['name']}: {gpu_problem(g, together=True)})")
    for g in short:
        say(f"     ({split_short_note(g)})")
    n = int(ask("Which GPUs?", [str(i) for i in range(1, len(opts) + 1)], str(rec), a.yes or a.check))
    a.helper_tier = n == tier_at
    return [g["index"] for g in opts[n - 1]]


def split_mmap(cfg: dict) -> bool:
    """#364 #384: the low-RAM mode's resident variant (--resident-experts) has no layer split yet.  A config with it
    that runs on several GPUs reads the experts the GPUs do not hold through the OS file cache instead
    (--mmap-experts: the placement those reports measured 1.3-1.6x faster than one GPU), said plainly - the engine
    used to refuse the pair.  #642: the engines from RESIDENT_SPLIT_ENGINE run it on a split, so it is kept.  True
    when the config changed."""
    a = cfg.get("args", [])
    if "--resident-experts" not in a or resident_split():
        return False
    a[a.index("--resident-experts")] = "--mmap-experts"
    warn("the low-RAM mode's resident variant (--resident-experts) has no layer split yet: on several GPUs the experts "
         "the GPUs do not hold are read through the OS file cache (--mmap-experts) instead, and RAM can fill up to 0 "
         "free during long prompts. One GPU keeps them in RAM (steady RAM use): START-HERE --setup, or --gpu N for a "
         "start")
    return True


def model_url_base(fam: dict, model: str) -> str:
    """The download folder of a size's files: the family's repository, or the size's own (Momoe: Ornith's AH-Q3K,
    from ahtx's repository), at its pinned revision."""
    repo = MODELS.get(model, {}).get("hf")
    return hf(repo) if repo else fam["hf"].format(q=size_of(model))


def model_file(fam: dict, model: str, i: int) -> str:
    """Shard i's file name: the family's pattern, or the model's own (#621: UD-IQ4_XS has three shards, not four)."""
    return MODELS.get(model, {}).get("file", fam["file"]).format(q=size_of(model), i=i)


def model_shards(fam: dict, model: str) -> int:
    return MODELS.get(model, {}).get("shards", fam.get("shards", 2))


def size_of(model: str) -> str:
    """The published size name of a MODELS key: the key itself, or its "size" (Qwen3.6-UD-IQ4_XS -> UD-IQ4_XS)."""
    return MODELS.get(model, {}).get("size", model)


def model_key(family: str, size: str | None) -> str | None:
    """The MODELS key of `size` in `family` (--model UD-IQ4_XS is Unsloth's Flash-Next file with --family unsloth,
    Qwen3.6-35B-A3B's with --family qwen36); a key is taken as it is.  None: the family has no such size."""
    if not size:
        return None
    if size in MODELS and family in MODELS[size].get("families", ("qwen", "swift")):
        return size
    return next((m for m, d in MODELS.items() if size_of(m).upper() == size.upper()
                 and family in d.get("families", ("qwen", "swift"))), None)


def model_choices() -> list:
    """What --model accepts: every size name, and the keys of the sizes another family shares a name with (and the
    ggml families' sizes)."""
    return list(dict.fromkeys([*(size_of(m) for m in MODELS), *MODELS,
                               *(q for f in GGML_FAMILIES.values() for q in f["models"]),
                               *(m for f in MULTI_FILE_FAMILIES.values() for m in f["models"]),
                               *(m for f in INKLING_FAMILIES.values() for m in f["models"])]))


def config_tag(cfg_path: Path) -> str:
    """The model tag a config was set up for: its "setup_tag" (a config named at setup, momoe setup), else the name's
    strata-<tag>.json."""
    try:
        tag = json.loads(Path(cfg_path).read_text(encoding="utf-8-sig")).get("setup_tag")
    except (OSError, ValueError, AttributeError):
        tag = None
    return tag if isinstance(tag, str) and tag else Path(cfg_path).stem[len("strata-"):]


def tag_config(tag: str):
    """The installed config set up for this tag: strata-<tag>.json, else the most recently used one named at setup."""
    own = config_dir() / f"strata-{tag.lower()}.json"
    if own.exists():
        return own
    named = [c for c in model_config_files(ROOT) if config_tag(c).lower() == tag.lower() and model_config(c, True)]
    return max(named, key=lambda c: c.stat().st_mtime, default=None)


def config_family(cfg_path: Path) -> str:
    """The family a config was set up for, from its tag (the original model's has no prefix); a model of your own
    (--gguf) counts as the family it was set up like (its "byo" record)."""
    try:
        base = (json.loads(Path(cfg_path).read_text(encoding="utf-8-sig")).get("byo") or {}).get("base")
    except (OSError, ValueError, AttributeError):
        base = None
    if base in FAMILIES:
        return base
    tag = config_tag(cfg_path)
    return next((f for f, d in FAMILIES.items() if d["tag"] and tag.startswith(d["tag"])), "qwen")


def two_gpus_opt_in_family(cfg_path: Path) -> bool:
    """A family two cards run only when asked for (--gpus, --helper-tier): Qwen3.6-35B-A3B and its fine-tunes, where
    a second card is no clear gain (QWEN36_TWO_GPUS)."""
    return bool(FAMILIES[config_family(cfg_path)].get("two_gpus_opt_in"))


# The Qwen3.6 family (Ornith-1.5-35B IQ4_XS) on an RTX 4070 Ti + RTX 3060 (the 3060 also holding ~3.9 GB of another
# program and the desktop), tools/strata_bench.py, 2026-10-23, tok/s, one card / layer split / --helper-tier:
#   32K context:  short chat 126.3 / 128.3 / 130.8, agent session 136.6 / 106.6 / 130.8, 16K prompt 4,475 / 3,569 / 3,513
#   256K context: short chat 103.5 / 121.7 / 127.2, agent session 114.3 / 110.3 / 118.0, 16K prompt 4,459 / 3,712 / 3,497
# Writing is faster with a big context, agent sessions about the same, long prompts ~20% slower: setup offers it, does
# not choose it.
QWEN36_TWO_GPUS = ("a second card is opt-in for this model: measured on an RTX 4070 Ti + RTX 3060, it writes short chats "
                   "~20% faster at 256K context, agent sessions about the same, and reads long prompts ~20% slower")


FLASH_NEXT_FLOOR_SLACK_GB = 4    # step 1's tolerance under a size's RAM line ("the smallest model needs ...")


def small_family(family: str) -> bool:
    """A family of the 35B-A3B models (Qwen3.6-35B-A3B and its fine-tunes: qwen36, ornith) - the model file holds its
    draft layer ("own_mtp"); the Flash-Next families do not."""
    return bool(FAMILIES.get(family, {}).get("own_mtp"))


def engine_runs_small(eng: Path) -> bool:
    """Does the engine in `eng` run the 35B-A3B families (qwen35moe): its program names SMALL_ENGINE_MARK."""
    try:
        return SMALL_ENGINE_MARK in (eng / EXE).read_bytes()
    except OSError:
        return False


def engine_runs_more(eng: Path) -> bool:
    """Does the engine in `eng` have the expert formats MORE_SIZES need: its program names FORMATS_ENGINE_MARK."""
    try:
        return FORMATS_ENGINE_MARK in (eng / EXE).read_bytes()
    except OSError:
        return False


def engine_runs_model(eng: Path, model: str) -> bool:
    """Does the engine in `eng` run this MODELS entry of a 35B-A3B family."""
    return engine_runs_small(eng) and (not MODELS[model].get("more") or engine_runs_more(eng))


def small_model(d: dict) -> bool:
    """A MODELS entry of a 35B-A3B family."""
    return any(small_family(f) for f in d.get("families", ()))


def qwen36_recommended(ram: float) -> bool:
    """Is Qwen3.6-35B-A3B the suggested family on this PC: no Flash-Next size reaches its RAM line (the Coder's 32 GB,
    less step 1's 4 GB of slack) - the 16-24 GB PCs.  Where a Flash-Next size fits, the default stays as it was."""
    floor = min(d["ram_gb"] for d in MODELS.values() if not small_model(d))
    return ram < floor - FLASH_NEXT_FLOOR_SLACK_GB


def small_size(family: str, ram: float, vram_gb: float = 0.0) -> str:
    """The size of a 35B-A3B family suggested for this RAM: the biggest (first listed) whose experts fit the RAM with
    the usual room beside them (no low-RAM mode), else the smallest (in the low-RAM mode).  On a card under
    SMALL_MODEL_VRAM_GB the smallest: the 4-bit size needs ~0.4 GB more of the card free (measured, see there).  The
    MORE_SIZES files only where the family has no other sizes (qwen36-bartowski, kat-coder)."""
    sizes = [m for m in MODELS if family in MODELS[m].get("families", ()) and not MODELS[m].get("experimental")]
    sizes = [m for m in sizes if not MODELS[m].get("more")] or sizes
    if 0 < vram_gb < SMALL_MODEL_VRAM_GB:
        return min(sizes, key=lambda m: MODELS[m]["arena_gb"])
    return next((m for m in sizes if not low_ram_needed(m, ram)), min(sizes, key=lambda m: MODELS[m]["arena_gb"]))


def qwen36_size(ram: float) -> str:
    """The Qwen3.6 size suggested for this RAM (UD-IQ4_XS from ~26 GB, UD-IQ3_S from ~24 GB)."""
    return small_size("qwen36", ram)


def budget_model(cfg: dict) -> str:
    """The Unsloth model a config with a RAM budget runs, from its --native shard's name (UD-Q4_K_XL by default)."""
    a = cfg.get("args", [])
    native = Path(a[a.index("--native") + 1]).name.upper() if "--native" in a and a.index("--native") + 1 < len(a) \
        else ""
    return next((m for m, d in MODELS.items() if d.get("budget") and f"-{m}-" in native), "UD-Q4_K_XL")


def unsloth_split_need_gb(model="UD-Q4_K_XL") -> float:
    """#498: the RAM UD-Q4_K_XL needs on several GPUs, where it has no RAM budget (the engine refuses
    --resident-budget-gib with a layer split): its GGUF files and UNSLOTH_RAM_LEFT_GB more (~135 GB).  Measured safe
    at 165 GiB (2x RTX 3090: MemAvailable never under 68 GiB); the 0-free case of #384 was 47 GB with a 70 GB model."""
    return MODELS[model]["download_gb"] + UNSLOTH_RAM_LEFT_GB


def split_budget(cfg: dict, yes: bool = False, explicit: bool = False) -> bool:
    """#498: a UD-Q4_K_XL config (its RAM budget, --resident-budget-gib) started on several GPUs.  The engine refused
    the budget with a layer split (it exited with code 2), so the split runs without it - all the experts loaded into
    RAM at start - where the RAM holds the GGUFs and 24 GB more; else setup says so and asks (#737: a recommendation,
    not a wall - 128 GB ran it fine): a "no" stops, before the config is saved; `explicit` (--gpus) with --yes goes on.
    #642: the engines from RESIDENT_SPLIT_ENGINE keep the resident RAM copy on a split - every card's cache left out
    of it, the rest ranked by the whole expert profile - and the budget is that copy's size, so it is kept, as
    split_mmap keeps --resident-experts.  True when the config changed."""
    a = cfg.get("args", [])
    if "--resident-budget-gib" not in a or resident_split():
        return False
    model = budget_model(cfg)
    need, ram = unsloth_split_need_gb(model), ram_gb()
    if ram < need:
        confirm_risk(f"{model} cannot share its RAM budget across GPUs (the engine has no layer split with it), and "
                     f"without the budget it needs ~{need:.0f} GB of RAM (its GGUF files and {UNSLOTH_RAM_LEFT_GB} GB "
                     f"more); this PC has {ram:.0f} GB. The estimate is a worst case: a 128 GB PC ran it (#737), but "
                     "it may page or stall here.", explicit, yes,
                     f"{model} on several GPUs needs ~{need:.0f} GB of RAM; this PC has {ram:.0f} GB",
                     "start it on one GPU: START-HERE.bat --gpu N (Linux: ./setup.sh --gpu N)")
    i = a.index("--resident-budget-gib")
    del a[i:i + 2]
    ok(f"{model} on several GPUs: no RAM budget (the engine has none with a layer split) - all its experts are "
       "loaded into RAM from the model files at start, and the files pass through the OS file cache (#498)")
    return True


REMOTE_EXPERT_OPT = "--remote-expert-opt"
HELPER_CACHE_FLAGS = ("--expert-cache-device1", "--expert-cache-device2", "--expert-cache-device3")


def recommend_remote_expert_opt(cfg: dict, off: bool = False) -> None:
    """0.1.39b (#578): a config on two or more GPUs with a helper cache gets --remote-expert-opt - the helper expert caches
    (--expert-cache-device1..3) then stay complementary to the main GPU's, return their rows already weighted and skip
    the CPU's activation quantization where no expert is left to it (dual RTX 4090: +63% mixed, +132% code over the
    plain helper path).  The engine uses it only with a helper cache; a layer split runs as before.  A recommendation:
    `off` (setup's --no-remote-expert-opt) or "remote_expert_opt": false in the config keeps it out, and a single-GPU
    config is not touched."""
    if len(gpu_sel(cfg.get("gpu"))) < 2:
        return
    args = cfg.setdefault("args", [])
    if off or cfg.get("remote_expert_opt") is False:
        if REMOTE_EXPERT_OPT in args:
            args.remove(REMOTE_EXPERT_OPT)
        return
    # #1352: --pipeline-windows (the first card starts the next window) is switched off by --remote-expert-opt (the
    # helper caches), so a config that asks for it keeps its pipeline: one of the two, not both (docs/MULTI_GPU.md)
    pw = args.index("--pipeline-windows") if "--pipeline-windows" in args else -1
    if pw >= 0 and pw + 1 < len(args) and args[pw + 1] != "0":
        if REMOTE_EXPERT_OPT in args:
            warn("--pipeline-windows and --remote-expert-opt are both in this config: the engine turns the pipeline off "
                 "beside the helper caches. Keep one - remove --remote-expert-opt for the pipeline "
                 "(docs/MULTI_GPU.md, #1352)")
        else:
            ok("multi-GPU: --pipeline-windows is set, so --remote-expert-opt is not added (the helper caches turn the "
               "pipeline off; docs/MULTI_GPU.md)")
        return
    # #1447: the flag acts only on the helper caches (--expert-cache-device1..3); without one the engine builds nothing
    # from it, and a plain layer split gained a flag that says "helpers" for no reason. Setup adds it only beside a
    # helper cache; a flag already in the config stays (the user's, or an earlier setup's - harmless).
    if not any(a.split("=", 1)[0] in HELPER_CACHE_FLAGS for a in args):
        return
    if REMOTE_EXPERT_OPT not in args:
        args.append(REMOTE_EXPERT_OPT)
        ok("multi-GPU: --remote-expert-opt (helper expert caches complementary to the main GPU's, #578; "
           "--no-remote-expert-opt leaves it out)")


def offer_together(cfg_path: Path, cfg: dict, yes: bool) -> dict:
    """Starting a model set up for one card on a PC with two or more that can share it: asked once (the answer is
    saved in its config)."""
    if isinstance(cfg.get("gpu"), list) or cfg.get("gpus_asked") or two_gpus_opt_in_family(cfg_path):
        return cfg                                     # (Qwen3.6-35B-A3B: two cards only when asked for)
    if Path(str(cfg.get("exe"))).name == Q4_EXE:       # Momoe: Qwen4's engine is faster on one card (RTX 4070 Ti +
        return cfg                                     # RTX 3060 split: chat 78.5 / agent 79.3 tok/s, prompts 2,062 /
                                                       # 2,670 against the 4070 Ti alone's 93.9 / 103.9, 3,864 / 4,309)
    found = gpus()
    can = together_ok(found)
    if not can:
        return cfg
    # #498: UD-Q4_K_XL's RAM budget had no layer split; without it the RAM must hold the GGUFs and 24 GB more.  #642:
    # the engines from RESIDENT_SPLIT_ENGINE keep the budget on both cards, so any RAM is offered them (one GPU stays
    # the recommendation, the tested setup)
    budget = "--resident-budget-gib" in cfg.get("args", [])
    if budget and not resident_split() and ram_gb() < unsloth_split_need_gb(budget_model(cfg)):
        return cfg
    pair = can[:2]
    cfg["gpus_asked"] = True
    # #364 #384: the resident low-RAM variant stays on one card unless the user says otherwise (its RAM use is steady);
    # #642: the engines from RESIDENT_SPLIT_ENGINE keep it on both cards, so they are offered as for any config
    resident = "--resident-experts" in cfg.get("args", []) and not resident_split()
    say()
    say("  This PC has " + " and ".join(gpu_name(g) for g in pair) + ": Momoe can share the model across both.")
    say("  Together they hold about twice the model's experts and read prompts about 20% faster (docs/MULTI_GPU.md).")
    if resident:
        say("  This model runs in the low-RAM mode with its experts kept in RAM, on one GPU (recommended: steady RAM")
        say("  use). On both, the experts the GPUs do not hold are read through the OS file cache instead: faster in")
        say("  two reports (#364, #384), but RAM can fill up to 0 free during long prompts.")
    if budget and resident_split():
        say(f"  This model ({budget_model(cfg)}) runs on one GPU with a RAM budget of its experts (recommended: the tested")
        say("  setup). On both it keeps the budget: each card caches the experts of its own layers, and the RAM holds")
        say("  the hottest of the rest (#642).")
    elif budget:
        say(f"  This model ({budget_model(cfg)}) runs on one GPU with a RAM budget of its experts (recommended: the tested")
        say("  setup). On both it has no budget: all its experts are loaded into RAM at start, which this PC's RAM")
        say("  holds - about twice as fast in #498 (2x RTX 3090: 31 -> 64-78 tokens/s).")
    short = split_short(pair)             # #448: one card recommended (asked "n" by default), as for --resident
    for g in short:
        say(f"  {split_short_note(g)}.")
    tk = config_toolkit(cfg)
    missing = [g for g in pair if not (engine_runs_on(g) if tk == 13 else engine_runs_on(g, tk))]
    if missing:
        say("  The installed engine has no code for " + ", ".join(g["name"] for g in missing) + ": to use them "
            "together, run START-HERE.bat --setup --gpus " + ",".join(str(g["index"]) for g in pair))
    elif ask("  Use both from now on? (you can change it later: START-HERE.bat --gpu N for one card)",
             ["y", "n"], "n" if resident or short or budget else "y", yes) == "y":
        cfg["gpu"] = [g["index"] for g in pair]
        cfg["layer_split"] = cfg.get("layer_split") or "auto"
        split_mmap(cfg)
        split_budget(cfg)
        recommend_remote_expert_opt(cfg)
        ok("from now on this model runs on " + " + ".join(gpu_name(g) for g in pair))
    else:
        ok("staying on one GPU (START-HERE.bat --gpus " + ",".join(str(g["index"]) for g in pair) + " switches)")
    write_config(cfg_path, cfg)
    return cfg


def gpu_info(pick=None):
    """The GPU Strata runs on: `pick` (nvidia-smi's number) if given, else the one with the most VRAM (ties: the
    lower number).  None when there is no NVIDIA GPU.  The dict also says how many there are ("count")."""
    found = gpus()
    if not found:
        return None
    pick = GPU_PICK if pick is None else pick
    if pick is not None:
        g = next((x for x in found if x["index"] == pick), None)
        if g is None:
            fail(f"there is no GPU {pick}: " + ", ".join(f"{x['index']} = {x['name']}" for x in found))
    else:
        g = max(found, key=lambda x: (round(x["vram_gb"]), -x["index"]))
    return {**g, "count": len(found)}


def find_nvcc(below=None):
    """The newest CUDA toolkit's nvcc and its (major, minor); with `below`, the newest older than that version.
    #601: STRATA_NVCC=<path to nvcc> is the only one considered (a newer toolkit beside it that cannot build on this
    PC - CUDA 12.9 with glibc 2.43 - is not taken instead)."""
    pick = os.environ.get("STRATA_NVCC")
    if pick:
        if not Path(pick).exists():
            warn(f"STRATA_NVCC={pick}: no such file; looking for a CUDA toolkit as usual")
        else:
            v = re.search(r"release (\d+)\.(\d+)", out([pick, "--version"]))
            ver = (int(v.group(1)), int(v.group(2))) if v else None
            if ver and below is not None and ver >= below:
                warn(f"STRATA_NVCC={pick} is CUDA {ver[0]}.{ver[1]}; this build needs one older than "
                     f"{below[0]}.{below[1]}")
                return (None, None)
            return (pick, ver) if ver else (None, None)
    cands = [shutil.which("nvcc")]
    for var in ("CUDA_PATH", "CUDA_HOME"):           # CUDA_HOME: Linux's usual name (#601)
        if os.environ.get(var):
            cands.append(str(Path(os.environ[var]) / "bin" / ("nvcc.exe" if WIN else "nvcc")))
    if WIN:
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.exists():
            cands += [str(p / "bin" / "nvcc.exe") for p in sorted(base.iterdir(), reverse=True)]
    else:
        cands += [str(p / "bin" / "nvcc") for p in sorted(Path("/usr/local").glob("cuda*"), reverse=True)]
        cands += [str(p / "bin" / "nvcc") for p in sorted(Path("/opt").glob("cuda*"), reverse=True)]   # Arch (#46)
    best = (None, None)
    for c in dict.fromkeys(cands):                     # every toolkit found; the newest wins
        if c and Path(c).exists():
            v = re.search(r"release (\d+)\.(\d+)", out([c, "--version"]))
            ver = (int(v.group(1)), int(v.group(2))) if v else None
            if ver and (below is None or ver < below) and (best[1] is None or ver > best[1]):
                best = (c, ver)
    return best


def find_vcvars(cuda_v=None):
    """Visual Studio's vcvars64.bat.  #985: CUDA 13.0-13.2 accept Visual Studio 2019 and 2022 only, so a newer one
    (2026 = version 18) is taken only with CUDA 13.3 or newer (`cuda_v`, the toolkit's (major, minor)).

    The version range is CUDA's requirement alone, so a caller with no CUDA (`cuda_v is None`) asks vswhere for no
    range at all: the CPU image encoder is built by MSVC, which is happy with any version (tools/hip/build_windows.bat
    already calls vswhere that way).  With the range applied to every caller, a machine whose only C++ tools are
    Visual Studio 2026 gets None back and nothing can be built there (#881).  STRATA_VCVARS=<vcvars64.bat> picks one
    by hand, for an install vswhere cannot use."""
    override = os.environ.get("STRATA_VCVARS")
    if override:
        v = Path(override)
        return v if v.exists() else None
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.exists():
        return None
    # CUDA 13 accepts Visual Studio 2019 and 2022 only: a newer one (2026 = version 18) installed next to them
    # must not be picked ("unsupported Microsoft Visual Studio version"); with only a newer one there is none
    args = [str(vswhere), "-latest", "-products", "*"]
    if cuda_v is not None:
        upper = "19.0" if tuple(cuda_v) >= (13, 3) else "18.0"
        args += ["-version", f"[16.0,{upper})"]
    args += ["-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"]
    p = out(args).strip()
    v = Path(p) / "VC/Auxiliary/Build/vcvars64.bat" if p else None
    return v if v and v.exists() else None


def find_tool(name):
    """A tool on PATH, or the one pip installed next to this Python (cmake, ninja).  A PATH copy that does not run
    (a pip launcher whose Python is gone) is skipped for the one next to this Python."""
    p = shutil.which(name)
    if p:
        try:
            if subprocess.run([p, "--version"], capture_output=True, timeout=30).returncode == 0:
                return p
        except (OSError, subprocess.SubprocessError):
            pass
    for d in (Path(sys.executable).parent / "Scripts", Path(sys.executable).parent,
              Path.home() / ".local" / "bin"):
        c = d / (name + (".exe" if WIN else ""))
        if c.exists():
            return str(c)
    return None


def free_gb(path):
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


# ------------------------------------------------------------------------------------------------ downloads
def drop_archive(z: Path) -> None:
    """An unpacked or refused engine archive and its .done mark go: a refused one kept them, and every later run
    reused it ("already downloaded") instead of the published one (PR #324)."""
    z.unlink(missing_ok=True)
    z.with_name(z.name + ".done").unlink(missing_ok=True)


# Parallel ranged downloads (0.2.0).  One TCP stream often cannot fill a fast line (a long or lossy route, a CDN that limits
# each connection): download() takes the file in DL_CHUNK pieces over several connections, writes each piece at its own offset,
# and keeps the finished pieces in <name>.part.chunks so a stopped download continues where it was.  Anything that is not a
# ranged file of known length (no Range support, no length, a small file) is one stream, as before.
DL_CONNECTIONS = 16             # STRATA_DL_CONNECTIONS=1 restores one stream (for testers)
DL_CHUNK = 32 << 20             # bytes per piece: what the piece list records and what a failed request loses at most
DL_RUN = 4                      # pieces one request asks for (4 x 32 MiB): a new connection per piece spends its first seconds
                                # in TCP slow start (measured: 8 connections 66 MB/s with a request per piece, 73 with 128 MiB)


def _urlopen(req, timeout=None):
    """Every download's request (upstream routes it through Strata Control's network policy, which Momoe does not have).
    One to huggingface.co carries the Hugging Face token when setup has one (--gguf: a gated repository), and a
    redirect to another host does not (hf_auth)."""
    req, opener = hf_auth(req)
    return opener.open(req, timeout=timeout) if opener else urllib.request.urlopen(req, timeout=timeout)
DL_MIN_PARALLEL = 256 << 20     # smaller files are one stream
DL_CHUNK_TRIES = 5              # tries per request (1, 2, 4, 8 s apart) before the round is given up and run again
DL_ROUNDS = 30                  # rounds (10 s apart) before the download is given up, like the 30 tries of one stream
DL_BACKOFF = 1.0                # seconds before the second try of a request, doubled each time (tests set 0)
DL_SAVE_EVERY = 5.0             # seconds between writes of the progress file


def dl_connections() -> int:
    """How many connections a big download uses: STRATA_DL_CONNECTIONS, else DL_CONNECTIONS (1 = one stream)."""
    raw = (os.environ.get("STRATA_DL_CONNECTIONS") or "").strip()
    try:
        n = int(raw) if raw else DL_CONNECTIONS
    except ValueError:
        n = DL_CONNECTIONS
    return max(1, min(n, 32))


class _NoRange(Exception):
    """The server does not answer a byte range with that range (no 206, or another range): one stream instead."""


class _DiskError(Exception):
    """The .part file cannot be written (disk full, no permission): retrying would not help."""


class _PieceFailed(Exception):
    """A piece failed DL_CHUNK_TRIES times."""


class _Changed(Exception):
    """The server's file is not the one the first pieces came from (another ETag): what was written cannot be trusted."""


_CONTENT_RANGE = re.compile(r"\s*bytes (\d+)-(\d+)/(\d+)\s*$")


def _etag(headers) -> str | None:
    """The object identity a response names: ETag without the weak mark and quotes; None when it sends none."""
    raw = (headers.get("ETag") or "").strip()
    if raw[:2] in ("W/", "w/"):
        raw = raw[2:]
    return raw.strip('"') or None


def _check_ranged(r, pos: int, end: int, total: int, etag: str | None):
    """A ranged answer is trusted only when it is exactly the bytes asked for: status 206, Content-Range `pos-end/total`
    (a 200 with the whole file, another range or another total is the server not honouring the request), a Content-Length
    that fits, and the same object (ETag) as the first answer.  _NoRange: this server cannot be used with ranges;
    OSError: a bad answer worth asking again (another edge)."""
    if r.status != 206:
        raise _NoRange(f"HTTP {r.status}")
    m = _CONTENT_RANGE.match(r.headers.get("Content-Range") or "")
    if not m or (int(m.group(1)), int(m.group(2)), int(m.group(3))) != (pos, end, total):
        raise _NoRange(f"Content-Range {(r.headers.get('Content-Range') or '')!r} for bytes {pos}-{end}/{total}")
    cl = (r.headers.get("Content-Length") or "").strip()
    if cl and cl.isdigit() and int(cl) != end - pos + 1:
        raise OSError(f"Content-Length {cl} for {end - pos + 1} bytes asked")
    got = _etag(r.headers)
    if etag and got and got != etag:
        raise OSError("the server answered with another version of the file")


def _write_all(f, pos: int, data):
    """Write `data` at `pos`; a raw unbuffered file may take fewer bytes than it was given, so go on until all are down."""
    view = memoryview(data)
    f.seek(pos)
    done_n = 0
    while done_n < len(view):
        n = f.write(view[done_n:])
        if not n:
            raise OSError("the disk took no more bytes")
        done_n += n


def _read_exact(f, pos: int, n: int) -> bytes:
    f.seek(pos)
    parts = []
    while n > 0:
        b = f.read(n)
        if not b:
            break
        parts.append(b)
        n -= len(b)
    return b"".join(parts)


def _url_ttl(url: str):
    """Seconds a signed URL (the CDN's, after the redirect) is still valid by its own query, else None."""
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    try:
        if "Expires" in q:
            ttl = float(q["Expires"][0]) - time.time()
        elif "X-Amz-Expires" in q and "X-Amz-Date" in q:
            t0 = calendar.timegm(time.strptime(q["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ"))
            ttl = t0 + float(q["X-Amz-Expires"][0]) - time.time()
        else:
            return None
    except (ValueError, OverflowError):
        return None
    return ttl if 0 < ttl < 30 * 86400 else None       # a PC clock that is far off says nothing: a 403 re-resolves


class _Source:
    """The URL the pieces are read from: the redirect (Hugging Face answers with a signed, time-limited CDN address) is
    resolved once and reused; it is resolved again a little before it expires and after a 401/403/410."""

    def __init__(self, url: str, total: int):
        self.url, self.total = url, total
        self.final, self.deadline = None, None
        self.etag = None                                 # the object the first answer named; every later answer must match
        self.lock = threading.Lock()

    def resolve(self, stale=None) -> str:
        with self.lock:
            if stale is not None and self.final is not None and self.final != stale:
                return self.final                        # another connection already got a fresh address
            req = urllib.request.Request(self.url, headers={"User-Agent": "strata-setup", "Range": "bytes=0-0"})
            with _urlopen(req, timeout=60) as r:
                cr = (r.headers.get("Content-Range") or "").strip()
                if r.status != 206 or cr != f"bytes 0-0/{self.total}":
                    raise _NoRange(f"HTTP {r.status}, Content-Range {cr!r}")
                tag = _etag(r.headers)
                if self.etag and tag and tag != self.etag:
                    raise _Changed(f"the file on the server changed while it was downloaded ({self.etag[:12]} -> {tag[:12]})")
                self.etag = self.etag or tag
                r.read(1)
                final = r.geturl() or self.url
            ttl = _url_ttl(final)
            self.final = final
            self.deadline = time.monotonic() + max(ttl - 120, 0) if ttl else None
            return final

    def get(self) -> str:
        with self.lock:
            cur, expired = self.final, self.deadline is not None and time.monotonic() >= self.deadline
        return self.resolve(stale=cur) if cur is None or expired else cur


class _Pieces:
    """The shared state of one parallel download: finished pieces, bytes of the pieces in flight, the stop flags."""

    def __init__(self, total: int, done: set, conns: int = 1):
        self.total, self.n, self.conns = total, -(-total // DL_CHUNK), conns
        self.done, self.flight = set(done), {}
        self.lock = threading.Lock()
        self.stop = threading.Event()                    # the whole download stops (Ctrl-C, a fatal error)
        self.abort_round = threading.Event()             # a piece failed for good: end this round, run the next
        self.fatal, self.errors = None, []

    def size(self, i: int) -> int:
        return min((i + 1) * DL_CHUNK, self.total) - i * DL_CHUNK

    def add(self, i: int, n: int):
        with self.lock:
            self.flight[i] = self.flight.get(i, 0) + n

    def finish(self, i: int):
        with self.lock:
            self.flight.pop(i, None)
            self.done.add(i)

    def have(self) -> int:
        with self.lock:
            return sum(self.size(i) for i in self.done) + sum(self.flight.values())

    def snapshot(self) -> set:
        with self.lock:
            return set(self.done)


def _ranges(done) -> list:
    out = []
    for i in sorted(done):
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _prefix_bytes(done: set, total: int) -> int:
    """Bytes of the unbroken run of finished pieces from the start of the file."""
    i = 0
    while i in done:
        i += 1
    return min(i * DL_CHUNK, total)


def _load_pieces(part: Path, total: int) -> set:
    """The finished pieces of an earlier run.  <name>.part.chunks lists them; a .part without it comes from one stream
    (an older setup, or STRATA_DL_CONNECTIONS=1): its bytes are a run from the start, so those pieces are finished."""
    side = part.with_name(part.name + ".chunks")
    n = -(-total // DL_CHUNK)
    try:
        size = part.stat().st_size if part.is_file() else None
    except OSError:
        size = None
    if side.is_file():
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
            if data.get("v") == 1 and data.get("total") == total and data.get("chunk") == DL_CHUNK and size is not None:
                done = {i for a, b in data["done"] for i in range(int(a), min(int(b), n))}
                return {i for i in done if min((i + 1) * DL_CHUNK, total) <= size}
        except (OSError, ValueError, TypeError, KeyError):
            pass
        side.unlink(missing_ok=True)                    # not this file's list: start the file over
        part.unlink(missing_ok=True)
        return set()
    if size is None:
        return set()
    if size > total:
        part.unlink(missing_ok=True)
        return set()
    return set(range(n)) if size >= total else set(range(size // DL_CHUNK))


def _save_pieces(part: Path, total: int, done: set) -> bool:
    """Flush the data first, then record the pieces: a list never names bytes the disk does not have.  False when the
    list could not be written (an older list stays, which only costs re-downloading a few pieces after a stop)."""
    try:
        with open(part, "r+b") as g:
            os.fsync(g.fileno())
        side = part.with_name(part.name + ".chunks")
        tmp = side.with_name(side.name + ".tmp")
        tmp.write_text(json.dumps({"v": 1, "total": total, "chunk": DL_CHUNK, "done": _ranges(done)}), encoding="utf-8")
        with open(tmp, "r+b") as g:
            os.fsync(g.fileno())
        os.replace(tmp, side)
        return True
    except OSError:
        return False


def _claim_part(part: Path, url: str, etag: str | None = None):
    """Record where a .part's bytes come from (<name>.part.src: the address asked, and the file's ETag when the server
    names one).  A .part written from another address (the other mirror, another revision) or from another version of
    the file is dropped with its piece list: two sources are not mixed inside one file, even when they should hold the
    same bytes.  A .part from an older setup has no record and is kept as before."""
    src = part.with_name(part.name + ".src")
    try:
        old = json.loads(src.read_text(encoding="utf-8")) if src.is_file() else None
    except (OSError, ValueError):
        old = {}
    if old is not None:
        same = isinstance(old, dict) and old.get("url") == url and not (old.get("etag") and etag and old.get("etag") != etag)
        if not same:
            part.unlink(missing_ok=True)
            part.with_name(part.name + ".chunks").unlink(missing_ok=True)
            src.unlink(missing_ok=True)
            old = None
    if old is None or (etag and not old.get("etag")):
        try:
            src.write_text(json.dumps({"url": url, "etag": etag}), encoding="utf-8")
        except OSError:
            pass


def _single_ready(part: Path):
    """Before one stream continues a .part: keep only the unbroken run from the start of the file (what a parallel
    download left may have gaps behind it) and drop the list."""
    side = part.with_name(part.name + ".chunks")
    if not side.is_file():
        return
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
        keep = _prefix_bytes({i for a, b in data["done"] for i in range(int(a), int(b))}, int(data["total"]))
        if data.get("chunk") != DL_CHUNK:
            keep = 0
    except (OSError, ValueError, TypeError, KeyError):
        keep = 0
    try:
        if part.is_file():
            with open(part, "r+b") as g:
                g.truncate(min(keep, part.stat().st_size))
    except OSError:
        part.unlink(missing_ok=True)
    side.unlink(missing_ok=True)


def _take_run(st: _Pieces, todo: list) -> list:
    """The next request's pieces: up to DL_RUN neighbours from the front of `todo`; fewer near the end, so the last pieces
    are spread over every connection and no single slow one holds the finish."""
    with st.lock:
        if not todo:
            return []
        n = max(1, min(DL_RUN, len(todo) // (2 * st.conns)))
        run = [todo.pop(0)]
        while len(run) < n and todo and todo[0] == run[-1] + 1:
            run.append(todo.pop(0))
        return run


def _fetch_run(src: _Source, st: _Pieces, f, run: list):
    """One ranged request for the neighbouring pieces in `run`, written at their offsets; each piece counts as finished
    when its last byte is down.  Every answer is checked to be exactly the range asked for (status, Content-Range, length,
    ETag); a connection that breaks continues from the byte it reached."""
    start = run[0] * DL_CHUNK
    end = min((run[-1] + 1) * DL_CHUNK, st.total) - 1
    pos, tries = start, 0
    with st.lock:
        for i in run:
            st.flight[i] = 0
    while True:
        if st.stop.is_set():
            return
        url, err, wait, ra = None, None, None, 0.0
        attempt_pos = pos
        try:
            url = src.get()
            req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": f"bytes={pos}-{end}"})
            with _urlopen(req, timeout=60) as r:
                _check_ranged(r, pos, end, st.total, src.etag)
                while pos <= end:
                    if st.stop.is_set():
                        return
                    cur = pos // DL_CHUNK
                    cur_end = min((cur + 1) * DL_CHUNK, st.total)             # one past the piece's last byte
                    b = r.read(min(1 << 20, cur_end - pos))
                    if not b:
                        raise IOError("the connection closed early")
                    try:
                        _write_all(f, pos, b)
                    except OSError as e:
                        raise _DiskError(str(e)) from e
                    pos += len(b)
                    st.add(cur, len(b))
                    if pos == cur_end:
                        st.finish(cur)
                        if pos <= end and st.abort_round.is_set():            # a piece failed for good: stop at a piece edge
                            with st.lock:
                                for i in run:
                                    if i not in st.done and st.flight.get(i) == 0:
                                        st.flight.pop(i, None)
                            return
            return
        except (_NoRange, _DiskError, _Changed):
            raise
        except urllib.error.HTTPError as e:
            err = e
            if e.code in (401, 403, 410) and url is not None:       # the signed address ran out: ask for a new one
                try:
                    src.resolve(stale=url)
                    wait = 0
                except (_NoRange, _Changed):
                    raise
                except (OSError, http.client.HTTPException):
                    pass
            elif e.code in (429, 503):
                try:
                    ra = min(float(e.headers.get("Retry-After") or 0), 60)
                except (TypeError, ValueError):
                    pass
        except (OSError, http.client.HTTPException) as e:
            err = e
        # A try that moved forward is not a failed one.  The request goes on from the byte it reached: what came before the
        # break is exactly the range that was asked for (the answer's status, Content-Range, length and ETag were checked and
        # every byte was written in full), and writing a piece again from its start would make a route that resets more often
        # than every DL_CHUNK bytes unable to finish any piece.  The whole-file SHA-256 and the repair are the net behind it.
        tries = 1 if pos > attempt_pos else tries + 1
        if tries >= DL_CHUNK_TRIES:
            raise _PieceFailed(str(err))
        st.stop.wait(max(DL_BACKOFF * 2 ** (tries - 1), ra) if wait is None else wait)


def _piece_worker(src: _Source, st: _Pieces, todo: list, part: Path):
    try:
        with open(part, "r+b", buffering=0) as f:
            while not (st.stop.is_set() or st.abort_round.is_set()):
                run = _take_run(st, todo)
                if not run:
                    return
                _fetch_run(src, st, f, run)
    except _PieceFailed as e:
        st.errors.append(e)
        st.abort_round.set()
    except (_NoRange, _DiskError, _Changed) as e:
        st.fatal = st.fatal or e
        st.stop.set()
    except OSError as e:                                # the .part itself could not be opened
        st.fatal = st.fatal or _DiskError(str(e))
        st.stop.set()


class StallNote:
    """A download that gets no byte for a while says so (#3567): "stalled at 69%" instead of a silent line that never moves. `check` is called
    often with the bytes so far; it answers a sentence at most once a minute while nothing arrives, and None otherwise."""

    AFTER = 120.0

    def __init__(self, now: float = 0.0):
        self.have, self.since, self.said = -1, now, 0.0

    def check(self, have: int, total: int, now: float) -> str | None:
        if have != self.have:
            self.have, self.since, self.said = have, now, 0.0
            return None
        idle = now - self.since
        if idle < self.AFTER or now - self.said < 60:
            return None
        self.said = now
        return (f"no data for {int(idle // 60)} min at {100 * have // max(1, total)}%: the connection is stuck. It keeps trying; to stop, press Ctrl+C, "
                "and run the same command again: the download continues where it stopped")


DL_PROBE_WAITS = (1.0, 3.0)                     # seconds before the 2nd and the 3rd range probe


def _probe_retryable(exc: BaseException) -> bool:
    """Is a failed range probe worth one more try?  A hiccup is (a timeout, a reset or dropped connection, a busy server: 429/5xx); no internet
    is not (no DNS answer, no route, refused): that fails at once, with no wait and no message (offline users, owner 11-01)."""
    import errno
    import socket
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (429, 500, 502, 503, 504)
    if isinstance(exc, urllib.error.URLError):
        if not isinstance(exc.reason, BaseException):
            return False
        exc = exc.reason
    if isinstance(exc, (socket.gaierror, ConnectionRefusedError)):
        return False
    if isinstance(exc, OSError) and exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
        return False
    return isinstance(exc, (TimeoutError, socket.timeout, ConnectionResetError, ConnectionAbortedError, BrokenPipeError, http.client.HTTPException))


def _probe_ranges(src: "_Source", waits=DL_PROBE_WAITS, sleep=time.sleep) -> bool:
    """The first range request of a parallel download, tried up to len(waits)+1 times when it fails by a hiccup: one failed probe used to make a
    50-100 GB download a single stream.  False: the server does not do ranges, or the probe failed (the caller then reads one stream)."""
    for attempt in range(len(waits) + 1):
        try:
            src.resolve()
            return True
        except _NoRange:
            return False
        except (OSError, http.client.HTTPException) as exc:
            if attempt >= len(waits) or not _probe_retryable(exc):
                return False
            sleep(waits[attempt])
    return False


def parallel_download(url: str, part: Path, total: int, label: str, conns: int, name: str) -> bool:
    """Fill `part` (total bytes) over `conns` ranged connections.  True when every byte is there; False when the server
    does not do ranges (the caller reads the file in one stream)."""
    src = _Source(url, total)
    if not _probe_ranges(src):
        return False                                    # the one-stream path has its own retries and messages
    part.parent.mkdir(parents=True, exist_ok=True)
    _claim_part(part, url, src.etag)                    # a .part from another address or version is dropped here
    done = _load_pieces(part, total)
    st = _Pieces(total, done, conns)
    if not part.exists():
        part.touch()
    if not part.with_name(part.name + ".chunks").is_file() and not _save_pieces(part, total, done):
        return False                                    # no piece list can be kept here: the pieces would not be told from holes
    last_print = last_save = 0.0
    stall = StallNote(time.time())

    def report(force=False):
        nonlocal last_print, last_save
        now = time.time()
        if now - last_print > 2 or force:
            last_print = now
            have = st.have()
            print(f"\r  {label}: {have / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)   ", end="", flush=True)
            progress("bytes", what=label, done=have, total=total)
            note = stall.check(have, total, now)
            if note:
                print()
                warn(note)
        if now - last_save > DL_SAVE_EVERY:
            last_save = now
            _save_pieces(part, total, st.snapshot())

    try:
        for rnd in range(DL_ROUNDS):
            todo = [i for i in range(st.n) if i not in st.done]
            if not todo:
                break
            st.abort_round.clear()
            st.errors.clear()
            threads = [threading.Thread(target=_piece_worker, args=(src, st, todo, part), daemon=True)
                       for _ in range(min(conns, len(todo)))]
            for t in threads:
                t.start()
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(0.25)
                report()
            if st.fatal is not None:
                break
            if st.errors:
                print()
                warn(f"download interrupted ({st.errors[0]}); retrying in 10 s ...")
                _save_pieces(part, total, st.snapshot())
                time.sleep(10)
    except BaseException:
        st.stop.set()                                   # Ctrl-C: let the connections stop, keep what is finished
        _save_pieces(part, total, st.snapshot())
        raise
    report(force=True)
    print()
    if isinstance(st.fatal, _Changed):
        part.unlink(missing_ok=True)
        part.with_name(part.name + ".chunks").unlink(missing_ok=True)
        part.with_name(part.name + ".src").unlink(missing_ok=True)
        fail(f"{name} changed on the server while it was downloading: the part that was there was deleted",
             "run it again (the download starts over with the file that is there now)")
    if isinstance(st.fatal, _DiskError):
        _save_pieces(part, total, st.snapshot())
        fail(f"cannot write {part.name}: {st.fatal}", "free some disk space (or pick another --models-dir) and run it again")
    if isinstance(st.fatal, _NoRange):
        _save_pieces(part, total, st.snapshot())
        return False                                    # the server stopped doing ranges: one stream from the unbroken start
    if len(st.done) < st.n:
        _save_pieces(part, total, st.snapshot())
        have = st.have()
        fail(f"could not finish downloading {name}: {have:,} of {total:,} bytes",
             "check your internet connection and run it again (the download resumes where it stopped)")
    try:
        with open(part, "r+b") as g:
            g.truncate(total)
            os.fsync(g.fileno())
    except OSError:
        pass
    part.with_name(part.name + ".chunks").unlink(missing_ok=True)
    return True


def _repair_piece(src: _Source, st: _Pieces, f, i: int, stats: dict):
    """Read piece `i` from the server in 1 MiB blocks and compare each with what is on the disk; a block that differs is
    written again.  A broken connection asks again from the block it reached (every block is final once compared)."""
    pos, end = i * DL_CHUNK, min((i + 1) * DL_CHUNK, st.total) - 1
    tries = 0
    while pos <= end:
        if st.stop.is_set():
            return
        url, wait, ra = None, None, 0.0
        before = pos
        try:
            url = src.get()
            req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": f"bytes={pos}-{end}"})
            with _urlopen(req, timeout=60) as r:
                _check_ranged(r, pos, end, st.total, src.etag)
                while pos <= end:
                    if st.stop.is_set():
                        return
                    b = r.read(min(1 << 20, end + 1 - pos))
                    if not b:
                        raise IOError("the connection closed early")
                    try:
                        if _read_exact(f, pos, len(b)) != b:
                            _write_all(f, pos, b)
                            with st.lock:
                                stats["bytes"] += len(b)
                                stats["pieces"].add(i)
                    except OSError as e:
                        raise _DiskError(str(e)) from e
                    pos += len(b)
                    st.add(i, len(b))
            return
        except (_NoRange, _DiskError, _Changed):
            raise
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 410) and url is not None:
                try:
                    src.resolve(stale=url)
                    wait = 0
                except (_NoRange, _Changed):
                    raise
                except (OSError, http.client.HTTPException):
                    pass
            elif e.code in (429, 503):
                try:
                    ra = min(float(e.headers.get("Retry-After") or 0), 60)
                except (TypeError, ValueError):
                    pass
            err = e
        except (OSError, http.client.HTTPException) as e:
            err = e
        tries = 1 if pos > before else tries + 1
        if tries >= DL_CHUNK_TRIES:
            raise _PieceFailed(str(err))
        st.stop.wait(max(DL_BACKOFF * 2 ** (tries - 1), ra) if wait is None else wait)


def repair_download(url: str, path: Path, total: int, label: str, conns: int):
    """A finished file whose SHA-256 is wrong is not thrown away: read it again from the server piece by piece, compare
    each block with the disk and write only the blocks that differ.  Returns (damaged pieces, pieces), or None when the
    server cannot do it (no ranges, or the file there is another one); the caller checks the SHA-256 again."""
    if not total or path.stat().st_size != total:
        return None
    src = _Source(url, total)
    try:
        src.resolve()
    except (_NoRange, _Changed, OSError, http.client.HTTPException):
        return None
    st = _Pieces(total, set(), conns)
    stats = {"bytes": 0, "pieces": set()}
    todo = list(range(st.n))
    errors = []

    def worker():
        try:
            with open(path, "r+b", buffering=0) as f:
                while not st.stop.is_set():
                    with st.lock:
                        if not todo:
                            return
                        i = todo.pop(0)
                    _repair_piece(src, st, f, i, stats)
                    st.finish(i)
        except (_PieceFailed, _NoRange, _DiskError, _Changed, OSError) as e:
            errors.append(e)
            st.stop.set()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(conns, st.n))]
    for t in threads:
        t.start()
    last = 0.0
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(0.25)
            if time.time() - last > 2:
                last = time.time()
                have = st.have()
                print(f"\r  {label}: {have / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)   ", end="", flush=True)
                progress("bytes", what=label, done=have, total=total)
    except BaseException:
        st.stop.set()
        raise
    print()
    if errors:
        warn(f"could not compare {path.name} with the server again ({errors[0]})")
        return None
    try:
        with open(path, "r+b") as g:
            os.fsync(g.fileno())
    except OSError:
        pass
    return len(stats["pieces"]), st.n


def download_single(url: str, part: Path, total: int, label: str):
    """One stream with a Range resume from the size of `part` (the way every download worked before parallel pieces).
    A resumed answer is used only when it is a 206 that starts at the byte asked for; anything else starts the file over."""
    _single_ready(part)
    for attempt in range(30):
        have = part.stat().st_size if part.exists() else 0
        if total and have >= total:                    # stopped after the last byte, before the rename: nothing to
            break                                      # ask for (a range past the end is a 416, retried 30 times)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": f"bytes={have}-"})
            with _urlopen(req, timeout=60) as r:
                if have:
                    m = _CONTENT_RANGE.match(r.headers.get("Content-Range") or "")
                    if r.status != 206 or not m or int(m.group(1)) != have or (total and int(m.group(3)) != total):
                        if r.status != 200:              # another range: its bytes are not the file's; ask again from the start
                            part.unlink(missing_ok=True)
                            raise OSError(f"the server answered another range than bytes {have}- (HTTP {r.status})")
                        have = 0                         # the server ignored the range and sent the whole file: start over
                elif r.status not in (200, 206):
                    raise OSError(f"HTTP {r.status}")
                with open(part, "ab" if have else "wb") as f:
                    last = 0.0
                    while True:
                        b = r.read(8 << 20)
                        if not b:
                            break
                        if total and have + len(b) > total:
                            raise OSError("the server sent more bytes than the file has")
                        f.write(b)
                        have += len(b)
                        if time.time() - last > 2:
                            last = time.time()
                            size = f"{have / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)" if total                                 else f"{have / 1e6:7.1f} MB"
                            print(f"\r  {label}: {size}   ", end="", flush=True)
                            progress("bytes", what=label, done=have, total=total)
                    f.flush()
                    os.fsync(f.fileno())
            print()
            if not total or have >= total:
                break
        except (OSError, http.client.HTTPException) as e:
            print()
            if part.exists() and total and part.stat().st_size > total:
                part.unlink(missing_ok=True)             # more than the file has can only be wrong bytes
            warn(f"download interrupted ({e}); retrying in 10 s ...")
            time.sleep(10)


def range_total(url: str) -> int:
    """The file's length from a one-byte ranged GET (Content-Range: bytes 0-0/N), for a server whose HEAD gives none
    (ModelScope's: #1915); 0 when it does not say.  With the length known the file comes over several connections."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "strata-setup", "Range": "bytes=0-0"})
        with _urlopen(req, timeout=60) as r:
            m = re.match(r"\s*bytes 0-0/(\d+)\s*$", r.headers.get("Content-Range") or "")
            return int(m.group(1)) if r.status == 206 and m else 0
    except (OSError, http.client.HTTPException):
        return 0


FROM_MAIN = "from-main"      # a finish mark's note: the repository's current file, the pinned revision no longer has it


def download(url, dst: Path, what=None, pin=None):
    """Resumable HTTP(S) download with a progress line; `file://` and plain paths are copied (tests, mirrors).
    A finished file gets a <name>.done mark, so a later run skips it without asking the server.  `pin`: the file's
    (bytes, SHA-256), checked here, a wrong file repaired piece by piece from the server (repair_download)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and done(dst):
        ok(f"{what or dst.name} already downloaded")
        return
    if dst.exists() and dst.name not in REPLACE_PREVIOUS and dst.stat().st_size in [p[0] for p in PREVIOUS_FILES.get(dst.name, ())]:
        p = previous_by_hash(dst)                      # (an earlier version, no mark yet: kept, not downloaded over)
        if p is not None:
            ok(f"{what or dst.name}: {p[2]}, used as it is")
            return
    if not url.startswith(("http://", "https://")):
        src = Path(url[7:] if url.startswith("file://") else url)
        if not src.exists():
            fail(f"not found: {src}")
        shutil.copyfile(src, dst)
        mark(dst)
        ok(f"{what or dst.name} copied")
        return
    ms = ms_file(url) if model_source() == "modelscope" else None
    if ms is not None:
        if reachable(ms_url(*ms), timeout=30):
            url = ms_url(*ms)
        else:
            warn(f"{what or dst.name}: ModelScope does not answer; downloading it from {hf_endpoint()}")
            ms = None
    part = dst.with_name(dst.name + ".part")
    total = 0
    unpinned = False
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "strata-setup"})
            total = int(_urlopen(req, timeout=60).headers.get("Content-Length", 0))
            break
        except urllib.error.HTTPError as e:
            if e.code == 404 and hf_unpinned(url) != url:  # #214: the pinned revision is gone from the repository
                warn(f"{what or dst.name}: not at the pinned revision any more; downloading the repository's "
                     "current file")
                url = hf_unpinned(url)
                pin, unpinned = None, True
                continue
            if attempt == 4:
                fail(f"cannot reach {url.split('/')[2]} ({e})",
                     "check your internet connection and run it again" + source_hint(url))
            time.sleep(5)
        except OSError as e:
            if attempt == 4:
                fail(f"cannot reach {url.split('/')[2]} ({e})",
                     "check your internet connection and run it again" + source_hint(url))
            time.sleep(5)
    if not total:
        total = range_total(url)
    if pin and total and total != pin[0]:              # not the pinned file: stop before the download, not after
        fail(f"{what or dst.name} is {total:,} bytes on {url.split('/')[2]}, not the pinned {pin[0]:,}",
             "update Momoe (the file there has changed since this version pinned it)")
    label = what or dst.name
    conns = dl_connections()
    meta = ms_meta(*ms) if ms is not None else None
    fixed = pin if pin else (meta if meta is not None and meta[1] else None)
    again = (lambda: repair_download(url, dst, total, label, conns)) if total >= DL_MIN_PARALLEL and conns > 1 else None
    if dst.exists() and total and dst.stat().st_size == total:    # finished by an older setup (no mark yet), or stopped before the check
        if fixed:                                      # a file that has a fixed hash is checked, not just marked
            verify_sha256(dst, *fixed, repair=again)
        else:
            mark(dst)
        ok(f"{what or dst.name} already downloaded")
        return
    if not (total >= DL_MIN_PARALLEL and conns > 1 and parallel_download(url, part, total, label, conns, dst.name)):
        _claim_part(part, url)
        download_single(url, part, total, label)
    if total and part.stat().st_size != total:
        fail(f"could not finish downloading {dst.name}: {part.stat().st_size:,} bytes on disk, the server says {total:,}",
             "check your internet connection and run it again (the download resumes where it stopped)")
    try:
        os.replace(part, dst)
    except OSError as e:
        fail(f"cannot finish {dst.name}: {e}", "close any program that has the file open and run setup again")
    for side in (".chunks", ".src"):
        part.with_name(part.name + side).unlink(missing_ok=True)
    if pin:
        verify_sha256(dst, *pin, repair=again)         # the fixed hash: a wrong file is repaired, else deleted and setup stops
    elif meta is not None and meta[1]:
        verify_sha256(dst, meta[0], meta[1], repair=again)   # ModelScope's published hash; kept in the finish mark
    elif unpinned:                                     # (its own hash, said: the caller's pinned check takes it, #214)
        mark(dst, f"sha256 {_hash_file(dst, dst.stat().st_size)} {FROM_MAIN}")
    else:
        if ms is not None:
            warn(f"{what or dst.name}: ModelScope publishes no SHA-256 for it: the file is not verified")
        mark(dst)
    ok(f"{what or dst.name} downloaded")


def whole_shard(s: Path) -> bool:
    """A shard as long as its own tensor directory says (check_shards' test, without stopping setup)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    try:
        g = GGUFFile(s)
        return s.stat().st_size >= g.data_start + max((t.offset + (t.expected_bytes() or 0) for t in g.tensors),
                                                     default=0)
    except (OSError, ValueError, struct.error):
        return False


SHARD_NAME = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def gguf_dir_shards(folder: Path, fam: dict, model: str) -> list[Path]:
    """--gguf-dir's shards (#305): every -0000i-of-0000N file of the model, N read from the first shard's name as the
    engine and tools/iq_pack.py do.  The published name first; else the one first shard in the folder whose name has
    the size in it (an upload split or named differently: -00001-of-00003, Unsloth's ...-00001-of-00004.gguf).  A
    missing shard is check_shards' error later, as before."""
    first = folder / model_file(fam, model, 1)
    if not first.exists():
        found = sorted(p for p in folder.glob("*-00001-of-*.gguf") if SHARD_NAME.search(p.name))
        mine = [p for p in found if model.lower() in p.name.lower()]
        pick = mine if mine else found
        if len(pick) == 1:
            first = pick[0]
    m = SHARD_NAME.search(first.name)
    total = int(m.group(2)) if m else 1
    if not m or total < 1:
        return [first]
    stem = first.name[:m.start()]
    return [first.with_name("%s-%05d-of-%05d.gguf" % (stem, i, total)) for i in range(1, total + 1)]


# #444: the quantization in a GGUF's name (Unsloth's UD-IQ3_XXS, a K-quant's Q2_K_XL, a GSQ-RCO IQ3_S, ...)
GGUF_QUANT = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?(?:I?Q\d+(?:_[A-Za-z0-9]+)*|BF16|F16|F32))"
                        r"(?=-\d{5}-of-\d{5}\.gguf$|\.gguf$)", re.I)
SUPPORTED_GGUFS = ("Momoe runs ISTA-DASLab's GSQ-RCO files (Qwen3.8-Flash-Next Q2_0, IQ2_XS, IQ3_XXS, IQ3_S; Swift "
                   "1.5's; the Coder's IQ1_M) and Unsloth's UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 "
                   "only (and Unsloth's Qwen3.6-35B-A3B-MTP UD-IQ4_XS and UD-IQ3_S; Ornith-1.5-35B-A3B's IQ4_XS and "
                   "IQ3_XXS by bartowski; the other Qwen3.6-35B-A3B and KAT-Coder files of docs/QWEN35MOE_GGUFS.md, by "
                   "their published names): other GGUFs (Unsloth's UD-IQ3_XXS or UD-Q2_K_XL, other K-quant files) "
                   "cannot be used")


def gguf_unsupported(name: str) -> str | None:
    """#444: the quantization a GGUF's name says, when it is one Strata cannot run (not a setup size); else None.  A
    MORE_SIZES file counts under its published name only (Flash-Next's UD-IQ3_XXS is still not one)."""
    if any(name in FAMILIES[f]["sha256"] for d in MODELS.values() if d.get("more") for f in d["families"]):
        return None
    m = GGUF_QUANT.search(name)
    sizes = {size_of(k).upper() for k, d in MODELS.items() if not d.get("more")}
    return m.group(1) if m and m.group(1).upper() not in sizes and not name.lower().startswith("mmproj") else None


def gguf_choice(name: str) -> tuple | None:
    """#444: (--family, --model) whose published first shard this file is, or None (the Coder's IQ1_M is named like
    the original's sizes: the size tells them apart)."""
    for f, d in FAMILIES.items():
        if d.get("ready"):                             # ready-made packs (NVFP4): no GGUF shards to match
            continue
        for m in MODELS:
            if f in MODELS[m].get("families", ("qwen", "swift")) and name == model_file(d, m, 1):
                return f, size_of(m)
    return None


def gguf_dir_problem(folder: Path, first: Path, fam: dict, model: str) -> tuple | None:
    """#444: (message, hint) when --gguf-dir has no file setup can use for this choice: the chosen shard is a GGUF
    Strata cannot run (Unsloth's UD-IQ3_XXS taken for IQ3_XXS by its name), or it is missing and the folder holds
    other GGUFs - then the hint names the --family/--model of the usable ones.  None otherwise (a missing shard in a
    folder without GGUFs stays check_shards' "missing")."""
    bad = gguf_unsupported(first.name) if first.exists() else None
    if bad:
        return f"{first.name} is {bad}, a GGUF Momoe cannot run", SUPPORTED_GGUFS
    if first.exists():
        return None
    firsts = sorted(p.name for p in folder.glob("*.gguf")
                    if not p.name.lower().startswith("mmproj") and (not SHARD_NAME.search(p.name)
                                                                     or SHARD_NAME.search(p.name).group(1) == "00001"))
    usable = list(dict.fromkeys(c for c in map(gguf_choice, firsts) if c))
    unusable = [n for n in firsts if gguf_unsupported(n)]
    if not usable and not unusable:
        return None
    hint = SUPPORTED_GGUFS
    if unusable:
        hint += ".\n       Not usable here: " + ", ".join(unusable)
    if usable:
        hint += ".\n       Usable here: " + ", ".join(f"--family {f} --model {m}" for f, m in usable)
    return f"{folder} has no {fam['title']} {model} file", hint


def _hash_file(s: Path, size: int) -> str:
    h = hashlib.sha256()
    seen, last = 0, 0.0
    with open(s, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
            seen += len(b)
            if time.time() - last > 2 and size >= (1 << 30):    # a figure for the app and the Terminal: hashing 60 GB takes minutes
                last = time.time()
                print(f"\r  checking {s.name}: {seen / 1e9:6.2f} / {size / 1e9:.2f} GB ({100 * seen // size}%)   ", end="", flush=True)
                progress("bytes", what=f"checking {s.name}", done=seen, total=size)
    if seen >= (1 << 30):
        print()
    return h.hexdigest()


def verify_sha256(s: Path, size: int, sha: str, own: bool = False, repair=None, also: tuple = ()) -> None:
    """A shard's size and SHA-256 against the pinned values (the Unsloth file); the result is kept in its finish mark,
    so the ~5 minutes of hashing 111 GB happen once.  A wrong file is deleted, so the next run downloads it again.
    `repair` (a downloaded file's own re-reader, see repair_download): the wrong file is first compared with the server
    piece by piece and only the damaged pieces are written again, then it is checked a second time.
    `also`: other SHA-256 values that are the same file for our purposes (the Engram ISTA-DASLab converted in place on 2026-10-27,
    DSV41_SHA_ALSO)."""
    m = mark_file(s)
    if m.exists() and any(f"sha256 {x}" in m.read_text(encoding="utf-8", errors="replace") for x in (sha, *also)):
        return
    if m.exists() and FROM_MAIN in m.read_text(encoding="utf-8", errors="replace"):
        warn(f"{s.name}: the repository's current file (the pinned revision no longer has it), used as it is; "
             "a newer Momoe pins it again")
        return
    prev = PREVIOUS_FILES.get(s.name, ())
    if previous_version(s) and (own or s.name not in REPLACE_PREVIOUS):
        return                                         # (a file of an earlier pin, checked before: used as it is)
    have = s.stat().st_size if s.exists() else -1
    older = [p for p in prev if p[0] == have and have != size]
    if older:                                          # an earlier pin's file (another size): it is checked as that
        say(f"  checking {s.name} (SHA-256, {have / 1e9:.1f} GB) ...")
        digest = _hash_file(s, have)
        p = next((p for p in older if p[1] == digest), None)
        if p and (own or s.name not in REPLACE_PREVIOUS):
            say(f"  {s.name} is {p[2]}: it is used as it is (the current one is {size:,} bytes)")
            mark(s, f"sha256 {digest}")
            return
        if p:
            s.unlink(missing_ok=True)
            m.unlink(missing_ok=True)
            fail(f"{s.name} is {p[2]}, replaced by a newer one: deleted", "run setup again to download the current one")
    have = s.stat().st_size if s.exists() else -1
    if sha is None and own and have == size:           # --gguf: a file of the person's own, with no published SHA-256
        return
    if have != size:
        if own:                                        # --gguf-dir: the person's own file is never deleted by setup
            fail(f"{s.name} is {have:,} bytes; the published file is {size:,}",
                 "it may be cut short or another version; your file was left as it is. Copy the whole published file into the folder")
        fail(f"{s.name} is {have:,} bytes, not {size:,}", "delete it and run setup again (the download restarts)")
    say(f"  checking {s.name} (SHA-256, {size / 1e9:.1f} GB) ...")
    digest = _hash_file(s, size)
    p = next((p for p in prev if p[1] == digest and p[0] == size), None)   # (an earlier version of the same size: kept,
    if digest != sha and p and (own or s.name not in REPLACE_PREVIOUS):   # not "repaired" into the new one)
        say(f"  {s.name} is {p[2]}: it is used as it is")
        mark(s, f"sha256 {digest}")
        return
    if digest != sha and repair is not None and not own:
        say(f"  Some parts of {s.name} were damaged; downloading only those parts again.")
        res = repair()
        if res is not None:
            say(f"  {res[0]} of {res[1]} parts were different and have been written again; checking the whole file again ...")
            digest = _hash_file(s, size)
        else:
            say("  The damaged parts could not be found this way.")
    if digest != sha and digest in also:
        say(f"  {s.name} is the converted version ISTA-DASLab published on 2026-10-27 (the same tables in one tensor); it is used as it is")
        mark(s, f"sha256 {digest}")
        return
    p = next((p for p in prev if p[1] == digest and p[0] == size), None)   # (an earlier pin's file of the same size)
    if digest != sha and p and (own or s.name not in REPLACE_PREVIOUS):
        say(f"  {s.name} is {p[2]}: it is used as it is")
        mark(s, f"sha256 {digest}")
        return
    if digest != sha:
        if own:
            fail(f"{s.name} does not match the published file (SHA-256 {digest}, expected {sha})",
                 "it may be damaged or another version; your file was left as it is. Copy the whole published file into the folder")
        s.unlink(missing_ok=True)
        m.unlink(missing_ok=True)
        fail(f"{s.name} has the wrong SHA-256 ({digest}, expected {sha}): deleted",
             "run setup again to download it again")
    mark(s, f"sha256 {sha}")


def ready_files(model: str) -> list:
    """A ready-made pack's files (NVFP4_REPOS): (role, repo, revision, path, bytes, sha256) each."""
    repo = MODELS[model]["repo"]
    t = NVFP4_REPOS[repo]
    return [(role, repo, t["revision"], path, size, sha) for path, (role, size, sha) in t["files"].items()]


def ready_where(models_dir: Path, f) -> Path:
    """Where one of them goes: <models>/<owner>--<repo>/<its path in the repository> (the repository's layout, so the
    pack folder is whole as the engine reads it)."""
    return Path(models_dir) / f[1].replace("/", "--") / f[3]


def ready_paths(model: str, models_dir: Path) -> dict:
    """What the engine is given: the pack folder and the dense, PLE and embedding GGUFs."""
    out = {}
    for f in ready_files(model):
        p = ready_where(models_dir, f)
        if f[0] == "pack" and p.name == "index.txt":
            out["pack"] = p.parent
        elif f[0] in ("dense", "ple", "embd"):
            out[f[0]] = p
    return out


def ready_verified(p: Path, sha: str) -> bool:
    """Downloaded whole and checked: its finish mark holds the pinned SHA-256 (verify_sha256)."""
    m = mark_file(p)
    try:
        return p.is_file() and f"sha256 {sha}" in m.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def ready_fetch(model: str, models_dir: Path) -> None:
    """Every file of a ready-made pack: already here and checked; the same file (by SHA-256) checked for another
    ready-made pack, linked instead of downloaded (the PLE table and the embedding); or downloaded from its pinned
    revision and checked against its size and SHA-256 (a wrong file is deleted and setup stops)."""
    others = [(ready_where(models_dir, g), g[5]) for m in MODELS if MODELS[m].get("repo") for g in ready_files(m)]
    for f in ready_files(model):
        dst, size, sha = ready_where(models_dir, f), f[4], f[5]
        if ready_verified(dst, sha):
            ok(f"{f[3]} already downloaded")
            continue
        src = next((p for p, s in others if s == sha and p != dst and ready_verified(p, s)), None)
        if src is not None and not dst.exists():
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst)
                mark(dst, f"sha256 {sha}")
                ok(f"{f[3]}: the same file as {src} (linked, not downloaded again)")
                continue
            except OSError:
                pass                                   # another drive: downloaded
        download(f"{hf_endpoint()}/{f[1]}/resolve/{f[2]}/{f[3]}", dst, f"{f[1].split('/')[-1]}: {f[3]}",
                 pin=(size, sha))
        verify_sha256(dst, size, sha)


def resident_budget_gib(model, ram, kv_ram_gb=0.0) -> int:
    """UD-Q4_K_XL: the GiB of experts the engine keeps in RAM (--resident-budget-gib): the RAM (GiB, ram_gb()) less
    24 for the OS, the engine and the file cache the other experts are read through, less a KV cache streamed to
    RAM; at most all of them, at least 8.  64 GB: 40, the measured setting (docs/UNSLOTH_Q4.md)."""
    gib = round(ram) - UNSLOTH_RAM_LEFT_GB - math.ceil(kv_ram_gb)
    return max(8, min(gib, int(MODELS[model]["arena_gb"] / 1.073741824)))


# MODEL-UPDATE Phase 2: Unsloth's files keep every expert in RAM (a pinned arena, as ISTA's files do) where the experts
# and this much more fit the PC's RAM; the RAM budget (--resident-budget-gib: the hottest experts in RAM, the rest read
# from the GGUF in place) only below that.  The rule and the 16 GiB are sergqwer's fork (sergqwer/strata-nvfp4,
# 0.1.42-nvfp4.2, MIT): there, on 128 GB with an RTX 5090, UD-Q4_K_XL decoded at 169 tokens/s and read a 32K prompt in
# 4.9 s with every expert in RAM, against 118 tokens/s and 30 s in the budget mode.
UNSLOTH_RESIDENT_BESIDE_GB = 16


def unsloth_budget(model, ram, gpu=None, asked=None) -> bool:
    """Does setup write the RAM-budget mode (--resident-budget-gib) for this Unsloth file: asked for (--resident-budget-gib
    N), a unified-memory APU (#1715: there the budget and the GPU's cache are the same RAM, and the all-in-RAM mode was
    measured on discrete cards only), or its experts with UNSLOTH_RESIDENT_BESIDE_GB beside them do not fit this PC's RAM
    (GiB, ram_gb()).  Else every expert is kept in RAM, as for ISTA's files."""
    return asked is not None or bool((gpu or {}).get("uma")) or \
        ram < MODELS[model]["arena_gb"] / 1.073741824 + UNSLOTH_RESIDENT_BESIDE_GB


UNSLOTH_IMAGES_MIN_VRAM_GB = 15.5     # a 16 GB card: the GPU encoder's ~1.4 GB is under a tenth of it


def unsloth_images_default(model, family, ram, gpu=None) -> bool:
    """MODEL-UPDATE: is "images on" setup's default answer for this choice: Unsloth's files (the same base model and
    image encoder as ISTA's, run end to end on CUDA and on HIP), on an NVIDIA card of 16 GB or more (the GPU encoder
    keeps ~1.4 GB free) or, on AMD, wherever every expert stays in RAM (the CPU encoder takes no VRAM).  Smaller cards
    keep "no" as the default (asked, as for the other families)."""
    if family != "unsloth" or not MODELS.get(model, {}).get("budget") or MODELS[model].get("vision") is False:
        return False
    g = gpu or {}
    if str(g.get("arch", "")).startswith("gfx"):
        return not unsloth_budget(model, ram, g) and not WIN
    return g.get("vram_gb", 0.0) >= UNSLOTH_IMAGES_MIN_VRAM_GB


IMAGES_GPU_ENCODER_MIN_VRAM_GB = 23.5   # #2406: below this the images answer "yes" gets the CPU encoder (a card of 12-16 GB: the GPU
                                        # encoder's ~1.1-1.4 GB is ~850 expert slots lost, 3-5% of decode and prompt on P100 / A4000
                                        # 16 GB (Linux, IQ3_S / IQ3_XXS), and 35-60% on an RTX 4080 SUPER under Windows as reported)


def flash_vision_encoder(asked: str, gpu: dict) -> str:
    """#2406: which encoder a Flash-Next images answer gets on NVIDIA.  "yes" (the question's y, or --vision yes) means the
    GPU encoder on a card of 24 GB and more and the CPU encoder below that: a picture then takes a few seconds, the text
    keeps the ~1 GB of VRAM for experts.  --vision gpu is always kept (with a note on a small card); --vision cpu is kept."""
    vram = float((gpu or {}).get("vram_gb") or 0.0)
    small = 0 < vram < IMAGES_GPU_ENCODER_MIN_VRAM_GB
    if asked == "gpu" and small:
        warn(f"the GPU image encoder keeps ~1.4 GB of VRAM that a {vram:.0f} GB card would use for experts (measured 3-5% "
             "of decode on 16 GB cards, more on some Windows PCs, #2406): kept as you chose; --vision cpu reads pictures "
             "on the CPU instead (a few seconds each)")
    if asked == "yes":
        return "cpu" if small else "gpu"
    return asked


UMA_EXPERTS = 24576            # the Flash-Next model's experts (48 layers x 512): the most an expert cache can hold


def uma_expert_cache(model, ram, budget_gib, kv_ram_gb=0.0):
    """#1715: on a unified-memory APU (Strix Halo) the GPU's expert cache and the RAM budget of experts are both RAM.
    `--expert-cache auto` sizes the cache from the memory the OS can give back at start, which counts all the RAM the
    budget has not taken yet: a 128 GB box with a 55 GiB budget and the desktop open was killed by the OOM killer.  So
    there setup writes a number, not `auto`: the RAM less UNSLOTH_RAM_LEFT_GB less the budget (and a KV cache streamed
    to RAM), in slots (an expert is priced at 1.1x the average one: the Q8_0 downs are bigger).  None when no room is left
    (the config keeps `auto`).  A recommendation: the number is in the config's args, and --expert-cache N there sets it."""
    slot_gib = MODELS[model]["arena_gb"] * 1e9 / UMA_EXPERTS * 1.1 / 2**30
    room = ram - UNSLOTH_RAM_LEFT_GB - budget_gib - math.ceil(kv_ram_gb)
    slots = min(UMA_EXPERTS, int(room / slot_gib))
    return slots if slots >= 256 else None


def budget_choice(model, ram, asked) -> float:
    """S4: UD-Q4_K_XL's RAM budget: --resident-budget-gib N as given, else the recommendation (resident_budget_gib).
    More than the recommendation is kept, with what it risks (the owner's rule: setup recommends, it never forces)."""
    rec = resident_budget_gib(model, ram)
    if asked is None:
        return rec
    if asked > rec:
        warn(f"a {asked:g} GiB RAM budget is more than setup recommends for this PC ({rec} GiB: the RAM less "
             f"{UNSLOTH_RAM_LEFT_GB} GB for the OS, the engine and the file cache that reads the other experts). Kept "
             "as you chose: the engine clamps it to the RAM it finds free at start (less 4 GB), and the file cache "
             "gets less room - it may be slower, or run the PC out of RAM under load")
    return int(asked) if asked == int(asked) else asked


def check_shards(shards):
    """Every shard present and whole, or setup stops naming the file and the numbers.  Whole means as long as
    its own tensor directory says (the header is read, the data is not): a truncated copy (--gguf-dir, a .part
    renamed by hand, a download finished by an older setup) otherwise passes as a model file and the engine
    fails much later, at the first tensor that runs past the end."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    for s in shards:
        if not s.exists():
            fail(f"missing {s}")
        try:
            g = GGUFFile(s)
        except (ValueError, struct.error) as e:
            fail(f"{s.name} is not a whole GGUF shard ({e})", "delete it and run setup again")
        need = g.data_start + max((t.offset + (t.expected_bytes() or 0) for t in g.tensors), default=0)
        have = s.stat().st_size
        if not g.tensors:
            # #2346: a metadata-only shard (Unsloth's UD-Q5_K_XL 00001, 10,946,618 bytes) ends at its header: the
            # alignment padding before an empty data section is not in the file, so data_start can be past its end
            need = min(need, have)
        if have < need:
            fail(f"{s.name} is short: {have:,} of {need:,} bytes ({need - have:,} missing)",
                 "delete it and run setup again (or copy the whole file into --gguf-dir)")
        if len(g.tensors) == 1 and have - need >= 64:       # (a few bytes may be the last tensor's alignment padding)
            # #657: a shard that holds one tensor (the PLE table) is exactly as long as that tensor; extra bytes are a
            # damaged or wrong file that the engine would refuse at start ("PLE table size mismatch")
            fail(f"{s.name} is longer than its tensor: {have:,} bytes, {need:,} expected ({have - need:,} extra)",
                 f"delete {s.name} and its .done mark and run setup again")


def get_llama_cpp(commit: str = LLAMA_CPP_COMMIT, folder: str = "llama.cpp"):
    """llama.cpp at the pinned commit (ggml for the build, gguf-py for the tools, mtmd for images), as a zip: no git.
    (commit, folder: another llama.cpp beside it - the ggml engine's image encoder, VISION_LLAMA_COMMIT)"""
    llama = ROOT / "third_party" / folder
    mark_ = llama / ".commit"                          # (the commit unpacked there: a new pin unpacks its own)
    held = mark_.read_text(encoding="utf-8").strip() if mark_.is_file() else LLAMA_FOLDER_COMMITS.get(folder, commit)
    if (llama / "ggml" / "CMakeLists.txt").exists() and (llama / "gguf-py").is_dir() and held == commit:
        return llama
    z = ROOT / "third_party" / f"llama.cpp-{commit[:7]}.zip"
    download(LLAMA_CPP_ZIP if commit == LLAMA_CPP_COMMIT else f"https://github.com/ggml-org/llama.cpp/archive/{commit}.zip",
             z, "llama.cpp source")
    tmp = ROOT / "third_party" / "_unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(z) as f:
            # llama.cpp's own web UI (tools/ui) is not used, and its deep paths passed Windows' 260-character limit in a
            # folder like Downloads\Strata-main\Strata-main (#206)
            f.extractall(tmp, [m for m in f.namelist() if "/tools/ui/" not in m])
    except zipfile.BadZipFile:
        # #1797: do not let the .done mark make every later run reuse a damaged source archive.
        try:
            drop_archive(z)
        except OSError as e:
            warn(f"cannot remove damaged {z.name} ({e}): delete it and its .done mark before running setup again")
        raise
    top = next(tmp.iterdir())
    shutil.rmtree(llama, ignore_errors=True)
    # PR #63: on Windows a rename can fail with PermissionError while an antivirus scanner still holds a file of the
    # fresh unpack; shutil.move falls back to copy-and-delete, and a few retries let the scanner finish.  The target
    # is `llama` itself - moving into its parent would keep the zip's `llama.cpp-<sha>` folder name.
    for attempt in range(5):
        try:
            shutil.move(str(top), str(llama))
            break
        except PermissionError:
            if attempt == 4:
                raise
            shutil.rmtree(llama, ignore_errors=True)   # a partial copy from the failed attempt
            time.sleep(2)
    shutil.rmtree(tmp, ignore_errors=True)
    z.unlink(missing_ok=True)
    z.with_name(z.name + ".done").unlink(missing_ok=True)
    (llama / ".commit").write_text(commit + "\n", encoding="utf-8")
    return llama


def req_name(line: str) -> str:
    """The distribution name of a requirement line ("numpy==2.5.3; python_version >= '3.12'" -> "numpy")."""
    return re.split(r"[\s<>=!~;\[]", line.strip(), maxsplit=1)[0].lower().replace("_", "-")


def requirement_lines(path: Path | None = None) -> list[str]:
    """requirements.txt's requirements, comments and blank lines left out."""
    lines = []
    for raw in (path or REQUIREMENTS).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


def _installed(name: str) -> bool:
    try:
        import importlib.metadata as md
        md.distribution(name)
        return True
    except Exception:
        return False


def pip_install(packages, what):
    """pip install into .venv, skipped when the same list was installed before.  An install from before the pinned
    requirements (#214) recorded bare names: those packages are kept as they are (nothing is reinstalled), and the
    pinned dependencies it already has count as installed."""
    stamp = Path(sys.prefix) / ".strata-pip.json"
    have = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else []
    bare = {p.lower() for p in have if req_name(p) == p.lower()}
    need = [p for p in packages if p not in have and req_name(p) not in bare
            and not (bare and "==" in p and _installed(req_name(p)))]
    if not need:
        ok(f"{what} already installed")
        return
    say(f"  Installing {what} ...")
    run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *need])
    stamp.write_text(json.dumps(sorted(set(have) | set(need)), indent=0))
    ok(f"{what} installed")


def cuda_lib_dirs(toolkit=13):
    """Where pip put NVIDIA's CUDA libraries (nvidia/cu13/bin/x86_64 on Windows, nvidia/cu13/lib on Linux).
    toolkit 12: the CUDA 12 wheels' cuBLAS and runtime, in two folders (nvidia/cublas/bin, nvidia/cuda_runtime/bin)."""
    if int(toolkit) == 12:
        patterns = ("cublas64_12.dll", "cudart64_12.dll") if WIN else ("libcublas.so.12*", "libcudart.so.12*")
    else:
        patterns = ("cublas64_13.dll",) if WIN else ("libcublas.so.13*",)
    dirs = []
    for sp in {Path(p) for p in sys.path if p.endswith("site-packages")}:
        for pattern in patterns:
            for hit in (sp / "nvidia").rglob(pattern) if (sp / "nvidia").is_dir() else []:
                if hit.parent not in dirs:
                    dirs.append(hit.parent)
    return [str(d) for d in dirs]


def release_info() -> dict:
    """The Linux release's RELEASE.json (release/build-in-oven.sh writes it): {} in a git checkout."""
    try:
        return json.loads((ROOT / RELEASE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def system_cuda13_dirs(libs=CUDA_RUNTIME_LIBS, below=None):
    """This PC's own CUDA 13 runtime (cudart, cuBLAS): [] when the system's loader finds it (ldconfig), a CUDA 13
    toolkit's library folder, or None when there is neither.  libs / below: CUDA 12's (the CUDA 12 release)."""
    if WIN:                                            # Momoe: a toolkit's bin\ or bin\x64\, else a folder on PATH
        nvcc, _ = find_nvcc(below=below) if below else find_nvcc()
        cand = [Path(nvcc).resolve().parent / sub for sub in ("", "x64")] if nvcc else []
        cand += [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        hits = [d for d in cand if all((d / n).exists() for n in libs)]
        return [str(hits[0])] if hits else None
    cache = out(["ldconfig", "-p"]) or out(["/sbin/ldconfig", "-p"])
    if all(re.search(rf"^\s*{re.escape(n)}\s", cache, re.M) for n in libs):
        return []
    nvcc, _ = find_nvcc(below=below) if below else find_nvcc()
    if nvcc:
        root = Path(nvcc).resolve().parent.parent
        for d in (root / "lib64", *sorted(root.glob("targets/*/lib"))):
            if all((d / n).exists() for n in libs):
                return [str(d)]
    return None


def release_cuda_major():
    """The CUDA version of an unpacked release (RELEASE_FILE's "cuda": 12 or 13), None in a git checkout."""
    try:
        return int(str(json.loads((ROOT / RELEASE_FILE).read_text(encoding="utf-8")).get("cuda", "13")).split(".")[0])
    except (OSError, ValueError):
        return None


_RELEASE_DIRS = None


def release_cuda_dirs(yes=False) -> list:
    """The library folders the release's engines load the CUDA 13 runtime from (RELEASE_FILE): this PC's own, else
    NVIDIA's pip packages, else setup stops and says what to install.  Written into the release engines' BUILD.json
    files, as a compiled engine's toolkit folders are; found once a run."""
    global _RELEASE_DIRS
    if _RELEASE_DIRS is not None:
        return _RELEASE_DIRS
    if RELEASE_BUILD:                                  # Momoe: in the oven (--build-release) a release-stamped engine
        return []                                      # left by an earlier build is kept: no runtime to look for there
    cu = 12 if release_cuda_major() == 12 else 13     # Momoe: the CUDA 12 release loads CUDA 12's runtime
    min_driver, libs, wheels = (MIN_DRIVER_12, CUDA12_RUNTIME_LIBS, CUDA12_WHEELS) if cu == 12 else \
        (MIN_DRIVER, CUDA_RUNTIME_LIBS, CUDA_WHEELS)
    old = [g for g in gpus() if 0 < driver_major(g) < min_driver]
    if old:
        fail(f"the NVIDIA driver {old[0]['driver']} is older than the CUDA {cu} engines need ({min_driver} or newer)",
             "install a newer driver (https://www.nvidia.com/drivers), then run setup again")
    dirs = system_cuda13_dirs(libs, below=(13, 0)) if cu == 12 else system_cuda13_dirs()
    if dirs is not None:
        ok(f"CUDA {cu} runtime: " + (dirs[0] if dirs else "installed on this PC"))
    else:
        say(f"  The engines load NVIDIA's CUDA {cu} runtime (cuBLAS, cudart), which this PC does not have: NVIDIA's pip "
            "packages go into .venv")
        try:
            pip_install(wheels, "NVIDIA CUDA libraries (cuBLAS, CUDA runtime; ~0.4 GB)")
        except (Exception, SystemExit) as e:
            warn(f"could not install them{'' if isinstance(e, SystemExit) else f' ({e})'}")
        if cu == 12:                                   # (CUDA 12's wheels: cuBLAS and the runtime in two folders)
            dirs = cuda_lib_dirs(12)
            dirs = dirs if all(any((Path(d) / n).exists() for d in dirs) for n in libs) else []
        else:
            dirs = [d for d in cuda_lib_dirs(cu) if all((Path(d) / n).exists() for n in libs)]
        if not dirs:
            fail(f"the CUDA {cu} runtime ({libs[0]}, {libs[1]}) is not on this PC, and NVIDIA's pip packages "
                 "could not be installed",
                 f"install one of them, then run setup again: NVIDIA's cuda-libraries-{cu}-{'8' if cu == 12 else '0'} "
                 f"package (Ubuntu / Debian: https://developer.nvidia.com/cuda-downloads; the CUDA {cu} toolkit has it "
                 f"too), or {sys.executable} -m pip install " + " ".join(wheels))
        ok(f"CUDA {cu} runtime: NVIDIA's pip packages ({dirs[0]})")
    for stamp in (engine_dir(cu) / "BUILD.json", ROOT / "engine-dsv41" / "BUILD.json", ROOT / "build-cuda" / "BUILD.json",
                  engine_dir(13) / Q4_STAMP):
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("release") and meta.get("cuda_dirs") != dirs:
            stamp.write_text(json.dumps({**meta, "cuda_dirs": dirs}, indent=1), encoding="utf-8")
    _RELEASE_DIRS = dirs
    return dirs


def release_ggml_ok(archs=None) -> bool:
    """The release's ggml engine (RELEASE_FILE: momoe-cuda in build-cuda/, momoe-metal in build-metal/ on a Mac) is of
    this source and (momoe-cuda) has code for these cards: nothing to compile, and no CUDA toolkit or Xcode needed."""
    mac = sys.platform == "darwin"
    bdir = ROOT / ("build-metal" if mac else "build-cuda")
    try:
        meta = json.loads((bdir / "BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(meta.get("release")) and (bdir / ("momoe-metal" if mac else GGML_CUDA_EXE)).exists() and \
        meta.get("src") == source_hash(GGML_ENGINE_SOURCES) and \
        (mac or {int(x) for x in archs or ()} <= set(release_arch_numbers(meta.get("archs") or "")))


# ------------------------------------------------------------------------------------------------ AMD
# The RX 7900 XT / XTX (gfx1100) and the RX 9070 series / Radeon AI PRO R9700 (gfx1201) on Linux, through the HIP
# backend (docs/AMD_HIP.md); the RX 7800 XT / 7700 XT (gfx1101, #254) and the RX 9060 XT (gfx1200, #256) were run by
# their owners; the RX 6800 / 6900 series (gfx1030, #311) and the RX 6700 XT (gfx1031, #524) run but are unvalidated.  There is no ready-made AMD engine: ROCm comes from AMD's TheRock Python wheels into .venv (no sudo;
# a system ROCm 7 in /opt/rocm is used when it has hipcc and hipBLAS) and the engine is compiled here for the cards.
# No images yet.
ROCM_INDEXES = {"gfx1100": "https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/",   # TheRock's wheels per GPU family
                "gfx1101": "https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/",
                "gfx1102": "https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/",
                "gfx1200": "https://rocm.nightlies.amd.com/v2/gfx120X-all/",
                "gfx1201": "https://rocm.nightlies.amd.com/v2/gfx120X-all/",
                "gfx1030": "https://rocm.nightlies.amd.com/v2/gfx103X-all/",
                "gfx1031": "https://rocm.nightlies.amd.com/v2/gfx103X-all/",
                "gfx1151": "https://rocm.nightlies.amd.com/v2/gfx1151/",       # Strix Halo (docs/STRIX_HALO.md)
                "gfx1150": "https://rocm.nightlies.amd.com/v2/gfx1150/",       # Strix Point: only with STRATA_EXPERIMENTAL_GFX1150=1
                "gfx1103": "https://rocm.nightlies.amd.com/v2/gfx110X-all/"}   # Radeon 780M: only with STRATA_EXPERIMENTAL_GFX1103=1
# The TheRock nightly indexes are pruned and move on, and each GPU family's index holds its own range (#1103: gfx103X-all
# starts at 7.13.0a20260422 and has no 7.10; #1267: the 7.10 wheel segfaults on a Strix Halo with kernel 7.2.8), so one
# version for every card cannot work.  The wheel is chosen per index (the family): a preferred version, tried first; when
# the index no longer offers it, the newest one of the same 7.x line, else of the same major, with a warning (rocm_pick).
# STRATA_ROCM_VERSION still forces one exact version (no lookup).
ROCM_VERSION_DEFAULT = "7.10.0a20251120"                 # what Strata's HIP build was tested with (gfx120X, gfx110X)
ROCM_FAMILY_PINS = {"gfx103X-all": "7.13.0a20260515",    # #1103: 7.13.0a20260515 runs; the 7.14 nightlies time out
                    "gfx110X-all": "7.10.0a20251121",    # the experimental gfx1103: this index has no ...20251120
                    "gfx1151": "7.14.0a20260608"}        # #1267: 7.14.0a20260529 to 20260608 run on kernel 7.2.8; the 7.10 wheel segfaults
ROCM_VERSION_OVERRIDE = os.environ.get("STRATA_ROCM_VERSION") or None
ROCM_VERSION = ROCM_VERSION_OVERRIDE or ROCM_VERSION_DEFAULT   # kept for callers that read one version
ROCM_SYSTEM_MIN = (7, 0)       # an older system ROCm is passed over for the wheels (gfx1201 needs ROCm 6.4 or newer)
# STRATA_EXPERIMENTAL_GFX1103=1 (opt-in, unsupported): the Radeon 780M / 760M / 740M iGPU (Ryzen 7040 / 8040, gfx1103) is taken
# as a unified-memory AMD card like Strix Halo, with the native dot4 and gfx11 WMMA kernels, the gfx1103 exact speed switches
# and a hipBLASLt table when one matches (measured on one machine: Ryzen 7 8745HS).  Unset: unchanged.
GFX1103_OPT_IN = os.environ.get("STRATA_EXPERIMENTAL_GFX1103") == "1"
# STRATA_EXPERIMENTAL_GFX1150=1 (opt-in, unvalidated): the Radeon 890M / 880M iGPU (Ryzen AI 300, Strix Point, gfx1150)
# is taken as a unified-memory AMD card like Strix Halo.  The engine builds and runs for gfx1150 from 0.1.40.2 (#1217;
# tools/hip/gfx1150-hipblaslt-100401.txt is calibrated on it), but no release ships a ready-made Windows engine for it:
# build one with `STRATA_HIP_ARCHS=gfx1150 tools\hip\build_windows.bat` and start setup with `--prebuilt dist\`.
# Unset: unchanged.
GFX1150_OPT_IN = os.environ.get("STRATA_EXPERIMENTAL_GFX1150") == "1"
AMD_ARCHS = ("gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1030", "gfx1031", "gfx1151") \
            + (("gfx1103",) if GFX1103_OPT_IN else ()) + (("gfx1150",) if GFX1150_OPT_IN else ())
# The exact (bit-identical) speed switches the engine turns on by default on gfx1151 (src/core/arch_defaults.cpp), less
# STRATA_HCD_EXACT: that one copies the gfx1151 hipBLASLt table's solutions 1176 / 1177, and the gfx1103 table
# (tools/hip/gfx1103-hipblaslt-100401.txt) picks others, so it would only report that it cannot run.  A gfx1103 install
# takes them from here (setup writes them into the config's "env"), the same way the table is written: one 780M measured
# the same greedy answers with all 17 on and with all 17 off, +13% to +15% prompt and decode +3.2% (the decode half
# alone).  The engine keeps gfx1103 out of its own arch defaults (src/core/arch_defaults_test.cpp asserts it stays
# empty), so this keeps the default path byte-identical.
GFX1103_SWITCHES = {
    # prompt
    "STRATA_GDN_HEAD": "1", "STRATA_GDN_PP": "2", "STRATA_GDN_CONVL2": "1", "STRATA_GDN_NOY": "1",
    "STRATA_CVEC_FUSE": "1", "STRATA_PF_PAD": "1",
    # decode
    "STRATA_Q8_PACKED": "1", "STRATA_Q6_PACKED": "1", "STRATA_MMVF_ROWS": "1", "STRATA_ATTN_LANECELL": "1",
    "STRATA_EXPERT_V2": "1", "STRATA_TSUM": "1", "STRATA_LFUSE": "1", "STRATA_GDN_SPLIT": "1",
    "STRATA_QFUSE": "1", "STRATA_PLE_BATCH": "1", "STRATA_SH_STREAM": "1",
}
# The same set for a gfx1150 install (Radeon 890M / 880M): less STRATA_HCD_EXACT as well, because a gfx1150 table picks other
# solutions than the gfx1151 one.  The Radeon 890M report (docs/AMD_HIP.md; bench/results/2026-10-07-community-gfx1150) measured the
# same greedy answers with all 17 on and with all 17 off, decode +2% and prompts +3-6%.  The engine's arch defaults are not used
# for gfx1150 (src/core/arch_defaults_test.cpp asserts gfx1150 stays empty), so this keeps the default path byte-identical.
GFX1150_SWITCHES = dict(GFX1103_SWITCHES)
AMD_NAMES = {"gfx1100": "AMD Radeon RX 7900 series (gfx1100)",   # when sysfs has no product name
             "gfx1101": "AMD Radeon RX 7800 XT / 7700 XT (gfx1101)",
             "gfx1102": "AMD Radeon RX 7600 / 7600 XT (gfx1102)",
             "gfx1200": "AMD Radeon RX 9060 series (gfx1200)",
             "gfx1201": "AMD Radeon RX 9070 series / AI PRO R9700 (gfx1201)",
             "gfx1030": "AMD Radeon RX 6800 / 6900 series (gfx1030)",
             "gfx1031": "AMD Radeon RX 6700 XT series (gfx1031)",
             "gfx1151": "AMD Radeon 8060S / 8050S / 8040S (Ryzen AI Max, Strix Halo, gfx1151)",
             # integrated Radeons of other Ryzen families: named so they are not taken for Strix Halo (not supported)
             "gfx1150": "AMD Radeon 890M / 880M (Ryzen AI 300, Strix Point, gfx1150)",
             "gfx1152": "AMD Radeon 860M / 840M (Ryzen AI 300, Krackan Point, gfx1152)",
             "gfx1103": "AMD Radeon 780M / 760M / 740M (Ryzen 7040 / 8040, Phoenix / Hawk Point, gfx1103)"}
AMD_CARDS = ("the RX 7900 XT / XTX (gfx1100), RX 7800 XT / 7700 XT (gfx1101), RX 9060 XT (gfx1200) and "
             "RX 9070 / 9070 XT / Radeon AI PRO R9700 (gfx1201), and the RX 6800 / 6900 series (gfx1030) and RX 6700 XT "
             "(gfx1031, #524), and the RX 7600 / 7600 XT (gfx1102, one run reported, #942), all unvalidated, and the Ryzen AI Max \"Strix Halo\" APU (Radeon 8060S / 8050S / 8040S, "
             "gfx1151: experimental, docs/STRIX_HALO.md)")


def rocm_index(arch):
    return os.environ.get("STRATA_ROCM_INDEX") or ROCM_INDEXES[arch]


def rocm_family(index):
    """The family name of a TheRock index url (.../v2/gfx103X-all/ -> gfx103X-all)."""
    return index.rstrip("/").rsplit("/", 1)[-1]


def rocm_vkey(version):
    """Sort key of a TheRock version: 7.13.0a20260515 -> (7, 13, 0, 20260515); None when it is not one."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[a-z]+(\d+))?", version)
    return tuple(int(g or 0) for g in m.groups()) if m else None


def rocm_index_versions(html):
    """The versions of the `rocm` package that a TheRock index page (<index>/rocm/) lists, oldest first."""
    return sorted({m for m in re.findall(r"rocm-(\d+\.\d+\.\d+(?:[a-z]+\d+)?)\.(?:tar\.gz|whl)", html or "")
                   if rocm_vkey(m)}, key=rocm_vkey)


def rocm_pick(available, preferred):
    """(version, note) for an index that lists `available`: `preferred` when it is there, else the newest of the same
    7.x line, else the newest of the same major (the note says so); `preferred` unchanged when the list is empty (the
    index could not be read: pip then reports its own error) or nothing of that major exists (the note says so)."""
    if not available or preferred in available:
        return preferred, None
    want = rocm_vkey(preferred)
    for same, what in ((lambda k: k[:2] == want[:2], "line"), (lambda k: k[0] == want[0], "major")):
        hits = [v for v in available if same(rocm_vkey(v))]
        if hits:
            got = max(hits, key=rocm_vkey)
            return got, (f"ROCm {preferred} is not on this index any more: using {got}, the newest of the same {what} "
                         f"(set STRATA_ROCM_VERSION to choose another)")
    return preferred, (f"ROCm {preferred} is not on this index and nothing of its major version is: "
                       f"{available[0]} to {available[-1]} are (set STRATA_ROCM_VERSION to one of them)")


def rocm_wanted(index, listing=None):
    """(ROCm wheel version, warning or None) for a TheRock index (see ROCM_FAMILY_PINS).  `listing` is the index
    page's html (None: fetched from <index>/rocm/; a failed fetch keeps the preferred version)."""
    if ROCM_VERSION_OVERRIDE:
        version, note = ROCM_VERSION_OVERRIDE, None
    else:
        preferred = ROCM_FAMILY_PINS.get(rocm_family(index), ROCM_VERSION_DEFAULT)
        if listing is None:
            try:
                req = urllib.request.Request(index.rstrip("/") + "/rocm/", headers={"User-Agent": "strata-setup"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    listing = r.read().decode("utf-8", "replace")
            except (OSError, ValueError):
                listing = ""
        version, note = rocm_pick(rocm_index_versions(listing), preferred)
    if rocm_family(index) == "gfx1151" and (rocm_vkey(version) or (9, 0))[:2] < (7, 11):
        note = ((note + "; ") if note else "") + (
            "the ROCm 7.10 wheels segfault in the HSA runtime on a Strix Halo with a new kernel (7.2.8, #1267): "
            "the 7.14 line (docs/STRIX_HALO.md) is the one that works")
    return version, note


# Strix Halo (Ryzen AI Max 380 / 385 / 390 / 395 + PRO: Radeon 8040S / 8050S / 8060S, RDNA 3.5, gfx1151) and the other
# integrated Radeons it must never be taken for.  pci.ids lists ONE device id for the whole Strix Halo family
# ("1586  Strix Halo [Radeon Graphics / Radeon 8050S Graphics / Radeon 8060S Graphics]"; the 8040S shares it: the
# three differ by their CU count, 40 / 32 / 16, not by id).  Aurora's real answers (tools/test_setup_strix_halo.py):
# KFD gfx_target_version 110501, vendor_id 4098, device_id 5510 (0x1586), simd_count 80.
STRIX_HALO_ARCH = "gfx1151"
STRIX_HALO_PCI_IDS = frozenset({0x1586})
AMD_IGPU_PCI = {0x1586: "gfx1151",                                    # Strix Halo
                0x150E: "gfx1150",                                    # Strix Point: Radeon 880M / 890M
                0x1114: "gfx1152", 0x1902: "gfx1152",                 # Krackan Point (Krackan2): Radeon 840M / 860M
                0x15BF: "gfx1103", 0x15C8: "gfx1103", 0x164F: "gfx1103",   # Phoenix: Radeon 740M / 760M / 780M
                0x1900: "gfx1103", 0x1901: "gfx1103"}                 # Hawk Point
STRIX_HALO_BY_SIMDS = {80: "8060S", 64: "8050S", 32: "8040S"}   # KFD simd_count (2 per CU): 40 / 32 / 16 CUs
UMA_OS_LEFT_GB = 6             # the share of the unified memory kept for the OS: what the engine's device_free_bytes() leaves


def gfx_arch_is(arch, name) -> bool:
    """include/strata/kernels/gfx_arch.hpp's gfx_arch_is: `arch` (gcnArchName, "gfx1151" or "gfx1151:sramecc-:xnack-")
    is exactly `name`, never a prefix: gfx1150 and gfx1152 are not gfx1151 (and gfx1151 is not gfx115)."""
    arch = str(arch or "")
    return arch == name or arch.startswith(name + ":")


def is_strix_halo(g) -> bool:
    return isinstance(g, dict) and gfx_arch_is(g.get("arch"), STRIX_HALO_ARCH)


def is_uma_apu(g) -> bool:
    """A unified-memory AMD APU whose "VRAM" is a BIOS carve-out plus shared system memory: Strix Halo (gfx1151), and
    the opt-in gfx1150 (Strix Point) / gfx1103 (Phoenix / Hawk Point) iGPUs.  Everything else is a discrete card."""
    arch = g.get("arch") if isinstance(g, dict) else None
    return (is_strix_halo(g)
            or (GFX1150_OPT_IN and gfx_arch_is(arch, "gfx1150"))
            or (GFX1103_OPT_IN and gfx_arch_is(arch, "gfx1103")))


def amd_apply_uma(g: dict, gtt_gb: float = 0.0, ram: float | None = None) -> dict:
    """Strix Halo is an APU with unified memory.  Its "dedicated VRAM" is a BIOS carve-out (512 MB to 96 GB; 2 GB on the
    maintainers' box) and the GPU also reaches shared system memory (Linux: the GTT pool, `mem_info_gtt_total`, half the
    RAM unless the kernel was told otherwise; Windows: "shared GPU memory", half the RAM).  The shared part IS the RAM
    the model's experts live in, so it is not extra room beside the RAM.  g gets: uma, dedicated_gb (the carve-out: the
    only part that adds to the RAM, which the low-RAM mode counts) and vram_gb = the memory the GPU can use in all
    (the carve-out plus the shared pool less what the OS keeps), which sizes the context and the parallel slots."""
    if g.get("uma") or not is_uma_apu(g):
        return g
    ram = ram_gb() if ram is None else ram
    carve = max(0.0, float(g.get("vram_gb") or 0.0))
    shared = gtt_gb if gtt_gb > 0 else ram / 2
    shared = max(0.0, min(shared, ram - UMA_OS_LEFT_GB))
    g.update({"uma": True, "dedicated_gb": carve, "shared_gb": shared, "vram_gb": carve + shared})
    return g


def low_ram_vram(g) -> float:
    """The GPU memory the low-RAM mode may count as room beside the RAM: a discrete card's VRAM; an APU's BIOS
    carve-out only (its shared memory is the RAM itself)."""
    return g.get("dedicated_gb", 0.0) if g.get("uma") else g["vram_gb"]


def amd_mem_text(g) -> str:
    """How setup says a card's memory: "24 GB VRAM", or for an APU its unified memory."""
    if g.get("uma"):
        return (f"unified memory: {g['dedicated_gb']:.1f} GB BIOS carve-out + {g['shared_gb']:.0f} GB shared with the "
                f"RAM, {g['vram_gb']:.0f} GB usable by the GPU")
    return f"{g['vram_gb']:.0f} GB VRAM"


STRIX_HALO_FAMILY, STRIX_HALO_MODEL = "unsloth", "UD-IQ4_XS"    # the model docs/STRIX_HALO.md measures
STRIX_HALO_MIN_GB = 80         # UD-IQ4_XS keeps all of its experts in memory from ~80 GB (its menu line says so)


RECOMMENDED_SIZES = {"qwen": ("IQ3_S",), "swift": ("IQ3_S",), "unsloth": ("UD-Q4_K_XL", "UD-IQ4_XS")}   # owner's pick, 0.1.44


def recommended_size(family: str, names: list, ram: float) -> str:
    """The size the menu pre-selects (and --yes takes): the family's recommended size when this PC's RAM fits it
    (UD-Q4_K_XL before UD-IQ4_XS), else the largest size that fits, else the first.  Recommend, never force: every
    other size stays a choice."""
    for m in RECOMMENDED_SIZES.get(family, ()):
        if m in names and ram >= MODELS[m]["ram_gb"]:
            return m
    fitting = [m for m in names if ram >= MODELS[m]["ram_gb"]]
    fitting = [m for m in fitting if "Q8" not in size_of(m).upper()] or fitting   # (never a Q8 by default)
    if fitting:
        return max(fitting, key=lambda m: MODELS[m]["download_gb"])
    return "UD-IQ4_XS" if family == "unsloth" and "UD-IQ4_XS" in names else names[0]


def size_tag(family: str, m: str, installed: str | None = None) -> str:
    rec, have = m in RECOMMENDED_SIZES.get(family, ()), m == installed
    return " (recommended, installed)" if rec and have else " (recommended)" if rec else " (installed)" if have else ""


def installed_size(family: str, names: list, have: list) -> str | None:
    """0.1.44.1: the size of this family that is already installed (the most recently used config first), or None.  Setup
    run again (SETUP.bat, --setup) pre-selects it: the 0.1.44 recommendation (IQ3_S, about 15% slower than IQ3_XXS and
    7 GB more RAM) is for a first install, and Enter must not move an installed model to another size."""
    for c in have:
        try:
            ch = choices_from_config(c)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
        if ch.get("family") == family and ch.get("model") in names:
            return ch["model"]
    return None


def unsloth_default_env(family: str, model: str, hip: bool, in_budget: bool) -> dict:
    """0.1.44 (owner, review-quants.md section 5): the run-config "env" setup writes for Unsloth's files.
    STRATA_MMQ_KQ=1 (the K-quant MMQ prompt kernels) for UD-Q5_K_XL and UD-Q6_K_XL, where its prompt-path KL is equal
    or better than the FP16 path's; UD-Q4_K_XL keeps it opt-in.  STRATA_HC_Q8=1 on CUDA for the UD-* files (the
    GGUF's own Q8_0 hyper-connection projections, closer to the file and faster; the GSQ-RCO packs are untouched).
    STRATA_ROUTE_TAIL_SKIP=0 where every expert is in RAM (the skip costs KL there); the RAM-budget mode keeps it."""
    env = {}
    if family != "unsloth":
        return env
    if model in ("UD-Q5_K_XL", "UD-Q6_K_XL"):
        env["STRATA_MMQ_KQ"] = "1"
    if not hip and model.startswith("UD-"):
        env["STRATA_HC_Q8"] = "1"
    if not in_budget:
        env["STRATA_ROUTE_TAIL_SKIP"] = "0"
    return env



TAIL_SKIP_LINES = (
    "  Route tail skip: while a reply is written, an expert the model weighs least (rank 7 or lower of its 10) that is",
    "  not on the GPU is skipped instead of read from RAM. Writing is faster where experts are missed (measured on an",
    "  RTX 4070 Ti, Flash-Next IQ3_XXS: 72 vs 54-58 tok/s); answers change slightly (on 2-3-bit packs KL 0.003-0.006,",
    "  far below what the quantization changes; more on 4-bit files: Unsloth UD-Q4_K_XL 0.056 -> 0.086 against Q8_0).",
)


def saved_tail_skip(cfg_path: Path) -> str | None:
    """The route tail skip an earlier config of this model chose: "on" ("STRATA_ROUTE_TAIL_SKIP" not 0), "off" (0), or
    None (not set: the default).  A setup run again offers it as the answer."""
    try:
        v = (json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("env") or {}).get("STRATA_ROUTE_TAIL_SKIP")
    except (OSError, ValueError, AttributeError):
        return None
    if v is None:
        return None
    return "off" if str(v).strip() in ("", "0") else "on"


def tail_skip_env(choice: str, env: dict) -> dict:
    """The config's "env" for the route tail skip chosen at setup ("on" / "off"): off writes STRATA_ROUTE_TAIL_SKIP=0;
    on writes nothing (the engine's default, so the config is as before) unless something setup wrote turns it off
    (Unsloth's files with every expert in RAM), then 7."""
    env = dict(env or {})
    if choice == "off":
        env["STRATA_ROUTE_TAIL_SKIP"] = "0"
    elif str(env.get("STRATA_ROUTE_TAIL_SKIP", "7")).strip() in ("", "0"):
        env["STRATA_ROUTE_TAIL_SKIP"] = "7"
    return env

def menu_families(hip: bool) -> list:
    """The families the model menu lists, in menu order.  The NVFP4 packs run on NVIDIA cards only (the AMD and Intel
    engines have no NVFP4 kernels), so on those the menu does not offer them; `--family nvfp4` still says why not."""
    # Momoe: the ready-made NVFP4 packs are not offered (momoe's install flow builds a pack from a GGUF; ~80 GB of RAM)
    return [f for f in FAMILIES if not FAMILIES[f].get("ready")]


def nvfp4_card_note(gpu) -> str:
    """What the NVFP4 menu line says about this NVIDIA card: RTX 50 (Blackwell, sm_120) has FP4 tensor cores; on older
    RTX cards the experts run at 8-bit precision, which measured slower than UD-IQ4_XS (docs/NVFP4.md)."""
    try:
        arch = int((gpu or {}).get("arch") or 0)
    except (TypeError, ValueError):
        arch = 0
    if arch >= 120:
        return "native FP4 on this card"
    return "runs, but UD-IQ4_XS is faster on this card"


def nvfp4_cpu_note(avx2: bool, avx512: bool) -> str:
    """What the NVFP4 menu line and the install step say about this CPU (#2347).  Its experts that stay on the CPU run
    on AVX-512 rows when the CPU has them, else on AVX2 rows (bit-equal to ggml's AVX2 dot).  Measured (docs/NVFP4.md):
    per core the AVX2 rows are ~10% slower, and on a whole pool that reads DRAM the two are the same speed up to two
    tokens a window (Ryzen 7 255: 58.9 vs 58.7 GB/s) and ~12% apart at four.  A note only: nothing is refused."""
    if avx512 or not avx2:
        return ""                                      # no AVX2 at all: the older-CPU build's own warning says it
    return ("this CPU has no AVX-512, so NVFP4's CPU rows run on AVX2: about as fast when memory-bound, up to ~12% "
            "slower on 4-token windows")


def family_menu_note(family: str, hip: bool, gpu, avx2: bool = True, avx512: bool = True) -> str:
    """The card-, CPU- and RAM-dependent tail of a family's line in the model menu."""
    if family == "nvfp4":
        d = MODELS["NVFP4"]
        cpu = nvfp4_cpu_note(avx2, avx512)
        return (f"   [{nvfp4_card_note(gpu)}; {d['download_gb']:.0f} GB download, ~{d['ram_gb']} GB of RAM keeps every "
                "expert in RAM" + (f"; {cpu}" if cpu else "") + "]")
    if family == "unsloth" and hip:
        return "   [UD-IQ4_XS is the 4-bit choice on AMD and Intel cards; NVFP4 runs on NVIDIA only]"
    return ""


def strix_halo_recommends(gpu, ram) -> bool:
    """Is UD-IQ4_XS the recommended model here: a Strix Halo whose unified memory (the OS's RAM plus the BIOS carve-out)
    holds it - the model docs/STRIX_HALO.md measures.  A recommendation only: the menus still list every size."""
    return is_strix_halo(gpu) and bool(gpu.get("uma")) and ram + gpu.get("dedicated_gb", 0.0) >= STRIX_HALO_MIN_GB


def amd_device_access_problem(dev="/dev", access=os.access, listing=glob.glob) -> str | None:
    """Linux AMD: /dev/kfd and the render nodes must be readable and writable by this user (the render / video groups).
    None when they are, else a sentence for the user.  A missing /dev/kfd is not this problem (no driver / no ROCm)."""
    kfd = os.path.join(dev, "kfd")
    if not os.path.exists(kfd):
        return None
    bad = [kfd] if not access(kfd, os.R_OK | os.W_OK) else []
    bad += [n for n in sorted(listing(os.path.join(dev, "dri", "renderD*"))) if not access(n, os.R_OK | os.W_OK)]
    if not bad:
        return None
    return (f"this user cannot open {', '.join(bad)}: ROCm will find no GPU and the engine will fail with 'no ROCm-capable "
            "device' although nothing else holds the GPU. Add your user to the render and video groups: "
            "sudo usermod -aG render,video $USER, then log out and in again")


def gfx1103_notes(gpu, ram) -> list[str]:
    """What setup tells the owner of a Radeon 780M / 760M / 740M (Phoenix / Hawk Point, gfx1103, unified memory): never
    the Strix Halo text, which is about another chip (gfx1151).  Opt-in only (STRATA_EXPERIMENTAL_GFX1103=1)."""
    notes = [f"  Radeon 780M / 760M class (gfx1103, Ryzen 7040 / 8040): the CPU and the GPU share one memory pool ({ram:.0f} GB "
             f"seen by the OS + a {gpu.get('dedicated_gb', 0.0):.1f} GB BIOS carve-out), so the model's experts live in "
             "that pool and the expert cache is sized from the memory the OS can give back."]
    notes.append("  " + ("The engine is compiled here for gfx1103 with the native dot4 and WMMA kernels and the 780M's exact "
                         "speed switches" if not WIN else "Momoe has no AMD engine on Windows")
                 + " (experimental opt-in, STRATA_EXPERIMENTAL_GFX1103=1; measured on one machine, not validated on a real "
                 "card): see docs/AMD_HIP.md and docs/RADEON_780M.md. This is not a Strix Halo.")
    if not WIN and gpu.get("shared_gb", 0) < 0.75 * ram - 1:
        notes.append(f"!the GPU can reach {gpu.get('shared_gb', 0):.0f} GB of shared memory (the GTT pool; the kernel's "
                     "default is about half of the RAM). The kernel option ttm.pages_limit raises it; setup changes no "
                     "host setting - a bigger model needs the room, a smaller one runs as it is")
    return notes


def gfx1150_notes(gpu, ram) -> list[str]:
    """What setup tells the owner of a Radeon 890M / 880M (Ryzen AI 300, Strix Point, gfx1150, unified memory): never
    the Strix Halo text, which is about another chip (gfx1151).  Opt-in only (STRATA_EXPERIMENTAL_GFX1150=1)."""
    notes = [f"  Radeon 890M / 880M class (gfx1150, Strix Point): the CPU and the GPU share one memory pool ({ram:.0f} GB "
             f"seen by the OS + a {gpu.get('dedicated_gb', 0.0):.1f} GB BIOS carve-out), so the model's experts live in "
             "that pool and the expert cache is sized from the memory the OS can give back."]
    notes.append("  " + ("The engine is compiled here for gfx1150" if not WIN else
                         "Windows has no ready-made engine for gfx1150: build one with STRATA_HIP_ARCHS=gfx1150 "
                         "tools\\hip\\build_windows.bat and start setup with --prebuilt dist\\")
                 + " (experimental opt-in, STRATA_EXPERIMENTAL_GFX1150=1, unvalidated: docs/AMD_HIP.md).")
    if not WIN and gpu.get("shared_gb", 0) < 0.75 * ram - 1:
        notes.append(f"!the GPU can reach {gpu.get('shared_gb', 0):.0f} GB of shared memory (the GTT pool; the kernel's "
                     "default is about half of the RAM). The kernel option ttm.pages_limit raises it; setup changes no "
                     "host setting - a bigger model needs the room, a smaller one runs as it is")
    return notes


def igpu_notes(gpu, ram) -> list[str]:
    """The unified-memory notes for exactly this chip: Strix Halo (gfx1151) or the gfx1150 / gfx1103 opt-in, nothing else."""
    if is_strix_halo(gpu):
        return strix_halo_notes(gpu, ram)
    if GFX1150_OPT_IN and gfx_arch_is(gpu.get("arch"), "gfx1150"):
        return gfx1150_notes(gpu, ram)
    if gfx_arch_is(gpu.get("arch"), "gfx1103"):
        return gfx1103_notes(gpu, ram)
    return []


def strix_halo_notes(gpu, ram) -> list[str]:
    """What setup tells a Strix Halo owner (a leading "!" = a warning): the unified memory, the build, the guide, and the
    memory settings that give the GPU room.  Nothing is changed or refused: recommend, never force."""
    notes = [f"  Strix Halo (gfx1151, Ryzen AI Max): the CPU and the GPU share one memory pool ({ram:.0f} GB seen by the "
             f"OS + a {gpu.get('dedicated_gb', 0.0):.1f} GB BIOS carve-out), so the model's experts live in that pool "
             "and the expert cache is sized from the memory the OS can give back, not from the carve-out."]
    notes.append("  " + ("The engine is compiled here for gfx1151" if not WIN else "Momoe has no AMD engine on Windows")
                 + " (experimental, measured on one machine): see docs/STRIX_HALO.md.")
    if not WIN and gpu.get("shared_gb", 0) < 0.75 * ram - 1:
        notes.append(f"!the GPU can reach {gpu.get('shared_gb', 0):.0f} GB of shared memory (the GTT pool; the kernel's "
                     f"default is about half of the RAM). docs/STRIX_HALO.md boots with ttm.pages_limit and "
                     "ttm.page_pool_size to give it most of the RAM; setup changes no host setting - a bigger model "
                     "needs the room, a smaller one runs as it is")
    if gpu.get("dedicated_gb", 0.0) > 16:
        notes.append(f"!the BIOS carve-out is {gpu['dedicated_gb']:.0f} GB: that memory is taken from the OS, while the GPU "
                     "reaches the shared memory anyway. A small carve-out (the BIOS's default or 512 MB - 2 GB) leaves "
                     "the RAM to the model")
    if strix_halo_recommends(gpu, ram):
        notes.append(f"  Recommended model: {STRIX_HALO_MODEL} (the one docs/STRIX_HALO.md measures); the menus list the "
                     "others.")
    return notes


def amd_rank(g):
    """The order setup picks a card in, best first: a discrete card before an APU (its own GDDR is faster than the
    shared LPDDR5X), then the most memory.  A Strix Halo beside a Radeon RX / PRO card is therefore left to --gpu N."""
    return (bool(g.get("uma")), -round(g["vram_gb"]), g["index"])


def amd_pci_devices(sysfs="/sys") -> list[dict]:
    """The AMD (vendor 0x1002) display devices the kernel lists in /sys/class/drm/card*/device, as [{"pci_id",
    "vram_gb", "gtt_gb", "arch"}] with the arch AMD_IGPU_PCI knows ("" when it does not).  The KFD topology answers the
    same without ROCm; this one only names a card the topology does not list (a kernel without /dev/kfd)."""
    found = []
    base = Path(sysfs) / "class/drm"
    if not base.is_dir():
        return found
    for card in sorted(base.glob("card[0-9]*")):
        if not card.name[4:].isdigit():
            continue
        try:
            dev = card / "device"
            if int((dev / "vendor").read_text().strip(), 16) != 0x1002:
                continue
            did = int((dev / "device").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        row = {"pci_id": did, "arch": AMD_IGPU_PCI.get(did, ""), "vram_gb": 0.0, "gtt_gb": 0.0}
        for key, f in (("vram_gb", "mem_info_vram_total"), ("gtt_gb", "mem_info_gtt_total")):
            try:
                row[key] = int((dev / f).read_text()) / 2 ** 30
            except (OSError, ValueError):
                pass
        found.append(row)
    return found


def amd_gpus(sysfs="/sys"):
    """AMD GPUs from the kernel's KFD topology (the amdgpu driver; no ROCm needed), numbered as HIP numbers them:
    the GPU nodes in order, the CPU nodes skipped.  Integrated GPUs are listed too (not supported).
    sysfs: the tree to read (tools/test_setup_amd.py passes a mocked one).  Windows: amd_gpus_win."""
    if WIN:
        return amd_gpus_win()
    base = Path(sysfs) / "class/kfd/kfd/topology/nodes"
    found = []
    if not base.is_dir():
        return found
    for node in sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        try:
            props = {}
            for line in (node / "properties").read_text().splitlines():
                k, _, v = line.partition(" ")
                props[k] = v.strip()
            ver = int(props.get("gfx_target_version") or 0)
            if ver == 0 or int(props.get("simd_count") or 0) == 0:
                continue
        except (OSError, ValueError):
            continue
        arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
        dev = Path(sysfs) / f"class/drm/renderD{props.get('drm_render_minor', '')}/device"
        try:
            vram = int((dev / "mem_info_vram_total").read_text()) / 2 ** 30
        except (OSError, ValueError):
            vram = 0.0
        try:
            name = (dev / "product_name").read_text().strip() or f"AMD Radeon ({arch})"
        except OSError:
            name = f"AMD Radeon ({arch})"
        if name == f"AMD Radeon ({arch})" and arch in AMD_NAMES:
            name = AMD_NAMES[arch]
            if gfx_arch_is(arch, STRIX_HALO_ARCH) and int(props.get("simd_count") or 0) in STRIX_HALO_BY_SIMDS:
                name = (f"AMD Radeon {STRIX_HALO_BY_SIMDS[int(props['simd_count'])]} "
                        "(Ryzen AI Max, Strix Halo, gfx1151)")   # the CU count tells the 8060S / 8050S / 8040S apart
        try:
            gtt = int((dev / "mem_info_gtt_total").read_text()) / 2 ** 30
        except (OSError, ValueError):
            gtt = 0.0
        g = {"index": len(found), "name": name, "vram_gb": vram, "arch": arch, "driver": "amdgpu", "vendor": "amd"}
        try:
            g["pci_id"] = int((dev / "device").read_text().strip(), 16)
        except (OSError, ValueError):
            pass
        found.append(amd_apply_uma(g, gtt))            # Strix Halo: unified memory (carve-out + shared)
    return found


def amd_problem(g):
    if g["arch"] not in AMD_ARCHS:
        return (f"not supported - Momoe's AMD backend runs on {AMD_CARDS} only, this is {g['arch']}"
                + (" (an integrated Radeon, not Strix Halo)" if g["arch"] in ("gfx1150", "gfx1152", "gfx1103") else ""))
    if g.get("cannot_run"):                            # Windows: the installed engine's own check (--list-devices)
        return g["cannot_run"]
    return None


def amd_gpus_win() -> list[dict]:
    """Windows: the AMD GPUs as the HIP runtime numbers them once the HIP engine is installed (hip_devices), else in
    the display-adapter order (amd_gpus_windows)."""
    hip = hip_devices()
    if not hip:
        return amd_gpus_windows()
    halo = [g for g in hip if is_uma_apu(g)]
    if halo:                                           # an APU: the HIP runtime's figure is not the BIOS carve-out
        reg = [r for r in amd_gpus_windows() if is_uma_apu(r)]
        for k, g in enumerate(halo):
            reported = g["vram_gb"]
            g["vram_gb"] = reg[k]["dedicated_gb"] if k < len(reg) else 0.0
            amd_apply_uma(g)
            g["vram_gb"] = max(g["vram_gb"], reported)
    return hip


def amd_parse_gpus(text, amd) -> list:
    """--gpus with AMD cards, numbered as HIP numbers them (setup's list): "1,0", or "all" (every supported card, the
    most VRAM first).  Every chosen card must be one Strata supports (AMD_ARCHS; they may be of different
    architectures: the engine is compiled for each).  Returns the cards, the main one first."""
    usable = [g for g in amd if amd_problem(g) is None]
    if str(text).strip().lower() == "all":
        sel = [g["index"] for g in sorted(usable, key=amd_rank)]
    else:
        try:
            sel = [int(x) for x in str(text).split(",") if x.strip()]
        except ValueError:
            fail(f"--gpus takes AMD GPU numbers as setup lists them, e.g. --gpus 1,0 (or --gpus all), not {text!r}")
    if len(sel) < 2 or len(set(sel)) != len(sel):
        fail("--gpus takes two or more different GPUs, e.g. --gpus 1,0 (one GPU: --gpu 1)",
             "this PC has " + (f"{len(usable)} AMD card{'s' if len(usable) != 1 else ''} Momoe can use"
                               + (": " + ", ".join(f"GPU {g['index']} ({g['name']})" for g in usable) if usable else "")))
    byid = {g["index"]: g for g in amd}
    for i in sel:
        g = byid.get(i)
        p = "not found on this PC" if g is None else amd_problem(g)
        if p is not None:
            fail(f"AMD GPU {i}{'' if g is None else ' (' + g['name'] + ')'} cannot be used: {p}",
                 ("use these together: --gpus " + ",".join(str(x["index"]) for x in usable)) if len(usable) >= 2 else
                 ("use one card: --gpu " + str(usable[0]["index"])) if usable else f"the AMD backend runs on {AMD_CARDS}")
    return [byid[i] for i in sel]


# ------------------------------------------------------------------------------------------------ AMD on Windows
# Windows has no KFD topology: the cards are found from the display adapters (Win32_VideoController: the ones present,
# with their PCI ids) and the display-class registry (each adapter's 64-bit VRAM size), before any AMD software is
# needed.  The engine is the ready-made HIP one (WIN_HIP_ASSET: strata.exe, strata-device.exe and the ROCm libraries it
# loads, built by tools/hip/build_windows.bat); it needs only the AMD driver.  Once it is installed, the cards are
# numbered as the HIP runtime numbers them (`strata-device --list-devices`): an integrated Radeon takes HIP's device 0
# and pushes the discrete card to 1, which the display-adapter order does not show (#325).
WIN_AMD_DRIVER = "https://www.amd.com/en/support/download/drivers.html"
# PCI device ids (VEN_1002) of the cards the AMD backend knows; the names below cover a card whose id is not listed
_WIN_AMD_DID = {0x744C: "gfx1100", 0x7448: "gfx1100", 0x745E: "gfx1100",            # RX 7900 XTX/XT/GRE, W7900, W7800
                0x747E: "gfx1101",                                                  # RX 7800 XT / 7700 XT
                0x7480: "gfx1102",                                                  # RX 7600 / 7600 XT
                0x7590: "gfx1200",                                                  # RX 9060 XT
                0x7550: "gfx1201", 0x7551: "gfx1201",                               # RX 9070 / 9070 XT, AI PRO R9700
                0x73BF: "gfx1030", 0x73AF: "gfx1030", 0x73A5: "gfx1030",            # RX 6800 / 6800 XT / 6900 XT / 6950 XT
                0x73DF: "gfx1031",                                                  # RX 6700 XT / 6750 XT / 6800M (#881)
                **AMD_IGPU_PCI}                                                     # Ryzen APUs: 0x1586 = Strix Halo (gfx1151)
_WIN_AMD_NAME = ((re.compile(r"\b80[456]0S\b", re.I), "gfx1151"),                   # Radeon 8060S / 8050S / 8040S
                 (re.compile(r"\b8[89]0M\b", re.I), "gfx1150"),                     # Radeon 890M / 880M
                 (re.compile(r"\b8[46]0M\b", re.I), "gfx1152"),                     # Radeon 860M / 840M
                 (re.compile(r"\b7[468]0M\b", re.I), "gfx1103"),                    # Radeon 780M / 760M / 740M
                 (re.compile(r"\b9070\b|R9700", re.I), "gfx1201"),
                 (re.compile(r"\b9060\b", re.I), "gfx1200"),
                 (re.compile(r"RX\s*7900|W7900|W7800", re.I), "gfx1100"),
                 (re.compile(r"RX\s*7800|RX\s*7700(?!\s*S)|W7700", re.I), "gfx1101"),
                 (re.compile(r"RX\s*7600|W7600|W7500", re.I), "gfx1102"),
                 (re.compile(r"RX\s*6800(?!\s*[MS])|RX\s*6900|RX\s*6950|W6800", re.I), "gfx1030"))
_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def _win_display_adapters() -> list[dict]:
    """The display adapters present ({"name", "pnp"}), from Win32_VideoController."""
    ps = ("Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.PNPDeviceID + '|' + "
          "$_.AdapterRAM }")
    text = out(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps])
    found = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 2 and parts[1]:
            ram = parts[2] if len(parts) > 2 else ""
            found.append({"name": parts[0].strip(), "pnp": parts[1].strip(),
                          "ram": int(ram) if ram.strip().isdigit() else 0})
    return found


def _win_display_registry() -> list[dict]:
    """Each display driver instance's description, matching PCI id and VRAM size (the 64-bit value; the WMI one stops
    at 4 GB), from the display-class registry key - readable without admin."""
    found = []
    try:
        import winreg
        cls = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS)
    except (ImportError, OSError):
        return found
    i = 0
    while True:
        try:
            sub = winreg.EnumKey(cls, i)
        except OSError:
            break
        i += 1
        if not sub.isdigit():
            continue
        try:
            key = winreg.OpenKey(cls, sub)
        except OSError:
            continue
        vals = {}
        for name in ("DriverDesc", "MatchingDeviceId", "HardwareInformation.qwMemorySize", "DriverVersion"):
            try:
                vals[name] = winreg.QueryValueEx(key, name)[0]
            except OSError:
                pass
        found.append(vals)
    return found


def _pci_device_id(text: str) -> int | None:
    m = re.search(r"VEN_1002&DEV_([0-9A-F]{4})", str(text or ""), re.I)
    return int(m.group(1), 16) if m else None


def win_amd_arch(device_id: int | None, name: str) -> str:
    """A Windows AMD adapter's architecture from its PCI device id, else its name; "" when it is none Strata knows
    (an integrated Radeon, an older card)."""
    if device_id in _WIN_AMD_DID:
        return _WIN_AMD_DID[device_id]
    return next((a for rx, a in _WIN_AMD_NAME if rx.search(name or "")), "")


def amd_gpus_windows(adapters=None, registry=None) -> list[dict]:
    """The AMD display adapters present, in display-adapter order (setup's numbering until the HIP engine is
    installed), with the arch Strata would run them as ("" = unknown: listed, not supported).  adapters / registry:
    tools/test_setup_amd.py passes mocked ones."""
    adapters = _win_display_adapters() if adapters is None else adapters
    registry = _win_display_registry() if registry is None else registry
    if not adapters:                                   # no WMI answer: the registry alone (it can list removed cards)
        adapters = [{"name": r.get("DriverDesc", ""), "pnp": r.get("MatchingDeviceId", ""), "ram": 0} for r in registry]
    used = set()
    found = []
    for ad in adapters:
        did = _pci_device_id(ad.get("pnp"))
        if did is None:
            continue                                   # not an AMD (VEN_1002) PCI device
        vram, driver = 0.0, ""
        for k, r in enumerate(registry):               # the same card's driver instance: its 64-bit VRAM size
            if k in used or _pci_device_id(r.get("MatchingDeviceId")) != did:
                continue
            if r.get("DriverDesc") and ad.get("name") and r["DriverDesc"].strip() != ad["name"].strip():
                continue
            used.add(k)
            mem = r.get("HardwareInformation.qwMemorySize")
            if isinstance(mem, bytes):
                mem = int.from_bytes(mem[:8], "little")
            vram = int(mem) / 2 ** 30 if isinstance(mem, int) and mem > 0 else 0.0
            driver = str(r.get("DriverVersion") or "")
            break
        if vram == 0.0 and ad.get("ram", 0) > 0:
            vram = ad["ram"] / 2 ** 30                 # WMI's 32-bit figure (at most 4 GB)
        arch = win_amd_arch(did, ad.get("name", ""))
        name = ad.get("name") or AMD_NAMES.get(arch, f"AMD Radeon (device {did:04X})")
        g = {"index": len(found), "name": name, "vram_gb": vram, "arch": arch or f"unknown (PCI {did:04X})",
             "driver": driver or "amd", "vendor": "amd", "pci_id": did}
        found.append(amd_apply_uma(g))                 # Strix Halo: the registry's figure is the BIOS carve-out only
    return found


def engine_env(eng: Path) -> dict:
    """The environment for running an installed engine's own programs (`strata --families`, `strata-device
    --list-devices`): the ready-made Windows HIP engine keeps hipblas.dll / libhipblaslt.dll in its rocm/bin, which the
    loader finds through PATH only (#2372: a launch without it shows a "not found" dialog per DLL and prints nothing)."""
    env = dict(os.environ)
    dirs = [str(d) for d in hip_lib_dirs(eng)]
    if dirs:
        env["PATH"] = os.pathsep.join(dirs + [env.get("PATH", "")])
    if not WIN:                                        # the CUDA runtime's folders (the release's: NVIDIA's pip packages)
        try:
            cuda = json.loads((eng / "BUILD.json").read_text(encoding="utf-8")).get("cuda_dirs") or []
        except (OSError, ValueError):
            cuda = []
        cuda = [str(d) for d in cuda if Path(d).is_dir()]
        if cuda:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(cuda + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    return env


def hip_devices(probe: Path | None = None, text: str | None = None) -> list[dict] | None:
    """The GPUs the HIP runtime enumerates, numbered as HIP_VISIBLE_DEVICES numbers them, from the installed engine's
    `strata-device --list-devices`; None when there is no HIP engine here or it does not answer.  text: its output
    (tests)."""
    if text is None:
        probe = probe or ROOT / "engine" / ("strata-device.exe" if WIN else "strata-device")
        try:
            hip_engine = json.loads((probe.parent / "BUILD.json").read_text(encoding="utf-8")).get("backend") == "hip"
        except (OSError, ValueError):
            hip_engine = False
        if not probe.exists() or not hip_engine:
            return None
        try:
            hip_runtime_beside_exe(probe.parent)       # #468 #461: not the driver's System32 copy
            r = subprocess.run([str(probe), "--list-devices"], capture_output=True, text=True, timeout=120,
                               cwd=str(probe.parent), env=engine_env(probe.parent))
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0:
            return None
        text = r.stdout
    found = []
    for line in text.splitlines():
        m = re.match(r"device\s+(\d+):\s*(.*)$", line.strip())
        if m:
            found.append({"index": int(m.group(1)), "name": m.group(2).strip(), "vram_gb": 0.0, "arch": "",
                          "driver": "hip", "vendor": "amd"})
            continue
        if not found:
            continue
        a = re.match(r"arch\s+(gfx[0-9a-f]+)\s*,\s*([\d.]+)\s*GiB", line.strip())
        if a and not found[-1]["arch"]:
            found[-1]["arch"], found[-1]["vram_gb"] = a.group(1), float(a.group(2))
        elif line.strip().startswith("cannot run:"):
            found[-1]["cannot_run"] = line.strip()[len("cannot run:"):].strip()
    for g in found:
        if not g["arch"]:
            g["arch"] = "unknown"
        if g["arch"] in AMD_NAMES and g["name"] in ("", "AMD Radeon Graphics"):
            g["name"] = AMD_NAMES[g["arch"]]
    return found


def hip_lib_dirs(eng: Path) -> list[Path]:
    """Where the ready-made Windows HIP engine's ROCm DLLs are (its BUILD.json "lib_dirs", relative to engine/)."""
    try:
        rel = json.loads((eng / "BUILD.json").read_text(encoding="utf-8")).get("lib_dirs") or []
    except (OSError, ValueError):
        rel = []
    return [eng / d for d in rel if (eng / d).is_dir()]


# #468 #461: the HIP runtime the ready-made engine was built with, next to strata.exe.  Windows looks for an imported
# DLL in the exe's folder, then System32, and only then on PATH (where rocm/bin is): an AMD driver that installs its own
# amdhip64_7.dll in System32 won, and the bundled rocBLAS/hipBLAS ran on that runtime - an access violation (W7900) or
# hipErrorInvalidDeviceFunction (7900 XTX) on the first prompt.  Only the runtime and the compiler it loads by name:
# rocBLAS/hipBLASLt stay in rocm/bin, where they find their kernel libraries and ../.kpack.
HIP_RUNTIME_DLLS = ("amdhip64_*.dll", "amd_comgr*.dll")


def hip_runtime_closure(d: Path) -> list[str]:
    """The DLLs of `d` (the engine's rocm/bin) that amdhip64_7.dll and amd_comgr.dll need, the two included, read from
    their PE import tables and followed recursively (tools/hip/dll_closure.py).  #461: amdhip64_7.dll imports
    rocm_kpack.dll, which imports the MSVC runtime; with only the two DLLs beside strata.exe the full-path load fails
    (error 126), Windows falls back to System32's copy of the runtime, and the first big prompt dies with
    hipErrorInvalidDeviceFunction.  Falls back to the names above when the helper cannot be read."""
    roots = sorted({p.name for pat in HIP_RUNTIME_DLLS for p in d.glob(pat)})
    try:
        sys.path.insert(0, str(ROOT / "tools" / "hip"))
        from dll_closure import dll_closure
        return dll_closure(d, roots)
    except Exception:                                  # noqa: BLE001 - a missing helper must not stop setup
        return roots
    finally:
        if str(ROOT / "tools" / "hip") in sys.path:
            sys.path.remove(str(ROOT / "tools" / "hip"))


def hip_runtime_beside_exe(eng: Path) -> None:
    """Copy the bundled HIP runtime DLLs and everything they import from rocm/bin next to the engine's exes when
    missing or different (a 0.1.34 install, whose zip had them in rocm/bin only, is fixed on its next start; a
    0.1.40.2 install, which got only the two runtime DLLs, gets rocm_kpack.dll and the C++ runtime now, #461)."""
    for d in hip_lib_dirs(eng):
        for name in hip_runtime_closure(d):
            src = d / name
            dst = eng / src.name
            try:
                if dst.exists() and dst.stat().st_size == src.stat().st_size and \
                        dst.stat().st_mtime >= src.stat().st_mtime:
                    continue
                shutil.copy2(src, dst)
            except OSError as e:                   # e.g. the engine is running and holds the old copy
                warn(f"could not put {src.name} next to the AMD engine ({e}); if the engine stops on its first "
                     "request, close Momoe and run START-HERE.bat again")


def hip_match(card: dict, listed: list[dict], hip: list[dict]) -> dict | None:
    """The HIP device that is setup's `card` (from `listed`, the display-adapter order): the k-th device of the same
    architecture, k = the card's rank among the listed cards of that architecture.  None when HIP has no such card."""
    same = [g["index"] for g in listed if g["arch"] == card["arch"]]
    k = same.index(card["index"]) if card["index"] in same else 0
    cand = [g for g in hip if g["arch"] == card["arch"]]
    return cand[k] if k < len(cand) else None


def hip_card(eng: Path, gpu: dict, listed: list[dict]) -> dict:
    """Windows: setup's chosen AMD card as the installed HIP engine numbers it (HIP_VISIBLE_DEVICES), checked by the
    engine itself before the model download: an integrated Radeon is HIP's device 0 (#325), and a PC without a
    working AMD driver stops here with what to install."""
    hip = hip_devices(eng / "strata-device.exe")
    hint = (f"install or update the AMD driver (AMD Software: Adrenalin Edition) from {WIN_AMD_DRIVER}, restart the "
            f"PC and run this again; {eng / 'strata-device.exe'} --list-devices shows what the HIP runtime sees")
    if not hip:
        fail("the AMD HIP runtime finds no GPU (the ready-made engine's device check)", hint)
    m = hip_match(gpu, listed, hip) if gpu.get("driver") != "hip" else \
        next((x for x in hip if x["index"] == gpu["index"]), None)
    if m is None:
        fail(f"the HIP runtime does not list your {gpu['name']} ({gpu['arch']})", hint)
    if amd_problem(m):
        fail(f"HIP device {m['index']} ({m['name']}) cannot be used: {amd_problem(m)}")
    if gpu.get("driver") != "hip" and m["index"] != gpu["index"]:
        ok(f"HIP numbers this card {m['index']} (an integrated GPU comes first): the engine is pointed at it")
    vram = gpu["vram_gb"] if gpu.get("uma") else (m["vram_gb"] or gpu["vram_gb"])   # an APU: not the runtime's figure
    return {**gpu, "index": m["index"], "count": len(hip), "vram_gb": vram, "driver": "hip"}


def rocm_version(root):
    """(major, minor) of a ROCm install, from rocm-core's header; None when it has none."""
    try:
        text = (Path(root) / "include" / "rocm-core" / "rocm_version.h").read_text(encoding="utf-8")
        return tuple(int(re.search(rf"#define\s+ROCM_VERSION_{k}\s+(\d+)", text).group(1)) for k in ("MAJOR", "MINOR"))
    except (OSError, AttributeError, ValueError):
        return None


def rocm_dev_missing(sysroot: Path) -> list:
    """#446: the HIP development files the engine's build needs that a system ROCm lacks (a runtime-only install has
    hipcc and libhipblas but not these, and cmake's enable_language(HIP) then fails on the hip-lang package)."""
    lang = "cmake/hip-lang/hip-lang-config.cmake"     # where CMake's HIP support looks for it
    need = {"lib/" + lang: [sysroot / d / lang for d in ("lib", "lib64", "lib/x86_64-unknown-linux-gnu")],
            "include/hip/hip_runtime.h": [sysroot / "include" / "hip" / "hip_runtime.h"]}
    return [name for name, paths in need.items() if not any(p.is_file() for p in paths)]


def rocm_root(archs):
    """ROCm for compiling and running the HIP engine for `archs` (one arch or a list: the cards of a layer split):
    (root, library folders).  A system ROCm 7 with hipcc, hipBLAS and the HIP development files (#446), else AMD's
    TheRock wheels (rocm_wanted: a version per card family, from the family's index) installed into .venv."""
    archs = [archs] if isinstance(archs, str) else list(archs)
    sysroot = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    if (sysroot / "bin" / "hipcc").exists() and list((sysroot / "lib").glob("libhipblas.so*")):
        ver = rocm_version(sysroot)
        missing = rocm_dev_missing(sysroot)
        if (ver is None or ver >= ROCM_SYSTEM_MIN) and not missing:
            return sysroot, [str(sysroot / "lib")]
        if ver is not None and ver < ROCM_SYSTEM_MIN:
            warn(f"the ROCm in {sysroot} is {ver[0]}.{ver[1]}; Momoe needs {ROCM_SYSTEM_MIN[0]}.{ROCM_SYSTEM_MIN[1]} "
                 "or newer: using AMD's wheels in .venv instead")
        else:                                          # #446: a runtime-only ROCm (no -dev packages): cmake would fail
            warn(f"the ROCm in {sysroot} has no HIP development files ({', '.join(missing)}): using AMD's wheels in "
                 ".venv instead (or install them, e.g. AMD's amdrocm-core-dev package for your ROCm and card)")
    indexes = list(dict.fromkeys(rocm_index(a) for a in archs))
    if len(indexes) > 1:                               # TheRock's wheels hold one GPU family's libraries
        fail(f"cards of two GPU families ({', '.join(archs)}) need a system ROCm 7 (in /opt/rocm): AMD's Python "
             "wheels come per family", "install ROCm 7 system-wide, or use cards of one family (--gpu N for one card)")
    index = indexes[0]
    stamp = Path(sys.prefix) / ".strata-rocm.json"
    have = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    wheel = None
    if have.get("index") == index and have.get("version") and not ROCM_VERSION_OVERRIDE \
            and (Path(sys.executable).parent / "rocm-sdk").exists() and have["version"] == ROCM_FAMILY_PINS.get(rocm_family(index), ROCM_VERSION_DEFAULT):
        wheel = have["version"]                         # the family's pin is installed: no lookup
    if wheel is None:
        wheel, note = rocm_wanted(index)
        if note:
            warn(note)
    if have.get("version") != wheel or have.get("index") != index:
        say(f"  Installing ROCm {wheel} for AMD GPUs into .venv (AMD's TheRock wheels, ~10 GB, no sudo) ...")
        pip = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--index-url", index]
        if have.get("version") == wheel:               # the same version for another GPU family: its own libraries
            run(pip + ["--force-reinstall", "--no-deps", f"rocm=={wheel}"])
        run(pip + [f"rocm[libraries,devel]=={wheel}"])
        stamp.write_text(json.dumps({"version": wheel, "index": index}))
    sdk = Path(sys.executable).parent / "rocm-sdk"
    root = Path(out([str(sdk), "path", "--root"]).strip())
    if not (root / "llvm" / "bin" / "clang++").exists():
        fail(f"ROCm was installed but its compiler is missing ({root})",
             f"remove {stamp} and run this again; or install ROCm 7 system-wide")
    # the card family's libraries only (gfx120X-all -> _rocm_sdk_libraries_gfx120X_all): another family's
    # libhipblaslt.so first on the path would have no kernels for this card
    family = "_rocm_sdk_libraries_" + index.rstrip("/").rsplit("/", 1)[-1].replace("-", "_")
    dirs = [str(root / "lib")]
    for sp in {Path(p) for p in sys.path if p.endswith("site-packages")}:
        libs = sorted(sp.glob("_rocm_sdk_libraries_*"))
        libs = [d for d in libs if d.name.lower() == family.lower()] or libs
        dirs += [str(d / "lib") for d in libs if (d / "lib").is_dir()]
    ok(f"ROCm: {root}")
    return root, list(dict.fromkeys(dirs))


def hipblaslt_version(lib_dirs):
    """The installed hipBLASLt's version as the engine reads it (hipblasLtGetVersion: 1.4.1 -> 100401), from the
    header of the ROCm whose libraries the engine loads; None when not found."""
    for d in lib_dirs:
        try:
            text = (Path(d).parent / "include" / "hipblaslt" / "hipblaslt-version.h").read_text(encoding="utf-8")
            v = [int(re.search(rf"#define\s+HIPBLASLT_VERSION_{k}\s+(\d+)", text).group(1))
                 for k in ("MAJOR", "MINOR", "PATCH")]
        except (OSError, AttributeError, ValueError):
            continue
        return v[0] * 100000 + v[1] * 100 + v[2]
    return None


def hipblaslt_table(arch, lib_dirs, ver=None):
    """tools/hip/<arch>-hipblaslt-<version>.txt for this card AND the installed hipBLASLt, else None: its solution
    ids are valid only for that pair (the engine refuses any other table and uses plain hipBLAS).  ver: the
    hipBLASLt version the ready-made Windows engine ships (its BUILD.json), else read from the installed headers."""
    ver = ver or hipblaslt_version(lib_dirs)
    table = ROOT / "tools" / "hip" / f"{arch}-hipblaslt-{ver}.txt"
    if ver is not None and table.exists():
        head = table.read_text(encoding="utf-8").split("\n", 2)[:2]
        if f"STRATA_HIPBLASLT_TUNING_V1 {arch} {ver}" in (h.strip() for h in head):
            ok(f"hipBLASLt tuning table: {table.name} (faster prompts)")
            return table
    have = sorted(p.name for p in (ROOT / "tools" / "hip").glob(f"{arch}-hipblaslt-*.txt"))
    warn(f"no hipBLASLt tuning table for {arch} with hipBLASLt {ver or '(version unknown)'}"
       + (f" (have: {', '.join(have)})" if have else "")
       + ": the prompt's dense matrix products use plain hipBLAS (tools/hip/tune_hipblaslt makes a table: "
         "docs/AMD_HIP.md, Tuning table)")
    return None


def build_engine_hip(gpu, llama, vision="none", more=False) -> Path:
    """Compile the HIP engine for this AMD GPU into engine/ (again only when its source changed: a `git pull`).
    gpu["archs"]: every architecture it needs code for (the cards of a layer split), else gpu["arch"].  vision "cpu"
    (#304): the image encoder too, for the CPU (there is no HIP encoder build yet)."""
    eng = ROOT / "engine"
    eng.mkdir(exist_ok=True)
    stamp = eng / "BUILD.json"
    meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    src, vsrc = source_hash(ENGINE_SOURCES), source_hash(VISION_SOURCES)
    archs = sorted(set(gpu.get("archs") or [gpu["arch"]]))
    has_archs = set(archs) <= set(meta.get("archs", []))
    floor = cpu_floor(cpu_info()[1])                     # "" on an AVX2 CPU: the normal engine
    engine_ok = meta.get("backend") == "hip" and (eng / EXE).exists() and meta.get("src") == src and has_archs and \
        (meta.get("isa_floor") or "") == floor and not stale_binary(eng / EXE) and (not more or engine_runs_more(eng))     # as build_engine's
    vision_ok = vision == "none" or ((eng / VEXE).exists() and meta.get("vision_src") == vsrc)
    if engine_ok and vision_ok:
        ok("engine already built for this PC")
        return eng
    if engine_ok:
        return build_vision_cpu(eng, stamp, meta, llama, vsrc)
    if not (shutil.which("c++") or shutil.which("g++")) or not shutil.which("git"):
        fail("a C++ compiler and git are needed to compile the AMD engine",
             "Ubuntu/Debian: sudo apt install build-essential git   Fedora: sudo dnf install gcc-c++ git")
    root, dirs = rocm_root(archs)
    libs = [str(Path(d).parent) for d in dirs[1:]]
    bitcode = next((p for p in (root / "lib" / "llvm" / "amdgcn" / "bitcode", root / "amdgcn" / "bitcode") if p.is_dir()),
                   root / "amdgcn" / "bitcode")
    os.environ.update({"HIP_PLATFORM": "amd", "HIP_COMPILER": "clang", "HIP_RUNTIME": "rocclr", "ROCM_PATH": str(root),
                       "HIP_PATH": str(root)})
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([str(root / "bin"), str(root / "llvm" / "bin"), os.environ.get("PATH", "")])
    say("  The engine's source changed: compiling it again (only what changed, a few minutes) ..."
        if meta.get("backend") == "hip" and (eng / EXE).exists() and has_archs
        else f"  Compiling the Momoe engine for your AMD GPU{'s' if len(archs) > 1 else ''} ({', '.join(archs)}; "
             "10-20 minutes, once) ...")
    cmake_build(ROOT, ROOT / "build-hip", "strata",
                ["-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_BUILD_TESTS=OFF",
                 "-DSTRATA_PREFILL_MMQ=ON", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_MMQ_KQUANTS=ON", "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
                 f"-DCMAKE_HIP_COMPILER={root / 'llvm' / 'bin' / 'clang++'}", f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}",
                 "-DCMAKE_PREFIX_PATH=" + ";".join([str(root), *libs]),
                 f"-DCMAKE_HIP_FLAGS=--rocm-path={root} --rocm-device-lib-path={bitcode}",
                 f"-DSTRATA_GGML_DIR={llama}", *isa_floor_defs(floor, ROOT / "build-hip", meta)], None, "")
    if stale_binary(ROOT / "build-hip" / EXE):            # #2054: no stamp for a binary of another version
        fail(f"the engine build finished without a new engine ({EXE} is version "
             f"{binary_engine_version(ROOT / 'build-hip' / EXE)}, this source is {source_version()}): "
             "the installed engine is left as it was", "delete the folder build-hip and run this again")
    shutil.copy2(ROOT / "build-hip" / EXE, eng / EXE)
    meta = {"source": "local-hip", "backend": "hip", "version": source_version(), "archs": archs, "vision": "none",
            "lib_dirs": dirs, "src": src, **({"isa_floor": floor} if floor else {})}
    if vision != "none":
        return build_vision_cpu(eng, stamp, meta, llama, vsrc)
    stamp.write_text(json.dumps(meta, indent=1))
    ok(f"engine compiled: {eng / EXE}")
    return eng


def hip_vision(asked) -> str:
    """The image encoder with the AMD backend (--vision): the CPU one when asked for (#304); a HIP (GPU) encoder build
    is a later step, so `yes`/`gpu` leave images off, as before, and say how to get them."""
    if asked in ("yes", "gpu"):
        warn("the AMD backend has no GPU image encoder yet: images off"
             + ("" if WIN else " (--vision cpu reads them on the CPU)"))
    if asked == "cpu" and WIN:
        warn("images on the CPU with an AMD card are Linux-only for now (the ready-made Windows AMD engine has no "
             "image encoder): images off")
        return "none"
    return "cpu" if asked == "cpu" else "none"


def build_vision_cpu(eng: Path, stamp: Path, meta: dict, llama, vsrc) -> Path:
    """#304: the CPU image encoder beside the HIP engine (tools/vision without CUDA), recorded in its BUILD.json."""
    if not ((eng / VEXE).exists() and meta.get("vision_src") == vsrc):
        say("  Compiling the image encoder (for the CPU) ...")
        cmake_build(ROOT / "tools" / "vision", ROOT / "build-vision", "strata-vision",
                    [f"-DLLAMA_DIR={llama}", "-DSTRATA_VISION_CUDA=OFF", "-DSTRATA_PORTABLE=OFF"],
                    find_vcvars() if WIN else None,
                    "build-vision-cpu.bat" if WIN else "")   # #881: MSVC's environment on Windows, as the CUDA path has
        shutil.copy2(ROOT / "build-vision" / "bin" / VEXE, eng / VEXE)
    stamp.write_text(json.dumps({**meta, "vision": "cpu", "vision_src": vsrc}, indent=1))
    ok(f"engine: {eng / EXE}, image encoder (CPU): {eng / VEXE}")
    return eng


# ------------------------------------------------------------------------------------------------ image generation
IMAGE_ENGINE = ROOT / "engine-image"           # sd-cli for Qwen-Image-2.1-Turbo (tools/image/qimage.py), --images


def _qimage():
    if str(ROOT / "tools" / "image") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools" / "image"))
    import qimage
    return qimage


def get_sd_cpp() -> Path:
    """stable-diffusion.cpp and its ggml at the pinned commits (tools/image/qimage.py), as zips: no git."""
    QI = _qimage()
    src = ROOT / "third_party" / "stable-diffusion.cpp"
    if QI.source_ok(src):
        return src
    z1 = ROOT / "third_party" / f"stable-diffusion.cpp-{QI.SD_CPP_COMMIT[:7]}.zip"
    z2 = ROOT / "third_party" / f"sd-ggml-{QI.SD_GGML_COMMIT[:7]}.zip"
    download(QI.SD_CPP_ZIP, z1, "stable-diffusion.cpp source")
    download(QI.SD_GGML_ZIP, z2, "stable-diffusion.cpp's ggml source")
    try:
        src = QI.unpack_source(ROOT / "third_party", z1, z2)
    except zipfile.BadZipFile:
        for z in (z1, z2):
            drop_archive(z)
        raise
    for z in (z1, z2):
        z.unlink(missing_ok=True)
        z.with_name(z.name + ".done").unlink(missing_ok=True)
    return src


def vulkan_sdk() -> Path | None:
    """What a Vulkan build of sd-cli needs (the Vulkan headers and glslc): $VULKAN_SDK, the distribution's packages,
    else (Linux) the LunarG SDK unpacked into third_party (no sudo, ~370 MB).  Returns the SDK folder it put on PATH,
    None when the system's files are used."""
    QI = _qimage()
    have = os.environ.get("VULKAN_SDK")
    if have and Path(have).is_dir():
        return None
    if not WIN and shutil.which("glslc") and Path("/usr/include/vulkan/vulkan.h").exists():
        return None
    if WIN:
        fail("compiling the image generator for this GPU (Vulkan) needs the Vulkan SDK",
             "install it from https://vulkan.lunarg.com/sdk/home#windows, open a new window and run setup again "
             "(or --image-backend cpu)")
    base = ROOT / "third_party" / "vulkan-sdk"
    sdk = base / QI.VULKAN_SDK_VERSION / "x86_64"
    if not (sdk / "bin" / "glslc").exists():
        import tarfile
        tar = ROOT / "third_party" / f"vulkansdk-{QI.VULKAN_SDK_VERSION}.tar.xz"
        download(QI.VULKAN_SDK_URL, tar, f"the Vulkan SDK {QI.VULKAN_SDK_VERSION} (LunarG, for compiling only)")
        verify_sha256(tar, QI.VULKAN_SDK_SIZE, QI.VULKAN_SDK_SHA256)
        shutil.rmtree(base, ignore_errors=True)
        base.mkdir(parents=True)
        with tarfile.open(tar) as t:
            t.extractall(base, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        tar.unlink(missing_ok=True)
        tar.with_name(tar.name + ".done").unlink(missing_ok=True)
    os.environ["VULKAN_SDK"] = str(sdk)
    os.environ["PATH"] = os.pathsep.join([str(sdk / "bin"), os.environ.get("PATH", "")])
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(sdk / "lib" / "VulkanLoader" / "lib"),
                                                     os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    ok(f"Vulkan SDK: {sdk}")
    return sdk


def apply_native_runner(src: Path) -> None:
    """I2: tools/image/sdcpp_native's runner into the stable-diffusion.cpp source (idempotent)."""
    import importlib.util
    QI = _qimage()
    spec = importlib.util.spec_from_file_location("strata_sdcpp_native_apply", QI.NATIVE_DIR / "apply.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.apply(src)


def build_image_engine(backend: str, gpu: dict) -> tuple[Path, list[str]]:
    """Compile sd-cli for `backend` into engine-image/ (again only when the pins or the backend changed) -> (its path,
    the library folders it runs with)."""
    QI = _qimage()
    IMAGE_ENGINE.mkdir(exist_ok=True)
    exe, stamp = IMAGE_ENGINE / QI.SD_EXE, IMAGE_ENGINE / "BUILD.json"
    arch = gpu.get("arch") if backend in ("cuda", "hip") else None
    want = QI.build_stamp(backend, arch)
    meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    lib_dirs = [d for d in meta.get("lib_dirs") or [] if Path(d).is_dir()]
    if exe.exists() and {k: meta.get(k) for k in want} == want:
        ok(f"image generator already built ({backend})")
        return exe, lib_dirs
    src = get_sd_cpp()
    if backend in QI.NATIVE_BACKENDS:                 # Strata's DiT runner (inert unless the config asks for it)
        apply_native_runner(src)
    vcvars, lib_dirs = None, []
    if backend == "cuda":
        nvcc, cuda_v = find_nvcc()
        if nvcc is None:
            fail("compiling the image generator for NVIDIA needs the CUDA Toolkit (nvcc)",
                 "install it from https://developer.nvidia.com/cuda-downloads and run setup again "
                 "(or --image-backend vulkan / cpu)")
        root = Path(nvcc).resolve().parent.parent
        defs = QI.cmake_defs("cuda", arch=arch, cuda_root=root) + [f"-DCMAKE_CUDA_COMPILER={nvcc}"] + \
            host_compiler_defs(True)
        vcvars = find_vcvars(cuda_v) if WIN else None
        lib_dirs = [str(root / "bin")] if WIN else [str(d) for d in (root / "lib64", root / "lib") if d.is_dir()]
    elif backend == "hip":
        root, dirs = rocm_root([arch])
        os.environ.update({"HIP_PLATFORM": "amd", "ROCM_PATH": str(root), "HIP_PATH": str(root)})
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
        defs = QI.cmake_defs("hip", arch=arch, rocm=root)
        lib_dirs = list(dirs)
    elif backend == "vulkan":
        sdk = vulkan_sdk()
        defs = QI.cmake_defs("vulkan")
        vcvars = find_vcvars() if WIN else None
        if sdk is not None:                          # the SDK's loader (lib/VulkanLoader): CMake does not look there
            loader = sdk / "lib" / "VulkanLoader" / "lib"
            defs += [f"-DVulkan_LIBRARY={loader / 'libvulkan.so'}", f"-DVulkan_INCLUDE_DIR={sdk / 'include'}",
                     f"-DVulkan_GLSLC_EXECUTABLE={sdk / 'bin' / 'glslc'}"]
            import ctypes.util
            if not ctypes.util.find_library("vulkan"):
                lib_dirs = [str(loader)]             # no system Vulkan loader to run with: the SDK's
    else:
        defs = QI.cmake_defs("cpu")
        vcvars = find_vcvars() if WIN else None
    say(f"  Compiling the image generator (stable-diffusion.cpp {QI.SD_CPP_COMMIT[:7]}, {backend}; 5-20 minutes, "
        "once) ...")
    bdir = ROOT / f"build-image-{backend}"
    cmake_build(src, bdir, "sd-cli", defs, vcvars, f"build-image-{backend}.bat" if WIN else "")
    built = bdir / "bin" / QI.SD_EXE
    if not built.exists():
        fail(f"the image generator's build finished without {built}", f"delete the folder {bdir.name} and run again")
    shutil.copy2(built, exe)
    stamp.write_text(json.dumps({**want, "lib_dirs": lib_dirs}, indent=1))
    ok(f"image generator compiled: {exe}")
    return exe, lib_dirs


def image_backend_choice(a, gpu: dict | None, hip: bool) -> tuple[str, str, float]:
    """--images: (backend, quant, the GPU memory in GB the quant was picked for).  An explicit --image-quant above the
    recommendation is kept, with a warning (recommend, never force)."""
    QI = _qimage()
    vendor = "amd" if hip else ((gpu or {}).get("vendor") or "nvidia")
    backend = a.image_backend or QI.pick_backend({**gpu, "vendor": vendor} if gpu else None, WIN)
    gb = float((gpu or {}).get("vram_gb") or 0.0) if backend != "cpu" else 0.0
    rec = QI.pick_quant(gb) if backend != "cpu" else "Q4_K_M"
    quant = a.image_quant or rec
    if QI.QUANTS.index(quant) > QI.QUANTS.index(rec):
        warn(f"image model {quant}: setup recommends {rec} for {gb:.0f} GB of GPU memory; kept as you chose "
             "(stable-diffusion.cpp then keeps part of it in RAM, which is slower)")
    return backend, quant, gb


def setup_images(a, gpu: dict, hip: bool, models_dir: Path) -> dict | None:
    """--images qwen-image: sd-cli for this GPU and Qwen-Image-2.1-Turbo's three files -> the run config's "images"
    section (serve/images.py); None for --images no, or when not wanted after all."""
    if not a.images or a.images == "no":
        return None
    QI = _qimage()
    backend, quant, _ = image_backend_choice(a, gpu, hip)
    say(f"  Image generation: Qwen-Image-2.1-Turbo {quant} on {backend} (8 steps, CFG 1; POST /v1/images/generations)")
    say("  " + QI.LICENSE_NOTE)
    need = sum(QI.FILES[k][2] for k in (quant, "vae", "llm")) / 1e9
    if ask(f"Download the image model ({need:.1f} GB) and set up image generation?", ["y", "n"], "y", a.yes) != "y":
        return None
    models_dir.mkdir(parents=True, exist_ok=True)
    if free_gb(models_dir) < need + 5:
        warn(f"less than {need + 5:.0f} GB free for the image model: the download may run out of disk space")
    exe, lib_dirs = build_image_engine(backend, gpu or {})
    for name in (quant, "vae", "llm"):
        repo, path, size, sha = QI.FILES[name]
        dst = QI.local_path(models_dir, name)
        download(QI.file_url(name, hf_endpoint()), dst, f"image model: {Path(path).name}")
        verify_sha256(dst, size, sha)
    cfg = QI.image_config(backend, quant, exe, models_dir, uma=QI.is_apu(gpu), lib_dirs=lib_dirs,
                          policy=a.image_gpu_policy or "auto", native=getattr(a, "image_native", None) == "on")
    ok(f"image generation: {quant} on {backend}, GPU policy {cfg['gpu_policy']}")
    return cfg


# ------------------------------------------------------------------------------------------------ the engine
def driver_major(gpu):
    try:
        return int(gpu["driver"].split(".")[0])
    except (ValueError, KeyError):
        return 0


def update_engine_gpu(toolkit=13):
    """#1485: the card an engine update is for.  Not simply the one with the most VRAM: a Tesla V100 (32 GB) beside two
    RTX 4090s was taken, and CUDA 13 cannot compile for it.  The cards the installed models are set up for come
    first (their "gpu"); for the CUDA 13 engine a card it cannot compile for is left out when another can.  An
    explicit --gpu (GPU_PICK) still wins.  None when there is no NVIDIA GPU."""
    if GPU_PICK is not None:
        return gpu_info()
    found = gpus()
    if not found:
        return None
    named = set()
    for c in installed_configs():
        try:
            g = json.loads(c.read_text(encoding="utf-8-sig")).get("gpu")
        except (OSError, ValueError):
            continue
        named.update(i for i in (g if isinstance(g, list) else [g]) if isinstance(i, int) and not isinstance(i, bool))
    pool = [g for g in found if g["index"] in named] or found
    if int(toolkit) != 12:
        pool = [g for g in pool if int(g["arch"]) >= CUDA13_MIN_ARCH] or pool
    g = max(pool, key=lambda x: (round(x["vram_gb"]), -x["index"]))
    return {**g, "count": len(found)}


GGML_ENGINE_SOURCES = ("src/metal",)    # momoe-metal and momoe-cuda: momoe_metal.cpp, its vendored ggml, the build scripts
GGML_CUDA_EXE = "momoe-cuda.exe" if WIN else "momoe-cuda"   # Momoe: Windows builds momoe-cuda too (build_momoe_cuda_windows)
GGML_BUILDS = {"build-metal": ("momoe-metal", "build.sh"), "build-cuda": (GGML_CUDA_EXE, "build_cuda.sh")}


def build_momoe_cuda_windows(nvcc: str, archs) -> list:
    """Windows only: momoe-cuda with Visual Studio's compiler, as build_cuda.sh builds it elsewhere (CMake in
    build-cuda/cmake, the program copied to build-cuda/).  Returns the CUDA toolkit's library folders for the config's
    lib_dirs (the program loads cudart64 and cuBLAS from them, as the main engine's cuda_dirs)."""
    vcvars = find_vcvars()
    if vcvars is None:
        fail("the Visual Studio C++ build tools were not found",
             "install them (Visual Studio 2022, workload 'Desktop development with C++') and run setup again")
    bdir = ROOT / "build-cuda" / "cmake"
    bdir.parent.mkdir(exist_ok=True)
    cmake_build(ROOT / "src" / "metal", bdir, "momoe-cuda",
                [f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={archs or 'native'}",
                 *toolkit_root_defs(nvcc), *host_compiler_defs(True),
                 *(["-DGGML_NATIVE=OFF"] if RELEASE_BUILD else [])],   # (the release: any AVX2 CPU, as build_cuda.sh's)
                vcvars, "build-momoe-cuda.bat")
    try:
        shutil.copy2(bdir / GGML_CUDA_EXE, ROOT / "build-cuda" / GGML_CUDA_EXE)
    except PermissionError:
        fail(f"{ROOT / 'build-cuda' / GGML_CUDA_EXE} is in use (a model is running on it)", "stop it (momoe stop) and run setup again")
    bindir = Path(nvcc).parent                            # the toolkit's own libraries (bin, bin/x64, lib64)
    return [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()]


def stamp_ggml_build(bdir: Path, archs: str | None = None) -> None:
    """<build-metal or build-cuda>/BUILD.json: the source the ggml engine there was compiled from, and (momoe-cuda) the
    CUDA architectures it was compiled for, which update_ggml_engines compiles for again."""
    if not bdir.is_dir():
        return
    meta = {"src": source_hash(GGML_ENGINE_SOURCES), **({"archs": archs} if archs else {})}
    (bdir / "BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def cmake_cuda_archs(bdir: Path) -> str | None:
    """The CUDA architectures an existing momoe-cuda build was configured for (its CMake cache), e.g. "86;89"."""
    cache = bdir / "cmake" / "CMakeCache.txt"
    if cache.exists():
        m = re.search(r"^CMAKE_CUDA_ARCHITECTURES:[A-Z]+=(.+)$", cache.read_text(encoding="utf-8", errors="replace"), re.M)
        if m and m.group(1).strip() not in ("", "native"):
            return m.group(1).strip()
    return None


def update_ggml_engines() -> None:
    """Momoe's ggml engines - momoe-metal on a Mac (build-metal/), momoe-cuda on Linux (build-cuda/) - compiled again
    when src/metal changed since they were built (a git pull), as update_installed_engine does for engine/.  Only an
    engine this folder already has; a build from before the BUILD.json stamp is compiled once (only what changed).  The
    build scripts replace the program file, so a model still running keeps the one it started with.  If it cannot be
    compiled, the installed one is kept."""
    want = source_hash(GGML_ENGINE_SOURCES)
    for name, (exe_name, script) in GGML_BUILDS.items():
        bdir = ROOT / name
        exe = bdir / exe_name
        if not exe.exists() or (name == "build-metal") != (sys.platform == "darwin"):
            continue
        stamp = bdir / "BUILD.json"
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
        except (OSError, ValueError):
            meta = {}
        if meta.get("src") == want:
            continue
        say(f"  {exe_name}: its source changed since it was compiled - compiling it again (only what changed) ...")
        env = dict(os.environ)
        if name == "build-cuda":
            nvcc, _ = find_nvcc()
            if not nvcc:
                warn(f"no CUDA toolkit (nvcc) found: {exe_name} is not compiled again; the installed one is kept")
                continue
            env["NVCC"] = nvcc
            env["PATH"] = str(Path(nvcc).parent) + os.pathsep + env.get("PATH", "")
            archs = meta.get("archs") or cmake_cuda_archs(bdir)
            if archs:                                  # the architectures it was built for, not "native" on this PC
                env["CUDA_ARCHS"] = archs
        try:
            if WIN and name == "build-cuda":               # Momoe: Visual Studio's build (no sh there)
                build_momoe_cuda_windows(env["NVCC"], env.get("CUDA_ARCHS"))
            else:
                need_source(ROOT / "src" / "metal" / script)
                run(["sh", str(ROOT / "src" / "metal" / script)], env=env)
        except (Exception, SystemExit) as e:
            warn(f"could not compile {exe_name} again{'' if isinstance(e, SystemExit) else f' ({e})'}: the installed one is kept")
            continue
        stamp_ggml_build(bdir, env.get("CUDA_ARCHS"))
        ok(f"{exe_name} compiled again: {exe}")


def update_installed_engine(toolkit=None) -> None:
    """The installed engine is compiled again before the model starts when its source changed (a git pull), so a plain
    START-HERE.bat on an existing install runs the new code.  Momoe has no ready-made engine: one that was not compiled
    from this source (Strata's ready-made one, from before the fork) is compiled here as well.  If that cannot happen
    (the model still running, no compiler, a failed build) the installed engine is kept and starts as before.
    toolkit None: engine/, then the experimental CUDA 12 engine in engine-cuda12/ when one is installed."""
    if toolkit is None:
        update_installed_engine(13)
        if (engine_dir(12) / "BUILD.json").exists():
            update_installed_engine(12)
        update_q4_engine()                             # Momoe: Qwen4's engine (engine-q4), when installed
        return
    eng = engine_dir(toolkit)
    info = eng / "BUILD.json"
    if not info.exists() or not (eng / EXE).exists():
        return
    meta = json.loads(info.read_text(encoding="utf-8"))
    if meta.get("backend") == "hip":                   # AMD: compiled here, again when its source changed
        if WIN:                                        # Strata's ready-made Windows AMD engine: Momoe compiles none
            return
        if meta.get("src") != source_hash(ENGINE_SOURCES) or stale_binary(eng / EXE):
            try:
                usable = [x for x in amd_gpus() if amd_problem(x) is None]
                g = next((x for x in usable if x["arch"] in meta.get("archs", [])), usable[0] if usable else None)
                if g is None:
                    raise RuntimeError("no supported AMD GPU found")
                # every architecture it was built for (a layer split across two families keeps both)
                build_engine_hip({**g, "archs": [x for x in meta.get("archs", []) if x in AMD_ARCHS] or [g["arch"]]},
                                 get_llama_cpp(), meta.get("vision") or "none")
            except (Exception, SystemExit) as e:
                warn(f"could not compile the updated engine{'' if isinstance(e, SystemExit) else f' ({e})'}: "
                     "starting the installed one")
        return
    vision = meta.get("vision") or "none"
    if meta.get("source") == "local" and meta.get("src") == source_hash(ENGINE_SOURCES) and \
            not stale_binary(eng / EXE) and (vision == "none" or meta.get("vision_src") == source_hash(VISION_SOURCES)):
        return                                         # compiled here from this source
    try:                                               # a running engine cannot be replaced (Windows keeps it locked)
        for x in (EXE, VEXE):
            if (eng / x).exists():
                with open(eng / x, "r+b"):
                    pass
    except OSError:
        warn(f"engine {meta.get('version') or ''} is in use: close the model window and run this again to update it")
        return
    if meta.get("source") != "local":
        say(f"  The installed engine ({meta.get('version')}) was not compiled from this source: compiling it here")
    gpu = update_engine_gpu(toolkit)
    try:                                               # a failed compile must not stop the model from starting
        if gpu is None:
            raise RuntimeError("no NVIDIA GPU found")
        gpu = {**gpu, "archs": sorted({int(gpu["arch"]), *(int(x) for x in meta.get("archs", []))})}
        if int(toolkit) == 12:                         # the cards it was compiled for (the main GPU may be newer)
            gpu["archs"] = sorted({int(x) for x in meta.get("archs", [])}) or gpu["archs"]
        build_engine(gpu, vision, False, get_llama_cpp(), toolkit=toolkit)
    except (Exception, SystemExit) as e:
        warn(f"could not compile the updated engine{'' if isinstance(e, SystemExit) else f' ({e})'}: starting the installed one")


CUDA_SM120_SUSPECT = (13, 2)   # #892 #968: nvcc 13.2.0 / 13.2.1 (build 13.2.51) for sm_120 made garbage answers (IQ1_S / IQ2_S / IQ3_S) and prompts
                               # (K-quant MMQ) that the same source compiled with 13.0.88 answers correctly (llama.cpp hit it too)
CUDA_SM120_FIXED_BUILD = 86    # CUDA 13.2.2 (nvcc build 13.2.86) fixes it (ggml-org/llama.cpp#28581, confirmed on a 5090 in #968)


def nvcc_build(nvcc):
    """The build number of an nvcc ("Build cuda_13.2.r13.2/compiler...", "V13.2.86" -> 86); None when it cannot be read."""
    m = re.search(r"\bV\d+\.\d+\.(\d+)", out([nvcc, "--version"]) if nvcc else "")
    return int(m.group(1)) if m else None


def sm120_nvcc(nvcc, cuda_v, archs):
    """#892 / #968: CUDA 13.2.0 / 13.2.1's nvcc for an RTX 50 card (sm_120).  Returns (nvcc, cuda_v): an older 13.x toolkit
    when one is installed and the user did not name a compiler (STRATA_NVCC), else the one found, with a warning that says
    what to do.  CUDA 13.2.2 (build 86 or newer) is fine.  Recommends, never forces: a user who picked 13.2 keeps it."""
    if not nvcc or cuda_v != CUDA_SM120_SUSPECT or max(archs) < 120:
        return nvcc, cuda_v
    build = nvcc_build(nvcc)
    if build is not None and build >= CUDA_SM120_FIXED_BUILD:
        return nvcc, cuda_v
    if not os.environ.get("STRATA_NVCC"):
        alt, alt_v = find_nvcc(below=CUDA_SM120_SUSPECT)
        if alt and alt_v and alt_v >= (13, 0):
            ok(f"CUDA {alt_v[0]}.{alt_v[1]} is used for the RTX 50 card (sm_120): CUDA 13.2.0 / 13.2.1's compiler made wrong "
               "answers there (#892, #968); STRATA_NVCC=<nvcc> picks another")
            return alt, alt_v
    warn("CUDA 13.2.0 and 13.2.1's compiler (nvcc) made garbage prompts and answers for RTX 50 cards (sm_120) in two "
         "reports (#892, #968): the same source compiled with CUDA 13.0, 13.1 or 13.2.2 is right. If the engine answers "
         "with nonsense, update to CUDA 13.2.2 or install CUDA 13.0 next to it (https://developer.nvidia.com/cuda-toolkit-archive) "
         "and set STRATA_NVCC to its nvcc")
    return nvcc, cuda_v


def cuda_apt_repo(osr):
    """The NVIDIA apt repo for this distribution ("ubuntu2404", "debian13") from /etc/os-release, or None when it is
    not one setup adds the CUDA keyring for.  Both families publish cuda-keyring and CUDA 13.x."""
    ver = osr.get("VERSION_ID", "").strip('"').replace(".", "")
    repo = {"ubuntu": "ubuntu", "debian": "debian"}.get(osr.get("ID", ""), "") + ver
    return repo if repo in ("ubuntu2204", "ubuntu2404", "debian12", "debian13") else None


def install_build_tools(gpu, yes):
    """The compiler and the CUDA toolkit, installed for the user (asks once).  Returns (nvcc, vcvars)."""
    archs = [int(x) for x in gpu.get("archs", [gpu["arch"]])]
    # #295: Pascal / Volta need a CUDA 12.x toolkit - CUDA 13 cannot build sm_60/sm_70; gpu["toolkit"] = 12: the
    # experimental CUDA 12 engine for any cards (--cuda 12, docs/OLDER_GPUS.md)
    old = int(gpu.get("toolkit") or (12 if min(archs) < CUDA13_MIN_ARCH else 13)) == 12
    need12 = (12, 8) if max(archs) >= 120 else (12, 0)     # sm_120 needs CUDA 12.8 or newer
    if old and max(archs) >= 120:
        warn("an RTX 50 card (sm_120) in a CUDA 12 engine: engines built with CUDA 12.8 crashed on long prompts there "
             "(#220, #224); the RTX 50 card alone (--gpu N) runs the CUDA 13 engine")
    nvcc, cuda_v = find_nvcc(below=(13, 0)) if old else find_nvcc()
    if old and (nvcc is None or cuda_v < need12):
        fail("the experimental CUDA 12 engine (Pascal / Volta, or --cuda 12) is compiled here with the NVIDIA CUDA "
             f"Toolkit {need12[0]}.{need12[1]} or a newer 12.x (CUDA 13 cannot compile for these cards)" +
             (f"; found CUDA {cuda_v[0]}.{cuda_v[1]}" if nvcc else ""),
             "install CUDA 12.9 (it can sit next to a newer one) from https://developer.nvidia.com/cuda-toolkit-archive "
             "and run it again (STRATA_NVCC=<its nvcc> picks one toolkit)")
    # RTX 50 (sm_120): CUDA 13.0 - an engine built with 12.8 crashed in the prompt path on Linux (#220)
    need_cuda = need12 if old else (13, 0) if max(archs) >= 120 else (12, 0)
    vcvars = find_vcvars(cuda_v) if WIN else None
    have_cc = vcvars is not None if WIN else shutil.which("g++") is not None
    missing = []
    if not have_cc:
        missing.append("Visual Studio 2022 Build Tools (C++)" if WIN else "the C++ compiler (build-essential)")
    if nvcc is None or cuda_v < need_cuda:
        missing.append("the NVIDIA CUDA Toolkit 13.0")
    if not missing:
        nvcc, cuda_v = sm120_nvcc(nvcc, cuda_v, archs)
        ok(f"build tools present (CUDA {cuda_v[0]}.{cuda_v[1]})")
        return nvcc, vcvars
    say("  The engine has to be compiled for your PC, which needs: " + " and ".join(missing) + ".")
    say("  They can be installed now (about 8-10 GB, 15-40 minutes" + (", Windows will ask for permission" if WIN else
                                                                        ", sudo will ask for your password") + ").")
    if ask("  Install them now?", ["y", "n"], "y", yes) != "y":
        fail("the build tools are needed", "install them yourself (see README.md) and run it again")
    if WIN:
        if shutil.which("winget") is None:
            fail("winget (Windows package manager) is not available",
                 "install 'App Installer' from the Microsoft Store, or install the tools by hand (README.md)")
        wg = ["winget", "install", "-e", "--source", "winget", "--accept-package-agreements",
              "--accept-source-agreements", "--disable-interactivity"]
        if not have_cc:
            run([*wg, "--id", "Microsoft.VisualStudio.2022.BuildTools", "--override",
                 "--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"],
                check=False)
        if nvcc is None or cuda_v < need_cuda:
            run([*wg, "--id", "Nvidia.CUDA", "--version", "13.0"], check=False)
        vcvars = find_vcvars(cuda_v)
    else:
        apt = shutil.which("apt-get")
        if apt is None:
            fail("missing: " + " and ".join(missing) + " (the automatic install is only done on Ubuntu/Debian)",
                 "install them with your distribution's packages (Arch: pacman -S base-devel cuda; nvcc is found on "
                 "PATH, in /usr/local/cuda* and in /opt/cuda*), then run it again")
        if not have_cc:
            run(["sudo", "apt-get", "install", "-y", "build-essential"])
        if nvcc is None or cuda_v < need_cuda:
            osr = dict(line.split("=", 1) for line in open("/etc/os-release").read().splitlines() if "=" in line)
            repo = cuda_apt_repo(osr)
            if repo is None:
                fail("the CUDA Toolkit can be installed automatically on Ubuntu 22.04 / 24.04 and Debian 12 / 13 only",
                     "install it from https://developer.nvidia.com/cuda-downloads and run it again")
            deb = Path("/tmp/cuda-keyring.deb")
            download(f"https://developer.download.nvidia.com/compute/cuda/repos/{repo}/x86_64/cuda-keyring_1.1-1_all.deb",
                     deb, "CUDA repository key")
            run(["sudo", "dpkg", "-i", str(deb)])
            run(["sudo", "apt-get", "update"])
            if repo.startswith("ubuntu"):                  # as before: 13.0, and a failed install stops setup here
                run(["sudo", "apt-get", "install", "-y", "cuda-toolkit-13-0"])
            else:
                # Debian 13's CUDA repo carries no 13.0 package: take the oldest 13.x minor it has
                for minor in range(10):
                    if run(["sudo", "apt-get", "install", "-y", f"cuda-toolkit-13-{minor}"], check=False).returncode == 0:
                        break
                else:
                    fail(f"no cuda-toolkit-13-x package could be installed from NVIDIA's {repo} repository",
                         "install the CUDA Toolkit 13 from https://developer.nvidia.com/cuda-downloads and run it again")
    nvcc, cuda_v = find_nvcc(below=(13, 0)) if old else find_nvcc()
    if (WIN and find_vcvars(cuda_v) is None) or (not WIN and shutil.which("g++") is None):
        fail("the C++ build tools did not install", "install them by hand (README.md) and run it again")
    if nvcc is None or cuda_v < need_cuda:
        fail("the CUDA Toolkit did not install", "install it from https://developer.nvidia.com/cuda-downloads, then run it again")
    nvcc, cuda_v = sm120_nvcc(nvcc, cuda_v, archs)
    ok(f"build tools installed (CUDA {cuda_v[0]}.{cuda_v[1]})")
    return nvcc, find_vcvars(cuda_v) if WIN else None


def cmake_cache_entries(bdir: Path) -> dict:
    """The entries of a build folder's CMakeCache.txt as {name: value} (the type dropped); {} when it was never configured."""
    out = {}
    try:
        text = (Path(bdir) / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            out[key.split(":", 1)[0].strip()] = value.strip()
    return out


CUDA_CACHE_GLOBS = ("CUDA_*", "CUDAToolkit_*")      # FindCUDAToolkit's cached library paths and toolkit folders


def toolkit_change_undefs(bdir: Path, defs) -> list:
    """#5717: FindCUDAToolkit keeps the library paths of the toolkit a folder was first configured with (CUDA_cudart_LIBRARY
    and about 60 more); a new -DCUDAToolkit_ROOT does not search them again, so after a CUDA update that removed the old
    toolkit, ninja stopped on the old libcudart.so.  When the toolkit changed - another CUDAToolkit_ROOT than the cached one,
    or a cached CUDA path that is gone - the configure drops those entries (-U, before the new -D) and CMake detects the CUDA
    compiler again; the compiled objects stay, so only what changed is rebuilt.  [] for an unchanged or a new folder."""
    cache = cmake_cache_entries(bdir)
    if not cache:
        return []
    want = next((str(d).split("=", 1)[1] for d in defs if str(d).startswith("-DCUDAToolkit_ROOT=")), None)
    had = cache.get("CUDAToolkit_ROOT")
    moved = bool(want and had) and Path(had) != Path(want)
    gone = any(not Path(part).exists()
               for name, value in cache.items() if name.startswith(("CUDA_", "CUDAToolkit_"))
               for part in value.split(";")
               if part and not part.endswith("-NOTFOUND") and Path(part).is_absolute())
    if not (moved or gone):
        return []
    for f in (Path(bdir) / "CMakeFiles").glob("*/CMakeCUDACompiler.cmake"):
        f.unlink(missing_ok=True)
    return [f"-U{g}" for g in CUDA_CACHE_GLOBS]


def cuda_compiler_change(bdir, defs) -> list:
    """The definitions with a cached CUDA compiler's change made safe.  When -DCMAKE_CUDA_COMPILER differs from the one a
    build folder was configured with, CMake deletes the cache and configures again with that variable alone: the
    -DCMAKE_MAKE_PROGRAM (Ninja) and every other definition of the command are lost, and the configure stops with "unable
    to find a build program corresponding to Ninja" and "CMAKE_C_COMPILER not set" (the DGX Spark, 2026-12-10: the
    image encoder configured with /usr/local/cuda-13.0/bin/nvcc, then a shell whose PATH found /usr/local/cuda/bin/nvcc,
    the same file through a link).  The same compiler under another path keeps the cached path; another compiler: the
    folder's cache is deleted here first, so the configure takes every definition (the compiled objects stay)."""
    cache = cmake_cache_entries(bdir)
    had = cache.get("CMAKE_CUDA_COMPILER")
    i = next((k for k, d in enumerate(defs) if str(d).startswith("-DCMAKE_CUDA_COMPILER=")), None)
    if not had or i is None:
        return list(defs)
    want = str(defs[i]).split("=", 1)[1]
    if want == had:
        return list(defs)
    try:
        same = Path(want).resolve() == Path(had).resolve()
    except OSError:
        same = False
    out = list(defs)
    if same:
        out[i] = f"-DCMAKE_CUDA_COMPILER={had}"
        return out
    (Path(bdir) / "CMakeCache.txt").unlink(missing_ok=True)
    for f in (Path(bdir) / "CMakeFiles").glob("*/CMakeCUDACompiler.cmake"):
        f.unlink(missing_ok=True)
    say(f"  (the CUDA compiler changed from {had} to {want}: {Path(bdir).name} is configured afresh)")
    return out


def need_source(path) -> None:
    """A compile here needs the engine's source: an unpacked release has none (release/lean.py)."""
    if not Path(path).exists():
        fail("this needs MoMoE's engines compiled here, and a ready-made release has no source to compile them from",
             "this card or setting needs MoMoE installed from source: git clone https://github.com/aflin/momoe.git, "
             "then ./momoe setup in it (README.md, Install, From source)")


def cmake_build(src, bdir, target, defs, vcvars, bat_name):
    need_source(Path(src) / "CMakeLists.txt")
    defs = cuda_compiler_change(bdir, defs)            # Momoe: before the cache is read for anything else
    cmake, ninja = find_tool("cmake"), find_tool("ninja")
    if cmake is None or ninja is None:
        fail("cmake / ninja not found after installing them", "run: .venv python -m pip install cmake ninja")
    conf = [cmake, "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}", "-S", str(src), "-B", str(bdir),
            *toolkit_change_undefs(bdir, defs), "-DCMAKE_BUILD_TYPE=Release", *defs]
    build = [cmake, "--build", str(bdir), "--target", target, "-j", str(max(2, (os.cpu_count() or 4) // 2))]
    # A failed build is tried once more: CUDA 13.0's ptxas now and then fails to parse a PTX file it just wrote, and
    # the same command then gets past it (issue #45); a second attempt only compiles what is still missing.
    if WIN:
        if vcvars is None:                             # #881: the build needs MSVC's environment
            fail("the Visual Studio C++ build tools were not found",
                 "install them (Visual Studio 2019 or 2022, workload 'Desktop development with C++') and run setup again")
        bat = ROOT / bat_name
        q = lambda c: " ".join(f'"{x}"' if " " in str(x) else str(x) for x in c)  # noqa: E731
        bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{q(conf)} || exit /b 1\r\n{q(build)} && exit /b 0\r\n'
                       f'echo   (the build stopped - trying it once more)\r\n{q(build)} || exit /b 1\r\n',
                       encoding="utf-8")
        run(["cmd", "/c", str(bat)])
    else:
        run(conf)
        if run(build, check=False).returncode != 0:
            say("  (the build stopped - trying it once more)")
            run(build)


ENGINE_SOURCES = ("CMakeLists.txt", "cmake", "src", "include", "third_party/ggml")
# Momoe: Qwen4-35B-A3B's engine - upstream Strata 0.2.27's engine source (engine-q4/, its README), compiled at the
# model's shape (q4_lite) into engine/momoe-q4.  Its own ggml and gguf-py (engine-q4/third_party); its conversion tools
# in engine-q4/tools.  Built only when Qwen4 is installed on a separate NVIDIA card.
Q4_SOURCES = ("engine-q4",)
Q4_EXE = "momoe-q4.exe" if WIN else "momoe-q4"
Q4_STAMP = "BUILD-q4.json"


def release_cuda_archs(archs) -> str:
    """CMAKE_CUDA_ARCHITECTURES: the cards' numbers; in a release build (the oven, STRATA_RELEASE_BUILD) the list
    MOMOE_RELEASE_ARCHS gives, as it is - real code for each card and PTX for the newest (75-real;...;120-virtual,
    rampart-langtools' lists: design/binary-releases.md)."""
    given = os.environ.get("MOMOE_RELEASE_ARCHS", "")
    return given if RELEASE_BUILD and given else ";".join(str(x) for x in archs)


def release_arch_numbers(given: str) -> list:
    """The card numbers of an architecture list with CMake's suffixes (89-real, 120-virtual -> 89, 120)."""
    return sorted({int(str(x).split("-")[0]) for x in str(given).split(";") if str(x).strip()})


def build_q4_engine(archs, yes=True, toolkit=13) -> Path:
    """engine/momoe-q4 from engine-q4/ for these CUDA architectures; compiled when missing, when its source changed or
    when a card it has no code for is added."""
    eng = engine_dir(13)
    eng.mkdir(exist_ok=True)
    stamp = eng / Q4_STAMP
    meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    src = source_hash(Q4_SOURCES)
    archs = sorted({int(x) for x in archs} | {int(x) for x in meta.get("archs", [])})
    if (eng / Q4_EXE).exists() and meta.get("src") == src and set(archs) <= set(meta.get("archs", [])):
        return eng / Q4_EXE
    nvcc, vcvars = install_build_tools({"arch": archs[-1], "archs": archs, "toolkit": toolkit}, yes)
    if not nvcc:
        fail("no CUDA toolkit to compile Qwen4's engine", "install the NVIDIA CUDA toolkit and run setup again")
    say("  Compiling Qwen4's engine (engine-q4, 10-20 minutes, once) ...")
    bdir = ROOT / "build-q4"
    cmake_build(ROOT / "engine-q4", bdir, "strata",
                ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_GEOMETRY=q4_lite",
                 "-DSTRATA_BUILD_INKLING=OFF", "-DSTRATA_BUILD_INKLING2=OFF", "-DSTRATA_BUILD_LING32=OFF",
                 f"-DCMAKE_CUDA_ARCHITECTURES={release_cuda_archs(archs)}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                 *toolkit_root_defs(nvcc), *host_compiler_defs(True)],
                vcvars, "build-q4.bat")
    shutil.copy2(bdir / ("strata.exe" if WIN else "strata"), eng / Q4_EXE)
    bindir = Path(nvcc).parent                         # (the toolkit's runtime folders, as build_dsv41_engine records)
    dirs = [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()]
    stamp.write_text(json.dumps({"src": src, "archs": archs, "source": "local", "cuda_dirs": dirs}, indent=1),
                     encoding="utf-8")
    ok(f"Qwen4's engine: {eng / Q4_EXE}")
    return eng / Q4_EXE


def qwen4_old_engine_note(cfg: dict, found=None) -> str | None:
    """Momoe: a Qwen4-35B-A3B config made before Qwen4 got its own engine on a PC still runs momoe-cuda: the note a
    start prints (None: not such a config, pictures on, or no separate NVIDIA card here, as on the Spark)."""
    if not str(cfg.get("model_name") or "").startswith("qwen4-35b") or Path(str(cfg.get("exe"))).name not in ("momoe-cuda", "momoe-cuda.exe") \
            or cfg.get("vision") or sys.platform != "linux":
        return None
    try:
        cards = gpus() if found is None else found
    except Exception:
        return None
    want = cfg.get("gpu")
    want = want if isinstance(want, list) else [want] if want is not None else None
    if not any(not g.get("unified") and (want is None or g.get("index") in want) for g in cards):
        return None
    tag = str(cfg.get("setup_tag") or "")
    size = tag[len("qwen4-35b-"):] if tag.lower().startswith("qwen4-35b-") else ""
    return ("This Qwen4 config runs on the older engine. On a PC with an NVIDIA card Qwen4 now has its own engine, about "
            "75% faster (measured on an RTX 4070 Ti: 94 against 53 tok/s). To switch, run setup for it again: "
            f"./momoe setup --family qwen4{' --model ' + size if size else ''}  (it keeps the download; about 25 GB more "
            "disk)")


def update_q4_engine() -> None:
    """Before a start / in --update: Qwen4's engine compiled again when engine-q4/ changed (a git pull); a failure keeps
    the installed one."""
    stamp = engine_dir(13) / Q4_STAMP
    if not stamp.exists() or not (engine_dir(13) / Q4_EXE).exists():
        return
    meta = json.loads(stamp.read_text(encoding="utf-8"))
    if meta.get("src") == source_hash(Q4_SOURCES):
        return
    try:
        build_q4_engine(meta.get("archs") or [], yes=True)
    except (Exception, SystemExit) as e:
        warn(f"could not compile Qwen4's engine again{'' if isinstance(e, SystemExit) else f' ({e})'}: the installed one runs")


# Momoe: what setup prepares for Qwen4 on engine-q4 carries a stamp (upstream Strata 909e30c3f, 8a25bfefd, 611dcf068): the
# tool that made it, the version of that tool's output, and the source it was made from (size and a SHA-256 of its first
# and last MiB: another GGUF differs in its header and its size).  It is made again when the source is another file or
# the tool's output version is raised.  Raise a tool's number here in the commit that changes what it writes (an
# engine-q4 update that leaves the output alone keeps it, so no 24 GB file is written again for nothing).
Q4_PREP_VERSIONS = {"qwen4_split_gguf": 1, "iq_pack": 1, "qwen4_mtp_rt": 1}


def prep_identity(src: Path) -> dict:
    """A source file's identity for a prepared file's stamp: its size and a SHA-256 of its first and last MiB."""
    size = src.stat().st_size
    h = hashlib.sha256()
    with open(src, "rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(size - (1 << 20))
            h.update(f.read(1 << 20))
    return {"name": src.name, "size": size, "edges_sha256": h.hexdigest()}


def prep_stamp_path(made: Path) -> Path:
    """Where a prepared file's stamp is: <file>.prepared.json beside a file, .prepared-<tool>.json in a folder."""
    return made.with_name(made.name + ".prepared.json") if not made.is_dir() else made / ".prepared.json"


def prep_write_stamp(stamp: Path, tool: str, src: Path) -> None:
    stamp.write_text(json.dumps({"tool": tool, "version": Q4_PREP_VERSIONS[tool], "source": prep_identity(src),
                                 "made": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n", encoding="utf-8")


def prep_current(stamp: Path, tool: str, src: Path) -> bool:
    """Is a prepared file (that is there) current for this source and tool?  One made before stamps (none beside it) is
    taken as it is, once, and stamped now, as setup took it before.  Another source, or an older output version: no."""
    try:
        st = json.loads(stamp.read_text(encoding="utf-8"))
    except FileNotFoundError:
        prep_write_stamp(stamp, tool, src)
        return True
    except (OSError, ValueError):
        return False
    return (st.get("tool") == tool and int(st.get("version") or 0) >= Q4_PREP_VERSIONS[tool]
            and st.get("source") == prep_identity(src))


Q4_MTP_DIR = "mtp-rt-blk40"                       # the draft layer packed for engine-q4, in the model's pack folder


def qwen4_mtp_prepare(first: Path, pack: Path) -> Path | None:
    """Qwen4-35B-A3B's own draft layer (blk.40 of the first file) packed for engine-q4's drafting, once, with the
    draft layer's token subset (engine-q4/data/draft_vocab.bin): upstream's tools/qwen4_mtp_rt.py --experts native,
    about 0.6 GB, a second.  None: it could not be made (the config then runs without drafting)."""
    mtp = pack / Q4_MTP_DIR
    if (mtp / "draft_vocab.bin").exists():
        if prep_current(mtp / ".prepared.json", "qwen4_mtp_rt", first):
            return mtp
        say("  Qwen4's draft layer was packed from another model file or an older tool: packing it again ...")
    tmp = pack / (Q4_MTP_DIR + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        run([sys.executable, str(ROOT / "engine-q4" / "tools" / "qwen4_mtp_rt.py"), "--gguf", str(first), "--out", str(tmp),
             "--experts", "native"], quiet=True)
        shutil.copyfile(ROOT / "engine-q4" / "data" / "draft_vocab.bin", tmp / "draft_vocab.bin")
        prep_write_stamp(tmp / ".prepared.json", "qwen4_mtp_rt", first)
    except (Exception, SystemExit) as e:
        warn(f"Qwen4's draft layer could not be packed{'' if isinstance(e, SystemExit) else f' ({e})'}: no drafting")
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    shutil.rmtree(mtp, ignore_errors=True)
    os.replace(tmp, mtp)
    return mtp


def qwen4_draft_args(mtp: Path) -> list:
    """engine-q4's drafting with the packed draft layer.  Measured on an RTX 4070 Ti (32K, the server's benchmark,
    2026-12-08; --spec 3, upstream's default for Qwen4): writing +24-45% (UD-Q4_K_XL chat 94.7 -> 117.1, agent
    103.3 -> 137.4; UD-IQ3_XXS 114.5 -> 158.5, 122.9 -> 178.8), prompts 0-3% slower."""
    return ["--mtp", str(mtp), "--spec", "3", "--spec-min-p", "0.5"]


Q4_ARENA_ENV = "STRATA_NATIVE_DENSE_ARENA"


def qwen4_arena(cfg: dict) -> bool:
    """engine-q4 with its dense projections in one VRAM slab (upstream Strata c3ae105ee: STRATA_NATIVE_DENSE_ARENA=1, the
    allocation granules back to the expert cache).  Measured on an RTX 4070 Ti (UD-Q4_K_XL, 32K, drafting, engine-q4
    0.2.33, 2026-12-16): 3,196 -> 3,486 cached experts, chat 113.7 / 116.5 -> 119.2 tok/s, 16K prompt 4,536 / 4,512 ->
    4,617, agent and 4K level; the same results (the quality text set: the same top token at all 4,995 positions, KL 0).
    Set on a one-card engine-q4 config that does not name it already (a config's own value, 0 included, stays), once.
    True when it was added."""
    env = cfg.get("env") or {}
    if Path(str(cfg.get("exe") or "")).name != Q4_EXE or isinstance(cfg.get("gpu"), list) or Q4_ARENA_ENV in env:
        return False
    cfg["env"] = {**env, Q4_ARENA_ENV: "1"}
    return True


def qwen4_draft_upgrade(cfg: dict) -> bool:
    """A Qwen4 config on engine-q4 written before its drafting (--spec 2, no --mtp): the draft layer packed and its
    arguments in place, once.  Not a config that turned drafting off ("draft": "off"), nor one on two cards (not
    measured there)."""
    a = cfg.get("args") or []
    if Path(str(cfg.get("exe") or "")).name != Q4_EXE or "--mtp" in a or "--spec" not in a or cfg.get("draft") == "off" \
            or isinstance(cfg.get("gpu"), list):
        return False
    src = qwen4_config_sources(cfg)
    if src is None:
        return False
    first, pack = src
    qwen4_strata_prepare(first, pack, quiet=True)
    mtp = qwen4_mtp_prepare(first, pack)
    if mtp is None:
        return False
    i = a.index("--spec")
    a[i:i + 2] = qwen4_draft_args(mtp)
    ok("Qwen4: drafting with its own draft layer (about 25-45% faster writing): " + str(mtp))
    return True


def qwen4_config_sources(cfg: dict):
    """(the model's first file, the pack folder) of a Qwen4 config on engine-q4, or None."""
    a = cfg.get("args") or []
    if Path(str(cfg.get("exe") or "")).name != Q4_EXE or "--pack" not in a or "--ple-gguf" not in a:
        return None
    first = Path(a[a.index("--ple-gguf") + 1].replace("-00002-of-00002.gguf", "-00001-of-00002.gguf"))
    return (first, Path(a[a.index("--pack") + 1])) if first.exists() else None


def qwen4_prepared_check(cfg: dict) -> None:
    """At a start or an update: a Qwen4 config's trunk view, pack and draft layer are made again when the model file or
    the tool behind them changed (cheap when they are current: two MiB read from each file)."""
    src = qwen4_config_sources(cfg)
    if src is None:
        return
    first, pack = src
    try:
        qwen4_strata_prepare(first, pack, quiet=True)
        if "--mtp" in (cfg.get("args") or []):
            qwen4_mtp_prepare(first, pack)
    except (OSError, SystemExit) as e:
        warn(f"Qwen4's prepared files could not be checked ({e}): starting with them as they are")


def qwen4_strata_prepare(first: Path, pack: Path, quiet: bool = False) -> tuple[Path, Path]:
    """Qwen4-35B-A3B on Strata's engine, from Unsloth's GGUF (upstream's recipe and tools, engine-q4/tools): the
    40-block trunk view of the first file (byte-exact slices of its tensors; ~24 GB beside it), the pack (its small
    tensors in the engine's 16-bit form) and the neutral 40 x 256 expert profile.  Each made once.  Returns
    (trunk, profile)."""
    tools = ROOT / "engine-q4" / "tools"
    # beside the model; with --leave-model-folder and a folder setup does not own, in the pack's folder (a 12-24 GB
    # .gguf in an app's model folder would be listed there as a model)
    trunk = (pack if left_alone(first) else first.parent) / "qwen4-35b-a3b-trunk40.gguf"
    trunk.parent.mkdir(parents=True, exist_ok=True)
    trunk_stamp = prep_stamp_path(trunk)
    fresh = trunk.exists() and trunk.stat().st_size > 0 and prep_current(trunk_stamp, "qwen4_split_gguf", first)
    if not fresh:
        say("  Writing the model's trunk view for Qwen4's engine (" + ("again: it was made from another model file "
            "or by an older tool" if trunk.exists() else "one time") + ", 12-24 GB beside the model) ...")
        tmp = trunk.with_name(trunk.name + ".tmp")
        run([sys.executable, str(tools / "qwen4_split_gguf.py"), "--gguf", str(first), "--out", str(tmp)], quiet=True)
        os.replace(tmp, trunk)
        prep_write_stamp(trunk_stamp, "qwen4_split_gguf", first)
    # the pack follows its trunk view (iq_pack reads the trunk); it shares its folder with the profile and the draft
    # layer, so a stale pack is written to a folder of its own and its files moved over the old ones
    pack_stamp = pack / ".prepared-pack.json"
    if not (pack / "index.txt").exists() or not prep_current(pack_stamp, "iq_pack", trunk):
        tmp = pack.with_name(pack.name + ".pack-tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        if (pack / "tokenizer").is_dir():              # setup's own tokenizer (iq_pack makes one only where there is none)
            shutil.copytree(pack / "tokenizer", tmp / "tokenizer")
        try:
            run([sys.executable, str(tools / "iq_pack.py"), "--gguf", str(trunk), "--out", str(tmp), "--compat-bf16"],
                quiet=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)     # the pack before stays as it was
            raise
        pack.mkdir(parents=True, exist_ok=True)
        for item in tmp.iterdir():
            dst = pack / item.name
            if item.name == "tokenizer" and dst.is_dir():
                continue                               # setup's own, left as it is
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            os.replace(item, dst)
        shutil.rmtree(tmp, ignore_errors=True)
        prep_write_stamp(pack_stamp, "iq_pack", trunk)
    profile = pack / "expert-profile-40x256.bin"
    if not profile.exists():
        run([sys.executable, str(tools / "make_profile.py"), "--no-base", "--n-layer", "40", "--n-expert", "256",
             "--out", str(profile)], quiet=True)
    if not quiet:
        ok(f"prepared for Qwen4's engine: {trunk.name}, the pack and its expert profile")
    return trunk, profile
VISION_SOURCES = ("tools/vision",)


def source_hash(parts) -> str:
    """A fingerprint of the files a compiled engine is built from, kept in engine/BUILD.json: when a `git pull`
    changes them, the engine is compiled again (issue #31).  An unpacked release leaves the engines' sources out: its
    RELEASE.json holds their hashes (release/lean.py), taken from the tree it was built from."""
    recorded = release_info().get("sources") or {}
    if "|".join(parts) in recorded:
        return recorded["|".join(parts)]
    h = hashlib.sha256(LLAMA_CPP_COMMIT.encode())
    for part in parts:
        base = ROOT / part
        # Momoe: not Python's caches (git ignores them): setup runs engine-q4's tools to prepare Qwen4, and their
        # __pycache__ made the next start compile engine-q4 again (10-20 minutes, and an unpacked release's too)
        for f in [base] if base.is_file() else sorted(x for x in base.rglob("*") if x.is_file()
                                                      and "__pycache__" not in x.parts and x.suffix != ".pyc"):
            h.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def isa_floor_defs(floor: str, bdir: Path, meta: dict) -> list:
    """The experimental older-CPU build's CMake definition (STRATA_ISA_FLOOR, CMakeLists.txt), none for the normal
    build.  A build folder configured for another floor is configured afresh: ggml's CPU options are cached there."""
    if (meta.get("isa_floor") or "") != floor and (bdir / "CMakeCache.txt").exists():
        (bdir / "CMakeCache.txt").unlink()
    return [f"-DSTRATA_ISA_FLOOR={floor}"] if floor else []


def host_compiler_defs(cuda: bool) -> list:
    """CC / CXX / CUDAHOSTCXX pick the host compilers of a build - as -D definitions, so an existing build folder
    takes them too (the environment reaches CMake only on a folder's first configure, which is why CXX=g++-14 alone
    could die at the last step, #1645).  CUDAHOSTCXX is nvcc's host compiler (-ccbin); it defaults to CXX, as
    CMake's does.  `cuda`: the project compiles CUDA (the host-compiler definition means nothing to a C++-only
    one)."""
    cc = os.environ.get("CC", "").strip()
    cxx = os.environ.get("CXX", "").strip()
    hostcxx = os.environ.get("CUDAHOSTCXX", "").strip() or cxx
    return ([f"-DCMAKE_C_COMPILER={cc}"] if cc else []) + \
           ([f"-DCMAKE_CXX_COMPILER={cxx}"] if cxx else []) + \
           ([f"-DCMAKE_CUDA_HOST_COMPILER={hostcxx}"] if cuda and hostcxx else [])


def toolkit_root_defs(nvcc) -> list:
    """CUDAToolkit_ROOT for the toolkit whose nvcc builds the engine.  Without it CMake can take cudart and cuBLAS from
    another toolkit: with STRATA_NVCC=/opt/cuda-13.0/bin/nvcc on Ubuntu 24.04 that also has the distribution's CUDA
    12.0 (nvidia-cuda-toolkit), the engine was compiled with the 13.0 headers but linked libcudart.so.12 from
    /usr/lib/x86_64-linux-gnu.  The distribution's own nvcc (/usr/bin) keeps CMake's search as before."""
    root = Path(nvcc).resolve().parent.parent
    return [] if root == Path("/usr") else [f"-DCUDAToolkit_ROOT={root}"]


def engine_defs(archs, toolkit=13) -> list:
    """Extra CMake definitions for the engine: the experimental Pascal/Volta build (#295) for cards below sm_75, and
    for every CUDA 12 engine (it admits the older cards)."""
    return ["-DSTRATA_EXPERIMENTAL_SM60=ON"] if min(int(x) for x in archs) < 75 or int(toolkit) == 12 else []


def build_engine(gpu, vision, yes, llama, toolkit=None, more=False) -> Path:
    """Compile the engine (and, for images, the encoder) for this GPU; the results go to engine/.  A compiled
    engine whose source files changed since (a `git pull`) is compiled again: only the changed files, a few minutes.
    toolkit 12 (default: 12 for a card older than CUDA 13 supports): the experimental CUDA 12 engine, in
    engine-cuda12/ with its own build folders."""
    if toolkit is None:
        toolkit = 12 if min(int(x) for x in gpu.get("archs", [gpu["arch"]])) < CUDA13_MIN_ARCH else 13
    t12 = int(toolkit) == 12
    eng = engine_dir(toolkit)
    eng.mkdir(exist_ok=True)
    stamp = eng / "BUILD.json"
    meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    want_vision = vision != "none"
    local = meta.get("source") == "local"
    src, vsrc = source_hash(ENGINE_SOURCES), source_hash(VISION_SOURCES)
    archs = sorted({int(x) for x in gpu.get("archs", [gpu["arch"]])})    # every card the model runs on
    built = {int(x) for x in meta.get("archs", [])}
    # a card the engine has no code for (a GPU added with --gpus, #128) needs a compile even when the source is the
    # same; the compile keeps the generations it was built for
    new_arch = local and not set(archs) <= built
    floor = cpu_floor(cpu_info()[1])                     # "" on an AVX2 CPU: the normal engine
    # more: a MORE_SIZES file - an engine of this source without its formats (compiled in a build folder configured
    # when the Q6_K experts were off by default) is compiled again, now with them named
    engine_ok = local and (eng / EXE).exists() and meta.get("src") == src and not new_arch and \
        (meta.get("isa_floor") or "") == floor and not stale_binary(eng / EXE) and (not more or engine_runs_more(eng))
    vision_ok = not want_vision or ((eng / VEXE).exists() and (not local or meta.get("vision_src") == vsrc))
    if engine_ok and vision_ok:
        if meta.get("release"):                        # the release's engine: its CUDA runtime, found or installed here
            release_cuda_dirs(yes)
        ok("engine already built for this PC")
        return eng
    if local:
        archs = sorted(built | set(archs))
    nvcc, vcvars = install_build_tools({**gpu, "archs": archs, "toolkit": toolkit}, yes)
    cuda_archs = release_cuda_archs(archs)
    bdir, vdir = (ROOT / "build-cuda12", ROOT / "build-vision-cuda12") if t12 else (ROOT / "build", ROOT / "build-vision")
    if not engine_ok:
        say("  Compiling the engine for " + ", ".join(f"sm_{x}" for x in archs) + " (a card it had no code for; "
            "10-20 minutes, once) ..." if new_arch else
            "  The engine's source changed: compiling it again (only what changed, a few minutes) ..."
            if local and (eng / EXE).exists() else "  Compiling the Momoe engine for your GPU (10-20 minutes, once) ...")
        cmake_build(ROOT, bdir, "strata",
                    # STRATA_Q6K_EXPERTS and STRATA_MMQ_KQUANTS named: a build folder configured when they were off by
                    # default keeps them off (#2515)
                    ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_MMQ_KQUANTS=ON",
                     f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
                     f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc), f"-DSTRATA_GGML_DIR={llama}",
                     *host_compiler_defs(True), *engine_defs(archs, toolkit),
                     *isa_floor_defs(floor, bdir, meta), *(["-DSTRATA_PORTABLE=ON"] if RELEASE_BUILD else [])],
                    vcvars, "build-strata-cuda12.bat" if t12 else "build-strata.bat")
        if stale_binary(bdir / EXE):                      # #2054: the stamp below is written only for a binary of this source
            fail(f"the engine build finished without a new engine ({EXE} is version {binary_engine_version(bdir / EXE)}, "
                 f"this source is {source_version()}): the installed engine and its stamp are left as they were",
                 "the build folder " + str(bdir) + " may be configured for something else: delete it and run this again")
        shutil.copy2(bdir / EXE, eng / EXE)
        if (bdir / KQ_LIB).exists():                      # built with it (Phase 1): it goes next to the engine
            shutil.copy2(bdir / KQ_LIB, eng / KQ_LIB)
        elif (eng / KQ_LIB).exists():                     # an older one of another build would only be refused
            (eng / KQ_LIB).unlink()
    if not vision_ok:
        say("  Compiling the image encoder" + (" with CUDA (10-20 minutes, once) ..." if vision == "gpu" else " ..."))
        defs = [f"-DLLAMA_DIR={llama}", f"-DSTRATA_VISION_CUDA={'ON' if vision == 'gpu' else 'OFF'}",
                f"-DSTRATA_PORTABLE={'ON' if RELEASE_BUILD else 'OFF'}", *host_compiler_defs(vision == "gpu")]   # native, like the engine (the release: any AVX2 CPU)
        if vision == "gpu":
            defs += [f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                     *toolkit_root_defs(nvcc)]
        cmake_build(ROOT / "tools" / "vision", vdir, "strata-vision", defs, vcvars,
                    "build-vision-cuda12.bat" if t12 else "build-vision.bat")
        shutil.copy2(vdir / "bin" / VEXE, eng / VEXE)
    bindir = Path(nvcc).parent                            # the toolkit's own libraries (bin, bin/x64, lib64)
    dirs = [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()]
    stamp.write_text(json.dumps({"source": "local", "version": source_version(), "archs": archs,
                                 "vision": vision, **({"toolkit": 12} if t12 else {}),
                                 "cuda_dirs": dirs, "src": src, "vision_src": vsrc if want_vision else None,
                                 **({"isa_floor": floor} if floor else {})}, indent=1))
    ok(f"engine compiled: {eng / EXE}")
    return eng


# ------------------------------------------------------------------------------------------------ the data folder
# The model files - the GGUFs, the prepared packs and the MTP layer, 20-120 GB - live in a data folder.  Momoe's default
# is its own folder (models/, packs/, mtp/, ignored by git: a git pull keeps them); --data-dir picks another, kept in a
# small per-user file (~/.config/momoe) with the Momoe folders this user ran, so every Momoe folder finds the same files.
# Strata's data folder and settings are its own: Momoe neither reads nor moves them.
DATA_ITEMS = ("models", "packs", "mtp")


LOW_RAM_HEADROOM_GB = 10   # RAM beside the experts (GiB, as ram_gb() counts): the OS, the engine's other buffers, the server
RESIDENT_ENGINE = (0, 1, 30)   # the first engine with --resident-experts (the low-RAM mode's resident variant)
RESIDENT_SPLIT_ENGINE = (0, 1, 40)   # #642: the first engine that runs it on a layer split


def resident_split() -> bool:
    """#642: the engine setup requires runs the low-RAM mode's resident variant on a layer split - each card's cache
    holds the most-used experts of its own layers, and the RAM copy leaves out what any card holds.  Before it, a
    resident config on several GPUs read those experts through the OS file cache (#364 #384)."""
    return MIN_ENGINE >= RESIDENT_SPLIT_ENGINE


def low_ram_needed(model, ram) -> bool:
    """The model's experts do not fit this PC's RAM with room left for the rest: they are then mapped from the pack's
    experts.bin instead of copied into RAM (the low-RAM mode)."""
    return ram_short_of_arena(ram, MODELS[model]["arena_gb"])


def ram_short_of_arena(ram_gib, arena_gb, headroom_gib=LOW_RAM_HEADROOM_GB) -> bool:
    """True when `ram_gib` (GiB, as ram_gb() returns it) is less than an expert arena of `arena_gb` (GB of 10^9
    bytes, as MODELS gives it) plus the headroom (GiB): both sides counted in GiB."""
    return ram_gib < arena_gb * 1e9 / 2**30 + headroom_gib


#: The draft layer (MTP) takes about 1 GB of graphics memory: its 786 MiB of files plus the draft head's ~218 MiB
#: (phaseA-tests/notes-021-settings.md).  It comes out of the expert cache, so every fit check counts it while MTP is on.
MTP_VRAM_GB = 1.0


def low_ram_gpu_gb(model, vram_gb, ctx=32768, kv="int8", mtp=True) -> float:
    """About how many GB of the model's experts the GPU's cache holds: its VRAM minus ~5 GB for the dense weights,
    buffers and a 32K context's KV cache, minus the KV cache of a longer context (in VRAM in the low-RAM mode: its RAM
    has no room for KV streaming), minus ~1 GB for the draft layer (MTP) when it is on."""
    kv_tok = 13 * KV_CELL_BYTES.get(kv, 1056)           # bytes per context token: 12 QSA layers + the draft layer
    longer = max(0, ctx - 32768) * kv_tok / 1e9
    return max(0.0, min(MODELS[model]["arena_gb"], vram_gb - 5 - (MTP_VRAM_GB if mtp else 0.0) - longer))


def low_ram_gpu_share(model, vram_gb, ctx=32768, kv="int8", mtp=True) -> float:
    """About how much of the model's experts the GPU holds."""
    return low_ram_gpu_gb(model, vram_gb, ctx, kv, mtp) / MODELS[model]["arena_gb"]


def low_ram_resident(model, ram, vram_gb, ctx=32768, kv="int8", mtp=True) -> bool:
    """In the low-RAM mode: the experts the GPU does not hold fit the RAM with the usual room beside them, so they are
    copied into RAM once (the resident variant, `--resident-experts`) instead of being read through the OS file cache
    (plain `--mmap-experts`, which a PC this short of RAM keeps re-reading from the SSD)."""
    rest = MODELS[model]["arena_gb"] - low_ram_gpu_gb(model, vram_gb, ctx, kv, mtp)
    return ram >= rest + LOW_RAM_HEADROOM_GB


def low_ram_fits(model, ram, vram_gb, mtp=True) -> bool:
    """In the low-RAM mode: the experts the GPU does not hold fit the RAM left beside the rest (as file cache)."""
    arena = MODELS[model]["arena_gb"]
    return ram - 6 + max(0.0, vram_gb - 5 - (MTP_VRAM_GB if mtp else 0.0)) >= arena


def low_ram_wanted(model, ram, choice="auto") -> bool:
    """Does setup put this model in the low-RAM mode on this PC: its experts do not fit the RAM with the usual room
    beside them (`low_ram_needed`), or the user asked for it.  Unsloth's 4-bit file is not the low-RAM mode at all:
    it always reads part of its experts from the files, through its RAM budget.  Step 5 applies exactly this answer,
    and the launcher's preset diff asks it too - so a preset that says "auto" is compared with what auto decides,
    not with the word."""
    if MODELS[model].get("budget"):
        return False
    return choice in ("on", "resident", "mmap") or (choice == "auto" and low_ram_needed(model, ram))


def kv_streaming_ram_gb(ctx, kv) -> float:
    """The RAM a streamed KV cache takes: ~13.7 KB per context token with 8-bit KV (1.7 GB at 128K), 10.6 KB with
    K8V4, 7.5 KB with 4-bit - 12 QSA layers + the draft layer."""
    return ctx * (13 * KV_CELL_BYTES.get(kv, 1056)) / 1e9


def kv_streaming_wanted(model, ctx, kv, ram, choice="auto") -> bool:
    """Will setup stream this model's KV cache on this PC: from 64K up, when the RAM holds the cache beside the
    model's experts (+1 GB); `--kv-streaming on|off` overrides the RAM test (the owner's rule), and WSL never
    streams.  Step 7 writes `--kv-resident` on exactly this answer, and the launcher's preset diff
    asks it too: a config's `--kv-resident` and a preset's "auto" are the same setting when this says yes."""
    if is_wsl() or choice == "off":
        return False
    return ctx >= 65536 and (ram >= MODELS[model]["ram_gb"] + kv_streaming_ram_gb(ctx, kv) + 1 or choice == "on")


def low_ram_one_gpu_why(model, ram, choice, sel=None) -> list[str]:
    """#250: why the low-RAM mode recommends one GPU, with the RAM math that turned it on; #364 #384: and how to use
    all of them (sel: the cards, for the --gpus example)."""
    arena, need = MODELS[model]["arena_gb"], MODELS[model]["arena_gb"] + LOW_RAM_HEADROOM_GB
    if choice == "auto":
        why = [f"Why: {model}'s experts are {arena:.0f} GB and must fit in RAM with ~{LOW_RAM_HEADROOM_GB} GB beside "
               f"them for the OS and the rest: {arena:.0f} + {LOW_RAM_HEADROOM_GB} = {need:.0f} GB, and this PC has "
               f"{ram:.0f} GB.",
               "So setup uses the low-RAM mode: the experts come from the model's file (copied into RAM as far as "
               "it fits), the GPU holds the most-used ones."]
    else:
        why = [f"Why: you chose the low-RAM mode (--low-ram {choice}); without it {model} needs {arena:.0f} + "
               f"{LOW_RAM_HEADROOM_GB} = {need:.0f} GB of RAM, this PC has {ram:.0f} GB."]
    return why + ["Its resident variant (the experts the GPU does not hold copied into RAM once: steady RAM use) runs "
                  "on one GPU: the engine has no layer split for it yet.",
                  f"To use all the GPUs: --gpus {','.join(str(i) for i in sel) if sel else '0,1'} - the experts the "
                  "GPUs do not hold are then read through the OS file cache: faster in two reports (1.3-1.6x, #364 "
                  f"#384), but RAM can fill up to 0 free during long prompts. Or {need:.0f} GB of RAM or more, or a "
                  "smaller size."]


def low_ram_together(a, model, ram, gpu, chosen) -> bool:
    """#364 #384: the low-RAM mode with several GPUs chosen.  One GPU is recommended: the resident variant keeps the
    experts the GPU does not hold in RAM (steady RAM use) and has no layer split.  All the GPUs together read those
    experts through the OS file cache instead (--mmap-experts) - 1.3-1.6x faster in those reports, but RAM can fill
    up to 0 free during long prompts.  An explicit --gpus (or an earlier install's cards) is kept; otherwise asked,
    one GPU by default (--yes: one GPU, as before).  True: all of them."""
    sel = [g["index"] for g in chosen]
    names = " + ".join(gpu_name(g) for g in chosen)
    if a.gpus:
        warn(f"the low-RAM mode on {names}, as you chose (--gpus): the experts the GPUs do not hold are read through "
             "the OS file cache (the resident variant has no layer split yet), and RAM can fill up to 0 free during "
             "long prompts")
        say(f"       One GPU keeps them in RAM (steady RAM use, recommended): --gpu {gpu['index']}")
        if a.low_ram == "resident":
            warn("--low-ram resident has no layer split yet: the experts are read through the OS file cache instead")
        return True
    if a.low_ram != "resident" and not a.yes:
        say()
        for line in low_ram_one_gpu_why(model, ram, a.low_ram, sel):
            say("  " + line)
        say(f"  1) {gpu_name(gpu)} only: the experts it does not hold kept in RAM where they fit   (recommended: "
            "steady RAM use)")
        say(f"  2) {names} together: the experts the GPUs do not hold read through the OS file cache - faster")
        say("     in two reports (1.3-1.6x, #364 #384), but RAM can fill up to 0 free during long prompts")
        if ask("Low-RAM mode: which GPUs?", ["1", "2"], "1", a.yes) == "2":
            ok(f"the low-RAM mode on {names}: the experts read through the OS file cache, as you chose")
            return True
        warn("the low-RAM mode: using " + gpu_name(gpu) + " only")
        return False
    warn("the low-RAM mode: using " + gpu_name(gpu) + " only (recommended)")
    for line in low_ram_one_gpu_why(model, ram, a.low_ram, sel):
        say("       " + line)
    return False


def unsloth_together(a, model, ram, gpu, chosen) -> bool:
    """#498: UD-Q4_K_XL with several GPUs chosen.  Its RAM budget (--resident-budget-gib) has no layer split, so a
    split runs without it: all its experts loaded into RAM from the GGUFs at start, as with the 2-3-bit models - only
    where the RAM holds the GGUF files and 24 GB more (unsloth_split_need_gb; 165 GiB, 2x RTX 3090: 31 -> 64-78
    tok/s).  An explicit --gpus is honoured there; otherwise asked, one GPU by default (--yes: one GPU, as before); an
    explicit --resident-budget-gib keeps one GPU.  #642: the engines from RESIDENT_SPLIT_ENGINE keep the budget on a
    split (the experts no card holds, the hottest by the whole profile), so there the cards go together with it, at
    any RAM: --gpus, or "2" when asked; one GPU stays the recommendation (--yes alone: one GPU, as before).  True: all
    of them."""
    names = " + ".join(gpu_name(g) for g in chosen)
    if resident_split():
        note = "with its RAM budget (each card caches its own layers' experts, the RAM the hottest of the rest; #642)"
        if a.gpus:
            ok(f"{model} on {names}, as you chose (--gpus), {note}")
            return True
        if not a.yes:
            say()
            say(f"  {model} runs with a RAM budget of its experts, on one GPU or on {names} together:")
            say(f"  1) {gpu_name(gpu)} only   (recommended: the tested setup)")
            say(f"  2) {names} together: each card caches the experts of its own layers (#642)")
            if ask(f"{model}: which GPUs?", ["1", "2"], "1", a.yes) == "2":
                ok(f"{model} on {names}, {note}")
                return True
        warn(f"{model} runs on one GPU: using {gpu_name(gpu)} only (--gpus " + ",".join(str(g["index"]) for g in chosen)
             + f" shares it across {names}, with its RAM budget)")
        return False
    need = unsloth_split_need_gb(model)
    if ram < need:
        note = (f"{model} on several GPUs has no RAM budget and needs ~{need:.0f} GB of RAM (its GGUF files and "
                f"{UNSLOTH_RAM_LEFT_GB} GB more), this PC has {ram:.0f}; the estimate is a worst case (#737: a 128 GB PC "
                "ran it)")
        if a.gpus and a.resident_budget_gib is None:    # #737: asked for by name: a question, not a refusal
            confirm_risk(note + ", but it may page or stall here", True, a.yes,
                         f"{model} on several GPUs needs ~{need:.0f} GB of RAM; this PC has {ram:.0f} GB",
                         f"start it on one GPU: --gpus {gpu['index']}", "  Use them together anyway?")
            ok(f"{model} on {names}, as you chose (--gpus), with {ram:.0f} GB of RAM")
            return True
        warn(f"{note} - using {gpu_name(gpu)} only (--gpus " + ",".join(str(g["index"]) for g in chosen) +
             " uses them together anyway)")
        return False
    if a.resident_budget_gib is not None:
        warn(f"--resident-budget-gib has no layer split: {model} runs on one GPU with it - using {gpu_name(gpu)} only "
             f"(leave the budget out to use {names} together)")
        return False
    note = (f"no RAM budget - all of its experts (~{MODELS[model]['arena_gb']:.0f} GB) are loaded into RAM from the "
            f"model files at start, and the files pass through the OS file cache (needs ~{need:.0f} GB of RAM, this "
            f"PC has {ram:.0f})")
    if a.gpus:
        ok(f"{model} on {names}, as you chose (--gpus): {note}")
        return True
    if not a.yes:
        say()
        say(f"  {model} can run on one GPU with a RAM budget of its experts, or on {names} together without one:")
        say(f"  1) {gpu_name(gpu)} only: the most-used experts kept in RAM, the rest read from the SSD   (recommended: "
            "the tested setup)")
        say(f"  2) {names} together: {note};")
        say("     about twice as fast in #498 (2x RTX 3090: 31 -> 64-78 tokens/s)")
        if ask(f"{model}: which GPUs?", ["1", "2"], "1", a.yes) == "2":
            ok(f"{model} on {names}: {note}")
            return True
    warn(f"{model} runs on one GPU: using {gpu_name(gpu)} only (--gpus " + ",".join(str(g["index"]) for g in chosen) +
         f" shares it across {names} without the RAM budget: this PC's RAM holds it)")
    return False


def confirm_risk(msg, explicit, yes, stop, hint=None, question="  Go on anyway?", default="n") -> None:
    """The owner's rule: setup recommends, it never forces.  A choice setup expects to fail or run badly is said
    plainly (msg), then asked (default n; `default` keeps an older question's own default), or with --yes taken as
    consent when it was asked for explicitly (a flag such as --model or --gpus): --yes alone keeps the stop
    (stop, hint).  Returns when it goes on; the caller says what it does."""
    warn(msg)
    if yes and explicit:
        return
    if ask(question, ["y", "n"], default, yes) != "y":
        fail(stop, hint)


def confirm_paging(model, ram, choice, yes, explicit_model=False):
    """The model's experts do not fit this PC's RAM and the low-RAM mode is off.  #125: a warning and a question, not
    a stop - the user may accept paging.  Asked "no" by default, so an unattended --yes install stops here, unless
    the low-RAM mode was turned off explicitly (--low-ram off, #250) or the size was (--model): that is the choice
    already made."""
    need_gb, arena = MODELS[model]["ram_gb"], MODELS[model]["arena_gb"]
    off = choice == "off"
    confirm_risk(f"{model} needs about {need_gb} GB of RAM and this PC has {ram:.0f} GB: its experts alone are "
                 f"{arena:.0f} GB and must stay in RAM, so Windows/Linux will page part of them from disk. Expect it "
                 "to be much slower, and it may not start at all.\n       A smaller size (Q2_0 or IQ2_XS) fits; more "
                 "RAM fixes it.", off or explicit_model, yes,
                 f"{model} needs about {need_gb} GB of RAM; this PC has {ram:.0f} GB",
                 "choose Q2_0 or IQ2_XS, or add RAM" + ("" if off else f"; or --model {model} --yes (or --low-ram off "
                                                                        "--yes) to install it anyway"),
                 "  Install it anyway?", "y" if off else "n")
    warn(f"installing {model} with {ram:.0f} GB of RAM, as you chose" + (" (--low-ram off)" if off else
                                                                          " (--model)" if explicit_model else ""))


def ctx_ram_need(model, ctx, low_ram=False):
    """#406: the RAM (GB) setup estimates for a long context with IQ3_XXS / IQ3_S: their experts + the context's
    8-bit KV cache + 24 GB of room for everything else (the 0.1.29 arithmetic, counted).  None where the context does
    not count against RAM by this rule: the other sizes, and the low-RAM mode (its KV cache stays in VRAM)."""
    if model not in ("IQ3_XXS", "IQ3_S") or low_ram:
        return None
    return MODELS[model]["arena_gb"] + ctx * 13 * 1056 / 1e9 + 24


def ram_ctx(model, ram, low_ram=False) -> int:
    """#406: the longest context the RAM rule recommends: 128K, or longer where the estimate fits this PC's RAM.  It
    is part of the recommended default (the smaller of it and the GPU's rule); a longer choice is kept, with a note.
    The 200K menu step is never the recommendation (#608)."""
    # 204800 (#608) is a menu step between 128K and 256K, never the recommendation: where 256K does not fit, 128K stays
    return max(c for c in CONTEXTS if c <= 131072 or (c != 204800 and (ctx_ram_need(model, c, low_ram) or 0) <= ram))


def settings_path(name="momoe") -> Path:
    """Momoe's own settings (not Strata's: each keeps its own data folder and list of installs, so neither moves the
    other's model files)."""
    if WIN:
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / name.capitalize() / "settings.json"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / name / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(s: dict) -> None:
    try:
        settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings_path().write_text(json.dumps(s, indent=1), encoding="utf-8")
    except OSError as e:
        warn(f"could not save {settings_path()} ({e})")


def has_data(folder: Path) -> bool:
    for d in DATA_ITEMS:
        try:
            if (folder / d).is_dir() and any((folder / d).iterdir()):
                return True
        except OSError:
            pass
    return False


def in_trash(path) -> bool:
    """#3410: True when ``path`` is inside a Trash / Recycle Bin folder (a folder deleted with the file manager is still a
    folder there, and was remembered as an install): ~/.local/share/Trash/files/.., /.Trash-1000/.., ~/.Trash/..,
    $RECYCLE.BIN\\.. (from Strata's strata_control/discovery.py, with #3501: a Windows-shaped path read on Linux)."""
    parts = [x.lower() for p in Path(path).parts for x in str(p).split("\\")]
    for i, x in enumerate(parts):
        if x in (".trash", "$recycle.bin", "recycler", "$recycle.bin.old") or x.startswith(".trash-"):
            return True
        if x == "trash" and i + 1 < len(parts) and parts[i + 1] in ("files", "info", "expunged"):
            return True                                  # the XDG Trash: ~/.local/share/Trash/files
    return False


def other_installs(settings: dict) -> list:
    """Momoe folders besides this one that may hold model files: the ones this user ran before, and momoe* folders
    next to this one (a zip unpacked again lands in e.g. `momoe-main (1)\\momoe-main`).  Not Strata's: its model files
    stay where they are."""
    cands = [Path(p) for p in settings.get("installs", []) if not in_trash(p)]
    # Momoe: the momoe* folders beside this one only on Windows, where an update is a zip unpacked again.  On Linux and
    # macOS a copy of Momoe is a git clone (updated in place: git pull), and a clone or worktree beside it - a test
    # copy, another branch - is not an old copy to take model files from
    for base in dict.fromkeys((ROOT.parent, ROOT.parent.parent) if WIN else ()):
        try:
            for d in base.iterdir():
                if d.is_dir() and d.name.lower().startswith("momoe"):
                    cands.append(d)
                    cands += [c for c in d.iterdir() if c.is_dir() and c.name.lower().startswith("momoe")]
        except OSError:
            pass
    found = []
    for d in cands:
        try:
            d = d.resolve()
            if d != ROOT and d not in found and (d / "setup.py").is_file():
                found.append(d)
        except OSError:
            pass
    return found


def same_drive(a: Path, b: Path) -> bool:
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def move_into(src: Path, dst: Path) -> None:
    """A rename into the data folder (same drive: instant); a folder merges into one already there, keeping what the
    destination has.  Whatever cannot be moved (a file in use) stays where it is."""
    if not dst.exists():
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
            return
        except OSError:
            if not src.is_dir():
                return
            dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir() and dst.is_dir():
        for c in list(src.iterdir()):
            move_into(c, dst / c.name)
        try:
            src.rmdir()
        except OSError:
            pass


def repoint_config(cfg_file: Path, old: Path, new: Path) -> None:
    """A config whose model files moved from `old` to `new` points at them there (each path only if its file is
    now there and no longer at the old place)."""
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return

    def fix(v):
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, str):
            for d in DATA_ITEMS:
                o = str(old / d)
                nv, no = os.path.normcase(v), os.path.normcase(o)   # Windows: C:\ and c:\ are the same place
                if nv == no or nv.startswith(no + os.sep):
                    n = str(new / d) + v[len(o):]
                    if Path(n).exists() and not Path(v).exists():
                        return n
        return v

    new_cfg = fix(cfg)
    if new_cfg != cfg:
        write_config(cfg_file, new_cfg)


def data_folder(requested: str | None) -> tuple:
    """(the data folder, folders on other drives that still hold model files).  Moves the model files of earlier Momoe
    folders on the same drive into the data folder, and points their configs there.  Momoe's default data folder is
    the Momoe folder itself (models/, packs/, mtp/ in it); --data-dir picks another and is remembered."""
    settings = load_settings()
    dest = Path(requested).expanduser().resolve() if requested else \
        Path(settings["data_dir"]) if settings.get("data_dir") else ROOT
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as e:                                # e.g. no write access next to the Strata folder
        warn(f"cannot use {dest} for the model files ({e}): keeping them in {ROOT}")
        dest = ROOT
    elsewhere = []
    # #198: the data folder remembered before (a --data-dir to a new place) is a source too, and so is a Strata-data
    # folder nested in any of them (an install that kept its models one level down)
    sources = [ROOT, *other_installs(settings)]
    own = {ROOT}                                       # (Momoe: the folders whose model files may be moved, below)
    if settings.get("data_dir") and Path(settings["data_dir"]) != dest:
        sources.append(Path(settings["data_dir"]))
        own.add(Path(settings["data_dir"]))
    sources += [f / "Strata-data" for f in list(sources) if (f / "Strata-data") != dest]
    own |= {f / "Strata-data" for f in list(own)}
    seen = set()
    for folder in sources:
        key = os.path.normcase(str(folder))
        if key in seen:
            continue
        seen.add(key)
        if folder == dest or not has_data(folder):
            continue
        if not WIN and folder not in own:
            # Momoe: another install's model files are used where they are, never moved (a test clone set up beside
            # the main one took its models: setup ran in it moved them in); moving stays for this folder and the
            # data folder chosen before (--data-dir), and on Windows for an update unzipped elsewhere
            elsewhere.append(folder)
            continue
        if not same_drive(folder, dest):
            elsewhere.append(folder)                    # another drive: used where it is (no 70 GB copy)
            continue
        # the downloads merge file by file (the same file wherever it came from); a prepared pack or MTP layer moves
        # whole or not at all, so two copies are never mixed
        if (folder / "models").is_dir():
            move_into(folder / "models", dest / "models")
        for item in [*((folder / "packs").glob("*") if (folder / "packs").is_dir() else []), folder / "mtp"]:
            rel = item.relative_to(folder)
            if item.exists() and not (dest / rel).exists():
                move_into(item, dest / rel)
        for d in ("packs",):
            try:
                (folder / d).rmdir()                    # empty now
            except OSError:
                pass
        for c in model_config_files(folder):
            repoint_config(c, folder, dest)
        if has_data(folder):
            elsewhere.append(folder)                    # in use, or a copy the data folder already has
            warn(f"some model files are still in {folder} (in use, or already in {dest})")
        else:
            ok(f"model files from {folder} moved to {dest} (a new copy of Momoe finds them there)")
    installs = [str(ROOT)] + [p for p in settings.get("installs", [])
                              if p != str(ROOT) and Path(p).is_dir() and not in_trash(p)]
    keep = {"data_dir": str(dest)} if requested or settings.get("data_dir") else {}   # the default is not remembered:
    save_settings({**{k: v for k, v in settings.items() if k != "data_dir"}, **keep,   # another Momoe folder uses its own
                   "installs": installs[:20]})
    return dest, elsewhere


def write_config(path: Path, cfg: dict):
    """A run config, written whole or not at all (#459): to a temporary file first, then moved over the old one, so
    a setup stopped half-way (a closed window, a full disk) never leaves an empty strata-*.json behind."""
    path.parent.mkdir(parents=True, exist_ok=True)     # Momoe: config/ on the first setup
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# #629: the run config's keys setup writes itself (and rewrites on every setup run); any other key is the user's - a
# "sampling" or "mcp_servers" block, "allowed_hosts", "cors_origins" - and is kept when setup runs again
SETUP_KEYS = frozenset({"exe", "args", "cwd", "tokenizer", "model_name", "log", "lib_dirs", "port", "backend", "env",
                        "gpu", "gpus_asked", "layer_split", "host", "api_key", "draft_vocab", "vision",
                        "restore_thinking"})                  # (an earlier value kept by write_setup_config itself)
SETUP_ENV = frozenset({"STRATA_INK_DRAFTER", "STRATA_HIPBLASLT_TUNING", "STRATA_ROCBLAS_TUNING", "STRATA_RESIDENT_PIN", "STRATA_NO_ARENA_THP", "STRATA_MMQ_KQ", "STRATA_HC_Q8",
                       "STRATA_ROUTE_TAIL_SKIP"}) | frozenset(GFX1103_SWITCHES) | frozenset(GFX1150_SWITCHES)   # the "env" entries setup writes (the gfx1103 switches are setup's too: a re-run refreshes them, they do not linger)
# 0.1.44 added these three, written for Unsloth's files only (unsloth_default_env).  In any other model's config they are the
# user's own (STRATA_ROUTE_TAIL_SKIP=0 to turn the tail skip off, STRATA_MMQ_KQ=1 ...): a setup run again keeps them there
# (0.1.44 dropped them with the rest of SETUP_ENV).
SETUP_ENV_UNSLOTH = frozenset({"STRATA_MMQ_KQ", "STRATA_HC_Q8", "STRATA_ROUTE_TAIL_SKIP"})
SETUP_VISION = frozenset({"exe", "mmproj", "model", "gpu", "max_tokens", "threads"})


def carry_over(old: dict, cfg: dict) -> list[str]:
    """#629: setup run again for an installed model keeps what the user added to its run config: every key setup does
    not write (`SETUP_KEYS`), the "env" entries setup does not write, and in "vision" the keys setup does not write
    plus an mmproj of their own (a Q8_0 one, #625) that still exists.  `cfg` (the new config) is updated in place;
    the names of what was kept are returned.  Engine options added by hand to "args" are not merged (setup chooses
    those): `args_dropped` names them."""
    kept = []
    for k, v in old.items():
        if k not in SETUP_KEYS and k not in cfg:
            cfg[k] = v
            kept.append(k)
    mine = SETUP_ENV if "-unsloth-" in str(cfg.get("model_name") or "") else SETUP_ENV - SETUP_ENV_UNSLOTH
    env = {k: v for k, v in (old.get("env") or {}).items() if k not in mine and k not in (cfg.get("env") or {})} \
        if isinstance(old.get("env"), dict) else {}
    if env:
        cfg["env"] = {**(cfg.get("env") or {}), **env}
        kept += [f"env {k}" for k in env]
    ov, nv = old.get("vision"), cfg.get("vision")
    if isinstance(ov, dict) and isinstance(nv, dict):
        for k, v in ov.items():
            if k not in SETUP_VISION and k not in nv:
                nv[k] = v
                kept.append(f"vision {k}")
        mm = ov.get("mmproj")                          # a file of the user's own: not the one setup downloads
        if isinstance(mm, str) and Path(mm).name != Path(str(nv.get("mmproj"))).name and Path(mm).is_file():
            nv["mmproj"] = mm
            kept.append("vision mmproj")
    kept += carry_profile_args(old, cfg)
    return kept


def flag_value(args: list, flag: str):
    """The value after `flag` in an argument list, or None."""
    for i, a in enumerate(args[:-1]):
        if a == flag:
            return str(args[i + 1])
    return None


def carry_profile_args(old: dict, cfg: dict) -> list[str]:
    """#775: a learned expert profile the user wired in by hand (--expert-profile <their file>, --expert-profile-save
    <file>) survives a setup run: setup writes the shipped profile, which a measured one of their own beats (2.5-3.1x at
    256K on a 16 GB card in the report).  Their --expert-profile replaces the shipped one only when it is another file
    that still exists; --expert-profile-save is kept when the new config has none.  The names kept are returned."""
    oargs, nargs = old.get("args"), cfg.get("args")
    if not isinstance(oargs, list) or not isinstance(nargs, list):
        return []
    kept = []
    mine, shipped = flag_value(oargs, "--expert-profile"), flag_value(nargs, "--expert-profile")
    if mine and shipped and Path(mine).name != Path(shipped).name and Path(mine).is_file():
        nargs[nargs.index("--expert-profile") + 1] = mine
        kept.append("args --expert-profile")
    save = flag_value(oargs, "--expert-profile-save")
    if save and flag_value(nargs, "--expert-profile-save") is None:
        nargs += ["--expert-profile-save", save]
        kept.append("args --expert-profile-save")
    return kept


def args_dropped(old: dict, cfg: dict) -> list[str]:
    """#629: the engine options of the earlier run config that the new one has no more (by flag name): options added
    by hand, which a setup run does not carry over - the start of the line that names them."""
    def flags(c):
        a = c.get("args") if isinstance(c.get("args"), list) else []
        return [str(x) for x in a if str(x).startswith("--")]
    new = set(flags(cfg))
    return list(dict.fromkeys(f for f in flags(old) if f not in new))


# Momoe: the model cards' thinking-mode sampling, written into a config that has no "sampling" block (a block of the
# user's own is kept).  Claude Code and other agents send no temperature, and without a block that meant greedy
# decoding, which the cards advise against for thinking models.  Measured: no slower than greedy (Ornith IQ4_XS,
# 400-token answers, MTP drafts: RTX 4070 Ti 122.9 vs 118.8 tok/s, 80% of drafts kept either way).
SAMPLING_QWEN36 = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}       # Qwen3.6: thinking, precise coding;
                                                                          # Ornith-1.5: general tasks
SAMPLING_FLASH_NEXT = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}   # Qwen3.8-Flash-Next: thinking mode
SAMPLING_QWEN4 = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}   # Qwen4-35B-A3B:
                                                                          # its card's thinking mode
SAMPLING_NEMOTRON = {"temperature": 1.0, "top_p": 0.95}                  # Nemotron 3.5 (Bolt): the card's text sampling
SAMPLING_GLM53 = {"temperature": 1.0, "top_p": 0.95}                     # GLM-5.3-Flash: its card's evaluation settings
SAMPLING_FLINT = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}       # Flint: its card's (and the file's)
SAMPLING_GEMMA4 = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}      # Gemma 4: its card's (and the file's)
SAMPLING_LING3 = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}       # Ling-3.0-flash: its card's (Sante's too)
SAMPLING_LING32 = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}      # Ling-3.2-air: its card's
SAMPLING_MIMO25 = {"temperature": 1.0, "top_p": 0.95}                    # MiMo-V2.5: its card's (and the file's)
SAMPLING_MINIMAX31 = {"temperature": 1.0, "top_p": 0.95}                 # MiniMax M3.1 Flash: its card's
SAMPLING_HY4 = {"temperature": 0.9, "top_p": 1.0}                         # Hy4-flash: Tencent's (Maya's card, the file's)
SAMPLING_LFM25 = {"temperature": 0.1, "top_k": 50}                       # LFM2.5: the card's (and its repetition
                                                                          # penalty 1.05, which momoe-cuda does not apply)
SAMPLING_LFM25_8B = {"temperature": 0.2, "top_k": 64}                    # LFM2.5-8B-A1B: its card's (top_k 80 there: the
                                                                          # server's sampler takes 1..64; the same penalty)


def recommended_sampling(model_name) -> dict | None:
    name = str(model_name or "")
    if name.startswith(("qwen3.6-", "ornith-", "kat-coder-")):
        return dict(SAMPLING_QWEN36)
    if name.startswith(("qwen3.8-flash-next", "swift-")):
        return dict(SAMPLING_FLASH_NEXT)
    if name.startswith("qwen4-35b-"):
        return dict(SAMPLING_QWEN4)
    if name.startswith("nemotron-3.5-"):
        return dict(SAMPLING_NEMOTRON)
    if name.startswith("glm-5.3-flash"):
        return dict(SAMPLING_GLM53)
    if name.startswith("flint-"):
        return dict(SAMPLING_FLINT)
    if name.startswith("gemma-4-"):
        return dict(SAMPLING_GEMMA4)
    if name.startswith("ling-3.0-"):
        return dict(SAMPLING_LING3)
    if name.startswith("ling-3.2-"):
        return dict(SAMPLING_LING32)
    if name.startswith(("mimo-v2.5", "mimo-v2.6")):     # (V2.6-Flash-MOPD: the same, its card's)
        return dict(SAMPLING_MIMO25)
    if name.startswith("minimax-m3"):
        return dict(SAMPLING_MINIMAX31)
    if name.startswith("hy4-flash"):
        return dict(SAMPLING_HY4)
    if name.startswith("lfm2.5-8b-"):
        return dict(SAMPLING_LFM25_8B)
    if name.startswith("lfm2.5-"):
        return dict(SAMPLING_LFM25)
    return None


def restore_thinking_key(cfg: dict) -> bool:
    """Every config shows "restore_thinking" (serve/server.py: an earlier answer a client sends back without its
    thinking gets the server's own back), so it is easy to find and change: --restore-thinking on / off sets it, else an
    earlier config's value is kept, else false.  Setup writes it into each config it writes, --update into each installed
    one (not a start: a start that is refused leaves the config as it was).  Returns whether cfg changed."""
    if _restore_thinking is not None:
        if cfg.get("restore_thinking") is not _restore_thinking:
            cfg["restore_thinking"] = _restore_thinking
            ok(f"restore_thinking: {'on' if _restore_thinking else 'off'} (--restore-thinking)")
            return True
        return False
    if not isinstance(cfg.get("restore_thinking"), bool):
        cfg["restore_thinking"] = False
        return True
    return False


def rerun_args(cfg_path: Path) -> list[str]:
    """The setup options that install this config's model again under the same name (and context): what `momoe run
    unsloth` prints with --restore-thinking on.  [] when the model is not one of setup's families (--gguf)."""
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    if not isinstance(cfg, dict) or cfg.get("byo"):
        return []
    tag, best = config_tag(Path(cfg_path)), None
    for table in (FAMILIES, GGML_FAMILIES, INKLING_FAMILIES):
        for f, d in table.items():
            t = d.get("tag") or ""
            if tag.lower().startswith(t.lower()) and (best is None or len(t) > len(best[1])):
                best = (f, t)
    size = tag[len(best[1]):] if best is not None else ""
    size = next((m for m in model_choices() if m.upper() == size.upper()), None) if size else None
    if size is None:                                   # (setup's spelling of the size: a strata-<tag>.json is lower case)
        return []
    out = ["--family", best[0], "--model", size, "--config-name", Path(cfg_path).stem]
    args = cfg.get("args") or []
    if "--ctx" in args and args.index("--ctx") + 1 < len(args):
        out += ["--context", str(args[args.index("--ctx") + 1])]
    return out


POOL_ARG = None                                        # --pool-gib: a number, "setup" (forget a kept one), or None


def pool_gib_arg(v: str):
    """--pool-gib's value: GiB above 0 (as a number), or "setup"."""
    if v.strip().lower() in ("setup", "default"):
        return "setup"
    try:
        n = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r}: a size in GiB (10, 7.5) or 'setup'") from None
    if not 0 < n < 4096:
        raise argparse.ArgumentTypeError(f"{v}: a size in GiB above 0")
    return int(n) if n == int(n) else n


def apply_pool_gib(cfg: dict, given) -> None:
    """A pool of the user's own ("pool_gib" in the config: --pool-gib now, else kept from an earlier config) put in
    the engine's args in place of setup's.  Only MoMoE's ggml engine takes it (momoe-metal, momoe-cuda)."""
    n = cfg.get("pool_gib")
    if n is None:
        return
    if not ggml_engine(cfg):
        if given is not None:
            warn(f"--pool-gib {n}: only MoMoE's own engine (momoe-metal, momoe-cuda) has an expert pool to size; this "
                 f"model runs on {Path(str(cfg.get('exe', ''))).name}, which sizes its own (not used)")
        return
    args = cfg["args"]
    was = args[args.index("--pool-gib") + 1] if "--pool-gib" in args[:-1] else None
    if was is not None:
        args[args.index("--pool-gib") + 1] = str(n)
    else:
        args += ["--pool-gib", str(n)]
        if Path(str(cfg.get("exe", ""))).name == "momoe-metal" and "--nocache" not in args:
            args.append("--nocache")                   # (as setup writes a Mac's pool: the experts read past the cache)
    ok(f"expert pool: {n} GiB, your own (--pool-gib; setup chose "
       f"{was + ' GiB' if was is not None else 'every expert in memory' if Path(str(cfg.get('exe', ''))).name == 'momoe-metal' else 'the engine fits it to the card'})"
       + ("" if given is not None else ", kept from the earlier config"))


def write_setup_config(cfg_path: Path, cfg: dict, source: Path | None = None) -> None:
    """#629: setup's run config, written over an earlier one for the same model without losing what the user added
    to it: the keys setup does not write are carried over (carry_over), and the earlier file is kept as
    strata-<model>.json.bak when it changes.  `source`: an earlier install's config to carry the keys over from when
    this folder has none yet (a copy set up like the last one).  A line says what was kept, one what was not."""
    if _byo_record is not None:                        # --gguf: the model's source, and the family it is set up as
        cfg = {**cfg, "byo": _byo_record}
    global _written_config
    _written_config = (cfg_path, cfg)
    old_path = cfg_path if cfg_path.is_file() else source
    old = None
    if old_path is not None and old_path.is_file():
        try:
            old = json.loads(old_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            pass
        if not isinstance(old, dict):
            old = None
    if POOL_ARG is not None:                           # --pool-gib now: a number, or "setup" (none kept)
        cfg["pool_gib"] = None if POOL_ARG == "setup" else POOL_ARG
    kept = carry_over(old, cfg) if old is not None else []
    apply_pool_gib(cfg, POOL_ARG)
    if cfg.get("pool_gib", 0) is None:
        cfg.pop("pool_gib")
        if old is not None and old.get("pool_gib") is not None:
            ok(f"expert pool: setup's choice again (the earlier config's own {old['pool_gib']} GiB dropped)")
    if old is not None and isinstance(old.get("restore_thinking"), bool) and "restore_thinking" not in cfg:
        cfg["restore_thinking"] = old["restore_thinking"]      # (--restore-thinking, when given, wins below)
    if "sampling" in kept and cfg["sampling"] == recommended_sampling(cfg.get("model_name")):
        kept.remove("sampling")                        # the block an earlier setup wrote: not the user's
    if "sampling" not in cfg and (sampling := recommended_sampling(cfg.get("model_name"))):
        cfg["sampling"] = sampling
        ok("sampling: " + ", ".join(f"{k} {v}" for k, v in sampling.items()) + " (the model card's; a request's own "
           "settings win)")
    if "images" in cfg and cfg["images"] is None:      # --images no (or not downloaded): no image section
        cfg.pop("images")
    restore_thinking_key(cfg)
    bak = None
    if cfg_path.is_file() and old != cfg:
        bak = cfg_path.with_name(cfg_path.name + ".bak")
        try:
            shutil.copyfile(cfg_path, bak)
        except OSError as e:
            warn(f"could not keep a copy of the earlier {cfg_path.name} ({e.strerror or e})")
            bak = None
    write_config(cfg_path, cfg)
    if kept:
        ok(f"kept from your earlier {old_path.name}: " + ", ".join(kept))
    if bak is not None:
        dropped = args_dropped(old, cfg) if old is not None else []
        say(f"  the earlier run config is kept as {bak.name}" + (
            f"; engine options it had that this one has not (setup chooses those): {' '.join(dropped)}"
            if dropped else ""))


def readable_config(path: Path) -> bool:
    """#459: a config that parses as a JSON object; any other gets a one-line warning naming it."""
    text = None
    try:
        text = path.read_text(encoding="utf-8-sig")
        if isinstance(json.loads(text), dict):
            return True
        why = "not a JSON object"
    except OSError as e:
        why = e.strerror or str(e)
    except ValueError:                                 # JSONDecodeError, or bytes that are not UTF-8
        why = "the file is empty" if text is not None and not text.strip() else "not valid JSON"
    warn(f"skipped the earlier config {path} ({why}): setting this copy up without it")
    return False


def model_config_files(folder: Path, top=False) -> list:
    """#346: the strata-*.json files of a Momoe folder that can be model configs, in its config/ and (from before
    config/) its top level; top=True: the top level only. The server keeps a config's Chat settings next to it as
    strata-<model>.shared-settings.json: it matches the pattern but is no config (no exe, no args).
    Momoe: a config named at setup (any <name>.json) carries "setup_tag"."""
    found = []
    for d in ([folder] if top else [folder / "config", folder]):
        if not d.is_dir():
            continue
        found += [p for p in d.glob("strata-*.json") if not p.name.endswith(".shared-settings.json")]
        for p in d.glob("*.json"):
            if p.name.startswith("strata-") or p.name.endswith(".shared-settings.json"):
                continue
            try:
                if isinstance(json.loads(p.read_text(encoding="utf-8-sig")).get("setup_tag"), str):
                    found.append(p)
            except (OSError, ValueError, AttributeError):
                pass
    return found


def previous_config(elsewhere_first: list, settings: dict):
    """The most recently used model config of another Strata folder on this PC, for a folder that has none yet.  One
    that does not parse (an empty or cut-off file, #459) is skipped with a warning: the newest readable one is used,
    and with none this copy is set up as a fresh install."""
    cands = []
    for folder in [*elsewhere_first, *other_installs(settings)]:
        cands += model_config_files(folder)
    cands = [c for c in dict.fromkeys(cands) if c.is_file()]
    return next((c for c in sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True) if readable_config(c)), None)


def own_path_config(cfg: dict) -> bool:
    """A config for a family with its own engine path (Qwen3.6): its --mtp is a draft count, not a draft layer."""
    return cfg.get("arch") in {d["arch"] for d in OWN_PATH_FAMILIES.values()}


def adopted_family(tag: str, flash_tag: str):
    """The (family, size) of a config's tag when a family outside FAMILIES (Momoe's ggml families, DeepSeek, Inkling)
    owns a longer prefix of it than the Flash-Next family config_family found; the size None when the rest of the
    tag is none of that family's (then nothing is adopted).  None: a Flash-Next family's tag."""
    best = None
    for fam, d in {**GGML_FAMILIES, **MULTI_FILE_FAMILIES, **INKLING_FAMILIES}.items():
        t = d.get("tag")
        if t and tag.lower().startswith(t.lower()) and len(t) > len(flash_tag) and (best is None or len(t) > len(best[1])):
            best = (fam, t)
    if best is None:
        return None
    fam, t = best
    rest = tag[len(t):].lower()
    sizes = (list(INKLING_FAMILIES[fam]["models"]) if fam in INKLING_FAMILIES else
             list(MULTI_FILE_FAMILIES[fam]["models"]) if fam in MULTI_FILE_FAMILIES and fam not in GGML_FAMILIES else
             list(momoe_sizes(fam)))
    return fam, next((q for q in sizes if size_of(q).lower() == rest or q.lower() == rest), None)


def _choices_common(cfg: dict) -> dict:
    """The answers every family's config holds alike (the network, the card)."""
    return {"context": None, "kv": None, "vision": ("gpu" if (cfg.get("vision") or {}).get("gpu") else "cpu")
            if isinstance(cfg.get("vision"), dict) else "none", "esp": "off", "host": cfg.get("host"),
            "api_key": cfg.get("api_key"), "port": cfg.get("port"), "gpu": cfg.get("gpu"),
            "layer_split": cfg.get("layer_split"), "cuda": None, "vram_reserve_mib": None}


def choices_from_config(cfg_path: Path) -> dict:
    """The setup answers a config was written with (family, size, context, KV, images, projection, network)."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    tag = config_tag(cfg_path)
    family = config_family(cfg_path)
    other = adopted_family(tag, FAMILIES[family]["tag"] if tag.startswith(FAMILIES[family]["tag"] or "\0") else "")
    if other is not None:                              # (a ggml family's, DeepSeek's, Inkling's: never a Flash-Next size
        return {**_choices_common(cfg), "family": other[0], "model": other[1]}   # by its tag's last part, 0.1.9)
    model = (tag[len(FAMILIES[family]["tag"]):] if tag.startswith(FAMILIES[family]["tag"]) else tag).upper()
    if model_key(family, model) is None and model not in MODELS:   # (sizes have no dash except UD-*: the old rule)
        model = tag.split("-")[-1].upper()
    model = model_key(family, model) or model          # the MODELS key (Qwen3.6's UD-IQ4_XS is not Unsloth's)
    a = cfg.get("args", [])
    val = lambda k: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None   # noqa: E731
    vis = cfg.get("vision")
    esp = val("--control-vector-scaled")
    esp_path = esp.rsplit(":", 1)[0] if esp else None
    return {"family": family, "model": model if model in MODELS else None,
            "context": int(val("--max-context")) if val("--max-context") else None,
            "kv": val("--kv") if val("--kv") in ("int8", "q4_0") else None,
            "vision": ("gpu" if vis.get("gpu") else "cpu") if isinstance(vis, dict) else "none",
            "esp": ("on" if Path(esp_path).name == ESP_VECTOR.name else esp_path) if esp_path else "off",
            "host": cfg.get("host"), "api_key": cfg.get("api_key"), "port": cfg.get("port"), "gpu": cfg.get("gpu"),
            "layer_split": cfg.get("layer_split"), "cuda": 12 if config_toolkit(cfg) == 12 else None,
            # #493: --vram-reserve-mib given at setup (images write the default 700 themselves)
            "vram_reserve_mib": int(val("--vram-reserve-mib")) if (val("--vram-reserve-mib") or "").isdigit() and (
                vis is None or int(val("--vram-reserve-mib")) != VISION["gpu"]["reserve_mib"]) else None}


def find_in(roots: list, rel: str):
    """The first of roots/rel that exists."""
    for r in roots:
        if (r / rel).exists():
            return r / rel
    return None


# ------------------------------------------------------------------------------------------------ start
def model_config(path: Path, quiet=False) -> bool:
    """#549: a model's run config (a JSON object with "exe" and "args"). Any other strata-*.json in the folder (a
    file of the user's own, a cut-off one) is skipped with a warning naming it instead of stopping setup."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(cfg, dict) and cfg.get("exe") and isinstance(cfg.get("args"), list):
            return True
        why = 'no "exe" or "args"'
    except OSError as e:
        why = e.strerror or str(e)
    except ValueError:
        why = "not valid JSON"
    if not quiet:
        warn(f"skipped {path.name} ({why}): it is not a Momoe model config")
    return False


def on_this_pc(family: str, model: str, models_dir) -> str:
    """For the menus: "installed" (setup wrote its config here), "downloaded" (its files are in the models folder,
    finished, but it is not set up), or ""."""
    fam = FAMILIES[family]
    tag = fam["tag"] + size_of(model)
    if tag_config(tag) is not None:
        return "installed"
    folder = Path(models_dir) / tag
    shards = [folder / model_file(fam, model, i) for i in range(1, model_shards(fam, model) + 1)]
    return "downloaded" if all(sh.exists() and done(sh) for sh in shards) else ""


def installed_configs():
    return [p for p in sorted(model_config_files(ROOT), key=lambda p: p.stat().st_mtime, reverse=True)
            if model_config(p)]


def source_version() -> str:
    """The engine version the source tree builds (CMakeLists.txt's project version; an unpacked release leaves the
    file out and records the version in RELEASE.json, release/lean.py)."""
    recorded = release_info().get("source_version")
    if recorded:
        return recorded
    try:
        m = re.search(r"project\(strata VERSION ([\d.]+)", (ROOT / "CMakeLists.txt").read_text(encoding="utf-8"))
    except OSError:
        return "0"
    return m.group(1) if m else "0"


def binary_engine_version(exe) -> str | None:
    """The version compiled into an engine binary (the `engine=X.Y.Z` line it prints at start; 0.1.13 and newer carry
    it), read from the file without running it.  None: unreadable, or a binary without it."""
    try:
        m = re.search(rb"engine=(\d+\.\d+\.\d+(?:\.\d+)?)\n", Path(exe).read_bytes())
    except OSError:
        return None
    return m.group(1).decode() if m else None


def stale_binary(exe) -> bool:
    """#2054: the engine binary is of another version than this source tree builds.  A BUILD.json that carries the
    source's hash and version cannot be trusted alone: a build that stopped (a host compiler the toolkit rejects) can
    leave the old binary beside a stamp of the new source, and nothing would ever compile it again."""
    v = binary_engine_version(exe)
    return v is not None and v != source_version()


def engine_version(exe: Path) -> tuple:
    """The version in the engine folder's BUILD.json, or else the one compiled into the binary.  A locally compiled
    engine is not necessarily the source's version: when compiling a `git pull` fails, the previous engine is kept
    (issue #49)."""
    try:
        meta = json.loads((Path(exe).parent / "BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    v = str(meta.get("version") or "")
    if not v:                                          # the version compiled into the binary: 0.1.13 and newer
        try:                                           # carry it, so a binary without it is older
            m = re.search(rb"engine=(\d+\.\d+\.\d+(?:\.\d+)?)\n", Path(exe).read_bytes())
            v = m.group(1).decode() if m else "0.1.12"
        except OSError:
            v = "0"
    return tuple(int(x) for x in v.split(".")[:4] if x.isdigit())


def is_wsl() -> bool:
    return sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower()


def rotational_disk(path) -> str | None:
    """#605 (Linux): the disk's name when `path` is on a rotational disk (sysfs queue/rotational), else None."""
    if WIN:
        return None
    try:
        st = os.stat(path)
        p = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}").resolve()
        for q in (p, p.parent):                        # a partition has its disk's queue
            f = q / "queue" / "rotational"
            if f.exists():
                return q.name if f.read_text().strip() == "1" else None
    except (OSError, ValueError, AttributeError):
        pass
    return None


def gpu_sel(value) -> list:
    """A config's "gpu" as a list of card numbers: 0, [0, 2] or the string form "0,2" (which serve splits
    the same way).  [] when it names none."""
    if value is None or value == "":
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    sel = []
    for x in items:
        x = str(x).strip()
        if x == "":
            continue
        sel.append(int(x) if x.isdigit() else x)
    return sel


def upgrade_config(cfg_path: Path, cfg: dict) -> dict:
    """Configs written before v0.1.13 read prompts in fixed 2048-token chunks; the engine now picks the chunk
    itself (`--prefill auto`: up to 8192, as the free VRAM allows - about 2x faster on long prompts).  Under WSL,
    KV streaming is dropped: its RAM copy must be pinned, and the driver pins only about 1 GB there."""
    a = cfg.get("args", [])
    changed = False
    # Momoe: an engine (and image encoder) set up under Strata's names, renamed by momoe_names
    for holder in (cfg, cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}):
        exe = Path(holder.get("exe") or "")
        if exe.name in STRATA_NAMES and not exe.exists() and (exe.parent / STRATA_NAMES[exe.name]).exists():
            holder["exe"] = str(exe.parent / STRATA_NAMES[exe.name])
            changed = True
    ver = engine_version(cfg["exe"]) if "--prefill" in a else (0, 0, 0)
    if "--prefill" in a and a[a.index("--prefill") + 1] == "2048" and ver >= (0, 1, 13):
        a[a.index("--prefill") + 1] = "auto"
        changed = True
        ok("prompt reading: the engine now picks its chunk size (--prefill auto)")
    elif "--prefill" in a and a[a.index("--prefill") + 1] == "auto" and (0, 0, 0) < ver < (0, 1, 13):
        a[a.index("--prefill") + 1] = "2048"           # an older engine kept after a failed update (issue #49)
        changed = True
        warn(f"the installed engine is {'.'.join(map(str, ver))}: prompts are read in 2048-token chunks until it is updated")
    if is_wsl() and "--kv-resident" in a:
        i = a.index("--kv-resident")
        del a[i:i + 2]
        changed = True
        ok("WSL: KV streaming off (the driver pins only about 1 GB of RAM); the KV cache stays in VRAM")
    if qwen4_draft_upgrade(cfg):                       # Momoe: Qwen4 on engine-q4 drafts with its own draft layer
        changed = True
    if qwen4_arena(cfg):                               # Momoe: and keeps its dense projections in one VRAM slab
        changed = True
    else:
        qwen4_prepared_check(cfg)                      # Momoe: and its prepared files follow the model file
    if changed:
        write_config(cfg_path, cfg)
    return cfg


def byo_stale(cfg: dict) -> str | None:
    """--update: a config made by --gguf, checked against this setup's rules (it cannot be rewritten here: the options
    it was set up with are not in it).  The reason it should be set up again, or None."""
    rec = cfg.get("byo") if isinstance(cfg, dict) else None
    src = (rec or {}).get("source")
    if not src or not Path(src).is_file():
        return None
    try:
        d = inspect_json(src, None, None)
    except Exception:  # noqa: BLE001 - a check, never a reason for --update to stop
        return None
    if not d.get("ok"):
        return None
    if not d.get("runs"):
        return f"this setup no longer runs it ({d.get('why_not')})"
    if d.get("listed"):
        return f"it is the listed {d['listed']['family']} {d['listed']['size']}: set up again it gets that model's settings"
    args = [str(x) for x in cfg.get("args", [])]
    if d.get("arch") == "qwen35moe" and not d.get("mtp_layers") and "--mtp" in args:
        return "it drafts with Flash-Next's draft layer, another model's (an older setup's mistake; it has no MTP layer)"
    return None


def update_install(have: list, a) -> int:
    """#475: `setup.py --update` (UPDATE.bat / update.sh, after their git pull): what a plain START-HERE.bat does to
    an install before it starts the model, without starting it - the Python packages, the engine compiled again when its
    source changed, each installed model's config
    upgrades and its draft subset.  No question is asked and the model files are not touched; a model still running
    keeps its engine (update_installed_engine says to close it and run this again)."""
    have = [p for p in have if model_config(p)]        # #549: a strata-*.json that is no model config is skipped
    if not have:
        say("  No model is installed in this Momoe folder yet: run " + ("momoe.bat" if WIN else "./momoe") + " setup to set one up -")
        say("  it finds an earlier install's model files next to it and reuses them.")
        return 0
    pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES,
                "numpy, jinja2, regex, pyyaml, tqdm, requests, cmake, ninja, pillow, psutil")
    update_installed_engine()
    update_ggml_engines()                              # Momoe: momoe-metal / momoe-cuda, when src/metal changed
    update_dsv41_engine([json.loads(p.read_text(encoding="utf-8-sig")) for p in have])   # strata-dsv41, when src/dsv41 changed
    update_inkling_engine([json.loads(p.read_text(encoding="utf-8-sig")) for p in have])  # strata-inkling, when src/inkling2 changed
    mtp_done: set = set()
    for cfg_path in have:
        cfg = upgrade_config(cfg_path, json.loads(cfg_path.read_text(encoding="utf-8-sig")))
        refresh_shared_draft_vocab(cfg, mtp_done)
        if point_draft_vocab(cfg) | restore_thinking_key(cfg):   # Momoe: "restore_thinking" shown in every config
            write_config(cfg_path, cfg)
        if cfg.get("backend") == "hip" and WIN:
            hip_runtime_beside_exe(Path(cfg["exe"]).parent)   # #468 #461
        stale = byo_stale(cfg)
        if stale:
            warn(f"{cfg.get('model_name', cfg_path.stem)} ({cfg_path.name}): {stale} - set it up again: momoe setup "
                 f"--gguf {cfg['byo'].get('source')} --config-name {cfg_path.stem} (with the options it was set up with)")
        else:
            ok(f"{cfg.get('model_name', cfg_path.stem)}: up to date")
    # the version of the engine in engine/ (Strata's line), from the first config that runs it: momoe-metal and
    # momoe-cuda carry none (their BUILD.json is a source stamp), so a folder with only those says no number
    strata_cfgs = [c for c in (json.loads(p.read_text(encoding="utf-8-sig")) for p in have) if not ggml_engine(c)]
    ver = engine_version(Path(strata_cfgs[0]["exe"])) if strata_cfgs else (0,)
    say()
    ok("Momoe is updated" + (f" (engine {'.'.join(map(str, ver))})" if any(ver) else "") +
       ". Start a model with " + ("momoe.bat" if WIN else "./momoe") + " start NAME when you want it.")
    return 0


def settings_summary(cfg: dict, port=None) -> str:
    """#564: the settings a start uses, in one line: the config's engine options (the model's file paths left out)
    and the server's own fields, so a change made by hand to strata-<model>.json can be checked without the log."""
    a, out, i = [str(x) for x in cfg.get("args") or []], [], 0
    while i < len(a):
        flag = a[i]
        val = a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("--") else None
        i += 1 if val is None else 2
        if not flag.startswith("--"):
            continue                                   # a positional: the model file
        if val is not None and ("/" in val or "\\" in val or val.lower().endswith((".gguf", ".bin"))):
            continue                                   # a path: --native, --mtp, --profile ...
        out.append(flag if val is None else f"{flag} {val}")
    srv = [f"{cfg.get('host', '127.0.0.1')}:{port or cfg.get('port', 8080)}"]
    if cfg.get("api_key"):
        srv.append("api key set")
    for k in ("gpu", "layer_split", "draft_vocab", "fit_max_tokens", "reasoning_budget_tokens", "anthropic_thinking"):
        if cfg.get(k) is not None:
            v = cfg[k]
            srv.append(f"{k} {','.join(map(str, v)) if isinstance(v, list) else str(v).lower() if isinstance(v, bool) else v}")
    return " ".join(out) + ("; " if out else "") + "server " + ", ".join(srv)


def ggml_engine(cfg: dict) -> bool:
    """Momoe's ggml engine (src/metal): momoe-metal on a Mac, momoe-cuda on Linux (Nemotron 3.5 Bolt). One GPU, its
    own expert pool: none of the Strata engine's GPU offers, engine checks or layer splits apply to it."""
    return Path(cfg.get("exe", "")).name in ("momoe-metal", "momoe-cuda", "momoe-cuda.exe")


def start(cfg_path: Path, port: int | None, gpu: int | list | None = None, yes=False,
          layer_split=None, keep=None, save=False) -> int:
    """keep: settings given on this start (--host, --api-key, --draft-vocab, --vram-reserve-mib).  Momoe: they apply
    to this start only (the server gets them as --config-override; the config file is left as it is), unless `save`
    (--save) writes them into the config as well."""
    cfg = upgrade_config(cfg_path, json.loads(cfg_path.read_text(encoding="utf-8-sig")))
    missing = [p for p in [cfg["exe"], *[a for a in cfg["args"] if a.endswith(".gguf")]] if not Path(p).exists()]
    if missing:
        fail(f"{cfg_path.name} refers to missing files: {missing[0]}", "run it again with --setup to repair")
    note = qwen4_old_engine_note(cfg)                  # Momoe: an old Qwen4 config on momoe-cuda (a PC)
    if note:
        warn(note)
    keep = {k: v for k, v in (keep or {}).items() if v is not None}
    reserve = keep.pop("vram_reserve_mib", None)       # #493: an engine argument, kept in the config's args
    if reserve is not None and ggml_engine(cfg):       # (momoe-cuda / momoe-metal end at an option they do not know)
        fail(f"--vram-reserve-mib: {Path(cfg['exe']).name} does not take it",
             "its expert pool leaves MOMOE_VRAM_MARGIN_MIB free (512 MiB; on a Mac MOMOE_METAL_MARGIN_MIB): set it in "
             "the config's \"env\", for example \"env\": {\"MOMOE_VRAM_MARGIN_MIB\": \"2048\"}")
    if not save:                                       # Momoe: this start only, laid over the config at the launch
        once = {k: v for k, v in keep.items() if cfg.get(k) != v}
        if reserve is not None:
            once["vram_reserve_mib"] = reserve
        if once:
            ok("this start only (--save keeps it): " + ", ".join(
                "api key" if k == "api_key" else f"{k.replace('_', ' ')} {v}" for k, v in once.items()))
        keep, reserve = {}, None
    else:
        once = {}
    if reserve is not None:
        args = cfg["args"]
        if "--vram-reserve-mib" in args[:-1]:
            args[args.index("--vram-reserve-mib") + 1] = str(reserve)
        else:
            args += ["--vram-reserve-mib", str(reserve)]
        write_config(cfg_path, cfg)
        ok(f"saved for this model: {reserve} MiB of VRAM kept free for other programs (--vram-reserve-mib)")
    gone = [k for k, v in keep.items() if v == "" and k in cfg]   # Momoe: --api-key "" --save removes the key
    keep = {k: v for k, v in keep.items() if v != ""}
    if gone:
        for k in gone:
            del cfg[k]
        write_config(cfg_path, cfg)
        ok("removed for this model: " + ", ".join(
            "api key (no key now)" if k == "api_key" else "host (127.0.0.1, this PC only)" if k == "host"
            else k.replace("_", " ") for k in gone))
    if keep and any(cfg.get(k) != v for k, v in keep.items()):   # #179: a --host/--api-key on a start was ignored
        cfg.update(keep)
        write_config(cfg_path, cfg)
        ok("saved for this model: " + ", ".join(
            "api key" if k == "api_key" else f"{k.replace('_', ' ')} {v}" for k, v in keep.items()))
    cfg_path.touch()                                     # the most recently used model
    if "--mtp" in cfg["args"][:-1] and not ggml_engine(cfg):   # (the ggml engine's --mtp is a count, no folder)
        refresh_draft_vocab(Path(cfg["args"][cfg["args"].index("--mtp") + 1]),
                            once.get("draft_vocab") or cfg.get("draft_vocab", "cjk"))
    if point_draft_vocab(cfg):
        write_config(cfg_path, cfg)
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
           "--port", str(port or cfg.get("port", 8080))]
    if cfg.get("backend") == "hip":                    # AMD, numbered as HIP numbers them (setup's KFD order)
        if WIN:
            hip_runtime_beside_exe(Path(cfg["exe"]).parent)   # #468 #461: also fixes a 0.1.34 install
        amd = amd_gpus()
        if isinstance(gpu, list):                      # --gpus: saved, this model runs on these cards from now on
            cards = amd_parse_gpus(",".join(str(i) for i in gpu), amd)
            built = (engine_archs_hip() or [])
            miss = [x for x in cards if built and x["arch"] not in built]
            if miss:
                fail("the installed engine has no code for " + ", ".join(f"{x['name']} ({x['arch']})" for x in miss),
                     "set it up for these cards: ./setup.sh --setup --backend hip --gpus " + ",".join(map(str, gpu)))
            cfg["gpu"], cfg["gpus_asked"] = gpu, True
            cfg["layer_split"] = layer_split or cfg.get("layer_split") or "auto"
            split_budget(cfg, yes, True)               # #498: before it is saved (asks when the RAM is short, #737)
            write_config(cfg_path, cfg)
            gpu = None
        elif gpu is not None:
            cmd += ["--gpu", str(gpu)]
        found = []
        use = gpu if gpu is not None else cfg.get("gpu")
        if isinstance(use, list):
            byid = {x["index"]: x for x in amd}
            ok("GPUs: " + " + ".join(gpu_name(byid[i]) if i in byid else f"GPU {i} (not found)" for i in use)
               + f" together, AMD (layers split {cfg.get('layer_split') or 'auto'})")
        else:
            g = next((x for x in amd if x["index"] == (use if use is not None else x["index"])
                      and amd_problem(x) is None), None)
            if g is not None:
                ok(f"GPU: {g['name']} ({g['vram_gb']:.0f} GB, AMD)")
    else:
        found = gpus()
        global OLD_GPUS                                # Pascal / Volta: named on this start, or this model's CUDA 12 engine
        OLD_GPUS = OLD_GPUS or old_gpus_opt_in(found, gpu if isinstance(gpu, list) else [gpu] if gpu is not None else
                                               cfg.get("gpu") if isinstance(cfg.get("gpu"), list) else [cfg.get("gpu")],
                                               12 if config_toolkit(cfg) == 12 else None)
    if cfg.get("backend") == "hip":
        pass
    elif isinstance(gpu, list):                        # --gpus: saved, this model runs on these cards from now on
        check_gpus(gpu, found, yes=yes, named=True)
        cfg["gpu"], cfg["gpus_asked"] = gpu, True
        cfg["layer_split"] = layer_split or cfg.get("layer_split") or "auto"
        split_budget(cfg, yes, True)                   # #498: before it is saved (asks when the RAM is short, #737)
        recommend_remote_expert_opt(cfg)
        write_config(cfg_path, cfg)
        gpu = None
    elif gpu is not None:                              # --gpu N: this start only, on that card
        check_gpus([gpu], found)
        cmd += ["--gpu", str(gpu)]
    elif not ggml_engine(cfg):
        cfg = offer_together(cfg_path, cfg, yes)
    use = gpu if gpu is not None else cfg.get("gpu")
    # #364 #384: a resident low-RAM config on several GPUs; #498: a UD-Q4_K_XL config with its RAM budget (by hand)
    if isinstance(use, list) and (split_mmap(cfg) | split_budget(cfg)):
        write_config(cfg_path, cfg)
    if cfg.get("backend") == "hip":
        pass
    elif isinstance(use, list):
        check_gpus(use, found, "(chosen for this model) ", yes=True, named=True)
        byid = {g["index"]: g for g in found}
        cfg = ensure_engine_for([byid[i] for i in use], cfg_path, cfg, yes)
        ok("GPUs: " + " + ".join(gpu_name(byid[i]) for i in use) + f" together (layers split {cfg.get('layer_split') or 'auto'})")
    elif found:
        g = next((x for x in found if x["index"] == use), None) if use is not None else max(
            found, key=lambda x: (round(x["vram_gb"]), -x["index"]))
        if g is not None:
            if not ggml_engine(cfg):
                cfg = ensure_engine_for([g], cfg_path, cfg, yes)
            ok("GPU: " + gpu_name(g))
    gb = 0.0
    if "--native" in cfg["args"]:
        try:
            gb = Path(cfg["args"][cfg["args"].index("--native") + 1]).stat().st_size / 1e9
        except (OSError, IndexError):
            pass
    say()
    say("  " + "-" * 100)
    size = f'about {gb:.0f} GB' if gb >= 1 else '34-55 GB'
    a_ = cfg["args"]
    if Path(cfg["exe"]).name == "momoe-metal":          # a Mac: the dense weights, then the experts as they are used
        say(f"  Starting {cfg.get('model_name', 'the model')} on the Mac's GPU: reading its weights takes up to a "
            "minute (longer")
        say("  the first time after a restart)." + (" It runs in the background; this returns when it is ready, "
                                                    "momoe stop ends it." if DETACH else
                                                    " Closing this window stops the model."))
        say("  " + "-" * 100)
    elif "--mmap-experts" in a_ and "--resident-budget-gib" not in a_ and "--resident-experts" not in a_:
        # #505: the mapped low-RAM mode loads nothing into RAM up front (the server's narrator says the same)
        say(f"  Starting {cfg.get('model_name', 'the model')}: it maps {size} of experts from the model files (the OS "
            "file cache reads them).")
    else:
        say(f"  Starting {cfg.get('model_name', 'the model')}: it loads {size} into RAM and locks part of it for the "
            "GPU.")
    if Path(cfg["exe"]).name != "momoe-metal":
        say("  While it does, YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES (longer the first time after a")
        if DETACH:
            say("  restart). That is normal: please wait - it runs in the background, and this returns when it is ready.")
            say("  momoe stop ends it.")
        else:
            say("  restart). That is normal: please wait and don't close this window - the server says when it is ready.")
            say("  Later, closing this window stops the model.")
        say("  " + "-" * 100)
    run_cfg = cfg
    if once:                                           # Momoe: --host/--api-key/... for this start only
        over = {k: v for k, v in once.items() if k != "vram_reserve_mib"}
        args = list(cfg["args"])
        if "vram_reserve_mib" in once:
            if "--vram-reserve-mib" in args[:-1]:
                args[args.index("--vram-reserve-mib") + 1] = str(once["vram_reserve_mib"])
            else:
                args += ["--vram-reserve-mib", str(once["vram_reserve_mib"])]
        run_cfg = {**cfg, **over, "args": args}
        point_draft_vocab(run_cfg)                     # a --draft-vocab of this start: the file it names
        if run_cfg["args"] != cfg["args"]:
            over["args"] = run_cfg["args"]
        cmd += ["--config-override", json.dumps(over)]
    for n, line in enumerate(textwrap.wrap(f"Settings ({cfg_path.name}): {settings_summary(run_cfg, port)}", 100,
                                           break_on_hyphens=False)):   # #564: what this start uses
        say(("  " if n == 0 else "    ") + line)
    if DETACH:
        return start_detached(cmd, cfg_path, run_cfg, port or cfg.get("port", 8080), once_key="api_key" in once)
    if not WIN and os.environ.get("STRATA_EXECV"):
        # Replace this process instead of spawning a child. The Docker image sets STRATA_EXECV=1,
        # so there the server is PID 1 and docker stop's SIGTERM reaches the process that can
        # answer the engine with QUIT. Normal Linux starts keep spawning the server as a child.
        os.execv(cmd[0], cmd)
    return subprocess.call(cmd)


DETACH = False                                         # momoe: --detach starts the server in the background
MOMOE_DIR = ROOT / ".momoe"                            # momoe's state: server.json (the running server)
# Momoe: every log is in ROOT / "logs": the engines' (each config's "log"), the server's (server.log)


def start_detached(cmd, cfg_path: Path, cfg: dict, port, once_key=False) -> int:
    """Momoe: the server in the background (its own session / process group, no window), its output in
    logs/server.log; .momoe/server.json says which one runs.  Returns when the server says it is ready (0), or
    when it ends first (1).  Ctrl+C while waiting leaves it starting."""
    MOMOE_DIR.mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    log = ROOT / "logs" / "server.log"
    kw = {}
    if WIN:
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True                 # a closed terminal's hangup does not reach it
    with open(log, "wb") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                env={**os.environ, "PYTHONUNBUFFERED": "1"}, **kw)
    state = {"pid": proc.pid, "port": int(port), "config": str(cfg_path), "host": cfg.get("host") or "127.0.0.1",
             "model": cfg.get("model_name"), "log": str(log), "started": time.time()}
    if once_key:                                       # a key for this start only: momoe run and stop need it
        state["api_key"] = cfg.get("api_key")
    (MOMOE_DIR / "server.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    (MOMOE_DIR / "last.json").write_text(json.dumps({"config": str(cfg_path)}), encoding="utf-8")   # momoe run
    say(f"  started in the background (pid {proc.pid}); its output: {log}")
    pos = 0
    try:
        while True:
            with open(log, "rb") as f:
                f.seek(pos)
                new = f.read()
            if new.endswith(b"\n") or proc.poll() is not None:   # else a line still being written: whole next time
                pos += len(new)
                text = new.decode("utf-8", "replace")
                for line in text.splitlines():
                    say("  | " + line)
                if "ready: http" in text:
                    say()
                    ok(f"ready: http://127.0.0.1:{port}/v1 ({cfg.get('model_name', cfg_path.stem)}); momoe stop ends it")
                    return 0
            if proc.poll() is not None:
                say()
                warn(f"the server ended before it was ready (exit code {proc.returncode}): the lines above and {log}")
                try:
                    (MOMOE_DIR / "server.json").unlink()
                except OSError:
                    pass
                return 1
            time.sleep(0.3)
    except KeyboardInterrupt:
        say()
        say("  It goes on starting in the background: momoe status shows when it is ready, momoe stop ends it.")
        return 0


# the draft subsets setup copied before (sha256): replaced by the current one, a subset made by hand is kept
OLD_DRAFT_VOCABS = {"369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25"}   # to 0.1.26: 27 Han tokens


DRAFT_VOCABS = {"cjk": "draft_vocab.bin", "en": "draft_vocab_en.bin", "cyrillic": "draft_vocab_cyrillic.bin",
                "fr": "draft_vocab_fr.bin", "latin": "draft_vocab_latin.bin"}


def saved_draft_vocab(cfg_path: Path) -> str | None:
    """The draft subset a model's config chose earlier (--draft-vocab), or None: a setup run again without the flag
    rewrites the config, and would otherwise put the default subset back."""
    try:
        v = json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("draft_vocab")
    except (OSError, ValueError, AttributeError):
        return None
    return v if v in DRAFT_VOCABS else None


def vision_tokens(asked: int | None, vision: str, earlier: Path | None) -> int:
    """#625: the most image tokens a picture becomes (the config's vision.max_tokens): --vision-tokens N, else what an
    earlier config of this model chose for the same encoder device (a setup run again keeps it), else the device's
    default (VISION).  More is allowed with a note on the time it takes: setup recommends, it does not cap."""
    default = VISION[vision]["max_tokens"]
    if asked is None and earlier is not None:
        try:
            v = json.loads(earlier.read_text(encoding="utf-8-sig")).get("vision")
        except (OSError, ValueError, AttributeError):
            v = None
        mt = v.get("max_tokens") if isinstance(v, dict) and bool(v.get("gpu")) == (vision == "gpu") else None
        if isinstance(mt, int) and mt > 0 and mt != default:
            asked = mt
    if asked is None:
        return default
    note = ""
    if vision == "cpu" and asked > default:
        note = (" - on the CPU a picture takes longer to encode the more tokens it gets (several seconds more at "
                "1,024 than at 300)")
    elif asked > VISION["gpu"]["max_tokens"]:
        note = " - more than the encoder's default needs more VRAM and context per picture"
    ok(f"images: up to {asked} image tokens per picture (--vision-tokens; default {default}){note}")
    return asked


DRAFT_VOCAB_MIB = {"cjk": 348, "cyrillic": 193, "fr": 151, "en": 133, "latin": 203}   # the draft head's VRAM per subset (IQ3_S: the largest)
SMALL_DRAFT_VRAM_GB = 14   # #474: below this the default subset's head can be what does not fit


def draft_vocab_note(vram_gb: float, chosen: str | None) -> list[str]:
    """#474: on a card under 14 GB, the default draft subset (cjk, ~348 MiB of VRAM) can be what does not fit at the
    start ("the draft head does not fit"), and the engine's expert cache gets what a smaller one leaves.  Setup
    RECOMMENDS a smaller one here and changes nothing (the owner's rule, #403 #406): a subset chosen with
    --draft-vocab, or kept from an earlier install, gets no note.  [] for every other case."""
    if chosen or not 0 < vram_gb < SMALL_DRAFT_VRAM_GB:
        return []
    start = "START-HERE.bat" if WIN else "./setup.sh"
    return [f"Tip for a {vram_gb:.0f} GB card: the draft layer's default token subset (with Chinese, Japanese and "
            f"Korean) needs up to ~{DRAFT_VOCAB_MIB['cjk']} MiB of VRAM.",
            f"  For English and code answers, {start} --draft-vocab en needs up to ~{DRAFT_VOCAB_MIB['en']} MiB "
            f"(cyrillic: ~{DRAFT_VOCAB_MIB['cyrillic']}) and leaves the rest to the expert cache - and it is the",
            "  fix when the start stops with \"the draft head does not fit\". The model keeps the choice."]


SMALL_CARD_GB = 7.5            # #496: a card under 8 GB gets a tip (an 8 GB card lists 7.99)
# The 35B-A3B families (qwen36, ornith) on a card under this: setup recommends the smallest size and an 8K context and
# says what was measured.  Qwen3.6 with its draft layer (RTX 4070 Ti, the rest of its VRAM held): UD-IQ3_S at 32K and
# int8 K/V started from 4.17 GB free (73 tok/s), at 8K with --draft-vocab en from 3.65-3.9 GB; UD-IQ4_XS needed 4.68
# and 4.3 GB.  Below that the engine stops at the start and says how much is short.  (Emulated sizes, not measured on
# 4 and 6 GB cards.)
SMALL_MODEL_VRAM_GB = 5.5


def small_model_vram_note(vram_gb: float) -> str:
    """What a card under SMALL_MODEL_VRAM_GB can expect from Qwen3.6-35B-A3B / Ornith (measured, see above)."""
    return (f"a {vram_gb:.0f} GB card is at this model's floor: its smallest size starts with ~3.7-3.9 GB of the card "
            "free (no display on it, or a light desktop) with an 8K context and --draft-vocab en, and then writes ~70 "
            "tokens/s; with less free the engine stops at the start and says how much is short. With 4.2 GB free or "
            "more it runs with 32K")


def small_card_note(ctx: int, draft_vocab: str | None) -> list[str]:
    """#496: what frees VRAM on a card under 8 GB when the start stops with "no VRAM is left for the expert cache"
    (the engine already lowers its own reserve on such a card) - a recommendation, setup changes none of it.  (The
    draft layer stays: the server needs it.)"""
    start = "START-HERE.bat --setup" if WIN else "./setup.sh"
    tips = []
    if ctx > 8192:
        tips.append("an 8K context (a smaller KV cache)")
    if draft_vocab != "en":
        tips.append(f"--draft-vocab en (a draft head of ~{DRAFT_VOCAB_MIB['en']} MiB instead of "
                    f"~{DRAFT_VOCAB_MIB[draft_vocab or 'cjk']})")
    lines = ["If the start stops with \"no VRAM is left for the expert cache\" (the engine's log says how much is "
             "short):"]
    if tips:
        lines.append(f"  run {start} again with " + " and ".join(tips) + ", or close other programs that use the GPU.")
    else:
        lines.append("  close other programs that use the GPU.")
    return lines


# Unsloth's files on a card of about 8 GB.  The dense side is Q8_0 (~3 GB) and the draft layer binds ~0.8 GB, so little is
# left for the expert cache.  Measured on an 8 GB Arc A750 (the Intel worker, 2026-10-13): setup's 8192 / int8 / reserve 400
# start stopped with "no VRAM is left for the expert cache, short 473 MiB"; --max-context 4608 --kv q4_0 --vram-reserve-mib 0
# started with 3 cache slots (4.4 tok/s).  UD_FIT_FIXED_MIB is that measurement turned into a constant (everything but the
# session's KV, the reserve and the draft layer); an ESTIMATE for CUDA and HIP cards of the same size, whose engine says what
# is short if it is off.  The engine itself lowers its default reserve to 300 MiB on such a card.
UD_FIT_FIXED_MIB = 7356
UD_FIT_MTP_MIB = 802
UD_FIT_MIN_SLACK_MIB = 64         # at least a few cache slots beside the estimate's error
UD_FIT_CARD_GB = 9.5              # the check is for cards up to here
UD_FIT_RUNTIME_MIB = 250          # CUDA / HIP: the runtime's own context (the SYCL measurement above has none of it)
UD_FIT_ENGINE_RESERVE_MIB = 300   # the reserve the engine settles on when none is given and the card is tight
UD_FIT_KV_BYTES = {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}   # per token per attention layer (13)
UD_FIT_CTX_STEPS = (8192, 6144, 4608)


def unsloth_runtime_mib(gpu: dict) -> int:
    return 0 if (gpu or {}).get("driver") in ("xe", "i915") else UD_FIT_RUNTIME_MIB


def unsloth_vram_slack_mib(vram_gb: float, ctx: int, kv: str, reserve_mib: int, mtp: bool = True,
                           runtime_mib: int = 0) -> float:
    """MiB left for the expert cache by setup's estimate (negative: the engine would refuse to start)."""
    session = ctx * 13 * UD_FIT_KV_BYTES.get(kv, 1056) / 2 ** 20
    return vram_gb * 1024 - UD_FIT_FIXED_MIB - (UD_FIT_MTP_MIB if mtp else 0) - session - max(reserve_mib, 0) - runtime_mib


def unsloth_small_card_plan(vram_gb: float, ctx: int, kv: str, reserve_mib: int | None, ctx_fixed=False, kv_fixed=False,
                            runtime_mib: int = 0):
    """(ctx, kv, mtp, slack_mib) of the least harmful start that the estimate says fits, or None when none does.
    Order of harm: the KV in 4 bits, then a smaller context (down to 4608), then no draft layer on the GPU (decode
    up to 2x slower, but 0.8 GB for the cache); a value the user chose (--context, --kv) is not changed."""
    reserve = UD_FIT_ENGINE_RESERVE_MIB if reserve_mib is None else reserve_mib
    ctxs = [ctx] if ctx_fixed else [ctx] + [c for c in UD_FIT_CTX_STEPS if c < ctx]
    kvs = [kv] if kv_fixed or kv == "q4_0" else [kv, "q4_0"]
    for mtp in (True, False):
        for c in ctxs:
            for k in kvs:
                slack = unsloth_vram_slack_mib(vram_gb, c, k, reserve, mtp, runtime_mib)
                if slack >= UD_FIT_MIN_SLACK_MIB:
                    return c, k, mtp, slack
    return None


def unsloth_small_card_lines(model: str, vram_gb: float, plan, start_ok: bool) -> list[str]:
    """The words for a ~8 GB card: that UD-* is very slow here and what to pick instead (always), and when the start
    would have stopped, that and what setup changed instead.  Recommend, never force."""
    lines = [f"{model} on a {vram_gb:.0f} GB card is very slow: the dense side and the draft layer fill the card, the expert "
             "cache gets a few slots, and nearly every expert comes from RAM or the SSD (3-5 tok/s measured on an 8 GB "
             "Arc A750). IQ3_XXS or IQ3_S of the Qwen3.8-Flash-Next family fit such a card far better; run setup again "
             "and pick one of them."]
    if not start_ok and plan is None:
        lines.append("By setup's estimate even a 4608 context with a 4-bit KV cache and no draft layer leaves no room "
                     "for the expert cache on this card: the start will probably stop with \"no VRAM is left for the "
                     "expert cache\".")
    return lines


PARALLEL_MAX = 8               # #465: the engine's batch window holds at most 8 requests
PARALLEL_SHARE = 0.2           # #465: the slots' sessions may take this share of the VRAM the expert cache would hold
PARALLEL_HELD = 0.5            # #465: ... and only where the cache still holds this share of the experts beside them
PARALLEL_COST_NOTE = ("parallel N reduces waiting for several users but costs about 10-25% speed per request on this "
                      "card")


def parallel_slot_gb(ctx: int, kv: str, streaming: bool) -> float:
    """#465: the VRAM one batch slot's session takes: its KV cache (12 QSA layers; with KV streaming only the 32K
    positions the attention reads stay in VRAM) and the DeltaNet state (~0.17 GB).  Measured: 0.56 GiB at 32K int8."""
    kv_tok = 12 * (576 if kv == "q4_0" else 1056)
    return (min(ctx, 32768) if streaming else ctx) * kv_tok / 1e9 + 0.17


def parallel_recommend(vram_gbs, arena_gb: float, ctx: int, kv: str, streaming: bool) -> int:
    """#465: how many requests at once ("parallel") to recommend: 0 = none (one at a time).  Only where the experts
    mostly fit in VRAM - the expert cache (each card's VRAM less ~5 GB, every card of a layer split) still holds
    PARALLEL_HELD of the model's experts beside the slots' sessions, which take at most PARALLEL_SHARE of it, up to 4.
    Where the experts mostly run on the CPU a batch reads about as many experts as the requests one by one and every
    slot's VRAM is expert cache lost: measured on a 12 GB RTX 5070 (Q2_0, 32K), a request alone 11-24% slower with 2-4
    slots, 4 requests together 63 tok/s against 71 one after the other (docs/BATCHING.md)."""
    if isinstance(vram_gbs, (int, float)):
        vram_gbs = [vram_gbs]
    cache_gb = sum(max(0.0, v - 5) for v in vram_gbs)
    slot = parallel_slot_gb(ctx, kv, streaming)
    best = 0
    for n in (2, 3, 4):
        if n * slot <= PARALLEL_SHARE * cache_gb and (cache_gb - n * slot) >= PARALLEL_HELD * arena_gb:
            best = n
    return best


def parallel_note(asked: int | None, vram_gbs, arena_gb: float, ctx: int, kv: str, streaming: bool) -> list[str]:
    """#465: what setup says about "parallel": the recommendation (or, where it would cost speed, why it is left at
    one), or how the asked count compares with it (kept as asked: recommend, never force)."""
    rec = parallel_recommend(vram_gbs, arena_gb, ctx, kv, streaming)
    slot = parallel_slot_gb(ctx, kv, streaming)
    if asked is None or asked <= 1:
        if not rec:
            return [f"Several requests at once: left at one at a time - {PARALLEL_COST_NOTE} (docs/BATCHING.md)."]
        return [f"Several requests at once (opt-in): --parallel {rec} decodes up to {rec} together instead of one "
                f"after the other (each takes ~{slot:.1f} GB of VRAM from the expert cache; docs/BATCHING.md)."]
    lines = [f"parallel requests: {asked} at once (each takes ~{slot:.1f} GB of VRAM from the expert cache, "
             f"{asked * slot:.1f} GB in all)"]
    if asked > PARALLEL_MAX:
        lines.append(f"the engine runs at most {PARALLEL_MAX} at once; it will use {PARALLEL_MAX}")
    if not rec:
        lines.append(f"recommended for this card: one at a time - {PARALLEL_COST_NOTE}; kept as you chose")
    elif asked > rec:
        lines.append(f"recommended for this card: {rec} - more slots leave fewer experts in VRAM, which can make every "
                     "request slower; kept as you chose")
    return lines


PREFILL_BIG_RAM_GB = 96        # bench #433 #440 #834 #669: --prefill auto:32768 +21-35% at 96 GB, ~3x slower at 32 GB
PREFILL_RISK_RAM_GB = 64       # below this an explicit auto:32768 is warned about
HEADROOM_RAM_GB = 48           # bench #834: STRATA_RESIDENT_HEADROOM_GIB=6 on a PC with this much RAM or less
AGENT_CACHE_FREE_GB = 24       # bench #882 #440: RAM left beside the model for the conversation cache
AGENT_CACHE_MIB = 8192
SMALL_VISION_VRAM_GB = 12.5    # bench #469: the GPU image encoder shrinks the prompt chunks on cards up to 12 GB


def arg_after(args, flag):
    """The value after `flag` in an argument list, or None."""
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def bench_tips(args, env, ram: float, model_ram_gb: float, vram_gb: float, vision: str, win: bool,
               small: bool = False) -> list[str]:
    """Recommendations from the community bench data (plan 0.1.40 item 14).  Text only: nothing here changes a
    default, the config or the engine's arguments (recommend, never force).  `ram` is this PC's RAM, `model_ram_gb`
    what the chosen model keeps in it; `small`: a 35B-A3B model (small_family)."""
    tips = []
    cache = arg_after(args, "--expert-cache")
    if win and cache is not None and cache != "auto":
        tips.append(f"warning: --expert-cache {cache} is a fixed size. On Windows, a size that leaves almost no VRAM free "
                    "has run up to 7x slower (#780 #781); a smaller number, or auto, leaves the driver room")
    prefill = arg_after(args, "--prefill")
    if prefill == "auto:32768" and ram < PREFILL_RISK_RAM_GB:
        tips.append(f"warning: --prefill auto:32768 on {ram:.0f} GB of RAM: it ran ~3x slower than --prefill auto with "
                    "32 GB (#834 #669); it paid off (+21-35%) with 96 GB")
    elif prefill == "auto" and ram >= PREFILL_BIG_RAM_GB:
        tips.append(f"tip: with {ram:.0f} GB of RAM, --prefill auto:32768 in the config's args read prompts 21-35% "
                    "faster in community benchmarks (#433 #440 #834); not set, nothing changes")
    resident = any(a in args for a in ("--resident-experts", "--resident-budget-gib"))
    if resident and ram <= HEADROOM_RAM_GB and "STRATA_RESIDENT_HEADROOM_GIB" not in (env or {}):
        tips.append(f"tip: on a PC with {ram:.0f} GB of RAM, \"env\": {{\"STRATA_RESIDENT_HEADROOM_GIB\": \"6\"}} in the "
                    "config kept decode speed in a community benchmark and left the system 2 GiB more (#834); the "
                    "default is 4")
    # Not the 35B-A3B models: Ornith IQ4_XS on a 4070 Ti read a 24K-token prompt at ~4,130 tok/s with or without it
    if vision == "gpu" and 0 < vram_gb <= SMALL_VISION_VRAM_GB and not small:
        tips.append("tip: the image encoder on the GPU makes a prompt's chunks smaller on a card this size (243 vs 750 "
                    "tok/s measured, #469); run setup again with --vision cpu to read prompts ~3x faster, at about "
                    "2-3 s per picture")
    return tips


DISPLAY_RESERVE_MIB = 1500     # #779: the tip for an NVIDIA card that also drives a display
DESKTOP_RESERVE_MIB = 3072     # #560 #516: what kept a KDE/Wayland desktop alive beside a full expert cache


def linux_desktop(env=None) -> bool:
    """A graphical session on Linux (Wayland or X)."""
    env = os.environ if env is None else env
    return sys.platform.startswith("linux") and bool(env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"))


def desktop_reserve_note() -> list[str]:
    """#560 #516: an AMD card that also drives a Linux desktop - with the default 700 MiB reserve the expert cache
    fills it, and when the desktop needs more VRAM amdgpu moves the cache to system RAM, where the OOM killer then ends
    the compositor.  A recommendation, setup changes nothing."""
    return [f"If this AMD card also drives your desktop and the desktop or apps crash once the model is loaded, keep "
            f"more VRAM free: ./setup.sh --vram-reserve-mib {DESKTOP_RESERVE_MIB}",
            "  (remembered for this model; the expert cache gets ~2.3 GB less, a few % of speed)"]


def mtp_corrupt(mtp: Path, env=None) -> bool:
    """#327: True when the MTP tensors an install fetched are not the pinned checkpoint's (tools/mtp_fetch.py verify,
    which hashes only files that changed since they last checked out).  A mirror that ignored range requests left the
    shards' starts there instead, and the draft layer built from them accepted nothing - with no error anywhere."""
    if not (mtp / "tensors").is_dir():
        return False
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "mtp_fetch.py"), "verify", "--out", str(mtp)], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.returncode == 3


def refresh_draft_vocab(rt: Path, choice: str = "cjk") -> None:
    """The draft layer's token subset in the MTP folder: `cjk` (data/draft_vocab.bin, since 0.1.27, #137), `en`
    (data/draft_vocab_en.bin, the English/code subset before it: ~110 MiB less VRAM, English answers 1-2% faster) or
    `cyrillic` (data/draft_vocab_cyrillic.bin: English/code and the whole Cyrillic script, for Ukrainian, Russian,
    Bulgarian, Serbian... answers) or `fr` (data/draft_vocab_fr.bin: English/code and the tokens of French text, #597) or `latin` (data/draft_vocab_latin.bin: English/code and
    the tokens of German, Spanish, French and Polish text).
    Copied when missing or when a shipped subset other than the chosen one is there; a subset made by hand is kept."""
    new, dst = ROOT / "data" / DRAFT_VOCABS.get(choice, "draft_vocab.bin"), rt / "draft_vocab.bin"
    if not new.exists() or not rt.is_dir():
        return
    if dst.exists():
        old = hashlib.sha256(dst.read_bytes()).hexdigest()
        shipped = OLD_DRAFT_VOCABS | {hashlib.sha256((ROOT / "data" / f).read_bytes()).hexdigest()
                                      for f in DRAFT_VOCABS.values() if (ROOT / "data" / f).exists()}
        if old not in shipped or old == hashlib.sha256(new.read_bytes()).hexdigest():
            return
        ok("draft layer: the token subset " + {"cjk": "with Chinese, Japanese and Korean",
                                               "cyrillic": "with the Cyrillic script",
                                               "fr": "for French",
                                               "latin": "with the Latin-script languages"}.get(choice,
                                                                                          "for English and code (less VRAM)"))
    shutil.copyfile(new, dst)


def point_draft_vocab(cfg: dict) -> bool:
    """Qwen3.6-35B-A3B: its draft layer is the model file's own, so the token subset is named by --mtp-draft-vocab
    (there is no MTP folder to copy it into, as refresh_draft_vocab does): pointed at the chosen subset ("draft_vocab",
    cjk by default) in this Strata folder's data/.  A file of the user's own (not a shipped subset's name) is kept.
    Momoe's ggml engine names it with --draft-vocab, changed only when the config has a "draft_vocab" (its setup
    writes the file it chose, en by default).  True when the config changed."""
    a = cfg.get("args", [])
    flag = "--draft-vocab" if ggml_engine(cfg) else "--mtp-draft-vocab"
    if flag not in a[:-1] or (flag == "--draft-vocab" and not cfg.get("draft_vocab")):
        return False
    i = a.index(flag) + 1
    new = str(ROOT / "data" / DRAFT_VOCABS.get(cfg.get("draft_vocab") or "cjk", "draft_vocab.bin"))
    if Path(a[i]).name not in DRAFT_VOCABS.values() or a[i] == new or not Path(new).exists():
        return False
    a[i] = new
    return True
def refresh_shared_draft_vocab(cfg: dict, done: set) -> None:
    """update_install's draft subset of one config, for configs taken most recently used first (installed_configs'
    order): an MTP folder already in `done` is left alone.  Several configs can name one MTP folder (a second config of
    the same model: another GPU mode, another context), each with its own "draft_vocab".  Refreshed once per config,
    the folder ended with the subset of the config used LONGEST ago: a config without the key (cjk) put the default
    subset over the cyrillic one of the config in use, and its Russian answers were drafted without Cyrillic tokens.
    The folder takes the subset of the most recently used config that names it; a start still installs its own
    config's."""
    args = cfg.get("args") or []
    if "--mtp" not in args[:-1]:
        return
    rt = Path(args[args.index("--mtp") + 1])
    key = os.path.normcase(os.path.abspath(rt))
    if key in done:
        return
    done.add(key)
    refresh_draft_vocab(rt, cfg.get("draft_vocab", "cjk"))


def ensure_engine_for(cards, cfg_path: Path, cfg: dict, yes: bool) -> dict:
    """The installed engine must have code for every card the model starts on: a card added later (--gpus with an
    older or newer generation, #128) or a new GPU in the PC otherwise stops the start with 'no kernel image'.  Such a
    card gets the engine compiled for all of them, before the start.  A Pascal / Volta card added to a model on the
    CUDA 13 engine moves the model to the experimental CUDA 12 engine (CUDA 13 has no code for it)."""
    tk = config_toolkit(cfg)
    if tk == 13 and any(int(g["arch"]) < CUDA13_MIN_ARCH for g in cards):
        return use_cuda12(cards, cfg_path, cfg, yes)
    missing = [g for g in cards if not (engine_runs_on(g) if tk == 13 else engine_runs_on(g, tk))]
    if not missing:
        return cfg
    eng = engine_dir(tk)
    info = eng / "BUILD.json"
    meta = json.loads(info.read_text(encoding="utf-8"))
    say()
    say("  The installed engine has no code for " + ", ".join(f"{g['name']} (sm_{g['arch']})" for g in missing) +
        ": it is compiled for " + ("these cards" if len(cards) > 1 else "it") + " now.")
    main = gpu_info(cards[0]["index"])
    archs = sorted({int(x) for x in meta.get("archs", [])} | {int(g["arch"]) for g in cards})
    vision = meta.get("vision") or ("gpu" if (eng / VEXE).exists() else "none")
    build_engine({**main, "archs": archs}, vision, yes, get_llama_cpp(), toolkit=tk)
    dirs = json.loads(info.read_text(encoding="utf-8")).get("cuda_dirs") or []
    cfg["lib_dirs"] = dirs + [d for d in cfg.get("lib_dirs") or [] if d not in dirs]
    write_config(cfg_path, cfg)
    return cfg


def get_cuda12_engine(gpu, vision, yes) -> Path:
    """The experimental CUDA 12 engine for these cards (gpu["archs"]), compiled here with a CUDA 12.x toolkit."""
    return build_engine(gpu, vision, yes, get_llama_cpp(), toolkit=12)


def engine_lib_dirs(eng: Path, toolkit=13) -> list:
    """The library folders a CUDA engine loads from: its own (a compiled one: the toolkit's), else pip's wheels."""
    meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
    return meta.get("lib_dirs") or meta.get("cuda_dirs") or cuda_lib_dirs(toolkit)


def use_cuda12(cards, cfg_path: Path, cfg: dict, yes: bool) -> dict:
    """A model on the CUDA 13 engine now has a Pascal / Volta card (a --gpus at start): the model's config moves to
    the experimental CUDA 12 engine (one engine per model; its other models keep theirs)."""
    old = min(int(g["arch"]) for g in cards)
    say()
    warn(f"sm_{old} is older than CUDA 13 supports (it dropped Pascal and Volta): this model moves to the experimental "
         "CUDA 12 engine (docs/OLDER_GPUS.md; START-HERE.bat --setup --cuda 13 and newer cards only moves it back)")
    main = gpu_info(cards[0]["index"]) or cards[0]
    vision = "gpu" if cfg.get("vision") else "none"
    eng = get_cuda12_engine({**main, "archs": sorted({int(g["arch"]) for g in cards})}, vision, yes)
    cfg["exe"] = str(eng / EXE)
    cfg["cuda"] = 12
    cfg["lib_dirs"] = engine_lib_dirs(eng, 12)
    if cfg.get("vision") and (eng / VEXE).exists():
        cfg["vision"]["exe"] = str(eng / VEXE)
    write_config(cfg_path, cfg)
    ok(f"engine: {eng / EXE} (CUDA 12, experimental)")
    return cfg


def write_run_script(model, cfg_path, port):
    """run-<model>.bat / .sh: the server with this config (Momoe has no web page to open: no --open)."""
    serve = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
             "--port", str(port)]
    if WIN:
        script = ROOT / f"run-{model.lower()}.bat"
        script.write_text("@echo off\r\ntitle Momoe " + model + "\r\ncd /d \"" + str(ROOT) + "\"\r\n" +
                          " ".join(f'"{x}"' for x in serve) + "\r\nif errorlevel 1 pause\r\n", encoding="utf-8")
    else:
        script = ROOT / f"run-{model.lower()}.sh"
        script.write_text("#!/bin/sh\ncd \"" + str(ROOT) + "\"\nexec " + " ".join(f'"{x}"' for x in serve) + "\n",
                          encoding="utf-8")
        script.chmod(0o755)
    return script


# ------------------------------------------------------------------------------------------------ the rope config
def derived_factor(ctx: int, trained: int = 262144) -> float:
    """The automatic extension factor: the FINAL context over the trained one, at least 1.

    Factor 1 removes the automatic expansion - the trained angles stand as they are - but it is not a
    switch for rope as a whole: an explicitly chosen method's settings keep their defined behavior.
    """
    return max(1.0, float(ctx) / float(trained))


def resolve_rope(ctx: int, scaling, scale, trained: int = 262144):
    """The rope config for the context ACTUALLY SERVED: (scaling, scale); scaling None = no scaling flags.

    An explicit --rope-scaling/--rope-scale always wins - a user-supplied factor is kept verbatim even
    when a reduction changed the context.  Past the trained range an omitted method defaults to yarn -
    llama.cpp's extension method: the trained angles survive on the high-frequency pairs and the
    magnitude correction keeps the attention temperature - and an omitted factor is derived from the
    final context (final / trained, at least 1), as is an explicitly chosen method's missing factor
    inside the trained range: factor 1, the trained angles, no expansion.  An explicit none is refused
    past the trained range (the setup will not configure a run it knows is out of spec) rather than
    silently overridden.
    """
    if ctx <= trained:
        if scale is not None and scaling in (None, "none"):
            raise ValueError("--rope-scale needs --rope-scaling linear or yarn (the chosen context fits the "
                             "trained 262144, so there is nothing to scale)")
        if scaling in (None, "none"):
            return None, None          # the stock model, by choice or by default
        return scaling, scale if scale is not None else derived_factor(ctx, trained)
    if scaling == "none":
        raise ValueError(f"a {ctx // 1024}K context is past the model's trained 262144, and --rope-scaling none "
                         "keeps the stock angles there - the model has never seen those positions, so the setup "
                         "refuses the combination instead of quietly overriding it. Pick --rope-scaling yarn or "
                         "linear, or rerun with --context 262144 or lower")
    return scaling or "yarn", scale if scale is not None else derived_factor(ctx, trained)


# ------------------------------------------------------------------------------------------------ main
def upstream_mac_setup(argv) -> int:
    """A Mac (Apple Silicon): the Metal engine, built from source on the Mac by metal/setup_mac.py (its own steps:
    the Mac check, the pack by unified memory, the engine build, the Metal defaults). Nothing of the CUDA / HIP paths
    is used or changed."""
    need_source(ROOT / "metal" / "setup_mac.py")
    return subprocess.call([sys.executable, str(ROOT / "metal" / "setup_mac.py"), *argv])


def sycl_setup(argv) -> int:
    """--backend sycl: the Intel Arc engine (the SYCL port in sycl/, PR #423), experimental. There is no ready-made
    Intel engine: it is compiled from source on the PC (docs/INTEL_ARC.md), then sycl/setup_intel.py runs this setup
    with the Intel steps swapped in. Nothing of the CUDA / HIP paths is used or changed."""
    say()
    say("  Intel Arc (--backend sycl): supported since 0.1.40.2 on Linux, tested on an Arc Pro B70 (xe) and an Arc A750 "
        "(i915); other Arc cards and driver versions are untested, and reports help (docs/INTEL.md).")
    if WIN:
        fail("the Intel Arc engine has no Windows setup yet",
             "run it on Linux (Ubuntu 24.04 with Intel's GPU driver and oneAPI): docs/INTEL_ARC.md")
    say("  The Intel engine is built from source with Intel oneAPI (icpx + oneMKL),")
    say("  docs/INTEL_ARC.md. Setup continues with sycl/setup_intel.py.")
    rest, skip = [], False
    for x in argv:                                     # setup_intel.py drives this setup through its AMD path
        if skip:
            skip = False
        elif x == "--backend":
            skip = True
        elif not x.startswith("--backend="):
            rest.append(x)
    script = ROOT / "sycl" / "setup_intel.py"
    if not script.exists():
        fail(f"{script} is missing", "use a full Momoe checkout (git clone) - docs/INTEL_ARC.md")
    return subprocess.call([sys.executable, str(script), *rest])


# ------------------------------------------------------------------------------------------------ macOS
# An Apple Silicon Mac runs momoe-metal (src/metal): Ornith-1.5 IQ4_XS, with the routed experts that do not fit in a
# pool read from the SSD as needed. Measured on a MacBook Air M4 (32 GB): with a 5 GiB pool and a 32K context the
# server's footprint is 8.6 GB (about 3 GiB more than the pool); every expert in memory needs ~28 GB of RAM.
MAC_MODEL = "Ornith-1.5-IQ4_XS"
MAC_EXPERTS_GIB = 15.9                                 # Ornith IQ4_XS's routed experts (its MTP layer's: with the rest)
MAC_KEEP_GIB = 11                                      # RAM left beside the pool: the engine's ~3 GiB, macOS and apps
MAC_DENSE_GIB = 2.0                                    # Ornith IQ4_XS's other weights (MAC_KEEP_GIB holds them)
MAC_GPU_SHARE = 0.75                                   # Metal's working-set limit (recommendedMaxWorkingSetSize: 48 GiB
                                                       # on a 64 GB M1 Ultra): the pool, the other weights and
MAC_GPU_MARGIN_GIB = 3.0                               # the compute buffers (and the KV cache, counted apart) must stay
                                                       # under it (Swift IQ3_XXS: 40 + 4 GiB of weights and 1.5 of KV at
                                                       # 64K with 2 GiB left: Metal out of memory on the M1 Ultra)


def mac_memory_gib() -> float:
    if os.environ.get("MOMOE_MAC_MEMORY_GIB"):          # tests: the rule for a Mac with this much memory
        return float(os.environ["MOMOE_MAC_MEMORY_GIB"])
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except (OSError, ValueError):
        return 0.0


def ggml_size(fam: dict, size: str | None, ram: float) -> str:
    """The size to install: --model's (any case), else the family's "default" when this PC has its RAM, else the largest
    whose RAM need this PC has (the smallest when none)."""
    if size:
        for q in fam["models"]:
            if q.upper() == size.upper():
                return q
        fail(f"{fam['title']} has no size {size}", "sizes: " + ", ".join(fam["models"]))
    auto = [q for q, d in fam["models"].items() if d.get("auto", True)]   # ("auto": False - only a rule or --model)
    auto = [q for q in auto if "Q8" not in q.upper()] or auto   # (never a Q8 by default: a 4-bit's speed is worth more)
    fits = [q for q in auto if ram >= fam["models"][q]["ram_gb"]]
    if fam.get("default") in fits:                       # a family's measured pick (GLM on the Spark: UD-IQ3_XXS)
        return fam["default"]
    size = lambda q: sum(p[2] for p in ggml_parts(fam, q))
    return max(fits, key=size) if fits else min(auto, key=size)


MAC_AVAIL_MARGIN_GIB = 6                               # left of what macOS can hand out now (the engine's own ~1 GiB)


def mac_available_gib() -> float:
    """What macOS can hand out now (free, inactive, speculative and purgeable pages, or the kernel's share of the memory
    when that is more), GiB; 0 when unknown."""
    if os.environ.get("MOMOE_MAC_AVAILABLE_GIB"):       # tests
        return float(os.environ["MOMOE_MAC_AVAILABLE_GIB"])
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    except OSError:
        return 0.0
    page = int(re.search(r"page size of (\d+)", out).group(1)) if "page size of" in out else 16384
    n = sum(int(m.group(2)) for m in re.finditer(r"Pages (free|inactive|speculative|purgeable):\s+(\d+)", out))
    # or the kernel's own share (memory_pressure's "free percentage"), which counts the file cache macOS can drop: a
    # model file just read for its SHA-256 sits in active pages (Ornith-122B on the M4 Air: 11.5 GiB by the pages, 72%
    # free by the kernel; with a 3 GiB pool it ran at 3.0 tok/s, 8 GiB 3.8, 12 GiB 4.6)
    try:
        level = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        level = 0
    return max(n * page / 2**30, level / 100 * mac_memory_gib())


MAC_DRAFT_MARGIN_GIB = 2.0                             # more of Metal's working set left free with the Flash-Next draft
                                                       # layer (its graph and the verify windows' buffers): on the M1
                                                       # Ultra Swift's server ran Metal out of memory with a 39 GiB pool
                                                       # and Unsloth's UD-IQ4_XS took a bus error with 38; 37 and 36 ran
def mac_pool_gib(mem_gib: float, experts_gib: float = MAC_EXPERTS_GIB, dense_gib: float = MAC_DENSE_GIB,
                 avail_gib: float = 0.0, kv_gib: float = 0.0, draft_gib: float = 0.0) -> int | None:
    """The expert pool for a Mac with this much RAM: None when every expert fits (no pool), else whole GiB.  A model whose
    other weights are larger than Ornith's (GLM-5.3-Flash: 9.8 GiB) leaves the pool that much less; and what the other
    programs leave (avail_gib, when known) caps it (GLM-5.3-Flash on a 64 GB M1 Ultra whose other programs held ~20 GB:
    a 35 GiB pool ran it out of memory, 20.9 GiB left 8 GB).  draft_gib: a separate draft layer (the Flash-Next
    families'), held with the other weights, and MAC_DRAFT_MARGIN_GIB more of the working set left free."""
    dense_gib += draft_gib
    pool = min(mem_gib - MAC_KEEP_GIB - max(0.0, dense_gib - MAC_DENSE_GIB),
               MAC_GPU_SHARE * mem_gib - dense_gib - kv_gib - MAC_GPU_MARGIN_GIB   # (above it: a bus error, measured)
               - (MAC_DRAFT_MARGIN_GIB if draft_gib else 0.0))
    if avail_gib > 0:
        pool = min(pool, avail_gib - dense_gib - kv_gib - MAC_AVAIL_MARGIN_GIB)
    return None if pool >= experts_gib else max(int(pool), 3)


def momoe_files(family: str, q: str) -> list:
    """The files of a size installed by momoe_setup: [(URL, local name, bytes or None, SHA-256 or None)], the model's
    first.  A ggml family's from ggml_parts; a Qwen family's shards by model_file, with the hashes setup pins for
    them (the GSQ-RCO files have none: check_shards checks those against their own tensor directories)."""
    if family in GGML_FAMILIES:
        fam = GGML_FAMILIES[family]
        return [(fam["hf"] + path, name, size, sha) for path, name, size, sha in ggml_parts(fam, q)]
    fam = FAMILIES[family]
    out = []
    for i in range(1, model_shards(fam, q) + 1):
        name = model_file(fam, q, i)
        size, sha = fam.get("sha256", {}).get(name, (None, None))
        out.append((model_url_base(fam, q) + name, name, size, sha))
    return out


def momoe_sizes(family: str) -> dict:
    """A family's sizes for momoe_setup: {size: (about, RAM in GB it wants)} (a Qwen family's MODELS entries, the
    experimental ones last)."""
    if family in GGML_FAMILIES:
        return {q: (d["about"], d["ram_gb"]) for q, d in GGML_FAMILIES[family]["models"].items()}
    names = [m for m in MODELS if family in MODELS[m].get("families", ("qwen", "swift"))]
    names.sort(key=lambda m: bool(MODELS[m].get("experimental")))
    return {m: (MODELS[m]["about"], MODELS[m]["ram_gb"]) for m in names}


def momoe_size(family: str, size: str | None, ram: float) -> str:
    """The size to install: --model's, else a ggml family's rule (ggml_size), else the main path's recommendation
    (small_size for the 35B-A3B families, recommended_size for the Flash-Next ones)."""
    if family in GGML_FAMILIES:
        return ggml_size(GGML_FAMILIES[family], size, ram)
    names = list(momoe_sizes(family))
    if size:
        m = model_key(family, size)
        if m not in names:
            fail(f"{FAMILIES[family]['title']} has no size {size}", "sizes: " + ", ".join(map(size_of, names)))
        return m
    return small_size(family, ram) if small_family(family) else recommended_size(family, names, ram)


def flint_size(ram: float, shared: bool, vram_gb: float) -> str:
    """Flint's size for this machine.  Measured: an RTX 4070 Ti (12 GB) + 63 GB, the CPU computing the experts the card
    does not hold: UD-IQ3_XXS 90 tok/s, UD-Q4_K_XL 67 (llama.cpp: 103, 58); the M4 Air (32 GB): UD-IQ3_XXS 42.2 with
    every expert in memory (llama.cpp 41.0), UD-Q4_K_XL 16.6-19.1 from a 14-16 GiB pool and the SSD (llama.cpp 20.8).
    So the 4-bit file where it fits in memory beside the system (a GPU sharing 48 GB or more) or a card of 16 GB or
    more holds most of its experts (not measured), else the 3-bit one."""
    if shared:
        return "UD-Q4_K_XL" if ram >= 48 else "UD-IQ3_XXS"
    return "UD-Q4_K_XL" if vram_gb >= 16 and ram >= 32 else "UD-IQ3_XXS"


def glm53_size(ram: float, shared: bool, vram_gb: float) -> str:
    """GLM-5.3-Flash's size for this machine.  Separate cards: UD-IQ2_XXS (measured: an RTX 4070 Ti + RTX 3060, 63 GB of
    RAM, the CPU computing the experts the cards lack: 4.5-5.8 tok/s writing; the 4070 Ti alone 3.8; llama.cpp 4.0-5.4).
    A Mac whose memory cannot hold it either (under the family's 100 GB): UD-IQ2_XXS too (measured on the M1 Ultra, 64
    GB, in the same ~38 GiB of Metal memory: 25-30% faster than UD-IQ3_XXS, 4.8 / 6.1 tok/s against 3.7 / 4.9).  The
    DGX Spark, and a Mac that holds it: the size its RAM picks among the others (UD-IQ3_XXS, measured on the Spark)."""
    fam = GGML_FAMILIES["glm53"]
    if not shared or sys.platform == "darwin" and ram < fam["models"]["UD-IQ3_XXS"]["ram_gb"]:
        return "UD-IQ2_XXS"
    return ggml_size(fam, None, ram)


def lightning_size(ram: float, shared: bool, vram_gb: float) -> str:
    """Nemotron 3.5 Lightning's size for this machine.  Measured: an RTX 4070 Ti (12 GB) + 63 GB, the CPU computing the
    experts the card does not hold: UD-IQ3_XXS 71 tok/s, UD-Q4_K_XL 38 (llama.cpp at its best --n-cpu-moe: 65.3,
    40.2).  So the 4-bit file where it fits in memory beside the system or on a card that holds most of it, else the
    3-bit one."""
    if shared:
        return "UD-Q4_K_XL" if ram >= 48 else "UD-IQ3_XXS"
    return "UD-Q4_K_XL" if vram_gb >= 24 and ram >= 48 else "UD-IQ3_XXS"


def gemma4_size(ram: float, shared: bool, vram_gb: float) -> str:
    """Gemma 4 26B-A4B's size for this machine.  Measured: an RTX 4070 Ti (12 GB) + 63 GB, 32K context, the CPU
    computing the experts the card does not hold: UD-IQ3_XXS 92 tok/s, UD-Q4_K_XL 75 (llama.cpp at its best
    --n-cpu-moe: 90.5, 54.8 at 8K).  So the 4-bit file where it fits in memory beside the system or on a card that
    holds it, else the 3-bit one."""
    if shared:
        return "UD-Q4_K_XL" if ram >= 48 else "UD-IQ3_XXS"
    return "UD-Q4_K_XL" if vram_gb >= 20 and ram >= 32 else "UD-IQ3_XXS"


def hy4_size(ram: float, shared: bool, vram_gb: float) -> str:
    """Hy4-flash's size for this machine.  Measured on the Spark (121 GB shared, every expert in memory): Maya-M 14.2-15.0
    tok/s (22.7 drafting), Maya-XS 21.9 (28.7), Maya-XS's KL against Maya-M 0.10-0.12 (87-89% the same top token);
    Maya-XS on a 12 GB card and 32-64 GB Macs.  So Maya-M where a GPU shares 96 GB or more, else Maya-XS."""
    return "Maya-M" if shared and ram >= 96 else "Maya-XS"


SIZE_RULES = {"flint": "flint_size", "lightning": "lightning_size", "gemma4": "gemma4_size",
              "glm53": "glm53_size", "hy4flash": "hy4_size"}   # (by name: tests patch them)
# (GigaChat4: Q4_K_M however much memory - setup never suggests a Q8_0, the speed is worth more; Q6_K and Q8_0 are in the
# size menu: measured on the Spark, Q8_0 48.0 tok/s and Q6_K 51.6 against Q4_K_M's 60.3, Q4_K_M's KL against Q8_0
# 0.028-0.116, Q6_K's 0.008-0.028)


def ask_momoe_size(a, family: str, q: str, ram: float) -> str:
    """momoe_setup's size: setup's choice `q` (its rule for this machine), and in a terminal without --model / --yes
    every size listed (what it is, its download, the memory it wants) with q pre-selected."""
    sizes = momoe_sizes(family)
    if getattr(a, "model", None) or getattr(a, "yes", False) or len(sizes) < 2 or not sys.stdin.isatty():
        return q
    names = list(sizes)
    say()
    say(f"  {momoe_title(family)} sizes (setup's choice for {ram:.0f} GB: {size_of(q)}):")
    for i, m in enumerate(names, 1):
        about, need = sizes[m]
        gb = sum(f[2] or 0 for f in momoe_files(family, m)) / 1e9
        fit = "" if ram >= need else f"   <- wants ~{need} GB, this machine has {ram:.0f} (read from the SSD: slower)"
        say(f"  {i}) {size_of(m):12s} {about}; download {gb:.1f} GB{fit}")
    return names[int(ask("Which size?", [str(i) for i in range(1, len(names) + 1)], str(names.index(q) + 1), False)) - 1]


def momoe_title(family: str) -> str:
    return (GGML_FAMILIES.get(family) or FAMILIES[family])["title"]


# the families momoe_setup offers, in its menu's order (NVFP4's packs are Strata's own format: its engine only)
MOMOE_MENU = ("ornith", "qwen36", "qwen36-bartowski", "kat-coder", "qwen", "swift", "coder", "unsloth", "bolt",
              "ornith122", "glm53", "ling32air", "ling3", "ling3sante", "minimax31", "mimo26", "mimo25", "flint", "lightning", "gemma4",
              "qwen4", "gigachat4", "hy4flash", "nemochonk", "lfm25", "lfm25-8b",
              "deepseek41-1214", "deepseek41")


def momoe_menu(a, ram: float) -> str:
    """--family, else a menu of every family momoe_setup installs, the first whose suggested size fits the memory
    pre-selected (Ornith-1.5 where it fits: the one tested most on Macs)."""
    if a.family:
        if a.family not in MOMOE_MENU and a.family not in INKLING_FAMILIES:
            fail(f"--family {a.family}: not on this machine (Strata's engine on a PC with its own graphics card only)",
                 "families here: " + ", ".join([*MOMOE_MENU, *INKLING_FAMILIES]))
        return a.family
    fits = [f for f in MOMOE_MENU if momoe_sizes(f)[momoe_size(f, None, ram)][1] <= ram]
    rec = next((f for f in ("ornith", "lfm25", "lfm25-8b") if f in fits), MOMOE_MENU[0])
    say()
    for i, f in enumerate(MOMOE_MENU, 1):
        q = momoe_size(f, None, ram)
        need = momoe_sizes(f)[q][1]
        say(f"  {i}) {momoe_title(f):28s} {size_of(q):11s} needs ~{need} GB" + ("" if f in fits else
            f"   <- this machine has {ram:.0f} GB: experts read from the SSD (slower)"))
    extra = list(INKLING_FAMILIES)                     # Inkling-2-Mini: its own engine (strata-inkling) here too
    for i, f in enumerate(extra, len(MOMOE_MENU) + 1):
        d = INKLING_FAMILIES[f]
        say(f"  {i}) {d['title']:28s} {d['default']:11s} needs ~{d['models'][d['default']]['ram_gb']} GB   [its own engine]")
    pick = int(ask("Which model?", [str(i) for i in range(1, len(MOMOE_MENU) + len(extra) + 1)],
                   str(MOMOE_MENU.index(rec) + 1), a.yes))
    return MOMOE_MENU[pick - 1] if pick <= len(MOMOE_MENU) else extra[pick - len(MOMOE_MENU) - 1]


def staging_gib(files: list) -> float:
    """The engine's staging copy of one layer's routed experts (a big prompt batch reads them from it), GiB: the largest
    layer's *_exps tensors."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    per = {}
    for f in files:
        for t in GGUFFile(f).tensors:
            m = re.match(r"blk\.(\d+)\..*_exps\.weight$", t.name)
            if m:
                per[int(m.group(1))] = per.get(int(m.group(1)), 0) + (t.expected_bytes() or 0)
    return max(per.values(), default=0) / 2**30


def kv_bytes_per_token(files: list) -> int:
    """The KV cache a token takes (keys and values, f16) in the model's attention layers, from its metadata: the
    layers with KV heads (a per-layer list), else one in full_attention_interval, else every block; 0 when unknown."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    md = GGUFFile(files[0]).metadata
    a = md.get("general.architecture", "")
    if a == "deepseek41":                               # only its KV sources keep rows past the window: one (512 wide,
        ratios = md.get(f"{a}.attention.compress_ratios") or []   # with its 128-wide index key) per ratio positions, f16
        src = md.get(f"{a}.kv_source_layer_ids") or md.get(f"{a}.attention.kv_source_layers") or []
        hd = int(md.get(f"{a}.attention.key_length") or 0) + int(md.get(f"{a}.attention.indexer.key_length") or 0)
        return int(sum(hd * 2 / int(ratios[i]) for i in src if i < len(ratios) and ratios[i]))
    kv = md.get(f"{a}.attention.head_count_kv")
    blocks = int(md.get(f"{a}.block_count", 0) or 0)
    head = int(md.get(f"{a}.attention.key_length") or 0) or (
        int(md.get(f"{a}.embedding_length", 0) or 0) // max(1, int(md.get(f"{a}.attention.head_count", 1) or 1)))
    swa = md.get(f"{a}.attention.sliding_window_pattern")
    if isinstance(swa, list):                           # flint, gemma4: only the full-attention blocks keep every
        kvs = kv if isinstance(kv, list) else [kv] * blocks   # position (the others: kv_ring_gib); gemma4: KV heads
        return sum(int(kvs[i] or 0) for i in range(min(blocks, len(swa))) if not swa[i]) * head * 2 * 2   # per block
    if isinstance(kv, list):
        return sum(int(x) for x in kv) * head * 2 * 2
    every = int(md.get(f"{a}.full_attention_interval", 0) or 0)
    layers = blocks // every if every else blocks
    return layers * int(kv or 0) * head * 2 * 2


KV_RING_ROWS = 2048                                    # a sliding-window block's ring: the window and the largest
                                                       # batch, rounded up (src/metal: flint's swa_rows, <= 2048)


def kv_ring_gib(files: list) -> float:
    """The fixed KV cache of the sliding-window blocks that keep only a ring of positions (flint), GiB; 0 for others."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    md = GGUFFile(files[0]).metadata
    a = md.get("general.architecture", "")
    swa = md.get(f"{a}.attention.sliding_window_pattern")
    if not isinstance(swa, list):
        return 0.0
    blocks = int(md.get(f"{a}.block_count", 0) or 0)
    head = int(md.get(f"{a}.attention.key_length_swa") or md.get(f"{a}.attention.key_length") or 0)   # (gemma4: its
    kv = md.get(f"{a}.attention.head_count_kv")                                                        # own size)
    kvs = kv if isinstance(kv, list) else [kv] * blocks
    return sum(int(kvs[i] or 0) for i in range(min(blocks, len(swa))) if swa[i]) * KV_RING_ROWS * head * 2 * 2 / 2**30


def model_context_limit(files: list) -> int:
    """The context the model was trained for (its GGUF's <arch>.context_length), 0 when the file does not say."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    md = GGUFFile(files[0]).metadata
    return int(md.get(f"{md.get('general.architecture', '')}.context_length") or 0)


# Each family's trained context (its GGUF's <arch>.context_length), for the options list when no file is given
# (momoe options --family F; with --gguf FILE the file's own).  Read from the files on 2026-12-31; a family not here
# is taken as 256K.  tools/test_setup_context.py checks them against the files where they are.
TRAINED_CONTEXT = {
    "qwen4": 1048576, "glm53": 1048576, "gigachat4": 1048576, "nemochonk": 1048576, "hy4flash": 1048576,
    "minimax31": 1048576, "mimo26": 1048576, "lightning": 1048576, "deepseek41": 1048576, "deepseek41-1214": 1048576,
    "lfm25": 131072,
    "bolt": 262144, "ornith122": 262144, "ling3": 262144, "ling3sante": 262144, "ling32air": 262144, "flint": 262144,
    "gemma4": 262144, "qwen": 262144, "swift": 262144, "coder": 262144, "qwen36": 262144, "ornith": 262144,
    "qwen36-bartowski": 262144, "kat-coder": 262144,
}
# the engines a family was run on past 256K (a long prompt read and answered); others are offered there as untested.
# qwen4 on momoe-cuda: the DGX Spark, UD-Q4_K_XL at --ctx 1048576 (57 GB of GPU memory), a fact 397K tokens back found
# (prompts of 26K, 198K and 397K read at 1271, 982 and 649 tok/s; writing at 397K ~22 tok/s), 2026-12-31
# strata-q4: the RTX 4070 Ti, UD-Q4_K_XL, --max-context 1048576, int8 cache: the fact found at 26K, 198K, 397K and 989K
# (the later prompts reusing the earlier's prefix; 3,118 -> 1,563 tok/s), 2026-12-31
LONG_CONTEXT_TESTED: dict = {"qwen4": ("momoe-cuda", "strata-q4")}


def trained_context(family: str, gguf: str | None = None) -> int:
    """The context a model was trained for: its file's (a local --gguf), else the family's (TRAINED_CONTEXT), else
    256K."""
    if gguf and Path(gguf).is_file():
        try:
            n = model_context_limit([Path(gguf)])
            if n:
                return n
        except Exception:                              # (a file the reader cannot parse: the family's figure)
            pass
    return TRAINED_CONTEXT.get(family, 262144)


def ggml_context_choices(limit: int, rec: int) -> list:
    """The sizes offered for Momoe's ggml engine: setup's usual ones up to the model's limit, the limit itself last, and
    the recommended size (a family's own value can be another number)."""
    cs = [c for c in CONTEXTS if not limit or c < limit] + ([limit] if limit else [])
    return sorted(set(cs + ([rec] if not limit or rec <= limit else [])))


def ask_ggml_context(files: list, rec: int, w: tuple, kvt: int, mac: bool, unified: bool, ram: float, gpu: dict,
                     fam: dict, mac_pool=None) -> int:
    """The context, asked (Momoe's ggml engine, an interactive setup without --context): each size up to the model's
    limit with the KV cache it takes and what that leaves for the experts - on a Mac its expert pool (mac_pool(ctx)),
    on a GPU that shares the memory the memory left beside the engine's reserve, on a card of its own the card's
    memory; `rec` (setup's own choice) is the default."""
    limit = model_context_limit(files)
    cs = ggml_context_choices(limit, rec)
    exps, dense = w
    say()
    say("  Context length = how much text the model can see at once (your chat, files, tool output).")
    say(f"  This model was trained for {limit:,} tokens. A longer context takes more memory for its KV cache, which"
        if limit else "  A longer context takes more memory for its KV cache, which")
    say(f"  leaves less for the experts ({exps:.0f} GiB of them; the ones that do not fit are read as needed, slower):")
    for i, c in enumerate(cs, 1):
        kv = kvt * c / 2**30
        if mac:
            p = mac_pool(c) if mac_pool else None
            room = "every expert in memory" if p is None else f"a {p} GiB expert pool"
        elif unified:
            left = ram - fam.get("uma_reserve_gib", 10) - dense - kv
            room = f"~{max(0.0, left):.0f} GiB of memory left for them"
        else:
            left = gpu["vram_gb"] - dense - kv - 1.5
            room = f"~{max(0.0, left):.0f} GiB of the card left for them"
        name = f"{c // 1024}K" if c % 1024 == 0 else f"{c:,}"
        note = ("   (recommended)" if c == rec else "") + ("   (the model's limit)" if c == limit else "")
        say(f"  {i}) {name} tokens: KV cache about {kv:.1f} GiB, {room}{note}")
    return cs[int(ask("Context?", [str(i) for i in range(1, len(cs) + 1)], str(cs.index(rec) + 1), False)) - 1]


def weights_gib(files: list) -> tuple:
    """A model's routed experts (the tensors named *_exps) and its other weights the GPU holds, GiB: not the PLE table,
    whose rows the CPU reads from the file; the MTP layer's experts with the others (the engine loads that layer
    whole: GLM-5.3-Flash's 2.4 GiB, measured as its 9.8 GiB of dense weights)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    first = GGUFFile(files[0])
    arch = first.metadata.get("general.architecture", "")
    n_blocks = int(first.metadata.get(f"{arch}.block_count", 0) or 0)
    mtp0 = n_blocks - int(first.metadata.get(f"{arch}.nextn_predict_layers", 0) or 0)
    exps = rest = 0
    for f in files:
        for t in (first if f == files[0] else GGUFFile(f)).tensors:
            m = re.match(r"blk\.(\d+)\.", t.name)
            mtp = m is not None and int(m.group(1)) >= mtp0
            if "_exps" in t.name and not mtp:
                exps += t.expected_bytes() or 0
            elif t.name != "per_layer_token_embd.weight":
                rest += t.expected_bytes() or 0
    return exps / 2**30, rest / 2**30


# The image encoders the Qwen families take from their repositories without a pin in FAMILIES: (bytes, SHA-256) as
# Hugging Face publishes them at the pinned revisions (2026-12-25; the same as the copies on firefly)
MMPROJ_PINS = {
    "mmproj-Qwen3.8-Flash-Next-BF16.gguf": (907543008, "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0"),
    "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf": (907543520, "cd1140f4abba943ce8d9fa92fed8407e389954d26907efde7b72153c75bd8a60"),
    "mmproj-Qwen_Qwen3.6-35B-A3B-bf16.gguf": (902822240, "1c625f05cd52e90abc76a5f756226c3a5fe279593379c22f6c6846c970a0cd18"),
    "mmproj-Ornith-1.5-35B-A3B-bf16.gguf": (902822240, "eef27583f74f2990b7a3d97119a0b67c05aeb48c92dde9466f050e30bf1a3595"),
}


def momoe_mmproj(family: str, fam: dict):
    """A family's image encoder for Momoe's ggml engine: (url, file name, bytes, SHA-256), or None (text only).  The
    ggml families pin theirs (GGML_FAMILIES' "mmproj"); the Qwen families use the one setup pins for Strata's engine."""
    if family in GGML_FAMILIES:
        if not fam.get("mmproj"):
            return None
        name, size, sha = fam["mmproj"]
        return fam["hf"] + name, name, size, sha
    if fam.get("mmproj") and fam.get("mmproj_hf"):
        pin = (fam.get("sha256") or {}).get(fam["mmproj"]) or MMPROJ_PINS.get(fam["mmproj"]) or (None, None)
        return fam["mmproj_hf"] + fam["mmproj"], fam["mmproj"], pin[0], pin[1]
    return None


def build_momoe_vision(cuda: tuple | None = None) -> Path:
    """The image encoder for Momoe's ggml engine: tools/vision from VISION_LLAMA_COMMIT, on the CPU (a separate card
    keeps its memory for the experts); on a Mac with Metal (its GPU shares the memory, and an M1's CPU has no BF16:
    a picture took ~50 s there, 1.8 s on the GPU); cuda (nvcc, archs): with CUDA, for a GPU that shares the system's
    memory (the DGX Spark: 30-50 s a picture on its CPU, 1.7-2.7 s on the GPU).  Compiled once, and again when
    tools/vision or the commit changes."""
    mac = sys.platform == "darwin"
    bdir = ROOT / ("build-vision-momoe-cuda" if cuda else "build-vision-momoe")
    exe, stamp = bdir / "bin" / VEXE, bdir / "BUILD.json"
    src = source_hash(VISION_SOURCES) + "-" + VISION_LLAMA_COMMIT[:12] + ("-metal" if mac else "") + \
        (f"-cuda{cuda[1]}" if cuda else "")
    if exe.exists() and stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")).get("src") == src:
        ok(f"image encoder already built: {exe}")
        return exe
    if cuda and not cuda[0]:                           # the release's encoder is not for this source: no nvcc to compile it
        fail("the image encoder has to be compiled with CUDA here, and no CUDA toolkit (nvcc) was found",
             "install NVIDIA's CUDA toolkit 13 and run setup again, or set it up without pictures (--vision no)")
    llama = get_llama_cpp(VISION_LLAMA_COMMIT, "llama.cpp-vision")
    say("  Compiling the image encoder (" + ("with CUDA, 10-20 minutes" if cuda else "a few minutes") + ", once) ...")
    defs = [f"-DLLAMA_DIR={llama}", f"-DSTRATA_VISION_CUDA={'ON' if cuda else 'OFF'}",
            f"-DSTRATA_VISION_METAL={'ON' if mac else 'OFF'}", f"-DSTRATA_PORTABLE={'ON' if RELEASE_BUILD else 'OFF'}", *host_compiler_defs(bool(cuda))]
    if RELEASE_BUILD and mac:                          # the macOS release (release/build-macos.sh): Accelerate's cblas_sgemm,
        defs.append("-DGGML_BLAS=OFF")                 # ggml's BLAS backend, is macOS 13.3+; the encoder runs on Metal
    if cuda:
        defs += [f"-DCMAKE_CUDA_ARCHITECTURES={cuda[1]}", f"-DCMAKE_CUDA_COMPILER={cuda[0]}", *toolkit_root_defs(cuda[0])]
    cmake_build(ROOT / "tools" / "vision", bdir, "strata-vision", defs, find_vcvars() if WIN else None,   # (Windows: MSVC's)
                "build-vision-momoe.bat")
    if not exe.exists():
        fail("the image encoder did not build", f"see the output above (build folder {bdir})")
    stamp.write_text(json.dumps({"src": src}), encoding="utf-8")
    ok(f"image encoder: {exe}")
    return exe


def momoe_vision(a, family: str, fam: dict, folder: Path, model: Path, cuda: tuple | None = None):
    """Pictures on Momoe's ggml engine (opt-in: --vision yes, or yes to the question; --yes alone keeps them off): the
    family's image encoder file (pinned), the encoder program, and the config's "vision" section; None: text only.
    The encoder runs on the GPU on a Mac and, with cuda (nvcc, archs), on a GPU that shares the system's memory."""
    mm = momoe_mmproj(family, fam)
    asked = getattr(a, "vision", None)
    mac = sys.platform == "darwin"
    on_gpu = mac or cuda is not None
    if mm is None:
        if asked not in (None, "no", "none"):
            warn(f"--vision: {fam['title']} has no image encoder: text only")
        return None
    if asked in ("no", "none"):
        return None
    if mac and 0 < mac_major() < 14:
        # Metal has no BF16 before macOS 14 (MSL 3.1): the GPU encoder stopped at its first picture (kernel_mul_mm_bf16_f32
        # missing), and on the CPU one picture took over 300 s (an 8 GB M1, macOS 11.7).  Text only, saying why.
        msg = (f"Pictures: off on this Mac (macOS {platform.mac_ver()[0]}): they need macOS 14 or newer. Before it the "
               "Mac's GPU cannot run the image encoder's BF16 math, and on the CPU a picture takes minutes. Text works as usual.")
        warn(msg) if asked is not None else say("  " + msg)
        return None
    if asked is None:
        say()
        say(f"  Images: {fam['title']} can also read pictures (screenshots, photos, scanned pages). This adds a "
            f"{(mm[2] or 9e8) / 1e9:.1f} GB download and an image encoder compiled here, which runs on the "
            + ("GPU (a second or two a picture)." if on_gpu else
               "CPU (a few seconds a picture; the GPU keeps its memory for the experts)."))
        if ask("Do you want images?", ["y", "n"], "n", a.yes) != "y":
            return None
    elif asked == "gpu" and not on_gpu:
        say("  The image encoder of Momoe's ggml engine runs on the CPU (--vision gpu is read as yes)")
    url, name, size, sha = mm
    f = own_file(folder, name)
    own = getattr(a, "gguf_dir", None) or name in OWN_FILES
    if own and not f.exists():
        fail(f"{f} is missing (the image encoder)", f"put {name} in {folder}, or drop --gguf-dir to download it")
    if not own and not (f.exists() and done(f)):
        download(url, f, pin=(size, sha) if size and sha else None)
    if sha and name in OWN_FILES:                      # (--mmproj FILE: checked to belong to the model, companion_check;
        say(f"  {f.name}: your own image encoder, used as it is")   # another quantization than the one setup pins is fine)
    elif sha:
        verify_sha256(f, size, sha, own=bool(own))
    enc = build_momoe_vision(cuda)
    ok("images: on (the encoder on the " + ("GPU)" if on_gpu else "CPU)"))
    n = getattr(a, "vision_tokens", None)              # --vision-tokens N: the most image tokens a picture becomes
    if n is not None and n < 1:
        fail(f"--vision-tokens {n}: give a number of tokens, 1 or more")
    v = {"exe": str(enc), "mmproj": str(f), "model": str(model), "gpu": on_gpu, "max_tokens": n or 300}
    if qwen35_vision(family):                          # (at 300 they misread text in a picture; mtmd asks for 1,024)
        if n is not None and n < QWEN35_VISION_TOKENS:
            warn(f"--vision-tokens {n}: {fam['title']} needs at least {QWEN35_VISION_TOKENS} to read text in a picture: "
                 f"{QWEN35_VISION_TOKENS}")
        v["max_tokens"] = max(n or 0, QWEN35_VISION_TOKENS)
        v["min_tokens"] = QWEN35_VISION_TOKENS
    elif family == "gemma4" and v["max_tokens"] > 512:  # a Gemma 4 picture is read in one batch: none larger
        warn(f"--vision-tokens {n}: Gemma 4 reads a picture in one batch of at most 512 tokens: 512")
        v["max_tokens"] = 512
    if n is not None:
        ok(f"images: up to {v['max_tokens']} image tokens per picture (--vision-tokens)")
    if not on_gpu:
        v["threads"] = max(1, (os.cpu_count() or 8) // 2)
    return v


def drafter_of(fam: dict, family: str, mac: bool, own_mtp: bool):
    """What a model drafts with on Momoe's ggml engine here, and the GiB it holds beside the model: (what, GiB), or None."""
    if own_mtp:
        return "its own MTP layer (in the model file)", 0.0
    if mac and family in FAMILIES:
        return "a draft layer made from the original Qwen checkpoint's MTP tensors (a ~5 GB download, 0.9 GB)", 0.9
    if fam.get("drafter") and fam["drafter"][0] in OWN_FILES:
        return f"your drafter file ({fam['drafter'][0]})", fam["drafter"][3]
    if fam.get("drafter") and fam["drafter"][0] in EXTRA_FILES:
        size = EXTRA_FILES[fam["drafter"][0]][1] / 1e9
        size = f"{size:.0f} GB" if size >= 1 else f"{size * 1000:.0f} MB"
        what = "the DFlash 2 drafter" if fam["drafter"][2] == "--dflash" else "its MTP block"
        return f"{what}, in {EXTRA_FILES[fam['drafter'][0]][0]}'s file (a {size} download)", fam["drafter"][3]
    if fam.get("drafter"):
        return f"the DSpark drafter (an {DSV41_ALL_FILES[fam['drafter'][0]][0] / 1e9:.0f} GB download)", fam["drafter"][3]
    if fam.get("draft_args") or "--mtp" in list(fam.get("engine_args", [])) + list(fam.get("mac_args", []) if mac else []):
        return "its own MTP block (in the model file)", 0.0
    return None


def draft_choice(a, fam: dict, family: str, mac: bool, unified: bool, gpu, ram: float, paths: list, own_mtp: bool,
                 tag: str):
    """Drafting on (True) or off (False) as chosen: --draft, else asked (setup in a terminal, a model with a drafter) with
    what this machine's memory holds of the model with and without the drafter, else an earlier config's choice; None:
    setup's measured rules decide (as before the option)."""
    has = drafter_of(fam, family, mac, own_mtp)
    mac_layer = mac and family in FAMILIES and not own_mtp   # a Mac's Flash-Next draft layer, not the family's drafter file
    if has and not mac_layer and fam.get("drafter_unified_only") and not (unified and (not mac or fam.get("drafter_mac"))):
        has = None                                     # (Hy4's MTP block: measured only where the GPU shares the memory;
                                                       # drafter_mac: a Mac too, when asked)
    asked = getattr(a, "draft", None)
    if asked in ("on", "off"):
        if not has:
            warn(f"--draft {asked}: {fam['title']} has no draft layer on this machine: not used")
            return None
        return asked == "on"
    if not has:
        return None
    prior = None                                       # a choice made in an earlier setup run of this model
    name = getattr(a, "config_name", None)
    for p in (config_path_for(name, tag) if isinstance(name, str) and name else None, config_dir() / f"{tag.lower()}.json"):
        if p and p.exists():
            try:
                prior = json.loads(p.read_text(encoding="utf-8-sig")).get("draft")
            except (OSError, ValueError):
                prior = None
            break
    if getattr(a, "yes", False) or not sys.stdin.isatty():
        return None if prior not in ("on", "off") else prior == "on"
    what, dgib = has
    experts, rest = weights_gib(paths)
    if family in DSV41_FAMILIES:
        rest += staging_gib(paths)
    if mac:                                            # what the pool holds without and with the drafter (as below)
        def held(extra):
            pool = mac_pool_gib(ram, experts, rest + extra)
            if pool is not None and fam.get("mac_margin_gib"):
                pool = max(3, pool - fam["mac_margin_gib"])
            return experts if pool is None else min(experts, pool)
        room = f"this Mac has {ram:.0f} GB, about {MAC_GPU_SHARE * ram:.0f} GiB of it usable by the GPU"
    elif unified:
        def held(extra):
            return max(0.0, min(experts, ram - fam.get("uma_reserve_gib", 10) - rest - extra))
        room = f"this machine has {ram:.0f} GB shared by the CPU and GPU"
    else:
        def held(extra):
            return max(0.0, min(experts, gpu["vram_gb"] - rest - 2.0 - extra))
        room = f"the card has {gpu['vram_gb']:.0f} GB (the experts it cannot hold come from {ram:.0f} GB of RAM and the SSD)"
    h0, h1 = held(0.0), held(dgib)
    # setup's measured rules: what it would choose without asking (see where use_draft is None below)
    if own_mtp:
        suggest = True
    elif fam.get("drafter"):
        suggest = unified and not mac and not fam.get("draft_opt_in")
    elif mac and family in FAMILIES:
        suggest = h0 < experts
    elif fam.get("draft_args"):
        suggest = (unified and not mac) or (mac and h1 >= 0.9 * experts)
    else:
        suggest = not (mac and h0 < 0.15 * experts)
    if prior in ("on", "off"):
        suggest = prior == "on"
    say()
    say(f"  Drafting: {fam['title']} can use {what}. It proposes several tokens a step and the model keeps the ones it")
    say("  would have written itself, so the answer is the same; it pays when most of the experts are in memory, and from")
    say("  the SSD it can be slower.")
    say(f"  The model: {experts:.0f} GiB of experts and {rest:.1f} GiB of other weights; {room}.")
    say(f"  Without drafting its memory holds about {h0:.0f} GiB of the experts ({100 * h0 / experts:.0f}%)" +
        (f", with the drafter's {dgib:.1f} GiB {h1:.0f} GiB ({100 * h1 / experts:.0f}%)." if dgib else ", the same with it."))
    if family in DSV41_FAMILIES:
        say("  Measured: on the DGX Spark (77 GiB of experts with it) chat 16.0 -> 19.2 tok/s; on a 64 GB Mac (20 GiB) "
            "+5-11% writing, 4-5% slower prompts.")
    return ask("  Use drafting? (y / n)", ["y", "n"], "y" if suggest else "n", False) == "y"


# Several requests at once on Momoe's ggml engine (opt-in, --parallel N: the engine's batch slots): the model kinds its
# slots run (the Qwen3.6 architecture, qwen35moe, and Qwen4's, qwen4exp: Flash-Next, its fine-tunes, Qwen4-35B), with
# every expert in memory or not (the slots read the missing ones as a request alone does).  Each slot holds a whole
# conversation's cache at the config's context, and its recurrent state (~0.06-0.08 GB).  Measured with Ornith-1.5
# IQ4_XS, 300-token answers, 4 requests at once: 164 tok/s in all on the DGX Spark against 95 one after another, 160
# against 93 on the M1 Ultra
GGML_SLOT_FAMILIES = ("qwen36", "ornith", "qwen36-bartowski", "kat-coder", "ornith122",
                      "qwen", "swift", "coder", "unsloth", "qwen4")
GGML_SLOT_STATE_GIB = 0.08


def ggml_slot_gib(ctx: int, kvt: int) -> float:
    """One batch slot of the ggml engine: a conversation's cache at this context and its recurrent state."""
    return ctx * kvt / 2**30 + GGML_SLOT_STATE_GIB


def ggml_parallel(n: int, family: str | None, title: str, ctx: int, kvt: int) -> tuple[int, str, bool]:
    """--parallel N on the ggml engine: (the config's "parallel", what to say, whether it is a warning)."""
    if n <= 1:
        return 1, "parallel requests: one at a time (--parallel 1)", False
    if family not in GGML_SLOT_FAMILIES:
        return 1, (f"--parallel {n}: {title} answers one request at a time on this engine (several at once: the Qwen3.6, "
                   "Ornith, KAT-Coder, Flash-Next and Qwen4 families so far); left at one at a time"), True
    return n, (f"{n} requests at once (opt-in): each conversation's cache takes ~{ggml_slot_gib(ctx, kvt):.1f} GB at "
               f"{ctx // 1024}K; a request alone keeps its drafts"), False


def mac_pool_with_slots(pool, room) -> tuple:
    """A Mac's expert pool beside N slots: room = the pool mac_pool_gib gives with their caches counted (None: every
    expert still fits).  (the pool to write or None, a note or None)."""
    if room is None:
        return pool, None
    if pool is None or room < pool:
        return room, (f"the expert pool is {room} GiB to make room for the slots' caches (the rest of the experts are read "
                      "from the SSD as needed)")
    return pool, None


def momoe_setup(a, data: Path, port: int, family: str | None = None) -> int:
    """A model on Momoe's ggml engine: momoe-metal on an Apple Silicon Mac, momoe-cuda on Linux or Windows with an NVIDIA card.
    Every GGUF family: the ggml families (Bolt, GLM-5.3-Flash, LFM2.5) everywhere, the Qwen families on a Mac and on a
    GPU that shares the system's memory (the DGX Spark, a Jetson: Strata's engine is not built there).  The machine,
    the size, the engine compiled here, the files (pinned sizes and SHA-256 where setup has them), the tokenizer, the
    config (the model card's sampling), then the start.  On CUDA the engine sizes its expert pool itself; on a Mac
    the experts that do not fit beside macOS (MAC_KEEP_GIB) are read from the SSD (--pool-gib, --nocache)."""
    mac = sys.platform == "darwin"
    step(1, "checking your " + ("Mac" if mac else "PC"))
    # (Windows: momoe-cuda with Visual Studio's compiler, build_momoe_cuda_windows; an NVIDIA card, as on Linux)
    if mac:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        ram = mac_memory_gib()
        say(f"  {chip or 'unknown chip'}, {ram:.0f} GB of memory")
        if platform.machine() != "arm64":
            # platform.machine() is the Python's build: an Intel Python through Rosetta says x86_64 on an M1 (upstream #3894),
            # and the engine it compiles would be an Intel one
            arm = subprocess.run(["sysctl", "-n", "hw.optional.arm64"], capture_output=True, text=True).stdout.strip() == "1"
            if arm or chip.startswith("Apple"):
                fail("the Python that runs setup is an Intel build running through Rosetta (the engine is compiled for "
                     "this Python's chip)", "run setup with the Apple Silicon Python from python.org or Homebrew "
                     "(/opt/homebrew/bin/python3)")
            fail("Momoe on a Mac needs Apple Silicon (M1 or later)")
        if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
            fail("Xcode's command line tools are not installed (the engine is compiled here)",
                 "install them with:  xcode-select --install   then run momoe setup again")
        for opt in ("gpu", "gpus", "backend", "kv"):
            if getattr(a, opt, None):
                warn(f"--{opt.replace('_', '-')}: not used on a Mac")
        gpu, unified = None, True
    else:
        found = [g for g in gpus() if gpu_problem(g) is None]
        if not found:
            fail("no NVIDIA card Momoe can use: Momoe's ggml engine needs one (nvidia-smi lists none, or none is new "
                 "enough)")
        if a.gpu is not None:
            gpu = next((g for g in found if g["index"] == a.gpu), None)
            if gpu is None:
                fail(f"--gpu {a.gpu}: no such NVIDIA card here", "cards: " + ", ".join(str(g["index"]) for g in found))
        else:                                        # the most memory; of equal ones the newer card (an RTX 4070
            gpu = max(found, key=lambda g: (round(g["vram_gb"]), int(g["arch"]) if str(g.get("arch", "")).isdigit()
                                            else 0, -g["index"]))   # Ti before an RTX 3060, both 12 GB)
        ram = ram_gb()
        unified = gpu.get("unified", False)
        say(f"  {gpu_name(gpu)}; {ram:.0f} GB of RAM" + (" shared with the GPU" if unified else ""))
    if a.check:                                        # only this machine and what fits it: nothing is installed
        say()
        for f in (family,) if family else MOMOE_MENU:
            q = momoe_size(f, a.model if family else None, ram)
            need = momoe_sizes(f)[q][1]
            say(f"  {momoe_title(f):28s} {size_of(q):11s} needs ~{need} GB: "
                + ("fits" if need <= ram else f"this machine has {ram:.0f} GB: experts read from the SSD (slower)"))
        return 0
    family = family or momoe_menu(a, ram)
    if family in INKLING_FAMILIES:                     # picked from the menu: Inkling's own install (this machine checked)
        return inkling_shared_memory(a, data, port, family, checked=True)
    if family in FAMILIES and FAMILIES[family].get("ready"):
        fail(f"{FAMILIES[family]['title']}'s packs are Strata's own format: its engine runs them, on a PC with its own "
             "NVIDIA card", "UD-IQ4_XS is about the same size: --family unsloth --model UD-IQ4_XS")
    fam = GGML_FAMILIES.get(family) or FAMILIES[family]
    cards = []                                         # several cards: a layer split, or the helper tier
    if a.gpus and not mac:
        sel = [g["index"] for g in found] if str(a.gpus).strip().lower() == "all" else named_gpus(None, a.gpus)
        cards = [g for i in sel for g in found if g["index"] == i]
        if len(cards) != len(sel) or len(cards) < 2:
            fail(f"--gpus {a.gpus}: name two or more of the cards Momoe can use", "cards: " +
                 ", ".join(f"{g['index']} ({gpu_name(g)})" for g in found))
    elif not mac and not unified and family in GGML_FAMILIES and gpu["vram_gb"] < fam["min_vram_gb"] and len(found) > 1:
        # (GLM-5.3-Flash on a 12 GB card: its dense weights, a pool and the prompt staging do not fit; two cards
        # share its layers - measured on an RTX 4070 Ti + RTX 3060)
        cards = sorted(found, key=lambda g: g["index"])     # (the server stages the faster card last: "auto")
        say(f"  {fam['title']} needs a card of about {fam['min_vram_gb']} GB: its layers are split across "
            + " + ".join(gpu_name(g) for g in cards) + " (--gpus to choose)")
    if a.helper_tier and len(cards) != 2:
        fail("--helper-tier takes two cards: --gpus MAIN,HELPER")
    q = momoe_size(family, a.model, ram)
    if family in SIZE_RULES and not a.model:
        q = globals()[SIZE_RULES[family]](ram, mac or unified, 0.0 if mac or unified else gpu["vram_gb"])
    q = ask_momoe_size(a, family, q, ram)
    need = momoe_sizes(family)[q][1]
    files = momoe_files(family, q)
    if ram < need:
        warn(f"{size_of(q)} wants about {need} GB of memory and this machine has {ram:.0f} GB: the experts that do not "
             "fit are read from the SSD (slower); close other programs")
    if not mac and not unified and family == "glm53":
        warn(f"{fam['title']} is {sum(f[2] or 0 for f in files) / 1e9:.0f} GB: with a separate card the experts the "
             "card cannot hold come from the file cache, and what the RAM cannot hold from the SSD (slower)")
    if not mac and not unified and family in GGML_FAMILIES and gpu["vram_gb"] < fam["min_vram_gb"] and not cards:
        warn(f"{fam['title']} wants a card of about {fam['min_vram_gb']} GB: on {gpu['vram_gb']:.0f} GB the dense weights, "
             "the compute buffers and the prompt staging leave little room for experts on the GPU (slower, or it does "
             "not start)")
    for opt in ("backend", "kv") if not mac else ():
        if getattr(a, opt, None):
            warn(f"--{opt.replace('_', '-')}: not used for {fam['title']} on Momoe's ggml engine")
    own_mtp = bool(fam.get("own_mtp"))
    nvcc, ggml_dirs = None, None
    prebuilt = release_ggml_ok(None if mac else {g["arch"] for g in found})   # the release's engine: nothing to compile
    if not mac and not prebuilt:
        nvcc, ver = find_nvcc()
        if not nvcc:
            fail("no CUDA toolkit (nvcc) was found: the engine is compiled here",
                 "install NVIDIA's CUDA toolkit (12.4 or newer), or set STRATA_NVCC=/path/to/nvcc, and run setup again")
    ok(f"model: {fam['title']} {size_of(q)}" + ("" if mac else f" on GPU {gpu['index']}"))
    if fam.get("license"):
        say(f"  Its license: {fam['license']}")

    if mac:
        step(2, "building the engine (momoe-metal)")
        pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES, "Python packages (cmake, the server's)")
        exe = ROOT / "build-metal" / "momoe-metal"
        if prebuilt:
            ok(f"{exe} (the release's)")
        else:
            need_source(ROOT / "src" / "metal" / "build.sh")
            run(["sh", str(ROOT / "src" / "metal" / "build.sh")])
            if not exe.exists():
                fail("the engine did not build", f"see {ROOT / 'build-metal' / 'cmake.build.log'}")
            stamp_ggml_build(exe.parent)               # what update_ggml_engines compares against
            ok(str(exe))
    elif family == "qwen4" and not unified and getattr(a, "vision", None) in (None, "no", "none"):
        # Momoe: Qwen4-35B-A3B on a separate NVIDIA card runs upstream Strata's engine at its shape from the GGUF:
        # measured on an RTX 4070 Ti (32K, no drafting): chat 93.5 / agent 101 tok/s, prompts 3,884 / 4,306 against
        # momoe-cuda's 52.6 / 56.8 and 1,710 / 1,983, the same top tokens as llama.cpp (100% / 96.9% against 99.2% / 97.7%).
        # Text only: --vision yes keeps momoe-cuda (its image encoder)
        step(2, "building Qwen4's engine (only what changed is compiled; the first build takes 10-20 minutes)")
        pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES, "Python packages (cmake, the server's)")
        exe = build_q4_engine(sorted({int(g["arch"]) for g in found}), a.yes)
        # its CUDA runtime's folders in the config, as momoe-cuda's below: the release's (the PC's own or NVIDIA's pip
        # packages, release_cuda_dirs), else the toolkit it was compiled with (none in a stamp from before: as before)
        try:
            q4meta = json.loads((exe.parent / Q4_STAMP).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            q4meta = {}
        ggml_dirs = release_cuda_dirs(a.yes) if q4meta.get("release") else q4meta.get("cuda_dirs") or None
    else:
        step(2, "building the engine (momoe-cuda: only what changed is compiled; the first build takes 10-20 minutes)")
        pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES, "Python packages (cmake, the server's)")
        exe = ROOT / "build-cuda" / GGML_CUDA_EXE
        archs = ";".join(sorted({g["arch"] for g in found}))
        if prebuilt:
            ggml_dirs = release_cuda_dirs(a.yes)
            ok(f"{exe} (the release's, for sm {archs.replace(';', ', ')} and more)")
        else:
            if WIN:                                    # Momoe: Visual Studio's build (no sh there)
                ggml_dirs = build_momoe_cuda_windows(nvcc, archs)
            else:
                env = dict(os.environ, NVCC=nvcc, CUDA_ARCHS=archs,
                           PATH=str(Path(nvcc).parent) + os.pathsep + os.environ.get("PATH", ""))
                need_source(ROOT / "src" / "metal" / "build_cuda.sh")
                run(["sh", str(ROOT / "src" / "metal" / "build_cuda.sh")], env=env)
            if not exe.exists():
                fail("the engine did not build", f"see {ROOT / 'build-cuda' / 'cmake.build.log'}")
            stamp_ggml_build(exe.parent, archs)        # what update_ggml_engines compares against (and builds for)
            ok(f"{exe} (CUDA {ver[0]}.{ver[1]}, sm {archs.replace(';', ', ')})")

    tag = fam["tag"] + size_of(q)
    own = getattr(a, "gguf_dir", None)                 # --gguf-dir: GGUF files you already have, never downloaded
    folder = Path(own).resolve() if own else Path(a.models_dir) / tag
    if family in DSV41_FAMILIES:                       # (the four-shard set where it is already here)
        files = dsv41_ggml_files(q, folder, files, family)
    paths = [folder / f[1] for f in files]
    known = sum(f[2] or 0 for f in files)
    step(3, f"{'checking' if own else 'downloading'} {fam['title']} {size_of(q)}"
            + (f" ({known / 1e9:.1f} GB" + (f", {len(files)} files)" if len(files) > 1 else ")") if known else ""))
    say(f"  The model {'files are' if own else 'goes'} in {folder}")
    for (url, name, size, sha), f in zip(files, paths):
        if own:                                        # (setup never deletes or rewrites a file of yours)
            if not f.exists():
                fail(f"{f} is missing", f"put {name} in {folder}, or drop --gguf-dir to download it")
            if sha:
                verify_sha256(f, *dsv41_pin(f, size, sha, own), own=True)
            continue
        if f.exists() and not done(f) and f.stat().st_size in [x[0] for x in PREVIOUS_FILES.get(f.name, ())]:
            verify_sha256(f, size, sha)                # (an earlier pin's whole file, not a download to continue)
            continue
        if not (f.exists() and done(f)):
            # the original Flash-Next's shard 2 is the same file for all its sizes and the Coder's: one already here
            other = [p for p in Path(a.models_dir).glob("*/Qwen3.8-Flash-Next-GSQ-RCO-*-00002-of-00002.gguf") if done(p)]
            if family == "hy4flash":                   # (Hy4: every Maya size's second file is the same Engram table)
                other = [p for p in Path(a.models_dir).glob("hy4flash-*/Hy4-Flash-*" + HY4_TABLE[0])
                         if done(p) and p.stat().st_size == HY4_TABLE[1]]
            if family in ("qwen", "coder", "hy4flash") and name.endswith("00002-of-00002.gguf") and other and not f.exists():
                try:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    os.link(other[0], f)
                    mark(f)
                    ok(f"{name} shared with {other[0].parent.name} (identical file)")
                    continue
                except OSError:
                    pass
            download(url, f, pin=(size, sha) if size and sha else None)   # a wrong file repaired, not deleted
        if sha:
            verify_sha256(f, size, sha)
    check_shards(paths)
    ok("model file present" if len(paths) == 1 else f"model files present ({len(paths)})")
    def fetch_extra(name, sub):                        # a file beside the model's (DeepSeek's Engram table, its drafter):
        if name in OWN_FILES:                          # --draft FILE: the person's own, used where it is
            ok(f"{name}: {OWN_FILES[name].parent} (your own)")
            return OWN_FILES[name]
        size, sha = EXTRA_FILES[name][1:] if name in EXTRA_FILES else DSV41_ALL_FILES[name]   # (Hy4's MTP file)
                                                       # in its own folder, shared by the family's sizes; --gguf-dir:
        f = Path(a.models_dir) / sub / name            # yours, beside the shards or one folder up
        if own:
            mine = [d / name for d in (folder, folder.parent, folder.parent / sub) if (d / name).exists()]
            if not mine and not f.exists():
                fail(f"{name} is missing", f"put it beside the model's files ({folder}), or drop --gguf-dir to download it")
            f = mine[0] if mine else f
        url = (hf(EXTRA_FILES[name][0]) if name in EXTRA_FILES else dsv41_hf(name) if name in DSV41_ALL_FILES
               else fam["hf"]) + name
        if not own and f.exists() and f.name in REPLACE_PREVIOUS and previous_by_hash(f):
            # an earlier version setup replaces in its own folders: the current one downloaded beside it first, and put
            # in its place once checked - if that fails (offline), the earlier one is used as it is (its own settings)
            say(f"  {f.name} is {previous_by_hash(f)[2]}; downloading the current one")
            new = f.with_name(f.name + ".new")
            try:
                download(url, new, pin=(size, sha))
                os.replace(new, f)
                mark_file(new).unlink(missing_ok=True)
                mark(f, f"sha256 {sha}")
            except SystemExit:
                warn(f"{f.name}: the current one could not be downloaded; the earlier one is used as it is")
                return f
        if not own and not (f.exists() and done(f)):
            download(url, f, pin=(size, sha))
        # (with --gguf-dir a file found only in setup's own folder is checked as yours too: --gguf-dir never downloads,
        # so a file deleted there would only be missing on the next run)
        verify_sha256(f, size, sha, own=bool(own), also=DSV41_SHA_ALSO.get(name, ()))
        ok(f"{name}: {f.parent}")
        return f

    extras = [(fetch_extra(name, sub), flag) for name, sub, flag in fam.get("extra", ())]

    step(4, "the tokenizer")
    pack = data / "packs" / tag.lower()
    if not (pack / "tokenizer" / "vocab.json").exists():
        run([sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"), "--gguf", str(paths[0]), "--out", str(pack)],
            quiet=True)
    ok(str(pack / "tokenizer"))
    # a GPU that shares the system's memory runs the encoder there: compiled here with nvcc, or the release's (built for
    # the release's architectures, its BUILD.json)
    vcuda = None
    if unified and not mac:
        vcuda = (nvcc, archs) if nvcc else (None, json.loads((ROOT / "build-cuda" / "BUILD.json").read_text(
            encoding="utf-8"))["archs"]) if prebuilt else None
    vision = None if Path(str(exe)).name == Q4_EXE else \
        momoe_vision(a, family, fam, folder, paths[0], cuda=vcuda)   # (Qwen4's Strata engine: text only)
    if vision is None and getattr(a, "vision_tokens", None) is not None:
        warn("--vision-tokens: images are off for this model, so it is not used")

    use_draft = draft_choice(a, fam, family, mac, unified, gpu, ram, paths, own_mtp, tag) \
        if Path(str(exe)).name != Q4_EXE else {"on": True, "off": False}.get(getattr(a, "draft", None))
    # (None: the rules below; Qwen4 on engine-q4 drafts with its own draft layer unless --draft off)
    drafter_gib = 0.0                                  # (DeepSeek: its DSpark drafter, held beside the model)
    drafter_here = not fam.get("drafter_unified_only") or unified and (not mac or fam.get("drafter_mac"))
    drafter_on = False                                 # (a family's draft_args only with its drafter file)
    if fam.get("drafter") and drafter_here and (use_draft if use_draft is not None else
                                                unified and not mac and not fam.get("draft_opt_in")):
        name, sub, flag, drafter_gib = fam["drafter"]
        extras.append((fetch_extra(name, sub), flag))
        drafter_on = True
    elif getattr(a, "draft_file", None):
        warn(f"--draft {a.draft_file.name}: {fam['title']}'s drafter is used only on a GPU that shares the system's "
             "memory (the DGX Spark" + (", or a Mac when asked" if fam.get("drafter_mac") else "") + "): not here")
    draft = None
    if mac and family in FAMILIES and not own_mtp and use_draft is not False:
        # the Flash-Next families' files have no MTP layer: Strata's own draft layer, as its setup makes it on a PC
        # (the ~5 GB of MTP tensors from the original Qwen checkpoint, checked, the experts packed Q2_0: 0.9 GB).
        # Measured on an M4 Air (32 GB, IQ3_XXS, --mtp 3): 8.7-8.8 tok/s against 7.6 without; Q4_0 (1.6 GB): 7.6, its
        # pool a GiB smaller.  On the M1 Ultra, Unsloth's UD-IQ4_XS: 19.0 tok/s (36 GiB pool) against 12.4 (39 GiB)
        step(5, "the MTP draft layer")
        mtp = data / "mtp"
        draft = mtp / "mtp-q2_0.gguf"
        report = draft.with_name(draft.name + ".report.json")          # the packer writes it last
        corrupt = report.exists() and mtp_corrupt(mtp)
        if corrupt:
            warn("some MTP tensors are not the checkpoint's (a download mirror that ignored range requests, #327): "
                 "fetching them again and rebuilding the draft layer")
        if corrupt or not report.exists():
            say("  The MTP draft layer (it lets the model write several tokens a step) comes from the original Qwen")
            say("  checkpoint: only its ~5 GB of MTP tensors are downloaded.")
            env = dict(os.environ, STRATA_GGUF_PY=str(get_llama_cpp() / "gguf-py"))
            fetch_mtp(mtp, env)                                             # run again where it stopped (#3214)
            run([sys.executable, str(ROOT / "tools" / "mtp_pack.py"), "--src", str(mtp), "--experts", "q2_0",
                 "--out", str(draft)], env=env)
        ok(f"MTP draft layer: {draft}")

    step(6 if draft else 5, "the config")
    # the context: --context, the family's, else on a Mac 64K when every expert fits beside its KV cache, else 32K; at
    # most 16K where the memory is under 16 GB (a Jetson, an 8 GB Mac: the KV cache takes the experts' memory)
    pool, ctx = None, a.context or (fam.get("card_context") if cards else None) or fam.get("context") or 32768
    w, kvt, draft_gib = (0.0, 0.0), 0, 0.0
    if mac or not (a.context or a.yes):                # (read for the Mac's pool, or for the context question)
        w, kvt = weights_gib(paths), kv_bytes_per_token(paths)
        w = (w[0], w[1] + kv_ring_gib(paths) + drafter_gib)   # (flint's sliding-window rings, DeepSeek's drafter:
                                                               # held with the other weights)
    if mac:
        avail = mac_available_gib()
        if family in DSV41_FAMILIES:                     # its prompt's staging copy (one layer's 384 experts, 3.7 GiB at
            w = (w[0], w[1] + staging_gib(paths))      # 2.00 bpw) with them: on a 64 GB Mac a pool that left it out
                                                       # froze the machine (46 GiB of Metal memory, 2026-10-26)
        if vision and vision.get("gpu"):                # the image encoder on the GPU: held beside them too.  Measured on
            # the M1 Ultra (64 GB): the encoder's process peaks at its file + 0.15-0.2 GB, but the engine beside it needs
            # more room than that: GLM-5.3-Flash UD-IQ3_XXS ran with a 33 GiB pool alone and with pictures at 30, not 31
            # (Metal out of memory); Swift IQ3_XXS with every expert in memory ran out at the first picture
            w = (w[0], w[1] + Path(vision["mmproj"]).stat().st_size / 2**30 + 2.0)
        draft_gib = draft.stat().st_size / 2**30 if draft else 0.0
        draft0 = draft

        def mac_fit(fixed, quiet=False, picked=False):
            """The context and the expert pool for it: `fixed`, else 64K when every expert fits beside its KV cache,
            else 32K; at most 16K under 16 GB unless it was asked for (--context, or picked).  (pool, ctx, draft,
            draft_gib)"""
            d, dg, p, cx = draft0, draft_gib, None, fixed
            for c in ((fixed,) if fixed else (65536, 32768)):
                c = min(c, 16384) if ram < 16 and not a.context and not picked else c
                p, cx = mac_pool_gib(ram, *w, avail, kvt * c / 2**30, dg), c
                if p is not None and fam.get("mac_margin_gib"):
                    p = max(3, p - fam["mac_margin_gib"])
                elif p is None and fam.get("mac_margin_full_gib"):
                    # (hy4flash: its margin also where every expert would just fit - the M1 Ultra, 64 GB: ~45 GiB of
                    # Metal, where that Mac panicked once; a 30 GiB pool measured)
                    room = mac_pool_gib(ram, 1e9, w[1], avail, kvt * c / 2**30, dg) - fam["mac_margin_full_gib"]
                    p = max(3, room) if room < w[0] else None
                if d and p is not None and mac_pool_gib(ram, *w, avail, kvt * c / 2**30) is None and use_draft is None:
                    # every expert fits only without the draft layer: faster so (the M1 Ultra, Flash-Next IQ3_XXS: 29.7
                    # tok/s, its server 29.2, against 24.3 / 19.4 drafting from a 37 GiB pool)
                    d, dg, p = None, 0.0, None
                    if not quiet:
                        ok("every expert fits in memory without the draft layer: no drafting (faster here)")
                if p is None:
                    break
            return p, cx, d, dg

        pool, ctx, draft, draft_gib = mac_fit(a.context or fam.get("context"), quiet=not a.context and not a.yes)
    if unified and ram < 16 and not a.context:
        ctx = min(ctx, 16384)
    if not a.context and not a.yes:                    # asked, the size above recommended (--yes, --context: as before)
        pick = ask_ggml_context(paths, ctx, w, kvt, mac, unified, ram, gpu, fam,
                                (lambda c: mac_pool_gib(ram, *w, avail, kvt * c / 2**30, draft_gib)) if mac else None)
        if mac:
            pool, ctx, draft, draft_gib = mac_fit(pick, picked=True)
        else:
            ctx = pick
    args = ["-m", str(paths[0]), "--ctx", str(ctx)]
    for f, flag in extras:                             # (DeepSeek: its Engram table; on the Spark its drafter)
        args += [flag, str(f)]
    if mac:
        if pool is not None:
            args += ["--pool-gib", str(pool), "--nocache"]
        ok(("every expert fits in memory" if pool is None else
            f"a {pool} GiB expert pool (the rest of the experts are read from the SSD as needed)") + f", {ctx // 1024}K context")
    else:
        args += ["--chunk", str(fam.get("chunk", 1024))]
        ok(f"{ctx // 1024}K context")
    if own_mtp and use_draft is not False:               # the 35B-A3B families draft with the file's own MTP layer
        args += ["--mtp", "4", "--draft-vocab", str(ROOT / "data" / DRAFT_VOCABS[a.draft_vocab or "en"])]
    if draft:                                            # (--mtp 2 measured the same as 3 on the M4 Air)
        args += ["--mtp", "3", "--mtp-gguf", str(draft)]
    if fam.get("draft_args") and (drafter_on or not fam.get("drafter")) and (
            use_draft if use_draft is not None else not fam.get("draft_opt_in") and
            (unified and not mac or mac and (pool is None or pool >= 0.9 * w[0]))):
        # drafting pays only where (nearly) every expert is in memory (Ornith-122B, --mtp 3, 300 tokens: the Spark 26.4
        # -> 33.2 tok/s, the M1 Ultra with a 36 of 38.8 GiB pool 16.4 -> 19.8); from the SSD (the M4 Air, 11 GiB) or
        # with the CPU computing the experts (a 12 GB card) it is slower: 4.1-4.5 -> 4.0, 19.1 -> 12.5
        args += fam["mac_draft_args"] if mac and fam.get("mac_draft_args") else fam["draft_args"]
        if family == "qwen4" and any(previous_by_hash(Path(x)) for x, flag in extras if flag == "--mtp-gguf"):
            args[args.index("--mtp") + 1] = QWEN4_OLD_MTP      # (the 2026-12-04 MTP layer of a folder of your own)
    eargs = list(fam.get("engine_args", [])) + (list(fam.get("mac_args", [])) if mac else [])
    if (use_draft is False or use_draft is None and fam.get("card_no_draft") and not mac and not unified) and "--mtp" in eargs:
        # --draft off (or the answer), or a family whose own drafting does not pay on separate cards: left out
        i = eargs.index("--mtp")
        del eargs[i:i + 2]
    if mac and pool is not None and "--mtp" in eargs and pool < fam.get("mac_draft_min", 0.15) * w[0] and use_draft is None:
        # a family's own drafting from a pool this small: every failed draft reads more from the SSD (GLM-5.3-Flash on
        # the M4 Air, a 9% pool: 1.4 tok/s without, 1.0-1.1 with --mtp 3 (and with the 9 GiB pool, Metal out of memory)
        i = eargs.index("--mtp")
        del eargs[i:i + 2]
        ok("no drafting: the pool holds too few of the experts for it to pay here")
    args += eargs
    cfg_name = "ornith-mac" if mac and q == MAC_MODEL else tag   # (Ornith's Mac config keeps its first name)
    cfg_path = name_config(config_path_for(a.config_name, tag) if a.config_name else
                           config_dir() / f"{cfg_name.lower()}.json", a)
    if Path(str(exe)).name == Q4_EXE:                  # Momoe: Qwen4 on Strata's engine (upstream's GGUF-path arguments)
        trunk, profile = qwen4_strata_prepare(paths[0], pack)
        mtp = qwen4_mtp_prepare(paths[0], pack) if use_draft is not False else None   # (--draft off: none)
        args = ["--pack", str(pack), "--native", str(trunk), "--native-dense-gguf", str(trunk), "--ple-gguf", str(paths[1]),
                "--expert-profile", str(profile), "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512",
                "--kv", "int8", *(qwen4_draft_args(mtp) if mtp else ["--spec", "2"]), "--max-context", str(ctx)]
    cfg = {"exe": str(exe), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": f"{fam['name']}-{size_of(q).lower()}", "log": str(ROOT / "logs" / (cfg_path.stem + ".log")),
           "port": port, "setup_tag": tag, "fit_max_tokens": True}   # (the model card's sampling: write_setup_config)
    qwen4_arena(cfg)                                   # Momoe: engine-q4's dense projections in one slab
    if fam.get("arch"):                                # (DeepSeek: the server's family - its tool calls, end token, effort)
        cfg["arch"] = fam["arch"]
    if ggml_dirs:                                      # momoe-cuda's / Qwen4's engine's CUDA runtime (NVIDIA's pip packages)
        cfg["lib_dirs"] = ggml_dirs
    if use_draft is not None:                          # an explicit choice: kept for later setup runs (draft_choice)
        cfg["draft"] = "on" if use_draft else "off"
    if fam.get("engine_ready_s"):                      # a model read from 150+ GB of files: its start may take long
        cfg["engine_ready_s"] = fam["engine_ready_s"]
    if unified and not mac and fam.get("uma_reserve_gib"):   # more memory kept from the pool for the rest of the system
        cfg["env"] = {"MOMOE_UMA_RESERVE_GIB": str(fam["uma_reserve_gib"])}
    if not mac and not unified and fam.get("card_env"):      # (MiniMax M3.1 Flash: the engine's settings for separate cards)
        cfg["env"] = {**(cfg.get("env") or {}), **fam["card_env"]}
    if vision:
        cfg["args"].append("--vision")
        cfg["vision"] = vision
    if not mac:
        cfg["gpu"] = [g["index"] for g in cards] if cards else gpu["index"]
        if cards and a.helper_tier:                     # the first card runs the model, the second is its helper
            cfg["args"].append("--helper-tier")
        elif cards and a.layer_split:
            cfg["layer_split"] = a.layer_split
    if own_mtp and a.draft_vocab:                      # the subset chosen, for a later momoe start --draft-vocab
        cfg["draft_vocab"] = a.draft_vocab
    par_n = getattr(a, "parallel", None)
    if isinstance(par_n, int) and not isinstance(par_n, bool):   # several requests at once (opt-in): only when given
        if not kvt and par_n > 1 and family in GGML_SLOT_FAMILIES:
            kvt = kv_bytes_per_token(paths)
        par_v, par_msg, par_warn = ggml_parallel(par_n, family, fam["title"], ctx, kvt)
        cfg["parallel"] = par_v
        (warn if par_warn else ok)(par_msg)
        if par_v > 1 and Path(str(cfg["exe"])).name == Q4_EXE:   # (Qwen4 on a PC: Strata's engine's --batch slots)
            warn("Qwen4 on this engine with several slots, measured on an RTX 4070 Ti (12 GB, UD-Q4_K_XL, 32K): 4 requests "
                 "at once 105 tok/s in all against 83 one after another, but a request alone ~4% slower and prompts read "
                 "about 40% slower while the slots are set (4K prompt: 2,700 against 4,600 tok/s)")
        if mac and par_v > 1:                          # (a Mac: the slots' caches out of the same memory as the pool)
            room = mac_pool_gib(ram, *w, avail, kvt * ctx / 2**30 + par_v * ggml_slot_gib(ctx, kvt), draft_gib)
            new_pool, note = mac_pool_with_slots(pool, room)
            if note:
                a_ = cfg["args"]
                if "--pool-gib" in a_:
                    a_[a_.index("--pool-gib") + 1] = str(new_pool)
                else:
                    a_ += ["--pool-gib", str(new_pool), "--nocache"]
                ok(note)
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    write_setup_config(cfg_path, cfg)                  # what the user added to an earlier one is kept
    ok(f"config: {cfg_path.name}")

    say()
    say("All set.")
    say(f"  API (OpenAI):     http://127.0.0.1:{port}/v1")
    say(f"  API (Anthropic):  http://127.0.0.1:{port}/v1/messages")
    say(f"  Next time:        momoe start {cfg_path.stem}   (momoe stop ends it; momoe run claude|codex|opencode)")
    if a.no_start:
        return 0
    return start(cfg_path, port, yes=a.yes)


def engine_step(a, gpu, hip, amd, cuda_tk, vision):
    """Step 4 of upstream's own-path install: llama.cpp's sources and the engine, compiled here (Momoe has no
    ready-made engines).  Returns (llama, engine folder, its BUILD.json, its library folders, the GPU, the image-encoder
    choice)."""
    llama = get_llama_cpp()
    ok(f"llama.cpp {LLAMA_CPP_COMMIT[:7]} (gguf-py, ggml, mtmd)")
    eng = build_engine_hip(gpu, llama, vision) if hip else build_engine(gpu, vision, a.yes, llama, toolkit=cuda_tk)
    meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
    lib_dirs = meta.get("lib_dirs") or meta.get("cuda_dirs") or cuda_lib_dirs(cuda_tk)
    return llama, eng, meta, lib_dirs, gpu, vision


def engine_families(eng: Path) -> set:
    """The model families an engine runs (`strata --families`; an engine from before it: Flash-Next's only)."""
    try:
        text = subprocess.run([str(eng / EXE), "--families"], capture_output=True, text=True, timeout=60,
                              env=engine_env(eng)).stdout      # #2372: with the engine's rocm/bin on PATH
    except (OSError, subprocess.SubprocessError):
        return {"qwen4exp"}
    names = set(text.split())
    return names if "qwen4exp" in names else {"qwen4exp"}


def own_path_context(fam: dict, vram_gb: float) -> int:
    """The recommended context for an own-path family: its KV cache (VRAM) beside the dense weights and the most-used
    experts - 32K up to 16 GB, 64K up to 24 GB, 128K above."""
    return 32768 if vram_gb <= 16.5 else 65536 if vram_gb <= 24.5 else 131072


def own_path_size(fam: dict, ram: float) -> str:
    """The recommended size: the largest file whose RAM need this PC has (the smallest when none fits)."""
    fits = [m for m, d in fam["models"].items() if ram >= d["ram_gb"]]
    return max(fits, key=lambda m: fam["sha256"][fam["file"].format(q=m)][0]) if fits else next(iter(fam["models"]))


def own_path_vision(a, fam: dict, gpu: dict, hip: bool) -> str:
    """The image encoder for an own-path family (Qwen3.6-35B-A3B): "gpu", "cpu" or "none".  The Flash-Next families' rules:
    --vision yes|no|gpu|cpu, else a question whose default answer is yes where the GPU encoder costs little - an NVIDIA
    card of 16 GB or more (its ~1.4 GB is under a tenth of it) - and, on AMD under Linux, yes with the CPU encoder (it takes
    no VRAM; there is no GPU encoder for AMD yet).  A smaller NVIDIA card is recommended the CPU encoder (the GPU one takes
    room from the experts); what is asked for with --vision gpu is kept, with a note (recommend, never force)."""
    asked = a.vision
    vram = float(gpu.get("vram_gb", 0.0))
    big = vram >= UNSLOTH_IMAGES_MIN_VRAM_GB
    if asked in ("no", "none"):
        return "none"
    if asked is None:
        say()
        say(f"  Images: {fam['title']} can also read pictures (screenshots, photos, scanned pages). This adds a "
            f"{fam['sha256'][fam['mmproj']][0] / 1e9:.1f} GB download" + (
                "; the encoder runs on the CPU (no VRAM), a few seconds per picture." if hip else
                " and the image encoder runs on the GPU (~1.4 GB of VRAM kept free, 0.1-0.5 s per picture)." if big else
                "; the encoder runs on the CPU (a few seconds per picture), because the GPU encoder would take ~1.4 GB "
                "of VRAM from the experts on this card."))
        default = "n"                                  # (Momoe: off unless asked for, on every engine)
        if ask("Do you want images?", ["y", "n"], default, a.yes) != "y":
            return "none"
        asked = "cpu" if (hip or not big) else "gpu"
    if hip:
        if asked == "gpu":
            say("  The AMD backend has no GPU image encoder yet: the encoder runs on the CPU.")
        if WIN:
            warn("images on the CPU with an AMD card are Linux-only for now (the ready-made Windows AMD engine has no "
                 "image encoder): images off")
            return "none"
        return "cpu"
    if asked == "yes":
        asked = "gpu" if big else "cpu"
    if asked == "gpu" and not big and vram > 0:
        warn(f"the GPU image encoder takes ~1.4 GB of VRAM, which on a {vram:.0f} GB card is room the experts would use: "
             "--vision cpu reads pictures on the CPU instead (a few seconds each); kept as you chose")
    return asked


def own_path_parallel_slot_gb(fam: dict, ctx: int) -> float:
    """The VRAM one batch slot's session takes: its KV cache (fp32 K and V of the attention layers and the MTP block) and
    the recurrent state of the GDN layers."""
    return ctx * fam["kv_bytes_per_token"] / 1e9 + fam["state_gb"]


PARALLEL_SMALL_SHARE = 0.35     # a card that does not hold every expert: the slots' sessions may take this share of the room the
                                # experts would have (VRAM less ~4.5 GB for the dense weights and buffers).  Measured (Q4_K_XL):
                                # RTX 3060 12 GB, 8K context, 4 slots (23% of that room): a request alone -4%; A4000 / P100
                                # 16 GB, 32K, 2 slots (27%): -11% / -9%, 4 slots (54%): -27% and no gain together.


def own_path_parallel_fits_all(fam: dict, model: str, vram_gb: float, ctx: int, n: int) -> bool:
    """True where every routed expert still sits in VRAM beside n slots' sessions (one more session than the slots: the
    solo path's own)."""
    size = fam["sha256"][fam["file"].format(q=model)][0] / 1e9
    base = size * 0.93 + 4.5       # the routed experts + the dense weights and buffers (the file's 7% beyond them)
    return base + (n + 1) * own_path_parallel_slot_gb(fam, ctx) <= vram_gb


def own_path_parallel_recommend(fam: dict, model: str, vram_gb: float, ctx: int) -> int:
    """How many requests at once to recommend: 0 = none (the card cannot hold even two slots).  Where every routed expert
    still fits in VRAM with the slots' sessions, up to 4 (a batch reads each expert once for all its rows).  On a card
    that does not hold every expert even for one session (the hybrid mode already) it is recommended too, as an offer with
    its price said: measured on
    an RTX 3060 12 GB, 4 requests together run ~1.5x as fast as one, a request alone ~5% slower, because the slots take
    VRAM from the expert cache; up to the count whose sessions leave PARALLEL_SMALL_ROOM_GB of the card."""
    slot = own_path_parallel_slot_gb(fam, ctx)
    best = max([n for n in (2, 3, 4) if own_path_parallel_fits_all(fam, model, vram_gb, ctx, n)], default=0)
    if best:
        return best
    if own_path_parallel_fits_all(fam, model, vram_gb, ctx, 0):
        return 0       # a card that holds every expert for one session only: more sessions would push experts to the CPU
                       # (measured on a 32 GB R9700 at 128K: 4 slots left 15 of 256 experts per layer, decode 81 tok/s
                       # against ~180): not offered there, a number asked for is kept
    room = max(vram_gb - 4.5, 0.0)
    return max([n for n in (2, 3, 4) if n * slot <= PARALLEL_SMALL_SHARE * room], default=0)


def own_path_parallel_note(a_parallel, fam: dict, model: str, vram_gb: float, ctx: int) -> list:
    """What setup says about "parallel" for an own-path family: the recommendation, or how the asked count compares with
    it (kept as asked: recommend, never force)."""
    rec = own_path_parallel_recommend(fam, model, vram_gb, ctx)
    slot = own_path_parallel_slot_gb(fam, ctx)
    if a_parallel is None or a_parallel <= 1:
        if not rec:
            return ["Several requests at once (opt-in, --parallel N): left at one at a time, because this card cannot spare "
                    f"the room: each session takes ~{slot:.1f} GB of VRAM at this context, and where the card holds every "
                    "expert only for one session, more would move experts to the CPU and slow every request a lot (a "
                    "smaller context leaves room for more; docs/QWEN36.md)."]
        if own_path_parallel_fits_all(fam, model, vram_gb, ctx, rec):
            return [f"Several requests at once (opt-in): --parallel {rec} decodes up to {rec} together instead of one after "
                    f"the other (each takes ~{slot:.1f} GB of VRAM at this context; docs/BATCHING.md)."]
        return [f"Several requests at once (opt-in): --parallel {rec} decodes up to {rec} together, so a second user or agent "
                "starts at once instead of waiting for the first. The price on this card, which does not hold every expert: "
                f"each session takes ~{slot:.1f} GB of VRAM from the expert cache, so a request alone runs about 4-11% "
                "slower, and next to one-at-a-time WITH the draft layer the requests together are only 1.0-1.15x faster "
                "(measured, Q4_K_XL: RTX 3060 12 GB at 8K context, 4 requests: 1.15x, alone -4%; A4000 / P100 16 GB at "
                "32K, 2 requests: 1.0x, alone -7 to -11%). Worth it for several users at once, not for one chat "
                "(docs/QWEN36.md)."]
    lines = [f"parallel requests: {a_parallel} at once (each takes ~{slot:.1f} GB of VRAM at this context, "
             f"{a_parallel * slot:.1f} GB in all)"]
    if a_parallel > PARALLEL_MAX:
        lines.append(f"the engine runs at most {PARALLEL_MAX} at once; it will use {PARALLEL_MAX}")
    if not rec:
        lines.append("recommended for this card: one at a time - there is no room for more sessions; kept as you chose")
    elif a_parallel > rec:
        lines.append(f"recommended for this card: {rec} - more slots leave fewer experts in VRAM, which can make every "
                     "request slower; kept as you chose")
    return lines


def install_own_path(a, family, gpu, hip, amd, cuda_tk, multi, port, ram, adopted):
    """Steps 2-7 for a family with its own engine path (OWN_PATH_FAMILIES: Qwen3.6-35B-A3B): the size, the context, the
    engine, the GGUF (pinned revision, size and SHA-256), the tokenizer from the GGUF, the config and the start
    script.  The engine places the experts itself (every one in VRAM when they fit, else the most-used ones there and
    the rest on the CPU), so there is no pack, profile or RAM budget to choose."""
    fam = OWN_PATH_FAMILIES[family]
    say()
    say(f"  {fam['title']} - {fam['by']}: {fam['about']}")
    ok(f"model: {fam['title']}")
    if fam.get("license"):
        say(f"  Its license: {fam['license']}")
    if multi:
        warn(f"{fam['title']} runs on one GPU so far: using GPU {gpu.get('index', 0)} ({gpu_name(gpu)}) only")
    names = list(fam["models"])
    if a.model and a.model not in names:
        fail(f"{fam['title']} has no {a.model} model file", "choose one of: " + ", ".join(names))
    say()
    for i, m in enumerate(names, 1):
        d = fam["models"][m]
        size = fam["sha256"][fam["file"].format(q=m)][0]
        fit = "" if ram >= d["ram_gb"] else f"   <- needs {d['ram_gb']} GB RAM, you have {ram:.0f}"
        say(f"  {i}) {m:10s} {d['about']}; download {size / 1e9:.1f} GB{fit}")
    rec = own_path_size(fam, ram)
    if not a.model:
        say(f"  Recommended for {ram:.0f} GB of RAM: {rec} (the largest that fits; any size can be chosen)")
    model = a.model or names[int(ask("Which size?", [str(i) for i in range(1, len(names) + 1)],
                                     str(names.index(rec) + 1), a.yes)) - 1]
    if ram < fam["models"][model]["ram_gb"]:
        confirm_risk(f"{model} needs about {fam['models'][model]['ram_gb']} GB of RAM; this PC has {ram:.0f} GB: the "
                     "OS may page and it may not start", bool(a.model), a.yes,
                     f"{model} needs about {fam['models'][model]['ram_gb']} GB of RAM",
                     f"choose a smaller size, or --model {model} --yes to install it anyway", "  Install it anyway?")
        warn(f"installing {model} with {ram:.0f} GB of RAM, as you chose")
    ok(f"size: {model}")
    tag = fam["tag"] + model
    rec_ctx = own_path_context(fam, gpu.get("vram_gb", 0.0))
    if a.context:
        ctx = a.context
    else:
        ctxs = [c for c in CONTEXTS if c <= 262144]   # the model's trained length; no rope scaling on this path yet
        say()
        say("  Context length = how much text the model can see at once. Its cache takes "
            f"{fam['kv_bytes_per_token'] * 32768 / 2**30:.1f} GB of VRAM per 32K tokens, room the experts would use:")
        for i, c in enumerate(ctxs, 1):
            say(f"  {i}) {c // 1024}K tokens" + ("   (recommended for your GPU)" if c == rec_ctx else ""))
        ctx = ctxs[int(ask("Context?", [str(i) for i in range(1, len(ctxs) + 1)], str(ctxs.index(rec_ctx) + 1),
                           a.yes)) - 1]
    if ctx > 262144:
        warn(f"{ctx // 1024}K is past {fam['title']}'s trained 262,144 positions and this engine path has no rope "
             "scaling yet: kept as you chose, but answers past 256K are untested")
    ok(f"context: {ctx} tokens")
    vision = own_path_vision(a, fam, gpu, hip)
    ok("images: " + {"none": "off", "gpu": "on", "cpu": "on (encoder on the CPU)"}[vision])
    vram_gb = float(gpu.get("vram_gb", 0.0))
    par = getattr(a, "parallel", None)
    par_said = False
    if par is None and not a.yes:                      # offered, with its price; Enter keeps one at a time (never forced)
        say()
        for line in own_path_parallel_note(None, fam, model, vram_gb, ctx):
            say("  " + line)
        par_said = True
        if own_path_parallel_recommend(fam, model, vram_gb, ctx):
            n = int(ask("How many requests at once (1 = one at a time)?", [str(i) for i in range(1, PARALLEL_MAX + 1)],
                        "1", a.yes))
            par = n if n > 1 else None
    if a.rope_scaling or a.rope_scale or a.kv or a.resident_budget_gib is not None or a.low_ram not in (None, "auto"):
        warn(f"--rope-scaling / --kv / --resident-budget-gib / --low-ram are Flash-Next settings: {fam['title']} "
             "does not use them")
    folder = Path(a.gguf_dir) if a.gguf_dir else Path(a.models_dir) / tag
    gguf = folder / fam["file"].format(q=model)
    size = fam["sha256"][gguf.name][0]
    part = gguf.with_name(gguf.name + ".part")
    left = 0 if gguf.exists() and done(gguf) else (size - (part.stat().st_size if part.is_file() else 0)) / 1e9
    if left and free_gb(folder) < left:
        fail(f"not enough free disk space in {folder}: need ~{left:.0f} GB, {free_gb(folder):.0f} GB free", "use --models-dir on a bigger drive")
    if left and free_gb(folder) < left + 1:
        warn(f"little free disk space in {folder}: {free_gb(folder):.1f} GB free for about {left:.1f} GB. Setup goes on and should fit")

    step(3, "Python packages")
    pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES,
                "numpy, jinja2, regex, pyyaml, tqdm, requests, cmake, ninja, pillow, psutil")

    step(4, "the Strata engine")
    llama, eng, meta, lib_dirs, gpu, vision = engine_step(a, gpu, hip, amd, cuda_tk, vision)
    if vision != "none" and not (eng / VEXE).exists():
        warn("this engine has no image encoder: images off (run setup again with --build to compile it)")
        vision = "none"
    if fam["arch"] not in engine_families(eng):
        fail(f"this engine ({meta.get('version')}) does not run {fam['title']} yet",
             "update Momoe, or compile the engine with --build, and run setup again")
    ok(f"engine: {eng / EXE}")

    step(5, f"downloading {fam['title']} {model}")
    if gguf.exists() and done(gguf):
        ok(f"{gguf.name} already downloaded")
    else:
        if a.gguf_dir:
            fail(f"{gguf} is missing", f"put {gguf.name} in {folder}, or drop --gguf-dir to download it")
        download(fam["hf"] + gguf.name, gguf, pin=tuple(fam["sha256"][gguf.name]))
    verify_sha256(gguf, *fam["sha256"][gguf.name], own=bool(a.gguf_dir))
    ok(f"model file: {gguf}")
    mmproj = folder / fam["mmproj"]
    if vision != "none":                               # the image encoder: Unsloth's mmproj, pinned, size + SHA-256 checked
        if mmproj.exists() and done(mmproj):
            ok(f"{mmproj.name} already downloaded")
        else:
            if a.gguf_dir:
                fail(f"{mmproj} is missing", f"put {mmproj.name} in {folder}, or drop --gguf-dir to download it")
            download(fam["mmproj_hf"] + mmproj.name, mmproj, "vision encoder")
        verify_sha256(mmproj, *fam["sha256"][mmproj.name], own=bool(a.gguf_dir))
        ok(f"vision encoder: {mmproj}")

    step(6, "preparing the model for Momoe")
    data, _ = data_folder(a.data_dir)
    pack = data / "packs" / tag.lower()            # only the tokenizer: the engine reads the GGUF itself
    if not (pack / "tokenizer" / "vocab.json").exists():
        run([sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"), "--gguf", str(gguf), "--out", str(pack)],
            env=dict(os.environ, STRATA_GGUF_PY=str(llama / "gguf-py")))
    ok(f"tokenizer: {pack / 'tokenizer'}")

    step(7, "writing the start script")
    args = ["--native", str(gguf), "--max-context", str(ctx), "--prefill", "auto", "--mtp", str(fam["mtp"])]
    if a.vram_reserve_mib is not None:             # VRAM left free for other programs: the experts take that much less
        vram = gpu.get("vram_gb", 0.0)
        if vram > 0:
            args += ["--expert-vram", f"{max(vram - 3.0 - a.vram_reserve_mib / 1024, 0):.1f}"]
        ok(f"VRAM kept free for other programs: about {a.vram_reserve_mib} MiB (the experts' share is set lower)")
    cfg = {"exe": str(eng / EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": f"{fam['name']}-{model.lower()}", "arch": fam["arch"],
           "log": str(ROOT / "logs" / f"strata-{tag.lower()}.log"), "lib_dirs": lib_dirs, "port": port}
    if cuda_tk == 12:
        cfg["cuda"] = 12
    if hip:
        cfg["backend"] = "hip"
    if gpu.get("count", 1) > 1 or a.gpu is not None:
        cfg["gpu"] = gpu["index"]
        cfg["gpus_asked"] = True
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    cfg["args"] = recommend_pool_workers(cfg["args"])   # --pool-workers: this engine path's CPU expert threads too
    cfg_path = ROOT / f"strata-{tag.lower()}.json"
    if vision != "none":
        old_cfg = cfg_path if cfg_path.is_file() else adopted
        vt = vision_tokens(getattr(a, "vision_tokens", None), vision, old_cfg)
        cfg["args"].append("--vision")
        cfg["vision"] = {"exe": str(eng / VEXE), "mmproj": str(mmproj), "model": str(gguf), "gpu": vision == "gpu",
                         "max_tokens": vt}          # the text model, opened vocab-only
        if vision == "cpu":
            cfg["vision"]["threads"] = max(1, (os.cpu_count() or 8) // 2)
    elif getattr(a, "vision_tokens", None) is not None:
        warn("--vision-tokens: images are off, so it is not used")
    # requests at once ("parallel", opt-in): written only when given; the recommendation is said once
    if par is not None:
        if par >= 2:
            cfg["parallel"] = par
            for i, line in enumerate(own_path_parallel_note(par, fam, model, vram_gb, ctx)):
                (ok if i == 0 else warn)(line)
        else:
            cfg["parallel"] = 1
            ok("parallel requests: one at a time (--parallel 1)")
    write_setup_config(cfg_path, cfg, adopted if adopted is not None and adopted.name == cfg_path.name else None)
    script = write_run_script(tag, cfg_path, port)
    ok(f"start script: {script.name}")
    say()
    say("All set.")
    say(f"  API (OpenAI):     http://127.0.0.1:{port}/v1   (any API key; model name: anything)")
    say(f"  API (Anthropic):  http://127.0.0.1:{port}/v1/messages")
    say(f"  Next time:        just run {'START-HERE.bat' if WIN else './setup.sh'} (or {script.name}) - it starts right away")
    if vision != "none":
        say("  Images:           send them in the chat page, in chat.py (/image <path>) or over the API")
    if par is None and not par_said:                   # the opt-in, said once (nothing changes)
        for line in own_path_parallel_note(None, fam, model, vram_gb, ctx):
            say("  " + line)
    if a.no_start:
        return 0
    return start(cfg_path, port)


def preview_family(a) -> int:
    """--family qwen36: a family setup knows but the engine does not run yet (PREVIEW_FAMILIES).  Downloads the chosen
    size (pinned revision, size and SHA-256 checked) and, with --vision, the image encoder - and says plainly that
    Strata cannot start it yet.  Nothing is configured: no engine, no pack, no start script."""
    fam = PREVIEW_FAMILIES[a.family]
    names = list(fam["models"])
    say()
    say(f"  {fam['title']} - {fam['by']}: {fam['about']}")
    warn(f"this Strata version does not run {fam['title']} yet (support is in development): setup downloads its "
         "files, and the engine refuses them with a message until a version that runs it")
    if a.model and a.model not in names:
        fail(f"{fam['title']} has no {a.model} model file", "choose one of: " + ", ".join(names))
    ram = ram_gb()
    for i, m in enumerate(names, 1):
        d = fam["models"][m]
        size = fam["sha256"][fam["file"].format(q=m)][0]
        fit = "" if ram >= d["ram_gb"] else f"   <- needs {d['ram_gb']} GB RAM, you have {ram:.0f}"
        say(f"  {i}) {m:10s} {d['about']}; download {size / 1e9:.1f} GB{fit}")
    if a.check:
        return 0
    model = a.model or names[int(ask("Which size?", [str(i) for i in range(1, len(names) + 1)], "1", a.yes)) - 1]
    say(f"  Its license: {fam['license']}")
    want = [fam["file"].format(q=model)]
    if a.vision in ("yes", "gpu", "cpu"):
        want.append(fam["mmproj"])
    folder = Path(a.models_dir) / (fam["tag"] + model)
    files = [folder / w for w in want]
    left = sum(fam["sha256"][f.name][0] - (f.with_name(f.name + ".part").stat().st_size
                                           if f.with_name(f.name + ".part").is_file() else 0)
               for f in files if not (f.exists() and done(f))) / 1e9
    if left and free_gb(folder) < left:
        fail(f"not enough free disk space in {folder}: need ~{left:.0f} GB, {free_gb(folder):.0f} GB free", "use --models-dir on a bigger drive")
    if left and free_gb(folder) < left + 1:
        warn(f"little free disk space in {folder}: {free_gb(folder):.1f} GB free for about {left:.1f} GB. Setup goes on and should fit")
    step(5, f"downloading {fam['title']} {model}")
    for f in files:
        url = (fam["mmproj_hf"] if f.name == fam["mmproj"] else fam["hf"]) + f.name
        download(url, f, "vision encoder" if f.name == fam["mmproj"] else None, pin=tuple(fam["sha256"][f.name]))
        verify_sha256(f, *fam["sha256"][f.name])
    ok(f"{fam['title']} {model}: {folder}")
    say()
    say(f"{fam['title']} is downloaded, but this Strata version cannot run it yet (its engine path is in "
        "development); nothing was configured. Run setup again without --family qwen36 to install a model it runs.")
    return 0


# ------------------------------------------------------------------------------------------------ DeepSeek-V4.1-Flash
# From upstream Strata 0.2.6 (docs/DEEPSEEK41.md): its own engine, strata-dsv41 (src/dsv41, from Project Maya's maya-ds4,
# MIT, third_party/project-maya), compiled here (Momoe has no package feed: cmake -DSTRATA_BUILD_DSV41=ON, build-dsv41/,
# the result in engine-dsv41/), NVIDIA cards only for now.  The official IST-DAS sets (ISTA-DASLab/DeepSeek-V4.1-Flash-1017-
# GSQ-RCO-GGUF, 4 shards each), the 111 GB n-gram table (Engram) and the 8 GB DSpark drafter shared by all of them
# (models/deepseek-v4.1-flash-shared, once), the 5.8 MB metadata shard of Unsloth's set (pack_gguf --engram-meta), and
# Unsloth's 508 GB UD-Q8_K_XL set for big machines.  Sizes and SHA-256 at the revisions pinned in HF_REVISIONS.
DSV41_REPO = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF"
DSV41_SHARD = "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-{i:05d}-of-00009.gguf"
DSV41_FILES = {
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf": (5780589, "cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00002-of-00009.gguf": (50536121984, "9cb2047676bd20e448be2377b480080c97fb38fae117f4846e07de2c65bb8522"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00003-of-00009.gguf": (50536121984, "17d398dd327e7ff1991b382677814db75d970b074661757564b6f2ac3d0c8d95"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00004-of-00009.gguf": (50536122016, "7ea8da1143b9a6bf1424a361eb1b0d6f66c7ce79eac9711162f212cc4f39c319"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00005-of-00009.gguf": (50536122016, "1952da19a841176b46f9681c99ea57c674f8a8861e16d76fb35cec4befe039b2"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00006-of-00009.gguf": (50536122016, "d6711781d8effab79b410af9c40920bffcc0c28976e509bc1227ff0c6669c33a"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00007-of-00009.gguf": (36097230048, "2ebc8d198d03a14865e8a85df637285ceb5dd79b1ffc78424bd3c3e06df57823"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00008-of-00009.gguf": (202758032592, "12df293355efbd104b088a77e13ee22410fb1ec3f7ab3863947f09896e64bec7"),
    "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00009-of-00009.gguf": (16835109952, "df33722d1dcf5ffe0347ed8406f7acb3b18061f4ded2c13c2b0a184b8d41c9ea"),
    "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf": (7976914240, "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a"),
}
DSV41_ISTA_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"
DSV41_ISTA_ENGRAM = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
DSV41_ISTA_SHARD = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-{quant}-{i:05d}-of-00004.gguf"
DSV41_DSPARK = "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
DSV41_ISTA_FILES = {
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00004.gguf": (39358830464, "6e3f0d5ff53d00428ec32c079db9e8255cb410ccaa435e5342aaa8a47fe1339d"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00002-of-00004.gguf": (39176113248, "34d68c99fdae9948f9f0af0dafe308e805ce0a78d2c48641b24cc57242fdc0af"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00003-of-00004.gguf": (39997334720, "a08468c83955e0c4d3a9eb3f7b86c45b7bbac55d99c4640039a296a8a4b327ea"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00004-of-00004.gguf": (2188841824, "b05f26a92325aa6845cebcb3ec1f93d2e65ebf89bdc3f805695960d2f0681832"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf": (39535776992, "4c65307992ab586c527ca1f6f64062aa96a33b23c02b7fed103f45f75e854798"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf": (39494617536, "933461a974fcccee741bf2f9798201e72ab4aa3f8a952be56f849896ca6ea30e"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf": (39423838496, "bbf91fa346a85ebaf32dd4fd5c456b534d780d381e54f46ac90783a481373240"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf": (36771591232, "e5b2f8781fab688cd4bc3bc7a69651b5dbb90ed94965657c6bead8bb4774f3cf"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf": (39075714624, "d46efb67ccffd8fb5d7f18b423896381b9e06d8491e161c370ddf3b05b07e050"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00004.gguf": (39388449504, "cec1b2c3da429dc768b8bb9bc4dc4403d81f74d34db660a6a34ee3e555bf2c70"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00004.gguf": (39246891616, "9d9c2140fcb134a0b9a74dedd0e5167e68077af6d08ce7f856bce112f0a35dd3"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00004.gguf": (20527837312, "9b790a2297ed3cdede379fc984f4a52bb95f3b23724c797af11d1fa6a69db059"),
    "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf": (110595290816, "eb19f30d368d393784e1fc54fdfaffc427ebb2110bf3762fdf5a8fbb9a2d740a"),
}
# The SIX-shard layout (Strata 0.2.9).  On 2026-10-27 (Hub commit a419d74c, llama.cpp b11870 and newer) ISTA-DASLab re-split the three sets: five
# shards per set (shard 1 is 5.8 MB of metadata and the tokenizer, no tensors) and the Engram as the sixth shard of the split.  setup still downloads
# the pinned four-shard files; this layout is taken from files already here (--gguf-dir) by size and SHA-256.  Same model: the experts and dense
# weights have the same types, shapes and sizes in both layouts; the converter folded the Engram gate, merged the two Engram tables into one tensor
# and added the image tokens' routing bias.  strata-dsv41 reads both (ds4_model.cu); tools/dsv41/pack_gguf.py takes the Engram as the sixth shard.
DSV41_ISTA6_SHARD = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-{quant}-{i:05d}-of-00006.gguf"
DSV41_ISTA6_SHARDS = 5            # the files of a set itself; the sixth shard of its split is the Engram
DSV41_ISTA6_FILES = {
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf": (5780704, "3e8ddd11441edd4bc19bacaef5dbe38818af2cbdf0820fb70f1d2d851fcc192a"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00002-of-00006.gguf": (39340012896, "be4ceb1caf1bed28e886860cf6a52adc8f5ca9eb0d2098ade39bb4179d48b323"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00003-of-00006.gguf": (38698805888, "758c66ba65236e8ce0820c21a7b6f9b2947681df8cc509f672a77722e8191b9a"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00004-of-00006.gguf": (39707055008, "04a5bea2b38eb576f49efc19c0a677768d6e2a8ea5772d72fb6cb79e1733a212"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00005-of-00006.gguf": (2969539840, "7c8dbee99890f05dbc420eba6f44393f5228d06248fe61e1ae8ed002449c7549"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf": (5780704, "0182a2a1f42d319a0dbc6e34aa82a063880c069fe3aafbbea86018f386e64e5f"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00006.gguf": (39581533600, "5c88039fa640460a9fc3465a6dfcd162a4083dd738d55e5b52e025be14555a08"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00006.gguf": (39417972640, "0fddebfd05f0a36cfd107ba5dfd2547e64df61adbab39560a5a5f5521ca099a5"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00006.gguf": (39079187648, "c577a43c6e6e615838a1655a0b162541edeac6f36542f08c4a9593a70dcaf500"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00005-of-00006.gguf": (37141423776, "851d8605bf504962054d17ea8a0d9e2e0a228d085d396bd865a4de9f16d90fbd"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf": (5780704, "f356f198561f56df36f7ab92d7238a926646d76de992c34f15bcb939a5f529b9"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf": (39535781184, "25af3785ccf925f54137e1ead4c481a8952315dc0b1af6519a99407f67bce8f3"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00006.gguf": (39736712000, "8168d0998fc494def2e1952d83c131425a108660aae9d29190f5a8670ab62b48"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00006.gguf": (39036908384, "9eb9b4de1968f150dfc207eb31c27be9cd9b5666a9a6246bde8a22b184b4bee0"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00005-of-00006.gguf": (19923784832, "7e35f6b4e6fc46f6c4b152b593d84d683c5ece695ae6ad734f556198c041bec1"),
}
# The Engram of that commit: the same name and size as the pinned one, converted in place (one tensor, split 6 of 6), so a new SHA-256.  Either file is
# the Engram of either layout (the pack reads the tables from both); the pin stays the old one, this hash is accepted beside it.
DSV41_ENGRAM_CONVERTED = (110595290816, "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3")
# DeepSeek-V4.1-Flash-1214 (DeepSeek's release of 2026-12-14; ISTA-DASLab's GSQ-RCO sets of 2026-12-22): the same model
# shape and keys as 1017's six-shard files (llama.cpp's layout), its own Engram (other tables than 1017's) and DSpark
# drafter (MXFP4), a newer chat template (parallel tool calls).  Five files a set, the first only metadata; the Engram
# is not counted in the split (split.count 5).  Its own family (deepseek41-1214): 1017's installs stay as they are.
DSV41B_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
DSV41B_SHARD = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-{quant}-{i:05d}-of-00005.gguf"
DSV41B_ENGRAM = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
DSV41B_DSPARK = "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
DSV41B_FILES = {
    "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf": (110595290720, "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf": (5779749, "d382675d3c36746e39bc332d8917df124b4f27c8383c4ae3700cf436d4dcbf60"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf": (39906244064, "733b153bb47ba1e4e988f0ce4e293a2181c76379cdd8987342ef5aa204dc43e8"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf": (39052700384, "d1847b0e7cffc0fca110de5107ecb17055c06dcce3140e84b30e28ad301291ca"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf": (39715165312, "ce383262780b36df5e2ab1f0395b4c0eb0f95d37d1c722dfd5b543ab71f34665"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf": (2359809152, "9d989b9513fee606692b72cbcd64ea443d99fec89cd634074c1beaa5f35fa105"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf": (5779749, "ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf": (20674880256, "57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf": (19119145088, "5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf": (39443632000, "888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf": (24596993728, "d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf": (5779751, "821a0a6fed78fd0e20cddb78a2fca1b48279dc68041f0d7d15b6b25dad69cbbf"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00005.gguf": (39822993184, "735a420392c1d334efeeb51d6e419aae7ddd8ed72489c8d2f9f35293933db723"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00005.gguf": (39185697280, "d1e2283185acfb61d0829f524f5397dbbdbdffaadd0491705c7b8415847099d7"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00005.gguf": (38856356416, "440ee858b909d66a2e1cb09a39dbda60901ad2a25ce2d919e777ff4249988735"),
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00005.gguf": (20934862400, "d94ab5ae0c9d0ec6807d1c47b485c1afd6af512b7202835c7ac459b63b4f4f5d"),
    "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf": (8506280032, "f8ce47f0f921eadd18993bfbbefb90d8382b47fc18e2379a487473035adb9bdd"),
}
# 1214's image encoder (llama.cpp's clip GGUF, projector deepseek41v): the PC's pack takes it (its vision.* tensors, read by
# strata-dsv41's own tower), Momoe's ggml engines' picture reader reads it as it is.  Q8_0: half the BF16 file's 0.97 GB
DSV41B_MMPROJ = "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
DSV41B_FILES[DSV41B_MMPROJ] = (518043616, "56150486a6f469ffc780d11fe75a2f6b506e632889c1b46176823ba7bcf3091d")
DSV41_ALL_FILES = {**DSV41_FILES, **DSV41_ISTA_FILES, **DSV41_ISTA6_FILES, **DSV41B_FILES}
# Since 2026-12-27 the Hub has only the converted Engram (the repository's history was rewritten): it is the pinned
# file (downloads are checked against it), and the older one, already on many disks, is accepted beside it
DSV41_SHA_ALSO = {DSV41_ISTA_ENGRAM: (DSV41_ISTA_FILES[DSV41_ISTA_ENGRAM][1],)}
DSV41_ALL_FILES[DSV41_ISTA_ENGRAM] = DSV41_ENGRAM_CONVERTED
# ISTA re-published the first shard of each set on 2026-10-26 with a larger chat template (images in tool results; their PATCHING.md, and what their
# patch_chat_template.py makes of a shard 1 already downloaded).  setup downloads the pinned revision, so DSV41_ISTA_FILES stays the older file; a
# newer shard 1 "already here" (--gguf-dir) is the same weights with the newer template and is accepted by its own size and SHA-256, never fetched.
# (Strata 94d7aab2)
DSV41_NEW_SHARD1 = {
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00004.gguf": (39358841536, "a7be0d5a48e4d1c13c5535f9123d9131ab8964e5acf8a0c01d14970e4b7f4df9"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf": (39535788064, "d9b949d55e27242b8afc7c2928749b888372d4c39682f9a131670d1c2555155e"),
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf": (39075725728, "2dfe9711eac1f7814aa59154d11e8f27739f8b96875dc1e667eac9f8c756e1fe"),
}


def dsv41_pin(f: Path, size: int, sha: str, own) -> tuple:
    """The (size, SHA-256) to check a DeepSeek file of yours against: a shard 1 with ISTA's 2026-10-26 chat template is
    accepted by its own size and hash (--gguf-dir only); everything else keeps its pin."""
    new = DSV41_NEW_SHARD1.get(f.name)
    if new and own and f.is_file() and f.stat().st_size == new[0] and new[0] != size:
        ok(f"{f.name}: the version with ISTA's newer chat template (the same weights); it is used as it is")
        return new
    return size, sha
DSV41_PROFILES = ROOT / "data" / "dsv41"           # the shipped hot-expert profiles (profile-2.00.bin, profile-2.25.bin)
DSV41_CONTEXT = 8192          # the context the engine was checked at upstream (4096 and 8192; 64K is not tried yet)
DSV41_EXE = "strata-dsv41.exe" if WIN else "strata-dsv41"
DSV41_SOURCES = ("CMakeLists.txt", "cmake", "src/dsv41", "include/strata/dsv41", "third_party/project-maya")


def _dsv41_set(label, about, ram_gb, quant, profile):
    return {"label": label, "about": about, "ram_gb": ram_gb, "recipe": "ista", "profile": profile,
            "shards": [DSV41_ISTA_SHARD.format(quant=quant, i=i) for i in range(1, 5)],
            "shards6": [DSV41_ISTA6_SHARD.format(quant=quant, i=i) for i in range(1, DSV41_ISTA6_SHARDS + 1)],
            "shared": [DSV41_ISTA_ENGRAM, DSV41_SHARD.format(i=1), DSV41_DSPARK]}


# The official sets first (a normal PC), Unsloth's 508 GB set last.  Quality against the original model: upstream's
# measurements (docs/DEEPSEEK41.md, 4,995 positions).
MULTI_FILE_FAMILIES = {
    "deepseek41": {
        "title": "DeepSeek-V4.1-Flash", "by": "DeepSeek; the 2-bit GGUFs by IST-DAS, UD-Q8_K_XL by Unsloth", "arch": "deepseek41",
        "about": "a big model (40 layers of 384 experts, 6 a word) for a 12 GB card and 40-64 GB of RAM: 239-274 GB of disk, "
                 "upstream measured 4.7-10 tokens a second on 12 GB cards; its own engine",
        "tag": "deepseek-v4.1-flash-", "name": "deepseek-v4.1-flash",
        "license": "DeepSeek's model license: https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "sha256": DSV41_ALL_FILES,
        "models": {
            "IST-DAS-2.00bpw": _dsv41_set(
                "IST-DAS 2.00 bpw", "138 GB of model + 111 GB n-gram table + 8 GB drafter (257 GB of disk); quality: perplexity "
                "+15.5% against the original (code +8.6%, agent work +5.3%)", 40, "IQ2_XXS", "profile-2.00.bin"),
            "IST-DAS-2.25bpw": _dsv41_set(
                "IST-DAS 2.25 bpw", "155 GB of model + 111 GB n-gram table + 8 GB drafter (274 GB of disk); quality: perplexity "
                "+7.3% (code +3.2%, agent work +2.2%)", 44, "IQ2_XS", "profile-2.25.bin"),
            "IST-DAS-1.75bpw": _dsv41_set(
                "IST-DAS 1.75 bpw", "121 GB of model + 111 GB n-gram table + 8 GB drafter (239 GB of disk); for 32-40 GB of RAM; "
                "perplexity +21%, noticeably weaker on plain prose", 34, "IQ1_M", "profile-2.00.bin"),
            "UD-Q8_K_XL": {"label": "Unsloth UD-Q8_K_XL", "recipe": "ud", "ram_gb": 306,
                           "about": "the experts in MXFP4 as DeepSeek made them, the rest in BF16: 508 GB, for several cards "
                                    "and hundreds of GB of RAM",
                           "shards": [DSV41_SHARD.format(i=i) for i in range(1, 10)], "shared": []},
        },
    },
}


def _dsv41b_set(label, about, ram_gb, quant):
    return {"label": label, "about": about, "ram_gb": ram_gb, "recipe": "ista", "profile": None, "release": "1214",
            "shards": [], "shards6": [DSV41B_SHARD.format(quant=quant, i=i) for i in range(1, 6)],
            "shared": [DSV41B_ENGRAM, DSV41B_DSPARK]}


# DeepSeek-V4.1-Flash-1214: quality from IST-DAS's model card (against the original 1214: AIME25, GPQA-Diamond,
# LiveCodeBench v6 at reasoning effort 50, task average 93.8); RAM from 1017's measured sets, scaled by the experts' size.
# No expert profile of its own yet (1017's are not used: another checkpoint)
MULTI_FILE_FAMILIES["deepseek41-1214"] = {
    "title": "DeepSeek-V4.1-Flash-1214", "by": "DeepSeek; the GSQ-RCO GGUFs by IST-DAS", "arch": "deepseek41",
    "about": "DeepSeek's December release of V4.1-Flash (much stronger at agent work and tool calls than 1017) for a 12 GB "
             "card and 30-64 GB of RAM: 223-258 GB of disk; its own engine",
    "tag": "deepseek-v4.1-flash-1214-", "name": "deepseek-v4.1-flash-1214",
    "license": "MIT: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "sha256": DSV41_ALL_FILES,
    "models": {
        "IQ2_XXS": _dsv41b_set("1214 IQ2_XXS (2.00 bpw)", "139 GB of model + 111 GB n-gram table + 8.5 GB drafter (258 GB of "
                               "disk); level with the original model in IST-DAS's tests (93.5 against 93.8)", 40, "IQ2_XXS"),
        "IQ1_M": _dsv41b_set("1214 IQ1_M (1.75 bpw)", "121 GB of model + 111 GB n-gram table + 8.5 GB drafter (241 GB of "
                             "disk); level with the original model in IST-DAS's tests (94.0 against 93.8)", 34, "IQ1_M"),
        "IQ1_S": _dsv41b_set("1214 IQ1_S (1.50 bpw)", "104 GB of model + 111 GB n-gram table + 8.5 GB drafter (223 GB of "
                             "disk); 98.9% of the original model in IST-DAS's tests", 30, "IQ1_S"),
    },
}


# Momoe's ggml engine runs DeepSeek-V4.1-Flash too (src/metal: deepseek41): on a Mac (momoe-metal) and on a GPU that
# shares the system's memory (momoe-cuda), installed by momoe_setup; a PC with its own NVIDIA card keeps upstream's
# strata-dsv41 (install_dsv41).  The same pinned IST-DAS shards; the Engram table in the shared folder ("extra"); the
# DSpark drafter is not used there.  Checked against strata-dsv41 (KL, greedy tokens) on prompts up to 2,110 tokens
GGML_FAMILIES["deepseek41"] = {
    "title": "DeepSeek-V4.1-Flash", "by": "DeepSeek; the 2-bit GGUFs by IST-DAS", "arch": "deepseek41",
    "about": "40 layers of 384 experts, 6 a word, and an n-gram table read from the SSD: a 249-266 GB download; on a "
             "Mac the experts that do not fit are read from the SSD",
    "hf": hf(DSV41_ISTA_REPO), "tag": "deepseek-v4.1-flash-", "name": "deepseek-v4.1-flash",
    "parts": {m: [(n, *DSV41_ISTA6_FILES[n]) for n in MULTI_FILE_FAMILIES["deepseek41"]["models"][m]["shards6"]]
              for m in ("IST-DAS-2.00bpw", "IST-DAS-2.25bpw", "IST-DAS-1.75bpw")},   # (dsv41_ggml_files: the four-shard set
                                                                                    # where it is already here)
    "extra": [(DSV41_ISTA_ENGRAM, "deepseek-v4.1-flash-shared", "--engram")],   # (the file, its folder, its flag)
    # its DSpark drafter (8 GB; 7.6 GiB in memory): on by default on a GPU that shares the system's memory (the Spark:
    # chat 16.0 -> 19.2 tok/s), off on a Mac (the 64 GB M1 Ultra: +5-11% writing, -4-5% prompts); --draft / asked
    "drafter": (DSV41_DSPARK, "deepseek-v4.1-flash-shared", "--dspark", 7.6),
    "models": {"IST-DAS-2.00bpw": {"about": "2.00 bpw, 138 GB + the 111 GB n-gram table; measured on a 64 GB Mac",
                                   "ram_gb": 64},
               "IST-DAS-2.25bpw": {"about": "2.25 bpw, 155 GB + the n-gram table; better quality, not measured here",
                                   "ram_gb": 64},
               "IST-DAS-1.75bpw": {"about": "1.75 bpw, 121 GB + the n-gram table; weaker on prose, not measured here",
                                   "ram_gb": 48}},
    "default": "IST-DAS-2.00bpw",
    "context": 32768, "min_vram_gb": 12, "engine_ready_s": 3600,
    # a Mac's pool this much smaller than mac_pool_gib's: on the 64 GB M1 Ultra a 36 GiB pool (46 GiB of Metal memory with
    # the staging copy) froze the machine, while 28 and 32 GiB wrote at 8.7 and 8.9 tok/s (2026-10-26): 28 there
    "mac_margin_gib": 7,
    # the DGX Spark: with the engine's 10 GiB kept (a 95 GiB pool) the memory available fell to 8 GB while it wrote; with
    # 20 (85 GiB) to 17-18 GB, at the same speed (12.2 tok/s, 2026-10-27)
    "uma_reserve_gib": 20,
    "license": "DeepSeek's model license: https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
}


# 1214 on the ggml engine: 1017's settings (the same model shape), its own files
GGML_FAMILIES["deepseek41-1214"] = {
    **GGML_FAMILIES["deepseek41"],
    "title": "DeepSeek-V4.1-Flash-1214", "by": "DeepSeek; the GSQ-RCO GGUFs by IST-DAS",
    "about": "DeepSeek's December release of V4.1-Flash: 40 layers of 384 experts, 6 a word, and an n-gram table read from "
             "the SSD: a 223-258 GB download; on a Mac the experts that do not fit are read from the SSD",
    "hf": hf(DSV41B_REPO), "tag": "deepseek-v4.1-flash-1214-", "name": "deepseek-v4.1-flash-1214",
    "parts": {m: [(n, *DSV41B_FILES[n]) for n in d["shards6"]]
              for m, d in MULTI_FILE_FAMILIES["deepseek41-1214"]["models"].items()},
    "extra": [(DSV41B_ENGRAM, "deepseek-v4.1-flash-1214-shared", "--engram")],
    "drafter": (DSV41B_DSPARK, "deepseek-v4.1-flash-1214-shared", "--dspark", 8.0),
    "models": {"IQ2_XXS": {"about": "2.00 bpw, 139 GB + the 111 GB n-gram table; not measured here yet", "ram_gb": 64},
               "IQ1_M": {"about": "1.75 bpw, 121 GB + the n-gram table; not measured here yet", "ram_gb": 48},
               "IQ1_S": {"about": "1.50 bpw, 104 GB + the n-gram table; not measured here yet", "ram_gb": 42}},
    "default": "IQ2_XXS",
    "license": "MIT: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214",
    # its image encoder (--vision yes), read by the picture reader (llama.cpp's deepseek41v, VISION_LLAMA_COMMIT)
    "mmproj": (DSV41B_MMPROJ, *DSV41B_FILES[DSV41B_MMPROJ]),
}
DSV41_FAMILIES = ("deepseek41", "deepseek41-1214")


def dsv41_hf(name: str) -> str:
    """Where a DeepSeek file is downloaded from (its repository's folder at the pinned revision)."""
    if name in DSV41_ISTA_FILES or name in DSV41_ISTA6_FILES:
        return hf(DSV41_ISTA_REPO)
    if name in DSV41B_FILES:
        return hf(DSV41B_REPO)
    if name == DSV41_DSPARK:
        return hf(DSV41_REPO)
    return hf(DSV41_REPO) + "UD-Q8_K_XL/"


def dsv41_ggml_files(q: str, folder: Path, files: list, family: str = "deepseek41") -> list:
    """DeepSeek on Momoe's ggml engine: the size's six-shard files (`files`, the Hub's only layout since 2026-12-27), or
    the four-shard set of 2026-10-24 where it is already in `folder` (1017 only)."""
    md = MULTI_FILE_FAMILIES[family]["models"][q]
    if not md["shards"]:
        return files
    if md.get("recipe") != "ista" or dsv41_layout_of(md, lambda n: (folder / n).exists()) != "four":
        return files
    return [(dsv41_hf(n) + n, n, *DSV41_ISTA_FILES[n]) for n in md["shards"]]


def dsv41_folder(a, fam: dict, model: str) -> Path:
    """Where the set's shards are: --gguf-dir (a folder with the shards, or with the set's own folder inside), else the
    models folder's own."""
    if a.gguf_dir:
        folder = Path(a.gguf_dir).resolve()
        d = fam["models"][model]
        if not any((folder / n).exists() for n in [*d["shards"], *(d.get("shards6") or [])]) and (folder / model).is_dir():
            return folder / model
        return folder
    return Path(a.models_dir) / (fam["tag"] + model)


def dsv41_layout_of(md: dict, present) -> str:
    """Which layout of a set the files are: "four" (the pinned files) or "six" (ISTA-DASLab's 2026-10-27 re-split, DSV41_ISTA6_FILES).
    `present(name)` says whether a file is there.  Six only when its files are there and the four-shard ones are not (or are not whole
    while the six are): a folder holding both whole sets is used as the pinned four-shard one."""
    four = [bool(present(n)) for n in md["shards"]]
    six = [bool(present(n)) for n in md.get("shards6") or []]
    if not any(four):                                # (nothing of the four-shard set here: the six-shard one, the only
        return "six"                                 # layout the Hub has since 2026-12-27)
    return "six" if six and any(six) and all(six) and not all(four) else "four"


def dsv41_pack_layout(pack: Path) -> str | None:
    """"four" or "six" when the pack names the files of that layout (tensors.txt's `file N <name>` lines), else None.  The pack folder is
    the same for both layouts of a set, and a pack points into the files it was made from: one made from the other layout's files must be
    built again."""
    try:
        with (Path(pack) / "tensors.txt").open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.startswith("file "):
                    break
                if "-of-00006" in line:
                    return "six"
                if "-of-00004" in line:
                    return "four"
    except OSError:
        pass
    return None


def dsv41_shared_dir(a, fam: dict) -> Path:
    """The files the official sets share (the Engram, the drafter, the metadata shard): one folder, so a second set does
    not download the 111 GB Engram again."""
    return Path(a.models_dir) / (fam["tag"] + "shared")


def dsv41_find_shared(a, name: str, folder: Path, shared: Path) -> Path:
    """A shared file the person already has, at its pinned size: in the shared folder, beside the shards, or (--gguf-dir)
    the folder above them; else where it is downloaded to (the shared folder)."""
    sizes = [DSV41_ALL_FILES[name][0], *[p[0] for p in PREVIOUS_FILES.get(name, ())]]   # (an earlier version's too)
    for d in (shared, folder, *([folder.parent] if a.gguf_dir else [])):
        f = d / name
        if f.is_file() and f.stat().st_size in sizes:
            return f
    return shared / name


def dsv41_pack_vision(pack: Path) -> bool:
    """Whether a pack holds a vision tower (its ds4.txt's vision.num_hidden_layers)."""
    try:
        for line in (pack / "ds4.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, v = line.partition(" ")
            if k == "vision.num_hidden_layers":
                return int(float(v or 0)) > 0
    except (OSError, ValueError):
        pass
    return False


def dsv41_pack_cmd(folder: Path, shards: list, engram: Path, meta: Path, dspark: Path, pack: Path, mmproj=None) -> list:
    """Upstream's pack recipe for an official IST-DAS set, this and nothing else: --skip-tensors / --dense-override pack
    without an error and give garbage text.  The drafter's noise token (128799) and markov rank (256) are stated: the
    IST-DAS GGUFs do not carry them.  --shards names the four files, so an Engram or another set in the same folder is not
    read as part of the model."""
    return [sys.executable, str(ROOT / "tools" / "dsv41" / "pack_gguf.py"), "--model", str(folder), "--shards",
            *[Path(n).name for n in shards], "--engram", str(engram), "--engram-meta", str(meta), "--dspark-gguf", str(dspark),
            "--dspark-noise-token", "128799", "--dspark-markov-rank", "256", "--mmproj", str(mmproj) if mmproj else "none",
            "--out", str(pack)]


def dsv41_engine_env(lib_dirs) -> dict:
    env = dict(os.environ)
    dirs = [str(d) for d in lib_dirs or [] if d]
    if dirs:
        var = "PATH" if WIN else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


def dsv41_pack_info(exe: Path, pack: Path, lib_dirs) -> tuple[bool, str]:
    """`strata-dsv41 --pack-info --pack P`: (True, text) when every file of the pack is there (no MISSING line)."""
    try:
        r = subprocess.run([str(exe), "--pack-info", "--pack", str(pack)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300, env=dsv41_engine_env(lib_dirs))
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"the engine could not read the pack: {e}"
    text = (r.stdout or "") + (r.stderr or "")
    return r.returncode == 0 and "MISSING" not in text and "all present" in text, text


def dsv41_smoke(exe: Path, pack: Path, lib_dirs, gpus=None, timeout: int = 5400) -> tuple[bool, str]:
    """16 tokens of a fixed prompt through the engine (tools/dsv41/smoke.py), the text checked: (True, text) or (False,
    why).  A few minutes: the engine reads what it needs from the disk the first time."""
    cmd = [sys.executable, str(ROOT / "tools" / "dsv41" / "smoke.py"), "--exe", str(exe), "--pack", str(pack)]
    env = dsv41_engine_env(lib_dirs)
    if gpus:                                   # the cards as nvidia-smi numbers them, as the server's child_env sets them: CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # own order (fastest first) can number them otherwise (an RTX 4070 Ti beside a
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)   # 3060: --gpus 1 ran on the 3060)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"the test run did not finish: {e}"
    return r.returncode == 0, ((r.stdout or "") + (r.stderr or "")).strip()[-1500:]


def build_dsv41_engine(gpu, yes, llama, toolkit=13) -> tuple[Path, list]:
    """strata-dsv41 compiled for this PC's cards (as build_engine compiles Momoe's): build-dsv41/, the result in
    engine-dsv41/ with its BUILD.json; compiled again when its sources changed.  (exe, the CUDA library folders)."""
    eng = ROOT / "engine-dsv41"
    eng.mkdir(exist_ok=True)
    stamp = eng / "BUILD.json"
    meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    src = source_hash(DSV41_SOURCES)
    archs = sorted({int(x) for x in gpu.get("archs", [gpu["arch"]])} | {int(x) for x in meta.get("archs", [])})
    if (eng / DSV41_EXE).exists() and meta.get("src") == src and set(archs) <= set(meta.get("archs", [])):
        ok("DeepSeek engine already built for this PC")
        return eng / DSV41_EXE, release_cuda_dirs(yes) if meta.get("release") else meta.get("cuda_dirs", [])
    nvcc, vcvars = install_build_tools({**gpu, "archs": archs, "toolkit": toolkit}, yes)
    bdir = ROOT / "build-dsv41"
    say("  Compiling DeepSeek's engine for " + ", ".join(f"sm_{x}" for x in archs) + " (10-20 minutes, once) ...")
    cmake_build(ROOT, bdir, "strata-dsv41",
                ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_BUILD_DSV41=ON",
                 f"-DCMAKE_CUDA_ARCHITECTURES={release_cuda_archs(archs)}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                 *toolkit_root_defs(nvcc), f"-DSTRATA_GGML_DIR={llama}", *host_compiler_defs(True),
                 *engine_defs(archs, toolkit), *(["-DSTRATA_PORTABLE=ON"] if RELEASE_BUILD else [])],
                vcvars, "build-dsv41.bat")
    shutil.copy2(bdir / DSV41_EXE, eng / DSV41_EXE)
    bindir = Path(nvcc).parent
    dirs = [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()]
    stamp.write_text(json.dumps({"source": "local", "archs": archs, "cuda_dirs": dirs, "src": src}, indent=1))
    ok(f"DeepSeek engine compiled: {eng / DSV41_EXE}")
    return eng / DSV41_EXE, dirs


def update_dsv41_engine(cfgs: list) -> None:
    """--update: strata-dsv41 compiled again when its sources changed (build_dsv41_engine's own test), for the cards it
    was compiled for (engine-dsv41/BUILD.json), when an installed model runs it."""
    if not any(Path(c.get("exe", "")).name == DSV41_EXE for c in cfgs):
        return
    stamp = ROOT / "engine-dsv41" / "BUILD.json"
    archs = json.loads(stamp.read_text(encoding="utf-8")).get("archs", []) if stamp.exists() else []
    if not archs:
        warn("the DeepSeek engine has no record of the cards it was compiled for: run setup for the DeepSeek model again "
             "to compile it")
        return
    build_dsv41_engine({"arch": str(archs[0]), "archs": archs}, True, get_llama_cpp())


def install_dsv41(a, data: Path, family, gpu, hip, cards, port, ram) -> int:
    """Steps 2-7 for DeepSeek-V4.1-Flash (MULTI_FILE_FAMILIES), after upstream's: where it fits (strata_control/dsv41_fit.py,
    said plainly: a model larger than this computer's memory is a warning, never a refusal), the engine (compiled here),
    the pinned shards and shared files (or your own, --gguf-dir), the engine's pack folder (checked, then a 16-token test
    question), the config.  The engine places the experts itself (as many as the cards hold, the rest on the CPU)."""
    from strata_control import dsv41_fit
    fam = MULTI_FILE_FAMILIES[family]
    if hip:
        fail(f"{fam['title']} runs on NVIDIA cards in Momoe for now (its AMD build is not tested here)",
             "use an NVIDIA card, or another model")
    say()
    say(f"  {fam['title']} - {fam['by']}: {fam['about']}")
    say(f"  Its license: {fam['license']}")
    names = list(fam["models"])
    if a.model and a.model not in names:
        fail(f"{fam['title']} has no {a.model} model file", "choose: " + ", ".join(names))
    if a.model:
        model = a.model
    else:
        try:
            room = free_gb(Path(a.models_dir) if Path(a.models_dir).exists() else Path(a.models_dir).parent)
        except Exception:                                    # noqa: BLE001 - the disk is only a hint here
            room = None
        rec = dsv41_fit.recommend(ram, room, fam["models"][names[0]].get("release", "1017"))   # what memory and disk suit
        for i, m in enumerate(names, 1):
            say(f"  {i}) {fam['models'][m]['label']}: {fam['models'][m]['about']}" + ("   (recommended)" if m == rec else ""))
        model = names[int(ask("Which version?", [str(i) for i in range(1, len(names) + 1)], str(names.index(rec) + 1),
                              a.yes)) - 1]
    ok(f"size: {model}")
    md = fam["models"][model]
    ista = md["recipe"] == "ista"
    tag = fam["tag"] + model
    ctx = a.context or DSV41_CONTEXT
    folder = dsv41_folder(a, fam, model)
    layout = dsv41_layout_of(md, lambda n: (folder / n).exists()) if ista else "four"
    shards = [folder / n for n in (md["shards6"] if layout == "six" else md["shards"])]
    if layout == "six" and a.gguf_dir:
        say(f"  {folder} holds ISTA-DASLab's six-shard files of 2026-10-27 ({len(shards)} files and the Engram as the sixth): they are used where they are.")
    elif layout == "four" and not a.gguf_dir:
        say(f"  {folder} holds the four-shard files of 2026-10-24 (no longer on the Hub): they are used where they are.")
    shared_dir = dsv41_shared_dir(a, fam)
    shared = [dsv41_find_shared(a, n, folder, shared_dir) for n in md["shared"]]
    own_files = {f: bool(a.gguf_dir) or f.parent != shared_dir for f in shared}   # found outside setup's folder: the person's

    def partial(f: Path) -> int:
        p = f.with_name(f.name + ".part")
        return p.stat().st_size if p.is_file() else 0

    left = sum(0 if f.exists() and (done(f) or a.gguf_dir or own_files.get(f)) else fam["sha256"][f.name][0] - partial(f)
               for f in [*shards, *shared]) / 1e9
    probe = folder if folder.exists() else (folder.parent if folder.parent.exists() else Path(a.models_dir))
    free = free_gb(probe)
    plan = dsv41_fit.plan([{**c, "vram_gb": float(c.get("vram_gb") or 0)} for c in cards], ram, free if left else None, ctx,
                          model=model)
    say()
    for line in plan["lines"]:
        say("  " + line)
    if left:
        say(f"  Download: {left:.0f} GB to fetch (checked against pinned sizes and SHA-256; it resumes if it stops). At 50 MB/s "
            f"that is {left * 1e9 / 50e6 / 3600:.1f} hours. Files you already have: --gguf-dir DIR.")
    for w in plan["warnings"]:
        if "free disk space" not in w:                        # the disk is a hard limit, said below
            warn(w)
    if plan["verdict"] == "spills":
        confirm_risk(f"{model} runs best with about {plan['ram_needed_gb']:.0f} GB of RAM beside the graphics memory and this "
                     f"PC has {ram:.0f} GB: most of its experts are read from the disk while it answers (slow)", bool(a.model),
                     a.yes, f"{model} needs about {plan['ram_needed_gb']:.0f} GB of RAM",
                     f"more RAM or cards fix it; --model {model} --yes installs it anyway", "  Install it anyway?")
    if left and free < left:
        fail(f"not enough free disk space in {folder}: need ~{left:.0f} GB, {free:.0f} GB free",
             "use --models-dir on a bigger drive (an NVMe drive is best: the n-gram table is read from it while the model "
             "answers), or --gguf-dir for files you already have")
    if ctx > 65536:
        warn(f"{ctx // 1024}K tokens of context: the engine was checked at 4K and 8K; longer is kept as you chose, but untested")
    pictures = a.vision in ("yes", "gpu", "cpu")
    if pictures and md.get("release") != "1214":
        warn(f"{fam['title']} cannot read pictures (1017 has no image encoder; 1214 does): images off")
        pictures = False
    mmproj = dsv41_find_shared(a, DSV41B_MMPROJ, folder, shared_dir) if pictures else None
    if a.check:
        say(f"\nThis PC can run {fam['title']} {model} as said above. Run it again without --check to install.")
        return 0

    step(3, "Python packages")
    pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES, "Python packages (cmake, the server's)")

    step(4, "the DeepSeek engine")
    exe, lib_dirs = build_dsv41_engine(gpu, a.yes, get_llama_cpp())

    step(5, f"downloading {fam['title']} {model}")
    for f in shards:
        if f.exists() and done(f):
            ok(f"{f.name} already downloaded")
        else:
            if a.gguf_dir and not f.exists():
                fail(f"{f} is missing", f"put {f.name} in {folder}, or drop --gguf-dir to download it")
            if not a.gguf_dir:
                download(dsv41_hf(f.name) + f.name, f)
        verify_sha256(f, *dsv41_pin(f, *fam["sha256"][f.name], a.gguf_dir), own=bool(a.gguf_dir))
    if mmproj is not None:                            # (1214's image encoder, with --vision yes: beside the Engram)
        own_files[mmproj] = bool(a.gguf_dir) or mmproj.parent != shared_dir
        shared = [*shared, mmproj]
    for f in shared:                                  # the Engram, the drafter, the metadata shard: once for every official set
        if f.exists() and (done(f) or own_files[f]):
            ok(f"{f.name} already here ({f.parent})")
        else:
            download(dsv41_hf(f.name) + f.name, f)
        verify_sha256(f, *fam["sha256"][f.name], own=own_files[f], also=DSV41_SHA_ALSO.get(f.name, ()))
    ok(f"model files: {folder}")

    step(6, "preparing the model for Momoe")
    pack = data / "packs" / tag.lower()            # the engine's map of the shards, the tokenizer: a few MB
    have_pack = (pack / "tokenizer" / "vocab.json").exists() and (pack / "tensors.txt").exists()
    if have_pack and ista and dsv41_pack_vision(pack) != bool(mmproj):   # (pictures asked for now, or no longer)
        say(f"  the pack from an earlier run was made {'without' if mmproj else 'with'} the image encoder: building it again")
        shutil.rmtree(pack, ignore_errors=True)
        have_pack = False
    if have_pack and ista and dsv41_pack_layout(pack) not in (None, layout):
        warn(f"the pack from an earlier run was made from the {'four' if layout == 'six' else 'six'}-shard files of this set; these are the "
             f"{layout}-shard files: building it again")
        shutil.rmtree(pack, ignore_errors=True)
        have_pack = False
    if have_pack and ista and not dsv41_pack_info(exe, pack, lib_dirs)[0]:
        warn("the pack from an earlier run is incomplete; building it again")
        shutil.rmtree(pack, ignore_errors=True)
        have_pack = False
    if not have_pack:
        engram, *meta, dspark = [f for f in shared if f != mmproj]   # (1214: no metadata shard; its own first file has the keys)
        run(dsv41_pack_cmd(folder, shards, engram, meta[0] if meta else shards[0], dspark, pack, mmproj) if ista else
            [sys.executable, str(ROOT / "tools" / "dsv41" / "pack_gguf.py"), "--model", str(folder), "--out", str(pack)])
    if ista:
        prof = DSV41_PROFILES / (md["profile"] or "-")  # which experts are used most: the RAM store starts with them
        if md["profile"] and prof.is_file() and not (pack / "expert-profile.bin").exists():
            shutil.copyfile(prof, pack / "expert-profile.bin")
        good, why = dsv41_pack_info(exe, pack, lib_dirs)
        if not good:
            tail = "\n".join(l for l in why.splitlines() if "MISSING" in l)[:600]
            fail(f"the model's pack is not complete ({tail or why[-300:]})",
                 f"delete {pack} and run setup again; if it is still incomplete, the files in {folder} may be damaged")
        ok(f"pack: {pack} (checked: every file the engine needs is there)")
        if os.environ.get("STRATA_DSV41_NO_SMOKE") == "1":
            warn("the 16-word test run was skipped (STRATA_DSV41_NO_SMOKE=1)")
        else:
            say("  Testing the model with a short question (a few minutes: the engine reads the first experts from the disk) ...")
            good, why = dsv41_smoke(exe, pack, lib_dirs, [c["index"] for c in cards])
            if not good:
                fail("the model does not answer sensibly after the preparation: " + (why.splitlines()[-1] if why else "no answer"),
                     f"delete {pack} and run setup again so the pack is built fresh")
            ok("test question answered sensibly")
    else:
        ok(f"pack: {pack}")

    step(7, "the config")
    # upstream's: --dspark auto, never off ("off" still loads the drafter, and its 7 GB of experts take the graphics memory);
    # the RAM store sizes itself; <pack>/expert-profile.bin is read without a flag; --dspark-conf 0.65 the drafts'
    # confidence floor; the engine picks the prompt chunk itself
    args = ["--pack", str(pack), "--max-context", str(ctx), "--eos", "1", "--dspark", "auto",
            *(["--dspark-conf", "0.65"] if ista else []), *plan["args"]]
    cfg_path = name_config(config_path_for(a.config_name, tag) if a.config_name else
                           config_dir() / f"strata-{tag.lower()}.json", a)
    cfg = {"exe": str(exe), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": f"{fam['name']}-{model.lower()}", "arch": fam["arch"],
           "log": str(ROOT / "logs" / (cfg_path.stem + ".log")), "lib_dirs": lib_dirs, "port": port, "setup_tag": tag,
           "engine_ready_s": 3600,                      # 150-300 GB read from the files: a slow disk needs its time
           "gpu": [c["index"] for c in cards] if len(cards) > 1 else cards[0]["index"]}
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    write_setup_config(cfg_path, cfg)
    ok(f"config: {cfg_path.name}")
    say()
    say("All set.")
    say(f"  API (OpenAI):     http://127.0.0.1:{port}/v1")
    say(f"  API (Anthropic):  http://127.0.0.1:{port}/v1/messages")
    say("  Loading takes a few minutes: the CPU's share of the experts is read from the files first.")
    if a.no_start:
        return 0
    return start(cfg_path, port)


# ------------------------------------------------------------------------------------------------ Inkling-2-Mini
# Thinking Machines' Inkling-2-Mini (Apache-2.0; Unsloth's GGUFs) on upstream Strata's own engine for it, strata-inkling
# (src/inkling2, vendored from upstream b28ca95e3; built as its own CMake project into engine-inkling/).  NVIDIA cards for now.
# Sizes and SHA-256 of the files at the pinned revision (2026-11-23).  Measured on firefly's RTX 4070 Ti + 62 GB of RAM
# (UD-IQ4_XS, through the server): 45-49 tok/s writing, a 4,359-token prompt read in 9.0 s.  Drafting (DSpark) is off: on
# that card it measured slower (37.7 / 43.9 / 35.5 tok/s against 45.0 / 49.3 / 44.7).  Pictures: opt-in (--vision yes).
INKLING_EXE = "strata-inkling.exe" if WIN else "strata-inkling"
INKLING_REPO = "unsloth/Inkling-2-Mini-GGUF"
INKLING_SOURCES = ("src/inkling2", "src/quant", "src/artifact/strata_reader.cpp", "src/hy4flash/run", "include",
                   "third_party/zstd-dec", "third_party/stb", "cmake/strata_symbols.cmake")
INKLING_FILES = {
    "Inkling-2-Mini-UD-Q8_K_XL.gguf": (22_867_452_896, "2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68"),
    "Inkling-2-Mini-UD-Q4_K_XL.gguf": (17_629_760_736, "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"),
    "Inkling-2-Mini-UD-IQ4_XS.gguf": (15_733_756_512, "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"),
    "Inkling-2-Mini-UD-IQ3_XXS.gguf": (11_663_310_784, "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657"),
    "Inkling-2-Mini-UD-Q2_K_XL.gguf": (9_138_716_608, "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"),
}
# The picture reader strata-inkling reads (--vision): upstream's own file (the mmproj GGUFs are llama.cpp's and it does not read
# them).  v1, the one this engine's source (b28ca95e3) pins; on CUDA the engine encodes pictures on the CPU.
INKLING_VISION_REPO = "strata-engine/Inkling-2-Mini-Strata"
INKLING_VISION_FILE = "Inkling-2-Mini-Vision-v2.strata"     # upstream 0.2.23's: the same 422 tensors as v1, laid out for 16 KiB pages
INKLING_VISION_PIN = (636_551_168, "34a176505276729b58744fc9ee40a5005bbff9a590d8e1f7dbe82baf33ef07d5")
# its drafter (opt-in: --draft on, or the question): incoai's DFlash 2 file, read by the engine as dflash2.safetensors
# beside the model.  Measured (bench/results/2026-11-28-inkling-draft, the server's benchmark, UD-IQ4_XS): chat with
# thinking on 51.4 -> 94.6 tok/s on an RTX 4070 Ti + RTX 3060 (every expert on the cards), 53.1 -> 78.8 on the Spark;
# 46.9 -> 46.0 on the 4070 Ti alone; agent sessions 2-4% slower everywhere.  The Metal engine refuses it with a GGUF
INKLING_DRAFTER_REPO = "incoai/Inkling-2-Mini-DFlash2"
INKLING_DRAFTER_SRC = "model.safetensors"
INKLING_DRAFTER_FILE = "dflash2.safetensors"
INKLING_DRAFTER_PIN = (989_975_616, "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee")


def inkling_drafting(a, gpu: dict, cards: list, cfg_path: Path) -> bool:
    """Drafting with the DFlash 2 drafter: --draft on / off, else an earlier config's choice with --yes, else asked (in a
    terminal), off by default.  Not on a Mac (its engine takes the drafter only beside upstream's .strata pack)."""
    asked = getattr(a, "draft", None)
    if gpu.get("metal"):
        if asked == "on":
            warn("--draft on: Inkling's Metal engine runs its drafter only with upstream's .strata pack, not a GGUF: not used")
        return False
    if asked in ("on", "off"):
        return asked == "on"
    prior = None
    if cfg_path.exists():
        try:
            prior = json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("drafting")
        except (OSError, ValueError, AttributeError):
            prior = None
    if getattr(a, "yes", False) or not sys.stdin.isatty():
        return str(prior or "off").lower() in ("dspark", "on")
    say()
    say("  Drafting: a 1 GB drafter guesses the next few words and the model keeps the ones it would have written (the")
    say("  answer stays the model's). It speeds up chat where every expert is on the card(s): measured +41-84% on two")
    say("  12 GB cards, +19-48% on the DGX Spark, none on one 12 GB card. It does not help agent work (Claude Code,")
    say("  tools, code edits: 2-4% slower) and reads prompts 1-12% slower.")
    return ask("  Use drafting? (y / n)", ["y", "n"], "y" if str(prior).lower() in ("dspark", "on") else "n", False) == "y"
INKLING_VISION_V1 = ("Inkling-2-Mini-Vision.strata", 636_526_592, "6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc677")   # an earlier install's: kept and used
INKLING_FAMILIES = {
    "inkling2": {
        "title": "Inkling-2-Mini", "by": "Thinking Machines; GGUFs by Unsloth", "arch": "inkling2_loop",
        "about": "26B with 3.4B active a word (some layers run three times): 9-23 GB of disk; its own engine",
        "tag": "inkling-2-mini-", "name": "inkling-2-mini", "context": 32768,
        "license": "Apache-2.0: https://huggingface.co/thinkingmachines/Inkling-2-Mini",
        # ram_gb: the RAM it is recommended from (the file in pinned RAM beside the card's share, plus room).  Measured on an
        # RTX 4070 Ti (12 GB): writing at a 512-token prompt (--bench), and the KL against UD-Q8_K_XL on 1,000 tokens of
        # mixed text and code (--kld-eval): 0.0060 Q4_K_XL, 0.0066 IQ4_XS, 0.040 IQ3_XXS, 0.094 Q2_K_XL
        "models": {
            "UD-Q8_K_XL": {"about": "8-bit, 22.9 GB: the closest to the original; 32 tok/s on a 12 GB card", "ram_gb": 48},
            "UD-Q4_K_XL": {"about": "4-bit, 17.6 GB: as close as UD-IQ4_XS, a little slower (44 tok/s)", "ram_gb": 32},
            "UD-IQ4_XS": {"about": "4-bit, 15.7 GB: nearly the 8-bit file's answers (96% the same next word), 47 tok/s",
                          "ram_gb": 24},
            "UD-IQ3_XXS": {"about": "3-bit, 11.7 GB: faster on a 12 GB card (71 tok/s), noticeably less exact (91%)", "ram_gb": 16},
            "UD-Q2_K_XL": {"about": "2-bit, 9.1 GB: the fastest (80 tok/s), the least exact (87%)", "ram_gb": 12},
        },
        "default": "UD-IQ4_XS",
    },
}


def inkling_file(model: str) -> str:
    return f"Inkling-2-Mini-{model}.gguf"


def inkling_recommend(ram: float) -> str:
    """The version recommended for this much RAM: UD-IQ4_XS (the measured one) from 24 GB, else the largest that fits."""
    fam = INKLING_FAMILIES["inkling2"]
    if ram >= fam["models"][fam["default"]]["ram_gb"]:
        return fam["default"]
    fits = [m for m, d in fam["models"].items() if d["ram_gb"] <= ram]
    return fits[0] if fits else "UD-Q2_K_XL"


def build_inkling_engine(gpu, yes, toolkit=13) -> tuple[Path, list]:
    """strata-inkling compiled for this PC's cards (src/inkling2 as its own CMake project): build-inkling/, the result in
    engine-inkling/ with its BUILD.json; compiled again when its sources changed.  (exe, the CUDA library folders).
    On a Mac: its Metal build (the CMake project adds it on Apple), no CUDA."""
    eng = ROOT / "engine-inkling"
    eng.mkdir(exist_ok=True)
    stamp = eng / "BUILD.json"
    meta = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    src = source_hash(INKLING_SOURCES)
    if sys.platform == "darwin":
        if (eng / INKLING_EXE).exists() and meta.get("src") == src and meta.get("backend") == "metal":
            ok("Inkling engine already built for this Mac")
            return eng / INKLING_EXE, []
        bdir = ROOT / "build-inkling"
        say("  Compiling Inkling's engine for Metal (a few minutes, once) ...")
        cmake_build(ROOT / "src" / "inkling2", bdir, "strata-inkling", [], None, "")
        shutil.copy2(bdir / INKLING_EXE, eng / INKLING_EXE)
        stamp.write_text(json.dumps({"source": "local", "backend": "metal", "src": src}, indent=1))
        ok(f"Inkling engine compiled: {eng / INKLING_EXE}")
        return eng / INKLING_EXE, []
    archs = sorted({int(x) for x in gpu.get("archs", [gpu["arch"]])} | {int(x) for x in meta.get("archs", [])})
    if (eng / INKLING_EXE).exists() and meta.get("src") == src and set(archs) <= set(meta.get("archs", [])):
        ok("Inkling engine already built for this PC")
        return eng / INKLING_EXE, meta.get("cuda_dirs", [])
    nvcc, vcvars = install_build_tools({**gpu, "archs": archs, "toolkit": toolkit}, yes)
    bdir = ROOT / "build-inkling"
    arch_list = ";".join(str(x) for x in archs)
    say("  Compiling Inkling's engine for " + ", ".join(f"sm_{x}" for x in archs) + " (5-10 minutes, once) ...")
    cmake_build(ROOT / "src" / "inkling2", bdir, "strata-inkling",
                ["-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch_list}", f"-DSTRATA_INK_CUDA_ARCHS={arch_list}",
                 f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc), *host_compiler_defs(True)],
                vcvars, "build-inkling.bat")
    shutil.copy2(bdir / INKLING_EXE, eng / INKLING_EXE)
    bindir = Path(nvcc).parent
    dirs = [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()]
    stamp.write_text(json.dumps({"source": "local", "archs": archs, "cuda_dirs": dirs, "src": src}, indent=1))
    ok(f"Inkling engine compiled: {eng / INKLING_EXE}")
    return eng / INKLING_EXE, dirs


def update_inkling_engine(cfgs: list) -> None:
    """--update: strata-inkling compiled again when its sources changed, for the cards it was compiled for, when an
    installed model runs it."""
    if not any(Path(c.get("exe", "")).name == INKLING_EXE for c in cfgs):
        return
    if sys.platform == "darwin":                       # the Metal build: no cards to record (build_inkling_engine checks its source)
        build_inkling_engine({"arch": "metal", "index": 0}, True)
        return
    stamp = ROOT / "engine-inkling" / "BUILD.json"
    archs = json.loads(stamp.read_text(encoding="utf-8")).get("archs", []) if stamp.exists() else []
    if not archs:
        warn("the Inkling engine has no record of the cards it was compiled for: run setup for Inkling-2-Mini again")
        return
    build_inkling_engine({"arch": str(archs[0]), "archs": archs}, True)


def inkling_tokenizer(exe: Path, model: Path, out: Path, lib_dirs: list) -> None:
    """The server's tokenizer files (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja) from the
    model file: the engine writes its tokenizer and template (--export-tokenizer), tools/inkling_tokenizer.py converts them."""
    if (out / "vocab.json").exists() and (out / "chat_template.jinja").exists():
        ok(f"tokenizer: {out}")
        return
    raw = out.with_name(out.name + "-export")
    raw.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if lib_dirs:
        var = "PATH" if WIN else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join([*lib_dirs, *([env[var]] if env.get(var) else [])])
    done_run = subprocess.run([str(exe), "--export-tokenizer", str(model), str(raw)], capture_output=True, text=True,
                              errors="replace", timeout=300, env=env)
    if done_run.returncode != 0 or not (raw / "tokenizer.hf.json").is_file():
        fail(f"the engine could not read the tokenizer from {model.name}: " + (done_run.stderr or done_run.stdout)[-400:],
             "check the file (setup verifies its SHA-256), or run setup again")
    sys.path.insert(0, str(ROOT / "tools"))
    import inkling_tokenizer as ink_tok
    ink_tok.convert_files(raw / "tokenizer.hf.json", raw / "chat_template.jinja", out)
    shutil.rmtree(raw, ignore_errors=True)
    ok(f"tokenizer: {out}")


def inkling_shared_memory(a, data: Path, port: int, family: str, checked: bool = False) -> int:
    """Inkling-2-Mini on a GPU that shares the system's memory (the DGX Spark, a Jetson): strata-inkling's CUDA build, the
    whole model in that memory.  Step 1 here; the rest as on a PC (install_inkling)."""
    if sys.platform == "darwin":                       # an Apple Silicon Mac: its Metal build
        if not checked:
            step(1, "checking your Mac")
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        ram = mac_memory_gib()
        if not checked:
            say(f"  {chip or 'unknown chip'}, {ram:.0f} GB of memory")
        if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
            fail("Xcode's command line tools are not installed (the engine is compiled here)",
                 "install them with:  xcode-select --install   then run momoe setup again")
        gpu = {"index": 0, "name": chip or "Apple GPU", "arch": "metal", "unified": True, "vram_gb": ram, "metal": True}
        return install_inkling(a, data, family, gpu, False, [gpu], port, ram)
    if not checked:
        step(1, "checking your PC")
    found = [g for g in gpus() if g.get("unified") and gpu_problem(g) is None]
    gpu = next((g for g in found if g["index"] == a.gpu), found[0]) if a.gpu is not None else found[0]
    ram = ram_gb()
    if not checked:
        say(f"  {gpu_name(gpu)}; {ram:.0f} GB of RAM shared with the GPU")
    return install_inkling(a, data, family, gpu, False, [gpu], port, ram)


def install_inkling(a, data: Path, family, gpu, hip, cards, port, ram) -> int:
    """Steps 2-7 for Inkling-2-Mini: the version (by RAM), the engine (compiled here), the pinned GGUF (or your own,
    --gguf-dir), its tokenizer, the config.  The engine places the experts itself (as many as the card holds, the rest
    in pinned RAM, read by the card)."""
    fam = INKLING_FAMILIES[family]
    if hip:
        fail(f"{fam['title']} runs on NVIDIA cards in Momoe for now (its AMD build is not tested here)",
             "use an NVIDIA card, or another model")
    step(2, "your choices")
    say(f"  {fam['title']} - {fam['by']}: {fam['about']}")
    say(f"  Its license: {fam['license']}")
    names = list(fam["models"])
    if a.model and a.model not in names:
        fail(f"{fam['title']} has no {a.model} model file", "choose: " + ", ".join(names))
    if a.model:
        model = a.model
    else:
        rec = inkling_recommend(ram)
        for i, m in enumerate(names, 1):
            say(f"  {i}) {m}: {fam['models'][m]['about']}" + ("   (recommended)" if m == rec else ""))
        model = names[int(ask("Which version?", [str(i) for i in range(1, len(names) + 1)], str(names.index(rec) + 1),
                              a.yes)) - 1]
    ok(f"size: {model}")
    tag = fam["tag"] + model
    ctx = a.context or fam["context"]
    folder = Path(a.gguf_dir).resolve() if a.gguf_dir else Path(a.models_dir) / tag
    f = folder / inkling_file(model)
    size, sha = INKLING_FILES[f.name]
    if ram < fam["models"][model]["ram_gb"]:
        warn(f"{model} is recommended from {fam['models'][model]['ram_gb']} GB of RAM and this PC has {ram:.0f}: the engine "
             "keeps the experts the card cannot hold in pinned RAM, so it may not load, or may page")
    if len(cards) > 1:
        warn(f"{fam['title']} on {len(cards)} cards: its engine splits the layers across them (--gpus, --layer-split auto); "
             "not measured in Momoe yet")
    par = getattr(a, "parallel", None)
    if par is not None and not 1 <= par <= 64:
        fail(f"--parallel {par}: {fam['title']}'s engine takes 1 to 64 slots")
    if a.vision in ("yes", "gpu", "cpu"):
        images = True
    elif a.vision in ("no", "none"):
        images = False
    else:
        say()
        say("  Images: the model can also read pictures (screenshots, photos, scanned pages). This adds a 0.64 GB download.")
        say("  With a card under 24 GB its engine reads each picture on the CPU (about 6-8 s for 640x400 on a Ryzen 9 5950X;")
        say("  a picture is made smaller to 0.8 MP first); a follow-up question about it does not read it again.")
        images = ask("Do you want images?", ["y", "n"], "n", a.yes) == "y"     # off by default, as for every Momoe model
    ok("images: " + ("on (read on the CPU)" if images else "off"))
    vis, vis_pin = folder / INKLING_VISION_FILE, INKLING_VISION_PIN
    old = folder / INKLING_VISION_V1[0]
    if images and not vis.exists() and old.exists():
        vis, vis_pin = old, INKLING_VISION_V1[1:]       # v1 from an earlier install: the same weights, nothing to download
    left = 0 if (f.exists() and (done(f) or a.gguf_dir)) else size / 1e9
    if images and not (vis.exists() and (done(vis) or vis.stat().st_size == vis_pin[0])):
        left += vis_pin[0] / 1e9
    probe = folder if folder.exists() else (folder.parent if folder.parent.exists() else Path(a.models_dir))
    if left:
        free = free_gb(probe)
        say(f"  Download: {left:.1f} GB (checked against the pinned size and SHA-256; it resumes if it stops).")
        if free < left:
            fail(f"not enough free disk space in {folder}: need ~{left:.0f} GB, {free:.0f} GB free",
                 "use --models-dir on a bigger drive, or --gguf-dir for a file you already have")
    if a.check:
        say(f"\nThis PC can run {fam['title']} {model} as said above. Run it again without --check to install.")
        return 0

    step(3, "Python packages")
    pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES, "Python packages (cmake, the server's)")

    step(4, "the Inkling engine")
    exe, lib_dirs = build_inkling_engine(gpu, a.yes)

    step(5, f"downloading {fam['title']} {model}")
    if f.exists() and done(f):
        ok(f"{f.name} already downloaded")
    elif a.gguf_dir and not f.exists():
        fail(f"{f} is missing", f"put {f.name} in {folder}, or drop --gguf-dir to download it")
    elif not a.gguf_dir:
        download(hf(INKLING_REPO) + f.name, f)
    verify_sha256(f, size, sha, own=bool(a.gguf_dir))
    ok(f"model file: {f}")
    if images:
        if not (vis.exists() and (done(vis) or vis.stat().st_size == vis_pin[0])):
            download(hf(INKLING_VISION_REPO) + vis.name, vis)
        verify_sha256(vis, *vis_pin)
        ok(f"picture reader: {vis}")

    cfg_path = name_config(config_path_for(a.config_name, tag) if a.config_name else
                           config_dir() / f"strata-{tag.lower()}.json", a)
    drafting = inkling_drafting(a, gpu, cards, cfg_path)
    if drafting:                                       # the drafter beside the model, where the engine looks for it
        dr = folder / INKLING_DRAFTER_FILE
        if not (dr.exists() and (done(dr) or dr.stat().st_size == INKLING_DRAFTER_PIN[0])):
            download(hf(INKLING_DRAFTER_REPO) + INKLING_DRAFTER_SRC, dr)
        verify_sha256(dr, *INKLING_DRAFTER_PIN)
        ok(f"drafter: {dr} (drafting on; it does not help agent work)")
    else:
        ok("drafting: off (setup --draft on: faster chat where every expert is on the card(s), not agent work)")

    step(6, "preparing the model for Momoe")
    pack = data / "packs" / tag.lower()
    inkling_tokenizer(exe, f, pack / "tokenizer", lib_dirs)

    step(7, "the config")
    args = ["--native", str(f), "--max-context", str(ctx), *(["--vision", str(vis)] if images else [])]
    cfg = {"exe": str(exe), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": f"{fam['name']}-{model.lower()}", "arch": fam["arch"], "drafting": "dspark" if drafting else "off",
           "log": str(ROOT / "logs" / (cfg_path.stem + ".log")), "lib_dirs": lib_dirs, "port": port, "setup_tag": tag,
           "gpu": [c["index"] for c in cards] if len(cards) > 1 else cards[0]["index"],
           "gpus_asked": True}
    if gpu.get("metal"):                               # a Mac: the Metal engine, no card to name
        cfg.pop("gpu", None)
        cfg["backend"] = "metal"                          # chosen at setup: not asked again at start (as the Flash-Next path)
    if par and par > 1:
        # opt-in: requests decode together in the engine's slots.  On an RTX 4070 Ti four slots gave 65.1 tok/s in all
        # against 38.0 one after another, each request taking about twice as long: one at a time is the default
        cfg["parallel"] = par
        ok(f"{par} requests at once (each slot takes VRAM from the expert cache)")
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    write_setup_config(cfg_path, cfg)
    ok(f"config: {cfg_path.name}")
    say()
    say("All set.")
    say(f"  API (OpenAI):     http://127.0.0.1:{port}/v1")
    say(f"  API (Anthropic):  http://127.0.0.1:{port}/v1/messages")
    if a.no_start:
        return 0
    return start(cfg_path, port)


# ------------------------------------------------------------------------------------------------ bring your own GGUF
# --gguf SPEC: a GGUF that is not in setup's list - one the person has (a file, or the first part of a split model:
# NAME-00001-of-0000N.gguf) or one on Hugging Face (hf:owner/repo:QUANT, or the repository's address).  Its headers are
# read first (from the file, or the first megabytes of each part over HTTP, before anything is downloaded): the
# architecture must be one Momoe's engines run, the parts must belong together, and for Strata's engine every layer's
# experts must be in formats it has GPU kernels for.  Then a family and a size are made for it from the nearest one in
# the list (BYO_BASE), and the install goes on as for a listed model: the download (each part checked against the
# SHA-256 Hugging Face publishes), the preparation, the config.  A gated repository needs a Hugging Face token: HF_TOKEN,
# the token file `hf auth login` writes, --hf-token-file, or one typed in when setup asks.  The token goes to
# huggingface.co only (never to the storage hosts its downloads are sent on to) and is never written into a config.
BYO = "byo"                                            # the family key the made family gets (one per setup run)
BYO_ARCHS = ("qwen4exp", "qwen35moe", "nemotron_h_moe", "glm5-next", "lfm2moe", "flint", "gemma4", "bailingmoe3",
             "mimo2", "minimax-m3", "gigachat4", "hy_v4_flash")   # the engines' architectures (momoe_metal.cpp) less deepseek41
BYO_BASE = {"qwen4exp": "unsloth", "qwen35moe": "qwen36",   # Strata's engine (FAMILIES)
            "nemotron_h_moe": "lightning", "glm5-next": "glm53", "lfm2moe": "lfm25", "flint": "flint", "gemma4": "gemma4",
            "bailingmoe3": "ling3", "mimo2": "mimo26", "minimax-m3": "minimax31",
            "gigachat4": "gigachat4", "hy_v4_flash": "hy4flash"}   # Momoe's ggml engine (GGML_FAMILIES)
# The expert formats Strata's engine has GPU kernels for (ggml type numbers), as src/kernels/cuda/iq_kernels.cu lists
# them (STRATA_GU_FMTS, STRATA_D_FMTS; tools/test_setup_byo.py checks the two lists still match): gate/up, down
BYO_GU_TYPES = {16, 17, 18, 21, 22, 23, 29, 42, 12, 13, 14, 6, 2, 3, 8, 11, 10, 20, 39, 30, 40, 144, 145, 147, 148, 149}
BYO_D_TYPES = {20, 23, 42, 7, 6, 2, 3, 8, 14, 12, 13, 18, 11, 21, 22, 17, 10, 30, 40, 144, 146, 147, 148, 149}
GGML_TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
                   11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
                   19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
                   35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 42: "Q2_0"}
HF_HOST = "huggingface.co"
BYO_LABEL = re.compile(r"(?<![A-Za-z0-9])(?:UD-)?(?:I?Q\d+(?:_[A-Za-z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?)(?:-[A-Za-z][A-Za-z0-9_]*)*$",
                       re.I)
HF_GGUF = re.compile(r"^hf:([\w.-]+/[\w.-]+)(?:@([\w./-]+))?(?::(.+))?$")
HF_URL = re.compile(r"^https?://huggingface\.co/([\w.-]+/[\w.-]+)(?:/(?:resolve|blob|tree)/([\w.-]+)(?:/(.*))?)?/?$")
_hf_token = None                                       # the token this run uses (hf_token), None: none
_byo_record = None                                     # --gguf: where the model came from, kept in its config ("byo")
_restore_thinking = None                               # --restore-thinking on / off (None: kept, else false)


class _DropAuthElsewhere(urllib.request.HTTPRedirectHandler):
    """A redirect to another host (Hugging Face sends a download on to its storage hosts with a signed link) goes
    without the Authorization header: the token is for huggingface.co only.  urllib would carry it along."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


_hf_opener = urllib.request.build_opener(_DropAuthElsewhere)


def hf_auth(req):
    """`req` with the Hugging Face token when it goes to huggingface.co and there is one; (request, opener)."""
    if _hf_token and isinstance(req, urllib.request.Request) and urllib.parse.urlsplit(req.full_url).hostname == HF_HOST:
        req.add_header("Authorization", f"Bearer {_hf_token}")
        return req, _hf_opener
    return req, None


def hf_token_sources(token_file: str | None = None) -> list:
    """Where a token is looked for, in order: --hf-token-file, HF_TOKEN (and the older HUGGING_FACE_HUB_TOKEN), the
    file HF_TOKEN_PATH names, and the token file of the Hugging Face tools ($HF_HOME/token, ~/.cache/huggingface/token)."""
    out = []
    if token_file:
        out.append(("file", Path(token_file).expanduser()))
    for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(v, "").strip():
            out.append(("env", v))
    if os.environ.get("HF_TOKEN_PATH"):
        out.append(("file", Path(os.environ["HF_TOKEN_PATH"]).expanduser()))
    home = Path(os.environ["HF_HOME"]).expanduser() if os.environ.get("HF_HOME") else Path.home() / ".cache" / "huggingface"
    out.append(("file", home / "token"))
    return out


def hf_token(token_file: str | None = None) -> str | None:
    """The first token found in hf_token_sources; None when there is none."""
    for kind, where in hf_token_sources(token_file):
        if kind == "env":
            return os.environ[where].strip()
        try:
            t = where.read_text(encoding="utf-8").strip()
        except OSError:
            if kind == "file" and token_file and where == Path(token_file).expanduser():
                fail(f"--hf-token-file {token_file}: it cannot be read")
            continue
        if t:
            return t
    return None


def hf_get_json(url: str):
    """A Hugging Face API answer (with the token when there is one); urllib's HTTPError on a refusal."""
    req, opener = hf_auth(urllib.request.Request(url, headers={"User-Agent": "strata-setup"}))
    with (opener.open(req, timeout=60) if opener else urllib.request.urlopen(req, timeout=60)) as r:
        return json.loads(r.read())


def hf_repo(repo: str, rev: str | None = None) -> dict:
    """The repository at a revision: {"sha": commit, "gated": False | "auto" | "manual", "files": {path: (bytes,
    sha256 or None)}}.  A repository that is not there, or private without a token that sees it, stops setup."""
    url = f"https://{HF_HOST}/api/models/{repo}" + (f"/revision/{urllib.parse.quote(rev, safe='')}" if rev else "") + \
        "?blobs=true"
    try:
        d = hf_get_json(url)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            fail(f"Hugging Face has no repository {repo}" + (f" at {rev}" if rev else "") + " that this setup can see",
                 "check the name; a private repository needs a token that has access (HF_TOKEN, or `hf auth login`)")
        fail(f"Hugging Face answered {e.code} for {repo}", "try again later")
    except (OSError, ValueError) as e:
        fail(f"could not read {repo}'s file list from Hugging Face ({e})", "check the internet connection and try again")
    files = {}
    for s in d.get("siblings") or []:
        lfs = s.get("lfs") or {}
        files[s["rfilename"]] = (int(s.get("size") or lfs.get("size") or 0), lfs.get("sha256"))
    return {"sha": d.get("sha"), "gated": d.get("gated") or False, "files": files}


def byo_sets(paths) -> dict:
    """The GGUF models among a repository's files, by the label a person types: {label: [path of part 1, ...]}.  A split
    model's parts are one entry; the image encoder (mmproj) and a separate draft model are not models.  The label is
    quantization at the end of the name and what follows it (Qwen3.8-Flash-Next-Uncensored-IQ3_XXS -> IQ3_XXS,
    ...-IQ4_XS-MTP -> IQ4_XS-MTP, gemma-4-...-UD-IQ3_XXS -> UD-IQ3_XXS), else the whole name; byo_pick takes either."""
    stems = {}
    for p in sorted(paths):
        name = p.rsplit("/", 1)[-1]
        low = name.lower()
        if not low.endswith(".gguf") or low.startswith(("mmproj", "mtp-", "dflash-")) or "draft" in low or "imatrix" in low:
            continue                                   # (draft models: bartowski's and ggml-org's mtp-<model>-Q8_0.gguf)
        m = SHARD_NAME.search(name)
        stem = p[:len(p) - len(name)] + (name[:m.start()] if m else name[:-5])
        stems.setdefault(stem, []).append(p)
    out = {}
    for stem, ps in stems.items():
        name = stem.rsplit("/", 1)[-1]
        q = BYO_LABEL.search(name)
        out.setdefault(q.group(0) if q else name, []).append((name, sorted(ps)))
    labels = {}
    for label, models in out.items():                  # two models with the same label (a draft model's mtp-...-Q8_0
        for name, ps in models:                        # beside the model's Q8_0) are called by their whole names
            labels[label if len(models) == 1 else name] = ps
    return labels


def byo_pick(sets: dict, quant: str | None, where: str) -> str:
    """The label of `quant` among `sets` (case does not matter); with none given and one model there, that one.  Else
    setup stops and lists the choices with their sizes (or asks, on a terminal)."""
    if quant:
        hit = [k for k in sets if k.upper() == quant.upper()] or \
            [k for k, ps in sets.items() if ps[0].rsplit("/", 1)[-1].upper().startswith(quant.upper() + "-0000")
             or ps[0].rsplit("/", 1)[-1].upper() == quant.upper() + ".GGUF"]
        if hit:
            return hit[0]
        fail(f"{where} has no {quant}", "it has: " + ", ".join(sets))
    if len(sets) == 1:
        return next(iter(sets))
    if not sets:
        fail(f"{where} has no GGUF model")
    fail(f"{where} has {len(sets)} models: name one", "for example --gguf " + (where if where.startswith("hf:") else where)
         + ":" + next(iter(sets)) + "   (choices: " + ", ".join(sets) + ")")


class GgufReader:
    """Reads a GGUF's header - its keys and its tensor table - from the start of a file, a piece at a time, so only
    what the header takes is read: a local file, or a file on Hugging Face through Range requests (the token goes
    with them, as with the download)."""

    def __init__(self, src, size: int | None = None):
        self.src, self.size, self.buf = src, size, b""

    def _more(self, need: int):
        want = max(need, len(self.buf) * 2, 1 << 20)
        if isinstance(self.src, Path):
            with open(self.src, "rb") as f:
                self.buf = f.read(want)
        else:
            req = urllib.request.Request(self.src, headers={"User-Agent": "strata-setup", "Range": f"bytes=0-{want - 1}"})
            req, opener = hf_auth(req)
            with (opener.open(req, timeout=60) if opener else _urlopen(req, timeout=60)) as r:
                self.buf = r.read()
        if len(self.buf) < need:
            raise ValueError("the file ends inside its header")

    def take(self, pos: int, n: int) -> bytes:
        if pos + n > len(self.buf):
            self._more(pos + n)
        return self.buf[pos:pos + n]

    def header(self) -> dict:
        """{"version", "kv": {key: value (an array's length for an array)}, "tensors": [(name, type, n elements,
        offset)], "data_start"}; ValueError for a file that is not a GGUF."""
        if self.take(0, 4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, n_t, n_kv = struct.unpack("<IQQ", self.take(4, 20))
        pos, kv = 24, {}
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def string(p):
            n = struct.unpack("<Q", self.take(p, 8))[0]
            return self.take(p + 8, n).decode("utf-8", "replace"), p + 8 + n

        def value(t, p):
            if t == 8:
                return string(p)
            if t == 9:
                at, n = struct.unpack("<IQ", self.take(p, 12))
                p += 12
                if at in fmt:                          # a numeric array: skipped whole
                    return n, p + n * struct.calcsize(fmt[at])
                for _ in range(n):                     # strings or nested arrays: walked
                    _, p = value(at, p)
                return n, p
            if t not in fmt:
                raise ValueError(f"unknown GGUF value type {t}")
            return struct.unpack(fmt[t], self.take(p, struct.calcsize(fmt[t])))[0], p + struct.calcsize(fmt[t])

        for _ in range(n_kv):
            key, pos = string(pos)
            t = struct.unpack("<I", self.take(pos, 4))[0]
            kv[key], pos = value(t, pos + 4)
        tensors = []
        for _ in range(n_t):
            name, pos = string(pos)
            nd = struct.unpack("<I", self.take(pos, 4))[0]
            dims = struct.unpack(f"<{nd}Q", self.take(pos + 4, 8 * nd))
            t, off = struct.unpack("<IQ", self.take(pos + 4 + 8 * nd, 12))
            pos += 16 + 8 * nd
            tensors.append((name, t, math.prod(dims), off))
        align = int(kv.get("general.alignment", 32))
        return {"version": version, "kv": kv, "tensors": tensors, "data_start": (pos + align - 1) // align * align}


def byo_check(heads: list, names: list, sizes: list, strata: bool) -> dict:
    """The parts' headers, checked: one architecture Momoe runs, the parts of one split model in order, and (`strata`:
    Strata's engine) every layer's experts in formats it has kernels for.  Returns {"arch", "name", "expert_bytes",
    "ple" (the part with Flash-Next's per-layer table, its index), "mtp" (the file has its own MTP layers)}."""
    kv0 = heads[0]["kv"]
    arch = kv0.get("general.architecture")
    if arch not in BYO_ARCHS:
        fail(f"{names[0]} is a {arch or 'unknown'} model: Momoe's engines run " + ", ".join(BYO_ARCHS)
             + (" (DeepSeek-V4.1-Flash: --family deepseek41)" if arch == "deepseek41" else ""))
    n = int(kv0.get("split.count", 1))
    if n != len(heads):
        fail(f"{names[0]} says the model has {n} parts; {len(heads)} were found")
    for i, h in enumerate(heads):
        if int(h["kv"].get("split.no", 0)) != i or int(h["kv"].get("split.count", 1)) != n:
            fail(f"{names[i]} is not part {i + 1} of {n} of this model (split.no {h['kv'].get('split.no')}, "
                 f"split.count {h['kv'].get('split.count')})")
    experts, bad, ple = 0, {}, None
    for i, h in enumerate(heads):
        order = sorted(h["tensors"], key=lambda t: t[3])
        end = (sizes[i] or 0) - h["data_start"]
        for k, (name, t, n_el, off) in enumerate(order):
            if name == "per_layer_token_embd.weight":
                ple = i
            if ".ffn_" not in name or "_exps." not in name:
                continue
            nxt = order[k + 1][3] if k + 1 < len(order) else end
            experts += max(nxt - off, 0)
            role = name.split(".ffn_", 1)[1].split("_exps", 1)[0]
            ok = t in (BYO_D_TYPES if role == "down" else BYO_GU_TYPES)
            if strata and not ok:
                bad.setdefault((role, GGML_TYPE_NAMES.get(t, str(t))), []).append(name.split(".")[1])
    if bad:
        lines = [f"{role} {tname} (layers {', '.join(sorted(set(l), key=int)[:6])}{' ...' if len(set(l)) > 6 else ''})"
                 for (role, tname), l in bad.items()]
        fail(f"{names[0]}: Strata's engine has no GPU kernels for these experts: " + "; ".join(lines),
             "another quantization of the same model may run (most IQ2-IQ4 and Q2_K-Q8_0 files do)")
    return {"arch": arch, "name": kv0.get("general.name") or names[0], "expert_bytes": experts, "ple": ple,
            "mtp": int(kv0.get(f"{arch}.nextn_predict_layers", 0) or 0) > 0}


# --mmproj FILE / --draft FILE: the person's own files, by name, used where they are (never copied or downloaded)
OWN_FILES: dict = {}


def own_input(spec: str, flag: str) -> Path:
    """A file given with --mmproj or --draft: an existing .gguf (a split one by its first part)."""
    p = Path(spec).expanduser().resolve()
    if not p.is_file():
        fail(f"{flag} {spec}: no such file", "give the GGUF file's path (or, for --draft, on or off)")
    if p.suffix.lower() != ".gguf":
        fail(f"{flag} {spec}: not a .gguf file")
    return p


def own_file(folder: Path, name: str) -> Path:
    """A file setup looks for beside the model: the one given with --mmproj / --draft FILE when it is that one."""
    return OWN_FILES.get(name) or Path(folder) / name


def byo_draft_files(paths) -> list:
    """A repository's (or folder's) MTP draft heads, as llama.cpp's qwen4exp converter writes them with --mtp: GGUFs
    named ...MTP-draft... or mtp-<model>-<quant>.gguf (bartowski's and ggml-org's).  With several (one per
    quantization), Q8_0 first: the format the head was checked in (tools/mtp_from_gguf.py)."""
    def name(p):
        return p.rsplit("/", 1)[-1].lower()
    heads = [p for p in paths if name(p).endswith(".gguf") and (name(p).startswith("mtp-")
                                                                or "mtp" in name(p) and "draft" in name(p))]
    return sorted(heads, key=lambda p: ("q8_0" not in name(p), p))


def byo_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")[:60] or "model"


def byo_strata_path(arch: str, hip: bool) -> bool:
    """Whether this machine runs `arch` on Strata's engine (a PC with its own NVIDIA or AMD card) rather than on Momoe's
    ggml engine (a Mac, a GPU that shares the memory, and the ggml architectures everywhere)."""
    if arch not in ("qwen4exp", "qwen35moe") or sys.platform == "darwin":
        return False
    return hip or not any(g.get("unified") and gpu_problem(g) is None for g in gpus())


def byo_token_for(repo: str, info: dict, a) -> None:
    """A gated repository: the token for it (hf_token), or one typed in, or setup stops and says how to get one."""
    global _hf_token
    _hf_token = hf_token(getattr(a, "hf_token_file", None))
    if not info["gated"] or _hf_token:
        return
    page = f"https://{HF_HOST}/{repo}"
    say(f"  {repo} is gated: its files download only for an account that accepted its terms, with that account's token.")
    if a.yes or not sys.stdin.isatty():
        fail(f"{repo} needs a Hugging Face token, and none was found",
             f"accept the terms at {page} (logged in), make a read token at https://{HF_HOST}/settings/tokens, then "
             "set HF_TOKEN, run `hf auth login`, or name a file with --hf-token-file; and run setup again")
    say(f"  Accept its terms at {page} (logged in), then make a read token at https://{HF_HOST}/settings/tokens.")
    import getpass
    t = getpass.getpass("  Paste the token (it is not shown): ").strip()
    if not t:
        fail("no token was given")
    _hf_token = t
    dest = hf_token_sources()[-1][1]
    if ask(f"  Keep it in {dest} (where the Hugging Face tools look for it too)?", ["y", "n"], "n", a.yes) == "y":
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(t + "\n", encoding="utf-8")
        try:
            dest.chmod(0o600)
        except OSError:
            pass


def byo_resolve(a) -> dict:
    """--gguf: {"where", "label", "parts": [(url or None, name, bytes, sha256 or None, local Path or None)], "mmproj":
    (url, name, bytes, sha) or None, "draft": an MTP draft head beside the model, as a part, or None, "repo", "commit",
    "heads"} - the files, their headers read and checked."""
    spec = a.gguf.strip()
    mm_opt, dr_file, dr_opt = getattr(a, "mmproj", None), getattr(a, "draft_file", None), getattr(a, "draft", None)
    m = HF_GGUF.match(spec)
    u = HF_URL.match(spec)
    if m or u:
        repo, rev, rest = (m.group(1), m.group(2), m.group(3)) if m else (u.group(1), u.group(2), u.group(3))
        info = hf_repo(repo, rev)
        byo_token_for(repo, info, a)
        sets = byo_sets(info["files"])
        if u and rest and rest.lower().endswith(".gguf"):           # a file's own address: its model
            label = next((k for k, ps in sets.items() if rest in ps), None) or byo_pick(sets, None, f"hf:{repo}")
        else:
            label = byo_pick(sets, rest if m else None, f"hf:{repo}")
        base = f"https://{HF_HOST}/{repo}/resolve/{info['sha']}/"
        parts = [(base + p, p.rsplit("/", 1)[-1], *info["files"][p], None) for p in sets[label]]
        mm = sorted(p for p in info["files"] if p.rsplit("/", 1)[-1].lower().startswith("mmproj")
                    and p.lower().endswith(".gguf")) if mm_opt is None else []
        mmproj = (base + mm[0], mm[0].rsplit("/", 1)[-1], *info["files"][mm[0]]) if mm else None
        dr = byo_draft_files(info["files"]) if dr_file is None and dr_opt != "off" else []
        draft = (base + dr[0], dr[0].rsplit("/", 1)[-1], *info["files"][dr[0]], None) if dr else None
        where, commit = f"hf:{repo}", info["sha"]
        try:
            heads = [GgufReader(url, size).header() for url, _n, size, _s, _l in parts]
        except urllib.error.HTTPError as e:
            if e.code == 401:
                fail(f"Hugging Face did not accept the token for {parts[0][1]} (401): it is wrong or no longer valid"
                     if _hf_token else f"{parts[0][1]} needs a Hugging Face token (401)",
                     f"make a read token at https://{HF_HOST}/settings/tokens and set HF_TOKEN (or `hf auth login`, or "
                     "--hf-token-file), then run setup again")
            if e.code == 403:
                fail(f"Hugging Face refused {parts[0][1]} (403): the token's account has no access to {repo}",
                     f"accept its terms at https://{HF_HOST}/{repo} with that account (some authors approve each "
                     "request by hand), then run setup again")
            fail(f"could not read {parts[0][1]}'s header ({e.code})", "try again later")
        except (OSError, ValueError) as e:
            fail(f"could not read {parts[0][1]}'s header ({e})", "check the internet connection and try again")
    else:
        p = Path(spec).expanduser().resolve()
        if p.is_dir():
            sets = byo_sets([str(x) for x in p.glob("*.gguf")])
            label = byo_pick(sets, None, str(p))
            p = Path(sets[label][0])
        if not p.is_file():
            fail(f"--gguf {spec}: no such file", "give a .gguf file (the first part of a split model), or hf:owner/repo:QUANT")
        sm = SHARD_NAME.search(p.name)
        if sm and sm.group(1) != "00001":
            fail(f"{p.name} is part {int(sm.group(1))} of a split model", "give its first part (-00001-of-...)")
        n = int(sm.group(2)) if sm else 1
        files = [p.with_name("%s-%05d-of-%05d.gguf" % (p.name[:sm.start()], i, n)) for i in range(1, n + 1)] if sm else [p]
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            fail(f"{p.name} is part 1 of {n}; missing beside it: " + ", ".join(missing))
        parts = [(None, f.name, f.stat().st_size, None, f) for f in files]
        label = (GGUF_QUANT.search(files[0].name).group(1) if GGUF_QUANT.search(files[0].name)
                 else (files[0].name[:sm.start()] if sm else files[0].stem))
        mm = sorted(p.parent.glob("mmproj*.gguf")) if mm_opt is None else []
        mmproj = (None, mm[0].name, mm[0].stat().st_size, None) if mm else None
        dr = byo_draft_files([str(x) for x in p.parent.glob("*.gguf")]) if dr_file is None and dr_opt != "off" else []
        draft = (None, Path(dr[0]).name, Path(dr[0]).stat().st_size, None, Path(dr[0])) if dr else None
        where, repo, commit = str(p), None, None
        try:
            heads = [GgufReader(f).header() for f in files]
        except (OSError, ValueError) as e:
            fail(f"{p.name}: {e}")
    if mm_opt not in (None, "none"):                   # --mmproj FILE: that one, where it is
        f = Path(mm_opt)
        mmproj = (None, f.name, f.stat().st_size, None)
        OWN_FILES[f.name] = f
    if dr_file:                                        # --draft FILE: that one, where it is
        f = Path(dr_file)
        draft = (None, f.name, f.stat().st_size, None, f)
        OWN_FILES[f.name] = f
    return {"where": where, "label": label, "parts": parts, "mmproj": mmproj, "draft": draft, "repo": repo,
            "commit": commit, "heads": heads}


def byo_prepare(a, hip: bool = False) -> None:
    """--gguf: the model's files resolved and checked, a family and a size made for it, and a.family / a.model (and
    a.gguf_dir for files the person has) set, so the install goes on as for a listed model."""
    if a.family or a.model:
        fail("--gguf names the model itself: leave out --family and --model")
    r = byo_resolve(a)
    check_companions(a, r["heads"][0]["kv"])
    names, sizes = [p[1] for p in r["parts"]], [p[2] for p in r["parts"]]
    arch = r["heads"][0]["kv"].get("general.architecture")
    strata = byo_strata_path(arch, hip)
    c = byo_check(r["heads"], names, sizes, strata)
    title = r["repo"].split("/")[-1] if r["repo"] else str(c["name"])
    slug = byo_slug(title)
    total = sum(sizes)
    say(f"  {title} {r['label']}: {c['arch']}, {len(names)} file{'s' if len(names) > 1 else ''}, {total / 1e9:.1f} GB "
        f"({c['expert_bytes'] / 1e9:.1f} GB of experts), from {r['where']}" + (f" at {r['commit'][:12]}" if r["commit"] else ""))
    local = r["parts"][0][4] is not None
    hf_base = r["parts"][0][0][:len(r["parts"][0][0]) - len(names[0])] if not local else ""
    if strata:
        base = FAMILIES[BYO_BASE[arch]]
        fam = {k: v for k, v in base.items() if k not in ("sha256", "license", "experimental", "two_gpus_opt_in")}
        fam.update(title=title, by=r["where"], about="your own GGUF (--gguf)", hf=hf_base, tag=f"byo-{slug}-",
                   name=slug, sha256={n: (s, p[3]) for n, s, p in zip(names, sizes, r["parts"])},
                   license=f"see https://{HF_HOST}/{r['repo']}" if r["repo"] else "see the model's own page")
        if arch == "qwen35moe":
            fam["own_mtp"] = c["mtp"]
            if r.get("draft") and getattr(a, "draft_file", None):
                fail(f"--draft {r['draft'][1]}: {title} drafts with the MTP layer inside its own file on Strata's engine",
                     "leave out --draft FILE")
        elif c["mtp"]:                                 # Flash-Next with the head inside (llama.cpp PR #30592's -MTP files)
            fail(f"{names[0]} has the MTP draft head inside the model (a trailing layer), which Strata's engine does not "
                 "read", "take the same quantization without -MTP" + (" - setup makes the draft layer from the "
                 "repository's " + r["draft"][1] + " instead" if r.get("draft") else ""))
        elif r.get("draft"):                           # the repository's own draft head (a fine-tune's): byo_draft_layer
            fam["mtp_gguf"] = r["draft"]
            if r["draft"][3]:
                fam["sha256"][r["draft"][1]] = (r["draft"][2], r["draft"][3])
            say(f"  MTP draft head: {r['draft'][1]} ({r['draft'][2] / 1e9:.1f} GB), the repository's own")
        # no drafting: --draft off, or a Qwen3.6-family file without its MTP layer (Flash-Next's draft layer, which
        # setup would fetch otherwise, is another model's; the engine runs without one)
        if getattr(a, "draft", None) == "off" or arch == "qwen35moe" and not c["mtp"]:
            fam.update(no_draft=True, own_mtp=False)
            say("  drafting: off (" + ("--draft off" if getattr(a, "draft", None) == "off" else
                                     "the file has no MTP layer, and Flash-Next's is another model's") + ")")
        if r["mmproj"]:
            url, mname, msize, msha = r["mmproj"]
            fam.update(mmproj=mname, mmproj_hf=(url[:len(url) - len(mname)] if url else ""), vision=True)
            fam["sha256"][mname] = (msize, msha)
        elif base.get("mmproj") and getattr(a, "mmproj", None) != "none":   # none in the repository: the base model's, as pinned (a fine-tune
            fam["sha256"][base["mmproj"]] = (base.get("sha256") or {}).get(base["mmproj"]) or (None, None)   # keeps its
        else:                                                                                       # picture reader)
            fam.update(mmproj=None, vision=False)
        m = SHARD_NAME.search(names[0])
        key = f"{title} {r['label']}"                   # (a MODELS key no listed size has; setup's lines name it)
        MODELS[key] = {"size": r["label"], "about": "your own GGUF", "download_gb": round(total / 1e9, 1),
                       "arena_gb": round(c["expert_bytes"] / 1e9, 1), "families": [BYO], "more": True,
                       "file": (names[0][:m.start()].replace("{", "{{").replace("}", "}}") + "-{i:05d}-of-%05d.gguf" % len(names))
                       if m else names[0].replace("{", "{{").replace("}", "}}"), "shards": len(names),
                       "vision": bool(r["mmproj"])}
        if arch == "qwen4exp":                         # Flash-Next: read in place within a RAM budget, as Unsloth's sizes
            MODELS[key].update(ram_gb=48, budget=True)
        else:                                          # the 35B-A3B family: every expert in RAM beside the card's
            MODELS[key].update(ram_gb=math.ceil(c["expert_bytes"] / 1e9) + LOW_RAM_HEADROOM_GB,
                               engine=list(QWEN36_ENGINE) if "QWEN36_ENGINE" in globals() else [0, 1, 44, 1])
        FAMILIES[BYO] = fam
        a.family, a.model = BYO, key
    else:
        if arch in ("qwen4exp", "qwen35moe"):
            fail(f"{title}: your own {arch} GGUF runs on Strata's engine, on a PC with its own NVIDIA or AMD card; "
                 "Momoe's ggml engine (a Mac, the DGX Spark) takes it from the list only for now")
        base = GGML_FAMILIES[BYO_BASE[arch]]
        fam = {k: v for k, v in base.items() if k not in ("sha256", "parts", "models", "default", "license", "mmproj")}
        q = r["label"]
        fam.update(title=title, by=r["where"], about="your own GGUF (--gguf)", hf=hf_base, tag=f"byo-{slug}-",
                   name=slug, default=q,
                   parts={q: [(p[0][len(hf_base):] if p[0] else p[1], p[2], p[3]) for p in r["parts"]]},
                   models={q: {"about": "your own GGUF", "ram_gb": math.ceil(total / 1e9) + 4}},
                   license=f"see https://{HF_HOST}/{r['repo']}" if r["repo"] else "see the model's own page")
        if r["mmproj"]:
            url, mname, msize, msha = r["mmproj"]
            fam["mmproj"] = [(url[len(hf_base):] if url else mname), msize, msha]
        if getattr(a, "draft_file", None):              # --draft FILE: in place of the family's own drafter file
            if not base.get("drafter"):
                fail(f"--draft {a.draft_file.name}: {title} has no separate drafter file on Momoe's ggml engine"
                     + (" (it drafts with the MTP layer inside its own file)" if base.get("draft_args") else ""),
                     "leave out --draft FILE")
            _, sub, flag, _gib = base["drafter"]
            fam["drafter"] = (a.draft_file.name, sub, flag, round(a.draft_file.stat().st_size / 2**30, 2))
        GGML_FAMILIES[BYO] = fam
        a.family, a.model = BYO, q
    if local:
        a.gguf_dir = str(r["parts"][0][4].parent)
    global _byo_record
    _byo_record = {"source": r["where"], "label": r["label"], "arch": arch, "base": BYO_BASE[arch],
                   **({"repo": r["repo"], "commit": r["commit"]} if r["repo"] else {}),
                   **({"mtp_gguf": r["draft"][1]} if strata and r.get("draft") else {})}


def byo_draft_layer(fam: dict, a, shards: list, pack: Path, mtp: Path, env: dict) -> Path | None:
    """--gguf, Flash-Next, with an MTP draft head beside the model (fam["mtp_gguf"]: a `...-MTP-draft.gguf` written by
    llama.cpp's qwen4exp converter, PR #27836): the head read back into the checkpoint's tensors (tools/mtp_from_gguf.py)
    and made into the draft layer as the original checkpoint's is, in <pack>/mtp-own/rt.  None: the original's draft
    layer is used instead - the head is the original's (the same tensors within the file's rounding, so the original's
    own BF16 tensors are the better source), or the file is not a head this setup reads."""
    url, name, size, sha, local = fam["mtp_gguf"]
    own = pack / "mtp-own"
    rt, cmp = own / "rt", own / "mtp-compare.json"
    if (rt / "experts.bin").exists() and done(rt / "experts.bin"):
        return rt
    if cmp.exists() and json.loads(cmp.read_text(encoding="utf-8")).get("same"):
        return None                                    # decided on an earlier run
    src = local or shards[0].parent / name
    if local is None:
        download(url, src, "the MTP draft head", pin=(size, sha) if size and sha else None)
    say(f"  {name}: the repository's own MTP draft head, made into Strata's draft layer"
        + (" (compared with the original checkpoint's)" if (mtp / "mtp-manifest.json").exists() else ""))
    ref = mtp if (mtp / "mtp-manifest.json").exists() and not mtp_corrupt(mtp, env) else None
    r = run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(src), "--out", str(own)]
            + (["--ref", str(ref)] if ref else []), env=env, check=False, quiet=True)
    rc = 0 if r is None else r.returncode              # (a test double answers None)
    if rc != 0:
        if r is not None and r.stdout:
            say(r.stdout[-2000:])
        warn(f"{name} is not an MTP head this setup reads (exit {rc}): the original checkpoint's draft layer is used")
        shutil.rmtree(own / "tensors", ignore_errors=True)
        return None
    if cmp.exists() and json.loads(cmp.read_text(encoding="utf-8")).get("same"):
        say("  It is the original model's head (the same tensors within its rounding): the original's draft layer, made "
            "from its BF16 tensors, is used")
        shutil.rmtree(own / "tensors", ignore_errors=True)
        return None
    run([sys.executable, str(ROOT / "tools" / "mtp_pack.py"), "--src", str(own), "--experts", "q2_0",
         "--out", str(own / "mtp-q2_0.gguf")], env=env)
    run([sys.executable, str(ROOT / "tools" / "mtp_rt.py"), "--gguf", str(own / "mtp-q2_0.gguf"), "--out", str(rt)],
        env=env)
    mark(rt / "experts.bin")
    shutil.rmtree(own / "tensors", ignore_errors=True)  # 5 GB the draft layer no longer needs (the GGUF stays)
    return rt


def build_release() -> int:
    """--build-release (release/build-in-oven.sh, in the manylinux oven): every engine a Linux PC can need, compiled as
    setup compiles them on a PC but for every card in MOMOE_RELEASE_ARCHS and any AVX2 CPU (STRATA_RELEASE_BUILD=1).
    Their BUILD.json files are marked "release": where the tar.gz is unpacked, setup finds them built for this source
    and looks for their CUDA runtime there (release_cuda_dirs)."""
    if not RELEASE_BUILD or sys.platform not in ("linux", "darwin", "win32"):
        fail("--build-release is for release/build-in-oven.sh, release/build-macos.sh and release/build-windows.bat "
             "(STRATA_RELEASE_BUILD=1)")
    if sys.platform == "darwin":                       # an Apple Silicon Mac: momoe-metal and its Metal image encoder
        step(1, "the ggml engine (momoe-metal)")
        need_source(ROOT / "src" / "metal" / "build.sh")
        run(["sh", str(ROOT / "src" / "metal" / "build.sh")], env=dict(os.environ, MOMOE_PORTABLE="1"))
        stamp_ggml_build(ROOT / "build-metal")
        step(2, "its image encoder (Metal)")
        build_momoe_vision(None)
        stamp = ROOT / "build-metal" / "BUILD.json"
        stamp.write_text(json.dumps({**json.loads(stamp.read_text(encoding="utf-8")), "release": True}, indent=1),
                         encoding="utf-8")
        ok("the release's engines are built")
        return 0
    archs = release_arch_numbers(os.environ["MOMOE_RELEASE_ARCHS"])     # (the CMake list itself: release_cuda_archs)
    nvcc, cuda_v = find_nvcc()
    toolkit = 12 if cuda_v and cuda_v[0] == 12 else 13  # the oven's toolkit: the CUDA 12 build's engine is engine-cuda12/
    gpu = {"index": 0, "name": "release", "arch": str(archs[-1]), "archs": archs, "vram_gb": 0.0, "toolkit": toolkit}
    # arm64: a GPU that shares the memory (the DGX Spark) runs every family on momoe-cuda, whose image encoder is then the
    # CUDA one; Strata's engine is for an arm64 machine whose GPU has its own memory (GH200, a PCIe card)
    arm = is_arm64()
    llama = get_llama_cpp()
    step(1, "the engine (momoe) and its image encoder")
    build_engine(gpu, "gpu", True, llama, toolkit=toolkit)
    step(2, "DeepSeek's engine (strata-dsv41)")
    build_dsv41_engine(gpu, True, llama, toolkit=toolkit)
    step(3, "the ggml engine (momoe-cuda)")
    cuda_archs = release_cuda_archs(archs)
    if WIN:                                            # Momoe: Visual Studio's build (build_momoe_cuda_windows)
        build_momoe_cuda_windows(nvcc, cuda_archs)
    else:
        need_source(ROOT / "src" / "metal" / "build_cuda.sh")
        run(["sh", str(ROOT / "src" / "metal" / "build_cuda.sh")],
            env=dict(os.environ, NVCC=nvcc, CUDA_ARCHS=cuda_archs, MOMOE_PORTABLE="1",
                     PATH=str(Path(nvcc).parent) + os.pathsep + os.environ.get("PATH", "")))
    stamp_ggml_build(ROOT / "build-cuda", cuda_archs)
    step(4, "the ggml engine's image encoder" + (" (CUDA)" if arm else " (CPU)"))
    build_momoe_vision((nvcc, cuda_archs) if arm else None)
    if not arm:                                        # Momoe: Qwen4's engine (a PC's separate NVIDIA card)
        step(5, "Qwen4's engine (engine-q4)")
        build_q4_engine(archs, True, toolkit=toolkit)
    for stamp in (engine_dir(toolkit) / "BUILD.json", ROOT / "engine-dsv41" / "BUILD.json", ROOT / "build-cuda" / "BUILD.json",
                  engine_dir(13) / Q4_STAMP):
        if not stamp.exists():
            continue
        meta = json.loads(stamp.read_text(encoding="utf-8"))
        stamp.write_text(json.dumps({**meta, "release": True, "cuda_dirs": []}, indent=1), encoding="utf-8")
    ok("the release's engines are built")
    return 0



# ------------------------------------------------------------------------------------------------ for a program (Studio)
# momoe models / inspect / options --json: what setup would offer, read from setup's own tables and rules (the files
# by the URLs setup downloads them from, the sizes by its own recommendation for this machine), so a program lists and
# downloads exactly what setup would use.  One JSON document; "schema" changes only when a field changes its meaning.
HF_FILE_URL = re.compile(r"^https?://[^/]+/(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[^/]+)/(?P<path>.+)$")


def url_file(url: str, role: str, name: str, size, sha, **more) -> dict:
    """A file as Studio downloads it: repository, revision and path (from setup's own URL), bytes, SHA-256."""
    m = HF_FILE_URL.match(url or "")
    out = {"role": role, "name": name, "bytes": size, "sha256": sha,
           **({"repo": m["repo"], "revision": m["rev"], "path": m["path"]} if m else {"url": url})}
    out.update(more)
    return out


def machine() -> dict:
    """This machine as setup sees it: the OS, the backend its engines use, RAM, CPU and GPUs (nvidia-smi's numbers)."""
    found = gpus() if not sys.platform == "darwin" else []
    amd = [] if found or sys.platform == "darwin" else (amd_gpus_win() if WIN else amd_gpus())
    cpu, avx2, avx512 = cpu_info()
    backend = "metal" if sys.platform == "darwin" else "cuda" if found else "hip" if amd else "cpu"
    unified = sys.platform == "darwin" or any(g.get("unified") for g in found)
    return {"os": "windows" if WIN else "macos" if sys.platform == "darwin" else "linux", "backend": backend,
            "unified_memory": unified, "ram_gb": round(ram_gb(), 1),
            "cpu": cpu + (" (AVX-512)" if avx512 else " (AVX2)" if avx2 else ""),
            "gpus": [{"index": g["index"], "name": g["name"], "vram_gb": round(g["vram_gb"], 1),
                      "compute": f"{g['arch'][:-1]}.{g['arch'][-1]}" if g.get("arch") else None,
                      "unified": bool(g.get("unified"))} for g in found]
                    + [{"index": g.get("index", i), "name": g.get("name"), "vram_gb": g.get("vram_gb"), "vendor": "amd"}
                       for i, g in enumerate(amd)]}


def engine_here(family: str, pc: dict, images: bool = False) -> tuple:
    """(engine, why not): the engine setup would run this family with here (as main() routes it), or None and why.
    images: pictures asked for (--vision, --mmproj FILE): Qwen4 on a PC then runs momoe-cuda, the engine with the image
    encoder, instead of its own text-only engine (momoe_setup)."""
    mac, uni, be = pc["os"] == "macos", pc["unified_memory"] and pc["os"] != "macos", pc["backend"]
    if family in INKLING_FAMILIES:
        return ("strata-inkling", None) if be in ("cuda", "hip", "metal") else (None, "needs a GPU")
    if mac:
        return "momoe-metal", None
    if be == "cpu":
        return None, "needs an NVIDIA or AMD graphics card (or an Apple Silicon Mac)"
    if uni:
        return "momoe-cuda", None
    if family in MULTI_FILE_FAMILIES:
        return "strata-dsv41", None
    if family == "qwen4":
        return ("momoe-cuda" if images else "strata-q4", None) if be == "cuda" else (None, "Qwen4's engine is built for NVIDIA cards")
    if family in GGML_FAMILIES:
        return ("momoe-cuda", None) if be == "cuda" else (None, "Momoe's ggml engine is built for NVIDIA cards and Macs")
    fam = FAMILIES.get(family, {})
    if fam.get("nvidia_only") and be != "cuda":
        return None, "Strata's engine runs this family on NVIDIA cards only"
    return "strata", None


QWEN4_ENGINE_NOTE = ("text only, Qwen4's own engine (strata-q4): chat 93.5 tok/s on an RTX 4070 Ti; with pictures "
                     "(--vision, --mmproj) momoe-cuda, the engine with the image encoder: 52.6 there")


def family_drafting(family: str, fam: dict, pc: dict) -> dict:
    mac, uni = pc["os"] == "macos", pc["unified_memory"] and pc["os"] != "macos"
    engine = engine_here(family, pc)[0]
    own = fam.get("own_mtp") or family in ("qwen36", "ornith", "qwen36-bartowski", "kat-coder")
    if family in FAMILIES and (engine == "strata" or mac) and not own:
        # Flash-Next on Strata's engine (a PC) or a Mac: Strata's draft layer, not the family's DFlash 2 drafter file
        return {"kind": "mtp", "file": None, "from_checkpoint": True, "default_here": "on",
                "why": "Strata's draft layer, made from the original checkpoint's MTP tensors (~5 GB, setup fetches)"
                       + ("; on a Mac only where every expert fits beside it" if mac else "")}
    if engine == "strata-q4":                          # Qwen4 on a PC: its engine drafts with the file's own blk.40
        return {"kind": "mtp", "file": None, "in_model_file": True, "default_here": "on",
                "why": "the model file's own MTP layer, packed for Qwen4's engine"}
    if fam.get("drafter"):
        name, _sub, flag, _gib = fam["drafter"]
        kind = {"--dflash": "dflash2", "--mtp-gguf": "mtp", "--dspark": "dspark"}.get(flag, flag)
        here = not fam.get("drafter_unified_only") or uni or (mac and fam.get("drafter_mac"))
        on = here and uni and not fam.get("draft_opt_in")
        return {"kind": kind, "file": name, "copy": "--lookup" in fam.get("draft_args", []),
                "default_here": "on" if on else "off",
                "why": "measured faster where the GPU shares the memory" if on else
                       "opt-in (--draft on)" if here else "measured only where the GPU shares the memory"}
    if own:
        return {"kind": "mtp", "file": None, "in_model_file": True, "default_here": "on", "why": "the file's own MTP layer"}
    if fam.get("draft_args") or "--mtp" in list(fam.get("engine_args", [])):
        card = fam.get("card_no_draft") and not mac and not uni
        on = not fam.get("draft_opt_in") and not card
        return {"kind": "mtp", "file": None, "in_model_file": True, "default_here": "on" if on else "off",
                "why": "the file's own MTP block" + (": measured not to pay on a separate card" if card else
                                                     "" if on else ": opt-in (--draft on)")
                       + ("; left out where the pool holds too few experts" if mac and on else "")}
    return {"kind": None, "default_here": "off", "why": "no drafter for this family"}


def family_entry(family: str, pc: dict) -> dict:
    """One family for `momoe models --json`: its sizes, their files (model, image encoder, drafter, table), RAM, and
    what setup would pick on this machine."""
    fam = GGML_FAMILIES.get(family) or FAMILIES.get(family) or INKLING_FAMILIES.get(family) or {}
    engine, why = engine_here(family, pc)
    ram = pc["ram_gb"]
    vram = max([g.get("vram_gb") or 0 for g in pc["gpus"]] or [0])
    shared = pc["unified_memory"]
    try:
        if family in INKLING_FAMILIES:
            rec = inkling_recommend(ram)
        else:
            rec = momoe_size(family, None, ram)
            if family in SIZE_RULES:
                rec = globals()[SIZE_RULES[family]](ram, shared, 0.0 if shared else vram)
    except SystemExit:
        rec = None
    mm = momoe_mmproj(family, fam) if family not in INKLING_FAMILIES else None
    drafter = fam.get("drafter")
    sizes = []
    names = list(INKLING_FAMILIES[family]["models"]) if family in INKLING_FAMILIES else list(momoe_sizes(family))
    for q in names:
        if family in INKLING_FAMILIES:
            d = INKLING_FAMILIES[family]["models"][q]
            n = inkling_file(q)
            files = [url_file(hf(INKLING_REPO) + n, "model", n, *INKLING_FILES.get(n, (None, None)))]
            need = d["ram_gb"]
        else:
            need = momoe_sizes(family)[q][1]
            if family in FAMILIES and MODELS.get(q, {}).get("repo"):
                files = [{"role": r if r in ("model", "mmproj") else r, "name": Path(pth).name, "repo": repo,
                          "revision": rev, "path": pth, "bytes": size, "sha256": sha}
                         for r, repo, rev, pth, size, sha in ready_files(q)]
            else:
                files = [url_file(u, "model", nm, sz, sh) for u, nm, sz, sh in momoe_files(family, q)]
        if mm:
            files.append(url_file(mm[0], "mmproj", mm[1], mm[2], mm[3]))
        if drafter and (drafter[0] in EXTRA_FILES or drafter[0] in DSV41_ALL_FILES):   # (DeepSeek's DSpark drafter: its
            url, size, sha = ((hf(EXTRA_FILES[drafter[0]][0]) + drafter[0], *EXTRA_FILES[drafter[0]][1:])   # own pin)
                              if drafter[0] in EXTRA_FILES else
                              (dsv41_hf(drafter[0]) + drafter[0], *DSV41_ALL_FILES[drafter[0]][:2]))
            dr = family_drafting(family, fam, pc)
            files.append(url_file(url, "draft", Path(drafter[0]).name, size, sha, kind=dr["kind"],
                                  used_here=dr.get("file") == drafter[0] and dr["default_here"] == "on",
                                  used_with=None if dr.get("file") == drafter[0] else "a GPU sharing the memory (the DGX Spark)"))
        for name, sub, flag in fam.get("extra", ()):     # (DeepSeek's Engram table)
            if name in DSV41_ALL_FILES:
                files.append(url_file(dsv41_hf(name) + name, "table", name, *DSV41_ALL_FILES[name][:2], flag=flag))
        model_bytes = sum(f["bytes"] or 0 for f in files if f["role"] == "model")
        fits = "yes" if ram >= need else "tight" if ram >= 0.75 * need else "no"
        sizes.append({"id": size_of(q) if family in FAMILIES else q, "key": q,
                      "about": (MODELS.get(q, {}).get("about") if family in FAMILIES else
                                (fam.get("models", {}).get(q) or {}).get("about")),
                      "download_gb": round(model_bytes / 1e9, 1) if model_bytes else MODELS.get(q, {}).get("download_gb"),
                      "ram_gb": need, "fits": fits,
                      "fits_why": None if fits == "yes" else
                                  f"wants about {need} GB of memory, this machine has {ram:.0f} GB: the experts that do "
                                  "not fit are read from the SSD (slower)",
                      "recommended": q == rec, "experimental": bool(MODELS.get(q, {}).get("experimental")),
                      "in_menu": not MODELS.get(q, {}).get("more"),
                      "files": files})
        for f in files:
            if f["role"] == "model" and f.get("sha256") is None:
                f["checked_by"] = "its own tensor directory (setup pins no size or SHA-256 for it)"
            if f["name"] in PREVIOUS_FILES:                # (a file of an earlier pin already on a disk: see PREVIOUS_FILES)
                f["previous"] = [{"bytes": n, "sha256": h, "about": why,
                                  "kept": f["name"] not in REPLACE_PREVIOUS, "kept_in_your_folder": True}
                                 for n, h, why in PREVIOUS_FILES[f["name"]]]
    with_images = engine_here(family, pc, images=True)[0]
    return {"id": family, "title": fam.get("title"), "by": fam.get("by"), "about": fam.get("about"),
            **({"engine_with_images": with_images, "engine_note": QWEN4_ENGINE_NOTE}
               if with_images and with_images != engine else {}),
            "license": fam.get("license"), "arch": fam.get("arch") or ("qwen35moe" if family in QWEN35_VISION or
                                                                        fam.get("own_mtp") else "qwen4exp"),
            "engine": engine, "runs_here": engine is not None, "why_not": why,
            "images": bool(mm) or bool(fam.get("vision")), "drafting": family_drafting(family, fam, pc),
            "sizes": sizes}


class Refused(Exception):
    """fail() inside soft(): setup's own reason, returned instead of stopping."""
    def __init__(self, msg, hint=None):
        super().__init__(msg)
        self.msg, self.hint = msg, hint


def soft(fn, *args, **kw):
    """fn with setup's fail() raising Refused (inspect reports why a file does not run, setup's own words)."""
    global fail
    real = fail
    def refuse(msg, hint=None):
        raise Refused(msg, hint)
    fail = refuse
    try:
        return fn(*args, **kw)
    finally:
        fail = real


def listed_match(names: list, sizes: list):
    """(family, size key) of the listed model these files are (every part's name and size as setup pins them), or None."""
    want = list(zip(names, sizes))
    for family in dict.fromkeys([*FAMILIES, *GGML_FAMILIES]):
        if family == BYO:
            continue
        for q in momoe_sizes(family):
            try:
                files = momoe_files(family, q)
            except (KeyError, SystemExit):
                continue
            got = [(nm, sz) for _u, nm, sz, _sh in files]
            # (a size of an earlier pin's file that is kept, PREVIOUS_FILES: Studio's Qwen4 of 2026-12-04, 0.1.9)
            if len(got) == len(want) and all(n == gn and (gs is None or gs == s or (n not in REPLACE_PREVIOUS and s in
                                             [p[0] for p in PREVIOUS_FILES.get(n, ())]))
                                             for (n, s), (gn, gs) in zip(want, got)):
                return family, q
    for family in DSV41_FAMILIES:                      # (DeepSeek's sets in either layout: 1017's four-shard files too)
        for q, md in MULTI_FILE_FAMILIES[family]["models"].items():
            for layout in (md.get("shards") or [], md.get("shards6") or []):
                if layout and [n for n, _ in want] == list(layout) and all(
                        s == DSV41_ALL_FILES.get(n, (None,))[0] or s in [p[0] for p in PREVIOUS_FILES.get(n, ())]
                        for n, s in want):
                    return (family if family in GGML_FAMILIES else family), q
    for q in INKLING_FAMILIES["inkling2"]["models"]:
        n = inkling_file(q)
        if want == [(n, INKLING_FILES.get(n, (None,))[0])]:
            return "inkling2", q
    return None


def gguf_names(kv: dict) -> set:
    """The names a GGUF gives itself and its base model, folded (letters and digits): to tell whose file it is."""
    raw = [kv.get("general.name"), kv.get("general.basename")] + \
        [kv.get(f"general.base_model.{i}.name") for i in range(int(kv.get("general.base_model.count", 0) or 0))]
    return {re.sub(r"[^a-z0-9]", "", str(n).lower()) for n in raw if n and str(n).lower() not in ("huggingface", "model")}


def same_model(a: set, b: set):
    """True when two GGUFs name the same model (one name the start of the other: "qwen36" and "qwen3635ba3b"),
    False when both name one and none match, None when either names none."""
    if not a or not b:
        return None
    return any(x.startswith(y) or y.startswith(x) for x in a for y in b if min(len(x), len(y)) >= 4)


def companion_check(path: str | None, model_kv: dict, role: str, possible: list | None = None) -> dict | None:
    """--mmproj / --draft FILE beside a model: does it belong to it.  ok: True (it fits), False (it does not, why),
    None (it cannot be checked).  same_model: whether the file names the same model (an image encoder is trained with
    its own language model: one of the same width from another model loads; how well it reads pictures is not checked)."""
    if not path:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        return {"file": str(p), "ok": False, "why": "no such file"}
    try:
        kv = GgufReader(p).header()["kv"]
    except (OSError, ValueError) as e:
        return {"file": str(p), "ok": False, "why": f"not a GGUF file ({e})"}
    a = kv.get("general.architecture")
    arch = model_kv.get("general.architecture")
    n_embd = model_kv.get(f"{arch}.embedding_length")
    same = same_model(gguf_names(kv), gguf_names(model_kv))
    out = {"file": str(p), "arch": a, "same_model": same,
           "made_for": kv.get("general.name") or kv.get("general.basename")}
    if role == "mmproj":
        if a != "clip":
            return {**out, "ok": False, "why": f"a {a} file, not an image encoder (clip)"}
        dim = kv.get("clip.vision.projection_dim")
        out["projector"] = kv.get("clip.projector_type") or kv.get("clip.vision.projector_type")
        if dim is None or n_embd is None:
            return {**out, "ok": None, "why": "its width or the model's is not in the file: not checked"}
        if int(dim) != int(n_embd):
            return {**out, "ok": False, "why": f"its projection width is {dim}, the model's embedding is {n_embd}: "
                                                "another model's encoder"}
        return {**out, "ok": True, "why": None, **({"note": f"an encoder made for {out['made_for']}, not named for this "
                                                           "model: the shapes fit (an encoder is trained with its own "
                                                           "model; not checked further)"} if same is False else {})}
    if possible is not None and not possible:
        return {**out, "ok": False, "why": "this model has no drafter here (no MTP layer, and its family has no drafter file)"}
    if a not in (arch, "dflash"):
        return {**out, "ok": False, "why": f"a {a} draft layer; this model is {arch}"}
    dim = kv.get(f"{a}.embedding_length")
    if dim is None or n_embd is None:
        return {**out, "ok": None, "why": "its width or the model's is not in the file: not checked"}
    if int(dim) != int(n_embd):
        return {**out, "ok": False, "why": f"its width is {dim}, the model's is {n_embd}: another model's draft layer"}
    if same is False:
        return {**out, "ok": False, "why": f"a draft layer made for {out['made_for']}, not this model"}
    return {**out, "ok": True, "why": None}


def check_companions(a, model_kv: dict) -> None:
    """--mmproj / --draft FILE: refused when it is another model's (a draft layer of another architecture, width or
    model; an encoder of another width); an encoder of the same width named for another model only warns."""
    if getattr(a, "mmproj", None) not in (None, "none"):
        c = companion_check(a.mmproj, model_kv, "mmproj")
        if c and c["ok"] is False:
            fail(f"--mmproj {Path(a.mmproj).name}: {c['why']}", "give this model's own image encoder, or --mmproj none")
        if c and c.get("note"):
            warn(f"--mmproj {Path(a.mmproj).name}: {c['note']}")
    if getattr(a, "draft_file", None):
        c = companion_check(str(a.draft_file), model_kv, "draft")
        if c and c["ok"] is False:
            fail(f"--draft {Path(a.draft_file).name}: {c['why']}", "give this model's own draft layer, or --draft off")


def listed_gguf(a) -> bool:
    """--gguf naming a listed model's own files (local, every part, the names and sizes setup pins): set up as that
    model - its family, size, drafter and measured settings - from where the files are (as --gguf-dir).  A --mmproj or
    --draft FILE given takes the place of the file the model expects (its pinned SHA-256 still checked).  False:
    not a listed model's files (byo_prepare makes a family for it)."""
    spec = a.gguf.strip()
    if HF_GGUF.match(spec) or HF_URL.match(spec):
        return False
    try:
        r = soft(byo_resolve, argparse.Namespace(gguf=spec, mmproj="none", draft="off", draft_file=None))
    except Refused:
        return False
    hit = listed_match([x[1] for x in r["parts"]], [x[2] for x in r["parts"]])
    if not hit or a.family or a.model:
        return False
    family, q = hit
    check_companions(a, r["heads"][0]["kv"])
    a.family, a.model, a.gguf_dir = family, q, str(r["parts"][0][4].parent)
    fam = GGML_FAMILIES.get(family) or FAMILIES.get(family) or {}
    mm = fam.get("mmproj")
    mm_name = mm[0] if isinstance(mm, (list, tuple)) else mm
    if a.mmproj not in (None, "none") and mm_name:
        OWN_FILES[mm_name] = Path(a.mmproj)
    if a.draft_file is not None and fam.get("drafter"):
        OWN_FILES[fam["drafter"][0]] = Path(a.draft_file)
    say(f"  {r['parts'][0][4].name}: the listed {fam.get('title') or family} {size_of(q)} - set up with its own settings, "
        "the files used where they are")
    return True


def inspect_json(spec: str, mmproj: str | None, draft: str | None, images: bool | None = None) -> dict:
    """momoe inspect FILE --json: what the file is, whether Momoe runs it here and as what, and its companions checked."""
    pc = machine()
    a = argparse.Namespace(gguf=spec, mmproj="none", draft="off", draft_file=None)
    try:
        r = soft(byo_resolve, a)
    except Refused as e:
        return {"ok": False, "error": e.msg, "hint": e.hint}
    names, sizes = [x[1] for x in r["parts"]], [x[2] for x in r["parts"]]
    kv = r["heads"][0]["kv"]
    arch = kv.get("general.architecture")
    n_embd = kv.get(f"{arch}.embedding_length")
    out = {"ok": True, "file": str(r["parts"][0][4]), "parts": [str(x[4]) for x in r["parts"]], "bytes": sum(sizes),
           "arch": arch, "name": kv.get("general.name"), "layers": kv.get(f"{arch}.block_count"),
           "experts": kv.get(f"{arch}.expert_count"), "experts_per_token": kv.get(f"{arch}.expert_used_count"),
           "embedding": n_embd, "label": r["label"], "mtp_layers": int(kv.get(f"{arch}.nextn_predict_layers", 0) or 0)}
    params = sum(n for h in r["heads"] for nm, _t, n, _o in h["tensors"] if ".ffn_" in nm and "_exps." in nm)
    listed = listed_match(names, sizes)
    hip = pc["backend"] == "hip"
    out["listed"] = {"family": listed[0], "size": size_of(listed[1]) if listed[0] in FAMILIES else listed[1],
                     "key": listed[1], "matched_by": "file names and sizes"} if listed else None
    family = listed[0] if listed else BYO_BASE.get(arch)
    out["family"] = family
    runs, why = True, None
    if arch not in BYO_BASE and not listed:
        runs, why = False, f"a {arch or 'unknown'} model: Momoe's engines run " + ", ".join(BYO_ARCHS)
    else:
        strata = byo_strata_path(arch, hip) and not listed
        try:
            c = soft(byo_check, r["heads"], names, sizes, strata)
            out["routed_expert_bits"] = round(c["expert_bytes"] * 8 / params, 2) if params else None
        except Refused as e:
            if not listed:
                runs, why = False, e.msg + (f" ({e.hint})" if e.hint else "")
        if runs and not listed and not strata and arch in ("qwen4exp", "qwen35moe"):
            runs, why = False, (f"your own {arch} GGUF runs on Strata's engine, on a PC with its own NVIDIA or AMD card; "
                                "on a Mac or a DGX Spark only the listed files for now")
    images = mmproj not in (None, "none") if images is None else images   # (pictures asked for: the engine that has them)
    engine, ewhy = engine_here(family, pc, images) if family else (None, why)
    if runs and engine is None:
        runs, why = False, ewhy
    out.update(runs=runs, why_not=why, engine=engine if runs else None)
    other = engine_here(family, pc, not images)[0] if family and runs else None
    if other and other != engine:                      # (Qwen4 on a PC: another engine with pictures than without)
        out.update({"engine_with_images" if not images else "engine_text_only": other, "engine_note": QWEN4_ENGINE_NOTE})
    # what setup writes in the data folder for it (a guess before setup: packs and draft layers are made there)
    prep, note = 0.1, "the tokenizer and the engine's map of the file"
    if engine == "strata-q4":
        prep, note = sizes[0] / 1e9 + 0.6, "Qwen4's trunk view (about its first file's size) and its draft layer"
    elif engine == "strata" and arch == "qwen4exp":
        prep, note = 1.0, "the pack and Strata's draft layer (0.9 GB; its ~5 GB of MTP tensors downloaded once)"
    out.update(prepared_gb=round(prep, 1) if runs else None, prepared_note=note if runs else None)
    fam = GGML_FAMILIES.get(family) or FAMILIES.get(family) or {}
    out["images"] = {"possible": bool(fam.get("mmproj")) or bool(fam.get("vision")),
                     "mmproj": companion_check(mmproj, kv, "mmproj")}
    possible = (["mtp (in the file)"] if out["mtp_layers"] else []) + \
        ([{"--dflash": "dflash2", "--mtp-gguf": "mtp", "--dspark": "dspark"}.get(fam["drafter"][2], "drafter")]
         if fam.get("drafter") and engine in ("momoe-cuda", "momoe-metal") else []) + \
        (["mtp (Strata's draft layer)"] if arch == "qwen4exp" and engine in ("strata", "momoe-metal") else [])
    out["drafting"] = {"possible": possible, "draft": companion_check(draft, kv, "draft", possible)}
    if listed:
        out["ram_gb"] = (INKLING_FAMILIES["inkling2"]["models"][listed[1]]["ram_gb"] if listed[0] == "inkling2"
                         else momoe_sizes(listed[0])[listed[1]][1])
    else:
        out["ram_gb"] = math.ceil(sum(sizes) / 1e9) + 4
    return out


def options_json(a, ap) -> dict:
    """momoe options --json (--gguf FILE | --family F --model M): every option setup takes for this model, with its
    values, default and setup's recommendation, and whether it applies here (and why not) - for a start dialog that
    shows Momoe's own options and passes them back to setup."""
    pc = machine()
    listed = None
    if getattr(a, "gguf", None):
        pics = getattr(a, "mmproj", None) not in (None, "none") or getattr(a, "vision", None) in ("yes", "gpu", "cpu")
        d = inspect_json(a.gguf, getattr(a, "mmproj", None) if getattr(a, "mmproj", None) not in (None, "none") else None,
                         None, images=pics)
        if not d.get("ok"):
            return d
        if not d["runs"]:
            return {"ok": False, "error": d["why_not"], "hint": None}
        family, engine, own = d["family"], d["engine"], not d["listed"]
        mtp_in_file = d["mtp_layers"] > 0
        listed = d["listed"]
        size = listed["key"] if listed else None
    else:
        if not a.family:
            return {"ok": False, "error": "options needs --gguf FILE, or --family F (and --model M)", "hint": None}
        family, own = a.family, False
        pics = getattr(a, "mmproj", None) not in (None, "none") or getattr(a, "vision", None) in ("yes", "gpu", "cpu")
        engine, why = engine_here(family, pc, pics)
        if engine is None:
            return {"ok": False, "error": why, "hint": None}
        size = model_key(family, a.model) if family in FAMILIES and a.model else a.model
        mtp_in_file = family in ("qwen36", "ornith", "qwen36-bartowski", "kat-coder")
    fam = GGML_FAMILIES.get(family) or FAMILIES.get(family) or INKLING_FAMILIES.get(family) or {}
    entry = family_entry(family, pc)
    drafting = entry["drafting"] if not own else (
        {"kind": "mtp", "in_model_file": True, "default_here": "on"} if mtp_in_file else
        {"kind": "mtp", "from_checkpoint": True, "default_here": "on"} if family in FAMILIES and engine == "strata" and
        family not in ("qwen36", "ornith", "qwen36-bartowski", "kat-coder") else {"kind": None, "default_here": "off"})
    strata, ggml = engine == "strata", engine in ("momoe-cuda", "momoe-metal")
    flash_next = family in FAMILIES and family not in ("qwen36", "ornith", "qwen36-bartowski", "kat-coder")
    cards = [g for g in pc["gpus"] if g.get("vendor") != "amd"]
    two = len(cards) >= 2
    helps = {x.dest: x.help for x in ap._actions if x.help and x.help != argparse.SUPPRESS}
    out = []

    def opt(flag, label, kind, applies=True, why=None, **kw):
        dest = flag.lstrip("-").replace("-", "_")
        out.append({"flag": flag, "label": label, "type": kind, "applies": bool(applies),
                    **({"why": why} if not applies and why else {}), **kw, "help": helps.get(dest)})

    default_ctx = fam.get("context") or 32768
    if strata:                                         # (Flash-Next's 256K, past it by rope scaling)
        ctx_choices = [{"value": c, "label": f"{c // 1024}K", **({"recommended": True} if c == default_ctx else {}),
                        **({"experimental": True, "note": "past the trained 256K: adds rope scaling"} if c > 262144 else {})}
                       for c in CONTEXTS]
    else:                                              # every other engine: up to the model's own trained length
        limit = trained_context(family, getattr(a, "gguf", None))
        tested = LONG_CONTEXT_TESTED.get(family, ())

        def ctx_note(c):
            if c == limit and c > 262144:
                return {"note": "the model's trained length" + ("" if engine in tested else
                                                                ": not tested past 256K on this engine"),
                        **({} if engine in tested else {"experimental": True})}
            if c > 262144 and engine not in tested:
                return {"experimental": True, "note": "not tested past 256K on this engine"}
            return {"note": "the model's trained length"} if c == limit else {}
        ctx_choices = [{"value": c, "label": f"{c // 1048576}M" if c % 1048576 == 0 else f"{c // 1024}K" if c % 1024 == 0 else f"{c:,}",
                        **({"recommended": True} if c == default_ctx else {}), **ctx_note(c)}
                       for c in ggml_context_choices(limit, default_ctx)]
    opt("--context", "Context length", "choice", choices=ctx_choices, default=default_ctx, affects=["vram", "ram"])
    opt("--kv", "KV cache", "choice", applies=strata, why="Strata's engine only (the ggml engines keep 16-bit keys and values)",
        choices=[{"value": "int8", "recommended": True}, {"value": "q4_0"}, {"value": "k8v4"}], default="int8",
        affects=["vram"])
    opt("--rope-scaling", "Rope scaling", "choice", applies=strata, why="Strata's engine only",
        choices=[{"value": v} for v in ("none", "linear", "yarn")], default=None,
        note="set by setup itself for a context past the trained one")
    opt("--rope-scale", "Rope scale", "float", applies=strata, why="Strata's engine only", default=None,
        applies_if={"--rope-scaling": ["linear", "yarn"]})
    images = entry["images"] or bool(fam.get("vision"))
    q4_note = QWEN4_ENGINE_NOTE if family == "qwen4" and pc["backend"] == "cuda" and not pc["unified_memory"] else None
    opt("--vision", "Pictures", "choice", applies=images, why="this model has no image encoder",
        choices=[{"value": "no", "recommended": True}, *([{"value": "gpu"}, {"value": "cpu"}] if strata else [{"value": "yes"}])],
        default="no", note="with --mmproj FILE: on unless --vision says otherwise" + (f"; {q4_note}" if q4_note else ""),
        **({"changes_engine": True} if q4_note else {}))
    opt("--vision-tokens", "Image tokens", "int", applies=images, why="this model has no image encoder", min=1,
        default=QWEN35_VISION_TOKENS if qwen35_vision(family) or (own and family == "qwen36") else 1024,
        **({"min_for_text": QWEN35_VISION_TOKENS} if qwen35_vision(family) or (own and family == "qwen36") else {}),
        applies_if={"--vision": ["yes", "gpu", "cpu"]})
    can_draft = drafting.get("kind") is not None
    opt("--draft", "Drafting", "choice", applies=can_draft and (not strata or own),
        why="no drafter for this model" if not can_draft else "Strata's engine always drafts a listed model",
        choices=[{"value": "on", **({"recommended": True} if drafting.get("default_here") == "on" else {})},
                 {"value": "off", **({"recommended": True} if drafting.get("default_here") != "on" else {})}],
        default=drafting.get("default_here"), draft_kind=drafting.get("kind"), why_default=drafting.get("why"))
    vocab = can_draft and drafting.get("kind") == "mtp" and (strata or (ggml and mtp_in_file))
    opt("--draft-vocab", "Draft vocabulary", "choice", applies=vocab, why="only for an MTP draft layer with a token subset",
        choices=[{"value": k, "note": f"up to ~{DRAFT_VOCAB_MIB.get(k, 0)} MiB of VRAM"} for k in DRAFT_VOCABS],
        default="cjk" if strata else "en", applies_if={"--draft": ["on"]})
    opt("--parallel", "Requests at once", "int",
        applies=strata or engine == "strata-q4" or family in INKLING_FAMILIES or (ggml and family in GGML_SLOT_FAMILIES),
        why="Strata's and Inkling's engines, and the Qwen3.6, Ornith, KAT-Coder, Flash-Next and Qwen4 families on Momoe's",
        min=1, max=4, default=1,
        note=("each conversation keeps its own cache (on Momoe's engine: ~0.7-1.0 GB at 32K, from the expert pool on "
              "a Mac)" if ggml else "each slot takes ~0.6 GB of VRAM from the expert cache") + " (docs/BATCHING.md)")
    opt("--replicas", "Model copies (one per card)", "int", applies=strata and two,
        why="Strata's engine with two or more cards", min=1, max=len(cards) or 1, default=1)
    opt("--tail-skip", "Route tail skip", "choice", applies=strata and flash_next, why="Flash-Next on Strata's engine",
        choices=[{"value": "on", **({"recommended": True} if family != "unsloth" else {})},
                 {"value": "off", **({"recommended": True} if family == "unsloth" else {})}],
        default="off" if family == "unsloth" else "on")
    opt("--kv-streaming", "KV streaming", "choice", applies=strata, why="Strata's engine only",
        choices=[{"value": v, **({"recommended": True} if v == "auto" else {})} for v in ("auto", "on", "off")], default="auto")
    opt("--low-ram", "Low-RAM mode", "choice", applies=strata and flash_next, why="Flash-Next on Strata's engine",
        choices=[{"value": v, **({"recommended": True} if v == "auto" else {})} for v in ("auto", "on", "off", "resident", "mmap")],
        default="auto")
    opt("--resident-budget-gib", "Pinned RAM budget (GiB)", "float", applies=strata and flash_next,
        why="Flash-Next on Strata's engine", default=None, min=1)
    opt("--vram-reserve-mib", "VRAM kept free (MiB)", "int", applies=strata, why="Strata's engine only", min=0,
        default=None, note="setup decides it (700 MiB more with pictures on the GPU)")
    opt("--helper-tier", "Second card as an expert tier", "bool", applies=two and (strata and flash_next or ggml),
        why="two cards, and Flash-Next on Strata's engine or the ggml engine", default=False,
        applies_if={"--gpus": "two cards"})
    opt("--layer-split", "Layers across cards", "choice", applies=two and ggml and family in ("glm53", "minimax31"),
        why="only for GLM-5.3-Flash and MiniMax M3.1 Flash, on two cards", default="auto")
    opt("--experimental-speed-projection", "Speed projection (experimental)", "bool", applies=strata and flash_next,
        why="Flash-Next on Strata's engine", default=False, experimental=True)
    opt("--no-remote-expert-opt", "No remote-expert optimisation", "bool", applies=strata and two,
        why="Strata's engine with two cards", default=False)
    opt("--restore-thinking", "Keep earlier thinking in the conversation", "choice",
        choices=[{"value": "on"}, {"value": "off"}], default=None, note="the server's default for the model when not set")
    opt("--cuda", "CUDA build", "choice", applies=not release_info() and pc["backend"] == "cuda" and strata,
        why="a release has its own CUDA build" if release_info() else "Strata's engine on an NVIDIA card",
        choices=[{"value": v} for v in ("auto", "13", "12")], default="auto")
    need = None
    if size:
        try:
            need = (INKLING_FAMILIES[family]["models"][size]["ram_gb"] if family in INKLING_FAMILIES
                    else momoe_sizes(family)[size][1])
        except KeyError:
            need = None
    return {"ok": True, "family": family, "size": size_of(size) if size and family in FAMILIES else size,
            "listed": listed, "engine": engine, "gpu": a.gpu, "options": out,
            "estimate": {"ram_gb": need, "vram_gb": None, "tok_s": None,
                         "note": "setup sizes the expert cache and the pool when it runs; no estimate before it"}}


def catalog_json(family: str | None, all_: bool) -> dict:
    pc = machine()
    rel = release_info()
    fams = [f for f in dict.fromkeys([*FAMILIES, *GGML_FAMILIES, *INKLING_FAMILIES]) if f != BYO]
    if family:
        if family not in fams:
            return {"ok": False, "error": f"no family {family!r}", "hint": "families: " + ", ".join(fams)}
        fams = [family]
    out = []
    for f in fams:
        e = family_entry(f, pc)
        if e["runs_here"] or all_ or family:
            out.append(e)
    return {"ok": True, "momoe": rel.get("version"), "engine": source_version(), "release": bool(rel),
            "build": rel.get("build"), "pc": pc, "families": out}

def main() -> int:
    # Momoe: a Mac is set up by momoe_setup below (momoe-metal); upstream's metal/setup_mac.py (its Metal engine, Flash-Next)
    # is not called - upstream_mac_setup runs it
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=[f for f in FAMILIES if not FAMILIES[f].get("ready")] + list(GGML_FAMILIES)
                    + list(MULTI_FILE_FAMILIES) + list(INKLING_FAMILIES), help="the model to install: qwen = Qwen3.8-Flash-Next, unsloth = Unsloth's files of it, "
                         "qwen36 = Qwen3.6-35B-A3B, qwen4 = Qwen4-35B-A3B, gemma4 = Gemma 4, ...; `momoe models` lists "
                         "every family this machine runs, with its sizes")
    ap.add_argument("--model", choices=model_choices(),
                    help="the size of the family's model (IQ3_XXS, UD-Q4_K_XL, ...); default: setup recommends one for "
                         "this machine's memory")
    ap.add_argument("--context", type=int,
                    help="how many tokens of conversation the model can see at once (default: setup picks one that fits; "
                         "longer leaves fewer experts on the graphics card)")
    ap.add_argument("--rope-scaling", choices=["none", "linear", "yarn"],
                    help="for a context longer than the model's trained 256K: how its positions are stretched to "
                         "fit (yarn or linear). Left out, setup picks yarn")
    ap.add_argument("--rope-scale", type=float,
                    help="how far they are stretched (default: the context over 256K - 1.5 for 384K, 2 for 512K)")
    ap.add_argument("--kv", choices=["int8", "q4_0", "k8v4"],
                    help="how the conversation's memory (the KV cache) is stored past an 8K context: int8 (default), "
                         "q4_0 (half the memory, slightly less exact), or k8v4 (in between)")
    ap.add_argument("--vision", choices=["yes", "no", "none", "gpu", "cpu"],
                    help="let the model read pictures: yes = setup picks where the image encoder runs; gpu or cpu = on the "
                         "graphics card or the processor (Strata's engine); no = text only (default)")
    ap.add_argument("--vision-tokens", type=int, metavar="N",
                    help="the most image tokens a picture becomes (default 1024 with the encoder on the GPU, 300 on "
                         "the CPU): more reads small text and charts better, and takes longer to encode; remembered "
                         "for this model")
    # image generation (Qwen-Image): Strata's preview, not in --help; Momoe's setup does not install it and says so
    # (an "images" section written into a config by hand still works: docs/IMAGES.md)
    ap.add_argument("--images", choices=["qwen-image", "no"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--image-quant", choices=["Q4_K_M", "Q6_K", "Q8_0"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--image-backend", choices=["cuda", "hip", "vulkan", "cpu"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--image-native", choices=["on", "off"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--image-gpu-policy", choices=["auto", "keep", "shrink", "unload"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--experimental-speed-projection", metavar="on|off|GGUF",
                    help="EXPERIMENTAL, off by default, Flash-Next only: despite its name it does not "
                         "make the model faster - it is a control vector that makes it refuse far fewer requests "
                         "(1 of 50 against 50 of 50 on its test set). That removes a safety behaviour: you are "
                         "responsible for what the model writes with it on. docs/DETAILS.md")
    ap.add_argument("--port", type=int, help="the server's port (default: the one the install was set up with, 8080 for a new one)")
    ap.add_argument("--gpu", help="one GPU, numbered as nvidia-smi numbers them (AMD: as setup lists them) (default: asked when several can be "
                                  "used; with --setup it is saved, when starting it is for that start only)")
    ap.add_argument("--gpus", help="several GPUs sharing one model, as nvidia-smi numbers them (AMD: as setup lists "
                                   "them): \"0,2\", or \"all\" (every card that can); the first is the main one. "
                                   "Saved, also when starting (see docs/MULTI_GPU.md)")
    ap.add_argument("--layer-split", help="with --gpus: the layer each next card starts at (\"18\", or \"16,32\" for three cards) - not how "
                         "many layers each card gets. Default: placed by each card's free memory")
    ap.add_argument("--helper-tier", action="store_true",
                    help="with two different NVIDIA cards: the second keeps extra experts for the first one, instead of "
                         "running layers of its own; those experts then need no RAM (docs/SECOND_GPU.md). With "
                         "--gpus: the main card first; else the two best cards. Saved")
    ap.add_argument("--no-remote-expert-opt", action="store_true",
                    help="with two or more cards sharing a model: turn off a speed-up setup adds there "
                         "(the second card's experts work with the first's; measured +63-132%% on two RTX 4090s)")
    ap.add_argument("--host", help="where the server listens: 127.0.0.1 = this PC only (default), 0.0.0.0 = every IPv4 network, "
                         ":: = every IPv6 network (set --api-key too)")
    ap.add_argument("--api-key", help="require this key from clients (recommended with --host 0.0.0.0 or --host ::); "
                                      "several keys: key1,key2")
    ap.add_argument("--save", action="store_true",
                    help="momoe start: also write --host, --api-key, --draft-vocab and --vram-reserve-mib into the "
                         "config (without it they apply to this start only)")
    ap.add_argument("--data-dir", help="where the model files go (~20-120 GB): default this folder (models/, packs/, "
                                       "mtp/); a folder given here is remembered for every Momoe folder on this PC")
    ap.add_argument("--models-dir", help="where the GGUF files go (default: <data folder>/models)")
    ap.add_argument("--gguf", metavar="FILE|hf:OWNER/REPO:QUANT",
                    help="a GGUF that is not in setup's list: a file you have (the first part of a split model), or one "
                         "on Hugging Face (hf:owner/repo:QUANT, or the repository's address); its architecture must be "
                         "one Momoe's engines run")
    ap.add_argument("--hf-token-file", metavar="FILE",
                    help="a file with a Hugging Face token, for a gated or private repository (else HF_TOKEN or the "
                         "token `hf auth login` keeps)")
    ap.add_argument("--gguf-dir", help="use GGUF files you already have (a folder with every shard: "
                                       "<name>-00001-of-0000N.gguf ... -0000N-of-0000N.gguf)")
    ap.add_argument("--yes", action="store_true", help="accept the recommended answers")
    ap.add_argument("--config-name", metavar="NAME",
                    help="the file name of the config this setup writes (default: asked; strata-<model>.json)")
    ap.add_argument("--config", metavar="FILE", help="start this config (momoe start FILE)")
    ap.add_argument("--detach", action="store_true",
                    help="start the server in the background and return once it is ready (momoe; log: logs/server.log)")
    ap.add_argument("--setup", action="store_true", help="install another model or change settings")
    ap.add_argument("--no-start", action="store_true", help="install only, do not start the model")
    ap.add_argument("--update", action="store_true",
                    help="update the installed engine, Python packages and model settings as a start would, without "
                         "starting the model (UPDATE.bat / update.sh run it after a git pull)")
    ap.add_argument("--build", action="store_true", help=argparse.SUPPRESS)   # Momoe always compiles its engine
    ap.add_argument("--build-release", action="store_true", help=argparse.SUPPRESS)   # release/build-in-oven.sh
    ap.add_argument("--source", choices=SOURCES, default=None,
                    help="where the model files come from: auto (default: Hugging Face), huggingface or modelscope "
                         "(mainland China: the same files, checked against ModelScope's published SHA-256; "
                         "STRATA_SOURCE)")
    ap.add_argument("--inspect", nargs="+", metavar=("SOURCE", "VARIANT"),
                    help="what a GGUF is and whether Momoe runs it, from its headers only (no download): a file, a "
                         "folder, a URL, ms:owner/repo (ModelScope) or hf:owner/repo, and optionally a variant name")
    ap.add_argument("--cuda", choices=["12", "13", "auto"], default=os.environ.get("STRATA_CUDA") or None,
                    help="NVIDIA: the CUDA toolkit of this model's engine. auto (default): CUDA 13; CUDA 12 (experimental) when a chosen card is older than CUDA 13 supports (Pascal, "
                         "Volta). 12 also runs with an older driver (Windows 528+, Linux 525+). docs/OLDER_GPUS.md")
    ap.add_argument("--check", action="store_true", help="only check this PC and exit")
    ap.add_argument("--restore-thinking", choices=["on", "off"],
                    help="for an app that leaves the model's thinking out of earlier answers when it sends the "
                         "conversation back (Unsloth Studio): the server puts it back, so it does not read the whole "
                         "conversation again after each message (default off)")
    ap.add_argument("--draft", metavar="on|off|FILE",
                    help="drafting: a small helper guesses a few words ahead and the model checks them in one step - "
                         "faster, and the answer stays the model's. Without this, setup decides by what was measured, or "
                         "asks; on / off: your choice, kept for later setup runs. With --gguf: FILE, the drafter to use "
                         "(not one found beside the model); off: none")
    ap.add_argument("--mmproj", metavar="FILE|none",
                    help="with --gguf: the image encoder (an mmproj GGUF) to use, instead of an mmproj*.gguf found "
                         "beside the model; none: no image encoder (text only)")
    ap.add_argument("--catalog-json", action="store_true", help=argparse.SUPPRESS)   # (momoe models --json)
    ap.add_argument("--inspect-json", metavar="FILE", help=argparse.SUPPRESS)        # (momoe inspect FILE --json)
    ap.add_argument("--options-json", action="store_true", help=argparse.SUPPRESS)  # (momoe options --json)
    ap.add_argument("--catalog-family", help=argparse.SUPPRESS)
    ap.add_argument("--catalog-all", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--json", action="store_true",
                    help="for a program: setup's messages go to stderr, and stdout gets one JSON document at the end "
                         "(the config it wrote and what it chose, or the error); asks nothing (as --yes)")
    ap.add_argument("--progress-file", metavar="FILE",
                    help="for a program: setup's steps and download / checking bytes, a JSON line each, appended to FILE")
    ap.add_argument("--leave-model-folder", action="store_true",
                    help="write nothing into the folders of your own files (--gguf, --gguf-dir, --mmproj, "
                         "--draft FILE): setup's notes about them (which files it has already checked) go to its data "
                         "folder instead - for an app that keeps its models in a folder of its own")
    ap.add_argument("--draft-vocab", choices=list(DRAFT_VOCABS),
                    help="the words the drafter can guess: cjk = every language, with Chinese, Japanese and Korean "
                         "(default); en = English and code (~110 MiB less graphics memory); cyrillic, fr or latin = "
                         "English, code and that script or language (faster in it: Russian 26%%, French 18%% more "
                         "guesses kept, German / Spanish / Polish 8-12%%)")
    ap.add_argument("--low-ram", choices=["auto", "on", "off", "resident", "mmap"], default="auto",
                    help="for a PC with a big graphics card and little RAM: read the experts from the model file instead "
                         "of copying them all into RAM. auto (default): only when they would not fit. resident = copy "
                         "what fits into RAM once, mmap = always read through the system's file cache")
    ap.add_argument("--resident-budget-gib", type=float, metavar="N",
                    help="Unsloth's Flash-Next (UD-IQ4_XS, UD-Q4_K_XL) on a PC whose RAM cannot hold all its experts: how "
                         "many GiB of them stay in RAM (the most used); the rest are read from the file as needed. "
                         "Default: the RAM less 24 GB for the system, the engine and the file cache (40 on a 64 GB PC). "
                         "A larger number is used as given, with a warning")
    ap.add_argument("--vram-reserve-mib", type=int, metavar="N",
                    help="VRAM in MiB the engine leaves free for other programs (a game, another model; the engine's "
                         "default: 700); the expert cache takes that much less")
    ap.add_argument("--parallel", type=int, metavar="N",
                    help="how many requests are answered at the same time (default 1: the others wait their turn). Each "
                         "one takes graphics memory from the expert cache; setup says what it recommends. On a Mac or "
                         "the DGX Spark: the Qwen3.6, Ornith, KAT-Coder, Flash-Next and Qwen4 families")
    ap.add_argument("--pool-gib", metavar="N|setup", type=pool_gib_arg,
                    help="the expert pool's size in GiB on MoMoE's own engine (momoe-metal on a Mac, momoe-cuda): the "
                         "experts kept in memory, the rest read when a token needs them. Default: setup's choice, from "
                         "the memory free while it runs. Kept in the config, also when setup runs again (an upgrade); "
                         "--pool-gib setup goes back to setup's choice. On a Mac the engine still cuts it to the GPU's "
                         "working set")
    ap.add_argument("--replicas", type=int, metavar="N",
                    help="with several cards: run N copies of the model, each on its own equal group of cards (2 on 4 "
                         "cards = two 2-card copies), requests shared between them: more requests at once for a model "
                         "that fits on fewer cards")
    ap.add_argument("--tail-skip", choices=["ask", "on", "off"], default="ask",
                    help="Flash-Next: while writing, skip a word's least important expert when it is not on the graphics "
                         "card (faster; answers change slightly). ask (default): setup asks, recommending on (off for "
                         "Unsloth's files with every expert in RAM)")
    ap.add_argument("--kv-streaming", choices=["auto", "on", "off"], default="auto",
                    help="from a 64K context: keep the conversation's memory in RAM and only the part being read on the "
                         "graphics card, which leaves room for more experts there. auto (default): when the RAM has "
                         "room (Qwen3.6 and its fine-tunes: setup asks, as writing slows down past 32K)")
    ap.add_argument("--backend", choices=["cuda", "hip", "sycl"],
                    help="cuda = NVIDIA (default), hip = AMD RX 7900 / 7800 / 7700 XT, RX 9060 XT / 9070 / AI PRO R9700 on "
                         "Linux or Windows (chosen by itself when the PC has no NVIDIA card Momoe can use), "
                         "sycl = Intel Arc, EXPERIMENTAL: Linux, built from source (docs/INTEL_ARC.md)")
    ap.add_argument("--skip-build", action="store_true", help=argparse.SUPPRESS)
    if "--json" in sys.argv[1:]:                       # a wrong option: the JSON error too
        def json_error(message, ap=ap):
            ap.print_usage(sys.stderr)
            print(f"{ap.prog}: error: {message}", file=sys.stderr)
            print(json.dumps({"schema": JSON_SCHEMA, "ok": False, "error": message, "hint": "setup --help lists the options"}),
                  flush=True)
            sys.exit(2)
        ap.error = json_error
    a = ap.parse_args()
    global POOL_ARG
    POOL_ARG = a.pool_gib
    if a.json:                                         # stdout for the result only; nothing asked
        global JSON_STDOUT
        sys.stdout.flush()                             # (the tools setup runs write to fd 1: it goes to stderr too)
        JSON_STDOUT = os.fdopen(os.dup(1), "w", encoding="utf-8")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        a.yes = True
    if a.options_json:                                 # momoe options --json: nothing installed
        doc = options_json(a, ap)
        json_emit(doc) if JSON_STDOUT is not None else print(json.dumps({"schema": JSON_SCHEMA, **doc}, indent=1))
        sys.exit(0 if doc.get("ok") else 1)
    if a.inspect_json:                                 # momoe inspect FILE --json: nothing installed
        doc = inspect_json(a.inspect_json, a.mmproj, a.draft if a.draft not in (None, "on", "off") else None)
        json_emit(doc) if JSON_STDOUT is not None else print(json.dumps({"schema": JSON_SCHEMA, **doc}, indent=1))
        sys.exit(0 if doc.get("ok") else 1)
    if a.catalog_json:                                 # momoe models --json: nothing installed
        doc = catalog_json(a.catalog_family, a.catalog_all)
        json_emit(doc) if JSON_STDOUT is not None else print(json.dumps({"schema": JSON_SCHEMA, **doc}, indent=1))
        sys.exit(0 if doc.get("ok") else 1)
    if a.progress_file:
        global PROGRESS
        PROGRESS = a.progress_file
    a.draft_file = None
    if a.draft is not None and a.draft not in ("on", "off"):   # --draft FILE: that drafter, drafting on
        a.draft_file = own_input(a.draft, "--draft")
        a.draft = "on"
    if a.mmproj is not None and a.mmproj != "none":
        a.mmproj = str(own_input(a.mmproj, "--mmproj"))
        a.vision = a.vision or "yes"                   # an image encoder named: pictures on (--vision cpu/no still win)
    elif a.mmproj == "none":
        a.vision = a.vision or "none"
    if (a.mmproj is not None or a.draft_file) and not a.gguf:
        ap.error("--mmproj and --draft FILE go with --gguf (your own model); a model from the list uses its own files")
    global _restore_thinking
    _restore_thinking = None if a.restore_thinking is None else a.restore_thinking == "on"
    if a.build_release:
        return build_release()
    if a.images == "qwen-image" or any((a.image_quant, a.image_backend, a.image_native, a.image_gpu_policy)):
        fail("--images: Momoe's setup does not install image generation (Qwen-Image)",
             "an \"images\" section written into the config by hand still works: docs/IMAGES.md")
    # Momoe: --model also takes a size name (IQ4_XS) that model_key resolves with --family; no preview families
    if PREVIEW_FAMILIES and a.model and a.model not in model_choices() and a.family not in PREVIEW_FAMILIES:
        ap.error(f"--model {a.model} is a size of " + ", ".join(f"--family {f}" for f, d in PREVIEW_FAMILIES.items()
                                                              if a.model in d["models"]))
    if a.source:
        os.environ["STRATA_SOURCE"] = a.source
    if a.inspect:                                      # headers only: nothing is installed
        sys.exit(subprocess.run([sys.executable, str(ROOT / "tools" / "strata_inspect.py"), *a.inspect[:2]]).returncode)
    if a.backend == "sycl":                            # Intel Arc: the SYCL port's own setup (sycl/setup_intel.py)
        return sycl_setup(sys.argv[1:])
    if a.resident_budget_gib is not None and not a.resident_budget_gib > 0:
        ap.error("--resident-budget-gib takes a number of GiB above 0, e.g. --resident-budget-gib 32")
    if a.vision_tokens is not None and a.vision_tokens < 1:
        ap.error("--vision-tokens takes a number of image tokens, 1 or more, e.g. --vision-tokens 768")
    if a.vram_reserve_mib is not None and a.vram_reserve_mib < 0:
        ap.error("--vram-reserve-mib takes a number of MiB, 0 or more, e.g. --vram-reserve-mib 2048")
    if a.gpu is not None:                             # --gpu 0,2 means --gpus 0,2 (a user tried it: issue report)
        if "," in a.gpu:
            a.gpus, a.gpu = a.gpus or a.gpu, None
        elif a.gpu.strip().isdigit():
            a.gpu = int(a.gpu)
        else:
            ap.error(f"--gpu takes a GPU number as nvidia-smi numbers them, e.g. --gpu 1 (or --gpus 0,2), not {a.gpu!r}")
    say("MoMoE - mixture-of-experts models on a normal PC (a GPU + system RAM + CPU)")
    for d in (engine_dir(13), engine_dir(12)):          # Momoe: an engine installed under Strata's names
        momoe_names(d)
    move_configs()                                     # Momoe: configs from before config/
    data, elsewhere = data_folder(a.data_dir)          # the model files: in the data folder, found from any copy
    roots = [data, *elsewhere]
    if a.models_dir is None:
        a.models_dir = str(data / "models")
    if getattr(a, "gguf", None) and not listed_gguf(a):   # your own GGUF: read, checked, then installed as a listed one
        byo_prepare(a, hip=a.backend == "hip")
    if a.leave_model_folder:                           # the finish marks of files outside setup's folders: in data/marks
        global MARKS_DIR, SETUP_DIRS
        MARKS_DIR = data / "marks"
        SETUP_DIRS = tuple({ROOT.resolve(), data.resolve(), Path(a.models_dir).resolve()})


    # ---- 0. already installed: just start it
    have = installed_configs()
    if a.update:                                       # #475: UPDATE.bat / update.sh - never starts the model
        return update_install(have, a)
    explicit = a.setup or a.model or a.family or a.check or a.no_start
    adopted = None                                     # #629: the earlier install this copy is set up like
    if not have and not explicit:                      # a new copy of Strata (an update unzipped elsewhere): set it
        prev = previous_config(elsewhere, load_settings())   # up like the last one, from the files already here
        if prev is not None:
            ch = choices_from_config(prev)
            if ch["model"]:
                say(f"  Found your earlier install in {prev.parent} ({prev.stem[len('strata-'):]}): setting up this "
                    "copy the same way - the model files are reused, nothing big is downloaded.")
                a.family, a.model, a.context = ch["family"], ch["model"], a.context or ch["context"]
                adopted = prev
                a.kv = a.kv or ch["kv"]
                a.vision = a.vision or ch["vision"]
                a.experimental_speed_projection = a.experimental_speed_projection or ch["esp"]
                a.host, a.api_key = a.host or ch["host"], a.api_key or ch["api_key"]
                a.port = a.port or ch["port"]
                if a.vram_reserve_mib is None:          # #493: an explicit reserve set up before
                    a.vram_reserve_mib = ch.get("vram_reserve_mib")
                if a.cuda is None and ch.get("cuda") == 12:   # the experimental CUDA 12 engine, as before
                    a.cuda = "12"
                if isinstance(ch.get("gpu"), list):     # a layer split: set up across the same cards again
                    a.gpus = a.gpus or ",".join(str(g) for g in ch["gpu"])
                    a.layer_split = a.layer_split or ch.get("layer_split")
                else:
                    a.gpu = a.gpu if a.gpu is not None else ch.get("gpu")
                a.yes = True
    global GPU_PICK, OLD_GPUS
    # starting an installed model: --gpus 0,2 (or all) saves those cards for it and starts on them (it used to start
    # on the first one alone unless given with --setup), --gpu N runs this start on one card; neither: the saved
    # choice, and asked once when the PC has cards that could share the model
    run_gpu = start_gpus(a.gpus) or a.gpu
    port = a.port or 8080                              # a new install's port (issue #32: --port for an existing one)
    global DETACH
    DETACH = a.detach
    if a.config:                                       # momoe start FILE
        cfg_file = Path(a.config)
        for d in (config_dir(), ROOT):
            if not cfg_file.is_file() and (d / a.config).is_file():
                cfg_file = d / a.config
        if not cfg_file.is_file():
            fail(f"no config {a.config}", "momoe list shows the configs in " + str(config_dir()))
        if not model_config(cfg_file.resolve()):
            fail(f"{a.config} is not a model config (no \"exe\" or \"args\")")
        update_installed_engine()
        return start(cfg_file.resolve(), a.port, run_gpu, yes=a.yes, layer_split=a.layer_split, save=a.save,
                     keep={"host": a.host, "api_key": a.api_key, "draft_vocab": a.draft_vocab,
                           "vram_reserve_mib": a.vram_reserve_mib})
    if have and not (a.setup or a.model or a.family or a.check or a.no_start):
        update_installed_engine()
        if len(have) == 1:
            return start(have[0], a.port, run_gpu, yes=a.yes, layer_split=a.layer_split, save=a.save,
                     keep={"host": a.host, "api_key": a.api_key, "draft_vocab": a.draft_vocab,
                           "vram_reserve_mib": a.vram_reserve_mib})
        say()
        for i, c in enumerate(have, 1):
            say(f"  {i}) {json.loads(c.read_text(encoding='utf-8-sig')).get('model_name', c.stem)}")
        say(f"  {len(have) + 1}) install another model / change settings")
        pick = int(ask("Which one?", [str(i) for i in range(1, len(have) + 2)], "1", a.yes))
        if pick <= len(have):
            return start(have[pick - 1], a.port, run_gpu, yes=a.yes, layer_split=a.layer_split, save=a.save,
                     keep={"host": a.host, "api_key": a.api_key, "draft_vocab": a.draft_vocab,
                           "vram_reserve_mib": a.vram_reserve_mib})

    if a.family in GGML_FAMILIES and a.family not in MULTI_FILE_FAMILIES:   # Momoe's ggml engine (Bolt, GLM-5.3-Flash,
        return momoe_setup(a, data, port, a.family)  # LFM2.5; DeepSeek only on a Mac or a shared-memory GPU, below)
    if a.family in INKLING_FAMILIES and not WIN and (sys.platform == "darwin" or any(
            g.get("unified") and gpu_problem(g) is None for g in gpus())):
        return inkling_shared_memory(a, data, port, a.family)   # Inkling-2-Mini: its own engine there too
    if sys.platform == "darwin":                     # an Apple Silicon Mac: momoe-metal, every GGUF family
        return momoe_setup(a, data, port)
    if not WIN and a.backend != "hip" and any(g.get("unified") and gpu_problem(g) is None for g in gpus()):
        return momoe_setup(a, data, port)            # a GPU sharing the RAM (the Spark, a Jetson): momoe-cuda for every
                                                     # family (Strata's engine is not built there)
    # ---- 1. the PC
    step(1, "checking your PC")
    found = gpus()
    amd = amd_gpus()
    amd_ok = [g for g in amd if amd_problem(g) is None]
    # older NVIDIA GPUs (Pascal / Volta): the experimental CUDA 12 engine, when chosen (docs/OLDER_GPUS.md)
    OLD_GPUS = OLD_GPUS or old_gpus_opt_in(found, named_gpus(a.gpu, a.gpus), a.cuda,
                                           other=bool(amd_ok) or a.backend == "hip")
    if OLD_GPUS and a.backend != "hip":
        warn(f"older NVIDIA GPUs (Pascal / Volta) can be used ({OLD_GPUS}): experimental, through a second engine "
             "built with CUDA 12 (docs/OLDER_GPUS.md)")
    nv_ok = any(gpu_problem(g) is None for g in found)
    hip = a.backend == "hip" or (a.backend is None and not nv_ok and bool(amd_ok))
    if a.backend is None and nv_ok and amd_ok and not WIN:   # Momoe: no AMD engine on Windows
        # both kinds of card: asked (a first run on such a PC used to take NVIDIA without mentioning the Radeon)
        say()
        say("  This PC has NVIDIA and AMD cards Momoe can use:")
        say("  1) NVIDIA: " + ", ".join(f"{g['name']} ({g['vram_gb']:.0f} GB)" for g in found if gpu_problem(g) is None)
            + "   (recommended)")
        say("  2) AMD: " + ", ".join(f"{g['name']} ({g['vram_gb']:.0f} GB{', unified memory' if g.get('uma') else ''})"
                               for g in amd_ok)
            + "   (compiled here, images on the CPU - docs/AMD_HIP.md)")
        hip = ask("Which cards?", ["1", "2"], "1", a.yes or a.check) == "2"
        if a.check and not hip:
            say(f"  (the AMD card: {'START-HERE.bat' if WIN else './setup.sh'} --backend hip)")
    cuda_tk = 13                                       # NVIDIA: the toolkit of this model's engine (cuda_choice)
    helper = None                                      # --helper-tier's second card (NVIDIA, below)
    if hip:                                            # AMD: compiled here, on Linux
        if WIN:                                        # Strata's Windows AMD engine is its ready-made one: Momoe has none
            fail("Momoe runs AMD cards on Linux only for now: on Windows there is no AMD engine to compile",
                 "use Linux for the AMD card (docs/AMD_HIP.md), or an NVIDIA card")
        say("  Your AMD GPUs:" if amd else "  No AMD GPU found (" + ("Windows lists no AMD display adapter)." if WIN
                                                                   else "the amdgpu driver's KFD topology is empty)."))
        for g in amd:
            say(f"    GPU {g['index']}: {g['name']}, {amd_mem_text(g)} - " + (amd_problem(g) or "can be used"))
        usable = [g for g in amd if amd_problem(g) is None]
        if not WIN and (amd or amd_pci_devices()):     # a warning only: recommend, never force
            acc = amd_device_access_problem()
            if acc:
                warn(acc)
        if not amd and not WIN:                        # the KFD topology is empty: name a Strix Halo the kernel sees
            for d in amd_pci_devices():
                if d["pci_id"] in STRIX_HALO_PCI_IDS:
                    say(f"    The kernel lists an AMD Strix Halo (PCI 1002:{d['pci_id']:04x}) but /dev/kfd's topology is "
                        "empty: ROCm cannot use it yet (docs/STRIX_HALO.md: the amdgpu driver and /dev/kfd access, "
                        "your user in the render and video groups)")
        if not usable:
            fail("no AMD GPU Momoe can use", f"the AMD backend runs on {AMD_CARDS}")
        if a.gpus:                                     # a layer split across these cards, the first one the main
            chosen = amd_parse_gpus(a.gpus, amd)
            gpu = chosen[0]
        elif a.gpu is not None:
            gpu = next((g for g in usable if g["index"] == a.gpu), None)
            if gpu is None:
                fail(f"AMD GPU {a.gpu} cannot be used", "use one of: " + ", ".join(f"--gpu {g['index']}" for g in usable))
            chosen = [gpu]
        else:
            gpu = min(usable, key=amd_rank)            # a discrete card before an APU, then the most memory
            chosen = [gpu]
            if len(usable) > 1 and any(g.get("uma") for g in usable) != all(g.get("uma") for g in usable):
                others = [g for g in usable if g is not gpu]
                say(f"  Using GPU {gpu['index']} ({gpu['name']}); setup recommends the card with its own memory over "
                    "the APU's shared memory. To use another: "
                    + ", ".join(f"--gpu {g['index']} ({g['name']})" for g in others))
        # the engine is compiled for every chosen card's architecture
        gpu = {**gpu, "count": len(amd), "archs": sorted({g["arch"] for g in chosen})}
        chosen = [gpu] + chosen[1:]
        sel = [g["index"] for g in chosen]
        multi = sel if len(sel) > 1 else []
        a.gpu = gpu["index"] if len(amd) > 1 else a.gpu
        if multi:
            ok("GPUs: " + " + ".join(gpu_name(x) for x in chosen) + " together (the model's layers are split across them)")
        ok(f"GPU: {gpu['name']}, {amd_mem_text(gpu) if gpu.get('uma') else format(gpu['vram_gb'], '.1f') + ' GB VRAM'}, "
           f"{gpu['arch']} (AMD: docs/{'STRIX_HALO' if is_strix_halo(gpu) else 'AMD_HIP'}.md)")
        if WIN and str(gpu.get("arch") or "").startswith("gfx12"):   # only a pointer; no default changes
            say("  If Windows resets the AMD driver (VIDEO_ENGINE_TIMEOUT_DETECTED, flicker, the engine dies mid-answer): "
                "docs/TROUBLESHOOTING.md, \"Windows AMD: the driver resets\"")
        if gpu.get("uma"):
            for line in igpu_notes(gpu, ram_gb()):
                (warn if line.startswith("!") else say)(line.lstrip("!"))
    else:
        if not found:
            fail("no NVIDIA GPU found (nvidia-smi did not answer)",
                 "install the NVIDIA driver from https://www.nvidia.com/drivers and restart the PC"
                 + (f"; AMD ({', '.join(AMD_ARCHS)}): --backend hip" if amd else ""))
        if len(found) > 1 or gpu_problem(found[0]) is not None:
            gpu_table(found)
        sel = choose_gpus(a, found)                    # asked when two or more cards can share the model
        # --helper-tier: the second card is the main one's second expert tier, not a stage of a split - everything
        # below is sized for the main card alone, as on one GPU, and the config names both (with --helper-tier)
        helper = sel[1] if a.helper_tier and len(sel) == 2 else None
        multi = sel if len(sel) > 1 and helper is None else []
        a.gpu = sel[0]                                 # the main GPU: the checks and the sizing below are its
        GPU_PICK = a.gpu
        gpu = gpu_info(a.gpu)
        chosen = [gpu_info(i) for i in sel]
        gpu["archs"] = sorted({x["arch"] for x in chosen})  # the engine needs code for every one of them
        if multi:
            ok("GPUs: " + " + ".join(gpu_name(x) for x in chosen) + " together (the model's layers are split across them)")
        elif helper is not None:
            ok(f"GPUs: {gpu_name(chosen[0])}, with {gpu_name(chosen[1])} as its second expert tier (--helper-tier)")
        ok(f"GPU: {gpu['name']}, {gpu['vram_gb']:.1f} GB VRAM, compute capability {cc(gpu)}, driver {gpu['driver']}")
        cuda_tk, why = cuda_choice(gpu["archs"], a.cuda, driver_major(gpu))   # one engine per model: its oldest card decides
        if why:
            (warn if cuda_tk == 13 or str(a.cuda) == "12" else ok)(f"CUDA {cuda_tk}: {why}")
        min_driver = CUDA12_MIN_DRIVER if cuda_tk == 12 else MIN_DRIVER
        if driver_major(gpu) < min_driver:
            fail(f"the NVIDIA driver is too old ({gpu['driver']}; {min_driver} or newer is needed)",
                 "update it with the NVIDIA App or from https://www.nvidia.com/drivers, restart, and run this again")
    if gpu["vram_gb"] < 11 and not small_family(a.family or ""):   # the 35B-A3B families: their note is in step 2
        warn("less than 12 GB of " + ("GPU memory (this APU's carve-out + shared memory)" if gpu.get("uma") else "VRAM")
             + ": Momoe will run, but most experts stay on the CPU and it will be slow"
             + ("" if a.family else " (Qwen3.6-35B-A3B, --family qwen36, is made for 6-12 GB cards)"))
    ram = ram_gb()
    if a.family in MULTI_FILE_FAMILIES:                # DeepSeek-V4.1-Flash: its own engine and steps (the cards chosen above)
        return install_dsv41(a, data, a.family, gpu, hip, chosen, port, ram)
    if a.family in INKLING_FAMILIES:                   # Inkling-2-Mini: its own engine and steps
        return install_inkling(a, data, a.family, gpu, hip, chosen, port, ram)
    cpu, avx2, avx512 = cpu_info()
    # the RAM floor: the smallest size of the family asked for (Qwen3.6-35B-A3B's own, or the Flash-Next ones), or of
    # every family when none was named (Qwen3.6's UD-IQ3_S: a 16-24 GB PC is suggested that family in step 2)
    floor_models = [m for m, d in MODELS.items()
                    if a.family is None or (a.family in d.get("families", ()) if small_family(a.family)
                                            else not small_model(d))]
    floor_models = [m for m in floor_models if not MODELS[m].get("more")] or floor_models   # MORE_SIZES: never the floor
    smallest = min(floor_models, key=lambda m: (MODELS[m]["ram_gb"], MODELS[m]["arena_gb"]))
    need = MODELS[smallest]["ram_gb"]
    small_name = "the Coder" if smallest == "IQ1_M" else f"{FAMILIES[MODELS[smallest].get('families', ('qwen',))[0]]['title']} " \
                                                         f"{size_of(smallest)}"
    experts_gb = "23-50 GB" if smallest == "IQ1_M" else f"{MODELS[smallest]['arena_gb']:.0f}-50 GB"
    low_ok = any(low_ram_fits(m, ram, low_ram_vram(gpu)) for m in floor_models if not MODELS[m].get("budget")) \
        and a.low_ram != "off"                         # the smallest model, mapped
    if ram < need - 4 and not a.check and not low_ok:
        # every model keeps ALL its experts in RAM (12+ GB); VRAM only holds a copy of the most-used ones, so a
        # bigger GPU does not lower this.  The owner's rule: a stop by default, a risk the user can take (--model
        # with --yes, or y)
        confirm_risk(f"RAM: {ram:.0f} GB - the smallest model ({small_name}) needs about {need} GB: Momoe keeps all "
                     f"of the model's experts in RAM ({experts_gb}, whatever the GPU), so the OS will page them from "
                     "disk. Expect it to be very slow, and it may not start at all.", bool(a.model), a.yes,
                     f"RAM: {ram:.0f} GB - the smallest model ({small_name}) needs about {need} GB",
                     f"Momoe keeps all of the model's experts in RAM ({experts_gb}, whatever the GPU) and the GPU "
                     f"holds a copy of the most-used ones: it needs {need} GB of RAM or more"
                     + (" (48 GB for the full model)" if smallest == "IQ1_M" else
                        f" ({small_name}; 32 GB for the Coder, 48 GB for the full model)")
                     + "; --model NAME --yes installs one anyway")
        warn(f"going on with {ram:.0f} GB of RAM, as you chose")
    ram_msg = (f"RAM: {ram:.0f} GB" if ram >= need - 4 else f"RAM: {ram:.0f} GB (less than the {need} GB the smallest model needs)"
               + ("; the GPU's VRAM makes up for it (the low-RAM mode)" if ram < need - 4 and low_ok else ""))
    (ok if ram >= need - 4 or low_ok else warn)(ram_msg)       # #977: a RAM below every model's floor is not [ok]
    pf = page_file_gb()
    if pf is not None and pf < 4:
        warn(page_file_advice(pf, page_file_setting()))
    ok(f"CPU: {cpu} ({'ARM64' if is_arm64() else 'AVX-512' if avx512 else 'AVX2' if avx2 else 'no AVX2'})")
    link = None if hip else pcie_link(int(gpu.get("index", 0)))
    if link is not None:
        line, problem = pcie_lines(link)
        ok(line)
        if problem:
            warn(problem)
    floor = cpu_floor(avx2)
    if floor == "unsupported":
        fail("this CPU has neither AVX2 nor SSE4.2; Momoe needs at least SSE4.2 (Intel Nehalem, 2008, or newer)")
    if is_arm64():
        # (upstream #3622) Strata's engine on ARM64 with a GPU of its own (a GPU that shares the memory, as the DGX Spark's,
        # runs momoe-cuda instead).  A warning, not a stop.
        warn("ARM64 CPU: the CPU's share of the experts runs on ggml-cpu's NEON kernels. The Q2_0 and Gyro packs need the "
             "x86 kernels and do not run on this CPU. Momoe has not run this engine on ARM64 (upstream Strata measured it "
             "on a DGX Spark)")
    elif not avx2:
        # #394 #595 #623: the engine is AVX2 by default; an older CPU gets one for its ISA, whose CPU experts run on
        # ggml-cpu's kernels for this CPU.  Experimental: measured only on newer CPUs with the older path forced, and by
        # users on a few Xeons.  A warning, not a stop.
        warn(f"this CPU has no AVX2: Momoe support for it is EXPERIMENTAL and slow. Setup compiles the engine on this "
             f"PC for {'AVX' if floor == 'avx' else 'SSE4.2'} (STRATA_ISA_FLOOR={floor}; 10-20 minutes, once), and the "
             "CPU's share of the experts runs on ggml-cpu's kernels, a few times slower than on an AVX2 CPU. "
             "See \"Older CPUs\" in docs/INSTALL.md")
        if hip and WIN:
            fail("the older-CPU engine is compiled from source, and setup compiles the AMD engine on Linux only",
                 "use Linux for an AMD card on this CPU, or an NVIDIA card")
        a.build = True
    if a.check:
        say()
        any_fits = False
        for m, d in MODELS.items():
            if d.get("more"):                          # 36 more 35B-A3B files: the family's size list shows them
                continue
            verdict = "fits" if ram >= d["ram_gb"] else "tight" if ram >= d["ram_gb"] - 8 else "does not fit"
            if d.get("budget") and not unsloth_budget(m, ram, gpu):     # Phase 2: all of them in RAM
                verdict = ("EXPERIMENTAL, " if d.get("experimental") else "") + "fits (all of its experts in RAM)"
            elif d.get("budget"):
                verdict = (("EXPERIMENTAL, " if d.get("experimental") else "") +
                           f"fits with {resident_budget_gib(m, ram)} GiB of its experts in RAM, the rest "
                           "read from the SSD" if ram >= d["ram_gb"] else
                           f"slow here: {resident_budget_gib(m, ram)} GiB of its "
                           f"{int(d['arena_gb'] / 1.073741824)} GiB of experts in RAM, the rest read from the SSD "
                           "(setup asks first)" if ram >= UNSLOTH_MIN_RAM_GB else "does not fit")
            elif low_ram_needed(m, ram) and low_ram_fits(m, ram, low_ram_vram(gpu)) and a.low_ram != "off":
                verdict = (f"fits in the low-RAM mode (the GPU holds ~{100 * low_ram_gpu_share(m, low_ram_vram(gpu)):.0f}% "
                           "of its experts, " + ("the rest stays in RAM)" if low_ram_resident(m, ram, low_ram_vram(gpu))
                                                 else "the rest is read from the SSD as needed)"))
            if d.get("budget") and hip and d.get("nvidia_only"):   # #429: not run on AMD yet
                verdict += " - NVIDIA only so far, untested on AMD"
            if hip and small_model(d) and not verdict.startswith("does not fit"):
                verdict += " - untested on AMD (its batched prompt path is NVIDIA-only)"
            if hip and d.get("repo"):                  # the ready-made NVFP4 packs: no AMD kernels at all
                verdict = "NVIDIA only (the AMD engine has no NVFP4 kernels)"
            else:
                any_fits = any_fits or not verdict.startswith("does not fit")
            say(f"  {m:8s} needs ~{d['ram_gb']} GB RAM: {verdict}")
        say(f"  (and {sum(1 for d in MODELS.values() if d.get('more'))} more files of Qwen3.6-35B-A3B, KAT-Coder and Ornith, "
            "listed with their model in step 2)")
        if qwen36_recommended(ram) and any_fits:
            say(f"\nNo Qwen3.8-Flash-Next size fits {ram:.0f} GB of RAM well: setup suggests Qwen3.6-35B-A3B "
                f"{size_of(qwen36_size(ram))} (--family qwen36).")
        if not any_fits:
            # #977: every size says "does not fit", so the verdict says so too (and the exit code, for scripts). It only
            # reports: --model NAME --yes still installs one anyway.
            say(f"\nThis PC cannot run Momoe yet: no model size fits {ram:.0f} GB of RAM (the smallest needs about "
                f"{need} GB). --model NAME --yes installs one anyway, slowly.")
            return 1
        say("\nThis PC can run Momoe. Run it again without --check to install.")
        return 0

    # ---- 2. the questions
    step(2, "your choices")
    fams = menu_families(hip)
    if a.family:
        family = a.family
    else:
        rec_fam = STRIX_HALO_FAMILY if strix_halo_recommends(gpu, ram) and STRIX_HALO_FAMILY in fams else fams[0]
        if rec_fam == fams[0] and qwen36_recommended(ram) and "qwen36" in fams:
            rec_fam = "qwen36"                         # no Flash-Next size fits this RAM: the smaller model
        for i, f in enumerate(fams, 1):
            d = FAMILIES[f]
            here = {m: on_this_pc(f, m, a.models_dir) for m in MODELS if f in MODELS[m].get("families", ("qwen", "swift"))}
            here = [f"{size_of(m)} {w}" for m, w in here.items() if w]
            say(f"  {i}) {d['title']:20s} {d['by']} - {d['about']}" + ("   [experimental]" if d.get("experimental") else "")
                + (f"   [on this PC: {', '.join(here)}]" if here else "")
                + ((f"   (recommended for {ram:.0f} GB of RAM: {size_of(qwen36_size(ram))})" if f == "qwen36" else
                    f"   (recommended for Strix Halo: {STRIX_HALO_MODEL})") if f == rec_fam and rec_fam != fams[0]
                   else ""))
        extra = [] if hip else [f for f in GGML_FAMILIES if f not in MULTI_FILE_FAMILIES]   # Momoe's ggml engine: NVIDIA
        for i, f in enumerate(extra, len(fams) + 1):
            d = GGML_FAMILIES[f]
            say(f"  {i}) {d['title']:20s} {d['by']} - {d['about']}   [Momoe's ggml engine]")
        big = [] if hip else list(MULTI_FILE_FAMILIES) + list(INKLING_FAMILIES)   # their own engines, NVIDIA cards
        for i, f in enumerate(big, len(fams) + len(extra) + 1):
            d = {**MULTI_FILE_FAMILIES, **INKLING_FAMILIES}[f]
            say(f"  {i}) {d['title']:20s} {d['by']} - {d['about']}   [new]")
        pick = int(ask("Which model?", [str(i) for i in range(1, len(fams) + len(extra) + len(big) + 1)],
                       str(fams.index(rec_fam) + 1), a.yes))
        if pick > len(fams) + len(extra):
            fam_big = big[pick - len(fams) - len(extra) - 1]
            if fam_big in INKLING_FAMILIES:
                return install_inkling(a, data, fam_big, gpu, hip, chosen, port, ram)
            return install_dsv41(a, data, fam_big, gpu, hip, chosen, port, ram)
        if pick > len(fams):
            return momoe_setup(a, data, port, extra[pick - len(fams) - 1])
        family = fams[pick - 1]
    fam = FAMILIES[family]
    if getattr(a, "draft", None) and not getattr(a, "gguf", None):   # (Strata's engine drafts with its MTP layer as its pack is made)
        warn(f"--draft {a.draft}: {fam['title']} runs on Strata's engine here, which always drafts; --draft is for "
             "Momoe's ggml engine (a Mac, the DGX Spark, the other families)")
    if fam.get("ready") and hip:
        # not a risk the user could take: the HIP engine has no NVFP4 expert kernels at all, so it would not start
        fail(f"{fam['title']} runs on NVIDIA cards only: the AMD engine has no NVFP4 kernels",
             "UD-IQ4_XS is about the same size and runs on AMD: --family unsloth --model UD-IQ4_XS")
    if fam.get("ready") and a.gguf_dir:
        warn(f"--gguf-dir does not apply to {fam['title']}: its files are ready-made packs, not GGUF shards")
        a.gguf_dir = None
    ok(f"model: {fam['title']}")
    if small_family(family) and 0 < gpu["vram_gb"] < SMALL_MODEL_VRAM_GB:
        warn(small_model_vram_note(gpu["vram_gb"]))
    if fam.get("license"):
        say(f"  Its license: {fam['license']}")
    say()
    names = [m for m in MODELS if family in MODELS[m].get("families", ("qwen", "swift"))]
    names.sort(key=lambda m: bool(MODELS[m].get("experimental")))   # an experimental size last, never the default
    if a.model:                                        # a size name: this family's file of that size (model_key)
        a.model = model_key(family, a.model) or a.model
    if a.model and a.model not in names:
        # #444: say which family has that size, and (with --gguf-dir) which files Strata can run at all
        elsewhere_fams = [f for f in FAMILIES if model_key(f, a.model)]
        fail(f"{fam['title']} has no {a.model} model file", "choose one of: " + ", ".join(map(size_of, names))
             + (f" (or {a.model}: " + ", ".join(f"--family {f} --model {a.model}" for f in elsewhere_fams) + ")"
                if elsewhere_fams else "")
             + (f".\n       {SUPPORTED_GGUFS}" if a.gguf_dir else ""))
    installed = installed_size(family, names, have)
    for i, m in enumerate(names, 1):
        d = MODELS[m]
        fit = "" if ram >= d["ram_gb"] else f"   <- needs {d['ram_gb']} GB RAM, you have {ram:.0f}"
        here = on_this_pc(family, m, a.models_dir)
        here = f"   [{here}]" if here else ""
        if d.get("budget"):
            keeps = (f"~{resident_budget_gib(m, ram)} GB" if unsloth_budget(m, ram, gpu, a.resident_budget_gib)
                     else "all")
            say(f"  {i}) {size_of(m)}{size_tag(family, m, installed)} {d['about']}; download {d['download_gb']:.0f} GB, "
                f"keeps {keeps} of its {d['arena_gb']:.0f} GB of experts in RAM{fit}{here}")
            continue
        if low_ram_needed(m, ram) and low_ram_fits(m, ram, low_ram_vram(gpu)) and a.low_ram != "off":
            fit = (f"   <- fits in the low-RAM mode (the GPU holds ~{100 * low_ram_gpu_share(m, low_ram_vram(gpu)):.0f}%, "
                   + ("the rest in RAM)" if low_ram_resident(m, ram, low_ram_vram(gpu)) else "the rest from the SSD)"))
        say(f"  {i}) {size_of(m):8s}{size_tag(family, m, installed)} {d['about']}; download {d['download_gb']:.0f} GB, "
            f"uses ~{d['arena_gb']:.0f} GB of RAM{fit}{here}")
    # the size installed before (a re-run keeps it), else the recommendation: the biggest size whose experts fit the RAM
    # for the Qwen3.6 family (small_size), upstream's rule for the others (recommended_size)
    rec = str(names.index(installed or (small_size(family, ram, gpu["vram_gb"]) if small_family(family)
                                        else recommended_size(family, names, ram))) + 1)
    model = a.model or names[int(ask("Which size?", [str(i) for i in range(1, len(names) + 1)], rec, a.yes)) - 1]
    budget, q4_split = None, False
    in_budget = bool(MODELS[model].get("budget")) and unsloth_budget(model, ram, gpu, a.resident_budget_gib)
    if hip and fam.get("nvidia_only"):
        # Qwen3.6-35B-A3B: the HIP engine compiles, but its batched prompt path is NVIDIA-only (sm_75+) - on AMD the
        # prompt is read through the slower decode windows - and it has not been run on AMD.  Checked before the
        # download; asked (default no), --family/--model with --yes goes on (the owner's rule)
        confirm_risk(f"{fam['title']} has not been run on AMD cards yet: its batched prompt path is NVIDIA-only, so on "
                     f"{gpu_name(gpu)} prompts are read through the slower decode path, and it may not work at all",
                     bool(a.model or a.family), a.yes, f"{fam['title']} is untested on AMD",
                     f"use an NVIDIA card, or --family {family} --model {size_of(model)} --yes to try it on AMD "
                     "anyway", "  Try it anyway?")
        warn(f"installing {fam['title']} {size_of(model)} on an AMD card, as you chose (untested: please report how "
             "it runs)")
    if not hip and fam.get("nvidia_only") and str(gpu.get("arch", "")).isdigit() and \
            int(gpu["arch"]) < CUDA13_MIN_ARCH:
        # Pascal / Volta (the experimental CUDA 12 engine): the batched prompt path needs sm_75, so the engine reads
        # every prompt through the decode windows, and the model has not been run on these cards.  Before the download
        confirm_risk(f"{fam['title']} has not been run on {gpu_name(gpu)} (sm_{gpu['arch']}): its batched prompt path "
                     "needs an RTX 20 or newer (sm_75), so prompts are read through the slower decode path (on an RTX 4070 Ti "
                     "made to take it: ~90 tokens/s, an 8K-token prompt in 1.5 minutes; slower on this card)", bool(a.model or a.family), a.yes,
                     f"{fam['title']} is untested below sm_75",
                     f"use Qwen3.8-Flash-Next on this card, or --family {family} --model {size_of(model)} --yes to try "
                     "it anyway", "  Try it anyway?")
        warn(f"installing {fam['title']} {size_of(model)} on {gpu_name(gpu)}, as you chose (untested: please report "
             "how it runs)")
    if fam.get("two_gpus_opt_in") and (multi or helper is not None) and not a.gpus:
        # (the cards came from the question or its default, not from --gpus)
        say(f"  {fam['title']}: {QWEN36_TWO_GPUS}. Using {gpu_name(gpu)}; for both: --gpus "
            + ",".join(str(i) for i in sel[:2]) + " (layer split) or --gpus " + ",".join(str(i) for i in sel[:2])
            + " --helper-tier")
        helper = None
        multi, sel, chosen = [], [gpu["index"]], [gpu]
    if fam.get("one_gpu") and multi:
        # like UD-Q4_K_XL's RAM budget: the engine has no layer split for this model yet, so one card runs it
        warn(f"{fam['title']} runs on one GPU for now (the engine has no layer split for it yet): using "
             f"{gpu_name(gpu)} only" + (" - --gpus is not used" if a.gpus else ""))
        multi, sel, chosen = [], [gpu["index"]], [gpu]
    if MODELS[model].get("budget"):
        # Unsloth's files: every expert in RAM where they fit with UNSLOTH_RESIDENT_BESIDE_GB beside them (Phase 2,
        # unsloth_budget), as ISTA's.  Else a RAM budget of experts, the rest from the GGUF on the SSD - not the low-RAM
        # mode (no experts.bin: it would be another 77 GB on the disk), and one GPU (the budget mode had no layer split)
        # unless the RAM holds the GGUFs and 24 GB more: then several, without the budget, if asked for (#498).  #642:
        # from RESIDENT_SPLIT_ENGINE several GPUs, when asked for, keep the budget (unsloth_together)
        if MODELS[model].get("experimental"):
            warn(f"{model} is EXPERIMENTAL (docs/UNSLOTH_Q4.md)" + (
                 ": most of its experts are read from the SSD while it answers, so it is several times slower than the "
                 "2-3-bit models" if in_budget else "") + "; quality checked against llama.cpp")
        if hip and MODELS[model].get("nvidia_only"):
            # #429 (jkuepker): checked before the 111 GB download.  The HIP engine has no prompt kernels for its
            # Q4_K / Q5_K experts (STRATA_MMQ_KQUANTS is CUDA-only) and it has not been run on AMD: asked, not refused
            confirm_risk(f"{model} has not been run on AMD cards yet: its prompt kernels are NVIDIA-only, so on "
                         f"{gpu_name(gpu)} long prompts read much more slowly, and it may not work at all",
                         bool(a.model), a.yes, f"{model} is NVIDIA-only so far", "choose one of the 2-3-bit models, "
                         f"or --model {model} --yes to try it on AMD anyway", "  Try it anyway?")
            warn(f"installing {model} on an AMD card, as you chose (please report how it runs)")
        if ram < MODELS[model]["ram_gb"]:
            have = resident_budget_gib(model, ram)
            total = int(MODELS[model]["arena_gb"] / 1.073741824)
            confirm_risk(f"{model} needs {MODELS[model]['ram_gb']} GB of RAM or more; this PC has {ram:.0f} GB: "
                         f"it would keep {have} GiB of its {total} GiB of experts in RAM and read the other "
                         f"{total - have} GiB from the SSD while it answers (single-digit tokens/s on most SSDs), and "
                         "it may run out of RAM", bool(a.model), a.yes,
                         f"{model} needs {MODELS[model]['ram_gb']} GB of RAM or more; this PC has {ram:.0f} GB",
                         f"choose a smaller size, or --model {model} --yes to install it anyway", "  Install it anyway?")
            warn(f"installing {model} with {ram:.0f} GB of RAM, as you chose")
        if in_budget:
            budget = budget_choice(model, ram, a.resident_budget_gib)
            if multi and not unsloth_together(a, model, ram, gpu, chosen):
                multi, sel, chosen = [], [gpu["index"]], [gpu]
            q4_split = bool(multi) and not resident_split()   # #498: on several GPUs without the RAM budget (#642: kept)
            if not q4_split:
                ok(f"RAM budget: {budget:g} GiB of {model}'s experts in RAM, the rest read from the model files on the SSD")
        else:
            ok(f"all {MODELS[model]['arena_gb']:.0f} GB of {model}'s experts in RAM (they and "
               f"{UNSLOTH_RESIDENT_BESIDE_GB} GiB more fit this PC's {ram:.0f} GB; --resident-budget-gib N keeps only "
               "N GiB of them)")
        if a.low_ram not in ("auto", "off"):
            warn(f"--low-ram {a.low_ram} does not apply to {model}: it always reads part of its experts from the files")
    elif a.resident_budget_gib is not None:
        warn(f"--resident-budget-gib is for UD-Q4_K_XL and UD-IQ4_XS: {model} keeps all of its experts in RAM or in "
             "the low-RAM mode")
    low_ram = low_ram_wanted(model, ram, a.low_ram)
    # #642: the engines from RESIDENT_SPLIT_ENGINE run the low-RAM mode on the chosen cards as on one (decided below)
    if low_ram and multi and not resident_split() and not low_ram_together(a, model, ram, gpu, chosen):
        multi, sel, chosen = [], [gpu["index"]], [gpu]
    # (the low-RAM mode's variant is decided once the context is known, below; on several GPUs it is the mapped one
    # before RESIDENT_SPLIT_ENGINE, #642)
    if not low_ram and budget is None and ram < MODELS[model]["ram_gb"] - 4:
        confirm_paging(model, ram, a.low_ram, a.yes, bool(a.model))
    ok(f"size: {size_of(model)}")
    tag = fam["tag"] + size_of(model)                  # names of the pack, config and start script
    small = min(x["vram_gb"] for x in chosen)         # each card keeps its layers' KV of the whole context
    rec_ctx = 32768 if small < 14 else 65536 if small < 20 else 131072
    if budget is not None:                             # UD-Q4_K_XL: every GB of KV is a GB fewer of cached experts
        rec_ctx = 8192 if small < 14 else 32768
    # #406: the RAM rule is part of the recommendation (the smaller of the two), no longer a cap over the user's choice
    rec_ctx = min(rec_ctx, ram_ctx(model, ram, low_ram))
    if small_family(family) and small < SMALL_MODEL_VRAM_GB:
        rec_ctx = min(rec_ctx, 8192)                   # a 4 GB card: the 8K context is what can start (measured)
    if a.context:
        ctx = a.context
    else:
        say()
        say("  Context length = how much text the model can see at once (your chat, files, tool output).")
        say("  Longer needs more VRAM for it, so fewer experts fit on the GPU:")
        for i, c in enumerate(CONTEXTS, 1):
            need_c = ctx_ram_need(model, c, low_ram)
            note = ("   (recommended for your GPU)" if c == rec_ctx else "") + \
                   ("   (experimental: setup adds rope scaling)" if c > 262144 else "") + \
                   (f"   (needs ~{need_c:.0f} GB RAM, this PC has {ram:.0f}: may run out of memory)"
                    if c > 131072 and need_c is not None and need_c > ram else "")
            say(f"  {i}) {c // 1024}K tokens{note}")
        ctx = CONTEXTS[int(ask("Context?", [str(i) for i in range(1, len(CONTEXTS) + 1)],
                               str(CONTEXTS.index(rec_ctx) + 1), a.yes)) - 1]
    # #406 #364: a context past the RAM rule (an explicit --context, a pick in the list, or the earlier install's) is
    # kept, with what it risks.  It used to become 128K: users ran 256K fine where setup's estimate said no.
    need_gb = ctx_ram_need(model, ctx, low_ram)
    if need_gb is not None and ram < need_gb and ctx > 131072:
        warn(f"{ctx // 1024}K with {model} needs ~{need_gb:.0f} GB of RAM by setup's estimate "
             f"({MODELS[model]['arena_gb']:.0f} GB of experts + the context + room for the rest); this PC has "
             f"{ram:.0f}. Kept as you chose: it may be slower or run out of RAM under load. {rec_ctx // 1024}K is the "
             "recommended size.")
    scaling = a.rope_scaling
    if ctx > 262144 and scaling is None and not a.yes:
        # the interactive path: one question, yarn preselected (llama.cpp's extension method, recall-tested
        # here at 512K).  With --yes nothing prints: resolve_rope takes yarn below and the ok() line says so.
        say()
        say(f"  A {ctx // 1024}K context runs the model past its trained 262,144 positions: the rotary angles")
        say("  get rescaled (llama.cpp's RoPE extension). yarn keeps the trained angles on the high-frequency")
        say("  pairs and corrects the magnitudes; linear shrinks every angle. Override any time with")
        say("  --rope-scaling.")
        scaling = ask("RoPE extension method?", ["yarn", "linear"], "yarn", a.yes)
    try:
        scaling, rope_scale = resolve_rope(ctx, scaling, a.rope_scale)
    except ValueError as e:
        fail(str(e))
    if scaling is not None:
        origin = ("final context / trained 262144; override with --rope-scale" if a.rope_scale is None
                  else "as requested")
        ok(f"rope scaling: {scaling}, factor {rope_scale:g} ({origin})")
    ok(f"context: {ctx} tokens")
    # the KV cache (the model's memory of the conversation): 8-bit, or 4-bit after a Hadamard rotation (PR #21)
    kv = "fp16" if ctx <= 8192 else (a.kv or "int8")
    if ctx > 8192 and not a.kv and not a.yes:
        say()
        say("  KV cache precision (the model's memory of the conversation):")
        say("  1) 8-bit   (recommended: what every published number was measured with)")
        say("  2) 4-bit   half the memory (about 4% faster at 128K), but measurably less precise on long")
        say("             documents; long-context lookups (needle tests) still pass")
        kv = ["int8", "q4_0"][int(ask("KV cache?", ["1", "2"], "1", a.yes)) - 1]
    if ctx > 8192:
        ok(f"KV cache: {'8-bit' if kv == 'int8' else '4-bit (Hadamard-rotated)'}")
    if MODELS[model].get("vision", fam.get("vision")) is False:     # UD-IQ4_XS: images, unlike UD-Q4_K_XL
        vision = "none"
        if a.vision not in (None, "no", "none"):
            warn(f"images are not available with {model} yet: off")
    elif hip:
        # MODEL-UPDATE: Unsloth's files on AMD (Linux) read images with the CPU encoder by default where their experts
        # all stay in RAM (it takes no VRAM; measured on an R9700 with UD-Q4_K_XL and UD-Q5_K_XL, docs/QUANTS.md)
        # (Momoe: images are off unless asked for, on every engine - not Strata's on-by-default for Unsloth's files)
        vision = hip_vision(a.vision)
    elif a.vision:
        vision = ({"yes": "gpu"}.get(a.vision, a.vision) if small_family(family) else flash_vision_encoder(a.vision, gpu)) \
            if a.vision != "no" else "none"
        vision = "none" if vision in ("no", "none") else vision
    else:
        small = 0 < float(gpu.get("vram_gb") or 0.0) < IMAGES_GPU_ENCODER_MIN_VRAM_GB
        say()
        say("  Images: the model can also read pictures (screenshots, photos, scanned pages). This adds a 0.9 GB")
        if small_family(family):                         # Qwen3.6 and its fine-tunes: the GPU encoder, as before
            room = (VISION_GPU_QWEN36_MIB + VISION["gpu"]["reserve_mib"]) / 1024
            say(f"  download and keeps ~{room:.1f} GB of VRAM free for the image encoder, so text is a few % slower.")
        elif small:
            say("  download. On a card under 24 GB the encoder runs on the CPU (a few seconds per picture, nothing taken")
            say("  from the GPU, pictures read at up to 300 tokens; --vision-tokens 1024 for more detail): the GPU")
            say("  encoder keeps ~1.4 GB of VRAM free, which costs 3-5% of text speed on 16 GB cards (measured) and")
            say("  more on some PCs. --vision gpu if you want pictures in under a second.")
        else:
            say("  download and keeps ~1.4 GB of VRAM free for the image encoder, so text is a few % slower.")
        # Momoe: off by default for every model and card, as on its ggml engine (Strata: on for Unsloth's files on a
        # card with room for the encoder, 16 GB and more - unsloth_images_default)
        default = "n"
        yes = "gpu" if small_family(family) else flash_vision_encoder("yes", gpu)
        vision = yes if ask("Do you want images?", ["y", "n"], default, a.yes) == "y" else "none"
    ok("images: " + {"none": "off", "gpu": "on", "cpu": "on (encoder on the CPU)"}[vision])
    if vision != "none" and MODELS[model].get("vision_untested"):
        warn(f"images with {model} are untested: users report them working, but we have not run this file with "
             "images (#967); tell us if the answers look wrong")
    # The low-RAM mode's two variants.  resident: the experts the GPU's cache does not hold (and, as far as RAM allows,
    # the ones the prompt path borrows cache room from) are copied from the pack's experts.bin into RAM once, so
    # nothing is read from the SSD while it answers (engine 0.1.30, --resident-experts; the engine falls back to mmap
    # with a warning when they do not fit the RAM it finds free).  mmap: they are read through the OS file cache.
    # The GPU's share: its VRAM less the dense weights and buffers, this context's KV cache and the image encoder's room.
    resident = False
    if low_ram and not fam.get("ready"):               # NVFP4's packs: the RAM-budget mode instead (step 7)
        arena = MODELS[model]["arena_gb"]
        vram = low_ram_vram(gpu) - (VISION[vision]["reserve_mib"] / 1024 if vision != "none" else 0)
        with_mtp = getattr(a, "mtp", None) != "off"     # the draft layer's ~1 GB comes out of the expert cache (Momoe: always on)
        share = low_ram_gpu_share(model, vram, ctx, kv, with_mtp)
        rest = arena - low_ram_gpu_gb(model, vram, ctx, kv, with_mtp)
        resident = a.low_ram == "resident" or (a.low_ram != "mmap" and low_ram_resident(model, ram, vram, ctx, kv, with_mtp))
        if multi:      # every chosen card's share (the image encoder on the main one); #364 #384: the mapped variant
            held = min(arena, low_ram_gpu_gb(model, vram, ctx, kv, with_mtp) +
                       sum(low_ram_gpu_gb(model, low_ram_vram(x), ctx, kv, with_mtp) for x in chosen[1:]))
            share, rest = held / arena, arena - held
            # #642: the resident variant on a split, by the same rule as on one card - what no card holds fits the RAM
            resident = resident_split() and (a.low_ram == "resident" or
                                             (a.low_ram != "mmap" and ram >= rest + LOW_RAM_HEADROOM_GB))
            if resident:
                ok(f"low-RAM mode on {len(chosen)} GPUs: they hold ~{100 * share:.0f}% of {model}'s experts "
                   f"({arena:.0f} GB) and the other ~{rest:.0f} GB stay in RAM ({ram:.0f} GB), read once from a copy "
                   "in the model folder")
            else:
                ok(f"low-RAM mode on {len(chosen)} GPUs: {model}'s experts ({arena:.0f} GB) are read from the model "
                   f"folder through the OS file cache instead of a copy in RAM ({ram:.0f} GB); the GPUs hold "
                   f"~{100 * share:.0f}% of them")
                if share < 0.6:
                    warn("most of the experts are read from the SSD while it answers: expect it to be much slower "
                         "than with enough RAM (a faster SSD and a smaller size help)")
        elif resident:
            ok(f"low-RAM mode: the GPU holds ~{100 * share:.0f}% of {model}'s experts ({arena:.0f} GB) and the other "
               f"~{rest:.0f} GB stay in RAM ({ram:.0f} GB), read once from a copy in the model folder")
        else:
            ok(f"low-RAM mode: {model}'s experts ({arena:.0f} GB) are read from the model folder through the OS file "
               f"cache instead of a copy in RAM ({ram:.0f} GB); the GPU holds ~{100 * share:.0f}% of them")
            if share < 0.6:
                warn("most of the experts are read from the SSD while it answers: expect it to be much slower than "
                     "with enough RAM (a faster SSD and a smaller size help)")
    # EXPERIMENTAL: the experimental-speed-projection control vector (data/experimental-speed-projection), off unless
    # chosen here; with it loaded, the web app and the API switch it off per request
    esp = None
    esp_choice = (a.experimental_speed_projection or "").strip()
    if family in ("qwen", "coder"):                   # the Coder: the same model's residual stream
        if not esp_choice:
            say()
            say("  EXPERIMENTAL - speed projection: a small control vector applied while the model runs (layers 4-44).")
            say("  It changes how the model answers: its package describes it as a refusal-direction projection (the")
            say("  model declines far fewer requests). Off unless you choose it; when on, the web app can switch it off")
            say("  per chat. Details: data/experimental-speed-projection/README.md")
            esp_choice = "on" if ask("Turn on the experimental speed projection?", ["y", "n"], "n", a.yes) == "y" else "off"
        if esp_choice.lower() not in ("off", "no", "n", "0"):
            esp = ESP_VECTOR if esp_choice.lower() in ("on", "yes", "y", "1") else Path(esp_choice).expanduser().resolve()
            if not esp.is_file():
                fail(f"the experimental speed projection's vector is missing: {esp}")
        ok("experimental speed projection: " + ("ON (experimental)" if esp else "off"))
    elif esp_choice.lower() not in ("", "off", "no", "n", "0"):
        warn("the experimental speed projection is made for the original Qwen3.8-Flash-Next, not Swift 1.5: left off"
             if family == "swift" else f"the experimental speed projection is not tested with {model}: left off")
    ready = bool(fam.get("ready"))                     # NVFP4: ready-made packs (NVFP4_REPOS), no GGUF shards
    if ready:
        models_dir = Path(a.models_dir)
        for r in elsewhere:                            # already downloaded and checked in a Strata folder elsewhere
            if all(ready_verified(ready_where(r / "models", f), f[5]) for f in ready_files(model)):
                models_dir = r / "models"
                ok(f"model files found in {models_dir}")
                break
        shards = [ready_where(models_dir, f) for f in ready_files(model)]
    else:
        models_dir = Path(a.gguf_dir) if a.gguf_dir else Path(a.models_dir) / tag
        shards = gguf_dir_shards(models_dir, fam, model) if a.gguf_dir else \
            [models_dir / model_file(fam, model, i) for i in range(1, model_shards(fam, model) + 1)]
    problem = gguf_dir_problem(models_dir, shards[0], fam, model) if a.gguf_dir else None
    if problem:                                        # #444: files Strata cannot run, or another choice's files
        fail(*problem)
    if not ready and not a.gguf_dir and not all(sh.exists() and done(sh) for sh in shards):
        for r in elsewhere:                            # already downloaded in a Strata folder on another drive
            cand = [r / "models" / tag / sh.name for sh in shards]
            if all(c.exists() and done(c) for c in cand):
                models_dir, shards = cand[0].parent, cand
                ok(f"model files found in {models_dir}")
                break
    for s in ([] if ready else shards):                # #173: a whole file copied in by hand has no finish mark
        if s.exists() and not done(s) and whole_shard(s):
            try:
                mark(s, "whole (checked against its own tensor directory)")
            except OSError as e:                       # a read-only folder (--gguf-dir on a share): the file is still whole
                warn(f"{s.name} is whole but its finish mark cannot be written ({e})")
    have_model = all(ready_verified(ready_where(models_dir, f), f[5]) for f in ready_files(model)) if ready else \
        all(s.exists() and (done(s) or a.gguf_dir) for s in shards)
    # #425 (jctaborda): a download that resumes needs room only for what is still missing - the finished shards and
    # the .part files already on the disk count
    on_disk = sum(f.stat().st_size for s in shards for f in (s, s.with_name(s.name + ".part")) if f.is_file()) / 1e9
    to_fetch = 0 if a.gguf_dir or have_model else max(MODELS[model]["download_gb"] - on_disk, 0)
    # count only what step 6 will still write: a pack whose experts.bin is already there (the AVX-512 Q2_0
    # conversion, or the low-RAM mode's copy) and an existing MTP draft layer need no new room
    pack_now = find_in(roots, f"packs/{tag.lower()}") or data / "packs" / tag.lower()
    pack_bin = ready or ((pack_now / "experts.bin").exists() and (pack_now / "index.txt").exists())   # ready: in the download
    mtp_have = find_in(roots, "mtp/rt/experts.bin") is not None
    q2_avx = model == "Q2_0" and avx512 and family == "qwen"
    own_mtp = bool(fam.get("own_mtp"))                # Qwen3.6: the draft layer is in the model file, nothing fetched
    margin = 1 if own_mtp or fam.get("no_draft") else 2 if mtp_have else 8   # working room: a guess, not bytes written
    real = to_fetch + \
        (40 if q2_avx and not pack_bin else 0) + (1 if vision != "none" else 0) + \
        (MODELS[model]["arena_gb"] + 1 if low_ram and not q2_avx and not pack_bin else 0)
    need = real + margin
    free_now = free_gb(models_dir)
    if free_now < real:
        fail(f"not enough free disk space in {models_dir}: need ~{real:.0f} GB, {free_now:.0f} GB free" +
             (f" ({on_disk:.0f} GB of the model is already there)" if on_disk >= 1 and not have_model else ""),
             "use --models-dir on a bigger drive")
    if free_now < need:
        warn(f"little free disk space in {models_dir}: {free_now:.0f} GB free for about {real:.0f} GB of files. "
             "Setup goes on and should fit; free up space if it stops")

    # ---- 3. python packages
    step(3, "Python packages")
    pip_install(requirement_lines() if REQUIREMENTS.exists() else PY_PACKAGES,
                "numpy, jinja2, regex, pyyaml, tqdm, requests, cmake, ninja, pillow, psutil")

    # ---- 4. the engine
    step(4, "the Momoe engine")
    llama = get_llama_cpp()
    ok(f"llama.cpp {LLAMA_CPP_COMMIT[:7]} (gguf-py, ggml, mtmd)")
    more = own_mtp and bool(MODELS[model].get("more"))
    eng = build_engine_hip(gpu, llama, vision, more=more) if hip else \
        build_engine(gpu, vision, a.yes, llama, toolkit=cuda_tk, more=more)
    meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
    lib_dirs = meta.get("lib_dirs") or meta.get("cuda_dirs") or cuda_lib_dirs(cuda_tk)
    engine_ver = tuple(int(x) for x in str(meta.get("version", "0")).split(".")[:4] if x.isdigit())
    need_engine = MODELS[model].get("engine", UNSLOTH_ENGINE)
    if MODELS[model].get("budget") and engine_ver < need_engine:   # checked before the 94-188 GB download   # checked before the 15-111 GB download
        fail(f"{model} needs engine {'.'.join(map(str, need_engine))} or newer; this one is {meta.get('version')}",
             "update Momoe (or compile the engine with --build) and run setup again")
    if own_mtp and not engine_runs_small(eng):          # e.g. --build of an older checkout; checked before the download
        fail(f"{fam['title']} {size_of(model)} needs an engine with the qwen35moe support (Momoe "
             f"{'.'.join(map(str, QWEN36_ENGINE))} source or newer); this one ({meta.get('version')}) has none",
             "update Momoe and run setup again with --build")
    if own_mtp and not engine_runs_model(eng, model):
        fail(f"{fam['title']} {size_of(model)} needs an engine with the expert formats added for it "
             f"(docs/QWEN35MOE_GGUFS.md); this one ({meta.get('version')}) has none",
             "use a Momoe checkout of the qwen35moe-more-models branch and run setup again with --build")
    ok(f"engine: {eng / EXE}")

    # ---- 5. the model files
    step(5, f"downloading {fam['title']} {size_of(model)}")
    if not a.gguf_dir:
        missing = [s.name for s in shards if not (s.exists() and done(s))]
        if missing:                                    # #495: files downloaded by hand go here, or --gguf-dir
            say(f"  The model files go in {models_dir}")
            say(f"  Files you already have: put them here with their original names ({', '.join(missing)}), or use "
                "--gguf-dir <their folder>.")
            if model_source() == "modelscope":
                say(f"  Downloading from ModelScope ({ms_endpoint()}); --source huggingface downloads from Hugging Face")
                warn("ModelScope serves the repositories' current files, not the pinned revisions: each file is checked "
                     "against the SHA-256 ModelScope itself publishes (self-attested); the MTP tensors against the "
                     "pinned checkpoint's own hashes")
            elif hf_endpoint() != HF_DEFAULT:
                say(f"  Downloading from {hf_endpoint()} (HF_ENDPOINT)")
        for s in shards:
            if s.exists() and done(s):
                ok(f"{s.name} already downloaded")
                continue
            # the original's shard 2 is the same file for all its sizes and the Coder: reuse one that is already here
            other = [p for p in Path(a.models_dir).glob("*/Qwen3.8-Flash-Next-GSQ-RCO-*-00002-of-00002.gguf") if done(p)]
            if family in ("qwen", "coder") and s.name.endswith("00002-of-00002.gguf") and other and not s.exists():
                try:
                    os.link(other[0], s)
                    mark(s)
                    ok(f"{s.name} shared with {other[0].parent.name} (identical file)")
                    continue
                except OSError:
                    pass
            download(model_url_base(fam, model) + s.name, s,
                     pin=tuple(fam["sha256"][s.name]) if s.name in fam.get("sha256", {}) else None)
    check_shards(shards)
    for s in shards:                                   # the Unsloth files: pinned sizes and SHA-256
        if s.name in fam.get("sha256", {}):
            verify_sha256(s, *fam["sha256"][s.name], own=bool(a.gguf_dir))
    ok("model files present")
    mmproj = OWN_FILES.get(fam["mmproj"]) or Path(a.models_dir) / (fam["mmproj"] or "none")
    if fam["mmproj"] and not mmproj.exists():
        mmproj = find_in(roots, f"models/{fam['mmproj']}") or mmproj
    if vision != "none":
        if fam["mmproj"] in OWN_FILES:                 # --mmproj FILE: the person's own, used where it is
            pass
        elif not mmproj.exists() and a.gguf_dir and (Path(a.gguf_dir) / fam["mmproj"]).exists():
            mmproj = Path(a.gguf_dir) / fam["mmproj"]
        else:
            download(fam["mmproj_hf"] + fam["mmproj"], mmproj, "vision encoder")
        if fam.get("mmproj_sha256"):                   # the NVFP4 family pins it by size and SHA-256 too
            verify_sha256(mmproj, *fam["mmproj_sha256"])
        ok(f"vision encoder: {mmproj}")
        if vision == "cpu" and "BF16" in mmproj.name:       # a tip only (recommend, never force; #625)
            say("       tip: on the CPU a Q8_0 copy of this encoder is a third smaller and about as exact (embedding "
                "cosine 0.999 vs BF16); see 'A Q8_0 encoder' in docs/DETAILS.md")

    # ---- 6. the pack and the MTP draft layer
    step(6, "preparing the model for Momoe")
    pack = find_in(roots, f"packs/{tag.lower()}") or data / "packs" / tag.lower()
    env = dict(os.environ, STRATA_GGUF_PY=str(llama / "gguf-py"))
    if ready:                                          # the downloaded pack folder is the pack, experts.bin included
        pack = ready_paths(model, models_dir)["pack"]
    elif model == "Q2_0" and avx512 and family == "qwen":
        # the Q2_0 experts repacked for the AVX-512 kernel (the measured speed): a one-time ~40 GB conversion
        if not (pack / "index.txt").exists() or not (pack / "experts.bin").exists():   # index.txt is written last
            say("  Converting the Q2_0 experts for the AVX-512 kernel (one time, ~40 GB written, 2-5 min) ...")
            run([sys.executable, str(ROOT / "tools" / "strata_pack.py"), "build", "--gguf", str(shards[0]),
                 "--out", str(pack), "--skip-hash", "--force"], env=env)   # --force: #634 refuses an occupied pack
            run([sys.executable, str(ROOT / "tools" / "pack_index.py"), "--pack", str(pack)], env=env)
        if not (pack / "tokenizer" / "vocab.json").exists():
            run([sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"), "--gguf", str(shards[0]),
                 "--out", str(pack)], env=env)   # writes <pack>/tokenizer/
    elif not (pack / "native_experts.txt").exists() or not (pack / "tokenizer" / "vocab.json").exists():
        # every tensor as the GGUF stores it; the experts are read from the GGUF at start (seconds to build)
        # (UD-Q4_K_XL: --compat-bf16 - its Q8_0 hyper-connection projections become BF16, the form the engine reads)
        run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(shards[0]), "--out", str(pack),
             *fam.get("pack_args", [])], env=env)
    if low_ram and not ready and not (pack / "experts.bin").exists():
        say(f"  Writing the experts into one file for the low-RAM mode (one time, {MODELS[model]['arena_gb']:.0f} GB) ...")
        run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(shards[0]), "--out", str(pack),
             "--experts-bin", *fam.get("pack_args", [])], env=env)       # #3193: Gyro needs --compat-bf16 here too
    ok(f"model prepared: {pack}")
    mtp = (find_in(roots, "mtp/rt/experts.bin") or data / "mtp/rt/experts.bin").parent.parent
    rt = mtp / "rt"
    # a setup run again without --draft-vocab keeps the subset this model's config chose before (cyrillic, fr, en)
    own_cfg = config_path_for(a.config_name, tag)    # the config this setup writes (asked below unless given)
    draft_vocab = a.draft_vocab or saved_draft_vocab(own_cfg)
    if fam.get("no_draft"):                            # --gguf without a draft layer (byo_prepare): nothing fetched
        rt = None
        ok("drafting: off")
    elif own_mtp:
        # Qwen3.6-35B-A3B: the draft layer is the model file's own MTP block (blk.40, "nextn") - nothing is fetched
        # or converted; --mtp names the model file and --mtp-draft-vocab the shipped token subset (the same
        # tokenizer as Flash-Next's, so data/'s subsets apply)
        rt = shards[0]
        ok(f"MTP draft layer: the model file's own ({shards[0].name})")
    elif fam.get("mtp_gguf") and (own_rt := byo_draft_layer(fam, a, shards, pack, mtp, env)):
        rt = own_rt                                    # --gguf: the repository's own MTP draft head (a fine-tune's)
        refresh_draft_vocab(rt, draft_vocab or "cjk")
        ok(f"MTP draft layer: {rt}")
    else:
        corrupt = (rt / "experts.bin").exists() and mtp_corrupt(mtp, env)
        if corrupt:
            warn("some MTP tensors are not the checkpoint's (a download mirror that ignored range requests, #327): "
                 "fetching them again and rebuilding the draft layer")
        if corrupt or not (rt / "experts.bin").exists():
            say("  The MTP draft layer (speculative decoding, ~2x faster output) comes from the original Qwen checkpoint:")
            say("  only its ~5 GB of MTP tensors are downloaded.")
            fetch_mtp(mtp, env)                                             # run again where it stopped (#3214)
            run([sys.executable, str(ROOT / "tools" / "mtp_pack.py"), "--src", str(mtp), "--experts", "q2_0",
                 "--out", str(mtp / "mtp-q2_0.gguf")], env=env)
            run([sys.executable, str(ROOT / "tools" / "mtp_rt.py"), "--gguf", str(mtp / "mtp-q2_0.gguf"), "--out", str(rt)],
                env=env)
        refresh_draft_vocab(rt, draft_vocab or "cjk")
        ok(f"MTP draft layer: {rt}")
    for line in ([] if rt is None else draft_vocab_note(gpu.get("vram_gb", 0.0), draft_vocab)):   # #474: a recommendation
        say("  " + line)

    # ---- 7. the start script
    step(7, "writing the config")
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile                   # the PLE table's shard: shard 2 (original) or 1 (Swift)
    ple = None                                         # Qwen3.6-35B-A3B has no PLE table: no --ple-gguf
    if fam.get("ple", True):
        ple = next((s for s in shards if any(t.name == "per_layer_token_embd.weight" for t in GGUFFile(s).tensors)),
                   None)
        if ple is None:
            fail("the model has no per_layer_token_embd tensor (is this a Qwen3.8-Flash-Next GGUF?)")
    # (a 4-shard file: the engine finds the PLE table's shard itself from shard 1, the measured setup)
    # (--spec is also the native pack's window: the engine needs it, 2 or more, without a draft layer too; --spec-min-p
    # only tunes drafting)
    mtp_args = ["--spec", "4"] + ([] if rt is None else ["--spec-min-p", "0.5", "--mtp", str(rt)])
    if own_mtp and rt is not None:                     # the model file's own draft layer, the chosen token subset
        mtp_args += ["--mtp-draft-vocab", str(ROOT / "data" / DRAFT_VOCABS.get(draft_vocab or "cjk", "draft_vocab.bin"))]
    args = ["--pack", str(pack), "--native", str(shards[0]),
            *(["--ple-gguf", str(ple)] if ple is not None and len(shards) <= 2 else []),
            "--expert-profile", str(ROOT / "data" / fam.get("profile", "expert-profile.bin")), "--expert-cache", "auto",
            "--prefill", "auto", *mtp_args,
            "--max-context", str(ctx)]
    if scaling is not None:     # the resolved config: explicit flags as given, or the automatic yarn+factor
        args += ["--rope-scaling", scaling, "--rope-scale", f"{rope_scale:g}"]
    if ctx > 8192:
        args += ["--kv", kv]
    if resident and a.low_ram != "resident" and engine_ver < RESIDENT_ENGINE:
        resident = False                               # an engine from before --resident-experts would refuse it
        ok(f"low-RAM mode: engine {meta.get('version')} has no resident variant yet; the experts are read through "
           "the OS file cache (run setup again after the next engine update)")
    if low_ram and ready:
        # NVFP4 (68 GB of experts) on a PC whose RAM does not hold them: the RAM-budget mode, as Unsloth's files - the
        # most-used experts outside VRAM pinned within RAM less 24 GB, the rest read from experts.bin.  Mapped
        # (--mmap-experts) on a 64 GB Windows PC, the experts it read stayed in the engine's working set: free RAM
        # fell to 0.6 GB on the RTX 5070 PC (2026-10-13), where the budget mode kept 22 GB free
        rb = resident_budget_gib(model, ram)
        args += ["--resident-budget-gib", str(rb)]
        ok(f"low-RAM mode: {rb} GiB of {model}'s experts kept in RAM (the most used), the rest read from the pack's "
           "experts.bin on the SSD as needed")
    elif low_ram:   # the experts from the pack's experts.bin: the ones the GPU does not hold copied into RAM, or mapped
        args += ["--resident-experts" if resident else "--mmap-experts"]
    disk = None if is_wsl() or ple is None else rotational_disk(ple)  # #605 (WSL's virtual disk says rotational)
    if disk:
        tensor = None if ready else next((t for t in GGUFFile(ple).tensors if t.name == "per_layer_token_embd.weight"), None)
        size = ple.stat().st_size if ready else getattr(tensor, "expected_bytes", lambda: None)()
        table_gb = size / 1e9 if size else 28.8
        if ram >= MODELS[model]["ram_gb"] + table_gb + 4:
            args += ["--ple-io", "ram"]
            ok(f"the model is on a rotational disk ({disk}): its {table_gb:.0f} GB n-gram table is kept in RAM "
               "(--ple-io ram) - read from the disk at random, it can stall prompts for minutes (#605)")
        else:
            warn(f"the model is on a rotational disk ({disk}): its n-gram table is read from it at random, which can "
                 f"stall prompts for minutes (#605). An SSD is recommended; with ~{table_gb:.0f} GB more RAM, "
                 "--ple-io ram in the config's args keeps the table in RAM instead")
    # KV streaming: from 64K up the whole KV cache lives in RAM and only the part the attention reads (32K positions
    # per layer) stays in VRAM; the VRAM it frees holds more experts (+6% at 128K, +23% at 262K with Q2_0). It
    # costs ~13.7 KB of RAM per context token with 8-bit KV (1.7 GB at 128K), 10.6 KB with K8V4, 7.5 KB with 4-bit, so only
    # when it fits.
    kv_ram_gb = kv_streaming_ram_gb(ctx, kv)      # the branches below are kv_streaming_wanted, with its messages
    # --kv-streaming on|off overrides the RAM test (the owner's rule); WSL stays off - it cannot stream.
    stream_fits = ram >= MODELS[model]["ram_gb"] + kv_ram_gb + 1
    # The 35B-A3B models (qwen35moe) attend to every cell, not to a window: past the 32K cells kept in VRAM, every
    # token reads the rest of the KV cache from RAM over PCIe.  Measured with KAT-Coder i-quality-v2 (8-bit KV) on an
    # RTX 4070 Ti 12 GB with no desktop, whole (11.6 GB free) and with 4 GB of it held (7.9 GB free, an 8 GB card):
    #   - a 52.7K-token prompt at 64K context wrote 59.6 / 47.0 tokens/s with the KV cache in VRAM, 27.0 / 23.3 streamed;
    #   - a 2K-token prompt was as fast or faster streamed (more expert slots: 3,076 vs 2,930 at 64K, 2,935 vs 1,905 at
    #     256K on the whole card);
    #   - with 7.9 GB free a 128K or 256K context fails at the first prompt unless streamed; with 10 GB free (the whole
    #     card beside a 2.3 GB desktop) both run.
    # So: from 128K up with under 9 GB free (the gap between those two measurements) streaming is required, and setup
    # says so; otherwise it asks, and recommends keeping the KV cache in VRAM.  Free VRAM, not the card's size: a desktop
    # on the card takes its share.
    stream_choice, stream_how = a.kv_streaming, ""
    if small_family(family) and ctx >= 65536 and not is_wsl():
        free = gpu_free_gb(gpu["index"]) if gpu.get("vendor", "nvidia") == "nvidia" and "index" in gpu else None
        card = f"the {gpu.get('vram_gb', 0.0):.0f} GB card" + (f" has {free:.1f} GB free now" if free is not None else "")
        if free is not None and vision == "gpu":   # the encoder starts before the engine and takes its share first
            free -= (VISION_GPU_QWEN36_MIB + VISION["gpu"]["reserve_mib"]) / 1024
            card += f", {free:.1f} GB beside the image encoder"
        later = (f"  To change it later: \"--kv-resident\", \"32768\" in {own_cfg.name}'s args, or run",
                 "  setup again with --kv-streaming on|off.")
        required = free is not None and free < 9.0 and ctx >= 131072
        if required and a.kv_streaming == "off":
            warn(f"--kv-streaming off: {card}, and a {ctx // 1024}K context of {fam['title']} needs KV streaming "
                 "below about 9 GB free (measured with 7.9 GB free: the first prompt fails without it). Kept as you "
                 "chose; a smaller --context or --kv-streaming on avoids it")
        elif required:
            say()
            say(f"  KV streaming is needed here: {card}, and a {ctx // 1024}K context's KV cache does not fit")
            say("  beside the experts (measured with 7.9 GB free: without streaming the first prompt fails). It keeps the")
            say("  KV cache in RAM and 32K tokens of it in VRAM. Past 32K tokens of a conversation writing slows down")
            say("  (measured at 52K tokens: about half the speed); a smaller context (--context 65536) avoids that.")
            for line in later:
                say(line)
            stream_choice, stream_how = "on", "required"
        elif a.kv_streaming == "auto" and stream_fits:
            freed_gb = (ctx - 32768) * 10 * KV_CELL_BYTES.get(kv, 1056) / 1e9   # its 10 attention layers
            say()
            say(f"  KV streaming: keeps the {ctx // 1024}K context's KV cache in RAM and only 32K tokens of it in VRAM,")
            say(f"  which frees ~{freed_gb:.1f} GB of VRAM for experts ({card}). Short conversations get a")
            say(f"  little faster, but {fam['title']} reads all of its context for every token, so past 32K tokens")
            say("  writing slows down (measured at 52K tokens: about half the speed). Recommended: no.")
            for line in later:
                say(line)
            stream_choice = "on" if ask("Turn on KV streaming?", ["y", "n"], "n", a.yes) == "y" else "off"
            stream_how = "asked"
    if is_wsl() and ctx >= 65536:
        ok("WSL: KV streaming off (the driver pins only about 1 GB of RAM); the KV cache stays in VRAM")
        if a.kv_streaming == "on":
            warn("--kv-streaming on: WSL cannot stream the KV cache (its RAM copy must be pinned, and the driver pins "
                 "only about 1 GB there): off")
    elif ctx >= 65536 and stream_choice == "off":
        ok("KV streaming off, as you chose" + ("" if stream_how == "asked" else " (--kv-streaming off)") +
           ": the KV cache stays in VRAM")
    elif ctx >= 65536 and (stream_fits or stream_choice == "on"):
        args += ["--kv-resident", "32768"]
        ok(f"KV streaming on: the context's KV cache lives in RAM ({kv_ram_gb:.1f} GB), more experts fit in VRAM")
        if small_family(family):
            ok("  writing slows down past 32K tokens of context (that part of the KV cache is read from RAM)" +
               ("; needed for this context with this much free VRAM" if stream_how == "required" else ""))
        if not stream_fits:
            warn(f"KV streaming needs ~{kv_ram_gb:.1f} GB of RAM beside the ~{MODELS[model]['ram_gb']} GB {model} "
                 f"uses; this PC has {ram:.0f}. " + ("On, as this context needs it (a smaller --context avoids it)"
                 if stream_how == "required" else "Kept as you chose (--kv-streaming on)") +
                 ": it may page or run out of RAM under load")
        if q4_split:                                   # #498: no budget to take it out of
            pass
        elif budget is not None and a.resident_budget_gib is None:   # its RAM comes out of the experts' budget
            budget = resident_budget_gib(model, ram, kv_ram_gb)
            ok(f"RAM budget: {budget} GiB (less the KV cache's RAM)")
        elif budget is not None and budget > resident_budget_gib(model, ram, kv_ram_gb):
            warn(f"the KV cache's {kv_ram_gb:.1f} GB of RAM come on top of your {budget:g} GiB RAM budget (setup "
                 f"would take them out of it: {resident_budget_gib(model, ram, kv_ram_gb)} GiB); kept as you chose")
    elif ctx >= 65536:   # #620: say why, so a regenerated config that lost --kv-resident is not a surprise
        ok(f"KV streaming off: it needs ~{kv_ram_gb:.1f} GB of RAM beside the ~{MODELS[model]['ram_gb']} GB {model} "
           f"uses, and this PC has {ram:.0f}; the KV cache stays in VRAM (fewer cached experts). --kv-streaming on "
           "turns it on anyway")
    elif a.kv_streaming == "on":
        warn("--kv-streaming on: a context under 64K is not streamed (the attention's window holds all of it): off")
    if budget is not None and not q4_split:   # UD-Q4_K_XL: the experts read from the GGUF in place, the most-used N
        args += ["--resident-budget-gib", f"{budget:g}"]   # GiB kept in RAM (#498: a layer split had no budget)
        if gpu.get("uma") and "--expert-cache" in args:
            # #1715: the cache and the budget draw on the same RAM: a number that leaves the OS its room, not `auto`
            slots = uma_expert_cache(model, ram, budget, kv_ram_gb if "--kv-resident" in args else 0.0)
            if slots is not None:
                args[args.index("--expert-cache") + 1] = str(slots)
                ok(f"expert cache: {slots} slots (not auto): this GPU shares the RAM with the {budget:g} GiB budget, "
                   f"so setup leaves {UNSLOTH_RAM_LEFT_GB} GB of the RAM for the OS and the desktop (#1715). "
                   "--expert-cache N in the config's args sets it")
            else:
                warn(f"this GPU shares the RAM, and the {budget:g} GiB RAM budget leaves almost none for the expert "
                     "cache: it stays on auto, which may take the room the OS needs (#1715). A smaller "
                     "--resident-budget-gib leaves room")
    if vision != "none":
        args += ["--vision", "--vram-reserve-mib", str(VISION[vision]["reserve_mib"])]
        if vision == "gpu" and a.vram_reserve_mib is None and 0 < gpu.get("vram_gb", 0.0) <= 12.5:
            # a tip only (recommend, never force): on a 12 GB card the encoder's 700 MiB can leave ~200 MiB free
            print(f"  tip: images on a {gpu['vram_gb']:.0f} GB card can leave little VRAM free; if a request stalls, "
                  f"run setup again with --vram-reserve-mib {VISION_GPU_SMALL_RESERVE_MIB}")
    if a.vram_reserve_mib is not None:                 # #493: VRAM left free for other programs (only when given)
        if "--vram-reserve-mib" in args:
            i = args.index("--vram-reserve-mib") + 1
            if vision == "gpu" and a.vram_reserve_mib < int(args[i]):
                warn(f"--vram-reserve-mib {a.vram_reserve_mib}: the image encoder on the GPU needs ~{args[i]} MiB of "
                     "it; kept as you chose (it may run out of VRAM when it reads a picture)")
            args[i] = str(a.vram_reserve_mib)
        else:
            args += ["--vram-reserve-mib", str(a.vram_reserve_mib)]
        ok(f"VRAM kept free for other programs: {a.vram_reserve_mib} MiB (--vram-reserve-mib; the expert cache takes "
           "that much less)")
    if not multi and family == "unsloth" and 0 < gpu.get("vram_gb", 0.0) <= UD_FIT_CARD_GB:
        # a card of about 8 GB: the config setup would write may not start (measured on an A750).  Pick the least
        # harmful one that fits and say so; what the user chose with --context / --kv / --vram-reserve-mib is kept
        res_arg = int(args[args.index("--vram-reserve-mib") + 1]) if "--vram-reserve-mib" in args[:-1] else None
        vg = gpu["vram_gb"]
        rt_mib = unsloth_runtime_mib(gpu)
        fits = unsloth_vram_slack_mib(vg, ctx, kv, UD_FIT_ENGINE_RESERVE_MIB if res_arg is None else res_arg, True,
                                      rt_mib) >= UD_FIT_MIN_SLACK_MIB
        plan = None
        if not fits:
            plan = unsloth_small_card_plan(vg, ctx, kv, res_arg, ctx_fixed=bool(a.context), kv_fixed=bool(a.kv),
                                           runtime_mib=rt_mib)
            if plan is not None:
                nctx, nkv, nmtp, slack = plan
                changes = []
                if nctx != ctx:
                    args[args.index("--max-context") + 1] = str(nctx)
                    changes.append(f"context {ctx} -> {nctx}")
                    ctx = nctx
                if nkv != kv:
                    if "--kv" in args[:-1]:
                        args[args.index("--kv") + 1] = nkv
                    else:
                        args += ["--kv", nkv]
                    changes.append(f"KV cache {kv} -> {nkv}")
                    kv = nkv
                if not nmtp and "--mtp" in args[:-1]:
                    i = args.index("--mtp")
                    del args[i:i + 2]
                    changes.append("no MTP draft layer on the GPU (about 0.8 GB more for the expert cache; decode is slower)")
                warn(f"with the usual settings {model} would not start on this {vg:.0f} GB card (setup's estimate: no VRAM "
                     "left for the expert cache). Setup chose the least harmful start that fits: " + ", ".join(changes)
                     + ". A bigger context, 8-bit KV or the draft layer need a card with more VRAM (or "
                     "--vram-reserve-mib 0, which leaves nothing for other programs).")
        for line in unsloth_small_card_lines(model, vg, plan, fits):
            warn(line)
    if not multi and 0 < gpu.get("vram_gb", 0.0) < SMALL_CARD_GB:
        # #496: on a 6 GB card the expert cache can get no room at all; the engine lowers its own reserve when that
        # is what it takes, and says what is short when even that is not enough.  Setup only says what helps.
        for line in small_card_note(ctx, draft_vocab):   # a recommendation: nothing changes
            say("  " + line)
    elif hip and a.vram_reserve_mib is None and linux_desktop():
        for line in desktop_reserve_note():              # #560 #516: a recommendation: nothing changes
            say("  " + line)
    if not hip and not multi and a.vram_reserve_mib is None and gpu_drives_display(gpu):
        say("  tip: this card drives a display. If the PC freezes or the screen goes black once the model is loaded "
            f"(#779), keep more VRAM free: run setup again with --vram-reserve-mib {DISPLAY_RESERVE_MIB}")   # a tip only
    if not hip:
        for gi in ([g for g in multi] if multi else [gpu.get("index", 0)]):
            gi = gi["index"] if isinstance(gi, dict) else gi
            w = compute_mode_warning(gi, gpu_compute_mode(gi))
            if w:
                warn(w)                                   # #1445: a warning only, never a refusal
    if esp is not None:
        # the package's profile, with llama.cpp's flags (the engine takes the same ones)
        args += ["--control-vector-scaled", f"{esp}:1.0", "--control-vector-layer-range", "4", "44",
                 "--cvec-mode", "project", "--cvec-dir", "per-layer"]
    cfg = {"exe": str(eng / EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": f"{fam['name']}-{size_of(model).lower()}", "log": str(ROOT / "logs" / f"strata-{tag.lower()}.log"),
           "lib_dirs": lib_dirs, "port": port}
    if cuda_tk == 12:                                  # the experimental CUDA 12 engine (engine-cuda12/)
        cfg["cuda"] = 12
    if (uenv := unsloth_default_env(family, model, hip, in_budget)):
        cfg["env"] = uenv
    if hip:
        cfg["backend"] = "hip"
        # the dense prompt GEMMs through hipBLASLt with kernels measured on this GPU generation (tools/hip; +40-60%
        # prompt speed on the 7900 XTX): only a table for this card's arch AND the installed hipBLASLt version (the
        # engine refuses any other one and falls back to plain hipBLAS)
        table = hipblaslt_table(gpu["arch"], lib_dirs, meta.get("hipblaslt_version"))
        if table:
            cfg["env"] = {"STRATA_HIPBLASLT_TUNING": str(table)}
        if GFX1103_OPT_IN and gfx_arch_is(gpu["arch"], "gfx1103") and not WIN:
            # the 780M's KFD queues are evicted (a GPU reset) while transparent huge pages move the pinned expert arena
            cfg.setdefault("env", {})["STRATA_NO_ARENA_THP"] = "1"
            # the exact gfx1151 speed switches measured on this chip (GFX1103_SWITCHES): the engine has no arch defaults
            # for gfx1103, so setup writes them into the config.  They are setup's own (SETUP_ENV), so a re-run refreshes
            # them and turning the opt-in off takes them out again.
            cfg.setdefault("env", {}).update(GFX1103_SWITCHES)
        if GFX1150_OPT_IN and gfx_arch_is(gpu["arch"], "gfx1150"):
            # the exact gfx1151 speed switches measured on this chip (GFX1150_SWITCHES): the engine has no arch defaults
            # for gfx1150, so setup writes them into the config.  They are setup's own (SETUP_ENV), so a re-run refreshes
            # them and turning the opt-in off takes them out again.
            cfg.setdefault("env", {}).update(GFX1150_SWITCHES)
        # RDNA2 (gfx103x): the prompt's FP16 GEMMs through rocBLAS's best kernel per shape (tools/hip/tune_rocblas;
        # the GDN input projection 6x faster below 1,152 tokens on a 6900 XT).  The ids are valid for one rocBLAS
        # build, which only the engine can read, so setup points it at the directory and the engine picks the file
        # <arch>-rocblas-<version>.txt for its own library, or runs the default kernels and says so in its log.
        rocblas_tables = sorted(p.name for p in (ROOT / "tools" / "hip").glob(f"{gpu['arch']}-rocblas-*.txt"))
        if rocblas_tables:
            cfg.setdefault("env", {})["STRATA_ROCBLAS_TUNING"] = str(ROOT / "tools" / "hip")
            ok(f"rocBLAS tuning tables for {gpu['arch']}: {', '.join(rocblas_tables)} (the engine takes the one of its rocBLAS build)")
        if resident:   # ROCm: large page-locked host allocations can fail or be slow for the CPU; keep the copy pageable
            cfg.setdefault("env", {})["STRATA_RESIDENT_PIN"] = "0"
    if not small_family(family):
        # the route tail skip (the engine's default on Flash-Next): asked, with what it trades (--tail-skip on|off: no
        # question).  The recommended answer: an earlier config's choice, else on - except Unsloth's files with every
        # expert in RAM, where setup has turned it off since 0.1.44 (unsloth_default_env)
        tail_default = saved_tail_skip(own_cfg) or (
            "off" if (cfg.get("env") or {}).get("STRATA_ROUTE_TAIL_SKIP") == "0" else "on")
        tail = a.tail_skip
        if tail == "ask":
            say()
            for line in TAIL_SKIP_LINES:
                say(line)
            say(f"  To change it later: run setup again with --tail-skip on|off. Recommended: {'yes' if tail_default == 'on' else 'no'}.")
            tail = "on" if ask("Use the route tail skip?", ["y", "n"], "y" if tail_default == "on" else "n",
                               a.yes) == "y" else "off"
        env_now = tail_skip_env(tail, cfg.get("env"))
        if env_now:
            cfg["env"] = env_now
        ok(f"route tail skip {tail}" + ("" if a.tail_skip == "ask" else f" (--tail-skip {tail})"))
    if gpu["count"] > 1 or a.gpu is not None:
        cfg["gpu"] = gpu["index"]                      # the engine is told this card (issue #51)
        cfg["gpus_asked"] = True                       # chosen at setup: not asked again at start
    if helper is not None:                             # the helper tier: the main card first, then the helper
        cfg["gpu"] = [gpu["index"], helper]
        cfg["gpus_asked"] = True
        if "--helper-tier" not in cfg["args"]:
            cfg["args"].append("--helper-tier")
        ok(f"helper tier: GPU {helper} holds a second tier of experts under GPU {gpu['index']}'s cache (--helper-tier; "
           'tune it with --helper-gib / --helper-reserve-mib in "args", or STRATA_HELPER_* in "env": '
           "docs/SECOND_GPU.md)")
    if multi:                                          # a layer split across these cards (the server adds the flag)
        cfg["gpu"] = multi
        cfg["layer_split"] = a.layer_split or "auto"
        ok(f"layer split across GPUs {multi} ({cfg['layer_split']})")
        recommend_remote_expert_opt(cfg, off=a.no_remote_expert_opt)
    if a.replicas is not None and a.replicas >= 2:      # data-parallel replicas (serve/replicas.py), opt-in
        cards = multi if multi else []
        if not cards or len(cards) % a.replicas:
            warn(f"--replicas {a.replicas}: needs the chosen GPUs ({cards or 'one'}) to divide into {a.replicas} equal "
                 "groups; not set (choose the cards with --gpu 0,1,2,3, or write the groups into the config: "
                 '"replicas": [{"gpus": [0, 1]}, {"gpus": [2, 3]}])')
        else:
            cfg["replicas"] = a.replicas
            per = len(cards) // a.replicas
            ok(f"{a.replicas} replicas of {per} GPU(s) each: {' | '.join(','.join(map(str, cards[i * per:(i + 1) * per])) for i in range(a.replicas))}")
            if per > 1 and a.layer_split not in (None, "auto"):
                warn("--layer-split is one engine's value; with replicas every group would get it: leave it at auto")
            if (os.cpu_count() or 0) < 8 * a.replicas:
                warn("each replica loads its own copy of the model into RAM and runs its own host threads: check the RAM")
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if draft_vocab:
        cfg["draft_vocab"] = draft_vocab
    # #465: requests at once - written only when given (else an earlier "parallel" is carried over); a recommendation
    streaming = "--kv-resident" in args
    if a.parallel is not None:
        if a.parallel >= 2:
            cfg["parallel"] = a.parallel
            for i, line in enumerate(parallel_note(a.parallel, [g.get("vram_gb", 0.0) for g in chosen],
                                                   MODELS[model]["arena_gb"], ctx, kv, streaming)):
                (ok if i == 0 else warn)(line)
        else:
            cfg["parallel"] = 1
            ok("parallel requests: one at a time (--parallel 1)")
    if vision != "none":
        old_cfg = own_cfg
        vt = vision_tokens(a.vision_tokens, vision, old_cfg if old_cfg.is_file() else adopted)
        cfg["vision"] = {"exe": str(eng / VEXE), "mmproj": str(mmproj),     # the text model, opened vocab-only:
                         "model": str(ready_paths(model, models_dir)["dense"] if ready else shards[0]),
                         "gpu": vision == "gpu", "max_tokens": vt}
        if vision == "cpu":
            cfg["vision"]["threads"] = max(1, (os.cpu_count() or 8) // 2)
        if qwen35_vision(family):
            cfg["vision"]["max_tokens"] = max(vt, QWEN35_VISION_TOKENS)
            cfg["vision"]["min_tokens"] = QWEN35_VISION_TOKENS
    elif a.vision_tokens is not None:
        warn("--vision-tokens: images are off for this model, so it is not used")
    cfg_path = name_config(own_cfg, a)               # Momoe: the file's name is asked (the default: this model's)
    if cfg_path.name != f"strata-{tag.lower()}.json":
        cfg["setup_tag"] = tag                         # setup reads the model from it (not from the name)
        cfg["log"] = str(ROOT / "logs" / (cfg_path.stem + ".log"))
    cfg["args"] = recommend_pool_workers(cfg["args"])
    for line in two_socket_note(cpu_sockets()):        # bench tips: text only, the config is not touched
        say("  " + line)
    for line in bench_tips(cfg["args"], cfg.get("env"), ram, MODELS[model]["ram_gb"], gpu.get("vram_gb", 0.0), vision, WIN,
                           small_family(family)):
        say("  " + line)
    write_setup_config(cfg_path, cfg, adopted if adopted is not None and adopted.name == cfg_path.name else None)
    ok(f"config: {cfg_path.name}")

    say()
    say("All set.")
    say(f"  API (OpenAI):     http://127.0.0.1:{port}/v1   (any API key; model name: anything)")
    say(f"  API (Anthropic):  http://127.0.0.1:{port}/v1/messages")
    if a.host and a.host not in ("127.0.0.1", "localhost"):
        say(f"  Other devices:    the server window prints this PC's address (http://<IP>:{port}/)"
            + ("" if a.api_key else " - no API key set: anyone on your network can use it"))
    say(f"  Next time:        momoe start {cfg_path.name}   (momoe stop ends it; momoe run claude|codex|opencode)")
    if vision != "none":
        say("  Images:           over the API, or in chat.py (/image <path>)")
    if a.parallel is None:                             # #465: the opt-in, said once (nothing changes)
        for line in parallel_note(None, [g.get("vram_gb", 0.0) for g in chosen], MODELS[model]["arena_gb"], ctx, kv,
                                  "--kv-resident" in cfg["args"]):
            say("  " + line)
    if a.no_start:
        return 0
    # offered only when someone answers (--yes asks nothing), default no; the benchmark starts its own server and stops it
    if not a.yes and sys.stdin.isatty() and ask(
            "Run a quick benchmark now? It measures this install for about 10 minutes and writes a report you can share "
            f"(later: {'BENCH.bat' if WIN else './bench.sh'})", ["y", "n"], "n", a.yes) == "y":
        subprocess.call([sys.executable, str(ROOT / "tools" / "strata_bench.py"), "--config", str(cfg_path), "--port", str(port)])
    return start(cfg_path, port)


if __name__ == "__main__":
    try:
        rc = main()
        json_emit(json_result(rc or 0))
        sys.exit(rc)
    except KeyboardInterrupt:
        say("\nstopped.")
        json_emit({"ok": False, "error": "stopped", "hint": None, "warnings": JSON_WARNINGS})
        sys.exit(1)
