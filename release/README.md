# Momoe's release builds

The Linux builds come from a Docker oven (below); the macOS build from `build-macos.sh` on a Mac, and publishing
from `publish-release.sh` (see [design/binary-releases.md](../design/binary-releases.md)).

## Linux

Builds Momoe's Linux release, a tar.gz with every engine already compiled, inside a
[manylinux_2_28](https://github.com/pypa/manylinux) container with the CUDA 12.8 or 13.0 toolkit (`MOMOE_CU=12|13`;
there is no ARM CUDA 12 build). A release
built this way runs on glibc 2.28 and newer: Ubuntu 20.04+, Debian 11+, RHEL / Alma / Rocky 8+, Fedora
and Arch. CUDA 13 needs glibc 2.28, so there is no older floor. The layout follows rampart-langtools'
`docker/` oven. Momoe needs no CPU BLAS, so the image has no OpenBLAS layer.

```
release/build.sh build      # the committed HEAD -> oven/linux-<arch>-cu13/momoe/, every engine compiled there
release/build.sh package    # -> dist/momoe-<version>-linux-<arch>-cu13.tar.gz and its .sha256
release/build.sh shell      # a shell in the oven
release/build.sh save-image # the oven image -> oven/momoe-oven-cu13-<arch>.image.tar.gz
```

`--rebuild-image <stage>` builds the oven image afresh first (after a Dockerfile edit). `JOBS` caps
momoe-cuda's parallel compiles. `OVEN_NETWORK=host` runs the image build and the oven on the host's
network, for a machine whose containers cannot resolve names on docker's default bridge (mo).

The macOS release has its own script, `release/build-macos.sh` (no Docker): see [macOS](#macos).

## What is in the tar.gz

What a user runs of the source tree at HEAD (only what is committed; `release/lean.py` leaves the rest out), with:

| Folder | Engine | Built for |
|---|---|---|
| `engine/` | `momoe` (Strata's engine), `libstrata_kq.so`, `momoe-vision` (its GPU image encoder) | the families on upstream's own path (Flash-Next, Qwen3.6, Ornith, ...) |
| `engine-dsv41/` | `strata-dsv41` | DeepSeek-V4.1-Flash |
| `build-cuda/` | `momoe-cuda` | the ggml families (GLM, MiniMax, MiMo, Ling, Gemma, ...) |
| `build-vision-momoe/bin/` | `momoe-vision` (CPU image encoder, x86_64) | pictures on the ggml families |
| `build-vision-momoe-cuda/bin/` | `momoe-vision` (CUDA image encoder, aarch64 only) | pictures where the GPU shares the memory |

Both builds hold every engine. On aarch64 the ggml image encoder is the CUDA one: a GPU that shares
the memory (the DGX Spark) runs every family on momoe-cuda. Strata's engine and DeepSeek's are for an
aarch64 machine whose GPU has its own memory (GH200, a PCIe card). On the GB10, Strata's engine ran
Ornith-1.5 correctly and DeepSeek's started; neither was run on such a machine.

Each folder's `BUILD.json` is the stamp setup.py writes when it compiles an engine itself, marked
`"release": true`. setup.py finds the engines built for this source and does not compile them, so a PC
needs no compiler and no CUDA toolkit.

`release/lean.py` (run by each package step) writes every engine's source hash into the package's `RELEASE.json`
(`"sources"`; setup.py's `source_hash` reads them there) and leaves out the engines' C++/CUDA sources, the
benchmarks and their results, the design notes, the tests, the docs (all but the five `tools/strata_bench.py`
reads), the CI, Docker and Nix files, and the other system's launchers; every LICENSE / NOTICE file stays. 0.1.2's
x86_64 CUDA 13 package: 979 MB -> 838 MB unpacked. A release therefore compiles nothing: a card outside its
architectures, a CPU without AVX2, AMD and Intel install from source, and setup says so.

The engines' GPU code is compressed for size (`--compress-mode=size`, as ggml's; Strata's engines got nvcc's default
before, a third larger): `momoe` 484 -> 152 MB, `momoe-q4` 359 -> 144, `strata-dsv41` 219 -> 29 (x86_64, CUDA 13).
The instructions are the same (`cuobjdump -sass` of a kernel file, both ways, differs only in its "compressed" line);
the engines started in the same time on an RTX 3060. The x86_64 CUDA 13 download: 910.6 MB (0.1.1) -> 729.4 MB;
aarch64: 752.8 -> 633.0 MB.

Updating an unpacked release: `./update.sh` in its folder reads the newest version from the release's
`install-manifest.txt`, stops a running model, runs the release's `install-momoe.sh` for that folder (the models,
packs, configs, logs and `.venv` move into the new version; the old one stays as `<folder>.previous`), then
`setup.py --update`. The one-line installer run again does the same.

`RELEASE.json` names the version, commit, CUDA version and architectures; `THIRD_PARTY_NOTICES.md` holds
the licenses of the code compiled into the engines (all MIT).

## Targets

| Host | Default `MOMOE_RELEASE_ARCHS` | Cards |
|---|---|---|
| x86_64 | `75;80;86;89;90;100;120` | RTX 20 to RTX 50, A100, H100, B200 |
| aarch64 | `90;100;110;120;121` | GH200, GB200, Thor, RTX PRO, DGX Spark (GB10) |

The CPU code is portable:

- x86_64: any AVX2 CPU (`STRATA_PORTABLE`, and `GGML_NATIVE=OFF` for momoe-cuda);
- aarch64: armv8.2-a with dotprod, fp16 and i8mm.

The Jetson (Orin, sm_87) is not a target: it compiles from source.

## The CUDA runtime

The tar.gz holds no NVIDIA file. On the user's PC, setup.py (`release_cuda_dirs`) looks for the CUDA 13
runtime the engines load (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`), in this order:

1. this PC's own: on the loader's path (`ldconfig -p`) or in a CUDA 13 toolkit;
2. NVIDIA's pip packages (`nvidia-cublas`, `nvidia-cuda-runtime`), installed into `.venv`;
3. otherwise setup stops and says what to install.

The NVIDIA driver must be 580 or newer (CUDA 13). `libcuda.so.1` always comes from the driver.

## Mounts and the build tree

The repository is mounted at `/momoe` and the oven runs as your user. `build` exports HEAD to
`oven/linux-<arch>-cu13/momoe/` with rsync, which leaves files whose content did not change as they
were, so a rebuild compiles only what changed. The build folders and the llama.cpp downloads stay
between builds. `oven/` and `dist/` are ignored by git.

The first image build downloads the CUDA toolkit: the image is about 10 GB. The first engine build
compiles every architecture: about an hour or more on a 16-core machine.

## macOS

```
release/build-macos.sh build     # on an Apple Silicon Mac: the committed HEAD -> oven/macos12-arm64/momoe/
release/build-macos.sh package   # -> dist/momoe-<version>-macos12-arm64.tar.gz and its .sha256
```

It builds momoe-metal and its Metal image encoder through `setup.py --build-release`, for
`MACOSX_DEPLOYMENT_TARGET` (default 12.0, checked in each program afterwards). The CPU code is for any
Apple Silicon (the M1 baseline) with no OpenMP. The programs link only macOS's own frameworks, and
macOS compiles their Metal shaders when they start. Each deployment target has its own work folder
and file name (`macos12-arm64`), because CMake keeps a folder's first target. It needs Xcode's command
line tools, git, rsync and a Python 3.10+; cmake and ninja go into the work folder's venv.

Pictures need macOS 14 or newer: Metal has no BF16 before it, and the image encoder's files are BF16.
On macOS 11 (savannah) the GPU encoder stopped at its first picture, and the CPU one had not finished a picture
after 300 s. On older macOS, setup leaves pictures off and says why, and the server starts for text if an
encoder does not start. Text runs on macOS 11 too: the macos12 tar.gz ran Flint on savannah at 8.5-9 tok/s.

macOS 12 is the floor. Built for 11.0, the image encoder's Metal code (llama.cpp's ggml-metal)
calls `waitUntilSignaledValue:timeoutMS:`, which is macOS 12+. momoe-metal itself has nothing newer
than macOS 11. The encoder's ggml BLAS backend (Accelerate's new `cblas_sgemm`, macOS 13.3+) is
left out of the release; the encoder runs on Metal.

A browser's download marks every file as downloaded, and macOS would stop the engines, which are not
signed with a developer ID. `setup.sh` clears the mark in a release folder (one with `RELEASE.json`).
Signing and notarizing with an Apple Developer ID would make that step unnecessary.

Tested (2026-11-09) by unpacking the macos12 tar.gz into an empty folder with its own HOME and running
setup with `--gguf-dir`. Nothing was compiled, and Ornith-1.5 IQ4_XS answered:

- en (M1 Ultra, macOS 15.6.1): 66.8 tok/s; the Metal image encoder read a test picture correctly;
- zephyr (M4, macOS 27): a 6 GiB pool with the rest of the experts streamed from the SSD, 13.4 tok/s.

No Mac with macOS 12 to 14 was available to test.
