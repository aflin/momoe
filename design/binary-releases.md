# Ready-made builds for every platform

**Status:** planned (2026-12-16). The Linux CUDA 13 builds exist ([release/README.md](../release/README.md), November
2026) and were tested from fresh copies; nothing is published yet. The Mac's own plan is
[mac-binary-releases.md](mac-binary-releases.md).

## The builds

| Platform | CUDA | Built with | Where |
|---|---|---|---|
| Linux x86-64 | 12 and 13 | the Docker oven in `release/` (manylinux_2_28) | firefly |
| Linux ARM (aarch64) | 13 | the same oven | mo |
| Windows x86-64 | 12 and 13 | Visual Studio 2022 on Windows, no Docker | the Windows VM |
| macOS (Apple Silicon) | - (Metal) | `release/build-macos.sh` on a Mac | zephyr or en |

Docker builds Linux only. Windows and the Mac are built natively, as rampart-langtools does for Windows
(`build-win-cu12`, `build-win-cu13`).

## CUDA architectures: the same as rampart-langtools

The lists are rampart-langtools' (`docker/build-in-oven.sh` there), except that MoMoE has no ARM CUDA 12 build:

| | x86-64 (Linux and Windows) | ARM |
|---|---|---|
| CUDA 12 (12.8) | 80, 86, 89, 90, 100, 120, PTX 120 | none (compiled from source) |
| CUDA 13 (13.0) | 75, 80, 86, 89, 90, 100, 120, PTX 120 | 87, 90, 100, 110, 120, 121, PTX 121 |

What the lists mean in practice:

- RTX 20 cards (Turing, 75) are only in the CUDA 13 build.
- There is no ARM CUDA 12 build (decided 2026-12-17). Its list could not include the DGX Spark (CUDA 12 cannot compile
  the variant ggml needs for sm_121), it lacked the A100 and L40S an ARM server may hold, and the ARM machines that would
  use it (GH200 and GB200 on older drivers, a Jetson Orin on JetPack 6) are ones we cannot test. An ARM machine with a
  driver older than 580 compiles from source; the installer says so.
- The PTX entry lets a newer card run the code once the driver compiles it at the first start.
- ARM includes the Jetson Orin (87), so a Jetson could use the ready-made build. Until now it compiled from source
  (`release/README.md`).
- The current Linux release list (`MOMOE_RELEASE_ARCHS`) changes to these: x86-64 gets the PTX entry, ARM gets 87.

## glibc 2.28 only

The Linux builds need glibc 2.28 or newer: RHEL and Rocky 8 and later, Debian 10 and later, Ubuntu 18.10 and later,
every current distribution. There is no glibc 2.17 build (manylinux2014):

- the systems older than 2.28 are CentOS and RHEL 7 (end of life in 2024) and Ubuntu 18.04, unlikely beside a card
  and driver new enough for CUDA 12.8 or 13;
- MoMoE needs gcc 13, which manylinux_2_28 has (gcc-toolset-13) and manylinux2014 does not;
- current CUDA toolkits are no longer packaged for RHEL 7 (to confirm for 12.8).

## Which build a PC gets

The NVIDIA driver decides: CUDA 13 needs driver 580 or newer, so an older driver gets the CUDA 12 build (CUDA 12.8's
minimum driver to confirm).

RTX 50 cards (sm_120) are the exception to keep in mind. Upstream Strata reports that its engines built with CUDA 12.8
crashed on long prompts on them (its issues #220, #224, still warned about in 0.2.33); we have not seen it ourselves.
The CUDA 12 build still has sm_120 code (the lists stay rampart-langtools'), but setup gives an RTX 50 card the CUDA 13
build. Where the driver is too old for it, setup uses the CUDA 12 build with a strong warning: what upstream reported,
that we have not checked it, and that driver 580 or newer gets the CUDA 13 build. (Decided 2026-12-16.)

Qwen4-35B-A3B gets the same treatment on cards from sm_100 up (B200-class, RTX 50 and RTX PRO Blackwell): upstream
reports its engine's CUDA 12 build about 9 times slower there than the CUDA 13 one (also still in 0.2.33; not measured
by us). Such a card gets the CUDA 13 build; with a driver too old for it, setup installs Qwen4 on the CUDA 12 build
with a strong warning saying the same: what upstream reported, that we have not measured it, and that driver 580 or
newer gets the CUDA 13 build. (Decided 2026-12-16.) The CUDA runtime is not in the download, as now: setup looks for the version the build
needs on the PC, then installs NVIDIA's pip packages, then says what to install.

## What is left to do

- The oven: a CUDA 12 image (`cuda-toolkit-12-8`), the architecture list per CUDA version, the download named by it.
- setup: done for the CUDA 12 release (its engines and runtime); the choice between builds is the installer's.
- Qwen4's engine (`engine-q4`, upstream's) built with CUDA 12: upstream builds it so on Windows; to check on Linux.
- Windows: the packaging (a zip), and the same build steps as Linux's `setup.py --build-release`.
- The Mac: as in its own plan.

## Publishing

- A release is a tag on main (`momoe-<version>`, for example `momoe-0.1.0`: the `v0.x.y` tags in a clone are upstream
  Strata's), not a branch: a tag cannot move or take a commit by accident.
  There are no release branches; one is made from a tag only if an old version ever needs a fix while main moves on.
- Each tag gets a GitHub Release carrying the builds, named by platform and CUDA version:
  `momoe-0.1.0-linux-x86_64-cu13.tar.gz`, `momoe-0.1.0-linux-aarch64-cu13.tar.gz`, `momoe-0.1.0-windows-x86_64-cu13.zip`,
  `momoe-0.1.0-macos12-arm64.tar.gz` and so on. The installers pick the one for the machine and its driver from the
  latest release.
- GitHub's limits: each file under 2 GiB (2 GB on a free plan's large-file rule, the safer reading), up to 1,000 files
  a release, no limit on a release's total size or on downloads. Old releases stay: they cost nothing, and a user can
  go back to one.
- Size: the Linux x86-64 CUDA 13 build was 1.05 GB in November, before Qwen4's engine joined. If a file nears 2 GB,
  Qwen4's engine becomes a file of its own (downloaded only when Qwen4 is installed), or the archive is compressed
  harder (xz or zstd instead of gzip).

## Making a release

1. Record the files this version pins: `python tools/released_files.py`, then commit `data/released_files.json`. setup
   takes every version in it that it no longer offers as an earlier version of that file, so a user who upgrades keeps
   what is already on the drive (`tools/test_setup_upgrade.py` checks it; `publish-release.sh` refuses a tag whose
   record misses a pinned file). Then tag the main commit to release: `git tag momoe-0.1.0`.
2. Build every file from that commit with its name (`MOMOE_VERSION=0.1.0`): the three Linux files with
   `release/build.sh build` then `package` (`MOMOE_CU=13` and `12` on firefly; `MOMOE_CU=13` on mo, ARM,
   `OVEN_NETWORK=host`), the Mac file with `release/build-macos.sh` on en, and the two Windows files with
   `py release\build-windows.py build` then `package` (`MOMOE_CU=13` and `12`) on the Windows VM. Copy them into one
   `dist/` (from the VM with `scp -O`: plain scp stops after 200 KB there).
3. `release/publish-release.sh momoe-0.1.0` checks everything and says what it would publish; `--publish` pushes the tag and
   creates the GitHub release with the six files, their `.sha256` files, `install-manifest.txt`, `install-momoe.sh` and
   `install-momoe.ps1`. mo's `gh` is logged in with the rights to do it (checked 2026-12-19).

Users then install or update with one line, from rampart.dev (copies of the repository's scripts, which download from
the latest GitHub release; upload a changed script with `scp install-momoe.sh install-momoe.ps1
le:/usr/local/etc/httpd/htdocs/`):

    curl -fsSL https://rampart.dev/install-momoe.sh | sh          (Linux, macOS)
    irm https://rampart.dev/install-momoe.ps1 | iex               (Windows, in PowerShell)

The installer picks the build: on Linux and Windows from the driver (580 or newer: CUDA 13; else CUDA 12, with the
warnings above), on a Mac the one macOS build (macOS 12 or newer, Apple Silicon). It checks the file against the
manifest, unpacks it into `~/momoe` (`%USERPROFILE%\momoe` on Windows; an update moves the models, packs and configs
over and keeps the previous version as `momoe.previous`), and runs setup. In an unpacked CUDA 12 release, setup uses
its CUDA 12 engines and finds the CUDA 12 runtime (the PC's, else NVIDIA's pip packages) by itself.

## The build machines

firefly and mo also build rampart-langtools with its own Docker images. The two do not get in each other's way as long
as MoMoE keeps its own image names (`momoe-oven-cu12-*`, `momoe-oven-cu13-*`), never builds on rampart-langtools'
images, and does not build at the same time (each build takes about an hour and 10 GB images). mo's Docker has no
network of its own: the ARM builds use host networking. Ask before using mo.
