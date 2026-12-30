<h1 align="center">MoMoE</h1>

<p align="center"><b>More MoEs: large mixture-of-experts models on one graphics card plus system RAM</b><br>
its own engines (on llama.cpp's ggml) and <a href="https://github.com/Niko1221/Strata">Strata</a>'s · tested on Linux and Windows with NVIDIA and on Apple Silicon Macs · free and open source (MIT)</p>

## Quick start

You need Linux with an NVIDIA card (RTX 20 series or newer) or an Apple Silicon Mac, and enough RAM for the model.
One line installs a ready-made MoMoE into `momoe` in your home folder, with nothing to compile, and starts setup:

```sh
curl -fsSL https://rampart.dev/install-momoe.sh | sh
```

(Windows with an NVIDIA card, in PowerShell: `irm https://rampart.dev/install-momoe.ps1 | iex`.)

Or from source, which also needs Python 3 and a compiler (setup checks the rest and says what is missing):

```sh
git clone https://github.com/aflin/momoe.git
cd momoe
./momoe setup                  # pick a model: setup compiles the engine, downloads the model and starts it
```

Setup picks the model's size for your machine and writes a config for it (for example `flint-ud-iq3_xxs`); to skip
the menu, name the family: `./momoe setup --family flint`. Then, in the `momoe` folder:

```sh
./momoe run claude             # Claude Code connected to the model (also: codex, opencode, unsloth, lmstudio)
./momoe status                 # what is running, and its address (http://127.0.0.1:8080/v1 by default)
./momoe stop
./momoe start flint-ud-iq3_xxs # start a config again later (./momoe list shows them)
./update.sh                    # the newest MoMoE (a release: the newest release; a clone: git pull), keeps your models
```

Any OpenAI- or Anthropic-compatible app can use the address `momoe status` shows. More in [Install](#install),
[Use](#use) and [Models](#models).

## What MoMoE is

MoMoE runs large mixture-of-experts (MoE) models on an ordinary computer: one graphics card plus the computer's RAM,
or an Apple Silicon Mac. A MoE model uses only a few of its "experts" for each word it writes, so MoMoE keeps the
ones in use in the fastest memory and brings in the rest as they are needed. That lets a model much larger than the
graphics card run at a usable speed.

MoMoE began as a fork of **[Strata](https://github.com/Niko1221/Strata)**, by Niko1221 and the Strata contributors,
and still uses Strata's engines for some models, next to engines of its own for the rest. Which engine runs which
model, and why: [design/model-notes.md](design/model-notes.md).

**For Qwen3.8-Flash-Next on Windows, an AMD or Intel card, or with a desktop app, use Strata.** It has a maintainer,
ready-made engines and far more testing on far more hardware.

MoMoE's aims:
- **more MoE models**, each installed with `momoe setup`;
- **agents first:** `momoe run claude` (or Codex, OpenCode, Unsloth Studio, LM Studio) starts the model and the tool,
  already connected; there is no web page;
- **Linux and Windows with NVIDIA, and Apple Silicon Macs** (AMD or Intel cards may work, but need help from people
  who run them);
- **ready-made or from source:** a one-line install, or setup compiles the engine on your machine.

Status: early, and maintained by one person.

### How it is written

Unlike my other projects, MoMoE's changes, since the fork and in the pull request it grew from
([#1402](https://github.com/Niko1221/Strata/pull/1402)), are written entirely with
[Claude Code](https://claude.com/claude-code). Strata's own code, which is most of what is here, is not covered by
this note.

## Models

The machines the numbers below come from:

| Name | Machine |
| --- | --- |
| **PC** | Debian 12, RTX 4070 Ti (12 GB), Ryzen 9 5950X, 63 GB of RAM |
| **Spark** | NVIDIA DGX Spark, 128 GB shared by CPU and GPU |
| **Jetson** | Jetson Orin Nano Super, 8 GB shared |
| **M1 Ultra** | Mac Studio M1 Ultra, 64 GB |
| **M4 Air** | MacBook Air M4, 32 GB (some October numbers: set up as if it had 8 GB) |
| **Mac mini** | Mac mini M1, 8 GB, macOS 11 |

### How well they code

Aider's polyglot benchmark: 50 programming exercises in six languages, two tries each, the exercise's tests decide.
Run on the files setup installs, through MoMoE's server. Details: [docs/CODING_BENCHMARK.md](docs/CODING_BENCHMARK.md).

| Model, size | Solved |
| --- | ---: |
| Qwen3.8-Flash-Next IQ3_XXS | 82% |
| Hy4-flash Maya-XS IQ2_XXS | 78% |
| Swift 1.5 IQ3_XXS | 78% |
| DeepSeek-V4.1-Flash IST-DAS 2.00 bpw | 78% |
| Hy4-flash Maya-M IQ3_XXS | 76% |
| Ornith-1.5-122B UD-IQ3_XXS | 74% |
| NemoChonk Nano 95B-A7B UD-Q4_K_XL | 68% |
| Ornith-1.5-35B IQ4_XS | 64% |
| Qwen3.6-35B-A3B IQ4_XS | 60% |
| Qwen4-35B-A3B UD-Q4_K_XL | 58% |
| Gemma 4 26B-A4B UD-Q4_K_XL | 48% |
| KAT-Coder-V2.5-Dev IQ4_XS | 46% |
| Flint-40B-A2.5B UD-Q4_K_XL | 44% |
| Inkling-2-Mini UD-IQ4_XS | 42% |
| GigaChat4-37B-A4B Q4_K_M | 22% |
| Nemotron 3.5 Lightning UD-Q4_K_XL | 18% |

Swift and Hy4-flash got there on about a quarter of Flash-Next's tokens.

### How fast they write

Tokens per second, with the config setup writes on each machine. \* = with drafting (the model guesses a few tokens
ahead and checks them in one step). "-" = not tried.

| Model, size | PC | Spark | Jetson | M1 Ultra | M4 Air |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next IQ3_XXS | 78.5* | 82.4* | - | 38.2 | 7.9* |
| Qwen4-35B-A3B UD-Q4_K_XL | 135.7* | 73.2* | - | 63.5 | 25.5 (UD-IQ3_XXS) |
| Flash-Next Coder IQ1_M | 31.7* | 74.4* | - | 63.0* | 12.4* |
| Swift 1.5 IQ3_XXS | 78.5* | 78.3* | - | 37.9 | 11.4* (IQ2_XS) |
| Flash-Next (Unsloth) UD-IQ4_XS | 34.0* | 66.9* | - | 23.3* | 6.1* |
| Qwen3.6-35B-A3B (Unsloth) UD-IQ4_XS | 205.7* | 144.7* | - | 149.6* | 56.5* |
| Qwen3.6-35B-A3B (bartowski) IQ4_XS | 209.0* | 172.3* | - | 159.7* | 60.2* |
| Ornith-1.5-35B-A3B IQ4_XS | 170.8* | 118.4* | - | 109.8* | 49.3* |
| KAT-Coder-V2.5-Dev i-quality-v2 | 162.9* | 131.1* | - | 131.6* | 41.1* |
| Nemotron 3.5 Bolt UD-IQ3_XXS | 34.0 | 28.4 | - | 37.5 (UD-Q3_K_XL) | 8.6 |
| Ornith-1.5-122B-A10B UD-IQ3_XXS | 19.4 | 42.3* | - | 29.0* | 4.5 |
| GLM-5.3-Flash UD-IQ3_XXS | does not fit | 19.8* | - | 4.6 | 1.4 |
| GLM-5.3-Flash UD-IQ2_XXS | 4.7 (two cards) | - | - | 5.3 | - |
| Ling-3.2-air IQ3_XXS | 37.3 | - | - | - | - |
| Ling-3.0-flash IQ3_XXS | 42.0 | - | - | - | - |
| Ling-3.0-flash Sante IQ3_XXS | 42.6 | - | - | 31.5* | - |
| MiMo-V2.6-Flash-MOPD BPW2.5 | 5.4 | - | - | 7.0 | - |
| MiMo-V2.5 UD-IQ2_XXS | 5.9 | - | - | 6-9 | - |
| MiniMax M3.1 Flash UD-IQ2_XXS | 2.8 (two cards) | - | - | 2.7 | - |
| Flint 40B-A2.5B | 113.1 (UD-IQ3_XXS) / 71.9 (UD-Q4_K_XL) | 73.2 (UD-Q4_K_XL) | - | 84.4 (UD-Q4_K_XL) | 42.2 (UD-IQ3_XXS) |
| Nemotron 3.5 Lightning 30B-A3B | 78.6 (UD-IQ3_XXS) / 24.0 (UD-Q4_K_XL) | 66.9 (UD-Q4_K_XL) | - | 89.9 (UD-Q4_K_XL) | 25.9 (UD-IQ3_XXS) |
| Gemma 4 26B-A4B | 92.4 (UD-IQ3_XXS) / 84.0 (UD-Q4_K_XL) | 59.3 (UD-Q4_K_XL) | - | 85.2 (UD-Q4_K_XL) | 28.8 (UD-IQ3_XXS) |
| LFM2.5-24B-A2B | 75.9 (UD-Q4_K_XL) | 134.0 | 6.9 | 104.3 | 59.0 |
| LFM2.5-8B-A1B UD-Q4_K_XL | 305.5 | 161.7 | 16.6 | 185.3 | 43.1 |
| DeepSeek-V4.1-Flash IST-DAS 2.00 bpw | 3.8 | 27.8* | - | 7.4 | - |
| DeepSeek-V4.1-Flash-1214 IQ2_XXS | - | 28.0* | - | 8.1 | - |
| Inkling-2-Mini UD-IQ4_XS | 46.4 | 51.5 | - | 41.6 | 14.8 |
| GigaChat4 37B-A4B Q4_K_M | 58.4 | 68.2 | - | 68.2 | 18.2 |
| Hy4-flash Maya-XS (IQ2_XXS) | 20.8 (two cards: 22.3) | 33.6* | - | 13.3 | 3.8 |
| NemoChonk Nano 95B-A7B | 50.0 (UD-IQ2_XXS) / 33.2 (UD-IQ3_XXS) | 36.3 (UD-Q4_K_XL) | - | 51.9 (UD-IQ2_XXS) | - |

These are short tests: short prompts on setup's config, whose context is small (16K to 64K tokens). Real use is
slower. A longer conversation makes each new token cost more, and a larger context leaves less memory for the
experts: in a Claude Code session, Ornith-1.5-35B on the PC wrote about 85 tok/s at 40K tokens of conversation and
55-60 at 100K. Notes per model (how fast prompts are read, drafting, the files): [design/model-notes.md](design/model-notes.md).
How each number was measured: [design/benchmark-notes.md](design/benchmark-notes.md).

### Drafting on the Spark

Setup turns drafting on where the graphics card shares the computer's memory (the DGX Spark). Qwen4 drafts with its
MTP layer, the Flash-Next files (also the Coder and Swift 1.5) with a DFlash 2 drafter (a small extra model that guesses several tokens at once),
and all of them with copy drafting: when the answer repeats text from the conversation, as when rewriting a file, the
next tokens are copied from it and checked in one step. Writing new code, rewriting a 170-line file, and prose, in
tokens per second (the IQ3_XXS and IQ1_M rows a day later than the others; Qwen4's drafted row on 2026-12-30, with
Unsloth's files of 2026-12-28 and their retrained MTP layer, which setup uses three tokens ahead: with the earlier files
and one token ahead it wrote 78.3, 446.8 and 66.6):

| Model on the Spark | New code | Rewrite | Prose |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL, MoMoE without drafting | 55.2 | 52.7 | 56.2 |
| Qwen4-35B-A3B, MoMoE with setup's drafting | 97.9 | 496.4 | 59.1 |
| Qwen4-35B-A3B, llama.cpp, its best drafting here | 104.5 | 322.7 | 68.5 |
| Qwen4-35B-A3B, Nibbler 0.4.12 (NVIDIA's NVFP4 model) | 248.5 | 1370.6 | 124.3 |
| Qwen3.8-Flash-Next (Unsloth) UD-IQ4_XS, MoMoE without drafting | 27.2 | 28.3 | 26.6 |
| Qwen3.8-Flash-Next (Unsloth) UD-IQ4_XS, MoMoE with setup's drafting | 70.0 | 237.2 | 37.5 |
| Qwen3.8-Flash-Next IQ3_XXS, MoMoE without drafting | 34.3 | 33.5 | 34.2 |
| Qwen3.8-Flash-Next IQ3_XXS, MoMoE with setup's drafting | 91.9 | 276.7 | 43.5 |
| Swift 1.5 IQ3_XXS, MoMoE without drafting | 30.0 | 33.3 | 29.2 |
| Swift 1.5 IQ3_XXS, MoMoE with setup's drafting | 72.8 | 288.2 | 35.5 |
| Flash-Next Coder IQ1_M, MoMoE without drafting | 33.6 | 32.2 | 33.6 |
| Flash-Next Coder IQ1_M, MoMoE with setup's drafting | 83.8 | 313.5 | 40.4 |

llama.cpp's best differs by task (its DFlash 2 drafter for new code, MTP with copying for the rewrite). Nibbler runs
NVIDIA's own 4-bit model with hand-written kernels for this one model. How these were measured:
[design/benchmark-notes.md](design/benchmark-notes.md#drafting-on-the-spark-2026-12-23).

On a Mac, drafting pays only when every expert stays in memory beside the drafter. A 64 GB Mac gives the GPU 48 GiB by
default, which every expert of Flash-Next IQ3_XXS just fills, so setup leaves drafting off there. With a 16K context
instead of 32K, the DFlash 2 drafter fits too and writes code 1.6 times as fast (63.6 against 38.8 tok/s; with copy
drafting, it rewrites a file 3.3 times as fast). More context and drafting together need a higher GPU memory limit (`sudo sysctl iogpu.wired_limit_mb=...`,
until the next restart), which is yours to weigh against what else the Mac runs.

### Against llama.cpp on the same machine

Tokens per second, on the same prompt. llama.cpp is shown with the best of the settings tried. \* = with drafting,
both using the model's own draft layer. How the settings were chosen: [design/benchmark-notes.md](design/benchmark-notes.md#against-llamacpp).

MoMoE's drafted (\*) numbers on the PC, the Spark and the M1 Ultra are the table's above (0.1.2, through its server).
The others come from the prompt llama.cpp was given, sometimes run several times (the ranges), so a few differ from
the table above.

| Model | MoMoE | llama.cpp |
| --- | ---: | ---: |
| **PC** (RTX 4070 Ti 12 GB) | | |
| Qwen3.8-Flash-Next IQ3_XXS | 78.5* | 23.1 |
| Ornith-1.5-35B-A3B IQ4_XS | 170.8* | 77.8 |
| Ornith-1.5-122B-A10B UD-IQ3_XXS | 19.4 | 4.62 |
| Ling-3.0-flash Sante IQ3_XXS | 42.6 | 27.4 |
| MiMo-V2.6-Flash-MOPD BPW2.5 | 5.4 | 5.1-5.8 |
| MiMo-V2.5 UD-IQ2_XXS | 5.9 | 5.7-6.4 |
| GLM-5.3-Flash UD-IQ2_XXS (two cards) | 4.5-5.8 | 4.0-5.4 |
| MiniMax M3.1 Flash UD-IQ2_XXS (two cards) | 2.9-3.8 | 2.8-3.1 |
| Nemotron 3.5 Bolt UD-IQ3_XXS | 34.0 | 26.2 |
| Nemotron 3.5 Lightning UD-IQ3_XXS / UD-Q4_K_XL | 78.6 / 24.0 | 65.3 / 40.2 |
| Gemma 4 26B-A4B UD-IQ3_XXS / UD-Q4_K_XL | 92.4 / 84.0 | 90.5 / 54.8 |
| Flint UD-IQ3_XXS / UD-Q4_K_XL | 113.1 / 71.9 | 102.6 / 58.5 |
| LFM2.5-24B-A2B UD-Q4_K_XL | 75.9 | 105.1 |
| LFM2.5-8B-A1B UD-Q4_K_XL | 305.5 | 305.8 |
| NemoChonk Nano UD-IQ2_XXS / UD-IQ3_XXS | 45.1-47.1 / 31.7-32.1 | 57.2 / 33.1 |
| **Spark** (128 GB shared) | | |
| GLM-5.3-Flash UD-IQ3_XXS | 19.8* (13.3 without drafting) | 10.85 |
| GLM-5.3-Flash UD-IQ4_XS | 12.4* (9.3 without drafting) | 3.52 |
| Qwen4-35B-A3B UD-Q4_K_XL | 55.3-55.4 | 58.8 |
| Flint / Gemma 4 / Lightning UD-Q4_K_XL | 73.2 / 59.3 / 66.9 | 76.0 / 57.5 / 69.6 |
| Swift 1.5 IQ3_XXS | 35.2 | 36.0 |
| NemoChonk Nano UD-Q4_K_XL | 31.9-32.2 | 32.6 |
| **Jetson** (8 GB shared) | | |
| LFM2.5-24B-A2B UD-IQ3_XXS | 6.9 | 4.8 |
| LFM2.5-8B-A1B UD-Q4_K_XL / UD-IQ3_XXS | 16.6 / 20.3 | 17.2 / 20.5 |
| **M1 Ultra** (64 GB), with / without drafting where two | | |
| Qwen3.6-35B-A3B (Unsloth) UD-IQ4_XS | 149.6* / 92.0 | 150.1* / 90.3 |
| Qwen3.6-35B-A3B (bartowski) IQ4_XS | 159.7* / 95.8 | 146.1* / 96.1 |
| KAT-Coder-V2.5-Dev i-quality-v2 | 131.6* / 91.0 | 106.8* / 89.6 |
| Ornith-1.5-35B-A3B IQ4_XS | 109.8* / 96.1 | 96.2* / 96.1 |
| Nemotron 3.5 Bolt UD-Q3_K_XL | 37.5 | 38.5 (but it cannot read a prompt) |
| Flint / Gemma 4 / Lightning UD-Q4_K_XL | 84.4 / 85.2 / 89.9 | 77.8 / 86.7 / 92.1 |
| LFM2.5-24B-A2B UD-IQ3_XXS / LFM2.5-8B-A1B UD-Q4_K_XL | 104.3 / 185.3 | 108.7 / 169-190 |
| NemoChonk Nano UD-IQ2_XXS | 51.4 | 48.3-48.4 |
| **M4 Air** (32 GB), with / without drafting where two | | |
| Qwen3.6-35B-A3B (Unsloth) UD-IQ4_XS | 60.8* / 33.2 | 47.6* / 28.9 |
| Ornith-1.5-35B-A3B IQ4_XS | 49.3* / 40.9 | 36.1* / 35.3 |
| Flint UD-IQ3_XXS / UD-Q4_K_XL | 42.2 / 16.7-19.1 | 41.0 / 20.8 |
| Gemma 4 UD-IQ3_XXS / UD-Q4_K_XL | 28.8 / 24.0 | 26.8 / 24.1 |
| Lightning UD-IQ3_XXS / LFM2.5-24B-A2B UD-IQ3_XXS | 25.9 / 59.0 | 26.0 / 58.1 |
| **Mac mini** (8 GB, macOS 11) | | |
| Flint UD-IQ3_XXS | 8.7 | 2.96 |
| Gemma 4 UD-IQ3_XXS | 8.4 | 6.4 |
| LFM2.5-24B-A2B UD-IQ3_XXS | 11.7 | 8.8-10.6 |
| LFM2.5-8B-A1B UD-Q4_K_XL | 26.0-28.4 | 43.8 |

In short:
- **When the model doesn't fit on the graphics card, MoMoE is well ahead.** On the PC: Flash-Next 3x, Ornith-35B 2x,
  Ornith-122B 4x, Ling-3.0-flash 1.2x. Also GLM on the Spark, LFM2.5-24B on the Jetson, and the three larger models
  on the Mac mini.
- **When the whole model fits in memory, the two are about the same.**
- **When the model is larger than the RAM too, they are about the same,** both waiting for the SSD (MiMo on the PC).
- **llama.cpp is ahead in a few places:** Lightning UD-Q4_K_XL, LFM2.5-24B and NemoChonk UD-IQ2_XXS on the PC
  (NemoChonk: llama.cpp's own expert cache), and LFM2.5-8B on the Mac mini. Lightning UD-Q4_K_XL wrote 38.7 tok/s on
  the PC in October and 24.0 since an engine change in December, not found yet (its UD-IQ3_XXS got faster).

## Install

One line installs a ready-made MoMoE, with nothing to compile, then starts setup, which asks which model to install.

On Linux with an NVIDIA card (x86-64, or ARM64 such as the DGX Spark), or on an Apple Silicon Mac (macOS 12 or newer):

```sh
curl -fsSL https://rampart.dev/install-momoe.sh | sh
```

On Windows with an NVIDIA card, in PowerShell:

```powershell
irm https://rampart.dev/install-momoe.ps1 | iex
```

It installs into `momoe` in your home folder. Running it again, or `./update.sh` in that folder, updates MoMoE to the
newest release and keeps your models, settings and Python packages. The
NVIDIA card needs to be an RTX 20 series or newer with a current driver; the installer says if yours needs an update.

### From source

To try an AMD card, or to follow the newest changes, clone it and let setup compile it. You need:
- an NVIDIA card, RTX 20 series or newer, or an Apple Silicon Mac;
- enough RAM for the model;
- Python 3 (3.10 or newer on a Mac: `brew install python`);
- a C++ compiler and, with NVIDIA, the CUDA toolkit (on a Mac: `xcode-select --install`). Setup checks your machine
  and offers to install what is missing.

```sh
git clone https://github.com/aflin/momoe.git
cd momoe
./momoe setup                         # check the machine, choose a model, compile the engine, download, start
sudo ln -s "$PWD/momoe" /usr/local/bin/momoe    # optional: run momoe from any folder
```

Setup asks for a name for the model's config (for example `ornith-8gb`) and starts the server in the background.
`./setup.sh --check` lists what fits your computer.

Some models take more disk space than their download: on a PC with an NVIDIA card, Qwen4-35B-A3B is prepared once
for its engine, which adds about 25 GB beside the model.

### A model that is not in the list

Setup can also install a GGUF it does not list, if the engines support its architecture: a fine-tune, or another
uploader's version of a listed model. Name the Hugging Face repository and the size, or give a file you have:

```sh
momoe setup --gguf hf:bartowski/Qwen3.8-Flash-Next-GGUF:IQ3_XXS   # bartowski's version of Flash-Next
momoe setup --gguf hf:bartowski/Qwen3.8-Flash-Next-GGUF           # lists the repository's sizes
momoe setup --gguf /data/models/Model-IQ3_XXS-00001-of-00002.gguf
```

Setup checks the file before downloading it, and stops early if it can't run it. A repository that asks you to
accept terms needs a Hugging Face token (`HF_TOKEN` or `hf auth login`; setup asks if there is none). The model runs
with the settings of the closest listed model. Which architectures work, and more: [docs/INSTALL.md](docs/INSTALL.md#your-own-gguf).

## Use

```sh
momoe list                            # the configs in config/
momoe start ornith-8gb                # start one (.json can be left off)
momoe start                           # asks which one, when there are several
momoe status                          # what is running, and where
momoe log                             # follow the server's and the engine's logs (Ctrl+C ends)
momoe run claude                      # Claude Code, connected to it (also: codex, opencode)
momoe run unsloth                     # Unsloth Studio with a "MoMoE" provider
momoe run lmstudio                    # LM Studio, with the plugin it needs installed and set up
momoe run claude --config ornith-8gb  # start that config first if nothing is running
momoe stop
momoe remove ornith-8gb               # delete a model: its files, the config and its logs (asks first)
```

- **`momoe run`** starts the server if it isn't running, and gives the tool its settings for that run only. It
  installs nothing: if the tool is missing, it says how to install it.
- **`momoe run unsloth`** offers to turn on the config's `"restore_thinking"` setting. Unsloth Studio needs it, or
  every new message makes the model read much of the conversation again.
- **`momoe remove`** lists what it will delete and asks first. Files other configs also use are kept unless you say
  otherwise. It only touches `models/`, `packs/`, `config/` and `logs/`.
- **Pictures** are off unless asked for: `momoe setup --vision yes` adds them, for every model that can read pictures.
- **Other apps:** any OpenAI- or Anthropic-compatible app can use `http://127.0.0.1:<port>/v1` (`momoe status` shows
  the port). The server only accepts connections from this computer. To reach it from another device, give `--host`
  together with `--api-key`, for example `momoe start ornith-8gb --host 0.0.0.0 --api-key KEY` (add `--save` to keep
  them in the config).
- **Every option** of `momoe`, setup, the config file and the engines: [docs/OPTIONS.md](docs/OPTIONS.md).

### Logs

Every log is in `logs/`: `logs/server.log` for the server (a line per answer, with its speed) and `logs/<config>.log`
for the engine.

```sh
momoe log                             # the last 20 lines of the server's and the engine's logs, then follow them
momoe log server                      # one log: server, engine, unsloth or lmstudio (all: the four)
momoe log -n 100                      # start from the last 100 lines
momoe log --no-follow                 # print the last lines and stop
```

## Two cards

Two NVIDIA cards can share a model in two ways:
- **Layer split:** each card runs part of the model's layers. Setup does this by itself for GLM-5.3-Flash and MiniMax
  M3.1 Flash on two smaller cards.
- **Helper tier:** the second card holds the experts the main card has no room for. Usually the faster choice.

Setup writes either with `--gpus a,b` (and `--helper-tier`). More: [docs/SECOND_GPU.md](docs/SECOND_GPU.md).

Measured with Flash-Next and Swift 1.5 (both IQ3_XXS) on an RTX 4070 Ti plus an RTX 3060 12 GB, 2026-12-04
([bench/results/2026-12-04-two-cards](bench/results/2026-12-04-two-cards)):

| | Flash-Next: 4070 Ti alone | Layer split | Helper tier | Swift: 4070 Ti alone | Layer split | Helper tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| writes, short chat (tok/s) | 64 | 68 | 74 | 63 | 65 | 74 |
| writes, agent session (tok/s) | 71 | 69 | 84 | 71 | 68 | 80 |
| reads, 4K-token prompt (tok/s) | 1,143 | 1,067 | 1,455 | 1,132 | 1,055 | 1,424 |
| reads, 16K-token prompt (tok/s) | 2,123 | 1,669 | 1,870 | 2,126 | 1,671 | 1,849 |
| agent turn, first token | 3.4 s | 3.4 s | 2.5 s | 3.4 s | 3.4 s | 2.5 s |

With the helper tier, these models write 13-18% faster than on one card, read 4K prompts about 27% faster, and start
agent turns 0.9 s sooner; only 16K-token prompts read about 13% slower. It also leaves more of the computer's memory
free. The layer split writes about as fast as one card and reads prompts slower.

For the Qwen3.6 family (Qwen3.6, Ornith-1.5-35B, KAT-Coder) a second card is no clear gain, because one 12 GB card
already holds most of the model; it is used only when asked for. Those measurements:
[design/benchmark-notes.md](design/benchmark-notes.md#the-two-card-measurements).

## Where things are

| Folder | What |
| --- | --- |
| `config/` | the model configs setup writes (yours; not in git) |
| `models/`, `packs/`, `mtp/` | the downloaded models and what setup prepares from them (not in git) |
| `engine/` | the compiled Strata engines |
| `build-cuda/`, `build-metal/` | MoMoE's compiled engines |
| `engine-q4/` | upstream Strata's engine for Qwen4-35B-A3B on a PC |
| `logs/` | every log |
| `design/` | MoMoE's design notes: how things work, and what was measured, chosen or rejected |
| `bench/results/` | the measurements behind the tables, with the scripts |
| `docs/` | Strata's documentation. Most of it applies; it says "Strata" where MoMoE has its own name |

## Credits

- **MoMoE**: its CUDA and Metal engines (`momoe-cuda`, `momoe-metal`: [src/metal](src/metal/README.md)), built on ggml,
  and the changes to Strata's engine, server and installer (the Qwen3.6 family's support began as
  [#1402](https://github.com/Niko1221/Strata/pull/1402)).
- **[Strata](https://github.com/Niko1221/Strata)**, by Niko1221 and the Strata contributors: the engines MoMoE runs
  for Flash-Next, the Qwen3.6 family, Qwen4 on a PC, DeepSeek and Inkling, and the server, the installer, the
  documentation and the paper MoMoE's grew from.
- Changes taken from other Strata forks and open pull requests, credited to their authors:
  - [Asofwar/Strata](https://github.com/Asofwar/Strata) by Asofwar: the Qwen3.6 decode-path speedups, the fast
    256 x 8 router on CUDA and the control-vector fix (three commits, under their own name).
  - [#2674](https://github.com/Niko1221/Strata/pull/2674) by Scott Page ([page1](https://github.com/page1)): the
    server logs a reply that ended after its thinking with no text and no tool call.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)**, by the ggml authors: the ggml library under
  `momoe-cuda` and `momoe-metal` (in [src/metal/ggml](src/metal/ggml), with MoMoE's additions listed in its
  `README.momoe`), the model code their graphs for Nemotron, GLM-5.3, LFM2.5, Flint, Gemma 4, Ling-3.0-flash,
  DeepSeek-V4.1, MiMo and MiniMax M3 follow, and the GGUF format, the quantization kernels and the image encoder Strata builds on.
- The models' authors and quantizers listed above: the Qwen team, ISTA-DASLab, ukisai, Unsloth, bartowski, Ornith AI,
  Myric, NVIDIA, Z.ai, Liquid AI, Recursive, Google, inclusionAI, DeepSeek, Xiaomi, AesSedai and MiniMax.

## License

MIT: see [LICENSE](LICENSE), which holds Strata's copyright notice and MoMoE's own. The copy of ggml in
[src/metal/ggml](src/metal/ggml) keeps its own MIT license (the ggml authors), beside it.
