# Inkling-2-Mini

Thinking Machines' Inkling-2-Mini (Apache-2.0): 26B weights, 3.4B active for each token, and some of its layers run
three times. MoMoE runs it on a PC with an NVIDIA card, on a GPU that shares the system's memory (the DGX Spark) and on an
Apple Silicon Mac through upstream Strata's own engine for it, `strata-inkling` (CUDA, or Metal on a Mac)
0.1.71 (`src/inkling2`, copied from Strata at 8db8753d5, after 0.2.23, with two changes of MoMoE's: see Long prompts and
Images), with Unsloth's GGUF files.

```sh
./momoe setup --family inkling2                 # asks the version and whether you want images
./momoe setup --family inkling2 --model UD-IQ4_XS --vision yes --yes
```

## What setup does

- Picks the version by RAM: UD-IQ4_XS from 24 GB, UD-IQ3_XXS from 16 GB, UD-Q2_K_XL below. UD-Q4_K_XL and UD-Q8_K_XL
  are offered too.
- Downloads the file from `unsloth/Inkling-2-Mini-GGUF` at a pinned revision and checks its size and SHA-256
  (`--gguf-dir DIR` for a file you have).
- Compiles `strata-inkling` for your cards, or its Metal build on a Mac, into `engine-inkling/` (about 5 minutes, once;
  again with `./update.sh` when its sources change). On a Mac and the Spark, Inkling is the last entry of setup's menu.
- Writes the tokenizer from the model file (the engine's `--export-tokenizer`) and the config: `"arch":
  "inkling2_loop"`, a 32K context, drafting off.

## The versions

On firefly: RTX 4070 Ti (12 GB), Ryzen 9 5950X, 62 GB of RAM. Writing and prompt reading from the engine's `--bench`
at a 512 / 4,096 / 16,384-token prompt, one card, drafting off (runs on different hours of the same day differed by up
to 5%); closeness from `--kld-eval` against UD-Q8_K_XL on 1,000 tokens of docs, Python and C++.

| Version | File | Experts on the card | Writing (tok/s) | Prompt (tok/s) | KL vs Q8 | Same next word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q2_K_XL | 9.1 GB | 2,678 of 3,072 | 79.5 / 71.2 / 27.0 | 1,005 / 980 / 912 | 0.0936 | 87.2% |
| UD-IQ3_XXS | 11.7 GB | 2,047 | 71.2 / 59.2 / 24.9 | 636 / 626 / 597 | 0.0396 | 91.0% |
| UD-IQ4_XS | 15.7 GB | 1,399 | 47.0 / 42.6 / 20.7 | 590 / 579 / 555 | 0.0066 | 96.3% |
| UD-Q4_K_XL | 17.6 GB | 1,448 | 44.4 / 39.0 / 19.2 | 566 / 557 / 536 | 0.0060 | 96.5% |
| UD-Q8_K_XL | 22.9 GB | 1,282 | 32.4 / 26.3 / 15.6 | 385 / 381 / 369 | 0 | 100% |

Writing slows with a long conversation because most of its K/V cache is in RAM on a 12 GB card (UD-IQ4_XS: 5,376 of
32,768 tokens in VRAM); two cards hold more (see Two cards).

All five answered the server checks right: facts, tool calls (whole and streamed, the answer after the tool's result,
the Anthropic API), a picture, and 4 of 4 arithmetic questions.

Through the server (UD-IQ4_XS): 44.7-46.5 tok/s writing a code answer; a 4,359-token prompt in 9.4 s, and the next turn
of that conversation reads only its 15 new tokens. A Claude Code session (`./momoe run claude`, a 128K context) fixed two
bugs in a small Python project and added a method with its test in 10 turns (108 s): its first 15,567-token prompt read
in 28 s, every later turn only its new tokens, writing at 17-19 tok/s with 16-18K tokens of context.

## The DGX Spark and a Mac

Measured the same way (raw numbers: [bench/results/2026-11-27-inkling](../bench/results/2026-11-27-inkling)). Every
expert is in memory on both.

| Machine, version | Prompt (512 / 4K / 16K) | Writing (512 / 4K / 16K) | Through the server |
| --- | ---: | ---: | --- |
| DGX Spark (GB10, 121 GB), UD-IQ4_XS | 1,118 / 1,443 / 1,412 | 51.0 / 50.3 / 37.0 | 51.5 tok/s; 4,359-token prompt 3.3 s |
| DGX Spark, UD-Q8_K_XL | 669 / 801 / 813 | 44.0 / 42.2 / 37.3 | |
| Mac Studio M1 Ultra 64 GB, UD-IQ4_XS | 631 / 539 / 431 | 39.4 / 39.1 / 35.4 | 41.6 tok/s; 4,359-token prompt 8.0 s |
| Mac Studio M1 Ultra 64 GB, UD-Q8_K_XL | 479 / 545 / 433 | 38.0 / 38.8 / 35.1 | |
| MacBook Air M4 32 GB, UD-IQ4_XS | 82 / 123 / 76 | 14.4 / 13.8 / 12.2 | 14.8 tok/s; 4,359-token prompt 45.9 s |

On these the engine reads pictures on the GPU: a 640x400 picture answered in 3.8 s (10.8 s on the M4 Air). Four requests at once: 90.0 tok/s in
all on the Spark (47.5 one after another), 71.0 on the M1 Ultra (39.4). On the Mac UD-Q8_K_XL is nearly as fast as
UD-IQ4_XS and closer to the original (22.8 against 17.8 GiB of Metal memory). On the M4 Air (a 10-core GPU) everything
works but slowly; a 128K context fits (20.8 GiB of Metal memory, 14.2 tok/s), 256K does not (about 27 GiB, over its
25 GiB GPU working set).

## Long prompts

The engine reads a prompt's attention with buffers it made on the first long chunk, and only when about 300 MiB were
still free beside them. On a 12 GB card its memory plan had given that room to the K/V cache, so it read every prompt
with its one-token kernel instead, whose cost grows with the context: UD-Q8_K_XL read a 16K-token prompt at 89 tok/s, and
plain 0.1.70 UD-IQ4_XS at 140. MoMoE's change: the plan keeps the buffers' room and the engine makes them at the end of
the load. Now (`--bench`, RTX 4070 Ti): UD-Q8_K_XL 369 tok/s at 16K, UD-IQ4_XS 555, with 5,376 K/V tokens in VRAM
(writing at 16K 20.7 tok/s, where 0.1.69's plan wrote 18.9).

## Thinking

Inkling thinks at every level of `reasoning_effort` (none, minimal, low, medium, high, xhigh, max; low by default). When
a request names no budget, the server holds its thinking to upstream's default for the level: 1,024 tokens at none and
minimal, 2,048 at low, 4,096 at medium, 8,192 at high, 16,384 above. Then it closes the thinking with a short
sentence and the model answers. If the model starts thinking again, it gets 512 more tokens and is then told to
answer. A request's own `reasoning_budget_tokens` wins.

## Drafting

Opt-in: `setup --draft on` (or yes at setup's question) downloads incoai's DFlash 2 drafter (0.99 GB, pinned) as
`dflash2.safetensors` beside the model and writes `"drafting": "dspark"` in the config. It speeds up chat where every
expert is on the card(s), and **does not help agent work** (Claude Code, tool calls, code edits): the drafter guesses
that text less well, and at agent-length contexts each window costs more. The server's benchmark, UD-IQ4_XS
([bench/results/2026-11-28-inkling-draft](../bench/results/2026-11-28-inkling-draft)):

| Machine | Chat, thinking off | Chat, thinking on | Agent session |
| --- | ---: | ---: | ---: |
| RTX 4070 Ti + RTX 3060 (`ep2`, every expert on the cards) | 50.6 -> 71.4 | 51.4 -> 94.6 | 24.0 -> 23.4 |
| RTX 4070 Ti alone | | 46.9 -> 46.0 | 24.7 -> 23.9 |
| DGX Spark | 52.6 -> 62.6 | 53.1 -> 78.8 | 47.7 -> 46.6 |

Prompts read 1-12% slower with it. On a Mac it does not run: the Metal engine takes the drafter only beside upstream's
SQ-20 `.strata` pack, not a GGUF. The older draft head (DSpark, `mtp.safetensors`) was slower on the RTX 4070 Ti with
0.1.69: 37.7, 43.9 and 35.5 tok/s against 45.0, 49.3 and 44.7 without it.

## Images

Opt-in (`--vision yes`, or setup's question). The engine reads pictures itself from upstream's picture reader file,
`Inkling-2-Mini-Vision-v2.strata` (0.64 GB, from `strata-engine/Inkling-2-Mini-Strata`; a v1 file from an earlier
install is used as it is: the same weights). Unsloth's `mmproj` files are llama.cpp's and this engine does not read
them.

- On a card under 24 GB the engine reads pictures on the CPU: about 6-8 s for 640x400 on the Ryzen 9 5950X. While it
  reads one, other requests wait. Its GPU reader (`--vision-reader gpu`) held back 1 GB from the experts on the RTX
  4070 Ti, then ran out of memory and read every picture on the CPU anyway, so it is not used there.
- A picture over 0.8 MP is made smaller first (upstream measured 55 s for 0.75 MP and 743 s for 3 MP on its CPU). A 6
  MP photo took 26.8 s in all. `"inkling_image_max_mp"` in the config sets the size (0: no limit).
- A follow-up question about a picture does not read it again: MoMoE's change to the engine reuses a prompt with
  pictures where the pictures in the reused part are the same ones (compared by their pixels). Measured: the follow-up
  reused 309 of its 324 tokens, 1.2 s against 7.8 s; the same conversation with another picture of the same size read
  the new one.

## Several requests at once

`--parallel N` in setup (or `"parallel": N` in the config): up to N requests decode together. Each slot takes VRAM
from the expert cache (4 slots: 1,284 -> 1,159 slots of experts). Four at once gave 64.5 tok/s in all against 37.3 one
after another, each one taking about twice as long as alone. One at a time is the default.

Each slot keeps its conversation for the next turn. The engine resumes a conversation where its previous prompt
ended, so the server sends a next turn to the slot whose last prompt starts it, and a pass that continues after a
thinking budget's wrap-up stays in its slot. Measured: two conversations and a short side request in turn, and both
next turns read only their new tokens.

## Two cards

Setup writes every chosen card into the config, and the server runs them as a main card and a helper: each layer's
experts are shared between the two (expert parallel, the engine's `--layer-split ep2`), the faster card first. The
engine's own choice for two different cards is a layer split (each card a share of the layers); `"layer_split": "auto"`
in the config asks for that. Measured with the RTX 4070 Ti and an RTX 3060 (12 GB, driving the display).

The engine's `--bench`, prompt reading and writing in tok/s at a 512 / 4,096 / 16,384-token prompt:

| | Experts on the cards | Prompt | Writing |
| --- | ---: | ---: | ---: |
| UD-IQ4_XS, one card | 1,399 | 590 / 579 / 555 | 47.0 / 42.6 / 20.7 |
| UD-IQ4_XS, layer split (before the Long prompts fix) | all 3,072 | 652 / 615 / 585 | 44.7 / 43.2 / 40.4 |
| UD-IQ4_XS, main + helper | all 3,072 | 984 / 910 / 859 | 50.9 / 49.2 / 47.0 |
| UD-Q8_K_XL, one card | 1,282 | 385 / 381 / 369 | 32.4 / 26.3 / 15.6 |
| UD-Q8_K_XL, layer split (before the fix) | 2,319 | 277 / 145 / 55 | 40.2 / 29.5 / 15.6 |
| UD-Q8_K_XL, main + helper | 2,819 | 630 / 594 / 554 | 38.9 / 36.3 / 17.3 |

Through the server, main + helper: UD-IQ4_XS writes a code answer at 50.1 tok/s (one card 46.0) and reads a
4,359-token prompt in 5.2 s (one card 9.4); UD-Q8_K_XL 38.1 tok/s and 8.4 s (one card 30.4 and about 12). Answers,
tool calls, pictures and the reused follow-up as on one card.

## Reusing the conversation

Each request's prompt-end checkpoint lets the next turn read only its new tokens, even when the client sends the history
back otherwise than the model wrote it (an agent drops the hidden thinking). A later pass of a request (the thinking
budget's wrap-up) keeps that checkpoint: the server sends the engine `ckpt=0` for it, as upstream's does. Measured on a
4,355-token conversation, one card, layer split and main + helper, UD-IQ4_XS and UD-Q8_K_XL: the same prompt again, the
next turn as written and the next turn with the thinking dropped each reused all but the new tokens (before `ckpt=0`, a
reply that reached its budget left the turn after it with nothing reused).

## Not yet

- AMD and Intel: the engine has those backends upstream; MoMoE builds and tests CUDA and Metal only.
