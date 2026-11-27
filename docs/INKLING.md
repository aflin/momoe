# Inkling-2-Mini

Thinking Machines' Inkling-2-Mini (Apache-2.0): 26B weights, 3.4B active for each token, and some of its layers run
three times. MoMoE runs it on a PC with an NVIDIA card through upstream Strata's own engine for it, `strata-inkling`
0.1.70 (`src/inkling2`, copied from Strata 0.2.23 at 4560d0379, with one change of MoMoE's: see Images), with
Unsloth's GGUF files.

```sh
./momoe setup --family inkling2                 # asks the version and whether you want images
./momoe setup --family inkling2 --model UD-IQ4_XS --vision yes --yes
```

## What setup does

- Picks the version by RAM: UD-IQ4_XS from 24 GB, UD-IQ3_XXS from 16 GB, UD-Q2_K_XL below. UD-Q4_K_XL and UD-Q8_K_XL
  are offered too.
- Downloads the file from `unsloth/Inkling-2-Mini-GGUF` at a pinned revision and checks its size and SHA-256
  (`--gguf-dir DIR` for a file you have).
- Compiles `strata-inkling` for your cards into `engine-inkling/` (about 5 minutes, once; again with `./update.sh` when
  its sources change).
- Writes the tokenizer from the model file (the engine's `--export-tokenizer`) and the config: `"arch":
  "inkling2_loop"`, a 32K context, drafting off, and `"env": {"STRATA_INK_DRAFTER": "dspark"}` (see Long prompts).

## The versions

On firefly: RTX 4070 Ti (12 GB), Ryzen 9 5950X, 62 GB of RAM. Writing and prompt reading from the engine's `--bench`
(a 512 / 4,096-token prompt); closeness from `--kld-eval` against UD-Q8_K_XL on 1,000 tokens of docs, Python and C++.

| Version | File | Experts on the card | Writing (tok/s) | Prompt (tok/s) | KL vs Q8 | Same next word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q2_K_XL | 9.1 GB | 2,678 of 3,072 | 81.1 / 74.7 | 1,017 / 982 | 0.0936 | 87.2% |
| UD-IQ3_XXS | 11.7 GB | 2,047 | 74.2 / 64.3 | 643 / 626 | 0.0396 | 91.0% |
| UD-IQ4_XS | 15.7 GB | 1,399 | 51.9 / 44.7 | 584 / 579 | 0.0066 | 96.3% |
| UD-Q4_K_XL | 17.6 GB | 1,448 | 49.3 / 44.5 | 534 / 519 | 0.0060 | 96.5% |
| UD-Q8_K_XL | 22.9 GB | 1,282 | 35.0 / 32.6 | 370 / 360 | 0 | 100% |

All five answered the server checks right: facts, tool calls (whole and streamed, the answer after the tool's result,
the Anthropic API), a picture, and 4 of 4 arithmetic questions.

Through the server (UD-IQ4_XS): 44.7-46.5 tok/s writing a code answer; a 4,359-token prompt in 9.4 s, and the next turn
of that conversation reads only its 15 new tokens.

## Long prompts

0.1.70, with no drafter, gives the VRAM it held for one to the K/V cache. Writing gets faster, but a prompt longer
than about 8K tokens is read far slower (UD-IQ4_XS, `--bench`):

| | K/V in VRAM | 7K prompt | 16K prompt | Writing at 16K |
| --- | ---: | ---: | ---: | ---: |
| 0.1.70 as shipped | 7,936 tokens | 519.8 tok/s | 139.6 tok/s | 23.7 tok/s |
| with `STRATA_INK_DRAFTER=dspark` | 3,584 tokens | - | 551.0 tok/s | 18.9 tok/s |
| 0.1.69 | 3,584 tokens | 567.6 tok/s | 558.6 tok/s | 18.9 tok/s |

Setup writes `STRATA_INK_DRAFTER=dspark` into the config, which keeps 0.1.69's memory plan (drafting stays off: the
engine gets `--draft off`). Remove it from the config's `env` for the faster writing if your prompts stay short.

## Thinking

Inkling thinks at every level of `reasoning_effort` (none, minimal, low, medium, high, xhigh, max; low by default). When
a request names no budget, the server holds its thinking to upstream's default for the level: 1,024 tokens at none and
minimal, 2,048 at low, 4,096 at medium, 8,192 at high, 16,384 above. Then it closes the thinking with a short
sentence and the model answers. If the model starts thinking again, it gets 512 more tokens and is then told to
answer. A request's own `reasoning_budget_tokens` wins.

## Drafting

Off. The older draft head (DSpark, `mtp.safetensors`) was slower on the RTX 4070 Ti with 0.1.69: 37.7, 43.9 and 35.5
tok/s against 45.0, 49.3 and 44.7 without it. 0.1.70's drafter (DFlash 2) is not measured in MoMoE.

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
| UD-IQ4_XS, one card | 1,399 | 590 / 579 / 551 | 47.6 / 40.9 / 18.9 |
| UD-IQ4_XS, layer split | all 3,072 | 652 / 615 / 585 | 44.7 / 43.2 / 40.4 |
| UD-IQ4_XS, main + helper | all 3,072 | 988 / 923 / 856 | 50.8 / 49.3 / 37.8 |
| UD-Q8_K_XL, one card | 1,282 | 367 / 361 / 89 | 31.4 / 28.1 / 17.4 |
| UD-Q8_K_XL, layer split | 2,319 | 277 / 145 / 55 | 40.2 / 29.5 / 15.6 |
| UD-Q8_K_XL, main + helper | 2,819 | 599 / 561 / 109 | 38.7 / 37.2 / 19.4 |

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

A prompt of 16K tokens is read slowly with UD-Q8_K_XL in every placement, as with UD-IQ4_XS on one card without
`STRATA_INK_DRAFTER=dspark`: the engine reads a long prompt slowly when its K/V in VRAM is mid-sized (5,632 tokens for
UD-Q8_K_XL on one card, in 0.1.69 as in 0.1.70: 88.9 / 88.5 tok/s). Reported upstream.

## Not yet

- AMD, Intel and Mac: the engine has those backends upstream; MoMoE builds and tests only CUDA.
