# Inkling-2-Mini

Thinking Machines' Inkling-2-Mini (Apache-2.0): 26B weights, 3.4B active for each token, and some of its layers run
three times. MoMoE runs it on a PC with an NVIDIA card through upstream Strata's own engine for it, `strata-inkling`
(`src/inkling2`, copied from Strata at b28ca95e3), with Unsloth's GGUF files.

```sh
./momoe setup --family inkling2                 # asks the version and whether you want images
./momoe setup --family inkling2 --model UD-IQ4_XS --vision yes --yes
```

## What setup does

- Picks the version by RAM: UD-IQ4_XS (15.7 GB, the one measured here) from 24 GB, UD-IQ3_XXS from 16 GB, UD-Q2_K_XL
  below. UD-Q4_K_XL and UD-Q8_K_XL are offered too. Only UD-IQ4_XS is measured in MoMoE.
- Downloads the file from `unsloth/Inkling-2-Mini-GGUF` at a pinned revision and checks its size and SHA-256
  (`--gguf-dir DIR` for a file you have).
- Compiles `strata-inkling` for your cards into `engine-inkling/` (about 5 minutes, once; again with `./update.sh` when
  its sources change).
- Writes the tokenizer from the model file (the engine's `--export-tokenizer`) and the config: `"arch":
  "inkling2_loop"`, a 32K context, drafting off.

## Measured

On firefly: RTX 4070 Ti (12 GB), Ryzen 9 5950X, 62 GB of RAM, UD-IQ4_XS, through MoMoE's server, greedy.

| | |
| --- | --- |
| Writing (code answer, 600 tokens) | 44.7-45.9 tok/s |
| Reading a 4,359-token prompt | 9.0 s (483 tok/s) |
| The next turn of that conversation | 15 new tokens read, 0.18 s |
| Four requests at once (`--parallel 4`) | 65.1 tok/s in all, against 38.0 one after another |
| A 640x400 picture | about 6 s to read it, 8.9 s for the answer |

The engine's own benchmark gives the same speed for MoMoE's build and upstream's: 55.0 tok/s writing, 599 / 590 tok/s
prompt reading at 512 tokens. About 1,400 of the 3,072 experts fit on the card; the others stay in pinned RAM and the
card reads them from there.

Checked: answers, tool calls (whole and streamed, the answer after the tool's result, the Anthropic API), the thinking
budget, pictures, and parallel requests.

## Thinking

Inkling thinks at every level of `reasoning_effort` (none, minimal, low, medium, high, xhigh, max; low by default). When
a request names no budget, the server holds its thinking to upstream's default for the level: 1,024 tokens at none and
minimal, 2,048 at low, 4,096 at medium, 8,192 at high, 16,384 above. Then it closes the thinking with a short
sentence and the model answers. If the model starts thinking again, it gets 512 more tokens and is then told to
answer. A request's own `reasoning_budget_tokens` wins.

## Drafting

Off. Inkling's draft head (DSpark, `mtp.safetensors`) was slower on the RTX 4070 Ti: 37.7, 43.9 and 35.5 tok/s against
45.0, 49.3 and 44.7 without it. `"drafting": "dspark"` in the config and `--dspark FILE` in its args turn it on.

## Images

Opt-in (`--vision yes`, or setup's question). The engine reads pictures itself from upstream's picture reader file,
`Inkling-2-Mini-Vision.strata` (0.64 GB, from `strata-engine/Inkling-2-Mini-Strata`). Unsloth's `mmproj` files are
llama.cpp's and this engine does not read them.

- On NVIDIA cards the engine reads pictures on the CPU: about 6 s for 640x400 on the Ryzen 9 5950X. While it reads
  one, other requests wait.
- A picture over 0.8 MP is made smaller first (upstream measured 55 s for 0.75 MP and 743 s for 3 MP on its CPU). A 6
  MP photo took 26.8 s in all. `"inkling_image_max_mp"` in the config sets the size (0: no limit).
- A follow-up question about a picture reads the picture again.

## Several requests at once

`--parallel N` in setup (or `"parallel": N` in the config): up to N requests decode together. Each slot takes VRAM
from the expert cache (4 slots: 1,284 -> 1,159 slots of experts). Measured above: four at once give 65.1 tok/s in
all, but each one takes about twice as long as alone. One at a time is the default.

Each slot keeps its conversation for the next turn. The engine resumes a conversation where its previous prompt
ended, so the server sends a next turn to the slot whose last prompt starts it. Measured: two conversations and a
short side request in turn, and both next turns read only their new tokens.

## Not yet

- Several cards: setup writes them into the config and the engine splits the layers across them, but it is not
  measured in MoMoE.
- AMD, Intel and Mac: the engine has those backends upstream; MoMoE builds and tests only CUDA.
