# 2026-11-27: GigaChat4-37B-A4B on the PC

Giga's GigaChat4-37B-A4B (ai-sage's GGUFs at 67a25353, Q4_K_M, 23.3 GB): 37B parameters, 4B active; 24 Gated DeltaNet
blocks and 8 MLA blocks (RoPE with YaRN on 64 of the key's 192 dimensions, a sigmoid output gate) with a lightning
indexer that keeps the 2,048 best positions for each token, every norm gated by a rank-16 LoRA, 192 experts (top-8,
sigmoid router) and a shared one, 1 dense lead block, one MTP block (not run yet). llama.cpp's `gigachat4` (PR #32767);
MoMoE runs it on its ggml engine (src/metal: `giga`). License: non-commercial use by individuals only.

Machine: firefly, RTX 4070 Ti 12 GB (sm_89), Ryzen 9 5950X, 63 GB of RAM, CUDA 13.0, driver 580.178.04.

## Against llama.cpp

llama.cpp's PR branch (0541e50e2) on the same card, `--n-cpu-moe 20`, its greedy answer with the top-20
log-probabilities (`llref.sh`; the `.prompt` and `.tok` files here, the `.kl` files are not kept). KL over 199 steps fed
llama.cpp's own tokens, MoMoE in 512-token chunks as llama.cpp's batches:

| Prompt | KL mean / p99 | Same top token |
| --- | --- | ---: |
| code (36 tokens) | 0.0027 / 0.0745 | 99.5% |
| medical (49 tokens) | 0.0027 / 0.0609 | 100% |
| a document (1,555 tokens) | 0.0046 / 0.0774 | 98.5% |
| a longer document (9,901 tokens: the indexer chooses) | 0.0060 / 0.1067 | 97.5% |

The CPU's experts off (`MOMOE_QWEN_HYBRID=0`), the code prompt: 0.0025. Run on its own picks, MoMoE's greedy answer was
llama.cpp's for all 64 tokens of two short prompts and parted at near-ties on two others (token 19: 0.466 / 0.457 in
llama.cpp, token 39 of the 9,907-token prompt: 0.370 / 0.369 in MoMoE).

The answer moves with the size of the prompt's batches in both engines, by about the same amount: the 1,555-token prompt
read in one 2,048-token chunk against llama.cpp's 512-token batches 0.0160, against llama.cpp's own 2,048-token batches
(`-b 2048 -ub 2048`) 0.0043; MoMoE's 512 against llama.cpp's 2,048 0.0092. llama.cpp's two greedy answers part at token
71. So the larger chunks setup writes (4096) are read as llama.cpp reads with large batches.

MoMoE's tokenizer (the `gigachat4` pre-tokenizer: o200k's pattern, no ignore_merges, a bos) and the server's rendering of
the chat template gave llama.cpp's tokens for all four prompts.

## Speed on the PC

The server's benchmark (`tools/strata_bench.py`, 3 runs each, `server/`), setup's config (64K context, chunk 4096, the
CPU computing the experts the card does not hold):

| | MoMoE |
| --- | ---: |
| short chat, writing (tok/s) | 46.3 |
| agent session, writing | 50.4 |
| 4K prompt, reading | 1,711 |
| 16K prompt, reading | 1,981 |
| agent session, first token | 2.20 s |

The engine alone (`--ctx 16384`, 199 tokens): writing 48-56 tok/s in the second half of the answer; the 9,901-token
prompt read at 288 / 902 / 1,246 tok/s in chunks of 512 / 2048 / 4096. The kept decode graph (as Ling's) took writing
from 49-51 to 53.5-56.4 tok/s.

llama.cpp's PR on the same card (`llama-bench`, `--n-cpu-moe 18`, the most on the card; 17 runs out of memory;
`llama-bench-firefly-q4_k_m.txt`): prompt 510 / 515 / 497 tok/s at 512 / 4,096 / 16,384 tokens, writing 43.1 (tg128),
43.6 and 45.2 after 4,096 and 16,384 tokens. Its server with `--n-cpu-moe 20` (32K context does not fit with 18): 38.6 tok/s
on the code prompt.

## Through the server (Q4_K_M)

- Answers right (Canberra), tool calls whole, streamed, after the result and through the Anthropic API, 4 of 4
  arithmetic right.
- Thinking off (`reasoning_effort: none`, `enable_thinking: false`: the template's `reasoning`): answers without a
  thinking block.
- A code answer, medium effort, 600 tokens: 49.5 tok/s.
- The agent session's turns reused all but 5 tokens of what the conversation had read before.

## On mo, the DGX Spark (GB10, sm_121, 121 GB shared memory)

Setup's install from main 47b66e62 (every expert in memory: 19.75 GiB). Every engine run through run-safe.sh; the
lowest available memory in any run was 93 GB.

Against llama.cpp's PR built on mo (0541e50, every layer on the GPU), the same prompts, MoMoE in 512-token chunks:

| Prompt | KL mean / p99 | Same top token |
| --- | --- | ---: |
| code | 0.0016 / 0.0677 | 100% |
| medical | 0.0028 / 0.0440 | 99.5% |
| a document (1,555 tokens) | 0.0036 / 0.0542 | 99.0% |
| a longer document (9,901 tokens) | 0.0032 / 0.0762 | 100% |

Against firefly's llama.cpp references instead (the experts partly on firefly's CPU there) the long prompts read 0.0090
and 0.0146: the two machines' arithmetic, not MoMoE's (mo's MoMoE against mo's llama.cpp above).

The server's benchmark (`server-spark/`), setup's config:

| | MoMoE | llama.cpp's PR (its server, the reference runs) |
| --- | ---: | ---: |
| short chat, writing (tok/s) | 68.2 | 55.5-58.3 |
| agent session, writing | 63.9 | |
| 4K prompt, reading | 2,032 | |
| 16K prompt, reading | 1,761 | 1,638 (9,901 tokens) |
| agent session, first token | 1.93 s | |

Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right; a code answer, medium
effort, 600 tokens: 67.4 tok/s.

## On en, the Mac Studio (M1 Ultra, 64 GB, macOS 15.6.1)

Setup's install from main 47b66e62 with Unsloth's server stopped (every expert in memory, Metal; started again
afterwards). Against llama.cpp's PR built on en (0541e50, Metal, every layer on the GPU), MoMoE in 512-token chunks:

| Prompt | KL mean / p99 | Same top token |
| --- | --- | ---: |
| code | 0.0013 / 0.0537 | 99.0% |
| medical | 0.0008 / 0.0143 | 99.0% |
| a document (1,555 tokens) | 0.0021 / 0.0231 | 99.5% |
| a longer document (9,901 tokens) | 0.0033 / 0.0684 | 98.0% |

The server's benchmark (`server-m1ultra/`), setup's config (64K context, the Mac's default chunks):

| | MoMoE | llama.cpp's PR (its server, the reference runs) |
| --- | ---: | ---: |
| short chat, writing (tok/s) | 68.2 | 34.4-35.1 |
| agent session, writing | 60.1 | |
| 4K prompt, reading | 797 | |
| 16K prompt, reading | 641 | 653 (9,901 tokens) |
| agent session, first token | 5.11 s | |

The engine alone, the 9,901-token prompt: 653 tok/s in chunks of 512, 704 in 2048. Answers, tool calls (whole, streamed,
after the result, Anthropic) and 4 of 4 arithmetic right; a code answer, medium effort, 600 tokens: 67.6 tok/s.

## On zephyr, the MacBook Air M4 (32 GB, 2026-11-28)

Setup's install (main 1300ca94): a 14 GiB expert pool of 19.75 (the rest read from the SSD), 64K context. Against en's
llama.cpp references (Metal on both), 512-token chunks:

| Prompt | KL mean / p99 | Same top token | Writing (tok/s) |
| --- | --- | ---: | ---: |
| code | 0.0013 / 0.0524 | 99.0% | 18.7 |
| medical | 0.0010 / 0.0159 | 99.0% | 22.5 |
| a document (1,555 tokens) | 0.0027 / 0.0592 | 99.0% | 18.0 |
| a longer document (9,901 tokens) | 0.0044 / 0.0737 | 98.0% | 16.3 |

The server's benchmark (`server-m4air/`): short chat 18.2 tok/s, agent session 16.4, prompts 168 / 117 tok/s (4K /
16K), the agent session's first token 30.3 s. Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of
4 arithmetic right; a code answer, medium effort, 600 tokens: 19.4 tok/s.

## The sizes against each other (mo, 2026-11-28)

Each size's KL against Q8_0's own answer (MoMoE on both; 299 steps), and writing on the Spark (every expert in memory;
each run feeding the reference, so a little under the standalone numbers above):

| Size | Download | KL mean / p99, code | KL mean / p99, a document (1,555 tokens) | Writing (tok/s) |
| --- | ---: | --- | --- | ---: |
| Q8_0 | 40.7 GB | 0 | 0 | 48.0 |
| Q6_K | 31.5 GB | 0.0080 / 0.2371 (97.7%) | 0.0283 / 0.7658 (96.3%) | 51.6 |
| Q4_K_M | 23.3 GB | 0.0277 / 0.5969 (96.3%) | 0.1156 / 1.3371 (93.3%) | 60.3 |
