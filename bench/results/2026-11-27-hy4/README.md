# 2026-11-27: Hy4-flash on the PC

Tencent's Hy4-flash (220B: a 155.5B trunk with 512 experts a block, 16 used, plus 63.5B of Engram n-gram tables),
Project Maya's GGUFs at 61b46da7, Maya-XS (2-bit IQ2_XXS experts): a 44.8 GB model file and the 63.4 GB FP8 Engram table
(the second file, the same for every Maya size), read from the SSD as needed. 42 blocks: 31 sliding-window (512
positions, 64 heads) and 11 sparse ones (32 heads, a pooled indexer that keeps 2,048 positions), gated MLA with sinks on
all of them, iHC streams (4), sandwich norms, experts at a 1,536 latent, the Engram before blocks 1, 11, 21 and 31; no
MTP. llama.cpp's `hy_v4_flash` (#32517, #32960); MoMoE runs it on its ggml engine (src/metal: `hy4`). Text only (the
vision files' M-RoPE is not done). License: Tencent Hy License 1.0.

Machine: firefly, RTX 4070 Ti 12 GB (sm_89), Ryzen 9 5950X, 63 GB of RAM, CUDA 13.0, driver 580.178.04; the model on the
NVMe disk.

## Against llama.cpp

llama.cpp 15fcfc735 (master before a38695013, "support quant scales for fp8", after which it refuses these files: the
FP8 table has no scale tensor), the same card, every expert on its CPU (`--cpu-moe`), its greedy answer with the top-20
log-probabilities (`llref.sh`; the `.prompt` and `.tok` files here, the `.kl` files are not kept). KL over 199 steps fed
llama.cpp's own tokens:

| Prompt | MoMoE's chunks | KL mean / p99 | Same top token |
| --- | ---: | --- | ---: |
| code (45 tokens) | 512 | 0.0027 / 0.0665 | 99.0% |
| medical (54 tokens) | 512 | 0.0082 / 0.0967 | 97.5% |
| a document (1,511 tokens) | 512 | 0.0056 / 0.0487 | 96.0% |
| a longer document (9,070 tokens: the indexer chooses) | 512 | 0.0049 / 0.0375 | 99.5% |
| the longer document | 4096 | 0.0072 / 0.0535 | 94.5% |

MoMoE's tokenizer (`hy_v4`: DeepSeek-3's pre-tokenizer) and the server's rendering of the chat template gave llama.cpp's
tokens for all four prompts.

## Speed on the PC

The server's benchmark (`tools/strata_bench.py`, 3 runs each, `server/`), setup's config (32K context, chunk 4096; the
dense weights take 6 GiB of the card, the expert pool 1.3 GiB, the CPU computing the experts the card does not hold):

| | MoMoE | llama.cpp at its best (`llama-bench`, `--n-cpu-moe 38`) |
| --- | ---: | ---: |
| short chat, writing (tok/s) | 16.8 | 18.0 (tg128) |
| agent session, writing | 15.8 | |
| 4K prompt, reading | 599 | 189 (pp4096) |
| 16K prompt, reading | 637 | |
| agent session, first token | 5.82 s | |

`llama-bench-firefly-maya-xs.txt`: llama.cpp with every expert on the CPU 165 / 16.9, `--n-cpu-moe 40` 178 / 14.3, 38
189 / 18.0; 36 does not fit on the card. The engine alone, a 4,046-token prompt at 32K context: chunks of 2048 read it at
437 tok/s and wrote at 17.8 (a 2.5 GiB pool), chunks of 4096 at 582 and 17.0 (1.3 GiB): setup writes 4096.

Two fixes the port needed, both measured here: momoe-cuda's lightning-indexer kernel had no 16-head case (Hy4's indexer:
the op ran on the CPU; a 4K prompt 283 -> 581 tok/s, the same tokens); the server's position bookkeeping divided by
the GLM/QSA pool size, 0 for Hy4 (the engine stopped on the second prompt that reused less than the first).

## Through the server (Maya-XS)

- Answers right (Canberra), tool calls whole, streamed, after the result and through the Anthropic API, 4 of 4
  arithmetic right.
- Its thinking levels are the template's: `high` (the default, every level up to high), `max` (xhigh) and `no_think`
  (thinking off). A code answer at medium effort thought for all of its 600 tokens (16.5 tok/s).
- The agent session's turns reused all but 5 tokens of what the conversation had read before (one run: 68).

## On mo, the DGX Spark (GB10, 121 GB shared memory)

Setup's install (every expert in memory: 35.7 GiB), the model on the local NVMe. Engine runs through run-safe.sh (the
lowest available memory 72 GB). Against llama.cpp 15fcfc735 built on mo (every layer on the GPU: it went down to 13 GB
available), MoMoE in 512-token chunks:

| Prompt | KL mean / p99 | Same top token |
| --- | --- | ---: |
| code | 0.0047 / 0.0823 | 99.0% |
| medical | 0.0077 / 0.0977 | 97.0% |
| a document (1,511 tokens) | 0.0058 / 0.0867 | 96.5% |
| a longer document (9,070 tokens) | 0.0044 / 0.0318 | 99.0% |

Every expert in memory makes the graph the cost: built for each token it took 13.2 of 60 ms; kept and replayed (the
second commit, 6d5df911) 0.9 ms, writing 16.0 -> 21.6 tok/s on the code prompt (KL 0.0047 both ways, 0.0052 on the long
prompt).

The server's benchmark (`server-spark/`), setup's config (32K context, chunk 4096):

| | MoMoE | llama.cpp (its server, the reference runs) |
| --- | ---: | ---: |
| short chat, writing (tok/s) | 20.6 | 17.2-20.1 |
| agent session, writing | 18.7 | |
| 4K prompt, reading | 578 | |
| 16K prompt, reading | 579 | 521 (9,070 tokens) |
| agent session, first token | 5.20 s | |

Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right.

## On en, the Mac Studio (M1 Ultra, 64 GB)

Setup's install, Unsloth's server stopped (started again afterwards). Setup finds every expert fits (35.7 GiB + 6 GiB of
other weights, under its 0.75-of-memory Metal limit), about 44-45 GiB of Metal in all; this Mac panicked at ~46 GiB in an
earlier run, so the runs here used an explicit 30 GiB pool (84% of the experts; ~38 GiB in all) and `--nocache`. Against
firefly's llama.cpp references (no llama.cpp run on en; across machines the KL reads higher, see GigaChat4's results),
512-token chunks: code 0.0035 / 99.0%, the 9,070-token prompt 0.0070 / 95.0%.

The server's benchmark (`server-m1ultra/`), setup's config with `--pool-gib 30 --nocache`:

| | MoMoE |
| --- | ---: |
| short chat, writing (tok/s) | 13.3 |
| agent session, writing | 12.6 |
| 4K prompt, reading | 243 |
| 16K prompt, reading | 227 |
| agent session, first token | 15.5 s |

Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right.

## The sizes against each other (mo, 2026-11-28)

Maya-M (68.4 GB, 3-bit; its second file the same Engram table as Maya-XS's, shared by setup as a hard link), every
expert in memory (56.5 GiB), 32K context, chunk 4096. Maya-XS's KL against Maya-M's own answer (MoMoE on both, 299
steps): the code prompt 0.1009 / p99 1.527, the same top token 89.3%; the 1,511-token document 0.1179 / 1.044, 87.3%.
Writing (the second half of 300 tokens): Maya-M 14.2-15.0 tok/s (its experts' bytes: XS 21.9); with one MTP draft
(AngelSlim's block) 22.7, 90 of 98 drafts kept.

## On zephyr, the MacBook Air M4 (32 GB, 2026-11-28)

Setup's install (main 1300ca94): a 13 GiB expert pool of 35.7 (the rest read from the SSD), 32K context. Against
firefly's llama.cpp references, 512-token chunks: code 0.0023 / 98.0% the same top token (4.6 tok/s), the 9,070-token
prompt 0.0061 / 96.0% (2.8 tok/s; the prompt read at 45 tok/s).

The server's benchmark there (`server-m4air/`): short chat 3.8 tok/s, agent session 3.7, prompts 46 / 42 tok/s (4K /
16K; the 16K prompt's first token 396 s). Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4
arithmetic right.
