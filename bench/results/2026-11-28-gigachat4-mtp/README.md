# 2026-11-28: GigaChat4's MTP drafting

GigaChat4-37B-A4B's file carries one MTP block (blk.32: MLA with its own indexer, a dense FFN, every norm gated, its own
embedding and head; llama.cpp's PR graph_mtp). MoMoE drafts with it (`--mtp N`): the block reads the trunk's gated
output norm (h_nextn) and chains on its own head-normed state; the trunk's Gated DeltaNet states are kept per token in a
verify window for the rollback. Q4_K_M, the code prompt of bench/results/2026-11-27-gigachat4 (36 tokens, 199 greedy).

## The engine alone, writing (the second half of the answer, tok/s)

| Drafts | firefly (4070 Ti, the CPU's experts) | mo (the Spark, every expert in memory) | en (M1 Ultra) | kept / offered (mo) |
| ---: | ---: | ---: | ---: | --- |
| 0 | 57.7 | 67.6 | 67.6 | |
| 1 | 44.9 | 83.1 | 77.5 | 95 / 103 |
| 2 | 46.7 | 87.7 | 81.3 | 123 / 146 |
| 3 | 39.3 | 81.1 | 80.0 | 133 / 175 |
| 4 | | 78.0 | | 142 / 206 |

The same prompt through mo's server (`--mtp 2`): 79.6 and 87.0 tok/s, 123 of 146 drafts kept. After the 9,901-token
prompt (mo): 63.5 without, 67.5 with 1, 54.6 with 2 (the block's own sparse attention over the long context, and more
windows run again after a failed draft: 25 of 115, 42 of 92).

On firefly the windows lose the one-token path's kept graph through the mailboxes (the CPU computing the experts the
card lacks): a 4-token window cost 64 ms against 17 ms for a token.

## The server's benchmark on mo (setup's config, `tools/strata_bench.py`)

| | no drafting | `--mtp 1` | `--mtp 2` |
| --- | ---: | ---: | ---: |
| thinking off: short chat, writing | 68.2 | | 65.2 |
| thinking off: agent session, writing | 63.9 | | 55.1 |
| thinking on: short chat, writing | 68.0 | 79.4 | 76.7 |
| thinking on: agent session, writing | 63.9 | 57.9 | 58.9 |
| thinking on: 16K prompt, first token | 9.64 s | 10.84 s | 10.93 s |

en, thinking off, `--mtp 2`: short chat 56.9 against 68.2, agent session 41.4 against 60.1. Through the server the
drafts are kept less often (mo, thinking off: 1,090 of 1,590, 69%, against 84% on the code prompt) and the agent
session's long contexts make each window dearer, so setup leaves drafting out (`setup --draft on` writes `--mtp 1`).
Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right with drafting on (en).
