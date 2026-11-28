# 2026-11-28: Hy4-flash's MTP drafting on the Spark

Tencent's Hy4-flash ships no MTP layer (its config: num_nextn_predict_layers 0; it drafts with DFly), and Project
Maya's GGUFs have none. AngelSlim's Q4_K_M_MTP_Q8_0 (AngelSlim/Hy4-flash-GGUF at c50d4dd3) carries one as blk.42 in its
101.5 GB first file: a sparse block (32 heads, its own pooled indexer, sinks, the gate), the latent MoE with its 512
experts at Q8_0 and the shared expert, sandwich norms, nextn's enorm / hnorm / eh_proj / shared_head_norm; the token
embedding and the head are the trunk's. MoMoE reads that block from the file as it is (`--mtp-gguf`, 3.71 GiB; the rest
of the file is not used) beside Maya-XS's trunk. llama.cpp has no graph for it; the arithmetic follows upstream
Strata's PR #7120 (sjl623's hy4flash_gguf mtp.cpp: the trunk's sparse block with a plain residual, h the trunk's
result_norm, a chained draft reading the block's shared_head_norm output). Checked by the drafts the trunk keeps (the
trunk verifies every token: a wrong block costs speed, never text).

mo (GB10, 121 GB), Maya-XS with every expert in memory (35.7 GiB), 32K context, chunk 4096; runs through run-safe.sh
(the lowest available memory 65 GB).

## The engine alone (the code prompt, 45 tokens, 199 greedy; writing, the second half)

| Drafts | tok/s | kept / offered |
| ---: | ---: | --- |
| 0 | 21.9 | |
| 1 | 28.7 | 84 / 98 |
| 2 | 28.9 | 113 / 153 |
| 3 | 27.1 | 128 / 184 |

## The server's benchmark (`tools/strata_bench.py`, setup's config)

| | no drafting | `--mtp 1` |
| --- | ---: | ---: |
| thinking off: short chat, writing | 20.6 | 27.0 |
| thinking off: agent session, writing | 18.7 | 22.4 |
| thinking on: short chat, writing | 20.6 | 28.2 |
| thinking on: agent session, writing | 18.5 | 20.0 |
| thinking on: 16K prompt, first token | 28.55 s | 29.93 s |

Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right with drafting on; a code
answer at medium effort 23.6 tok/s (16.5-18.3 without).

Setup: `setup --draft on` on a machine whose GPU shares the memory downloads AngelSlim's file to
models/hy4flash-mtp/ (pinned) and writes `--mtp-gguf FILE --mtp 1`; by default (and on separate cards and Macs, where it
is not measured: a 12 GB card would hold the block's 3.7 GiB beside 6 GiB of dense weights) it is left out.
