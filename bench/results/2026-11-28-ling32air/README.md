# 2026-11-28: Ling-3.2-air on the PC (RTX 4070 Ti 12 GB)

inclusionAI's Ling-3.2-air (124B, 5.5B active; MIT), bartowski's GGUFs at 2073edb5, IQ3_XXS (55.7 GB in two shards,
SHA-256 checked). The same model as Ling-3.0-flash in every hyperparameter (35 KDA + 7 MLA blocks, 512 experts in 8
groups, top-8 of the 4 best groups, a shared one, 2 dense lead blocks, one MTP block; `bailingmoe3`), but made from the
VL checkpoint: the file carries M-RoPE sections `[8, 12, 12, 0]`, picture and video tokens in 27 reserved slots, and a
new chat template (`detailed thinking on/off`, kept thinking, the same `<arg_key>` tool calls).

llama.cpp rotates a VL file's RoPE with `GGML_ROPE_TYPE_MROPE`, which pairs dimension i with i + n_rot/2 (NeoX); the
text file's is `NORMAL` (neighbouring pairs). For text every section carries the token's position, so MoMoE's Ling
attention now rotates NeoX-style when the file has sections (`m.ling_mrope`); before, it refused the file. Pictures are
not read (the mmproj is not used).

## Against llama.cpp 7182ef7 (its experts on the CPU, `llref.sh`)

| Prompt | KL mean / median / p99 | Same top token |
| --- | --- | ---: |
| code (44 tokens, 298 steps) | 0.0011 / 0.0000 / 0.0189 | 99.7% |
| medical (55 tokens, 198 steps) | 0.0068 / 0.0001 / 0.1755 | 97.5% |
| Ling-3.0-flash, the medical prompt, the same build and day | 0.0031 / 0.0003 / 0.0417 | 97.0% |

The medical prompt's largest steps are near-ties in wording that shift (` BP` 0.81 in llama.cpp, 0.57 here, the same
top token; `Always` 0.40 / `Primary` 0.32 swapped). Ling-3.0-flash measured 0.0013 / 99.5% on this prompt on 2026-10-26
and 0.0031 / 97.0% today, so the day-to-day spread of this check is of that size.

## Speed

The engine alone (299 tokens of the code prompt, 8K context, chunk 4096; two runs): 32.2 and 33.1 tok/s without
drafting, 26.6 / 27.9 with `--mtp 2`, 22.7 / 23.2 with `--mtp 3`. Drafting is slower on this card, as for Ling-3.0-flash.

The server (`tools/strata_bench.py`, 3 runs each, 64K context, chunk 4096; `server/`), against Ling-3.0-flash IQ3_XXS
the same way (bench/results/2026-10-26-ling3):

| | thinking off | thinking on | Ling-3.0-flash |
| --- | ---: | ---: | ---: |
| short chat, writing (tok/s) | 30.6 | 32.2 | 33.5-35.6 |
| 4K prompt, reading | 1,301 | 1,306 | 1,189 |
| 16K prompt, reading | 1,498 | 1,495 | 1,494 |
| agent session, writing | 29.7 | 35.1 | 38.2 |
| agent session, first token (s) | 4.22 | 4.22 | 4.28 |

Through the server: a chat (thinking on: its reasoning apart from the answer), thinking off
(`chat_template_kwargs.enable_thinking: false`), and a tool call with its result handed back, all correct.
Sampling as the card says: temperature 1.0, top_p 0.95, top_k 20.
