# Two cards on the PC: one card, a layer split, the helper tier (2026-12-04)

Qwen3.8-Flash-Next IQ3_XXS and Swift 1.5 IQ3_XXS on firefly: Ryzen 9 5950X, 63 GB of RAM, an RTX 4070 Ti 12 GB (the main
card) and an RTX 3060 12 GB (also driving the desktop). Strata's engine as installed that day (with the sm_89 table
fix), setup-like configs at 64K context and int8 KV (`configs/`): the 4070 Ti alone, both cards with the layers split by
their speed (`"layer_split": "auto"`), and the 3060 as the helper tier (`--helper-tier`). `tools/strata_bench.py`, two
rounds, every configuration once a round (`run-layouts.sh`); each folder is one run.

| Median of the two rounds | Flash-Next: 4070 Ti alone | Layer split | Helper tier | Swift: 4070 Ti alone | Layer split | Helper tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short chat, writing (tok/s) | 64 | 68 | 74 | 63 | 65 | 74 |
| Agent session, writing (tok/s) | 71 | 69 | 84 | 71 | 68 | 80 |
| 4K prompt (tok/s) | 1,143 | 1,067 | 1,455 | 1,132 | 1,055 | 1,424 |
| 16K prompt (tok/s) | 2,123 | 1,669 | 1,870 | 2,126 | 1,671 | 1,849 |
| Agent turn, first token | 3.4 s | 3.4 s | 2.5 s | 3.4 s | 3.4 s | 2.5 s |

Agent-session writing varies from session to session (Swift alone: 75.4 and 65.7 in the two rounds); the prompt numbers
repeat within 1-3%.
