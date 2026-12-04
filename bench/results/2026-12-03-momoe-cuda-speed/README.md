# 2026-12-03: momoe-cuda on the PC after the CPU-expert, Flint and stage-ahead changes

The RTX 4070 Ti (Debian 12, Ryzen 9 5950X, 63 GB), the engine before 6f2c3eac7 (`momoe-cuda.before-speed`) against the
installed one (main ae7b6f8a6: 6f2c3eac7's changes and the stage-ahead rule), back to back, the same day.  Models on the
archive disk were copied to an SSD first and their files read once before the runs (page cache).

## Writing, the README's way

As the README's PC numbers were measured (`bench/results/2026-10-22-gemma4-lightning/tm.sh`): `--ctx 32768 --chunk
1024`, the templated "code" prompt, 300 tokens, the second half's speed, tok/s; old, new, old, new
(`run-cli-readme.sh`, `cli-progress.log`).  The first run of the old engine after a model's file was read was often
slower (a cold start); the README takes the higher of each pair.  Hy4-flash on two cards: its config's 128K, both cards.

| Row | old (run 1, run 2) | installed (run 1, run 2) |
| --- | ---: | ---: |
| flint-iq3 | 73.7, 91.2 | 109.2, 113.1 |
| flint-q4 | 57.8, 61.2 | 68.2, 71.9 |
| gemma4-q4 | 73.4, 73.8 | 83.3, 84.0 |
| gigachat4 | 58.5, 57.6 | 58.4, 57.9 |
| lightning-iq3 | 68.4, 70.0 | 72.2, 78.6 |
| lightning-q4 | 30.2, 25.0 | 24.0, 23.9 |
| bolt | 31.6, 32.3 | 33.6, 34.0 |
| ling32air | 31.2, 33.2 | 36.2, 37.3 |
| ling3 | 26.4, 37.8 | 38.2, 42.0 |
| ling3sante | 26.3, 37.5 | 41.5, 42.6 |
| ornith122 | 16.3, 17.9 | 18.5, 19.4 |
| hy4-1card | 17.2, 20.6 | 19.9, 20.8 |
| hy4-2cards | 19.3, 21.8 | 22.3, 22.1 |

## Server benchmark, setup's configs

`tools/strata_bench.py` against setup's config of each model (context and chunk as setup writes them): short chat and
agent turns (writing, tok/s), fresh 4K / 16K prompts (reading, tok/s).  Old from `run-readme.sh`; installed from
`run-rule.sh` where the stage-ahead rule changes the row, else `run-readme.sh` (`server-*-progress.log`).

| Row | old: chat / agent / 4K / 16K | installed (main): chat / agent / 4K / 16K |
| --- | --- | --- |
| flint-iq3 | 97.9 / 89.9 / 3050.6 / 3104.4 | 127.6 / 114.7 / 3897.3 / 4051.4 |
| flint-q4 | 66.8 / 64.5 / 1442.6 / 1658.0 | 72.0 / 69.0 / 1428.6 / 1656.0 |
| gemma4-q4 | 72.5 / 71.3 / 2635.6 / 3506.6 | 81.8 / 82.3 / 2898.2 / 3791.3 |
| gigachat4 | 49.9 / 51.4 / 1701.9 / 1951.8 | 51.2 / 53.6 / 2186.8 / 2425.8 |
| lightning-iq3 | 65.1 / 66.0 / 1832.1 / 2406.9 | 72.1 / 76.4 / 1856.2 / 2403.4 |
| lightning-q4 | 23.8 / 29.9 / 1016.8 / 1278.9 | 24.5 / 29.5 / 1026.0 / 1295.2 |
| bolt | 30.1 / 29.7 / 783.1 / 937.5 | 31.7 / 30.8 / 785.6 / 936.4 |
| ling32air | 34.4 / 38.6 / 1300.3 / 1512.6 | 35.1 / 33.8 / 1296.2 / 1507.6 |
| ling3 | 35.2 / 39.5 / 1313.3 / 1565.3 | 41.8 / 45.8 / 1870.4 / 2140.4 |
| ling3sante | 32.9 / 31.1 / 1326.9 / 1554.2 | 36.1 / 34.8 / 1339.4 / 1557.3 |
| ornith122 | 18.8 / 18.3 / 446.9 / 452.8 | 20.1 / 20.0 / 465.3 / 488.4 |
| hy4-1card | 18.7 / 17.6 / 595.5 / 630.6 | 19.3 / 18.2 / 584.4 / 628.0 |
| hy4-2cards | 22.3 / 20.2 / 398.2 / 389.9 | 24.1 / 21.0 / 474.1 / 464.0 |

Stage-ahead (its second staging buffer comes out of the expert pool): on for Flint (3% of the pool), Gemma 4, GigaChat4,
Ornith-1.5-122B, Ling-3.0-flash and Hy4-flash on two cards; off for Nemotron (Lightning, Bolt) and where it would take
more than 30% of the pool (Ling-3.2-air, Ling-3.0-flash Sante, Hy4-flash on one card at setup's 4096-token chunks).
With it on everywhere, Lightning and Ling-3.2-air / Sante wrote 7-18% slower (`server-stage-ahead-off-progress.log`).

Lightning UD-Q4_K_XL writes ~24 tok/s with both engines here, against 38.7 measured on 2026-10-22 the same way: an
earlier change slowed it, not found yet.  Ling-3.2-air's agent turns vary 33.6-42.3 tok/s from run to run with either
engine (three short sessions).
