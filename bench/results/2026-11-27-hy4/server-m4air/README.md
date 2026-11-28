# Community benchmark on Apple M4

Measured on 2026-11-28 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Apple M4, 25 GiB VRAM
- CPU: arm (10 cores, 10 threads); installed RAM: 32.0 GiB; storage: not measured
- OS: Darwin 27.0.0; GPU driver: not read; CUDA: not read
- Momoe: project 0.1.55, commit 1300ca94; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: hy4-flash-maya-xs-IQ2_XXS
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-metal -m Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --ctx 32768 --pool-gib 13 --nocache
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Momoe server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 52 (49-57) | 0 | 100 (100-100) | 9 | not measured | 3.8 (2.9-5.3) | 4.30 (3.94-4.61) |
| 4K prompt, fresh | 4125 (4125-4125) | 0 (0-0) | 24 cap | 3 | 46.4 (45.9-51.8) | not measured | 88.95 (79.58-89.83) |
| 16K prompt, fresh | 16527 (16527-16527) | 0 (0-0) | 24 cap | 3 | 41.8 (41.5-41.8) | not measured | 395.82 (395.56-398.16) |
| agent session, follow-up turns | 13974 (13962-13980) at the last turn | see below | up to 64 | 3 | see below | 3.7 (2.8-3.9) | 79.52 (38.20-81.12) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.8 % (68.7-68.8); earlier-turn tokens read again per session: 5 (5-68) (earlier turns that the cache did not hold; the 13186 (13184-13186) new tokens of the files are read once); first turn (nothing cached) first token: 12.36 s (12.26-12.42).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 523 | 0 | 523 | 42.5 | 12.363 | 2.7 |
| 1 | 3715 | 545 | 3170 | 39.6 | 80.022 | 2.8 |
| 2 | 5218 | 3769 | 1449 | 37.9 | 38.2 | 2.9 |
| 3 | 8304 | 5276 | 3028 | 37.4 | 81.047 | 3.1 |
| 4 | 11085 | 8367 | 2718 | 35.6 | 76.415 | 3.3 |
| 5 | 13974 | 11148 | 2826 | 35.6 | 79.403 | 3.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 3202 s.
