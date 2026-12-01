# Community benchmark on NVIDIA GeForce RTX 4070 Ti + NVIDIA GeForce RTX 3060

Measured on 2026-12-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti + NVIDIA GeForce RTX 3060, 24 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 6.1.0-17-amd64; GPU driver: 580.178.04; CUDA: 13.0
- Momoe: project 0.1.55, commit f65855e6; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: hy4-flash-maya-xs-IQ2_XXS
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda.mask2 -m Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --ctx 131072 --chunk 1024 --layer-split auto
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Momoe server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 52 (49-57) | 0 | 100 (100-100) | 9 | not measured | 23.5 (20.3-25.2) | 1.05 (1.03-1.13) |
| 4K prompt, fresh | 4125 (4125-4125) | 0 (0-0) | 24 cap | 3 | 396.3 (372.1-401.9) | not measured | 10.45 (10.30-11.10) |
| 16K prompt, fresh | 16527 (16527-16527) | 0 (0-0) | 24 cap | 3 | 388.2 (385.1-388.5) | not measured | 42.78 (42.69-42.97) |
| agent session, follow-up turns | 13949 (13941-13956) at the last turn | see below | up to 64 | 3 | see below | 20.5 (19.5-21.3) | 10.84 (6.07-11.71) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.8 % (68.8-68.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13167 (13166-13167) new tokens of the files are read once); first turn (nothing cached) first token: 2.69 s (2.69-2.75).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 523 | 0 | 523 | 199.3 | 2.747 | 22.4 |
| 1 | 3697 | 545 | 3152 | 270.2 | 11.676 | 19.7 |
| 2 | 5201 | 3752 | 1449 | 234.9 | 6.175 | 19.7 |
| 3 | 8286 | 5258 | 3028 | 279.1 | 10.86 | 19.5 |
| 4 | 11067 | 8349 | 2718 | 257.4 | 10.567 | 19.5 |
| 5 | 13949 | 11124 | 2825 | 258.5 | 10.939 | 20.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 432 s.
