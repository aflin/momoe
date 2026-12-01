# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-12-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti, 12 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 6.1.0-17-amd64; GPU driver: 580.178.04; CUDA: 13.0
- Momoe: project 0.1.55, commit ebc48438; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: hy4-flash-maya-xs-IQ2_XXS
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda.mask2 -m Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --ctx 32768 --chunk 4096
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
| short chat | 52 (49-57) | 0 | 100 (100-100) | 9 | not measured | 18.6 (17.1-20.3) | 1.37 (1.34-1.51) |
| 4K prompt, fresh | 4125 (4125-4125) | 0 (0-0) | 24 cap | 3 | 593.6 (592.8-595.2) | not measured | 6.99 (6.99-7.01) |
| 16K prompt, fresh | 16527 (16527-16527) | 0 (0-0) | 24 cap | 3 | 631.8 (629.1-632.6) | not measured | 26.32 (26.20-26.44) |
| agent session, follow-up turns | 13947 (13947-13961) at the last turn | see below | up to 64 | 3 | see below | 17.6 (17.1-18.0) | 5.77 (4.22-6.05) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.8 % (68.8-68.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13166 (13166-13168) new tokens of the files are read once); first turn (nothing cached) first token: 2.99 s (2.99-3.01).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 523 | 0 | 523 | 183.3 | 3.012 | 18.5 |
| 1 | 3697 | 545 | 3152 | 554.4 | 5.697 | 17.6 |
| 2 | 5201 | 3752 | 1449 | 338.5 | 4.287 | 17.6 |
| 3 | 8286 | 5258 | 3028 | 510.7 | 5.939 | 17.4 |
| 4 | 11065 | 8348 | 2717 | 467.0 | 5.83 | 17.3 |
| 5 | 13947 | 11122 | 2825 | 467.9 | 6.048 | 17.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 328 s.
