# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-12-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti, 12 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 6.1.0-17-amd64; GPU driver: 580.178.04; CUDA: 13.0
- Momoe: project 0.1.55, commit f65855e6; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: hy4-flash-maya-xs-IQ2_XXS
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda.base-head -m Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --ctx 32768 --chunk 4096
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
| short chat | 52 (49-57) | 0 | 100 (100-100) | 9 | not measured | 16.8 (15.1-18.8) | 1.38 (1.36-1.51) |
| 4K prompt, fresh | 4125 (4125-4125) | 0 (0-0) | 24 cap | 3 | 589.0 (582.7-596.6) | not measured | 7.08 (6.94-7.17) |
| 16K prompt, fresh | 16527 (16527-16527) | 0 (0-0) | 24 cap | 3 | 634.9 (630.8-639.3) | not measured | 26.19 (25.94-26.36) |
| agent session, follow-up turns | 13951 (13950-13969) at the last turn | see below | up to 64 | 3 | see below | 18.3 (15.1-19.2) | 5.76 (4.22-6.03) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.8 % (68.8-68.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13167 (13166-13168) new tokens of the files are read once); first turn (nothing cached) first token: 2.98 s (2.96-3.00).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 523 | 0 | 523 | 183.3 | 3.0 | 17.4 |
| 1 | 3697 | 545 | 3152 | 556.7 | 5.671 | 15.1 |
| 2 | 5200 | 3751 | 1449 | 334.0 | 4.345 | 16.1 |
| 3 | 8285 | 5257 | 3028 | 514.6 | 5.895 | 15.9 |
| 4 | 11066 | 8348 | 2718 | 467.9 | 5.819 | 18.7 |
| 5 | 13950 | 11125 | 2825 | 470.0 | 6.02 | 16.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 334 s.
