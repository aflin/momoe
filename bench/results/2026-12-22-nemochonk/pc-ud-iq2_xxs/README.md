# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-12-22 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti, 12 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 125.7 GiB; storage: not measured
- OS: Linux 6.1.0-17-amd64; GPU driver: 580.178.04; CUDA: 13.0
- Momoe: project 0.1.55, commit ad953ed1; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: nemochonk-nano-95b-a7b-ud-iq2_xxs
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --ctx 65536 --chunk 1024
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
| short chat | 43 (40-49) | 0 | 100 (100-100) | 9 | not measured | 50.0 (42.2-52.4) | 2.46 (2.32-2.81) |
| 4K prompt, fresh | 4088 (4088-4088) | 0 (0-0) | 24 cap | 3 | 1117.6 (1093.6-1129.6) | not measured | 4.14 (4.09-4.24) |
| 16K prompt, fresh | 16226 (16226-16226) | 0 (0-0) | 24 cap | 3 | 1125.6 (1111.2-1131.5) | not measured | 14.96 (14.88-15.12) |
| agent session, follow-up turns | 13665 (13665-13665) at the last turn | see below | up to 64 | 3 | see below | 49.4 (45.0-52.6) | 5.75 (3.88-6.59) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.2 % (68.2-68.2); earlier-turn tokens read again per session: 320 (320-320) (earlier turns that the cache did not hold; the 12902 (12902-12902) new tokens of the files are read once); first turn (nothing cached) first token: 2.36 s (2.28-2.41).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 443 | 0 | 443 | 416.7 | 2.413 | 49.5 |
| 1 | 3724 | 443 | 3281 | 625.1 | 6.588 | 48.4 |
| 2 | 5158 | 3724 | 1434 | 557.3 | 4.012 | 45.0 |
| 3 | 8168 | 5158 | 3010 | 667.1 | 5.863 | 48.1 |
| 4 | 10864 | 8168 | 2696 | 641.1 | 5.601 | 46.5 |
| 5 | 13665 | 10864 | 2801 | 629.4 | 5.763 | 49.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 175 s.
