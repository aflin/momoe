# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-11-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti, 12 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 6.1.0-17-amd64; GPU driver: 580.178.04; CUDA: 13.0
- Momoe: project 0.1.55, commit 635bfdf3; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: gigachat4-37b-a4b-q4_k_m
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda -m GigaChat4-37B-A4B-Q4_K_M.gguf --ctx 65536 --chunk 4096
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
| short chat | 47 (45-53) | 0 | 100 (100-100) | 9 | not measured | 46.3 (41.8-60.3) | 0.67 (0.65-0.75) |
| 4K prompt, fresh | 4168 (4168-4168) | 0 (0-0) | 24 cap | 3 | 1711.0 (1659.2-1738.8) | not measured | 2.47 (2.42-2.52) |
| 16K prompt, fresh | 16721 (16721-16721) | 0 (0-0) | 24 cap | 3 | 1980.5 (1947.0-1998.4) | not measured | 8.52 (8.45-8.62) |
| agent session, follow-up turns | 14786 (14750-14786) at the last turn | see below | up to 64 | 3 | see below | 50.4 (43.0-53.9) | 2.20 (1.49-2.38) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 67.7 % (67.7-67.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14216 (14215-14217) new tokens of the files are read once); first turn (nothing cached) first token: 1.09 s (1.09-1.12).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 305 | 0 | 305 | 296.4 | 1.094 | 45.1 |
| 1 | 3668 | 315 | 3353 | 1746.4 | 1.928 | 43.0 |
| 2 | 5222 | 3731 | 1491 | 1001.3 | 1.495 | 44.2 |
| 3 | 8689 | 5285 | 3404 | 1527.8 | 2.237 | 46.4 |
| 4 | 11706 | 8752 | 2954 | 1349.5 | 2.198 | 48.4 |
| 5 | 14786 | 11766 | 3020 | 1279.7 | 2.368 | 44.8 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 119 s.
