# Community benchmark on Apple M1 Ultra

Measured on 2026-11-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Apple M1 Ultra, 48 GiB VRAM
- CPU: arm (20 cores, 20 threads); installed RAM: 64.0 GiB; storage: not measured
- OS: Darwin 24.6.0; GPU driver: not read; CUDA: not read
- Momoe: project 0.1.55, commit 47b66e62; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: gigachat4-37b-a4b-q4_k_m
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-metal -m GigaChat4-37B-A4B-Q4_K_M.gguf --ctx 65536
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
| short chat | 47 (45-53) | 0 | 100 (100-100) | 9 | not measured | 68.2 (68.0-68.3) | 0.16 (0.16-0.18) |
| 4K prompt, fresh | 4168 (4168-4168) | 0 (0-0) | 24 cap | 3 | 796.6 (784.8-797.4) | not measured | 5.25 (5.24-5.32) |
| 16K prompt, fresh | 16721 (16721-16721) | 0 (0-0) | 24 cap | 3 | 641.2 (633.0-641.6) | not measured | 26.13 (26.12-26.44) |
| agent session, follow-up turns | 14777 (14776-14777) at the last turn | see below | up to 64 | 3 | see below | 60.1 (58.6-62.0) | 5.11 (2.42-5.71) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 67.7 % (67.7-67.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14216 (14215-14216) new tokens of the files are read once); first turn (nothing cached) first token: 0.39 s (0.39-0.40).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 305 | 0 | 305 | 884.1 | 0.395 | 68.8 |
| 1 | 3668 | 315 | 3353 | 760.0 | 4.421 | 61.2 |
| 2 | 5218 | 3728 | 1490 | 616.5 | 2.424 | 61.0 |
| 3 | 8685 | 5281 | 3404 | 597.5 | 5.706 | 59.0 |
| 4 | 11702 | 8748 | 2954 | 579.6 | 5.107 | 59.1 |
| 5 | 14777 | 11757 | 3020 | 563.0 | 5.373 | 58.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 201 s.
