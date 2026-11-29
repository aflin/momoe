# Community benchmark on NVIDIA GeForce RTX 4070 Ti

Measured on 2026-11-28 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070 Ti, 12 GiB VRAM
- CPU: AMD Ryzen 9 5950X 16-Core Processor (16 cores, 32 threads); installed RAM: 62.7 GiB; storage: not measured
- OS: Linux 6.1.0-17-amd64; GPU driver: 580.178.04; CUDA: 13.0
- Momoe: project 0.1.55, commit 2da90b17; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: ling-3.2-air-iq3_xxs
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Momoe server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 55 (52-60) | 0 | 100 (100-100) | 9 | not measured | 30.6 (27.8-32.8) | 1.14 (1.08-1.18) |
| 4K prompt, fresh | 4100 (4100-4100) | 0 (0-0) | 24 cap | 3 | 1301.2 (1279.3-1313.7) | not measured | 3.19 (3.15-3.22) |
| 16K prompt, fresh | 16389 (16389-16389) | 0 (0-0) | 24 cap | 3 | 1498.1 (1494.5-1518.9) | not measured | 11.01 (10.88-11.02) |
| agent session, follow-up turns | 14887 (14884-14901) at the last turn | see below | up to 64 | 3 | see below | 29.7 (27.8-31.0) | 4.22 (3.48-4.43) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.7 % (68.7-68.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14056 (14056-14058) new tokens of the files are read once); first turn (nothing cached) first token: 2.65 s (2.65-2.69).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 565 | 0 | 565 | 217.0 | 2.686 | 30.1 |
| 1 | 3912 | 586 | 3326 | 791.2 | 4.212 | 27.8 |
| 2 | 5464 | 3975 | 1489 | 429.0 | 3.479 | 28.7 |
| 3 | 8909 | 5527 | 3382 | 764.5 | 4.431 | 27.9 |
| 4 | 11832 | 8972 | 2860 | 670.7 | 4.275 | 28.5 |
| 5 | 14901 | 11895 | 3006 | 686.8 | 4.385 | 29.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 199 s.
