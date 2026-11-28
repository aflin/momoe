# Community benchmark on NVIDIA GB10

Measured on 2026-11-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, VRAM not read
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.7 GiB; storage: not measured
- OS: Linux 6.17.0-1026-nvidia; GPU driver: 580.159.03; CUDA: 13.0
- Momoe: project 0.1.55, commit 47b66e62; engine momoe-metal-0.1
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
| short chat | 47 (45-53) | 0 | 100 (100-100) | 9 | not measured | 68.2 (67.8-68.6) | 0.10 (0.09-0.12) |
| 4K prompt, fresh | 4168 (4168-4168) | 0 (0-0) | 24 cap | 3 | 2032.2 (2021.3-2086.1) | not measured | 2.07 (2.01-2.09) |
| 16K prompt, fresh | 16721 (16721-16721) | 0 (0-0) | 24 cap | 3 | 1760.7 (1753.6-1761.8) | not measured | 9.59 (9.56-9.59) |
| agent session, follow-up turns | 14786 (14765-14787) at the last turn | see below | up to 64 | 3 | see below | 63.9 (62.7-64.6) | 1.93 (0.79-2.18) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 67.7 % (67.7-67.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14217 (14215-14217) new tokens of the files are read once); first turn (nothing cached) first token: 0.29 s (0.27-0.32).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 305 | 0 | 305 | 1580.3 | 0.318 | 70.7 |
| 1 | 3671 | 318 | 3353 | 2107.5 | 1.615 | 63.8 |
| 2 | 5225 | 3734 | 1491 | 1816.1 | 0.828 | 63.9 |
| 3 | 8692 | 5288 | 3404 | 1660.5 | 2.063 | 62.7 |
| 4 | 11709 | 8755 | 2954 | 1463.8 | 2.032 | 63.5 |
| 5 | 14786 | 11766 | 3020 | 1393.6 | 2.179 | 62.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 94 s.
