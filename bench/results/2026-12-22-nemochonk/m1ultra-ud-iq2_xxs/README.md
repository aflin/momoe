# Community benchmark on Apple M1 Ultra

Measured on 2026-12-22 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Apple M1 Ultra, 48 GiB VRAM
- CPU: arm (20 cores, 20 threads); installed RAM: 64.0 GiB; storage: not measured
- OS: Darwin 24.6.0; GPU driver: not read; CUDA: not read
- Momoe: project 0.1.55, commit 436edb3d; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: nemochonk-nano-95b-a7b-ud-iq2_xxs
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-metal -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --ctx 65536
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
| short chat | 43 (40-49) | 0 | 100 (100-100) | 9 | not measured | 51.9 (51.8-52.0) | 2.15 (2.15-2.17) |
| 4K prompt, fresh | 4088 (4088-4088) | 0 (0-0) | 24 cap | 3 | 461.6 (450.2-462.0) | not measured | 9.37 (9.36-9.59) |
| 16K prompt, fresh | 16226 (16226-16226) | 0 (0-0) | 24 cap | 3 | 447.1 (439.3-447.1) | not measured | 36.87 (36.86-37.50) |
| agent session, follow-up turns | 13665 (13665-13665) at the last turn | see below | up to 64 | 3 | see below | 47.9 (47.3-48.6) | 8.10 (4.76-8.83) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.2 % (68.2-68.2); earlier-turn tokens read again per session: 320 (320-320) (earlier turns that the cache did not hold; the 12902 (12902-12902) new tokens of the files are read once); first turn (nothing cached) first token: 2.27 s (2.27-2.29).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 443 | 0 | 443 | 437.7 | 2.293 | 52.0 |
| 1 | 3724 | 443 | 3281 | 438.1 | 8.829 | 48.3 |
| 2 | 5158 | 3724 | 1434 | 418.4 | 4.776 | 47.9 |
| 3 | 8168 | 5158 | 3010 | 419.1 | 8.551 | 47.4 |
| 4 | 10864 | 8168 | 2696 | 416.3 | 7.848 | 47.5 |
| 5 | 13665 | 10864 | 2801 | 410.6 | 8.197 | 47.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 286 s.
