# Community benchmark on Apple M4

Measured on 2026-11-28 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Apple M4, 25 GiB VRAM
- CPU: arm (10 cores, 10 threads); installed RAM: 32.0 GiB; storage: not measured
- OS: Darwin 27.0.0; GPU driver: not read; CUDA: not read
- Momoe: project 0.1.55, commit 1300ca94; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: gigachat4-37b-a4b-q4_k_m
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-metal -m GigaChat4-37B-A4B-Q4_K_M.gguf --ctx 65536 --pool-gib 14 --nocache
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
| short chat | 47 (45-53) | 0 | 100 (100-100) | 9 | not measured | 18.2 (13.2-21.4) | 1.08 (0.99-1.32) |
| 4K prompt, fresh | 4168 (4168-4168) | 0 (0-0) | 24 cap | 3 | 168.3 (164.9-170.2) | not measured | 24.78 (24.49-25.29) |
| 16K prompt, fresh | 16721 (16721-16721) | 0 (0-0) | 24 cap | 3 | 116.5 (115.5-117.3) | not measured | 143.58 (142.60-144.81) |
| agent session, follow-up turns | 14782 (14779-14782) at the last turn | see below | up to 64 | 3 | see below | 16.4 (15.0-17.3) | 30.34 (12.99-33.42) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 67.7 % (67.7-67.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14224 (14223-14225) new tokens of the files are read once); first turn (nothing cached) first token: 2.26 s (2.21-2.27).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 305 | 0 | 305 | 139.9 | 2.211 | 16.9 |
| 1 | 3676 | 315 | 3361 | 140.4 | 23.945 | 15.0 |
| 2 | 5230 | 3739 | 1491 | 114.8 | 12.991 | 16.5 |
| 3 | 8697 | 5293 | 3404 | 103.6 | 32.876 | 17.1 |
| 4 | 11714 | 8760 | 2954 | 98.2 | 30.107 | 16.1 |
| 5 | 14779 | 11759 | 3020 | 93.1 | 32.44 | 16.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 1055 s.
