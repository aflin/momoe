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
- Settings: the install's own configuration, unchanged; thinking on for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --think` against the HTTP API of a Momoe server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 54 (51-59) | 0 | 100 (100-100) | 9 | not measured | 32.2 (29.5-33.3) | 1.10 (1.07-1.19) |
| 4K prompt, fresh | 4099 (4099-4099) | 0 (0-0) | 24 cap | 3 | 1306.2 (1300.9-1310.8) | not measured | 3.17 (3.16-3.17) |
| 16K prompt, fresh | 16388 (16388-16388) | 0 (0-0) | 24 cap | 3 | 1495.0 (1494.2-1497.4) | not measured | 11.03 (11.01-11.04) |
| agent session, follow-up turns | 14725 (14721-14734) at the last turn | see below | up to 64 | 3 | see below | 35.1 (29.5-38.2) | 4.22 (3.47-4.40) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.2 % (68.1-68.2); earlier-turn tokens read again per session: 355 (355-355) (earlier turns that the cache did not hold; the 13841 (13837-13850) new tokens of the files are read once); first turn (nothing cached) first token: 2.62 s (2.58-2.63).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 564 | 0 | 564 | 219.7 | 2.635 | 30.2 |
| 1 | 3892 | 557 | 3335 | 802.3 | 4.17 | 29.7 |
| 2 | 5433 | 3885 | 1548 | 440.8 | 3.525 | 31.0 |
| 3 | 8826 | 5426 | 3400 | 775.5 | 4.398 | 30.4 |
| 4 | 11688 | 8819 | 2869 | 681.0 | 4.229 | 31.2 |
| 5 | 14721 | 11681 | 3040 | 701.8 | 4.348 | 30.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 198 s.
