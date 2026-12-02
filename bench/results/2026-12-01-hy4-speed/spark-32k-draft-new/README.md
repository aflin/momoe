# Community benchmark on NVIDIA GB10

Measured on 2026-12-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, VRAM not read
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.7 GiB; storage: not measured
- OS: Linux 6.17.0-1026-nvidia; GPU driver: 580.159.03; CUDA: 13.0
- Momoe: project 0.1.55, commit f65855e6; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: hy4-flash-maya-xs-IQ2_XXS
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda.hy4 -m Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --ctx 32768 --mtp-gguf Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf --chunk 4096 --mtp 1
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
| short chat | 52 (49-57) | 0 | 100 (100-100) | 9 | not measured | 29.7 (26.2-33.2) | 0.23 (0.22-0.39) |
| 4K prompt, fresh | 4125 (4125-4125) | 0 (0-0) | 24 cap | 3 | 584.6 (573.3-586.3) | not measured | 7.27 (7.27-7.46) |
| 16K prompt, fresh | 16527 (16527-16527) | 0 (0-0) | 24 cap | 3 | 577.6 (574.8-584.7) | not measured | 29.79 (29.24-30.01) |
| agent session, follow-up turns | 13949 (13945-13959) at the last turn | see below | up to 64 | 3 | see below | 22.6 (20.1-25.6) | 5.28 (2.75-5.73) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.8 % (68.8-68.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13167 (13166-13167) new tokens of the files are read once); first turn (nothing cached) first token: 1.06 s (0.97-1.09).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 523 | 0 | 523 | 572.8 | 1.093 | 20.9 |
| 1 | 3697 | 545 | 3152 | 616.5 | 5.258 | 20.1 |
| 2 | 5198 | 3749 | 1449 | 526.7 | 2.859 | 23.7 |
| 3 | 8284 | 5256 | 3028 | 568.7 | 5.545 | 24.3 |
| 4 | 11063 | 8346 | 2717 | 525.2 | 5.389 | 21.8 |
| 5 | 13945 | 11120 | 2825 | 516.0 | 5.734 | 20.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 273 s.
