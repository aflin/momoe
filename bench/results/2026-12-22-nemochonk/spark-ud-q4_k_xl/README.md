# Community benchmark on NVIDIA GB10

Measured on 2026-12-22 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, VRAM not read
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.7 GiB; storage: not measured
- OS: Linux 6.17.0-1026-nvidia; GPU driver: 580.159.03; CUDA: 13.0
- Momoe: project 0.1.55, commit 436edb3d; engine momoe-metal-0.1
- Background workloads and power limits: not recorded

## Model and configuration

- Model and quantization: nemochonk-nano-95b-a7b-ud-q4_k_xl
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
momoe-cuda -m NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --ctx 65536 --chunk 1024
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
| short chat | 43 (40-49) | 0 | 100 (100-100) | 9 | not measured | 36.3 (36.2-36.3) | 2.90 (2.88-3.04) |
| 4K prompt, fresh | 4088 (4088-4088) | 0 (0-0) | 24 cap | 3 | 1324.3 (1318.7-1337.3) | not measured | 3.78 (3.76-3.78) |
| 16K prompt, fresh | 16226 (16226-16226) | 0 (0-0) | 24 cap | 3 | 1289.5 (1282.1-1291.9) | not measured | 13.34 (13.34-13.38) |
| agent session, follow-up turns | 13665 (13665-13665) at the last turn | see below | up to 64 | 3 | see below | 35.4 (34.8-35.6) | 4.36 (3.10-4.65) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.2 % (68.2-68.2); earlier-turn tokens read again per session: 320 (320-320) (earlier turns that the cache did not hold; the 12902 (12902-12902) new tokens of the files are read once); first turn (nothing cached) first token: 2.26 s (2.23-2.29).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 443 | 0 | 443 | 1006.8 | 2.287 | 36.2 |
| 1 | 3724 | 443 | 3281 | 1159.4 | 4.652 | 35.3 |
| 2 | 5158 | 3724 | 1434 | 1042.2 | 3.207 | 35.3 |
| 3 | 8168 | 5158 | 3010 | 1125.2 | 4.535 | 34.8 |
| 4 | 10864 | 8168 | 2696 | 1112.7 | 4.258 | 35.3 |
| 5 | 13665 | 10864 | 2801 | 1088.2 | 4.405 | 35.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load and power limits are not recorded. Total time of the suite: 150 s.
