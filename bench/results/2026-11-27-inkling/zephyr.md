# Inkling-2-Mini on zephyr, the MacBook Air M4 (2026-11-27)

Machine: MacBook Air M4 (10 CPU cores, 10-core GPU), 32 GB, macOS 27.0, Xcode SDK 15.2. Engine: strata-inkling 0.1.70's
Metal build with MoMoE's changes, built by setup from main 5a52013f. Model: Unsloth's UD-IQ4_XS at revision 8078d149,
downloaded by setup to the local disk. Drafting off. Nothing else was running; swap use stayed at 1.9-2.2 GB (in use
before the runs), macOS reported 91% of memory free.

## --bench, prompt / writing tok/s, 128 generated (the second run of each; the first 512-token run read the file from disk: 26.5)

| Prompt | Prompt reading | Writing |
| ---: | ---: | ---: |
| 512 | 82.1 | 14.4 |
| 4,096 | 122.8 | 13.8 |
| 16,384 | 76.4 | 12.2 |

Metal memory: 16.30 GiB arena, 17.81 GiB in all at a 32K context (the GPU's working set: 25.0 GiB). With
--max-context 131072: 20.81 GiB (K/V 4,256 MiB), 56.1 / 14.2 tok/s at a 512-token prompt. A 256K context would need
about 27 GiB, over the working set.

## Through the server (UD-IQ4_XS, 32K context)

- Code answer, medium effort, 600 tokens: 14.8 tok/s.
- A 4,359-token prompt: 45.9 s; the same prompt again and the next turn reused all but 1 and 15 tokens; the next turn
  with the thinking dropped reused 4,467 of 4,510.
- Pictures: read on the GPU: a 640x400 picture answered in 10.8 s, the Anthropic API 7.4 s; the follow-up 3.9 s (309 of
  324 tokens reused).
- Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right.
