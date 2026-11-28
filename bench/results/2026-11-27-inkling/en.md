# Inkling-2-Mini on en, a Mac Studio (2026-11-27)

Machine: Apple M1 Ultra, 64 GB, macOS 15.6.1, Xcode SDK 15.5. Engine: strata-inkling 0.1.70's Metal build with MoMoE's
changes (as on firefly; the Metal runtime with MoMoE's guard for SDKs before macOS 26), built by setup. Models: Unsloth's
GGUFs at revision 8078d149, downloaded by setup to the local disk. Drafting off. Unsloth's Ornith server was stopped for
the runs and started again afterwards.

## --bench, prompt / writing tok/s at a 512 / 4,096 / 16,384-token prompt, 128 generated

| Version | Metal memory | Prompt | Writing |
| --- | ---: | ---: | ---: |
| UD-IQ4_XS | 17.8 GiB (16.3 GiB arena) | 631.3 / 538.7 / 431.0 | 39.4 / 39.1 / 35.4 |
| UD-Q8_K_XL | 22.8 GiB (21.3 GiB arena) | 479.2 / 544.7 / 432.6 | 38.0 / 38.8 / 35.1 |

## Through the server (UD-IQ4_XS)

- Code answer, medium effort, 600 tokens: 41.6 tok/s.
- A 4,359-token prompt: 8.0 s (10.4 s with the answer); the same prompt again and the next turn reused all but 1 and 15
  tokens; the next turn with the thinking dropped reused 4,456 of 4,500.
- Pictures: read on the Mac's GPU (the engine's rule): a 640x400 picture answered in 3.8 s, the Anthropic API 2.2 s; the
  follow-up 1.3 s (309 of 324 tokens reused).
- Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right.
- Four requests at once (`"parallel": 4`): 71.0 tok/s in all against 39.4 one after another; the same text as alone.
