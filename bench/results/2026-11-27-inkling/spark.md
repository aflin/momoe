# Inkling-2-Mini on mo, the DGX Spark (2026-11-27)

Machine: NVIDIA GB10 (sm_121), 121 GB of memory shared by the CPU and GPU, aarch64, Ubuntu 24.04, CUDA 13.0, driver
580.159.03. Engine: strata-inkling 0.1.70 with MoMoE's changes (as on firefly), built by setup for sm_121. Models:
Unsloth's GGUFs at revision 8078d149, downloaded by setup to the local NVMe disk. Drafting off. Every run through a
guard (/tmp/ink-safe.sh: refuses below 100 GB available, kills the engine below 10 GB); the lowest available memory in
any run was 85 GB.

## --bench, prompt / writing tok/s at a 512 / 4,096 / 16,384-token prompt, 128 generated

| Version | Experts in memory | Prompt | Writing |
| --- | ---: | ---: | ---: |
| UD-IQ4_XS | all 3,072 | 1,118.2 / 1,443.3 / 1,412.1 | 51.0 / 50.3 / 37.0 |
| UD-Q8_K_XL | all 3,072 | 668.8 / 800.8 / 812.6 | 44.0 / 42.2 / 37.3 |

## Through the server (UD-IQ4_XS)

- Code answer, medium effort, 600 tokens: 51.5 tok/s.
- A 4,359-token prompt: 3.3 s (5.5 s with the answer); the same prompt again and the next turn reused all but 1 and 15
  tokens; the next turn with the thinking dropped reused 4,456 of 4,506.
- Pictures: read on the GPU (the engine's rule from 24 GB; 606 MiB of reader weights loaded in 1.1 s): a 640x400 picture
  answered in 3.8 s, the Anthropic API 1.9 s; the follow-up 1.1 s (309 of 324 tokens reused).
- Answers, tool calls (whole, streamed, after the result, Anthropic) and 4 of 4 arithmetic right.
- Four requests at once (`"parallel": 4`): 90.0 tok/s in all against 47.5 one after another (each 7.1-9.6 s against
  2.8-5.6 s alone). Unlike firefly, the four answers were not word for word the ones written alone (the batched path's
  arithmetic differs here); all four were complete.
