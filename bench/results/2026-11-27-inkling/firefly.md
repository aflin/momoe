# Inkling-2-Mini on firefly (2026-11-27)

Machine: RTX 4070 Ti 12 GB (sm_89; main card) + RTX 3060 12 GB (sm_86; drives the display, the helper card in the
two-card rows), Ryzen 9 5950X, 62 GB RAM, Debian, CUDA 13.0, driver 580.178.04. Engine: strata-inkling 0.1.70 (upstream
4560d0379) with MoMoE's two changes (picture reuse, prompt-attention buffers at load: b8b6a6aad). Models: Unsloth's GGUFs
at revision 8078d149, on the NVMe disk. Drafting off. Numbers from the afternoon (runs at different hours of the day
differed by up to 5%).

## --bench, one card (the 4070 Ti), prompt / writing tok/s at a 512 / 4,096 / 16,384-token prompt, 128 generated

| Version | Experts on the card | K/V in VRAM | Prompt | Writing |
| --- | ---: | ---: | ---: | ---: |
| UD-Q2_K_XL | 2,678 of 3,072 | 6,656 | 1,004.7 / 979.8 / 911.6 | 79.5 / 71.2 / 27.0 |
| UD-IQ3_XXS | 2,047 | 6,400 | 636.4 / 625.6 / 597.1 | 71.2 / 59.2 / 24.9 |
| UD-IQ4_XS | 1,399 | 5,376 | 589.7 / 579.0 / 555.2 | 47.0 / 42.6 / 20.7 |
| UD-Q4_K_XL | 1,448 | 4,608 | 565.9 / 556.7 / 535.7 | 44.4 / 39.0 / 19.2 |
| UD-Q8_K_XL | 1,282 | 3,072 | 385.3 / 380.5 / 368.6 | 32.4 / 26.3 / 15.6 |

Before the prompt-attention fix (0.1.70 as shipped, one card): UD-IQ4_XS 561 / 536 / 140 prompt; UD-Q8_K_XL 367 / 361 /
89 (0.1.69: 88.9 at 16K).

## --bench, two cards, main + helper (`--layer-split ep2`), same columns

| Version | Experts on the cards | K/V in VRAM | Prompt | Writing |
| --- | ---: | ---: | ---: | ---: |
| UD-IQ4_XS | all 3,072 | 16,896 | 983.6 / 909.5 / 858.5 | 50.9 / 49.2 / 47.0 |
| UD-Q8_K_XL | 2,819 | 3,840 | 629.9 / 594.4 / 553.5 | 38.9 / 36.3 / 17.3 |

Layer split (the engine's own choice for two different cards; before the fix): UD-IQ4_XS 652 / 615 / 585 and 44.7 / 43.2
/ 40.4; UD-Q8_K_XL 277 / 145 / 55 and 40.2 / 29.5 / 15.6.

## Closeness, --kld-eval against UD-Q8_K_XL, 1,000 tokens (docs, Python, C++), 64-token steps

| Version | Mean KL | Same top token | PPL |
| --- | ---: | ---: | ---: |
| UD-Q8_K_XL | 0 | 100% | 10.488 |
| UD-Q4_K_XL | 0.005986 | 96.50% | 10.512 |
| UD-IQ4_XS | 0.006587 | 96.30% | 10.471 |
| UD-IQ3_XXS | 0.039580 | 90.99% | 10.729 |
| UD-Q2_K_XL | 0.093606 | 87.19% | 10.901 |

## Through the server (UD-IQ4_XS, one card unless said)

- Code answer, medium effort, 600 tokens: 44.7-46.5 tok/s; two cards (main + helper) 50.1.
- A 4,359-token prompt: 9.4 s (two cards 5.2 s); the next turn read 15 new tokens.
- Four requests at once (`--parallel 4`): 64.5 tok/s in all against 37.3 one after another.
- A 640x400 picture: about 6-8 s to read on the CPU, 8.9-10.6 s for the answer; its follow-up 1.2 s (309 of 324 tokens
  reused); a 6 MP photo, scaled to 0.8 MP first, 26.8 s.
- Claude Code (`./momoe run claude`, 128K context): a two-bug fix and a new method with its test, 10 turns, 108 s; the
  first 15,567-token prompt read in 28 s, later turns read only their new tokens; writing 17-19 tok/s at 16-18K context.
- DFlash 2 drafter (incoai's original file): 46.7 tok/s with it, 46.6 without (five kinds of answer, two runs each).
- UD-Q8_K_XL through the server, two cards: 38.1 tok/s and the 4,359-token prompt in 8.4 s.
