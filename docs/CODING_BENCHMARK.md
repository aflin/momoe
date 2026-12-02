# Coding benchmark: how well the models code, in the quants we run

How capable each model is at writing code, measured on the GGUF files people actually install, through MoMoE's own
server. Leaderboards rate the original models; they say nothing about a 3-bit or 4-bit file, and many of the models
here are not on them at all.

The test is [Aider's polyglot benchmark](https://aider.chat/docs/leaderboards/): Exercism exercises in C++, Go, Java,
JavaScript, Python and Rust. The model gets the instructions and the starting files, writes its change as edit blocks,
and the exercise's own unit tests (which it never sees) decide pass or fail. If the tests fail, the model sees their
output and gets a second try. The score is the share passed after two tries.

Run 2026-11-29 to 12-01. Raw results, configs and the harness:
[bench/results/2026-11-30-aider-polyglot](../bench/results/2026-11-30-aider-polyglot).

## Results

50 exercises, two tries each. Tokens are what the model wrote over both tries, thinking included (Aider's count).

| Model | Quant | Ran on | Passed | First try | Tokens written | Per exercise | Per exercise passed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | IQ3_XXS (ISTA GSQ-RCO) | PC, 2 cards | 41 / 50 (82%) | 22 | 2.34M | 46.9K | 57.1K |
| Hy4-flash | Maya-XS IQ2_XXS | PC, 2 cards | 39 / 50 (78%) | 20 | 649.2K | 13.0K | 16.6K |
| Swift 1.5 | IQ3_XXS (GSQ-RCO) | PC, 2 cards | 39 / 50 (78%) | 19 | 641.5K | 12.8K | 16.4K |
| Ornith-1.5-35B-A3B | IQ4_XS (bartowski) | DGX Spark | 32 / 50 (64%) | 11 | 1.76M | 35.2K | 55.0K |
| Qwen3.6-35B-A3B | IQ4_XS (bartowski) | DGX Spark | 30 / 50 (60%) | 17 | 865.7K | 17.3K | 28.9K |
| KAT-Coder-V2.5-Dev | IQ4_XS (bartowski) | DGX Spark | 23 / 50 (46%) | 14 | 597.9K | 12.0K | 26.0K |
| Flint-40B-A2.5B | UD-Q4_K_XL (Unsloth) | DGX Spark | 22 / 50 (44%) | 9 | 2.30M | 46.0K | 104.6K |
| Inkling-2-Mini | UD-IQ4_XS (Unsloth) | DGX Spark | 21 / 50 (42%) | 7 | 241.2K | 4.8K | 11.5K |
| GigaChat4-37B-A4B | Q4_K_M (ai-sage) | DGX Spark | 11 / 50 (22%) | 2 | 1.30M | 26.0K | 118.1K |

What it shows:

- **Flash-Next leads, and Swift is close behind on about a quarter of the tokens.** The two are the same base model in
  the same quant on the same machine; Swift is a fine-tune trained to think less. It wrote 27% of Flash-Next's tokens
  (16.4K per exercise passed against 57.1K) and passed 2 fewer exercises. Its authors claim 63% fewer thinking tokens
  for under 1% accuracy loss; on these exercises the token saving was larger and the loss about 4 points.
- **Hy4-flash ties Swift from a 2-bit file.** Maya-XS (IQ2_XXS) passed 39, 20 on the first try, on 13.0K tokens an
  exercise, and was the only model to pass all six C++ exercises. Its exercises never reached the thinking budget, and
  only one had an edit Aider could not apply.
- **Ornith thinks almost as much as Flash-Next for 9 fewer passes.** Several of its requests ran in circles until the
  thinking budget cut them off (the same paragraphs again and again); two of those exercises still passed after the
  wrap-up.
- **Ornith and KAT-Coder against their base model.** Both are fine-tunes of Qwen3.6-35B-A3B, run here in the same
  uploader's IQ4_XS on the same machine. Ornith scored 2 above the base (within the noise) on twice the tokens;
  KAT-Coder, the one tuned for coding, scored 7 below it. Neither fine-tune clearly improves its base at this.
- **Inkling thinks little and scores low.** It wrote under 5K tokens an exercise; several of its fails came after
  under 1K.
- **Flint thinks as much as Flash-Next for half the passes.** It wrote 46.0K tokens an exercise, the most per pass
  after GigaChat4 (104.6K), and passed 22, 9 on the first try. Seven of its exercises had an edit Aider could not
  apply.
- **GigaChat4 scored lowest, and used the most tokens per pass** (118K): 11 passes, 2 on the first try, none in Rust.
- **Most passes come on the second try**, after the model sees the failing tests (Flash-Next 22 of 41, Ornith 11 of
  32). Exercism's C++ and Go starting files often leave names and types to guess; the compiler's errors on the first try
  reveal them.

One exercise is 2 points, so gaps under about 3 exercises (6 points) are within the noise of a 50-exercise sample.

Not in the table yet: Nemotron 3.5 Lightning and Gemma 4 (UD-Q4_K_XL) are running. Qwen3.8-Flash-Next Coder (IQ1_M)
was stopped after 4 exercises (2 passed, one reply a single word repeated for 80K tokens): too slow for what it showed.

### By language

| Language (exercises) | Qwen3.8-Flash-Next | Hy4-flash | Swift 1.5 | Ornith-1.5-35B-A3B | Qwen3.6-35B-A3B | KAT-Coder-V2.5-Dev | Flint-40B-A2.5B | Inkling-2-Mini | GigaChat4-37B-A4B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C++ (6) | 4 | 6 | 4 | 5 | 4 | 4 | 3 | 2 | 3 |
| Go (9) | 7 | 5 | 6 | 4 | 4 | 2 | 3 | 4 | 2 |
| Java (10) | 7 | 7 | 7 | 5 | 5 | 2 | 3 | 3 | 1 |
| JavaScript (11) | 10 | 10 | 9 | 8 | 9 | 7 | 6 | 5 | 3 |
| Python (7) | 6 | 6 | 7 | 5 | 3 | 4 | 4 | 4 | 2 |
| Rust (7) | 7 | 5 | 6 | 5 | 5 | 4 | 3 | 3 | 0 |

### Every exercise

`1st` / `2nd`: passed on the first or second try; tokens written over both tries.

<details>
<summary>50 exercises x 9 models</summary>

| Exercise | Qwen3.8-Flash-Next | Hy4-flash | Swift 1.5 | Ornith-1.5-35B-A3B | Qwen3.6-35B-A3B | KAT-Coder-V2.5-Dev | Flint-40B-A2.5B | Inkling-2-Mini | GigaChat4-37B-A4B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpp/all-your-base | 2nd (87.8K) | 2nd (24.8K) | fail (22.8K) | 1st (63.2K) | fail (13.1K) | fail (15.3K) | fail (140.2K) | fail (2.6K) | fail (9.1K) |
| cpp/circular-buffer | fail (241.9K) | 1st (33.9K) | fail (24.7K) | 2nd (100.4K) | 1st (31.3K) | 1st (3.2K) | 2nd (155.7K) | 2nd (4.6K) | 2nd (92.6K) |
| cpp/dnd-character | 1st (3.6K) | 2nd (3.7K) | 2nd (10.9K) | 2nd (99.9K) | fail (10.7K) | fail (6.0K) | fail (123.5K) | fail (1.2K) | fail (7.1K) |
| cpp/knapsack | 1st (80.7K) | 1st (33.1K) | 1st (23.3K) | 2nd (14.5K) | 2nd (107.5K) | 1st (1.1K) | 2nd (110.5K) | 2nd (6.3K) | 2nd (6.9K) |
| cpp/perfect-numbers | 1st (12.4K) | 2nd (25.0K) | 1st (1.8K) | 2nd (13.3K) | 1st (9.4K) | 1st (2.3K) | 2nd (123.7K) | fail (5.3K) | 2nd (10.3K) |
| cpp/spiral-matrix | fail (149.1K) | 2nd (47.0K) | 2nd (21.6K) | fail (72.0K) | 2nd (25.8K) | 2nd (4.4K) | fail (100.9K) | fail (4.2K) | fail (10.4K) |
| go/alphametics | 1st (31.0K) | 1st (12.6K) | 1st (22.6K) | fail (15.5K) | 1st (9.6K) | 1st (3.1K) | 1st (45.8K) | 1st (3.0K) | fail (7.5K) |
| go/bowling | 1st (23.5K) | 1st (6.9K) | 2nd (23.2K) | 1st (30.8K) | fail (18.6K) | fail (42.0K) | fail (32.2K) | 2nd (13.8K) | fail (9.1K) |
| go/dominoes | 2nd (53.2K) | 1st (16.2K) | 1st (4.1K) | 1st (6.8K) | 1st (8.5K) | fail (98.2K) | 1st (22.1K) | 1st (7.2K) | 2nd (29.7K) |
| go/hexadecimal | fail (89.3K) | fail (18.9K) | fail (17.4K) | fail (126.9K) | fail (8.1K) | fail (2.5K) | fail (42.9K) | fail (1.9K) | fail (11.9K) |
| go/matrix | 1st (8.0K) | 2nd (6.6K) | 1st (3.9K) | 2nd (5.6K) | 2nd (9.0K) | 1st (0.8K) | fail (39.5K) | fail (3.2K) | fail (4.5K) |
| go/poker | 2nd (62.0K) | fail (16.3K) | fail (17.3K) | fail (10.4K) | fail (18.9K) | fail (5.5K) | fail (26.4K) | fail (4.7K) | fail (47.6K) |
| go/robot-simulator | fail (125.7K) | fail (38.6K) | fail (46.2K) | fail (96.9K) | fail (73.2K) | fail (0.0K) | fail (73.3K) | fail (0.4K) | fail (59.5K) |
| go/sublist | 2nd (56.5K) | fail (7.7K) | 2nd (13.3K) | fail (3.5K) | fail (12.6K) | fail (3.7K) | fail (61.3K) | fail (0.3K) | fail (11.5K) |
| go/variable-length-quantity | 1st (27.5K) | 1st (6.2K) | 1st (4.5K) | 2nd (23.2K) | 1st (5.4K) | fail (21.2K) | 1st (14.7K) | 1st (12.0K) | 2nd (31.7K) |
| java/affine-cipher | 2nd (13.9K) | 2nd (4.5K) | 2nd (6.1K) | 2nd (4.2K) | 2nd (9.9K) | 2nd (2.1K) | fail (24.0K) | 2nd (3.4K) | 2nd (27.6K) |
| java/bottle-song | 2nd (25.3K) | 2nd (4.5K) | 1st (3.7K) | 2nd (5.3K) | 2nd (7.9K) | fail (1.6K) | 2nd (30.9K) | fail (3.0K) | fail (25.9K) |
| java/connect | fail (103.2K) | 2nd (20.2K) | fail (17.0K) | fail (110.8K) | fail (12.7K) | fail (117.1K) | fail (47.0K) | fail (8.7K) | fail (24.2K) |
| java/go-counting | 2nd (59.9K) | fail (19.6K) | fail (17.5K) | 2nd (100.9K) | fail (10.4K) | fail (11.6K) | fail (19.9K) | fail (0.5K) | fail (28.0K) |
| java/mazy-mice | 2nd (116.6K) | 1st (12.7K) | 1st (31.2K) | fail (175.6K) | 2nd (22.1K) | fail (101.1K) | 1st (38.9K) | 2nd (9.6K) | fail (124.4K) |
| java/poker | 1st (16.5K) | 1st (7.9K) | 1st (5.9K) | fail (14.8K) | 1st (13.1K) | fail (10.8K) | fail (44.6K) | fail (0.8K) | fail (17.2K) |
| java/queen-attack | fail (8.7K) | fail (6.0K) | 2nd (2.8K) | fail (2.0K) | fail (7.1K) | fail (1.5K) | fail (17.2K) | fail (1.3K) | fail (2.0K) |
| java/satellite | fail (117.7K) | fail (5.1K) | fail (4.8K) | fail (15.6K) | fail (14.1K) | fail (1.4K) | fail (28.4K) | fail (0.4K) | fail (7.2K) |
| java/transpose | 1st (9.2K) | 1st (4.6K) | 1st (4.0K) | 1st (4.9K) | 1st (9.0K) | 1st (1.8K) | 2nd (28.1K) | 1st (7.6K) | fail (56.2K) |
| java/variable-length-quantity | 2nd (33.4K) | 2nd (12.1K) | 2nd (17.2K) | 2nd (19.1K) | fail (15.0K) | fail (1.9K) | fail (67.0K) | fail (7.5K) | fail (14.8K) |
| javascript/affine-cipher | 1st (3.4K) | 2nd (6.8K) | 1st (3.9K) | 1st (2.1K) | 1st (5.7K) | 1st (0.9K) | 2nd (7.3K) | 2nd (2.5K) | fail (23.3K) |
| javascript/book-store | 1st (63.0K) | 1st (5.7K) | 2nd (13.0K) | 1st (2.5K) | 1st (7.0K) | fail (18.9K) | 1st (12.3K) | 1st (2.5K) | 1st (7.3K) |
| javascript/food-chain | 2nd (56.1K) | 2nd (7.1K) | 2nd (4.1K) | 2nd (7.1K) | 1st (7.2K) | fail (1.8K) | fail (60.2K) | 2nd (11.3K) | fail (10.5K) |
| javascript/grep | 1st (17.3K) | fail (11.3K) | 1st (5.1K) | 1st (4.4K) | 1st (9.5K) | 1st (0.8K) | 1st (20.3K) | 1st (4.1K) | 1st (8.2K) |
| javascript/meetup | 1st (11.5K) | 1st (3.6K) | 1st (2.3K) | fail (2.2K) | 2nd (13.4K) | 2nd (2.9K) | 2nd (22.7K) | fail (2.2K) | fail (8.8K) |
| javascript/phone-number | 2nd (7.3K) | 2nd (15.8K) | 2nd (8.0K) | 2nd (11.6K) | 2nd (8.2K) | 2nd (1.0K) | 2nd (18.0K) | 2nd (2.4K) | 2nd (13.4K) |
| javascript/rational-numbers | 2nd (80.8K) | 2nd (16.3K) | fail (13.1K) | fail (114.8K) | fail (101.1K) | fail (3.1K) | fail (31.9K) | fail (4.4K) | fail (13.6K) |
| javascript/rest-api | 1st (24.4K) | 1st (13.2K) | 2nd (14.1K) | 2nd (150.2K) | fail (33.4K) | fail (12.4K) | fail (63.0K) | fail (4.7K) | fail (37.4K) |
| javascript/space-age | 2nd (7.4K) | 1st (1.7K) | 1st (1.1K) | 2nd (2.1K) | 1st (2.9K) | 1st (0.5K) | 2nd (23.2K) | fail (1.2K) | fail (2.9K) |
| javascript/transpose | fail (18.8K) | 2nd (5.8K) | fail (9.4K) | fail (2.6K) | 1st (7.5K) | 1st (2.6K) | fail (26.1K) | fail (4.8K) | fail (13.3K) |
| javascript/word-search | 2nd (39.2K) | 2nd (6.4K) | 2nd (26.5K) | 2nd (3.2K) | 2nd (10.4K) | 2nd (0.9K) | fail (47.4K) | fail (0.5K) | fail (10.0K) |
| python/affine-cipher | 1st (4.0K) | 2nd (8.2K) | 1st (2.3K) | 1st (1.2K) | 1st (4.9K) | 1st (0.8K) | 1st (21.3K) | 2nd (2.3K) | 2nd (13.4K) |
| python/connect | 2nd (33.7K) | 1st (7.5K) | 1st (3.6K) | 2nd (40.3K) | fail (16.8K) | fail (5.2K) | 2nd (35.2K) | 2nd (8.5K) | fail (68.6K) |
| python/go-counting | fail (54.5K) | fail (11.3K) | 2nd (14.9K) | fail (4.9K) | fail (9.0K) | fail (1.4K) | fail (39.8K) | fail (3.1K) | fail (12.3K) |
| python/paasio | 2nd (99.6K) | 2nd (16.7K) | 2nd (11.5K) | fail (44.6K) | fail (12.0K) | 2nd (2.7K) | fail (32.3K) | fail (6.2K) | fail (18.1K) |
| python/pov | 2nd (23.2K) | 2nd (14.3K) | 2nd (9.6K) | 2nd (17.2K) | fail (16.3K) | fail (13.7K) | fail (49.9K) | fail (12.2K) | 2nd (39.3K) |
| python/scale-generator | 2nd (69.0K) | 1st (13.0K) | 2nd (16.4K) | 1st (15.9K) | 2nd (16.8K) | 1st (7.4K) | 2nd (64.1K) | 2nd (9.2K) | fail (164.8K) |
| python/two-bucket | 1st (11.1K) | 1st (6.0K) | 2nd (41.5K) | 2nd (21.1K) | 1st (7.1K) | 1st (1.5K) | 2nd (31.6K) | 2nd (3.7K) | fail (18.4K) |
| rust/accumulate | 2nd (4.7K) | 2nd (5.1K) | 2nd (2.3K) | 2nd (2.2K) | fail (8.5K) | 1st (0.2K) | fail (22.4K) | fail (1.1K) | fail (3.5K) |
| rust/bowling | 1st (33.1K) | 1st (6.6K) | 1st (22.3K) | 2nd (43.5K) | 2nd (27.9K) | fail (25.0K) | 2nd (67.7K) | fail (18.0K) | fail (45.2K) |
| rust/forth | 1st (48.4K) | fail (40.0K) | fail (21.5K) | fail (93.5K) | fail (17.1K) | fail (15.1K) | fail (58.7K) | fail (6.6K) | fail (34.1K) |
| rust/luhn-from | 1st (19.0K) | 1st (8.6K) | 1st (3.9K) | 1st (5.5K) | 1st (7.8K) | fail (1.2K) | fail (21.5K) | fail (3.3K) | fail (5.9K) |
| rust/parallel-letter-frequency | 1st (18.7K) | 1st (5.2K) | 2nd (7.5K) | fail (3.8K) | 2nd (10.0K) | 2nd (4.5K) | 1st (24.3K) | 2nd (1.4K) | fail (23.0K) |
| rust/robot-name | 1st (15.0K) | 1st (10.7K) | 2nd (10.5K) | 1st (13.9K) | 2nd (14.3K) | 2nd (11.9K) | fail (31.6K) | 2nd (5.4K) | fail (14.0K) |
| rust/variable-length-quantity | 1st (23.4K) | fail (7.2K) | 1st (5.2K) | 2nd (12.9K) | 1st (7.9K) | 2nd (1.4K) | 1st (10.6K) | 1st (6.0K) | fail (12.3K) |

\* KAT-Coder's first try here wrote the exercise's starting file over and over until the 128K limit (about 128K
tokens); Aider gets no token count for a reply cut off at the limit, so it records none.

</details>

## How it was run

- **The exercises.** 50 of the polyglot benchmark's 225 (C++ 6, Go 9, Java 10, JavaScript 11, Python 7, Rust 7, in
  proportion), picked evenly through each language's alphabetical list, not by hand (`subset50.json`). They ran as 15
  and then the other 35; every exercise is scored on its own, so the two parts add up to the 50.
- **Aider** 0.86.3.dev (commit 5dc9490), its benchmark harness, the `diff` edit format, two tries, one exercise at a
  time.
- **The models, served by MoMoE's server** from a config like setup's (`configs/`): 128K of context; each model's card
  sampling, sent by the server (Aider was set to send no temperature: by default it asks for 0, greedy, which thinking
  models are not meant to run with); a thinking budget of about three quarters of the room left (about 94K). Ornith and
  KAT-Coder and Qwen3.6: temperature 0.6, top_p 0.95, top_k 20 (Qwen3.6's coding set); Flash-Next and Swift:
  1.0 / 0.95 / 20; Inkling: 1.0 (its generation_config), with its default 2,048-token reasoning-level budget turned off
  so it had the same room as the others; GigaChat4: 1.0 / top_p 0.95 (its card names no defaults: ai-sage's own
  evaluation setting); Hy4-flash: 0.9 / top_p 1.0; Flint: 1.0 / 0.95 / 20.
- **The machines.** The DGX Spark (Ornith, KAT-Coder, Qwen3.6, Inkling, GigaChat4, Flint; 16-bit KV) and the PC (Ryzen
  9 5950X, 62 GB, RTX 4070 Ti + RTX 3060; Flash-Next and Swift with the 3060 as the helper tier, Hy4-flash split across
  both cards; 16-bit KV). Scores and token counts do not depend on the machine; times do, so they are not compared
  here.
- **Checked before the runs:** each exercise's reference solution passes its tests in this setup (all 50, on both
  machines).

## What differs from Aider's own runs

- **50 exercises, not 225**: the scores are not comparable with the leaderboard's.
- **No Docker**: the tests ran on the machines directly. The test runner was patched to stop a test run's whole process
  group at Aider's 3-minute timeout or above 16 GB (a Rust test program that loops otherwise keeps running after the
  timeout: one reached 68 GB).
- **Jest 29.7.0 pinned**: Aider's setup installs the newest Jest, and Jest 30 removed `toThrowError`, which
  JavaScript affine-cipher's tests use (no model could pass it).
- **Aider told the models' 128K context** (a model metadata file): for a model it does not know it summarizes the chat
  history past 1,024 tokens instead of 8,192, so nearly every second try would have started from a summary.
- **The same as Aider's runs, but worth knowing:** Aider lints C++ headers as C, so valid C++ (`std::vector` in a
  `.h`) is reported as an error and the model gets extra fix rounds (it cost Flash-Next most of its 242K tokens on
  circular-buffer); test output is pasted back in full, so a C++ exercise's second try can start from a 100K-token
  prompt; Go sublist's `relations.go` and Python go-counting's `WHITE` / `BLACK` / `NONE` are used by the tests but not
  shown to the model.

## Reproducing it

`bench/results/2026-11-30-aider-polyglot/`: `results.jsonl` (one line per model and exercise), `make_tables.py` (the
tables above), `collect_results.py` (results.jsonl from Aider's run folders), the configs, and the harness scripts
(`harness/`: the toolchain install, the test-runner patch, the reference-solution check, the runner).
