# Coding benchmark: how well the models code, in the quants we run

How capable each model is at writing code, measured on the GGUF files people actually install, through MoMoE's own
server. Leaderboards rate the original models; they say nothing about a 3-bit or 4-bit file, and many of the models
here are not on them at all.

The test is [Aider's polyglot benchmark](https://aider.chat/docs/leaderboards/): Exercism exercises in C++, Go, Java,
JavaScript, Python and Rust. The model gets the instructions and the starting files, writes its change as edit blocks,
and the exercise's own unit tests (which it never sees) decide pass or fail. If the tests fail, the model sees their
output and gets a second try. The score is the share passed after two tries.

Run on 2026-11-29 and 30. Raw results, configs and the harness:
[bench/results/2026-11-30-aider-polyglot](../bench/results/2026-11-30-aider-polyglot).

## Results

50 exercises, two tries each. Tokens are what the model wrote over both tries, thinking included (Aider's count).

| Model | Quant | Ran on | Passed | First try | Tokens written | Per exercise | Per exercise passed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | IQ3_XXS (ISTA GSQ-RCO) | PC, 2 cards | 41 / 50 (82%) | 22 | 2.34M | 46.9K | 57.1K |
| Swift 1.5 | IQ3_XXS (GSQ-RCO) | PC, 2 cards | 39 / 50 (78%) | 19 | 641.5K | 12.8K | 16.4K |
| Ornith-1.5-35B-A3B | IQ4_XS (bartowski) | DGX Spark | 32 / 50 (64%) | 11 | 1.76M | 35.2K | 55.0K |
| KAT-Coder-V2.5-Dev | IQ4_XS (bartowski) | DGX Spark | 23 / 50 (46%) | 14 | 597.9K | 12.0K | 26.0K |
| Inkling-2-Mini | UD-IQ4_XS (Unsloth) | DGX Spark | 21 / 50 (42%) | 7 | 241.2K | 4.8K | 11.5K |

What it shows:

- **Flash-Next leads, and Swift is close behind on about a quarter of the tokens.** The two are the same base model in
  the same quant on the same machine; Swift is a fine-tune trained to think less. It wrote 27% of Flash-Next's tokens
  (16.4K per exercise passed against 57.1K) and passed 2 fewer exercises. Its authors claim 63% fewer thinking tokens
  for under 1% accuracy loss; on these exercises the token saving was larger and the loss about 4 points.
- **Ornith thinks almost as much as Flash-Next for 9 fewer passes.** Several of its requests ran in circles until the
  thinking budget cut them off (the same paragraphs again and again); two of those exercises still passed after the
  wrap-up.
- **KAT-Coder and Inkling think little and score lowest.** Inkling wrote under 5K tokens an exercise; several of its
  fails came after under 1K. KAT-Coder, a coding fine-tune of the same Qwen3.6-35B-A3B base as Ornith, scored 9 below
  Ornith on a third of its tokens.
- **Most passes come on the second try**, after the model sees the failing tests (Flash-Next 22 of 41, Ornith 11 of
  32). Exercism's C++ and Go starting files often leave names and types to guess; the compiler's errors on the first try
  reveal them.

One exercise is 2 points, so gaps under about 3 exercises (6 points) are within the noise of a 50-exercise sample.

### By language

| Language (exercises) | Flash-Next | Swift 1.5 | Ornith | KAT-Coder | Inkling |
| --- | ---: | ---: | ---: | ---: | ---: |
| C++ (6) | 4 | 4 | 5 | 4 | 2 |
| Go (9) | 7 | 6 | 4 | 2 | 4 |
| Java (10) | 7 | 7 | 5 | 2 | 3 |
| JavaScript (11) | 10 | 9 | 8 | 7 | 5 |
| Python (7) | 6 | 7 | 5 | 4 | 4 |
| Rust (7) | 7 | 6 | 5 | 4 | 3 |

### Every exercise

`1st` / `2nd`: passed on the first or second try; tokens written over both tries.

<details>
<summary>50 exercises x 5 models</summary>

| Exercise | Flash-Next | Swift 1.5 | Ornith | KAT-Coder | Inkling |
| --- | --- | --- | --- | --- | --- |
| cpp/all-your-base | 2nd (87.8K) | fail (22.8K) | 1st (63.2K) | fail (15.3K) | fail (2.6K) |
| cpp/circular-buffer | fail (241.9K) | fail (24.7K) | 2nd (100.4K) | 1st (3.2K) | 2nd (4.6K) |
| cpp/dnd-character | 1st (3.6K) | 2nd (10.9K) | 2nd (99.9K) | fail (6.0K) | fail (1.2K) |
| cpp/knapsack | 1st (80.7K) | 1st (23.3K) | 2nd (14.5K) | 1st (1.1K) | 2nd (6.3K) |
| cpp/perfect-numbers | 1st (12.4K) | 1st (1.8K) | 2nd (13.3K) | 1st (2.3K) | fail (5.3K) |
| cpp/spiral-matrix | fail (149.1K) | 2nd (21.6K) | fail (72.0K) | 2nd (4.4K) | fail (4.2K) |
| go/alphametics | 1st (31.0K) | 1st (22.6K) | fail (15.5K) | 1st (3.1K) | 1st (3.0K) |
| go/bowling | 1st (23.5K) | 2nd (23.2K) | 1st (30.8K) | fail (42.0K) | 2nd (13.8K) |
| go/dominoes | 2nd (53.2K) | 1st (4.1K) | 1st (6.8K) | fail (98.2K) | 1st (7.2K) |
| go/hexadecimal | fail (89.3K) | fail (17.4K) | fail (126.9K) | fail (2.5K) | fail (1.9K) |
| go/matrix | 1st (8.0K) | 1st (3.9K) | 2nd (5.6K) | 1st (0.8K) | fail (3.2K) |
| go/poker | 2nd (62.0K) | fail (17.3K) | fail (10.4K) | fail (5.5K) | fail (4.7K) |
| go/robot-simulator | fail (125.7K) | fail (46.2K) | fail (96.9K) | fail (0.0K)* | fail (0.4K) |
| go/sublist | 2nd (56.5K) | 2nd (13.3K) | fail (3.5K) | fail (3.7K) | fail (0.3K) |
| go/variable-length-quantity | 1st (27.5K) | 1st (4.5K) | 2nd (23.2K) | fail (21.2K) | 1st (12.0K) |
| java/affine-cipher | 2nd (13.9K) | 2nd (6.1K) | 2nd (4.2K) | 2nd (2.1K) | 2nd (3.4K) |
| java/bottle-song | 2nd (25.3K) | 1st (3.7K) | 2nd (5.3K) | fail (1.6K) | fail (3.0K) |
| java/connect | fail (103.2K) | fail (17.0K) | fail (110.8K) | fail (117.1K) | fail (8.7K) |
| java/go-counting | 2nd (59.9K) | fail (17.5K) | 2nd (100.9K) | fail (11.6K) | fail (0.5K) |
| java/mazy-mice | 2nd (116.6K) | 1st (31.2K) | fail (175.6K) | fail (101.1K) | 2nd (9.6K) |
| java/poker | 1st (16.5K) | 1st (5.9K) | fail (14.8K) | fail (10.8K) | fail (0.8K) |
| java/queen-attack | fail (8.7K) | 2nd (2.8K) | fail (2.0K) | fail (1.5K) | fail (1.3K) |
| java/satellite | fail (117.7K) | fail (4.8K) | fail (15.6K) | fail (1.4K) | fail (0.4K) |
| java/transpose | 1st (9.2K) | 1st (4.0K) | 1st (4.9K) | 1st (1.8K) | 1st (7.6K) |
| java/variable-length-quantity | 2nd (33.4K) | 2nd (17.2K) | 2nd (19.1K) | fail (1.9K) | fail (7.5K) |
| javascript/affine-cipher | 1st (3.4K) | 1st (3.9K) | 1st (2.1K) | 1st (0.9K) | 2nd (2.5K) |
| javascript/book-store | 1st (63.0K) | 2nd (13.0K) | 1st (2.5K) | fail (18.9K) | 1st (2.5K) |
| javascript/food-chain | 2nd (56.1K) | 2nd (4.1K) | 2nd (7.1K) | fail (1.8K) | 2nd (11.3K) |
| javascript/grep | 1st (17.3K) | 1st (5.1K) | 1st (4.4K) | 1st (0.8K) | 1st (4.1K) |
| javascript/meetup | 1st (11.5K) | 1st (2.3K) | fail (2.2K) | 2nd (2.9K) | fail (2.2K) |
| javascript/phone-number | 2nd (7.3K) | 2nd (8.0K) | 2nd (11.6K) | 2nd (1.0K) | 2nd (2.4K) |
| javascript/rational-numbers | 2nd (80.8K) | fail (13.1K) | fail (114.8K) | fail (3.1K) | fail (4.4K) |
| javascript/rest-api | 1st (24.4K) | 2nd (14.1K) | 2nd (150.2K) | fail (12.4K) | fail (4.7K) |
| javascript/space-age | 2nd (7.4K) | 1st (1.1K) | 2nd (2.1K) | 1st (0.5K) | fail (1.2K) |
| javascript/transpose | fail (18.8K) | fail (9.4K) | fail (2.6K) | 1st (2.6K) | fail (4.8K) |
| javascript/word-search | 2nd (39.2K) | 2nd (26.5K) | 2nd (3.2K) | 2nd (0.9K) | fail (0.5K) |
| python/affine-cipher | 1st (4.0K) | 1st (2.3K) | 1st (1.2K) | 1st (0.8K) | 2nd (2.3K) |
| python/connect | 2nd (33.7K) | 1st (3.6K) | 2nd (40.3K) | fail (5.2K) | 2nd (8.5K) |
| python/go-counting | fail (54.5K) | 2nd (14.9K) | fail (4.9K) | fail (1.4K) | fail (3.1K) |
| python/paasio | 2nd (99.6K) | 2nd (11.5K) | fail (44.6K) | 2nd (2.7K) | fail (6.2K) |
| python/pov | 2nd (23.2K) | 2nd (9.6K) | 2nd (17.2K) | fail (13.7K) | fail (12.2K) |
| python/scale-generator | 2nd (69.0K) | 2nd (16.4K) | 1st (15.9K) | 1st (7.4K) | 2nd (9.2K) |
| python/two-bucket | 1st (11.1K) | 2nd (41.5K) | 2nd (21.1K) | 1st (1.5K) | 2nd (3.7K) |
| rust/accumulate | 2nd (4.7K) | 2nd (2.3K) | 2nd (2.2K) | 1st (0.2K) | fail (1.1K) |
| rust/bowling | 1st (33.1K) | 1st (22.3K) | 2nd (43.5K) | fail (25.0K) | fail (18.0K) |
| rust/forth | 1st (48.4K) | fail (21.5K) | fail (93.5K) | fail (15.1K) | fail (6.6K) |
| rust/luhn-from | 1st (19.0K) | 1st (3.9K) | 1st (5.5K) | fail (1.2K) | fail (3.3K) |
| rust/parallel-letter-frequency | 1st (18.7K) | 2nd (7.5K) | fail (3.8K) | 2nd (4.5K) | 2nd (1.4K) |
| rust/robot-name | 1st (15.0K) | 2nd (10.5K) | 1st (13.9K) | 2nd (11.9K) | 2nd (5.4K) |
| rust/variable-length-quantity | 1st (23.4K) | 1st (5.2K) | 2nd (12.9K) | 2nd (1.4K) | 1st (6.0K) |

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
  KAT-Coder: temperature 0.6, top_p 0.95, top_k 20 (Qwen3.6's coding set); Flash-Next and Swift: 1.0 / 0.95 / 20;
  Inkling: 1.0 (its generation_config), with its default 2,048-token reasoning-level budget turned off so it had the
  same room as the others.
- **The machines.** The DGX Spark (Ornith, KAT-Coder, Inkling; 16-bit KV) and the PC (Ryzen 9 5950X, 62 GB, RTX 4070 Ti
  + RTX 3060 as the helper tier; Flash-Next and Swift; 16-bit KV). Scores and token counts do not depend on the machine;
  times do, so they are not compared here.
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
