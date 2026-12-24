# Coding benchmark: how well the models code, in the quants we run

How capable each model is at writing code, measured on the GGUF files people actually install, through MoMoE's own
server. Leaderboards rate the original models; they say nothing about a 3-bit or 4-bit file, and many of the models
here are not on them at all.

The test is [Aider's polyglot benchmark](https://aider.chat/docs/leaderboards/): Exercism exercises in C++, Go, Java,
JavaScript, Python and Rust. The model gets the instructions and the starting files, writes its change as edit blocks,
and the exercise's own unit tests (which it never sees) decide pass or fail. If the tests fail, the model sees their
output and gets a second try. The score is the share passed after two tries.

Run 2026-11-29 to 12-07 (NemoChonk Nano 2026-12-23 and 24). Raw results, configs and the harness:
[bench/results/2026-11-30-aider-polyglot](../bench/results/2026-11-30-aider-polyglot).

## Results

50 exercises, two tries each. Tokens are what the model wrote over both tries, thinking included (Aider's count).

| Model | Quant | Ran on | Passed | First try | Tokens written | Per exercise | Per exercise passed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | IQ3_XXS (ISTA GSQ-RCO) | PC, 2 cards | 41 / 50 (82%) | 22 | 2.34M | 46.9K | 57.1K |
| Hy4-flash Maya-XS | IQ2_XXS | PC, 2 cards | 39 / 50 (78%) | 20 | 649.2K | 13.0K | 16.6K |
| DeepSeek-V4.1-Flash | IST-DAS 2.00 bpw | DGX Spark | 39 / 50 (78%) | 20 | 843.5K | 16.9K | 21.6K |
| Swift 1.5 | IQ3_XXS (GSQ-RCO) | PC, 2 cards | 39 / 50 (78%) | 19 | 641.5K | 12.8K | 16.4K |
| Hy4-flash Maya-M | IQ3_XXS | DGX Spark | 38 / 50 (76%) | 18 | 653.6K | 13.1K | 17.2K |
| Ornith-1.5-122B-A10B | UD-IQ3_XXS (Unsloth) | DGX Spark | 37 / 50 (74%) | 20 | 1.10M | 21.9K | 29.7K |
| NemoChonk Nano 95B-A7B | UD-Q4_K_XL (Unsloth) | DGX Spark | 34 / 50 (68%) | 15 | 1.15M | 23.1K | 34.0K |
| Ornith-1.5-35B-A3B | IQ4_XS (bartowski) | DGX Spark | 32 / 50 (64%) | 11 | 1.76M | 35.2K | 55.0K |
| Qwen3.6-35B-A3B | IQ4_XS (bartowski) | DGX Spark | 30 / 50 (60%) | 17 | 865.7K | 17.3K | 28.9K |
| Qwen4-35B-A3B (high) | UD-Q4_K_XL (Unsloth) | DGX Spark | 29 / 50 (58%) | 10 | 588.2K | 11.8K | 20.3K |
| Qwen4-35B-A3B (xhigh) | UD-Q4_K_XL (Unsloth) | DGX Spark | 27 / 50 (54%) | 10 | 731.0K | 14.6K | 27.1K |
| Gemma 4 26B-A4B | UD-Q4_K_XL (Unsloth) | PC, 1 card | 24 / 50 (48%) | 8 | 2.03M | 40.5K | 84.5K |
| KAT-Coder-V2.5-Dev | IQ4_XS (bartowski) | DGX Spark | 23 / 50 (46%) | 14 | 597.9K | 12.0K | 26.0K |
| Flint-40B-A2.5B | UD-Q4_K_XL (Unsloth) | DGX Spark | 22 / 50 (44%) | 9 | 2.30M | 46.0K | 104.6K |
| Inkling-2-Mini | UD-IQ4_XS (Unsloth) | DGX Spark | 21 / 50 (42%) | 7 | 241.2K | 4.8K | 11.5K |
| GigaChat4-37B-A4B | Q4_K_M (ai-sage) | DGX Spark | 11 / 50 (22%) | 2 | 1.30M | 26.0K | 118.1K |
| Nemotron 3.5 Lightning | UD-Q4_K_XL (Unsloth) | DGX Spark | 9 / 50 (18%) | 3 | 1.23M | 24.7K | 137.1K |

What it shows:

- **Flash-Next leads, and Swift is close behind on about a quarter of the tokens.** The two are the same base model in
  the same quant on the same machine; Swift is a fine-tune trained to think less. It wrote 27% of Flash-Next's tokens
  (16.4K per exercise passed against 57.1K) and passed 2 fewer exercises. Its authors claim 63% fewer thinking tokens
  for under 1% accuracy loss; on these exercises the token saving was larger and the loss about 4 points.
- **Hy4-flash ties Swift from a 2-bit file.** Maya-XS (IQ2_XXS) passed 39, 20 on the first try, on 13.0K tokens an
  exercise, and was the only model to pass all six C++ exercises. Its exercises never reached the thinking budget, and
  only one had an edit Aider could not apply. The 3-bit Maya-M (IQ3_XXS) did no better: 38, 18 on the first try, on
  the same 13K tokens an exercise (one exercise apart is within the noise).
- **DeepSeek-V4.1-Flash ties them from a 2-bit file**, at 249 GB the largest model here: 39 passes, 20 on the first
  try, all seven Python exercises, on 16.9K tokens an exercise (a third of Flash-Next's). Against Flash-Next it passed 5
  that Flash-Next failed and missed 7 that Flash-Next passed. It ran with its own default thinking budget (32,768
  tokens, lower than the others'), and six of its replies reached it; three of its exercises had an edit Aider could not
  apply. Writing about 20 tokens a second on the Spark, it was the slowest run: 14 hours for the 50.
- **Ornith-1.5-122B is well ahead of the 35B:** 37 passes against 32, 20 on the first try against 11, on 21.9K tokens an
  exercise against 35.2K: one exercise behind Hy4-flash Maya-M, on about 70% more tokens.
- **NemoChonk Nano scores with Ornith-1.5-35B, on two thirds of its tokens:** 34 passes (68%), 15 on the first try,
  on 23.1K tokens an exercise, against Ornith-35B's 32, 11 and 35.2K (2 exercises apart: within the noise).
- **Ornith thinks almost as much as Flash-Next for 9 fewer passes.** Several of its requests ran in circles until the
  thinking budget cut them off (the same paragraphs again and again); two of those exercises still passed after the
  wrap-up.
- **Ornith and KAT-Coder against their base model.** Both are fine-tunes of Qwen3.6-35B-A3B, run here in the same
  uploader's IQ4_XS on the same machine. Ornith scored 2 above the base (within the noise) on twice the tokens;
  KAT-Coder, the one tuned for coding, scored 7 below it. Neither fine-tune clearly improves its base at this.
- **Qwen4-35B-A3B, at its default thinking level (`reasoning_effort` high), scores with the Qwen3.6 family, not near
  Flash-Next:** 29 passes, 10 on the first try, on 11.8K tokens an exercise, a quarter of Flash-Next's (its card:
  thinking "markedly more concise across all effort levels"). On the same exercises Flash-Next passed 12 more; the ones
  Qwen4 missed are mostly the long algorithmic ones Flash-Next solves after much longer thinking. Its card's own
  benchmarks are agent tasks (Terminal Bench, Artificial Analysis's suites), not one edit and one retry. At its highest
  level, `xhigh`, it passed 27 on a quarter more tokens: thinking longer did not help. On 25 further exercises it passed
  11, Flash-Next 22 and Hy4-flash Maya-XS 23 ([75 exercises](#75-exercises)).
- **Inkling thinks little and scores low.** It wrote under 5K tokens an exercise; several of its fails came after
  under 1K.
- **Flint thinks as much as Flash-Next for half the passes.** It wrote 46.0K tokens an exercise, the most per pass
  after GigaChat4 (104.6K), and passed 22, 9 on the first try. Seven of its exercises had an edit Aider could not
  apply.
- **Gemma 4 codes with thinking on, and loops on C++.** Its template thinks only when a request asks, so it ran with
  thinking on (see below). It passed 24, 8 on the first try, but half of its 2.03M tokens went to the six C++
  exercises: Aider's false lint errors on the headers sent it round the same change for hours.
- **GigaChat4 used the most tokens per pass among the stronger models** (118K): 11 passes, 2 on the first try, none in
  Rust.
- **Nemotron 3.5 Lightning scored lowest:** 9 passes, 3 on the first try, none in C++ or Java. Half of its exercises
  (25) had an edit Aider could not apply: its search text did not match the file it was editing.
- **Most passes come on the second try**, after the model sees the failing tests (Flash-Next 22 of 41, Ornith 11 of
  32). Exercism's C++ and Go starting files often leave names and types to guess; the compiler's errors on the first try
  reveal them.

One exercise is 2 points, so gaps under about 3 exercises (6 points) are within the noise of a 50-exercise sample.

Not in the table: Qwen3.8-Flash-Next Coder (IQ1_M) was stopped after 4 exercises (2 passed, one reply a single word
repeated for 80K tokens): too slow for what it showed.

### By language

| Language (exercises) | Qwen3.8-Flash-Next | Hy4-flash Maya-XS | DeepSeek-V4.1-Flash | Swift 1.5 | Hy4-flash Maya-M | Ornith-1.5-122B-A10B | NemoChonk Nano 95B-A7B | Ornith-1.5-35B-A3B | Qwen3.6-35B-A3B | Qwen4-35B-A3B (high) | Qwen4-35B-A3B (xhigh) | Gemma 4 26B-A4B | KAT-Coder-V2.5-Dev | Flint-40B-A2.5B | Inkling-2-Mini | GigaChat4-37B-A4B | Nemotron 3.5 Lightning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C++ (6) | 4 | 6 | 5 | 4 | 4 | 4 | 4 | 5 | 4 | 5 | 5 | 3 | 4 | 3 | 2 | 3 | 0 |
| Go (9) | 7 | 5 | 5 | 6 | 5 | 6 | 5 | 4 | 4 | 4 | 2 | 4 | 2 | 3 | 4 | 2 | 2 |
| Java (10) | 7 | 7 | 7 | 7 | 8 | 6 | 6 | 5 | 5 | 5 | 4 | 3 | 2 | 3 | 3 | 1 | 0 |
| JavaScript (11) | 10 | 10 | 10 | 9 | 9 | 10 | 7 | 8 | 9 | 7 | 8 | 5 | 7 | 6 | 5 | 3 | 3 |
| Python (7) | 6 | 6 | 7 | 7 | 6 | 6 | 6 | 5 | 3 | 4 | 5 | 5 | 4 | 4 | 4 | 2 | 2 |
| Rust (7) | 7 | 5 | 5 | 6 | 6 | 5 | 6 | 5 | 5 | 4 | 3 | 4 | 4 | 3 | 3 | 0 | 2 |

### Every exercise

`1st` / `2nd`: passed on the first or second try; tokens written over both tries.

<details>
<summary>50 exercises x 15 runs</summary>

| Exercise | Qwen3.8-Flash-Next | Hy4-flash Maya-XS | DeepSeek-V4.1-Flash | Swift 1.5 | Hy4-flash Maya-M | Ornith-1.5-122B-A10B | NemoChonk Nano 95B-A7B | Ornith-1.5-35B-A3B | Qwen3.6-35B-A3B | Qwen4-35B-A3B (high) | Qwen4-35B-A3B (xhigh) | Gemma 4 26B-A4B | KAT-Coder-V2.5-Dev | Flint-40B-A2.5B | Inkling-2-Mini | GigaChat4-37B-A4B | Nemotron 3.5 Lightning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpp/all-your-base | 2nd (87.8K) | 2nd (24.8K) | fail (21.7K) | fail (22.8K) | fail (46.1K) | fail (133.2K) | fail (29.8K) | 1st (63.2K) | fail (13.1K) | fail (7.5K) | 2nd (16.0K) | fail (225.7K) | fail (15.3K) | fail (140.2K) | fail (2.6K) | fail (9.1K) | fail (16.1K) |
| cpp/circular-buffer | fail (241.9K) | 1st (33.9K) | 1st (94.5K) | fail (24.7K) | 2nd (64.4K) | 2nd (120.0K) | 2nd (91.1K) | 2nd (100.4K) | 1st (31.3K) | 2nd (15.1K) | fail (18.4K) | 2nd (316.4K) | 1st (3.2K) | 2nd (155.7K) | 2nd (4.6K) | 2nd (92.6K) | fail (47.5K) |
| cpp/dnd-character | 1st (3.6K) | 2nd (3.7K) | 2nd (65.3K) | 2nd (10.9K) | 1st (3.5K) | fail (5.7K) | fail (24.9K) | 2nd (99.9K) | fail (10.7K) | 2nd (10.3K) | 2nd (12.2K) | 2nd (109.5K) | fail (6.0K) | fail (123.5K) | fail (1.2K) | fail (7.1K) | fail (8.7K) |
| cpp/knapsack | 1st (80.7K) | 1st (33.1K) | 1st (37.3K) | 1st (23.3K) | 1st (19.7K) | 1st (27.1K) | 2nd (32.6K) | 2nd (14.5K) | 2nd (107.5K) | 1st (3.5K) | 1st (5.9K) | 2nd (83.9K) | 1st (1.1K) | 2nd (110.5K) | 2nd (6.3K) | 2nd (6.9K) | fail (40.6K) |
| cpp/perfect-numbers | 1st (12.4K) | 2nd (25.0K) | 2nd (17.7K) | 1st (1.8K) | 2nd (14.4K) | 2nd (14.2K) | 2nd (13.5K) | 2nd (13.3K) | 1st (9.4K) | 2nd (7.3K) | 2nd (10.5K) | fail (37.0K) | 1st (2.3K) | 2nd (123.7K) | fail (5.3K) | 2nd (10.3K) | fail (23.2K) |
| cpp/spiral-matrix | fail (149.1K) | 2nd (47.0K) | 2nd (58.7K) | 2nd (21.6K) | fail (41.8K) | 2nd (38.6K) | 2nd (21.6K) | fail (72.0K) | 2nd (25.8K) | 2nd (15.6K) | 2nd (14.3K) | fail (221.0K) | 2nd (4.4K) | fail (100.9K) | fail (4.2K) | fail (10.4K) | fail (56.3K) |
| go/alphametics | 1st (31.0K) | 1st (12.6K) | 1st (4.1K) | 1st (22.6K) | 2nd (16.0K) | 1st (10.4K) | 1st (13.6K) | fail (15.5K) | 1st (9.6K) | fail (16.3K) | fail (60.2K) | 1st (16.0K) | 1st (3.1K) | 1st (45.8K) | 1st (3.0K) | fail (7.5K) | 1st (8.0K) |
| go/bowling | 1st (23.5K) | 1st (6.9K) | 2nd (11.8K) | 2nd (23.2K) | 1st (9.3K) | 1st (11.2K) | 1st (19.3K) | 1st (30.8K) | fail (18.6K) | 1st (13.3K) | 2nd (19.8K) | fail (35.4K) | fail (42.0K) | fail (32.2K) | 2nd (13.8K) | fail (9.1K) | fail (37.3K) |
| go/dominoes | 2nd (53.2K) | 1st (16.2K) | 1st (10.6K) | 1st (4.1K) | 1st (6.4K) | 1st (8.2K) | 1st (37.3K) | 1st (6.8K) | 1st (8.5K) | 1st (13.4K) | 1st (8.1K) | 1st (11.6K) | fail (98.2K) | 1st (22.1K) | 1st (7.2K) | 2nd (29.7K) | fail (22.6K) |
| go/hexadecimal | fail (89.3K) | fail (18.9K) | fail (28.7K) | fail (17.4K) | fail (26.7K) | fail (17.1K) | fail (44.0K) | fail (126.9K) | fail (8.1K) | fail (2.6K) | fail (10.6K) | fail (11.5K) | fail (2.5K) | fail (42.9K) | fail (1.9K) | fail (11.9K) | fail (9.1K) |
| go/matrix | 1st (8.0K) | 2nd (6.6K) | fail (4.1K) | 1st (3.9K) | 2nd (4.6K) | 1st (4.2K) | 2nd (15.7K) | 2nd (5.6K) | 2nd (9.0K) | 2nd (4.8K) | fail (8.3K) | 2nd (15.4K) | 1st (0.8K) | fail (39.5K) | fail (3.2K) | fail (4.5K) | fail (9.5K) |
| go/poker | 2nd (62.0K) | fail (16.3K) | fail (7.3K) | fail (17.3K) | fail (10.3K) | fail (16.4K) | fail (22.0K) | fail (10.4K) | fail (18.9K) | fail (16.9K) | fail (16.5K) | fail (20.4K) | fail (5.5K) | fail (26.4K) | fail (4.7K) | fail (47.6K) | fail (91.8K) |
| go/robot-simulator | fail (125.7K) | fail (38.6K) | fail (50.4K) | fail (46.2K) | fail (32.2K) | fail (115.2K) | fail (16.8K) | fail (96.9K) | fail (73.2K) | fail (1.7K) | fail (5.9K) | fail (18.6K) | fail (0.0K) | fail (73.3K) | fail (0.4K) | fail (59.5K) | fail (10.7K) |
| go/sublist | 2nd (56.5K) | fail (7.7K) | 2nd (2.0K) | 2nd (13.3K) | fail (12.6K) | 1st (2.1K) | fail (11.7K) | fail (3.5K) | fail (12.6K) | fail (6.2K) | fail (1.9K) | fail (12.8K) | fail (3.7K) | fail (61.3K) | fail (0.3K) | fail (11.5K) | fail (6.7K) |
| go/variable-length-quantity | 1st (27.5K) | 1st (6.2K) | 1st (3.6K) | 1st (4.5K) | 2nd (9.6K) | 1st (12.6K) | 1st (12.8K) | 2nd (23.2K) | 1st (5.4K) | 2nd (21.9K) | fail (10.2K) | 1st (11.3K) | fail (21.2K) | 1st (14.7K) | 1st (12.0K) | 2nd (31.7K) | 1st (12.1K) |
| java/affine-cipher | 2nd (13.9K) | 2nd (4.5K) | 2nd (3.7K) | 2nd (6.1K) | 2nd (6.1K) | 2nd (5.4K) | 2nd (23.8K) | 2nd (4.2K) | 2nd (9.9K) | 2nd (17.6K) | 2nd (10.2K) | 2nd (12.9K) | 2nd (2.1K) | fail (24.0K) | 2nd (3.4K) | 2nd (27.6K) | fail (14.9K) |
| java/bottle-song | 2nd (25.3K) | 2nd (4.5K) | 2nd (2.2K) | 1st (3.7K) | 2nd (6.0K) | 2nd (5.6K) | 2nd (24.0K) | 2nd (5.3K) | 2nd (7.9K) | 2nd (2.5K) | fail (4.4K) | fail (23.1K) | fail (1.6K) | 2nd (30.9K) | fail (3.0K) | fail (25.9K) | fail (21.7K) |
| java/connect | fail (103.2K) | 2nd (20.2K) | 2nd (20.4K) | fail (17.0K) | 2nd (14.4K) | fail (11.0K) | fail (27.6K) | fail (110.8K) | fail (12.7K) | fail (9.2K) | fail (23.6K) | fail (20.4K) | fail (117.1K) | fail (47.0K) | fail (8.7K) | fail (24.2K) | fail (54.2K) |
| java/go-counting | 2nd (59.9K) | fail (19.6K) | fail (25.3K) | fail (17.5K) | fail (9.7K) | 2nd (11.8K) | fail (47.0K) | 2nd (100.9K) | fail (10.4K) | fail (15.7K) | fail (21.8K) | fail (30.8K) | fail (11.6K) | fail (19.9K) | fail (0.5K) | fail (28.0K) | fail (10.0K) |
| java/mazy-mice | 2nd (116.6K) | 1st (12.7K) | 1st (18.8K) | 1st (31.2K) | 1st (11.8K) | fail (113.9K) | 1st (52.7K) | fail (175.6K) | 2nd (22.1K) | 1st (25.8K) | 1st (22.9K) | 2nd (31.6K) | fail (101.1K) | 1st (38.9K) | 2nd (9.6K) | fail (124.4K) | fail (54.5K) |
| java/poker | 1st (16.5K) | 1st (7.9K) | 1st (10.7K) | 1st (5.9K) | 1st (9.1K) | 1st (10.4K) | 1st (21.6K) | fail (14.8K) | 1st (13.1K) | 1st (9.2K) | 1st (11.8K) | 1st (15.6K) | fail (10.8K) | fail (44.6K) | fail (0.8K) | fail (17.2K) | fail (23.1K) |
| java/queen-attack | fail (8.7K) | fail (6.0K) | fail (2.3K) | 2nd (2.8K) | 2nd (6.0K) | fail (99.9K) | fail (7.0K) | fail (2.0K) | fail (7.1K) | fail (8.6K) | fail (5.0K) | fail (5.0K) | fail (1.5K) | fail (17.2K) | fail (1.3K) | fail (2.0K) | fail (3.5K) |
| java/satellite | fail (117.7K) | fail (5.1K) | fail (4.7K) | fail (4.8K) | fail (42.2K) | fail (7.3K) | fail (5.8K) | fail (15.6K) | fail (14.1K) | fail (1.1K) | fail (4.1K) | fail (13.2K) | fail (1.4K) | fail (28.4K) | fail (0.4K) | fail (7.2K) | fail (16.9K) |
| java/transpose | 1st (9.2K) | 1st (4.6K) | 2nd (15.8K) | 1st (4.0K) | 1st (4.9K) | 1st (3.6K) | 1st (8.7K) | 1st (4.9K) | 1st (9.0K) | 1st (14.1K) | 1st (11.0K) | fail (38.8K) | 1st (1.8K) | 2nd (28.1K) | 1st (7.6K) | fail (56.2K) | fail (21.2K) |
| java/variable-length-quantity | 2nd (33.4K) | 2nd (12.1K) | 2nd (12.8K) | 2nd (17.2K) | 2nd (11.3K) | 2nd (16.7K) | 2nd (12.6K) | 2nd (19.1K) | fail (15.0K) | fail (8.2K) | fail (4.3K) | fail (27.4K) | fail (1.9K) | fail (67.0K) | fail (7.5K) | fail (14.8K) | fail (43.0K) |
| javascript/affine-cipher | 1st (3.4K) | 2nd (6.8K) | 2nd (7.1K) | 1st (3.9K) | 1st (4.1K) | 1st (3.9K) | 1st (32.8K) | 1st (2.1K) | 1st (5.7K) | 2nd (7.1K) | 2nd (8.9K) | 2nd (9.7K) | 1st (0.9K) | 2nd (7.3K) | 2nd (2.5K) | fail (23.3K) | fail (4.7K) |
| javascript/book-store | 1st (63.0K) | 1st (5.7K) | 1st (33.2K) | 2nd (13.0K) | 1st (2.4K) | 1st (4.9K) | 1st (13.2K) | 1st (2.5K) | 1st (7.0K) | 2nd (5.8K) | 1st (27.2K) | 1st (8.6K) | fail (18.9K) | 1st (12.3K) | 1st (2.5K) | 1st (7.3K) | 1st (10.6K) |
| javascript/food-chain | 2nd (56.1K) | 2nd (7.1K) | 2nd (4.8K) | 2nd (4.1K) | fail (6.0K) | 2nd (8.5K) | 2nd (16.9K) | 2nd (7.1K) | 1st (7.2K) | 2nd (22.5K) | 2nd (17.0K) | fail (112.5K) | fail (1.8K) | fail (60.2K) | 2nd (11.3K) | fail (10.5K) | fail (19.4K) |
| javascript/grep | 1st (17.3K) | fail (11.3K) | fail (37.5K) | 1st (5.1K) | 2nd (7.4K) | 1st (4.1K) | 1st (11.7K) | 1st (4.4K) | 1st (9.5K) | 1st (6.4K) | 1st (6.4K) | 2nd (21.9K) | 1st (0.8K) | 1st (20.3K) | 1st (4.1K) | 1st (8.2K) | fail (10.0K) |
| javascript/meetup | 1st (11.5K) | 1st (3.6K) | 1st (4.5K) | 1st (2.3K) | 2nd (3.7K) | 1st (4.0K) | fail (11.8K) | fail (2.2K) | 2nd (13.4K) | 1st (1.2K) | fail (2.6K) | 2nd (18.5K) | 2nd (2.9K) | 2nd (22.7K) | fail (2.2K) | fail (8.8K) | fail (9.3K) |
| javascript/phone-number | 2nd (7.3K) | 2nd (15.8K) | 2nd (13.8K) | 2nd (8.0K) | 2nd (6.8K) | 2nd (10.7K) | 2nd (9.0K) | 2nd (11.6K) | 2nd (8.2K) | 2nd (4.2K) | 2nd (6.8K) | 2nd (8.9K) | 2nd (1.0K) | 2nd (18.0K) | 2nd (2.4K) | 2nd (13.4K) | 2nd (15.7K) |
| javascript/rational-numbers | 2nd (80.8K) | 2nd (16.3K) | 2nd (5.8K) | fail (13.1K) | fail (19.6K) | fail (7.8K) | fail (42.9K) | fail (114.8K) | fail (101.1K) | fail (18.2K) | 2nd (26.1K) | fail (27.7K) | fail (3.1K) | fail (31.9K) | fail (4.4K) | fail (13.6K) | fail (11.3K) |
| javascript/rest-api | 1st (24.4K) | 1st (13.2K) | 2nd (10.0K) | 2nd (14.1K) | 2nd (16.3K) | 2nd (17.6K) | fail (44.0K) | 2nd (150.2K) | fail (33.4K) | fail (25.2K) | fail (20.7K) | fail (20.3K) | fail (12.4K) | fail (63.0K) | fail (4.7K) | fail (37.4K) | fail (7.5K) |
| javascript/space-age | 2nd (7.4K) | 1st (1.7K) | 1st (0.9K) | 1st (1.1K) | 2nd (3.0K) | 2nd (2.1K) | 2nd (4.3K) | 2nd (2.1K) | 1st (2.9K) | 2nd (1.1K) | fail (5.4K) | fail (10.2K) | 1st (0.5K) | 2nd (23.2K) | fail (1.2K) | fail (2.9K) | 2nd (6.7K) |
| javascript/transpose | fail (18.8K) | 2nd (5.8K) | 2nd (13.7K) | fail (9.4K) | 2nd (7.9K) | 1st (7.2K) | fail (19.1K) | fail (2.6K) | 1st (7.5K) | fail (22.3K) | 2nd (13.6K) | fail (113.7K) | 1st (2.6K) | fail (26.1K) | fail (4.8K) | fail (13.3K) | fail (35.7K) |
| javascript/word-search | 2nd (39.2K) | 2nd (6.4K) | 1st (9.7K) | 2nd (26.5K) | 2nd (9.3K) | 2nd (22.1K) | 2nd (26.6K) | 2nd (3.2K) | 2nd (10.4K) | fail (11.2K) | 2nd (25.3K) | fail (6.5K) | 2nd (0.9K) | fail (47.4K) | fail (0.5K) | fail (10.0K) | fail (5.5K) |
| python/affine-cipher | 1st (4.0K) | 2nd (8.2K) | 1st (8.8K) | 1st (2.3K) | 1st (2.1K) | 1st (1.9K) | 2nd (16.7K) | 1st (1.2K) | 1st (4.9K) | 1st (3.7K) | 2nd (4.7K) | 1st (8.9K) | 1st (0.8K) | 1st (21.3K) | 2nd (2.3K) | 2nd (13.4K) | 2nd (9.0K) |
| python/connect | 2nd (33.7K) | 1st (7.5K) | 1st (9.0K) | 1st (3.6K) | 1st (4.2K) | 1st (8.5K) | 2nd (19.8K) | 2nd (40.3K) | fail (16.8K) | 2nd (19.0K) | 2nd (15.8K) | 2nd (37.7K) | fail (5.2K) | 2nd (35.2K) | 2nd (8.5K) | fail (68.6K) | fail (81.7K) |
| python/go-counting | fail (54.5K) | fail (11.3K) | 2nd (7.3K) | 2nd (14.9K) | fail (9.3K) | 2nd (4.9K) | fail (28.5K) | fail (4.9K) | fail (9.0K) | fail (5.9K) | fail (15.0K) | fail (22.7K) | fail (1.4K) | fail (39.8K) | fail (3.1K) | fail (12.3K) | fail (16.6K) |
| python/paasio | 2nd (99.6K) | 2nd (16.7K) | 2nd (16.4K) | 2nd (11.5K) | 2nd (20.0K) | fail (54.5K) | 2nd (20.0K) | fail (44.6K) | fail (12.0K) | fail (31.1K) | fail (34.9K) | fail (26.2K) | 2nd (2.7K) | fail (32.3K) | fail (6.2K) | fail (18.1K) | fail (19.5K) |
| python/pov | 2nd (23.2K) | 2nd (14.3K) | 2nd (5.8K) | 2nd (9.6K) | 2nd (6.5K) | 2nd (16.9K) | 2nd (19.4K) | 2nd (17.2K) | fail (16.3K) | 2nd (9.2K) | 2nd (13.4K) | 2nd (11.1K) | fail (13.7K) | fail (49.9K) | fail (12.2K) | 2nd (39.3K) | 2nd (20.5K) |
| python/scale-generator | 2nd (69.0K) | 1st (13.0K) | 1st (11.5K) | 2nd (16.4K) | 1st (10.4K) | 1st (7.7K) | 2nd (11.3K) | 1st (15.9K) | 2nd (16.8K) | fail (30.2K) | 2nd (31.2K) | 2nd (46.6K) | 1st (7.4K) | 2nd (64.1K) | 2nd (9.2K) | fail (164.8K) | fail (70.4K) |
| python/two-bucket | 1st (11.1K) | 1st (6.0K) | 1st (15.6K) | 2nd (41.5K) | 1st (12.3K) | 1st (7.7K) | 1st (29.5K) | 2nd (21.1K) | 1st (7.1K) | 2nd (13.5K) | 2nd (10.8K) | 2nd (18.5K) | 1st (1.5K) | 2nd (31.6K) | 2nd (3.7K) | fail (18.4K) | fail (44.2K) |
| rust/accumulate | 2nd (4.7K) | 2nd (5.1K) | fail (5.6K) | 2nd (2.3K) | 1st (2.2K) | 2nd (10.1K) | 1st (3.0K) | 2nd (2.2K) | fail (8.5K) | 2nd (3.9K) | fail (8.7K) | fail (10.2K) | 1st (0.2K) | fail (22.4K) | fail (1.1K) | fail (3.5K) | fail (5.8K) |
| rust/bowling | 1st (33.1K) | 1st (6.6K) | 1st (12.5K) | 1st (22.3K) | 1st (6.8K) | fail (15.8K) | fail (14.3K) | 2nd (43.5K) | 2nd (27.9K) | fail (18.2K) | fail (28.7K) | 2nd (46.0K) | fail (25.0K) | 2nd (67.7K) | fail (18.0K) | fail (45.2K) | fail (44.8K) |
| rust/forth | 1st (48.4K) | fail (40.0K) | fail (51.4K) | fail (21.5K) | fail (27.3K) | 2nd (26.9K) | 2nd (66.0K) | fail (93.5K) | fail (17.1K) | fail (30.7K) | fail (37.1K) | fail (25.6K) | fail (15.1K) | fail (58.7K) | fail (6.6K) | fail (34.1K) | fail (36.7K) |
| rust/luhn-from | 1st (19.0K) | 1st (8.6K) | 1st (10.6K) | 1st (3.9K) | 1st (5.9K) | 1st (7.1K) | 2nd (19.3K) | 1st (5.5K) | 1st (7.8K) | 1st (8.5K) | 1st (8.7K) | fail (13.3K) | fail (1.2K) | fail (21.5K) | fail (3.3K) | fail (5.9K) | 2nd (13.2K) |
| rust/parallel-letter-frequency | 1st (18.7K) | 1st (5.2K) | 1st (5.2K) | 2nd (7.5K) | 1st (3.4K) | fail (6.4K) | 1st (8.1K) | fail (3.8K) | 2nd (10.0K) | fail (2.4K) | fail (7.0K) | 2nd (16.2K) | 2nd (4.5K) | 1st (24.3K) | 2nd (1.4K) | fail (23.0K) | fail (6.4K) |
| rust/robot-name | 1st (15.0K) | 1st (10.7K) | 1st (5.4K) | 2nd (10.5K) | 1st (11.0K) | 2nd (8.2K) | 1st (20.6K) | 1st (13.9K) | 2nd (14.3K) | 2nd (11.3K) | 1st (13.0K) | 1st (10.5K) | 2nd (11.9K) | fail (31.6K) | 2nd (5.4K) | fail (14.0K) | fail (36.9K) |
| rust/variable-length-quantity | 1st (23.4K) | fail (7.2K) | 1st (2.9K) | 1st (5.2K) | 2nd (6.9K) | 1st (6.1K) | 1st (8.4K) | 2nd (12.9K) | 1st (7.9K) | 2nd (6.8K) | 1st (4.1K) | 1st (9.8K) | 2nd (1.4K) | 1st (10.6K) | 1st (6.0K) | fail (12.3K) | 2nd (29.0K) |

\* KAT-Coder's first try here wrote the exercise's starting file over and over until the 128K limit (about 128K
tokens); Aider gets no token count for a reply cut off at the limit, so it records none.

</details>

## 75 exercises

The 50 above and 25 further ones (`subset25b.json`), for the models that ran both: the three that led the 50,
NemoChonk Nano, Ornith-1.5-35B-A3B and Qwen4-35B-A3B at two thinking levels. The others did not run the 25.

| Model | Quant | Passed of 75 | First try | The 50 | The 25 further | Tokens written | Per exercise passed | Hours: the 50 + the 25 | Ran on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-Flash-Next | IQ3_XXS (ISTA GSQ-RCO) | 63 / 75 (84%) | 33 | 41 | 22 | 3.74M | 59.4K | 10.1 + 6.1 | PC, 2 cards |
| Hy4-flash Maya-XS | IQ2_XXS | 62 / 75 (83%) | 32 | 39 | 23 | 1.01M | 16.3K | 14.9 + 5.6 | PC, 2 cards (the 50), DGX Spark, drafting (the 25) |
| Swift 1.5 | IQ3_XXS (GSQ-RCO) | 62 / 75 (83%) | 27 | 39 | 23 | 1.18M | 19.0K | 3.0 + 2.1 | PC, 2 cards |
| NemoChonk Nano 95B-A7B | UD-Q4_K_XL (Unsloth) | 53 / 75 (71%) | 22 | 34 | 19 | 1.80M | 34.0K | 10.9 + 5.8 | DGX Spark |
| Ornith-1.5-35B-A3B | IQ4_XS (bartowski) | 50 / 75 (67%) | 19 | 32 | 18 | 2.53M | 50.5K | 6.4 + 2.0 | DGX Spark (the 50), PC, 1 card (the 25) |
| Qwen4-35B-A3B (high) | UD-Q4_K_XL (Unsloth) | 40 / 75 (53%) | 12 | 29 | 11 | 852.8K | 21.3K | 3.6 + 1.6 | DGX Spark |
| Qwen4-35B-A3B (xhigh) | UD-Q4_K_XL (Unsloth) | 40 / 75 (53%) | 12 | 27 | 13 | 1.12M | 28.1K | 4.4 + 2.3 | DGX Spark |

- **Flash-Next, Hy4-flash Maya-XS and Swift stay level** over 75: 63, 62 and 62 passes (84%, 83%, 83%). Hy4-flash and
  Swift used about a third of Flash-Next's tokens (16.3K and 19.0K an exercise passed against 59.4K), and Swift
  finished the 75 in 5.1 hours on the same PC where Flash-Next took 16.2. Flash-Next passed more on the first try (33
  against 32 and 27). On the 25 further exercises alone they passed 22, 23 and 23.
- **Ornith-1.5-35B-A3B: 50 passes (67%)**, 19 on the first try. It did better on the 25 further exercises than on the 50
  (18 of 25, 72%), but still thought the most per pass after Flash-Next (50.5K tokens), and three of its replies ran
  into the thinking budget. Its 25 ran on the PC's RTX 4070 Ti, its 50 on the Spark.
- **NemoChonk Nano: 53 passes (71%)**, 22 on the first try, 34.0K tokens an exercise passed. On the 25 further
  exercises it passed 19 (76%), one more than Ornith-1.5-35B-A3B, so over the 75 it stays level with Ornith (3
  exercises apart) on two thirds of Ornith's tokens per pass (34.0K against 50.5K). The 75 took 16.7 hours on the
  Spark.
- **Qwen4-35B-A3B at its default thinking level (high): 40 passes (53%)**, 12 on the first try, 21.3K tokens an
  exercise passed. The 25 further exercises were harder for it than the 50 (44% against 58%); for the others they
  were not (72% to 92%). At `xhigh` it passed the same 40, 12 on the first try, on 31% more tokens.
- **Hours** are the exercises' own times summed (Aider's, the model's writing and the tests), on the machine named:
  they compare machines as much as models. Hy4-flash's 25 ran on the DGX Spark with drafting, its 50 on the PC's two
  cards. Qwen4 took 5.2 hours for all 75 on the Spark, a third of Flash-Next's 16.2 on the PC: it writes fewer tokens.
- One exercise is 1.3 points here: gaps under about 4 exercises are within the noise.

## How it was run

- **The exercises.** 50 of the polyglot benchmark's 225 (C++ 6, Go 9, Java 10, JavaScript 11, Python 7, Rust 7, in
  proportion), picked evenly through each language's alphabetical list, not by hand (`subset50.json`). They ran as 15
  and then the other 35; every exercise is scored on its own, so the two parts add up to the 50. The 25 further
  exercises (run 2026-12-03 and 04; NemoChonk Nano's 2026-12-24): picked at random from those not in the 50, in the same proportion
  per language (C++ 3, Go 4, Java 5, JavaScript 6, Python 4, Rust 3; `subset25b.json`), run the same way.
- **Aider** 0.86.3.dev (commit 5dc9490), its benchmark harness, the `diff` edit format, two tries, one exercise at a
  time.
- **The models, served by MoMoE's server** from a config like setup's (`configs/`): 128K of context; each model's card
  sampling, sent by the server (Aider was set to send no temperature: by default it asks for 0, greedy, which thinking
  models are not meant to run with); a thinking budget of about three quarters of the room left (about 94K). Ornith and
  KAT-Coder, Qwen3.6 and Ornith-122B: temperature 0.6, top_p 0.95, top_k 20 (Qwen3.6's coding set; Ornith-122B drafted
  with its MTP layer, `--mtp 3`, which keeps the text its own); Flash-Next and Swift:
  1.0 / 0.95 / 20; Inkling: 1.0 (its generation_config), with its default 2,048-token reasoning-level budget turned off
  so it had the same room as the others; GigaChat4: 1.0 / top_p 0.95 (its card names no defaults: ai-sage's own
  evaluation setting); Hy4-flash: 0.9 / top_p 1.0; Flint: 1.0 / 0.95 / 20; Nemotron 3.5 Lightning: 1.0 / 0.95; Gemma 4:
  1.0 / 0.95 / 64, with thinking on for every request (`"reasoning_effort": "high"` in its config: its template thinks
  only when asked; its first 9 exercises without thinking passed 3 on about 3K tokens each, and were run again).
  Maya-M drafted with AngelSlim's MTP block (`--mtp 1`): the model checks every drafted token, so the text is its own.
  Qwen4-35B-A3B: its card's thinking-mode sampling, 1.0 / 0.95 / 20, min_p 0, presence penalty 0, at its default
  thinking level, `reasoning_effort` high (Aider sends no effort, so the template's default applies; its levels are
  xhigh, high, low and off), no drafting; the `xhigh` run asked for that level in every request.
  DeepSeek-V4.1-Flash (IST-DAS 2.00 bpw, with its Engram table): 1.0 / top_p 1.0 (the server's DeepSeek defaults), its
  default thinking level, and the server's DeepSeek thinking budget of 32,768 tokens (nothing in its config raised it,
  unlike the others' ~94K); drafting with its DSpark model, which checks every drafted token. NemoChonk Nano
  (Unsloth's UD-Q4_K_XL): setup's sampling, 1.0 / top_p 1.0 / min_p 0.005, with thinking on at `reasoning_effort` high
  (in its config), no drafting.
- **The machines.** The DGX Spark (Ornith-35B and -122B, KAT-Coder, Qwen3.6, Inkling, GigaChat4, Flint, Lightning,
  Hy4-flash Maya-M, Qwen4-35B-A3B, DeepSeek-V4.1-Flash, NemoChonk Nano; 16-bit KV) and the PC (Ryzen 9 5950X, 62 GB, RTX 4070 Ti + RTX 3060; Flash-Next and Swift with the
  3060 as the helper tier, Hy4-flash Maya-XS split across both cards, Gemma 4 on the 4070 Ti alone; 16-bit KV). Scores
  and token counts do not depend on the machine; times do, so they are not compared here.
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

`bench/results/2026-11-30-aider-polyglot/`: `results.jsonl` (one line per model and exercise; `results-25b.jsonl` for
the 25 further exercises), `make_tables.py` (the
tables above), `collect_results.py` (results.jsonl from Aider's run folders), the configs, and the harness scripts
(`harness/`: the toolchain install, the test-runner patch, the reference-solution check, the runner).
