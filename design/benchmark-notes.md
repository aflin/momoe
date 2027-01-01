# Benchmark notes

The details behind the README's speed tables: how each column was measured, what drafting does per model, and what
the engines' speed-ups were measured at. The raw numbers are in [bench/results](../bench/results).

## How the tables were measured

2026-10-19 unless named; the M1 Ultra and Spark columns and LFM2.5-8B on the PC 2026-10-20; Ornith-122B and the M4
Air column 2026-10-21 ([its results](../bench/results/2026-10-21-every-model-everywhere/README.md)); Flint, Gemma 4,
Nemotron 3.5 Lightning and the 8 GB Mac mini 2026-10-22. `momoe-cuda` / `momoe-metal` built with ggml from llama.cpp
b11724.

- **Strata's engine on the PC:** `tools/strata_bench.py`, three runs, medians: "chat decode" in the table.
- **`momoe-cuda` and `momoe-metal`:** the engine on its own, greedy, the second half of a 300-400-token answer, with
  the arguments setup wrote (drafting where they have it); "server" rows: the server's own speed over a long chat.
- **The Spark:** one model at a time under a watchdog. GLM-5.3-Flash with `--mtp 3`, 160 tokens; its server and the
  runs without drafting, 2026-10-17. UD-IQ3_XXS (113 GiB, setup's choice on the Spark) is a quarter smaller than
  UD-IQ4_XS (146 GiB): nearly all its experts fit in memory (97.6% of expert reads from the pool) and it writes 1.3-1.4
  times as fast, more with drafting.
- **The Jetson:** 16K context. llama.cpp b11724, `llama-bench` tg128.
- **The Macs:** setup's configs: every expert in memory where it fits beside the KV cache (Flash-Next IQ3_XXS and Swift
  at 32K context, the others at 64K), else an expert pool and the rest from the SSD (Unsloth's Flash-Next: 36 GiB on the
  M1 Ultra; GLM: 29 GiB; on the M4 Air, Flash-Next IQ3_XXS 11 GiB and Ornith 14 GiB, from the memory free when setup
  ran, with Firefox open). The Flash-Next family drafts with Strata's draft layer (its ~5 GB of MTP tensors from Qwen's
  checkpoint, packed Q2_0, as Strata's setup does on a PC) unless every expert fits only without it (Flash-Next IQ3_XXS
  on the M1 Ultra, before graphs were kept: 29.7 tok/s without it, 24.3 drafting from a 37 GiB pool; Unsloth's
  UD-IQ4_XS: 19.0 drafting from 36 GiB, 12.4 without from 39). Unsloth's Flash-Next and GLM on the M1 Ultra: 2026-10-19
  (an expert pool: no graphs kept). The files larger than Metal's working set (48 GiB on the M1 Ultra) were not run in
  llama.cpp: that took a MacBook down.
- **The M4 Air as an 8 GB Mac:** setup's 8 GB config (a 3 GiB pool, 16K context; setup run with
  `MOMOE_MAC_MEMORY_GIB=8`), with 10 GiB locked away (`mlock`) and about 5 GB left free beside macOS and the open
  programs; with all 32 GB the same runs wrote 43.3 and 12.0 tok/s (14.8 for the 24B before; the same with the
  wait-for-event thread off). It does not simulate an 8 GB Mac's smaller Metal limit; the real 8 GB Mac mini is in
  [its results](../bench/results/2026-10-22-mac-mini-8gb/README.md).
- **Before 2026-10-19:** Ornith on the M4 Air, its 16 GB simulation and llama.cpp beside them are in
  [mac-port.md](mac-port.md).

Correctness: every model's greedy output was compared with llama.cpp's (48 or 64 tokens: the same, or parting only
where the top two tokens are within a few hundredths of each other, which was checked); for Flint, Gemma 4 and
Lightning also KL over 300 tokens fed llama.cpp's own (their results folders). The server answered a chat, made a tool
call (whole and streamed) and answered after the tool's result; Lightning and Gemma 4 only on the PC.

## Against llama.cpp

How the README's table reads: writing speed in tokens per second. llama.cpp is shown at the best of the placements tried: "N on CPU" is
`--n-cpu-moe N` (the experts of N layers in RAM); "MoE cache G" is `--cpu-moe --moe-cache-mib` (every expert in RAM, a
cache of G on the GPU, llama.cpp's own expert cache since 2026-10-07). \* = drafting, both sides with the same MTP
layer. "MoMoE" is with setup's config, on the same prompt as llama.cpp's, not the one in the README's speed table, so
with drafting (\*) it could differ from it: how many drafted tokens are kept depends on the text (on this chat 85-89%: the
PC's Flash-Next wrote 65.5-76.7 here against 57.9 in the speed table then). Since 2026-12-24 the drafted rows of the PC,
the Spark and the M1 Ultra are the speed table's. The PC's `momoe-cuda` rows were measured again on
2026-12-03; llama.cpp's are from their first runs (October-November 2026).

- **Drafting rows (\*):** llama.cpp drafts with the same MTP layer (`llama-server --spec-type draft-mtp`, b11724), shown
  at its best number of drafted tokens (2-4); MoMoE drafts 4. Both sides: greedy, the same prompt, 400 tokens (MoMoE:
  its engine, the answer's second half; llama.cpp: its server's own timing over all 400). On the M1 Ultra, without
  drafting the two are level (92.0-96.1 tok/s against 89.6-96.1); llama.cpp gained more from drafting (Qwen3.6: 1.66x
  against 1.41x, October; with 0.1.2 through its server, 2026-12-23: 1.63x, 149.6 against llama.cpp's 150.1). Ornith's MTP layer is a weak drafter in both (llama.cpp: 54% of its drafts kept at 2, 28% at 4):
  without drafting both write 96.1. On the M4 Air, where it runs from a 14 GiB pool and the SSD, drafting still wins
  (30.7-31.7 against 24.6-25.2 tok/s without: a window shares the experts' reads).
- **The M4 Air** (2026-10-21, every expert in memory): MoMoE is ahead on the Qwen3.6 family, without drafting
  (Qwen3.6 33.2 against 28.9, Ornith 40.9 against 35.3) and more with it; level on LFM2.5-24B. Ornith's draft layer
  gains llama.cpp little there (36.1 with 2 drafted, slower with 3-4); MoMoE drafts only while that layer is sure (1.91
  tokens a window) and writes 49.3. Two runs each, within 0.4 tok/s.
- **llama.cpp's MoE cache** (`--moe-cache-mib`, added 2026-10-07 in llama.cpp #29887: the experts stay in RAM, a GPU
  cache holds the recently used ones; batches up to 32 tokens). Measured on the PC 2026-10-22 with a37cc46, its server
  at 32K context, greedy, the same 300-token chat as MoMoE's server. Flash-Next IQ3_XXS: its default fit 22.5 tok/s;
  every expert in RAM with a 4 / 5 GiB cache 21.2 / 23.1 (6 GiB and more do not fit beside its dense weights and KV
  cache); its fit plus a 2 / 4 GiB cache 18.3 / 17.1. Ornith-1.5-35B IQ4_XS: its fit 57.2; a 4 / 6 / 8 / 8.5 GiB cache
  45.3 / 62.6 / 77.8 / 75.1 (9 GiB does not fit); the 8 GiB cache with MTP drafting 63.5 (2 drafted; 3 does not fit).
  MoMoE's servers on the same chat, drafting as setup writes: 65.5 / 76.7 and 131.6 / 153.5 (two runs; 85% and 89% of
  the drafts kept).
- **NemoChonk Nano** (2026-12-22, llama.cpp e251ff1fd built on each machine): both greedy on the same 40-token
  code prompt, a 400-token answer; MoMoE its engine with setup's config (64K context), the answer's second half (two
  runs); llama.cpp its server's own timing (after a warm-up answer). The PC (RTX 4070 Ti, in the 62 GiB test cap):
  llama.cpp's best of its default fit (40.5 / 30.4 tok/s for UD-IQ2_XXS / UD-IQ3_XXS), every expert in RAM (34.5),
  `--n-cpu-moe` 30 / 34 (36.6 / 36.3; 24 does not fit) and its expert cache `--cpu-moe --moe-cache-fit` (57.2 / 33.1,
  a 3.6 GiB cache); MoMoE computes the experts the card does not hold on the CPU (it measured that path at 19-25 ms
  a token against 28-36 for copying them). The Spark (UD-Q4_K_XL) and the M1 Ultra (UD-IQ2_XXS): every weight on the
  GPU for both. The speed table's numbers are the server benchmark's (shorter answers).
- **Qwen4-35B-A3B UD-Q4_K_XL on the Spark** (2026-12-10): MoMoE with setup's config (32K context, every expert in
  memory, no drafting), its engine on its own, greedy, a 400-token answer, the second half (two runs); llama.cpp b13156
  `llama-bench` tg128, every layer on the GPU (three repeats). The whole model fits, so MoMoE's expert handling has
  nothing to save there, and llama.cpp is 6% ahead.
- **GLM-5.3-Flash UD-IQ3_XXS on the Spark** (2026-10-22, llama.cpp a37cc46, `llama-bench` tg64 under a watchdog that
  kills it under 8 GB of available memory). Every layer on the GPU does not fit beside the system (its 112 GiB are RAM
  on the Spark: killed at 7 GB available), nor every expert on the CPU with llama.cpp's defaults (its host buffer and
  repacked copies are RAM too). With `--no-host 1 --repack 0 -lm mmap` the CPU's experts stay in the mapped file:
  `--n-cpu-moe` 99 / 26 / 16 / 10 / 6 / 5: 3.27 / 3.74 / 5.08 / 7.10 / 9.73 / 10.85 tok/s, the lowest available memory
  108 / 62 / 38 / 23 / 13 / 11 GB (4 would leave about 8). The table's earlier 1.3 was a 48-token check with every
  expert on the CPU, cold.
- **GLM-5.3-Flash UD-IQ4_XS on the Spark** (the same way): 146 GiB, more than the memory, so whatever the split some
  experts are read again from the SSD through the page cache. `--n-cpu-moe` 99 / 30 / 25 / 20 / 18 / 15: 2.26 / 3.03 /
  3.10 / 3.52 / 3.19 / 2.64 tok/s, the lowest available memory 107 / 59 / 43 / 27 / 21 / 12 GB: the best in the middle
  (more experts on the GPU leaves less page cache for the CPU's). MoMoE reads the experts it lacks from the SSD past the
  page cache (`--direct-io`): 9.3 tok/s, 11.7 drafting. The table's earlier 2.3 / 2.5 was the older cold check.
- **Swift 1.5 IQ3_XXS on the Spark** (2026-12-02; llama.cpp 15fcfc735, every layer on the GPU, flash attention, under
  a watchdog that kills it under 8 GB available: the lowest was 42 GB). `llama-bench` pp4096 / pp16384 / tg128: 1,135 /
  1,081 / 36.0 tok/s; its server wrote 34.2 / 33.0 on a short and a 9,830-token prompt. MoMoE with setup's config
  (32K, chunk 1024, every expert in memory, no drafting) through its server: 35.2 tok/s chat, 31.8 agent session,
  prompts 1,085 / 1,064 (4K / 16K). Fed llama.cpp's greedy tokens, 199 steps: KL 0.0005 / p99 0.0069 / the same top
  token 99.5% on the code prompt, 0.0036 / 0.0208 / 97.0% on the document
  ([bench/results/2026-12-02-swift-spark-llamacpp](../bench/results/2026-12-02-swift-spark-llamacpp)).
- **Ling-3.0-flash Sante IQ3_XXS** (2026-10-26; llama.cpp 7182ef7, its server at 32K context, greedy, the same 300-token
  code prompt as MoMoE's engine, three runs, the first one warming its cache): `--cpu-moe --moe-cache-mib 6144`
  27.1-27.4 tok/s (8192 does not fit), `--n-cpu-moe` 38 / 40 26.0-26.7 / 24.9-25.7 (36 does not fit at 32K;
  `llama-bench` tg128 at 36: 23.6). MoMoE with setup's config: 33.5 (the second half), the plain model 35.6.
  [bench/results/2026-10-26-ling3](../bench/results/2026-10-26-ling3/README.md).
- **Flint** (2026-10-22; llama.cpp a37cc46, the commit that added it; 32K context; greedy 300 tokens, two runs): MoMoE
  runs it as LFM2.5 with every block attention, attention sinks, a 513-token sliding window on 35 of its 49 blocks
  (their keys and values in a ring of 1,792 positions: 0.14 GiB, not 2.3 at 32K), a shared expert, and llama.cpp's
  per-expert scaling of the down projection's input (left out on Metal for a few tokens, where its matrix-vector
  kernels read the input as f32: 38.4 -> 42.2 tok/s on the M4 Air, the same tokens). On the PC the CPU computes the
  experts the card does not hold, through the mailboxes, in a decode graph kept and replayed as a CUDA graph
  (UD-Q4_K_XL: 35 with the copies -> 57 -> 66 tok/s). Against llama.cpp over 300 tokens fed its own: KL means
  0.0015-0.0023, the same top token 98-100% (a 6K-token prompt: 0.008, with the ring or without it).
- **Gemma 4 and Lightning** (2026-10-22; llama.cpp a37cc46; greedy 300 tokens, two runs; llama.cpp `llama-bench`
  tg128 at its best fit, and for Gemma 4 UD-IQ3_XXS also its server at a 32K context, where the whole model no longer
  fits the 12 GB card): on the PC the CPU computes the experts the card does not hold; elsewhere every expert is in
  memory. Against llama.cpp over 299 tokens fed its own: Gemma 4 KL means 0.0005-0.0008 (all 299 greedy tokens the same
  on the PC and the Spark), Lightning 0.0048-0.0078 with the same top token 98-99% (as much without the CPU's experts:
  llama.cpp's reference computed 45 of its MoE layers on its CPU).
  [bench/results/2026-10-22-gemma4-lightning](../bench/results/2026-10-22-gemma4-lightning/README.md).

## Long prompts and ggml b13876 (0.2.0, 2026-12-31)

Qwen4-35B-A3B UD-Q4_K_XL, the engine on its own (`--tokens-file`, greedy), prompts in 1,024-token chunks on the Spark
and 512 on the M1 Ultra; llama.cpp b13876 (6ea86e841) `llama-bench`, every layer on the GPU, flash attention, the same
batch sizes.

- **Prompt speed on the Spark, 8,192 tokens:** 0.1.10's engine 1,883 tok/s; with ggml b13876 1,985; with the fixes that
  let its fused kernels run (the short convolution's state as one kernel, the hyper-connection norm fused with its
  weight, the linear attention's projection split as views) and a warm-up at the start, 2,384. llama.cpp: 2,719
  (after its own warm-up run). 98,790 tokens: 1,798 -> 2,052 tok/s.
- **Writing on the Spark** (no drafting, after a 5-token prompt): 53.8 tok/s; llama.cpp `tg128` 57.9.
- **Long prompts, QSA:** Qwen4's attention layers each keep 2,048 earlier positions a token (its indexer); 0.1.10
  computed over every position and masked the rest, so a chunk's cost grew with the context. Now the kernel reads the
  selected positions alone. A 512-token chunk on the M1 Ultra at 74K deep: 950 ms -> 619 ms (llama.cpp 548 ms).
  A 99K prompt on the M1 Ultra: 156 s -> 113 s read (llama.cpp's 98,304 tokens: 96 s, without its MTP layer).
- **The pause after a long prompt:** 0.1.10 ran the MTP draft layer over the whole prompt after reading it, every
  position's state held: 36 s at 198K and 131-206 s at 397K on the Spark, and at 989K it ran the Spark out of memory
  (64 GB of states). The layer now runs chunk by chunk with the prompt (as llama.cpp's MTP drafter) and with its own QSA
  indexer: the first tokens 0.2 s after the prompt at 198K; 989,360 tokens read in 1,461 s (677 tok/s), the engine's
  host memory 8.5 GB.
- **A fact planted at the start of the prompt** was found at 26K, 198K, 397K and 989K tokens on the Spark (1M context).
- **The same on a PC, strata-q4** (the 4070 Ti, int8 cache, 1M context; each run reused the one before's prefix):
  26K at 3,118 tok/s, 198K at 3,097, the next 201K to 397K at 2,397, the next 596K to 989K at 1,563; the planted fact
  found each time, no pause after the prompt.
- **The output:** against 0.1.10's dense attention, 64 steps after 98,790 tokens: mean KL 0.0003 on the Spark (0.1.10
  against itself 0.0002). ggml b13876's kernels change the numbers a little on other models as well (mean KL 0.0007 to
  0.0199 against 0.1.10, the same on CUDA and Metal); a real text's perplexity (512 tokens of docs/DETAILS.md after 512)
  is unchanged within 0.2%: Ornith-35B 5.625 -> 5.615, Qwen4 4.315 -> 4.322 on the M1 Ultra.

## Drafting per model

\* in the tables: the model's own multi-token-prediction (MTP) layer proposes up to 3 or 4 tokens ahead and the model
checks them in one pass, keeping only what it would have written itself (on the Spark, Qwen4 and Unsloth's
Flash-Next also with copy drafting, and Flash-Next with a DFlash 2 drafter instead of its MTP layer: below). Without
\*: the other Flash-Next sizes on the Spark, and Flash-Next IQ3_XXS and Swift on the M1 Ultra (where every expert fits
only without the draft layer, which measured faster) were measured without it, LFM has no MTP layer, and MoMoE does not
yet draft with Bolt's.

Ornith-122B drafts only where (nearly) every expert is in memory, and setup adds `--mtp 3` only there (the Spark 26.4
-> 33.2 tok/s, the M1 Ultra 16.4 -> 19.8): on the PC the CPU computes the experts the card does not hold and drafting
was slower (19.1 -> 12.5), on the M4 Air (an 11 GiB pool, the rest from the SSD) 4.1-4.5 -> 4.0. Its greedy tokens
against llama.cpp's (64): the same on both Macs and on the Spark with drafting; `momoe-cuda` without drafting parts at
token 33, a three-way choice where each engine puts the weights differently (llama.cpp 0.53 / 0.28 / 0.19,
`momoe-metal` 0.56 / 0.39 / 0.05, `momoe-cuda` 0.36 / 0.38 / 0.25). Over 300 tokens fed llama.cpp's own, both are as
close to it (KL from llama.cpp's top 20, mean / median: `momoe-cuda` on the Spark 0.0107 / 0.0006, `momoe-metal` on the
M4 Air 0.0108 / 0.0006; the same top token 98.3% and 99.0%; Ornith-35B: 0.0028 and 0.0030).

GLM on the M4 Air drafts no tokens: from a pool of 9% of its experts drafting measured slower (1.0-1.1 against 1.4
tok/s).

## What the engines do for speed

- **A wait-for-event thread (`momoe-metal`).** One thread waits on the CPU's wait-for-event instruction while a request
  runs. Without it, macOS held the engine's main thread on the efficiency cores and the GPU's clock low, at random from
  run to run and on every request through the server (LFM2.5-8B on the M1 Ultra, through `momoe start`: 64-69 tok/s;
  with it 120-128). Thread priorities and launchd's `Interactive` did not change it.
- **Kept graphs (`momoe-metal`).** A graph is built once for its shapes (the tokens, the attention window, the outputs
  read back, the k-pool blocks a batch finishes) and computed again with the next token's inputs, the KV caches written
  at rows given as an input. Building it each token kept the GPU waiting (LFM2.5-8B: 0.83 ms of 8.3), and the GPU's
  clock follows how soon the next token's work arrives: llama.cpp with one thread, or without polling, wrote 78 tok/s at
  ~800 MHz; with two polling threads 182 at ~1,290 MHz. With graphs kept, LFM2.5-8B went from 120 to 185 tok/s (its
  server: 177.5) and LFM2.5-24B from 57 to 104; the other models 7-20% faster; the same tokens as before on every
  model. Only where every expert is in memory: with an expert pool (Unsloth's Flash-Next, GLM) a graph is built each
  token, as before. `MOMOE_NO_GRAPH_REUSE=1` turns it off.
- **In-place delta-net state and a direct router choice (`momoe-metal`),** from comparing its graph with llama.cpp's
  node by node (Qwen3.6 without drafting, 76.5 -> 92.2 tok/s, llama.cpp 90.3): the delta net's new state is written into
  its cache as one row, the shape ggml-metal's GATED_DELTA_NET + CPY fusion takes, so the kernel writes it in place (it
  was a 2 MB copy after each of the 30 layers: -1.8 ms a token); and with every expert in memory, the router's choice
  goes to the experts as it is (no copy of it, no slot lookup: 80 small kernels a token fewer). The same tokens as
  before on every model but the Coder, which parts at token 263: with 10 experts a token (no fused reduce for more than
  8) ggml-metal adds them in another order, and on this prompt fewer of its drafts were kept (48.9 tok/s, before 56.0;
  on two other prompts faster: 40.8 -> 46.8, 36.8 -> 37.4). `MOMOE_NO_DIRECT=1` turns the second off. On `momoe-cuda`
  only the first (no faster there: CUDA graphs).
- **CUDA graphs (`momoe-cuda`).** Kept graphs run as CUDA graphs (their kernels launched together, not one by one;
  graphs kept without it: 283): LFM2.5-8B on the PC 255 -> 305.5 tok/s (llama.cpp 305.8), on the Jetson with every
  expert in memory 18.2 -> 20.3 (llama.cpp 20.5), on the Spark 5-9% faster. Not for Bolt with its experts on the CPU
  (its own kept decode graph) nor across two cards (not measured).
- **Drafting's embedding lookup (`momoe-cuda`).** Drafting copied the whole token-embedding table from RAM to the GPU
  for every drafted token (540 MB for Qwen3.6, ~10 ms on the Spark); its rows are now looked up on the CPU, as the
  model's own pass did: on the Spark, Qwen3.6 59.5 -> 125.2 tok/s, KAT-Coder 57.5 -> 99.4, Ornith 66.2 -> 104.1. The
  same tokens as before on every model. GLM-5.3 drafts without that copy: 19.4 -> 19.7.
- **The pool fitted to the GPU's working set (`momoe-metal`).** At load the largest graph's buffers are reserved and
  the expert pool shrinks to what the working set leaves less 512 MiB (an 8 GB M1: Gemma 4 with setup's 3 GiB pool
  needed 6.45 of 5.33 GiB and crashed). `MOMOE_METAL_MARGIN_MIB`, `MOMOE_NO_METAL_FIT=1`.

## The two-card measurements

How the helper tier works: the main card runs the model as it would alone, the helper card holds the next experts in
line and computes them itself, and the RAM holds the rest. Each expert is in one place only: what the main card lets go
moves down to the helper, and the helper's evictions move to RAM. With Flash-Next IQ3_XXS it left 19.0 GB of the PC's
memory available against 8.6 GB on one card (2026-10-24), and with Unsloth's 88 GB UD-IQ4_XS (larger than the RAM)
prompts read about twice as fast. The answers are not bit-identical to one card's.

The Qwen3.6 family (Qwen3.6, Ornith-1.5-35B, KAT-Coder) runs on two cards too, but only when asked: `--gpus a,b`
(a layer split) or `--gpus a,b --helper-tier`. A second card is no clear gain there, because one 12 GB card already
holds most of its experts. Measured with Ornith-1.5-35B IQ4_XS on the same two cards (the 3060 also holding ~3.9 GB of
another program), `tools/strata_bench.py`, 2026-10-23, tok/s:

| | one card | layer split | `--helper-tier` |
| --- | ---: | ---: | ---: |
| 32K context: short chat / agent session | 126.3 / 136.6 | 128.3 / 106.6 | 130.8 / 130.8 |
| 32K context: reads a 16K-token prompt | 4,475 | 3,569 | 3,513 |
| 256K context: short chat / agent session | 103.5 / 114.3 | 121.7 / 110.3 | 127.2 / 118.0 |
| 256K context: reads a 16K-token prompt | 4,459 | 3,712 | 3,497 |

With a large context (where the KV cache takes the card's room for experts) the helper writes short chats ~20%
faster; agent sessions are about the same and long prompts ~20% slower. (256K: the English draft vocabulary, for the
split's room.) Its helper does not compute prompt rows for this family: the primary card reads them.

The helper tier with a 262K context: the KV cache leaves the 4070 Ti room for fewer experts (1,071 instead of about
2,850). In everyday use with that config (2026-10-18, 7 answers of 115-4,572 tokens), it wrote 43.6-56.1 tok/s with a
54-71% hit rate in the main card's cache. The first answer after each start was about 20 tok/s, while the caches fill.

Ornith-1.5-122B UD-IQ3_XXS on the same two cards (2026-10-21, `momoe-cuda`): with `--helper-tier` the CPU computes the
experts neither card holds, as on one card, and the 3060 keeps its share out of RAM. It writes 12.0-12.2 tok/s against
19-21 on the 4070 Ti alone (each layer's hand-off between the cards costs ~27 ms a token), and against 8.7 with the
helper and the experts copied in instead.

The layer split runs with the CPU's experts and the mailboxes since 2026-11-04 (one address for the mapped memory on
every card); setup splits GLM-5.3-Flash and MiniMax M3.1 Flash by itself across two cards under 16 GB each. GLM-5.3-Flash
UD-IQ2_XXS: 4.5 tok/s on both against 3.8 on the 4070 Ti alone; MiniMax: 2.9-3.8 against 1.4 with the copies
([2026-11-04-glm53-pc](../bench/results/2026-11-04-glm53-pc/README.md),
[2026-11-03-minimax31](../bench/results/2026-11-03-minimax31/README.md)).

## Drafting on the Spark (2026-12-23)

The README's drafting table: one request per task, thinking off, greedy (temperature 0), streamed, the rate taken by
the client from the first to the last token: a new LRU cache class in Python (900 tokens), a 168-line Python file
rewritten with one variable renamed (2,466 tokens), a short story (600-800 tokens). The DGX Spark, one engine at a time.
MoMoE with the config setup writes (UD-Q4_K_XL: `--mtp 1 --mtp-gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --lookup 64
--lookup-min 12`; Unsloth's Flash-Next UD-IQ4_XS: `--dflash Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf --dflash-draft 7
--dflash-pmin 0.5 --lookup 64 --lookup-min 12`), the second run after a start (the first reads the model files from
the SSD). llama.cpp e251ff1fd (2026-12-22): `llama-server`, every layer on the GPU, its best setting per task of none,
`--spec-type ngram-mod`, `draft-mtp,ngram-mod` (the same MTP file), `draft-dflash2` and `draft-dflash2,ngram-mod` (the
same drafter file as MoMoE's). Nibbler 0.4.12 built from source, its own files (NVIDIA's NVFP4 checkpoint, its DFlash 2
drafter), `--ctx 32768 --slots 1 --kv-gib 4`.

- The drafter files are conversions by others of the drafters' published weights: incoai's GGUF of its Flash-Next
  drafter, gufo-org's of RadixArk's Qwen4 drafter. Each drafts as llama.cpp's port does: the same tokens kept per
  verify step (Qwen4: 2.46 against 2.39 on the rewrite, 1.73 against 1.74 on prose).
- Greedy text with drafting is not byte for byte the text without it: verifying several tokens in one batch changes
  near-ties (llama.cpp's MTP drafting parts the same way). The rewrite was the same with and without drafting in every
  run; new code and prose part at a near-tie (Qwen4: character 968 of 3,587 and 6 of 2,582).
- The server benchmark (`tools/strata_bench.py`, medians of three), the same configs: Qwen4 chat 52.5 -> 65.4 tok/s,
  agent turns 45.6 -> 54.0, prompts at 4K / 16K 2,076 / 2,000 -> 1,955 / 1,856; Flash-Next chat 29.5 -> 41.9, agent
  26.0 -> 32.2, prompts 1,062 / 1,037 -> 1,076 / 1,033.  The speed table's Spark rows for these two are its chat speed.
- Where the engine time went before this work: a failed draft ran the kept tokens again; windows of 9-31 tokens read
  the expert pool's every slot (a 16-token window 81 ms, now 30); the MTP layer's first products ran on the CPU (a
  64-token read 13 ms, now 3.3). Step by step in the commits of 2026-12-22 and 23.

A 64 GB Mac (the M1 Ultra, macOS 15): Metal lets the GPU hold 48 GiB, and MoMoE keeps 3% of it free. Flash-Next
IQ3_XXS with every expert in memory allocates 46.4 GiB at 32K context: 38.9 / 35.8 / 38.0 tok/s on the three tasks
(the speed table's 38.2). The DFlash 2 drafter adds 0.67 GiB, the MTP layer 1.10; then the pool holds only 83-98% of
the experts, every draft reads the rest from the SSD, and drafting is slower (29.5-29.9 on new code). At 16K context
the drafter fits beside every expert (46.55 GiB): 63.6 / 58.0 / 36.7, with copy drafting 63.6 / 116.2 / 36.8. A
higher limit (`iogpu.wired_limit_mb`) would allow both at a larger context; not measured.

**The M1 Ultra's drafted (\*) rows, again (2026-12-23):** the 0.1.2 release installed by its installer, each model set up
by `momoe setup` with its own config (the files copied from the NFS share to the local disk first), the speed table's
prompt through the server (the model's chat template and thinking default, greedy, 300 tokens); the number is the
server's own decode rate over the answer, the second of two runs. (The earlier rows were the engine on its own, the
second half of the answer; the server's speed is what an app sees, and the verify windows' improvements of
2026-12-22/23 are in its loop. Timing streamed chunks from the client undercounts with drafting: a window's kept
tokens come in one chunk.) Qwen3.6 Unsloth 129.3 -> 149.6, bartowski 117.1 -> 159.7, KAT-Coder 104.9 -> 131.6,
Ornith-35B 92.7 -> 109.8, Flash-Next Coder IQ1_M 48.9 -> 63.0 (3 drafts, the MTP pack), Ornith-122B 19.8 -> 29.0
(a 36 GiB pool, 93% of the experts), Unsloth's Flash-Next 19.0 -> 23.3 (36 GiB, 65%). A model whose pool holds only
part of its experts is measured after a warm-up on another coding question, not on a repeat of the same one: a repeat
finds the very experts its answer needs already in the pool (Ornith-122B 31.1, Flash-Next 25.5 on a repeat). Ling-3.0-flash Sante not run
again (its file is not on the Mac). The llama.cpp comparison's M1 Ultra rows take the same new numbers; llama.cpp's
there are from October.

**The Spark's drafted (\*) rows, again (2026-12-24):** the same way as the M1 Ultra's above (0.1.2 installed by the
one-liner, setup's config, the table's prompt through the server, the second of two runs; the files on the NFS share
copied to local disk first). Qwen4 65.4 -> 73.2 (MTP + copy drafting, setup's new default; 65.4 was the server
benchmark's chat), Unsloth's Flash-Next 41.9 -> 66.9 (DFlash 2 + copy drafting; 41.9 was that chat too), Qwen3.6
Unsloth 125.2 -> 144.7, bartowski 123.6 -> 172.3, Ornith-35B 104.1 -> 118.4, KAT-Coder 99.4 -> 131.1, Ornith-122B 33.2
-> 42.3, Hy4-flash Maya-XS 29.7 -> 33.6 (its drafter is opt-in, `--draft on`: setup's default config writes 22.9).
Every expert in memory for those; the first run of each was slower (reading the files' pages the first time). GLM-5.3
UD-IQ3_XXS (a 90.8 GiB pool, 89% of its experts) 19.7 -> 19.8 and DeepSeek-V4.1-Flash (76.4 GiB, 62%) 19.2 -> 27.8:
after a warm-up on another coding question; on a repeat of the same prompt 21.1 and 40.2. The llama.cpp comparison's
GLM-5.3 row takes the new number.

**The PC's drafted (\*) rows and the last two others, again (2026-12-24):** the same way (0.1.2 by the one-liner,
setup's config, the server, the table's prompt). The PC: firefly's RTX 4070 Ti alone (`--gpu 1`), setup and the server
in a 62 GiB memory group (the RAM the PC column was measured with). A 12 GB card holds only part of each model's
experts, so every row is after a warm-up on another coding question. Flash-Next IQ3_XXS 57.9 -> 78.5, Qwen4 117.1 ->
135.7, Swift 1.5 63.4 -> 78.5, Unsloth's Flash-Next 18.4 -> 34.0, Qwen3.6 Unsloth 158.7 -> 205.7, bartowski 157.5 ->
209.0, Ornith-35B 128.8 -> 170.8, KAT-Coder 126.2 -> 162.9; Flash-Next Coder IQ1_M 54.8 -> 31.7, the one lower: on a
repeat of the same prompt it writes 52.2 (the old number was the server benchmark's chat, its prompts repeated), and
holding 1 GB of VRAM back (it starts with 507 MiB free) changed nothing (33.4); Strata's engine is unchanged since
0.1.1. The older PC numbers were `tools/strata_bench.py`'s chat. The M1 Ultra: Ling-3.0-flash Sante 27.0 -> 31.5 (a 38
GiB pool, 82% of its experts; 35.2 on a repeat). The Spark: GLM-5.3 UD-IQ4_XS 11.7 -> 12.4 (88.1 GiB, 66%; 12.4 on a
repeat too). The llama.cpp comparison's drafted rows take these numbers.

**Flash-Next IQ3_XXS and Swift 1.5 IQ3_XXS with drafting on the Spark (2026-12-24):** setup gave these two families no
drafter on the Spark (only Unsloth's family was measured with it), so their speed table cells were without drafting.
Measured with 0.1.3 (the one-liner), setup's config, then the same with the Unsloth family's drafting (the DFlash 2
drafter, `--dflash-draft 7 --dflash-pmin 0.5`, copy drafting `--lookup 64 --lookup-min 12`); every expert in memory,
about 3 GB more taken by the drafter (67 -> 64 GB left). The table's prompt (the second of two runs): IQ3_XXS 35.2 ->
82.4, Swift 34.9 -> 78.3; the three tasks (`speed3.py`): IQ3_XXS 34.3 / 33.5 / 34.2 -> 91.9 / 276.7 / 43.5, Swift
30.0 / 33.3 / 29.2 -> 72.8 / 288.2 / 35.5. Faster on every task, so it is now setup's default on the Spark for both
families (the drafter is Flash-Next's; Swift is a fine-tune of it). The Coder IQ1_M (half the experts), measured the
same way that night: the table's prompt 33.7 -> 74.4, the three tasks 33.6 / 32.2 / 33.6 -> 83.8 / 313.5 / 40.4 (84
-> 81 GB left); its default too.

**DeepSeek-V4.1-Flash-1214 (2026-12-30):** IQ2_XXS (2.00 bpw), set up by `momoe setup` on each machine (pictures off,
setup's default), the speed table's prompt through the server (the model's chat template and thinking default, greedy,
300 tokens), the server's own decode rate. Its pool holds only part of the experts, so after a warm-up on another coding
question, the table's prompt once. The Spark (momoe-cuda, the DSpark drafter): 28.0 (the warm-up 19.7); the M1 Ultra
(momoe-metal, a 28 GiB pool, no drafter): 8.1 (the warm-up 7.7). 1017's Spark row (27.8) was measured the same way
(2026-12-24); its M1 Ultra row (7.4) is the server benchmark's chat (docs/DEEPSEEK41.md), not the table's prompt. The
PC is not measured yet (the files were on a hard disk there).
