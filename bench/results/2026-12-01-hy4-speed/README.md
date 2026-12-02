# 2026-12-01: Hy4-flash faster on the PC

Hy4-flash Maya-XS (IQ2_XXS) on firefly: RTX 4070 Ti 12 GB + RTX 3060 12 GB, Ryzen 9 5950X, 62 GB of RAM, CUDA 13.0,
the model on the NVMe disk. "main" is momoe main f65855e62; "new" is the branch commit with the four changes below.
Every row is the server's benchmark (`tools/strata_bench.py`, 3 runs a test, the medians), run the same day, the
folders here.

## Where the time went

At 128K on both cards (layers split auto: 0-21 on the 4070 Ti, 22-41 on the 3060), a token took about 60 ms:

- The CPU's experts about 17 ms of it (`MOMOE_CPU_PROF`). Their arithmetic is not the limit: ggml's IQ2_XXS dot
  product runs at 34 GB/s on 16 threads on Hy4's 1,536-wide rows, near the 38 GB/s the RAM gives (two rewrites, the
  signs computed and the grid gathered, were 15-35% slower).
- Each of the 3060's layers sent its hidden state to the 4070 Ti and back for the CPU's experts: the mailboxes' ops
  were placed on card 0 whatever their layer's card. nsys: ~615 copies between the cards a token (through host memory:
  these cards have no peer link), ~1,265 stream synchronizations; the cards busy 34% and 24% of the time.
- The graph was built again for every token (3.6-4.2 ms) and its ~3,400 kernels launched one by one.
- At 128K the compute buffers took 4.4 GiB of each card at 4096-token chunks, mostly the sparse layers' masks
  ([128K x 4096] f16, 1 GiB each), leaving the expert pool 2.0 GiB (6% of the experts).

## The changes

1. The forced ops (the mailboxes' send and wait, the CPU's results) go on their layer's card: copies between the cards
   ~615 -> 11 a token.
2. Hy4's graph through the mailboxes is kept and reused: its build 3.6 -> 0.5 ms a token.
3. CUDA graphs on for Hy4 through the mailboxes.
4. The sparse layers' mask adds the causal mask in place: one 1 GiB tensor less a card at 4096-token chunks (the pool
   2.0 -> 4.0 GiB).

## Results

Both cards, 128K context (the coding benchmark's setting):

| Chunk | Writing, chat (tok/s) | Writing, agent session | Prompt 4K (tok/s) | Prompt 16K | Expert pool |
| ---: | --- | --- | --- | --- | --- |
| 1024 | 16.7 -> **23.5** | 15.4 -> **20.5** | 389 -> 396 | 382 -> 388 | 8.6 -> 9.1 GiB |
| 2048 | 15.9 -> **21.9** | 14.8 -> **19.6** | 449 -> 460 | 441 -> 448 | 6.4 GiB (main) |
| 4096 | 13.6 -> **19.4** | 13.1 -> **18.0** | 464 -> 476 | 468 -> 472 | 2.0 -> 4.0 GiB |

The RTX 4070 Ti alone, setup's config (32K, chunk 4096, a 1.3 GiB pool): writing 16.8 -> **18.6** (chat), 18.3 -> 17.6
(agent session; main's runs ranged 15.1-19.2, the new one's 17.1-18.0), prompts 589 / 635 -> 594 / 632. One card has no
copies between cards to save: the gain is the kept graph's. At 128K on the 4070 Ti alone (chunk 1024, a 0.6 GiB pool;
the build before change 4): 16.4 / 15.8 -> 17.9 / 17.4, prompts 387 / 400 both.

The DGX Spark (mo: every expert in memory, so only change 4 applies there), setup's config with its MTP draft
(AngelSlim's block), the same day: 32K 26.1 -> 29.7 (chat), 22.0 -> 22.6 (agent session), prompts 576 / 576 -> 585 /
578; 128K 29.3 -> 27.8, 22.8 -> 23.9, 578 / 573 -> 582 / 576 - the same within the drafting's spread (chat 22-34
over the runs). At 128K without drafting: 22.1 / 20.3, prompts 589 / 581.

Moving layers to the faster card did not help (generate mode, chunk 1024: auto (22) 21.6 tok/s, 24 21.1, 26 21.0).

## Checked

KL against llama.cpp 15fcfc735 (firefly, `--cpu-moe`, `llref.sh` of 2026-11-27-hy4), 199 steps:

- the code prompt, chunk 1024, both cards: 0.0021 / p99 0.0286 / 98.5% the same top token, for main and after each of
  changes 1-3 alike;
- the 9,070-token document (past the 2,048 positions where the sparse selection starts), chunk 4096, every expert on
  the GPU (`MOMOE_QWEN_HYBRID=0`), before and after change 4: 0.0065 / 0.0609 / 96.0% both.

Past the 2,048 positions the runs are not the same from one run to the next, in main too, so the long prompt was
compared by the outcomes each build can give, not one run each:

- firefly, the CPU's experts, a fixed pool (`--slots 1200`, chunk 4096): main gave 0.0065 / 0.0550 / 96.5% and
  0.0072 / 0.0792 / 95.0% on two identical runs; the branch 0.0065 / 0.0550 / 96.5%, every figure the same as main's
  first (which experts the CPU computes depends on what the background readers have brought in by then);
- mo (the DGX Spark: every expert in memory, no CPU experts), setup's 32K / chunk 4096, no drafting: main gave 0.0071,
  0.0082, and with CUDA graphs forced on 0.0071, 0.0068, 0.0062; the branch 0.0082 / median 0.0038 / p99 0.0875 / max
  0.1609 / 94.0%, every figure the same as one of main's runs (and the branch without change 4: 0.0064, 0.0070,
  0.0070). The code prompt (199 steps, never past 2,048) gave 0.0022 / 0.0331 / 99.0% for both, every time.

The Mac (change 4 is in momoe-metal's graph too): en, M1 Ultra 64 GB, setup's 32K / `--pool-gib 29` / `--nocache`,
momoe-metal built from main and from the branch, against the same llama.cpp references: the document 0.0070 / p99
0.0982 / 95.0% both (writing 11.5 tok/s, prompt 174.5 both); the code prompt 0.0035 / 0.1809 / 99.0% both (12.3 / 12.8).

Not measured: other models on two cards (change 1 applies to every model whose CPU experts go through the mailboxes),
MTP drafting with the CPU's experts, HIP.
