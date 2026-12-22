# Model notes

The details behind the README's model list and speed table: which engine runs what, why, and the notes per model.
How the numbers were measured is in [benchmark-notes.md](benchmark-notes.md); the raw numbers are in
[bench/results](../bench/results).

## The engines

| Engine | Runs on | Models |
| --- | --- | --- |
| **Strata's engine** (`momoe`) | Linux + NVIDIA | Qwen3.8-Flash-Next and its variants, the Qwen3.6 family |
| **Strata's DeepSeek engine** (`strata-dsv41`) | Linux + NVIDIA | DeepSeek-V4.1-Flash on a PC ([docs/DEEPSEEK41.md](../docs/DEEPSEEK41.md)) |
| **Strata's Inkling engine** (`strata-inkling`) | Linux + NVIDIA, the DGX Spark, Apple Silicon Macs | Inkling-2-Mini ([docs/INKLING.md](../docs/INKLING.md)) |
| **Upstream Strata's engine** (`momoe-q4`) | Linux + NVIDIA | Qwen4-35B-A3B on a PC (below) |
| **`momoe-cuda`** (MoMoE's own) | Linux + NVIDIA, the DGX Spark, a Jetson | every family below (DeepSeek-V4.1-Flash on the Spark); on a PC: Nemotron 3.5 Bolt and Lightning, GLM-5.3-Flash, Ornith-1.5-122B, Ling-3.0-flash, MiMo-V2.6 and V2.5, MiniMax M3.1 Flash (two cards), GigaChat4, Hy4-flash, NemoChonk Nano, Qwen4-35B (with pictures), Flint, Gemma 4, LFM2.5 |
| **`momoe-metal`** (MoMoE's own) | Apple Silicon Macs | every family below |

- **Strata's engine** is Strata's, with MoMoE's additions (the Qwen3.6 family's path began as
  [#1402](https://github.com/Niko1221/Strata/pull/1402)): experts spread over VRAM, RAM and the SSD, an expert cache
  filled by predictions, and a multi-token draft layer. How it works: Strata's [paper](../docs/paper/Strata-Paper.pdf) and
  [DETAILS.md](../docs/DETAILS.md). The server and the installer grew from Strata's too. It is Strata 0.2.9's engine. Three of
  Strata's newer defaults are off here, after measuring them on MoMoE's machines: the routing that prefers experts
  already on the card (faster, but it hurt the answers; off in Strata too since 0.2.8), and the int8 prompt attention
  on RTX 40 cards and 0.2.9's GDN prompt kernels (they changed the answers and were no faster here). Measured in
  [docs/ROUTE_PRIOR.md](../docs/ROUTE_PRIOR.md).
- **MoMoE's engines** ([src/metal](../src/metal/README.md)) are written for MoMoE on
  [ggml](https://github.com/ggml-org/llama.cpp), llama.cpp's library. They read a model's GGUF as it is and keep the
  experts they can in a pool on the GPU. The rest are, per model and machine:
  - read from the SSD (on the Spark past the page cache, at 10-13 GB/s);
  - copied in from RAM;
  - or computed by the CPU while the GPU computes its own (for Ornith-122B, Flint, Ling-3.0-flash and MiMo, a trial
    while the model runs picks the faster way).

  Their graphs are kept and replayed (as CUDA graphs on NVIDIA), and two cards can share a model (the layer split or
  the [helper tier](../README.md#two-cards)).

**For Qwen3.8-Flash-Next on Windows, an AMD or Intel card, or with a desktop app, use Strata.** It has a maintainer,
ready-made engines and far more testing on far more hardware. Problems with Strata's engine that also happen in
Strata belong in [Strata's issues](https://github.com/Niko1221/Strata/issues).

### Qwen4-35B-A3B on a PC: upstream Strata's engine

On a PC with a separate NVIDIA card, Qwen4-35B-A3B runs upstream Strata 0.2.29's engine, kept unchanged in
[engine-q4/](../engine-q4/README.md) (how it is updated: [upstream.md](upstream.md)) and compiled at Qwen4's model
shape into `engine/momoe-q4` only when Qwen4 is installed. It drafts with the model's own draft layer (`--spec 3`).
Measured on the RTX 4070 Ti (32K, the server's benchmark, 2026-12-08), chat / agent tok/s: UD-Q4_K_XL 117.1 / 137.4
(94.7 / 103.3 without drafting; `momoe-cuda` 58.9 / 60.4), UD-IQ4_XS 143.4 / 169.7, UD-IQ3_XXS 158.5 / 178.8; prompts
3,920-4,446 / 4,531-5,086 tok/s (4K / 16K). Without drafting it picks the same top token as llama.cpp at 100% of a code
answer's positions and 96.9% of a long one's (UD-Q4_K_XL; 0.2.29 gives the same results as 0.2.27, where it was measured).

- It reads Unsloth's GGUF after a one-time conversion at install: a 12-24 GB "trunk view" of the first file beside the
  model (the same bytes, the merged tensors written apart, the draft layer and the n-gram table left out), a 0.8 GB
  pack, an expert profile, and the draft layer packed from the first file (about 0.6 GB). The engine reads the trunk
  view and the second file; the first file stays for `momoe-cuda`.
- Drafting: writing 24-45% faster, prompts 0-3% slower. Every drafted token is checked, so the text is the model's own,
  but a near-tie can come out differently than without drafting. `--draft off` leaves it out. Measured on one card only:
  a config on two cards does not draft.
- Images are not supported on it: `--vision yes` keeps `momoe-cuda`. The Spark and the Jetson keep `momoe-cuda`.
- Macs keep `momoe-metal`: upstream's Metal build of the same engine (0.2.27) on the M1 Ultra (macOS 15.6) wrote
  faster (chat 82.0 / agent 77.3 tok/s against 63.5 / 55.3) but read prompts about 7x slower (176 / 175 tok/s against
  1,231 / 1,053): its fast prompt path needs a library only macOS 26 has. On an M4 Air with macOS 27 that path did not
  compile (still so in 0.2.29), and with the slow path it wrote no faster than `momoe-metal` (25-27 tok/s, UD-IQ3_XXS).
- Why only for Qwen4: tracking upstream's whole engine (branch `strata-0.2.27-sync`, kept locally) was measured on
  Flash-Next and Swift and gained little beyond run-to-run noise, at the cost of a second copy of the engine for the
  Qwen3.6 family and of porting MoMoE's engine changes again at every sync.

## Other notes

- **The Qwen3.6-family files:** [docs/QWEN36.md](../docs/QWEN36.md) and [docs/QWEN35MOE_GGUFS.md](../docs/QWEN35MOE_GGUFS.md).
- **Flash-Next NVFP4:** Strata's own packs, for a PC with an NVIDIA card only; not tested in MoMoE.
- **Problems with Strata's engine** that also happen in Strata belong in [Strata's issues](https://github.com/Niko1221/Strata/issues).
- **The Jetson** (Orin Nano Super) has about 5.9 GiB free beside its desktop, runs in its 15 W mode, from an NVMe SSD.
- **Pictures:** the image encoder runs on the GPU on a Mac and a DGX Spark (1-3 s a picture) and on the CPU with a
  separate card (1-2 s; about 9 s for the Qwen3.6 family, which needs 1,024 tokens a picture to read text right).
  Checked on the RTX 4070 Ti (against llama.cpp's answers), the M1 Ultra and the Spark. On a Mac the encoder's memory
  comes out of the expert pool. Pictures work in a message and in a tool result (Claude Code's Read of an image).
  More: [pictures.md](pictures.md).
- **`restore_thinking` and Unsloth Studio:** Studio sends earlier answers back without their thinking, so without the
  setting the server reads the last answer and everything after it again at each new message; tool results included,
  that was 5 minutes on an M4 Air ([docs/DETAILS.md](../docs/DETAILS.md)).

## Notes per model

- **Engines:** on the PC, Strata's engine runs the Flash-Next and Qwen3.6 families, and `momoe-cuda` runs the rest
  (Ornith-35B on `momoe-cuda` would be 63.9). Elsewhere it's `momoe-cuda` on the Spark and the Jetson, and
  `momoe-metal` on the Macs. Inkling-2-Mini runs on Strata's Inkling engine everywhere (CUDA, or Metal on a Mac).
- **The PC's `momoe-cuda` rows** were measured again on 2026-12-03, after that engine's CPU experts got faster and long
  prompt batches started reading the next layer's experts ahead: writing +4% to +26% against the engine before, the
  same day; old and new numbers, the server benchmark's prompts and the stage-ahead rule in
  [bench/results/2026-12-03-momoe-cuda-speed](../bench/results/2026-12-03-momoe-cuda-speed). Lightning UD-Q4_K_XL is the
  exception: about 24 tok/s with both engines, against 38.7 on 2026-10-22, measured the same way; an earlier change
  slowed it, not found yet.
- **Checked:** every model's output against llama.cpp's, and the server's chat and tool calls (whole, streamed, after
  the result). For the newer ports (Ling-3.0-flash, MiMo, MiniMax, GigaChat4, Hy4-flash, Qwen4, NemoChonk) the check is the KL of the
  next-token probabilities on llama.cpp's own answer, in their [bench/results](../bench/results) folders.
- **Reading prompts on the PC** (Strata's engine, 4K / 16K tokens): Flash-Next IQ3_XXS 1,178 / 2,133 tok/s, the
  Coder 1,931 / 2,615, Swift 1,196 / 2,163, Unsloth's UD-IQ4_XS 213 / 265 (88 GB, more than the RAM: with ~52 GB
  free; 108 / 157, writing 14.2, with 36 GB free), the Qwen3.6 family 3,081-3,767 / 3,974-4,521.
- **Ling-3.0-flash** (and its Sante fine-tune, the same engine): on the PC the CPU computes the experts the card
  does not hold, and prompts read at 1,870 / 2,140 tok/s (4K / 16K tokens). Its 54-56 GB file has to be in the RAM's
  file cache: the first answer after another large model ran is slow (9-12 tok/s) until it is again. On the M1 Ultra
  setup drafts with its MTP layer (without drafting 16.7 tok/s); the plain model there is not measured yet.
- **Ling-3.2-air** (inclusionAI, November 2026; Ling-3.0-flash's architecture, 5.5B active, stronger at agent work by its
  card): the same engine. On the PC the server's benchmark gave chat 35.1-38.1 tok/s (thinking off), 16K prompts
  1,508, agent sessions 33.6-42.3 (three short sessions: they vary with this model); drafting with its MTP layer was
  slower there (32-33 -> 27-28 tok/s with two drafts, measured before 2026-12-03).
  Its GGUFs come from the vision checkpoint; pictures are not read yet. IQ4_XS and Q4_K_M are in setup's size menu, not
  measured yet ([bench/results/2026-11-28-ling32air](../bench/results/2026-11-28-ling32air)).
- **GigaChat4-37B-A4B** (Giga, November 2026; Gated DeltaNet + sparse MLA, 4B active; non-commercial use by
  individuals only): against llama.cpp's PR built on each machine, KL 0.0008-0.0060 on four prompts up to 9,901 tokens.
  Prompts read at 2,187 / 2,426 tok/s on the PC (4K / 16K; llama.cpp's PR at its best placement 497-515), 2,032 / 1,761
  on the Spark, 797 / 641 on the M1 Ultra; llama.cpp's PR wrote 43-45 / 56-58 / 34-35 tok/s there
  ([bench/results/2026-11-27-gigachat4](../bench/results/2026-11-27-gigachat4)). Its MTP block drafts (`setup --draft
  on`: `--mtp 1`) but setup leaves it out: on the Spark it took chat with thinking from 68.0 to 79.4 tok/s and the
  agent session from 63.9 down to 57.9 ([bench/results/2026-11-28-gigachat4-mtp](../bench/results/2026-11-28-gigachat4-mtp)).
  Q6_K and Q8_0 are in setup's size menu (measured on the Spark: 51.6 / 48.0 tok/s, Q4_K_M's KL against Q8_0
  0.028-0.116); setup suggests Q4_K_M.
- **NemoChonk Nano 95B-A7B** (Mistral 5's preview, December 2026; Unsloth's GGUFs): three residual streams, 32
  delta-product blocks (three steps a token) and 8 attention blocks with one key/value head that keep the 2,048 best
  positions past that, 512 experts of which 10 are used, in Mistral's own 4-bit MXFP4. It always thinks (low, high or
  max; no off). Checked against llama.cpp (e251ff1fd) on the three machines: KL 0.0002-0.0072, the same top token on
  98-100% of the steps; on long prompts this model moves about as much when only MoMoE's own prompt chunks change. Prompts
  read at 1,118 / 1,126 tok/s on the PC (UD-IQ2_XXS; UD-IQ3_XXS 751 / 762), 1,324 / 1,290 on the Spark (UD-Q4_K_XL), 462 /
  447 on the M1 Ultra (UD-IQ2_XXS). On the PC the CPU computes the experts the card does not hold; llama.cpp's own expert
  cache (`--cpu-moe --moe-cache-fit`) writes faster there with UD-IQ2_XXS (57.2 against 45.1-47.1 tok/s) and level with
  UD-IQ3_XXS. On the Spark both write about 32 tok/s on a 400-token answer: llama.cpp's newer matrix-vector kernels
  are ahead of the ggml MoMoE carries. Its draft layer (a separate file) and pictures are not used yet
  ([bench/results/2026-12-22-nemochonk](../bench/results/2026-12-22-nemochonk)).
- **Hy4-flash** (Tencent, 220B; Project Maya's Maya-XS: a 45 GB model file and the 63 GB FP8 Engram table, read from
  the SSD as needed): checked against llama.cpp (15fcfc735: later llama.cpp refuses these files) on the PC and the
  Spark, KL 0.0027-0.0082. Prompts read at 594 / 632 tok/s on the PC (llama.cpp at its best 189, writing 18.0), 578 /
  579 on the Spark (llama.cpp 521, writing 17-20), 243 / 227 on the M1 Ultra, 46 / 42 on the M4 Air. On the PC's two
  cards at 128K it writes 24.1 tok/s in chat and 21.0 in an agent session (1024-token chunks; prompts 474 / 464,
  2026-12-03), 19.4 / 18.0 with 4096-token chunks (prompts 476 / 472, before 2026-12-03)
  ([bench/results/2026-12-01-hy4-speed](../bench/results/2026-12-01-hy4-speed)). On a 64 GB Mac
  setup keeps a 29-30 GiB pool ([bench/results/2026-11-27-hy4](../bench/results/2026-11-27-hy4)). Drafting: Tencent's
  file has no MTP layer; AngelSlim's Q4_K_M_MTP_Q8_0 carries one, read from that file as it is (`setup --draft on`
  where the GPU shares the memory: a 101.5 GB download). On the Spark it took chat from 20.6 to 27.0-28.2 tok/s and the
  agent session from 18.5-18.7 to 20.0-22.4 ([bench/results/2026-11-28-hy4-mtp](../bench/results/2026-11-28-hy4-mtp));
  measured again 2026-12-01: 29.7 / 22.6 at setup's 32K, 27.8 / 23.9 at 128K (22.1 / 20.3 without drafting).
  Where a GPU shares 96 GB or more setup suggests Maya-M (3-bit: 14-15 tok/s on the Spark, 22.7 drafting; Maya-XS's KL
  against it 0.10-0.12).
- **Qwen4-35B-A3B** (on a PC now on upstream Strata's engine, above; the PC numbers in this note are `momoe-cuda`'s) (Qwen, December 2026; Flash-Next's architecture at 35B with 3B active, plus a 20B n-gram table
  in its own file): KL against llama.cpp 0.0065-0.0095 on the PC, the Spark and the M1 Ultra. Prompts read at 1,715 /
  2,010 tok/s on the PC (4K / 16K; the CPU computes the experts the 12 GB card lacks), 2,082 / 1,998 on the Spark,
  1,231 / 1,053 on the M1 Ultra; agent sessions wrote 60.4 / 51.9 / 55.3 tok/s. Its MTP file drafts but gained 4% on
  the Spark, so setup leaves it out. UD-IQ4_XS and UD-IQ3_XXS are in setup's size menu, not measured yet
  ([bench/results/2026-12-04-qwen4](../bench/results/2026-12-04-qwen4)).
- **MiMo-V2.6-Flash-MOPD** (Xiaomi, September 2026; V2.5's architecture trained further) and **MiMo-V2.5**
  (310B-A15B, a 97 GB file each): on the PC, with 63 GB of RAM, most of the experts are read from the SSD as tokens
  need them: 5.4-5.9 tok/s writing and 33-35 tok/s reading real text (2048-token chunks read ~66, but leave a 12 GB card
  too little VRAM: setup keeps 1024). They want ~110 GB of memory to hold the file. Both checked against llama.cpp on
  the PC, V2.5 on the Spark and the M1 Ultra too, V2.6 on the M1 Ultra (7.0 tok/s writing there, the Spark TBD):
  [bench/results/2026-11-03-mimo25](../bench/results/2026-11-03-mimo25),
  [bench/results/2026-11-03-mimo26](../bench/results/2026-11-03-mimo26).
- **GLM-5.3-Flash UD-IQ2_XXS** (a 102 GB file) on the PC: its layers split across the two cards, the CPU computing the
  experts they lack: 4.7 tok/s writing in the server (4.5-5.8 on its own; llama.cpp 4.0-5.4), prompts 82-122 tok/s.
  Setup picks it on separate cards and on Macs under 100 GB (on the M1 Ultra 25-30% faster than UD-IQ3_XXS in the
  same memory, server 5.3 tok/s); the Spark keeps UD-IQ3_XXS. Its MTP drafting pays on neither (only where memory holds nearly
  every expert, as on the Spark): [bench/results/2026-11-04-glm53-pc](../bench/results/2026-11-04-glm53-pc).
- **MiniMax M3.1 Flash** (428B-A23B, a 135 GB file, sparse attention): its 9.2 GB of other weights do not fit one
  12 GB card, so on the PC setup splits the layers across two (the 4070 Ti and a 3060, a 16K context) and the CPU
  computes the experts the cards lack: 2.8 tok/s writing, as llama.cpp's 2.8-3.1 with every expert on the CPU. The
  M1 Ultra writes 2.7. Its DSpark drafter would not pay on either (measured: a check of several tokens costs nearly as
  much as that many single ones). Its license asks a product built on it to say "Built with MiniMax M3.1-Flash".
  Checked against llama.cpp on both, the Spark TBD: [bench/results/2026-11-03-minimax31](../bench/results/2026-11-03-minimax31).
- **DeepSeek-V4.1-Flash** (249 GB of files with its n-gram table): on a PC upstream Strata's DeepSeek engine, on the
  Spark and a Mac MoMoE's; checked against each other, the measurements and the memory it needs:
  [docs/DEEPSEEK41.md](../docs/DEEPSEEK41.md).
- **Inkling-2-Mini** (Thinking Machines, 26B-A3.4B, 9-23 GB files): upstream Strata's Inkling engine (CUDA on a PC and the
  Spark, Metal on a Mac), with two fixes of MoMoE's (long prompts on a 12 GB card, picture follow-ups). Its engine bench,
  UD-IQ4_XS, prompt reading at 512 / 16K tokens and writing at 512 / 16K: the PC 590 / 555 and 47.0 / 20.7 tok/s (the
  4070 Ti alone), 984 / 859 and 50.9 / 47.0 with the 3060 as a helper card; the Spark 1,118 / 1,412 and 51.0 / 37.0; the
  M1 Ultra 631 / 431 and 39.4 / 35.4; the M4 Air 82 / 76 and 14.4 / 12.2. UD-Q8_K_XL, the closest to the original, writes
  44.0 on the Spark and 38.0 on the M1 Ultra; on the 12 GB card UD-Q2_K_XL writes 79.5 but is the least exact (KL 0.094
  against the 8-bit file, UD-IQ4_XS 0.0066). A 4,359-token prompt reads in 9.4 s on the PC, 3.3 on the Spark, 8.0 on the
  M1 Ultra, 46 on the M4 Air, and the next turn only its new tokens. Pictures (opt-in) are read on the GPU on a Mac and
  from 24 GB elsewhere (3.8 s for a 640x400 picture's answer on the Spark and the M1 Ultra), on the CPU on a smaller card
  (8.9 s on the PC), and not again
  for a follow-up: [docs/INKLING.md](../docs/INKLING.md), raw numbers in
  [bench/results/2026-11-27-inkling](../bench/results/2026-11-27-inkling).
- **Details:** how each column was measured, drafting per model, and the engines' speed-ups:
  [design/benchmark-notes.md](benchmark-notes.md). The raw numbers are in [bench/results](../bench/results).

## What makes the engines fast

Each with the number it was measured at; details and switches in [design/benchmark-notes.md](benchmark-notes.md#what-the-engines-do-for-speed).

- **The CPU computes missing experts while the GPU computes its own** (`momoe-cuda`), instead of copying them over
  PCIe. Ornith-122B on the PC: 19.2 tok/s, against 11.4 with the copies.
- **Kept graphs**, built once per shape and replayed, as CUDA graphs on NVIDIA. LFM2.5-8B: 120 -> 185 tok/s on the
  M1 Ultra, 255 -> 305.5 on the PC.
- **A wait-for-event thread on Macs**, so macOS doesn't park the engine on efficiency cores at a low GPU clock.
  LFM2.5-8B through the server: 64-69 -> 120-128 tok/s.
- **Fewer copies:** the delta net's state is written in place and the router's choice is used as it is. Qwen3.6 on
  Metal: 76.5 -> 92.2 tok/s (llama.cpp 90.3).
- **Drafting's embedding rows looked up on the CPU**, not the whole table copied to the GPU per draft. Qwen3.6 on the
  Spark: 59.5 -> 125.2 tok/s.
