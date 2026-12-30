# Numbers still to measure again

The README's speed rows that have not been measured the current way yet. The current way: the latest release installed
by its installer, setup's own config, the table's prompt through the server (`momoe start`, the model's chat template,
greedy, 300 tokens), the server's own decode rate, the second of two runs. A model whose pool holds only part of its
experts: a warm-up on another coding question first, then the table's prompt once (a repeat of the same prompt finds
that answer's experts already in the pool). How the M1 Ultra and Spark rows were done: `benchmark-notes.md`, the two
"again" sections at the end. Strike a line when its row is measured.

## Drafted (\*) rows, measured the old way

- **M4 Air** (on hold, the user's call): Flash-Next IQ3_XXS 7.9\*, Flash-Next Coder IQ1_M 12.4\*, Swift 1.5 IQ2_XS
  11.4\*, Unsloth's Flash-Next 6.1\*, Qwen3.6 Unsloth 56.5\* and bartowski 60.2\*, Ornith-1.5-35B 49.3\*, KAT-Coder
  41.1\*; in the llama.cpp comparison Qwen3.6 60.8\* and Ornith 49.3\*.

- **Spark**: Qwen4-35B-A3B UD-Q4_K_XL 73.2\* (measured with --mtp 1 and the 2026-12-04 files; setup now uses the
  2026-12-28 files and --mtp 3, three tasks on 2026-12-30: new code 97.9, prose 59.1 against 77.8 and 66.4).

Done: the M1 Ultra (2026-12-23, Ling Sante 2026-12-24), the Spark and the PC (2026-12-24), in `benchmark-notes.md`.

## Other

- The llama.cpp side of the comparison is from October-November 2026 (llama.cpp b11724 and near); MoMoE's drafted
  rows there are from 0.1.2.
