# Numbers still to measure again

The README's speed rows that have not been measured the current way yet. The current way: the latest release installed
by its installer, setup's own config, the table's prompt through the server (`momoe start`, the model's chat template,
greedy, 300 tokens), the server's own decode rate, the second of two runs. A model whose pool holds only part of its
experts: a warm-up on another coding question first, then the table's prompt once (a repeat of the same prompt finds
that answer's experts already in the pool). How the M1 Ultra and Spark rows were done: `benchmark-notes.md`, the two
"again" sections at the end. Strike a line when its row is measured.

## Drafted (\*) rows, measured the old way (the engine alone)

- **M1 Ultra:** Ling-3.0-flash Sante IQ3_XXS 27.0\* (its file is not on the Mac or on firefly).
- **Spark:** GLM-5.3-Flash UD-IQ4_XS 11.7\* (the llama.cpp comparison's row).
- **M4 Air** (on hold, the user's call): Flash-Next IQ3_XXS 7.9\*, Flash-Next Coder IQ1_M 12.4\*, Swift 1.5 IQ2_XS
  11.4\*, Unsloth's Flash-Next 6.1\*, Qwen3.6 Unsloth 56.5\* and bartowski 60.2\*, Ornith-1.5-35B 49.3\*, KAT-Coder
  41.1\*; in the llama.cpp comparison Qwen3.6 60.8\* and Ornith 49.3\*.
- **PC** (firefly's RTX 4070 Ti, only while the Windows VM is off): Flash-Next IQ3_XXS 57.9\*, Qwen4 117.1\*,
  Flash-Next Coder IQ1_M 54.8\*, Swift 1.5 63.4\*, Unsloth's Flash-Next 18.4\*, Qwen3.6 Unsloth 158.7\* and bartowski
  157.5\*, Ornith-1.5-35B 128.8\*, KAT-Coder 126.2\*; in the llama.cpp comparison Flash-Next 65.5-76.7\* and Ornith
  131.6-153.5\* (ranges from repeated runs).

## Other

- The llama.cpp side of the comparison is from October-November 2026 (llama.cpp b11724 and near); the MoMoE side of
  the M1 Ultra and Spark drafted rows is from 0.1.2.
