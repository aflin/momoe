# NemoChonk Nano 95B-A7B (Mistral 5 preview) on MoMoE's ggml engines

Unsloth's GGUFs (unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF, revision 230bd636). Setup's config on each machine,
the server benchmark (`tools/strata_bench.py`), one folder per machine:

| Folder | Machine | File | Chat | Agent | 4K / 16K prompt |
| --- | --- | --- | ---: | ---: | ---: |
| pc-ud-iq2_xxs | RTX 4070 Ti 12 GB, Ryzen 9 5950X, in a 62 GiB memory cap (the report's 125.7 GiB is the machine's) | UD-IQ2_XXS | 50.0 | 49.4 | 1,118 / 1,126 |
| (not saved) | the same, UD-IQ3_XXS | UD-IQ3_XXS | 33.2 | 34.8 | 751 / 762 |
| spark-ud-q4_k_xl | DGX Spark (GB10, 128 GB shared) | UD-Q4_K_XL | 36.3 | 35.4 | 1,324 / 1,290 |
| m1ultra-ud-iq2_xxs | Mac Studio M1 Ultra, 64 GB | UD-IQ2_XXS | 51.9 | 47.9 | 462 / 447 |

Every expert was in memory on the Spark and the M1 Ultra; on the PC the card held about a fifth of them and the CPU
computed the rest.

## Checked against llama.cpp

llama.cpp e251ff1fd built on each machine, its greedy answer and top-20 log-probabilities as the reference (the engine
fed llama.cpp's tokens, `MOMOE_KL_REF`):

| Machine, file | Code prompt (40 tokens) | 7,292-token prompt (sparse attention) |
| --- | --- | --- |
| Spark, UD-Q4_K_XL | KL 0.0019, top token 100% | KL 0.0072, 98.4% |
| M1 Ultra, UD-IQ2_XXS | KL 0.0002, 100% | KL 0.0007, 100% |
| PC, UD-IQ2_XXS (against the M1 Ultra's reference) | KL 0.0008, 100% | KL 0.0023, 100% |

On long prompts this model moves as much when only MoMoE's prompt chunks change (on the Spark: 1024 against
256-token chunks, KL 0.017 on a 1,493-token prompt), so the larger numbers there are within its own noise. The server
was checked for its thinking, tool calls (one and several in a row, the result sent back) and effort levels; its
tokenizer gives llama.cpp's tokens on all four test prompts (up to 7,292 tokens).

## Against llama.cpp

The same 40-token code prompt, a 400-token greedy answer; settings in design/benchmark-notes.md:

| Machine, file | MoMoE | llama.cpp |
| --- | ---: | ---: |
| PC, UD-IQ2_XXS | 45.1-47.1 | 57.2 (its expert cache) |
| PC, UD-IQ3_XXS | 31.7-32.1 | 33.1 (its expert cache) |
| Spark, UD-Q4_K_XL | 31.9-32.2 | 32.6 |
| M1 Ultra, UD-IQ2_XXS | 51.4 | 48.3-48.4 |

Not tested: the M4 Air, the Jetson, AMD; the draft layer (a separate file) and pictures; the coding benchmark.
