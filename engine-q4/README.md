# engine-q4: Qwen4-35B-A3B's engine

This is upstream Strata's engine source from version 0.2.44 (`engine/` at the v0.2.44 tag), copied as it is (one change: the GPU code compressed for size, `cmake/backends/cuda.cmake`). It's used for one model: Qwen4-35B-A3B on a separate NVIDIA card. MoMoE's own engine (the top-level `src/`) still runs every other model.

Setup compiles it at Qwen4's model shape (`-DSTRATA_GEOMETRY=q4_lite`) into `engine/momoe-q4`, and only when Qwen4 is installed. It reads Unsloth's GGUF after a one-time conversion: a trunk view of the first file beside the model (12-24 GB, by size), a small pack, an expert profile, and the model's own draft layer packed for drafting (about 0.6 GB). The conversion uses upstream's tools in `tools/`, which use the gguf-py in `third_party/strata-gguf-py`; `data/draft_vocab.bin` is the draft layer's token subset.

Measured on an RTX 4070 Ti (32K context, the server's benchmark; 0.2.29 on 2026-12-08), tok/s:

| Size | Chat | Agent | 4K prompt | 16K prompt |
|---|---|---|---|---|
| UD-Q4_K_XL, drafting (0.2.44, 2026-12-27) | 119.9 | 141.1 | 4,516 | 5,377 |
| UD-Q4_K_XL, drafting (0.2.33, the same day) | 117.4 | 143.3 | 3,977 | 4,626 |
| UD-Q4_K_XL, no drafting (0.2.44, 2026-12-27) | 96.5 | 101.9 | 4,622 | 5,543 |
| UD-Q4_K_XL, no drafting (0.2.33, the same day) | 95.1 | 104.3 | 4,038 | 4,713 |
| UD-Q4_K_XL, drafting (0.2.33, 2026-12-16) | 114.9 | 143.0 | 3,872 | 4,530 |
| UD-Q4_K_XL, drafting | 117.1 | 137.4 | 3,920 | 4,531 |
| UD-Q4_K_XL, no drafting | 94.7 | 103.3 | 4,055 | 4,689 |
| UD-IQ4_XS, drafting | 143.4 | 169.7 | 4,242 | 4,901 |
| UD-IQ3_XXS, drafting | 158.5 | 178.8 | 4,446 | 5,086 |
| UD-Q4_K_XL on momoe-cuda | 52.6 | 57 | 1,710 | 1,983 |

Unsloth's files of 2026-12-28 (Dynamic v3.5, a retrained MTP layer), measured against the files of 2026-12-04 on the
RTX 4070 Ti on 2026-12-30, the same build, the server's benchmark with drafting, runs alternated (tok/s), and on the
quality text set against Unsloth's Q8_0 (the same top token at 4,995 positions, KL):

| Size | Chat | Agent | 4K prompt | 16K prompt | Same top token | KL |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL, 2026-12-28 files (3 runs) | 111.9 / 108.9 / 119.0 | 144.1 / 138.5 / 139.5 | 4,415 / 4,537 / 4,404 | 5,326 / 5,275 / 4,959 | 91.57% | 0.0760 |
| UD-Q4_K_XL, 2026-12-04 files (3 runs) | 122.7 / 111.2 / 112.5 | 145.3 / 141.6 / 131.8 | 4,523 / 4,035 / 4,469 | 5,397 / 5,175 / 5,292 | 91.79% | 0.0718 |
| UD-IQ4_XS, 2026-12-28 files (2 runs) | 108.0 / 143.1 | 150.7 / 167.1 | 4,916 / 4,782 | 5,680 / 5,647 | 90.13% | 0.0837 |
| UD-IQ4_XS, 2026-12-04 files (2 runs) | 147.9 / 142.0 | 155.5 / 159.8 | 4,804 / 4,828 | 5,575 / 5,652 | 90.13% | 0.0837 |
| UD-IQ3_XXS, 2026-12-28 files (2 runs) | 175.6 / 169.9 | 191.8 / 183.4 | 4,890 / 4,879 | 5,757 / 5,650 | 88.91% | 0.0970 |
| UD-IQ3_XXS, 2026-12-04 files (2 runs) | 158.1 / 168.1 | 175.7 / 170.4 | 5,247 / 5,276 | 6,129 / 6,233 | 88.19% | 0.1083 |

UD-IQ4_XS's new file has the old one's weights (only its 30 MTP tensors differ), so its quality is the same to the last
digit and its speed differences are run to run. UD-Q4_K_XL's new file is level within the runs' spread; UD-IQ3_XXS's
is closer to the Q8_0 and writes faster, and reads prompts 7-9% slower (its embedding and output now Q8_0). On this
card the retrained MTP layer is accepted as often as the old one (66-73% of drafts). Setup downloads the new files; one
of the earlier files already on a disk is used as it is.

0.2.44 does not give 0.2.33's exact results: on the quality text set, with the experts on the CPU (the tool's fixed
setup), the same top token at 93.2% of 4,995 positions, KL 0.047, perplexity 6.320 against 6.298; with the experts on
the GPU 94.1%, KL 0.052, 6.350 against 6.357. That is the size of the difference between one build's own CPU and GPU
expert paths (KL 0.043 in 0.2.33, 0.048 in 0.2.44), so it reads as other arithmetic, not lost quality (no Q8 reference
was on the machine to say which is closer). Several requests at once (`"parallel": 4`, the engine's `--batch 4`; 4
clients, no drafting): 105.2 tok/s in all against 82.9 one at a time (0.2.33: 95.2 against 84.9); with the slots set a
request alone wrote 92.9 tok/s and read a 4K prompt at 2,676 tok/s.

Without drafting, 0.2.33 gives the same results as 0.2.29 (the same top token at all 4,995 positions of the quality text set, KL 0), as 0.2.29 did against 0.2.27; with drafting the two were level on the same day (0.2.29: 113.6 / 143.7 / 3,899 / 4,491). The 0.2.27 copy picked the same top token as llama.cpp in 100% of a code answer's positions and 96.9% of a long one's. Drafting checks every drafted token, so the text is the model's own; as with drafting elsewhere, a near-tie can come out differently than without it.

Macs stay on momoe-metal. Upstream's Metal build of this engine was tried on an M1 Ultra (macOS 15.6, version 0.2.27): it wrote faster (chat 82.0 / agent 77.3 tok/s against momoe-metal's 63.5 / 55.3), but it read prompts about 7x slower (176 / 175 tok/s at 4K / 16K against 1,231 / 1,053). Its fast prompt path needs a library that only macOS 26 has. On an M4 Air with macOS 27 that path did not compile, and with the slow path it wrote no faster than momoe-metal.

Left out of the copy: upstream's Metal, SYCL and Spark folders, its benches, and the engines for Ling-3.2 (`src/ling32`) and Inkling-2. `src/q4lite` (upstream's engine for its own .strata packs) is in it since 0.2.33: the shared CPU code compiles some of its files. Images are not supported: setup keeps momoe-cuda for `--vision yes`.

To update it (design/upstream.md has the policy): copy upstream's `engine/` folder again at a release tag with the same parts left out, the tools with `tools/` (qwen4_split_gguf, iq_pack, make_profile, qwen4_mtp_rt and what they import) and `data/draft_vocab.bin`, then rebuild and measure: speed, and the results against the copy before it.
