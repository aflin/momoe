# engine-q4: Qwen4-35B-A3B's engine

This is upstream Strata's engine source from version 0.2.27 (`engine/` at f73230dbd), copied as it is. It's used for one model: Qwen4-35B-A3B on a separate NVIDIA card. MoMoE's own engine (the top-level `src/`) still runs every other model.

Setup compiles it at Qwen4's model shape (`-DSTRATA_GEOMETRY=q4_lite`) into `engine/momoe-q4`, and only when Qwen4 is installed. It reads Unsloth's GGUF after a one-time conversion: a trunk view of the first file beside the model (24 GB), a small pack and an expert profile. The conversion uses upstream's tools in `tools/`, which use the gguf-py in `third_party/strata-gguf-py`.

Measured on an RTX 4070 Ti (UD-Q4_K_XL, 32K context, no drafting):

| | Chat tok/s | Agent tok/s | 4K prompt tok/s | 16K prompt tok/s |
|---|---|---|---|---|
| This engine | 93.5 | 101 | 3,884 | 4,306 |
| momoe-cuda | 52.6 | 57 | 1,710 | 1,983 |

Both pick the same top token as llama.cpp in 100% (this engine) and 99% (momoe-cuda) of code positions.

Macs stay on momoe-metal. Upstream's Metal build of this engine was tried on an M1 Ultra (macOS 15.6): it wrote faster (chat 82.0 / agent 77.3 tok/s against momoe-metal's 63.5 / 55.3), but it read prompts about 7x slower (176 / 175 tok/s at 4K / 16K against 1,231 / 1,053). Its fast prompt path needs a library that only macOS 26 has, so older macOS falls back to a slow path. It was not tried on macOS 26.

Left out of the copy: upstream's Metal, SYCL and Spark folders, its benches, and the engines for its .strata packs (`src/q4lite`, `src/ling32`) and for Inkling-2. Images are not supported: setup keeps momoe-cuda for `--vision yes`.

To update it, copy upstream's `engine/` folder again with the same parts left out, then rebuild and measure.
