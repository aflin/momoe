# Qwen4-35B-A3B on MoMoE (2026-12-04)

Qwen4-35B-A3B (`qwen4exp`: Gated DeltaNet + attention, hyper-connections, a 20B per-layer n-gram table, 256 experts
with 8 routed and 1 shared, 3B active), Unsloth's UD-Q4_K_XL at revision 85a51187 (the model file 24.7 GB and the
table 11.5 GB; SHA-256 as setup pins them). `momoe-cuda` on the PC and the Spark, `momoe-metal` on the M1 Ultra, from
branch `qwen4-35b` (13f81e4e2). Setup's config: 32K context, the card's thinking sampling (temperature 1.0, top_p 0.95,
top_k 20), no drafting.

## Checked against llama.cpp

llama.cpp a4e5552db (it has 74e7f4465, Qwen4's support) on the Spark, greedy: `ref-code.*` (a 46-token coding
question) and `ref-long.*` (1,554 tokens). KL of the next-token probabilities over llama.cpp's own 256-token answer
(`MOMOE_KL_REF`):

| Machine | Code: KL mean / p99, same top token | Long: KL mean / p99, same top token |
| --- | --- | --- |
| PC (RTX 4070 Ti, the CPU computing the experts the card lacks) | 0.0065 | 0.0074 |
| DGX Spark | 0.0086, 99.0% | 0.0095, 96.3% |
| M1 Ultra | 0.0077 / 0.143, 99.6% | 0.0087 / 0.139, 97.7% |

The tokenizer (`qwen4`: Qwen3.5's pattern with merges ignored) gave llama.cpp's tokens on seven texts. The server:
chat, the template's efforts (xhigh / high / low / off; the API's other names mapped to them), a tool call, streaming.

## Speed

`tools/strata_bench.py` (the server's benchmark), each machine's folder here:

| | PC: RTX 4070 Ti 12 GB + Ryzen 9 5950X, 63 GB | DGX Spark | M1 Ultra 64 GB |
| --- | ---: | ---: | ---: |
| Short chat, writing tok/s | 58.9 | 57.0 | 63.5 |
| Agent session (to ~15K tokens), writing tok/s | 60.4 | 51.9 | 55.3 |
| 4K prompt, tok/s | 1,715 | 2,082 | 1,231 |
| 16K prompt, tok/s | 2,010 | 1,998 | 1,053 |
| First token, short chat | 0.50 s | 0.13 s | 0.18 s |

- PC (`server`): the card alone (the RTX 3060 beside it not used), `--ctx 32768 --chunk 1024`; the experts that do not
  fit beside the rest are computed by the CPU (the first token of a short chat takes longer for it).
- M1 Ultra (`server-m1ultra`): `--pool-gib 30`; the pool took 19.9 GiB, every expert.
- Its MTP file (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, `--mtp-gguf FILE --mtp 1`) drafts, 94% of the drafts kept on the
  Spark, but writing went from 55.4 to 57.9 tok/s there and the greedy answer parts from the undrafted one after 53-160
  tokens (near-ties): setup does not install it.

Upstream Strata's native engine for this shape (`STRATA_GEOMETRY=q4_lite` with its open PR #7807, not merged) wrote
52.0 tok/s on the same card with its exact settings (62.4 with its sm_89 defaults), its first 52 greedy tokens the
same as llama.cpp's, as `momoe-cuda`'s (a command-line run, 300 tokens: `momoe-cuda` 46.0 there).
