# 2026-11-28: Inkling-2-Mini's DFlash 2 drafter on the PC (one and two cards), the Spark and the M1 Ultra

strata-inkling 0.1.70 with MoMoE's changes, Unsloth's UD-IQ4_XS (8078d149), incoai's DFlash 2 drafter
(incoai/Inkling-2-Mini-DFlash2 at 4f9088ea, model.safetensors as dflash2.safetensors beside the model) switched on with
`"drafting": "dspark"` in the run config. The server's benchmark (`tools/strata_bench.py`, 3 runs each), 32K context;
writing tok/s, prompts tok/s.

| Machine | Thinking | Chat: off / on | Agent session: off / on | 16K prompt: off / on |
| --- | --- | ---: | ---: | ---: |
| firefly, RTX 4070 Ti + RTX 3060 (`ep2`: all 3,072 experts on the cards; K/V in host RAM) | off | 50.6 / 71.4 | 24.0 / 23.4 | 829 / 757 |
| same | on | 51.4 / 94.6 | 24.1 / 23.1 | 833 / 735 |
| firefly, the RTX 4070 Ti alone (1,399 experts on the card) | on | 46.9 / 46.0 | 24.7 / 23.9 | 454 / 416 |
| mo, the Spark (every expert in memory) | off | 52.6 / 62.6 | 47.7 / 46.6 | 1,383 / 1,380 |
| same | on | 53.1 / 78.8 | 47.7 / 46.3 | 1,378 / 1,366 |
| en, the M1 Ultra | off / on | 42.5-42.9 both ways | 38.7-39.2 both ways | 450 both ways |

- The drafter pays where every expert is on a GPU (two cards: chat +41% / +84%, the Spark +19% / +48%) and not on one
  12 GB card, whose window's extra experts are the CPU's: a drafted window costs about as much as its tokens one by one.
- An agent session does not gain anywhere (-2 to -4%): fewer drafts kept on tool calls and code, and each window's
  attention dearer at its 3-15K-token contexts. Prompts read 1-12% slower with it (the drafter reads them too).
- On Macs it does not run: the Metal engine takes the drafter only with upstream's SQ-20 `.strata` pack, not a GGUF
  ("DFlash 2 is validated only on the 16 KiB-aligned SQ-20 pack ... decoding without a drafter").
