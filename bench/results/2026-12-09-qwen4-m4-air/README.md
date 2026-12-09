# Qwen4-35B-A3B UD-IQ3_XXS on the MacBook Air M4 (2026-12-09)

MacBook Air M4, 32 GB, macOS 27. Setup's install for this Mac (main e155a4c5): `momoe-metal`, 32K context, every expert
held in memory, no drafting. The server's benchmark (`tools/strata_bench.py`), full output in [bench/](bench/).

| Test | Result |
| --- | --- |
| Short chat, writing | 25.5 tok/s (25.3-25.8) |
| 4K prompt, reading | 244 tok/s |
| 16K prompt, reading | 132 tok/s |
| Agent session, writing at the last turn (15K tokens) | 13.9 tok/s |

Reading prompts is this Mac's weak side: each agent turn that adds about 3,000 tokens waits 13-37 s before the first
word.
