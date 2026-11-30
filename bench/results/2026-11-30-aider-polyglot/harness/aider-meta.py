"""Aider's model metadata for our models (model-metadata.json beside the harness) and the benchmark patched to load it:
with a known 131,072-token context Aider summarizes the chat history only past 8,192 tokens (1/16 of the context, its
cap), as for the models it knows; unknown, it summarized past 1,024.  Run on each machine: aider-meta.py T [model...]"""
import json
import sys

T = sys.argv[1]
names = sys.argv[2:]
meta = {f"openai/{n}": {"max_input_tokens": 131072, "max_output_tokens": 131072, "max_tokens": 131072,
                         "input_cost_per_token": 0.0, "output_cost_per_token": 0.0, "litellm_provider": "openai",
                         "mode": "chat"} for n in names}
json.dump(meta, open(f"{T}/model-metadata.json", "w"), indent=1)
p = f"{T}/aider/benchmark/benchmark.py"
s = open(p).read()
old = "    model_metadata_files_loaded = models.register_litellm_models([resource_metadata])\n"
new = ("    model_metadata_files_loaded = models.register_litellm_models([resource_metadata, "
       f"\"{T}/model-metadata.json\"])   # ours: the models' context, see aider-meta.py\n")
if new not in s:
    assert s.count(old) == 1
    s = s.replace(old, new)
    open(p, "w").write(s)
sys.path.insert(0, f"{T}/aider")
from aider import models  # noqa: E402
models.register_litellm_models([f"{T}/model-metadata.json"])
for n in names:
    m = models.Model(f"openai/{n}")
    print(n, "max_input_tokens", m.info.get("max_input_tokens"), "-> summarizes past", m.max_chat_history_tokens)
