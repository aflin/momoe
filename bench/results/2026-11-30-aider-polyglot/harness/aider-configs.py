"""On mo: the Aider runs' configs (config/aider-*.json), copies of the installed ones with the model card's sampling
written out (Aider sends no temperature) and 128K of context (thinking budget about 94K; 256K: see the archive).  Also Aider's
model settings file (use_temperature: false) and its request timeout (600 s -> none in practice: checked by hand every 15 minutes)."""
import json
import re

M = "/usr/local/src/momoe"
T = M + "/bench-tools"
# (installed config, the model card's sampling, the context argument)
RUNS = {
    "ornith15-iq4_xs": ({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}, "--ctx"),
    "strata-inkling-2-mini-ud-iq4_xs": ({"temperature": 1.0}, "--max-context"),
    "unsloth-ud-iq4_xs": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "--ctx"),
    "swift-iq3_xxs": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "--ctx"),    # Swift 1.5: Flash-Next's set
}
# Inkling's server path gives it a budget by reasoning level (2,048 at "low", the default): 0 = none from the level, so
# the same ~194K thinking room as the others (asked 2026-11-29)
EXTRA = {"strata-inkling-2-mini-ud-iq4_xs": {"reasoning_budget_tokens": 0}}
names = []
for c, (samp, ctx_flag) in RUNS.items():
    cfg = json.load(open(f"{M}/config/{c}.json"))
    a = cfg["args"]
    a[a.index(ctx_flag) + 1] = "131072"
    cfg["sampling"] = samp
    cfg["log"] = f"{T}/runs/engine-{c}.log"
    cfg.update(EXTRA.get(c, {}))
    json.dump(cfg, open(f"{M}/config/aider-{c}.json", "w"), indent=1)
    names.append(cfg["model_name"])
    print(c, cfg["model_name"], samp, a)
with open(f"{T}/model-settings.yml", "w") as f:
    for n in names:
        f.write(f"- name: openai/{n}\n  use_temperature: false\n  edit_format: diff\n")
p = f"{T}/aider/aider/models.py"
s = open(p).read()
s2 = re.sub(r"^request_timeout = \d+", "request_timeout = 10000000", s, count=1, flags=re.M)
open(p, "w").write(s2)
print(open(f"{T}/model-settings.yml").read(), re.search(r"^request_timeout = \d+", s2, re.M).group(0))
