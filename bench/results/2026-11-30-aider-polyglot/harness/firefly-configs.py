"""firefly: the Aider runs' configs for Flash-Next and Swift 1.5, both ISTA-style GSQ-RCO IQ3_XXS, from fn-iq3-helper.json
(the RTX 4070 Ti + the RTX 3060 as the helper tier): 128K of context, 16-bit KV (as the mo runs), the experimental speed
projection off (it removes a refusal direction: a changed model), the model files where they are now; Swift: its own
pack, files and tokenizer, the same expert profile and MTP drafter (setup gives it no others).  Card sampling."""
import json

M = "/usr3/local/src/momoe"
T = M + "/bench-tools"
base = json.load(open(f"{M}/config/fn-iq3-helper.json"))


def cleaned(args, model_dir, stem, ple_shard):
    out, i = [], 0
    drop_with_value = {"--control-vector-scaled": 1, "--control-vector-layer-range": 2, "--cvec-mode": 1, "--cvec-dir": 1}
    while i < len(args):
        a = args[i]
        if a in drop_with_value:
            i += 1 + drop_with_value[a]
            continue
        out.append(a)
        i += 1
    out[out.index("--max-context") + 1] = "131072"
    out[out.index("--kv") + 1] = "fp16"
    out[out.index("--native") + 1] = f"{model_dir}/{stem}-00001-of-00002.gguf"
    out[out.index("--ple-gguf") + 1] = f"{model_dir}/{stem}-0000{ple_shard}-of-00002.gguf"   # the PLE table's shard
    return out


runs = {
    "aider-fn-iq3_xxs": dict(pack="iq3_xxs", dir="/usr/momoe-models/IQ3_XXS", stem="Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS",
                             name="qwen3.8-flash-next-iq3_xxs", ple=2),
    "aider-swift-iq3_xxs": dict(pack="swift-iq3_xxs", dir="/usr/momoe-models/swift-IQ3_XXS",
                                stem="Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS", name="swift-1.5-iq3_xxs", ple=1),
}
names = []
for cname, r in runs.items():
    c = json.loads(json.dumps(base))
    c["args"] = cleaned(c["args"], r["dir"], r["stem"], r["ple"])
    c["args"][c["args"].index("--pack") + 1] = f"{M}/packs/{r['pack']}"
    c["tokenizer"] = f"{M}/packs/{r['pack']}/tokenizer"
    c["model_name"] = r["name"]
    c["log"] = f"{T}/runs/engine-{cname}.log"
    c["sampling"] = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}       # Flash-Next's card (setup's for Swift too)
    c.pop("setup_tag", None)
    json.dump(c, open(f"{M}/config/{cname}.json", "w"), indent=1)
    names.append(r["name"])
    print(cname, c["model_name"], c["gpu"], " ".join(c["args"]))
with open(f"{T}/model-settings.yml", "w") as f:
    for n in names:
        f.write(f"- name: openai/{n}\n  use_temperature: false\n  edit_format: diff\n")
print(open(f"{T}/model-settings.yml").read())
