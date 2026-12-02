#!/bin/bash
# mo (DGX Spark): Swift 1.5 IQ3_XXS, MoMoE (momoe-cuda, setup's config) against llama.cpp (master 15fcfc73, 2026-11-27,
# every layer on the GPU), one engine at a time:
#  1. llama.cpp's greedy references (200 tokens, top-20 log-probabilities): the code prompt and a ~9K-token document
#  2. llama-bench: 4K / 16K prompts and 128 tokens written, flash attention, 3 runs
#  3. MoMoE fed llama.cpp's tokens: KL and the same top token (32K, setup's chunk)
#  4. MoMoE through its server: tools/strata_bench.py with setup's config
# A guard kills llama.cpp when MemAvailable falls under 8 GB (it once ran mo out of memory).
O=/tmp/swiftcmp
mkdir -p $O
R=$O/results.txt
: > $R
log() { echo "$(date +%T) $*" | tee -a $R; }
L=/usr/local/src/momoe/llama.cpp-hy4pre
M=/usr/local/src/momoe/models/swift-IQ3_XXS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
idle() { for i in $(seq 180); do ! pgrep -x momoe-cuda > /dev/null && ! pgrep -x llama-server > /dev/null && ! pgrep -x llama-bench > /dev/null && [ $(avail) -ge 100 ] && return 0; sleep 2; done; log "not idle: $(avail) GB"; return 1; }
guard() {   # guard PID LOWFILE
  local low=999
  while kill -0 $1 2>/dev/null; do a=$(avail); [ $a -lt $low ] && low=$a
    if [ $a -lt 8 ]; then log "WATCHDOG: MemAvailable $a GB, killed"; kill -9 $1; fi
    echo $low > $2; sleep 0.5; done
}

log "build llama-bench"
(cd $L && PATH=/usr/local/cuda/bin:$PATH cmake --build build -j 20 --target llama-bench > $O/build-bench.log 2>&1) || { log "llama-bench build failed"; exit 1; }

# 1. references
idle || exit 1
$L/build/bin/llama-server -m $M -c 16384 -ngl 999 -fa on --port 8091 --host 127.0.0.1 --jinja > $O/llama-server.log 2>&1 &
P=$!; guard $P $O/llama-server.low & G=$!
for i in $(seq 900); do curl -s 127.0.0.1:8091/health | grep -q ok && break; kill -0 $P 2>/dev/null || break; sleep 2; done
log "llama-server ready: $(avail) GB available"
/usr/local/src/momoe/.venv/bin/python - $M $O <<'PY'
import json, sys, urllib.request
import numpy as np
model, o = sys.argv[1], sys.argv[2]
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8091" + path, json.dumps(body).encode(),
                                                                   {"Content-Type": "application/json"}), timeout=7200))
sys.path.insert(0, "/usr/local/src/momoe/tools")
from gguf_reader import GGUFFile
V = len(GGUFFile(model).metadata["tokenizer.ggml.tokens"])
prompts = {"code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring, and explain it briefly.",
           "long": "Here is a document:\n\n" + open("/usr/local/src/momoe/docs/DETAILS.md").read()[:30000]
                   + "\n\nSummarize the document above in five bullet points."}
for name, p in prompts.items():
    text = post("/apply-template", {"messages": [{"role": "user", "content": p}]})["prompt"]
    toks = post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
    open(f"{o}/{name}.prompt", "w").write(",".join(map(str, toks)))
    r = post("/completion", {"prompt": toks, "n_predict": 200, "temperature": 0, "top_k": 1, "return_tokens": True,
                             "cache_prompt": False, "n_probs": 20})
    cp = r["completion_probabilities"]
    with open(f"{o}/{name}.kl", "wb") as f:
        for i in range(1, len(cp)):
            lp = np.full(V, -60000, dtype=np.float16)
            for t in cp[i]["top_logprobs"]:
                lp[t["id"]] = t["logprob"]
            f.write(np.int32(r["tokens"][i - 1]).tobytes()); f.write(lp.tobytes())   # momoe step i-1 is fed token i-1: llama step i
    t = r.get("timings", {})
    print(f"{name}: {len(toks)} prompt tokens, {len(r['tokens'])} written; llama-server prompt {t.get('prompt_per_second', 0):.1f} tok/s, "
          f"writing {t.get('predicted_per_second', 0):.1f} tok/s; {r['content'][:80]!r}", flush=True)
PY
kill $P; wait $P 2>/dev/null; kill $G 2>/dev/null
log "references done; lowest MemAvailable $(cat $O/llama-server.low) GB"

# 2. llama-bench
idle || exit 1
$L/build/bin/llama-bench -m $M -ngl 999 -fa 1 -p 4096,16384 -n 128 -r 3 -o md > $O/llama-bench.md 2> $O/llama-bench.err &
P=$!; guard $P $O/llama-bench.low & G=$!
wait $P; kill $G 2>/dev/null
log "llama-bench done; lowest MemAvailable $(cat $O/llama-bench.low) GB"; cat $O/llama-bench.md | tee -a $R

# 3. MoMoE fed llama.cpp's tokens (KL)
for p in code long; do
  idle || exit 1
  EXE=/usr/local/src/momoe/build-cuda/momoe-cuda MODEL=$M MOMOE_KL_REF=$O/$p.kl TIMEOUT=1200 \
    /usr/local/src/momoe/run-safe.sh swiftkl-$p --ctx 32768 --chunk 1024 --tokens-file $O/$p.prompt -n 199 > /dev/null
  log "momoe KL $p: $(grep "KL against" /tmp/m-swiftkl-$p.err | cut -c14-200)"
  log "momoe $p: $(grep "second half\|prompt [0-9]* tokens in" /tmp/m-swiftkl-$p.err | cut -c14-140 | tr '\n' ' ')"
done

# 4. MoMoE through its server (setup's config)
idle || exit 1
cd /usr/local/src/momoe
.venv/bin/python tools/strata_bench.py --config config/swift-iq3_xxs.json --port 8297 --out $O/momoe-bench --quiet > $O/momoe-bench.out 2>&1
f=$(ls $O/momoe-bench/*/README.md | head -1)
log "momoe server bench: $(grep "^| short chat\|^| 4K\|^| 16K\|^| agent" $f | awk -F'|' '{printf "%s: %s %s | ", $2, $7, $8}' | sed 's/not measured//g' | tr -s ' ')"
log "ALL-DONE"
