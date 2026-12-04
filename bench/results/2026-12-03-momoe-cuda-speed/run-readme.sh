#!/bin/bash
# README PC column, momoe-cuda rows: setup's config per model, the server benchmark (tools/strata_bench.py: short chat,
# agent turns, 4K / 16K prompts), the engine before today's changes (build-cuda/momoe-cuda.before-speed) against the
# installed one, back to back; the order alternates per model.  A model only on the /usr2 HDD is copied to /usr3 first
# (size check) and deleted after its runs.  The model file is read once before the runs (page cache).
P=/usr3/local/src/polystrata-eval; R=$P/readme; M=/usr3/local/src/momoe; T=/usr3/local/src/momoe-models-tmp
OLD=$M/build-cuda/momoe-cuda.before-speed; NEW=$M/build-cuda/momoe-cuda
mkdir -p $R $T
log() { echo "$(date +%T) $*" | tee -a $R/progress.log; }
# name | config (in $M/config or $P/cfg) | model dir on disk | file
ROWS=(
"flint-iq3|$M/config/flint-ud-iq3_xxs.json|/usr/momoe-models/flint-UD-IQ3_XXS|flint-UD-IQ3_XXS.gguf"
"flint-q4|$M/config/flint-ud-iq3_xxs.json|/usr2/momoe-models/flint-UD-Q4_K_XL|*.gguf"
"gemma4-q4|$P/cfg/momoe-gemma4.json|/usr/momoe-models/gemma4-UD-Q4_K_XL|gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
"gigachat4|$M/config/gigachat4-q4_k_m.json|/usr/momoe-models/gigachat4-Q4_K_M|GigaChat4-37B-A4B-Q4_K_M.gguf"
"lightning-iq3|$M/config/nemotron35l-ud-iq3_xxs.json|/usr2/momoe-models/nemotron35l-UD-IQ3_XXS|*.gguf"
"lightning-q4|$M/config/nemotron35l-ud-iq3_xxs.json|/usr2/momoe-models/nemotron35l-UD-Q4_K_XL|*.gguf"
"bolt|$M/config/bolt35-ud-iq3_xxs.json|/usr2/momoe-models/bolt35-UD-IQ3_XXS|*.gguf"
"ling32air|$M/config/ling32air-iq3_xxs.json|/usr/momoe-models/ling32air-IQ3_XXS|Ling-3.2-air-IQ3_XXS-00001-of-00002.gguf"
"ling3|$M/config/ling3-iq3_xxs.json|/usr/momoe-models/ling3-IQ3_XXS|Ling-3.0-flash-IQ3_XXS-00001-of-00002.gguf"
"ling3sante|$M/config/ling3sante-iq3_xxs.json|/usr2/momoe-models/ling3sante-IQ3_XXS|Ling-3.0-flash-Sante-IQ3_XXS-00001-of-00002.gguf"
"ornith122|$M/config/ornith122-ud-iq3_xxs.json|/usr2/momoe-models/ornith122-UD-IQ3_XXS|Ornith-1.5-122B-UD-IQ3_XXS.gguf"
"hy4-1card|$M/config/hy4flash-maya-xs.json|/usr/momoe-models/hy4flash-Maya-XS|Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf"
"hy4-2cards|$M/config/hy4flash-maya-xs-2cards.json|/usr/momoe-models/hy4flash-Maya-XS|Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf"
)
i=0
for row in "${ROWS[@]}"; do
  IFS='|' read -r n cfg dir file <<< "$row"
  src=$dir
  if [[ $dir == /usr2/* ]]; then
    d=$T/$(basename $dir); cp -r $dir $T/ ; ok=$([ "$(du -sb $dir | cut -f1)" = "$(du -sb $d | cut -f1)" ] && echo size-ok || echo SIZE-MISMATCH)
    log "$n copied to $d ($ok)"; src=$d
  fi
  f=$(ls $src/$file | grep -v "\.done$" | head -1)
  cat $src/*.gguf > /dev/null
  for v in old new; do
    $M/.venv/bin/python - "$cfg" "$f" "$v" "$( [ $v = old ] && echo $OLD || echo $NEW )" "$P/cfg/readme-$n-$v.json" "$P/logs/readme-$n-$v.log" <<'PY'
import json, sys
cfg, f, v, exe, out, logf = sys.argv[1:]
c = json.load(open(cfg)); a = c["args"]; a[a.index("-m") + 1] = f
c["exe"] = exe; c["log"] = logf
json.dump(c, open(out, "w"), indent=1)
PY
  done
  order="old new"; [ $((i % 2)) = 1 ] && order="new old"
  for v in $order; do
    cd $M && .venv/bin/python tools/strata_bench.py --config $P/cfg/readme-$n-$v.json --port 8297 --out $R/$n-$v --quiet > $R/bench-$n-$v.out 2>&1
    log "$n $v exit $?"
    pkill -9 -x momoe-cuda; sleep 8
  done
  [[ $src == $T/* ]] && rm -r -- "$src" && log "$n copy removed"
  i=$((i + 1))
done
log ALL-DONE
