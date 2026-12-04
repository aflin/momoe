#!/bin/bash
# the stage-ahead rule (build-speed, branch stage-ahead-rule) on the rows it changes, and Flint where it stays on;
# the rows that got slower: the installed engine with stage-ahead off (MOMOE_NO_STAGE_AHEAD=1 in the config's env), then
# as installed again (a repeat of run-readme.sh's "new"); then Bolt old against new with the model file (not mmproj)
P=/usr3/local/src/polystrata-eval; R=$P/readme; M=/usr3/local/src/momoe; T=/usr3/local/src/momoe-models-tmp
OLD=$M/build-cuda/momoe-cuda.before-speed; NEW=$M/build-cuda/momoe-cuda
mkdir -p $T
log() { echo "$(date +%T) $*" | tee -a $R/rule-progress.log; }
ROWS=(
"flint-iq3|$M/config/flint-ud-iq3_xxs.json|/usr/momoe-models/flint-UD-IQ3_XXS|flint-UD-IQ3_XXS.gguf|rule"
"lightning-iq3|$M/config/nemotron35l-ud-iq3_xxs.json|/usr2/momoe-models/nemotron35l-UD-IQ3_XXS|NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf|rule"
"lightning-q4|$M/config/nemotron35l-ud-iq3_xxs.json|/usr2/momoe-models/nemotron35l-UD-Q4_K_XL|*Q4_K_XL*.gguf|rule"
"ling32air|$M/config/ling32air-iq3_xxs.json|/usr/momoe-models/ling32air-IQ3_XXS|Ling-3.2-air-IQ3_XXS-00001-of-00002.gguf|rule"
"ling3sante|$M/config/ling3sante-iq3_xxs.json|/usr2/momoe-models/ling3sante-IQ3_XXS|Ling-3.0-flash-Sante-IQ3_XXS-00001-of-00002.gguf|rule"
"hy4-1card|$M/config/hy4flash-maya-xs.json|/usr/momoe-models/hy4flash-Maya-XS|Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf|rule"
"bolt|$M/config/bolt35-ud-iq3_xxs.json|/usr2/momoe-models/bolt35-UD-IQ3_XXS|NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-IQ3_XXS.gguf|rule"
)
for row in "${ROWS[@]}"; do
  IFS='|' read -r n cfg dir file order <<< "$row"
  src=$dir
  if [[ $dir == /usr2/* ]]; then
    d=$T/$(basename $dir); cp -r $dir $T/
    ok=$([ "$(du -sb $dir | cut -f1)" = "$(du -sb $d | cut -f1)" ] && echo size-ok || echo SIZE-MISMATCH)
    log "$n copied ($ok)"; src=$d
  fi
  f=$(ls $src/$file | grep -v "\.done$" | grep -vi mmproj | head -1)
  log "$n model: $(basename $f)"
  cat $src/*.gguf > /dev/null
  for v in $order; do
    exe=/usr3/local/src/momoe/build-speed/momoe-cuda
    $M/.venv/bin/python - "$cfg" "$f" "$v" "$exe" "$P/cfg/readme-$n-$v.json" "$P/logs/readme-$n-$v.log" <<'PY'
import json, sys
cfg, f, v, exe, out, logf = sys.argv[1:]
c = json.load(open(cfg)); a = c["args"]; a[a.index("-m") + 1] = f
c["exe"] = exe; c["log"] = logf
if v == "nosa":
    c.setdefault("env", {})["MOMOE_NO_STAGE_AHEAD"] = "1"
json.dump(c, open(out, "w"), indent=1)
PY
    cd $M && .venv/bin/python tools/strata_bench.py --config $P/cfg/readme-$n-$v.json --port 8297 --out $R/$n-$v --quiet > $R/bench-$n-$v.out 2>&1
    log "$n $v exit $?"
    pkill -9 -x momoe-cuda; sleep 8
  done
  [[ $src == $T/* ]] && rm -r -- "$src" && log "$n copy removed"
done
log ALL-DONE
