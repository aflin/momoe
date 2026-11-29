#!/bin/bash
# check.sh: Ling-3.2-air IQ3_XXS on firefly's RTX 4070 Ti against llama.cpp 7182ef7 (llref.sh, the experts on its CPU),
# then MoMoE's speed with and without MTP drafting.  One engine at a time; MoMoE killed if MemAvailable < 5 GB.
cd /usr3/local/src/momoe/bench/results/2026-11-28-ling32air
M=/usr/momoe-models/ling32air-IQ3_XXS/Ling-3.2-air-IQ3_XXS-00001-of-00002.gguf
E=/usr3/local/src/momoe/build-cuda/momoe-cuda
export CUDA_VISIBLE_DEVICES=GPU-ba11890a-f171-b661-62fa-079fd38b10f1        # the RTX 4070 Ti only
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
momoe() {   # momoe NAME [env...] -- [engine args...]
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" $E -m $M --ctx 8192 --chunk 4096 "$@" > m-$name.out 2> m-$name.err < /dev/null &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do [ $(avail) -lt 5 ] && { echo "WATCHDOG $(avail) GB" >> m-$name.err; kill -9 $pid; }; sleep 0.5; done
  wait $pid; echo "== $name (exit $?)"; grep -E "KL|tok/s|top-1" m-$name.err | tail -4
}
for p in code:299 med:199; do
  n=${p%%:*}; k=${p##*:}
  [ -s ref-$n.kl ] || ./llref.sh $M $k ref-$n $n 2>&1 | tail -2
  momoe kl-$n MOMOE_KL_REF=ref-$n.kl -- --tokens-file ref-$n.prompt -n $k
done
for d in 0 2 3; do
  momoe speed-mtp$d -- --tokens-file ref-code.prompt -n 299 $([ $d -gt 0 ] && echo --mtp $d)
  momoe speed2-mtp$d -- --tokens-file ref-code.prompt -n 299 $([ $d -gt 0 ] && echo --mtp $d)
done
echo CHECK-DONE
