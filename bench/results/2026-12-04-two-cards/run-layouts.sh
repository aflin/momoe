#!/bin/bash
# Flash-Next IQ3_XXS and Swift 1.5 IQ3_XXS on firefly: the RTX 4070 Ti alone, a layer split with the RTX 3060, and the
# 3060 as the helper tier; setup-like 64K / int8 KV; tools/strata_bench.py; two rounds, every configuration once a round
P=/usr3/local/src/polystrata-eval; M=/usr3/local/src/momoe
cd $M
for r in 1 2; do
  for m in fn swift; do
    for lay in single split helper; do
      n=lay-$m-$lay
      .venv/bin/python tools/strata_bench.py --config $P/cfg/$n.json --port 8297 --out $P/h2h/$n-r$r --quiet > $P/h2h/bench-$n-r$r.out 2>&1
      echo "$(date +%T) $n r$r exit $?"
      pkill -9 -x momoe; sleep 8
    done
  done
done
for m in fn swift; do for lay in single split helper; do for r in 1 2; do
  printf "%-18s " "$m-$lay-r$r"; grep -hE "^\| (short chat|4K prompt|16K prompt|agent)" $P/h2h/lay-$m-$lay-r$r/*/README.md 2>/dev/null | awk -F'|' '{gsub(/ +/," "); printf "%s:%s%s | ", $2, $7, $8}'; echo
done; done; done
echo ALL-DONE
