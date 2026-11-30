#!/bin/bash
# Aider polyglot, 50-exercise subset, one model at a time on mo, each served from its own config on 127.0.0.1:8297.
# A guard kills the engine (momoe-cuda or strata-inkling) if MemAvailable falls under 5 GB.
#   run-polyglot.sh CONFIG...    (config names in /usr/local/src/momoe/config, without .json: the aider-* copies, with
#   the model card's sampling and the full 256K of context; Aider sends no temperature: model-settings.yml)
T=/usr/local/src/momoe/bench-tools
M=/usr/local/src/momoe
. $T/env.sh
export AIDER_BENCHMARK_DIR=$T/runs AIDER_DOCKER=1 OPENAI_API_BASE=http://127.0.0.1:8297/v1 OPENAI_API_KEY=local
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
engines() { pgrep -x momoe-cuda; pgrep -x strata-inkling; }
stop_all() {
  pkill -f "[s]erve/server.py --engine strata --config"
  for i in $(seq 60); do engines > /dev/null || break; sleep 1; done
  pkill -9 -x momoe-cuda; pkill -9 -x strata-inkling
}
guard() {
  while :; do
    if [ "$(avail)" -lt 5 ]; then
      echo "$(date) GUARD $(avail) GB" >> $T/runs/guard.log
      pkill -9 -x momoe-cuda; pkill -9 -x strata-inkling
    fi
    sleep 0.5
  done
}
guard &
GP=$!
trap 'kill $GP; stop_all' EXIT

for c in "$@"; do
  if [[ "$c" == *swift-iq3_xxs ]]; then
    until grep -q SWIFT-COPY-DONE /tmp/copy-swift.log; do sleep 30; done
  fi
  if engines > /dev/null || curl -s -m 2 http://127.0.0.1:8297/v1/models > /dev/null; then
    echo "REFUSED $c: an engine or a server is running"; continue
  fi
  name=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['model_name'])" "$M/config/$c.json")
  cd $M
  setsid .venv/bin/python serve/server.py --engine strata --config config/$c.json --port 8297 > $T/runs/server-${LABEL:-$c}.log 2>&1 < /dev/null &
  ready=0
  for i in $(seq 900); do        # ready = a one-token answer (the server answers /v1/models before the engine loads)
    if curl -sf -m 120 http://127.0.0.1:8297/v1/chat/completions -H 'Content-Type: application/json' \
         -d "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" > /dev/null; then
      ready=1; break
    fi
    sleep 2
  done
  served=$(curl -s http://127.0.0.1:8297/v1/models | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
  if [ $ready = 0 ] || [ "$served" != "$name" ]; then echo "$(date +%T) $c: not ready or the wrong model ($served)"; stop_all; continue; fi
  echo "$(date +%T) $c ready ($served), $(avail) GB available; $(grep -m1 "sampling defaults" $T/runs/server-${LABEL:-$c}.log)"
  cd $T/aider
  python benchmark/benchmark.py "${LABEL:-$c}" --new --model "openai/$name" --edit-format diff \
    --read-model-settings $T/model-settings.yml --threads 1 --tries 2 --exercises-dir ${EXDIR:-polyglot-subset50} > $T/runs/bench-${LABEL:-$c}.log 2>&1
  echo "$(date +%T) $c done (exit $?): $(grep -E 'pass_rate_1|pass_rate_2|percent_cases_well_formed' $T/runs/bench-${LABEL:-$c}.log | tail -3 | tr -s ' ' | tr '\n' ' ')"
  stop_all
  sleep 5
done
echo ALL-DONE
