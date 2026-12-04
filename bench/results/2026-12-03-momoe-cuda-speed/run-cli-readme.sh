#!/bin/bash
# The README's PC writing column, measured as its numbers were (bench/results/2026-10-22-gemma4-lightning/tm.sh): the
# RTX 4070 Ti, --ctx 32768 --chunk 1024, the templated "code" prompt, 300 tokens, the second half's speed; the engine
# before today's changes (momoe-cuda.before-speed) against the installed one (main ae7b6f8a6), old new old new per row.
# Hy4-flash on two cards: its config's arguments, both cards.  Archive-disk models copied to /usr3 first (size check).
P=/usr3/local/src/polystrata-eval; D=$P/flint-check; R=$P/cli-readme; M=/usr3/local/src/momoe; T=/usr3/local/src/momoe-models-tmp
OLD=$M/build-cuda/momoe-cuda.before-speed; NEW=$M/build-cuda/momoe-cuda
TI=GPU-ba11890a-f171-b661-62fa-079fd38b10f1; G3=GPU-6c031ad1-ccab-8719-b163-4accff8ee775
mkdir -p $R $T
log() { echo "$(date +%T) $*" | tee -a $R/progress.log; }
copy() {   # copy DIR -> echoes the path to use
  local dir=$1
  if [[ $dir == /usr2/* ]]; then
    local d=$T/$(basename $dir); cp -r $dir $T/
    [ "$(du -sb $dir | cut -f1)" = "$(du -sb $d | cut -f1)" ] || log "SIZE MISMATCH $d"
    echo $d
  else echo $dir; fi
}
# prompts for Lightning and Bolt (their own tokenizers): llama.cpp's chat template and tokenizer, as llref.sh makes them
for nb in "nem:/usr2/momoe-models/nemotron35l-UD-IQ3_XXS" "bolt:/usr2/momoe-models/bolt35-UD-IQ3_XXS"; do
  n=${nb%%:*}; dir=${nb#*:}
  [ -f $D/$n/code.prompt ] && continue
  f=$(ls $dir/*.gguf | grep -vi mmproj | head -1)
  (cd $D/$n && bash $D/llref.sh $f 2 $D/$n/code code -ngl 999 --n-cpu-moe 99 > $D/$n/llref.out 2>&1)
  log "prompt $n: $(head -c 80 $D/$n/code.prompt)"
done
ROWS=(
"flint-iq3|/usr/momoe-models/flint-UD-IQ3_XXS|$D/code.prompt|"
"flint-q4|/usr2/momoe-models/flint-UD-Q4_K_XL|$D/code.prompt|"
"gemma4-q4|/usr/momoe-models/gemma4-UD-Q4_K_XL|$D/gemma/code.prompt|"
"gigachat4|/usr/momoe-models/gigachat4-Q4_K_M|$D/giga/code.prompt|"
"lightning-iq3|/usr2/momoe-models/nemotron35l-UD-IQ3_XXS|$D/nem/code.prompt|"
"lightning-q4|/usr2/momoe-models/nemotron35l-UD-Q4_K_XL|$D/nem/code.prompt|"
"bolt|/usr2/momoe-models/bolt35-UD-IQ3_XXS|$D/bolt/code.prompt|"
"ling32air|/usr/momoe-models/ling32air-IQ3_XXS|$D/ling-code.prompt|"
"ling3|/usr/momoe-models/ling3-IQ3_XXS|$D/ling-code.prompt|"
"ling3sante|/usr2/momoe-models/ling3sante-IQ3_XXS|$D/ling-code.prompt|"
"ornith122|/usr2/momoe-models/ornith122-UD-IQ3_XXS|$D/qwen36/code.prompt|"
"hy4-1card|/usr/momoe-models/hy4flash-Maya-XS|$D/hy4/code.prompt|"
"hy4-2cards|/usr/momoe-models/hy4flash-Maya-XS|$D/hy4/code.prompt|2cards"
)
for row in "${ROWS[@]}"; do
  IFS='|' read -r n dir prompt mode <<< "$row"
  src=$(copy $dir)
  f=$(ls $src/*.gguf | grep -vi mmproj | grep -v "0000[2-9]-of" | head -1)
  cat $src/*.gguf > /dev/null
  args="--ctx 32768 --chunk 1024"; cards=$TI
  if [ "$mode" = 2cards ]; then args="--ctx 131072 --chunk 1024 --layer-split auto"; cards=$TI,$G3; fi
  for v in old new old2 new2; do
    X=$NEW; [[ $v == old* ]] && X=$OLD
    CUDA_VISIBLE_DEVICES=$cards timeout 1500 $X -m $f $args --tokens-file $prompt -n 300 > $R/$n-$v.out 2> $R/$n-$v.err
    log "$n $v rc=$? $(grep -oE 'second half of the answer: [0-9.]+ tok/s' $R/$n-$v.err) $(grep -a -m1 -oE 'stage-ahead (on|off)[^:]*' $R/$n-$v.err)"
    sleep 5
  done
  [[ $src == $T/* ]] && rm -r -- "$src"
done
log ALL-DONE
