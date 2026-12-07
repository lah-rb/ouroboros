#!/bin/bash
# GLM-5.3-Flash: the routing lean's cost (reference.yaml S6), then its speed. 2026-12-06.
# Waits for the scenario run to release the cards. reasoning uses text_reasoning2: GLM's tokenizer reads
# text_reasoning as 915 tokens, short of two 512-token chunks (DeepSeek's case too).
WAIT_PID=$1
[ -n "$WAIT_PID" ] && tail --pid=$WAIT_PID -f /dev/null
cd /home/lah-rb/Repos/ouroboros
M=/mnt/stream/glm-5.3-flash/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf
T=/home/lah-rb/tmp/moe_stripe/lean_quality
BIN=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
echo "$(date +%T) lean chain start"
for rep in 1 2; do
  for spec in "code text_code.txt 3" "prose text_prose.txt 3" "reasoning text_reasoning2.txt 2"; do
    set -- $spec
    echo "$(date +%T) rep $rep $1"
    .venv/bin/python -u dev/moe_stream/lean_quality.py --model $M --slots 48 --bin-dir $BIN \
        --label glm53_$1 --text $T/$2 --chunks $3 --leans 0.5,1,2 2>&1 | grep -v "^warning"
  done
done
echo "$(date +%T) QUALITY DONE"
cd llmvp
for lean in exact 0.5 1 2; do
  L=""; [ $lean != exact ] && L="--lean $lean"
  echo "$(date +%T) speed $lean"
  env LD_LIBRARY_PATH=$HOME/cuda-libs .venv/bin/python llmvp.py --slot-sweep --config glm-5.3-flash --slots 48 --ctx 114688 $L \
      --effort 75 --gen-tokens 1024 --out ~/tmp/glm53_onboarding/sweep_lean 2>&1 | grep -E '^(warm|measured) |boot_error|Error' 
done
echo "$(date +%T) LEAN CHAIN DONE"
