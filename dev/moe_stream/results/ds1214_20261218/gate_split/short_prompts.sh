#!/bin/bash
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
cd /home/lah-rb/Repos/ouroboros/llmvp
for p in "The capital of" "Quartz is a" "def add(a" "Once upon a" "Water boils at" "In 1969"; do
  echo "$(date +%T) $p"
  .venv/bin/python -u /home/lah-rb/tmp/ds41_1214_20261218/gate2/short_prompts.py "$p" 2>&1 | grep -A2 "^RESULT\|Traceback\|Error" | cut -c1-330
done
echo "$(date +%T) SHORT PROMPTS DONE"
