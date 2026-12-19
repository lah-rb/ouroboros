#!/bin/bash
# the gate's 30-token prompt read in smaller batches (the tool's -ub / -b, ouro fed the same way), then two other
# prompts of 30 to 45 tokens in one batch: is it the 30-token batch, or this prompt?
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
cd /home/lah-rb/Repos/ouroboros/llmvp
for v in "ub16-31-slots 16 slots=31 drop=PREFETCH,HINT" "ub28-31-slots 28 slots=31 drop=PREFETCH,HINT" "ub29-31-slots 29 slots=31 drop=PREFETCH,HINT"; do
  set -- $v
  echo "$(date +%T) $1"
  .venv/bin/python -u /home/lah-rb/tmp/ds41_1214_20261218/gate/matrix.py "$@" 2>&1 | grep "^RESULT\|Traceback\|Error" | cut -c1-400
done
for p in "The table below lists the boiling points of five common solvents at standard pressure, ordered from lowest to highest. The solvent with the highest boiling point is" "A farmer has chickens and rabbits in a pen. Altogether there are thirty five heads and ninety four legs. To find the number of rabbits, we first note that"; do
  echo "$(date +%T) other prompt"
  .venv/bin/python -u /home/lah-rb/tmp/ds41_1214_20261218/gate2/short_prompts2.py "$p" 31 2>&1 | grep -A2 "^RESULT\|Traceback\|Error" | cut -c1-360
done
echo "$(date +%T) BATCH SIZES DONE"
