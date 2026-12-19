#!/bin/bash
# the gate's own prompt cut to growing lengths, 31 slots: where do the tool and ouro start to part?
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
while systemctl --user is-active -q ds1214-short2; do sleep 5; done
cd /home/lah-rb/Repos/ouroboros/llmvp
P="Raman spectroscopy of a pale green mineral shows strong bands near 1086, 711 and 281 wavenumbers. The mineral is most likely"
for n in 4 7 10 13 16 19; do
  p=$(echo "$P" | cut -d' ' -f1-$n)
  echo "$(date +%T) $n words"
  .venv/bin/python -u /home/lah-rb/tmp/ds41_1214_20261218/gate2/short_prompts2.py "$p" 31 2>&1 | grep -A2 "^RESULT\|Traceback\|Error" | cut -c1-330
done
echo "$(date +%T) PREFIX LENGTHS DONE"
