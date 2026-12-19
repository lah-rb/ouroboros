#!/bin/bash
# DeepSeek-V4.1-Flash-1214, the stream gate's DIFFERENT: the tool runs 8 CPU threads; ouro's context default is
# llama.cpp's. DeepSeek computes its Engram input on the CPU. Does ouro with the tool's thread count write the
# tool's text?
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
cd /home/lah-rb/Repos/ouroboros/llmvp
for v in "threads8-16-slots 512 threads=8" "threads4-16-slots 512 threads=4" "threads16-16-slots 512 threads=16" "threads8-31-slots 512 slots=31 drop=PREFETCH,HINT threads=8" "threads8-24-slots 512 slots=24 drop=PREFETCH,HINT threads=8"; do
  set -- $v
  echo "$(date +%T) $1"
  .venv/bin/python -u /home/lah-rb/tmp/ds41_1214_20261218/gate2/matrix_threads.py "$@" 2>&1 | grep "^RESULT\|Traceback\|Error" | cut -c1-400
done
echo "$(date +%T) THREADS MATRIX DONE"
