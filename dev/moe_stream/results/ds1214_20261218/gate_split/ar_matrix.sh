#!/bin/bash
# DeepSeek-V4.1-Flash-1214, the stream gate's DIFFERENT: is it the two-card backend's BF16 all-reduce? The same
# variants as gate/matrix.py ran, with the all-reduce left in F32 (GGML_CUDA_AR_BF16_THRESHOLD=0).
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
cd /home/lah-rb/Repos/ouroboros/llmvp
F="set=GGML_CUDA_AR_BF16_THRESHOLD:0"
for v in "f32-16-slots 512 $F" "f32-ub1 1 $F" "f32-31-slots 512 slots=31 drop=PREFETCH,HINT $F" "f32-24-slots 512 slots=24 drop=PREFETCH,HINT $F"; do
  set -- $v
  echo "$(date +%T) $1"
  .venv/bin/python -u /home/lah-rb/tmp/ds41_1214_20261218/gate/matrix.py "$@" 2>&1 | grep "^RESULT\|Traceback\|Error" | cut -c1-400
done
echo "$(date +%T) AR MATRIX DONE"
