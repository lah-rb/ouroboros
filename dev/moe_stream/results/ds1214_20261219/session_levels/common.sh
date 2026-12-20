# sourced by the gate scripts: the worktree's code on the main checkout's interpreter, the CUDA libraries
WT=/home/lah-rb/Repos/ouroboros-ds41sess
PY=/home/lah-rb/Repos/ouroboros/llmvp/.venv/bin/python
G=/home/lah-rb/tmp/ds41_1214_20261219/gates
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
export PYTHONPATH=$WT/llmvp PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date +%T) $*"; }
cd $WT/llmvp
