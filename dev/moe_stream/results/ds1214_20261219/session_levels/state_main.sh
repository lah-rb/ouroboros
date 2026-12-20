#!/bin/bash
# Gate B's control: the SAME state arm on the MAIN checkout's code and the LIVE bundle (no session-level code),
# 16 slots as on 2026-12-18.  $1 = efforts
G=/home/lah-rb/tmp/ds41_1214_20261219/gates
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS PYTHONDONTWRITEBYTECODE=1
cd /home/lah-rb/Repos/ouroboros/llmvp
echo "$(date +%T) main checkout $(git rev-parse --short HEAD), live bundle, 16 slots, efforts ${1:-default}"
.venv/bin/python -u llmvp.py --session-history-gate --config deepseek-v4.1-flash-1214 --arms state ${1:+--efforts $1} \
    --set model.moe_stream_slots=16 --set model.n_ctx=16384 --set graphql.max_tokens=16384 \
    --set generation.max_tokens_default=16384 --out $G/state_main_s16_${1:-default}.json 2>&1 | tail -n 30
echo "$(date +%T) gate exit ${PIPESTATUS[0]}"
