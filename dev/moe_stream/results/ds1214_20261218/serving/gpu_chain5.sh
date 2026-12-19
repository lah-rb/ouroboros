#!/bin/bash
# DeepSeek-V4.1-Flash-1214-lean1 on the rig (2026-12-18): the session-history gate's cost arm IN FULL (24 turns:
# three facts planted on the way, asked for by the last), every turn put back from its checkpoint. The 12-turn
# run of gpu_chain4.sh never reached the recall question. NO SUITES while it runs.
D=/home/lah-rb/tmp/ds41_1214_20261218/gpu5
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
mkdir -p $D
cd /home/lah-rb/Repos/ouroboros/llmvp
say() { echo "$(date +%T) $*"; }
KEEP=$(cat active_config.txt)
say "cost arm, 24 turns: booting deepseek-v4.1-flash-1214-lean1 (active config was $KEEP)"
echo deepseek-v4.1-flash-1214-lean1 > active_config.txt
.venv/bin/python llmvp.py --backend > $D/boot.log 2>&1
say "   boot: $(tail -1 $D/boot.log | cut -c1-160)"
.venv/bin/python -u llmvp.py --session-history-gate --config deepseek-v4.1-flash-1214-lean1 --arms cost --effort 75 --url http://127.0.0.1:8008/graphql --server-log logs/llmvp_server.log --out $D/cost.json > $D/cost.out 2>&1
say "   cost exit $? $(grep -E '^  cost ' $D/cost.out | cut -c1-900)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
.venv/bin/python llmvp.py --stop 2>&1 | tail -1
echo "$KEEP" > active_config.txt
say "active config restored: $(cat active_config.txt)"
say "DS1214 GPU CHAIN 5 DONE"
