#!/bin/bash
# DeepSeek-V4.1-Flash-1214 on the rig (2026-12-18), after the serving point moved to 29 slots:
#   S7   llmvp.py --parity on the exact config (scenarios through LLMVP)
#   3c   the session-history gate's cost arm on the LEAN 1 variant through a booted server: a scripted thinking
#        session of 12 turns at effort 75, every turn put back from its checkpoint (the end-to-end proof), with
#        the recall of three facts at the end and the server's checkpoint counters
# One GPU user; NO SUITES while it runs (the cost arm reports speeds).
D=/home/lah-rb/tmp/ds41_1214_20261218/gpu4
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
mkdir -p $D
cd /home/lah-rb/Repos/ouroboros/llmvp
say() { echo "$(date +%T) $*"; }
say "S7 parity, exact, 29 slots"
.venv/bin/python -u llmvp.py --parity --config deepseek-v4.1-flash-1214 --bundle moe-stream-ds41 --only --no-judge --max-tokens 1536 --out $D/parity > $D/parity.log 2>&1
say "   exit $? $(tail -2 $D/parity.log | tr '\n' ' ' | cut -c1-300)"
KEEP=$(cat active_config.txt)
say "cost arm: booting deepseek-v4.1-flash-1214-lean1 (active config was $KEEP)"
echo deepseek-v4.1-flash-1214-lean1 > active_config.txt
.venv/bin/python llmvp.py --backend > $D/boot.log 2>&1
say "   boot: $(tail -1 $D/boot.log | cut -c1-160)"
.venv/bin/python -u llmvp.py --session-history-gate --config deepseek-v4.1-flash-1214-lean1 --arms cost --effort 75 --turns 12 --url http://127.0.0.1:8008/graphql --out $D/cost.json > $D/cost.out 2>&1
say "   cost exit $? $(grep -E '^  cost ' $D/cost.out | cut -c1-900)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
.venv/bin/python llmvp.py --stop 2>&1 | tail -1
echo "$KEEP" > active_config.txt
say "active config restored: $(cat active_config.txt)"
say "DS1214 GPU CHAIN 4 DONE"
