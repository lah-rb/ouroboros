#!/bin/bash
# Boot deepseek-v4.1-flash-1214 (reasoning_head_swap on) and ask it at several levels; then stop it.
D=/home/lah-rb/tmp/ds41_1214_20261218/levels
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
cd /home/lah-rb/Repos/ouroboros/llmvp
say() { echo "$(date +%T) $*"; }
KEEP=$(cat active_config.txt)
say "booting deepseek-v4.1-flash-1214 (active config was $KEEP)"
echo deepseek-v4.1-flash-1214 > active_config.txt
.venv/bin/python llmvp.py --backend > $D/boot_exact2.log 2>&1
say "   boot: $(tail -1 $D/boot_exact2.log | cut -c1-160)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
grep -a "reasoning band\|turn checkpoints\|n_seq_max  \|restricted memory profile" logs/llmvp_server.log | tail -4 | cut -c1-260
.venv/bin/python -u $D/ask_exact.py $D/rows_exact2.json 2>&1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
grep -a "completion head read\|completion head-swap\|head kept\|THINKING LOST" logs/llmvp_server.log | tail -12 | cut -c1-220
.venv/bin/python llmvp.py --stop 2>&1 | tail -1
echo "$KEEP" > active_config.txt
say "active config restored: $(cat active_config.txt)"
say "LEVELS EXACT DONE"
