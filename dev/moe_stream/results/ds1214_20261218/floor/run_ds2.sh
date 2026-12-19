#!/bin/bash
# After the serving-point chain: is a BATCHED read reproducible in one program, and does the loader's timing move it?
# (the tree's tool and ouro part on DeepSeek at ub 512 while each reproduces itself). Also one clean reordering at one
# token a pass: flash attention off.
export PATH=/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
while systemctl --user is-active -q ds1214-after-floor; do sleep 10; done
F=/home/lah-rb/tmp/ds41_1214_20261218/floor
T=/home/lah-rb/Repos/ouroboros/dev/moe_stream/results/lean_quality_texts_20261129
S=/home/lah-rb/tmp/moe_stripe/lean_quality
PY=/home/lah-rb/Repos/ouroboros/llmvp/.venv/bin/python
DS=/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf
echo "$(date +%T) DeepSeek, code text, the batched read as its own baseline"
$PY -u $F/floor2.py $DS /mnt/stream/deepseek-v4.1-flash-1214-pack3 31 $T/text_code.txt 3 new:ub512:$F/base_ds_code_ub512.bin ds1214_code_ub512base ub512 ub512+io=4 ub512+rt=8 ub512+slots=16 ub512+slots=24
echo "$(date +%T) DeepSeek, code text, one token a pass with flash attention off"
$PY -u $F/floor2.py $DS /mnt/stream/deepseek-v4.1-flash-1214-pack3 31 $T/text_code.txt 3 $S/base_logits_lean_quality_ds1214_code_20261218_163524.bin ds1214_code_fa fa=off
echo "$(date +%T) FLOOR 2 DONE"
