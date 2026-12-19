#!/bin/bash
export PATH=/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
F=/home/lah-rb/tmp/ds41_1214_20261218/floor
T=/home/lah-rb/Repos/ouroboros/dev/moe_stream/results/lean_quality_texts_20261129
S=/home/lah-rb/tmp/moe_stripe/lean_quality
PY=/home/lah-rb/Repos/ouroboros/llmvp/.venv/bin/python
DS=/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf
echo "$(date +%T) DeepSeek-V4.1-Flash-1214, code text"
$PY -u $F/floor.py $DS /mnt/stream/deepseek-v4.1-flash-1214-pack3 31 $T/text_code.txt 3 $S/base_logits_lean_quality_ds1214_code_20261218_163524.bin ds1214_code control f32 slots=16 ub512 ub512+f32 ub64
echo "$(date +%T) DeepSeek-V4.1-Flash-1214, reasoning text"
$PY -u $F/floor.py $DS /mnt/stream/deepseek-v4.1-flash-1214-pack3 31 $T/text_reasoning2.txt 2 $S/base_logits_lean_quality_ds1214_reasoning_20261218_162847.bin ds1214_reasoning control f32 slots=16 ub512
echo "$(date +%T) MiMo-V2.6-Flash, code text (for scale)"
FL=/mnt/rockolmo2/mimo-v2.6-flash-rl/MiMo-V2.6-Flash-RL-MXFP4-00001-of-00002.gguf
$PY -u $F/floor.py $FL /mnt/stream/mimo-v2.6-flash-rl-pack3 58 $T/text_code.txt 3 new:$F/base_flash_code.bin flash_code control f32 slots=32 ub512 ub512+f32
echo "$(date +%T) FLOOR DONE"
