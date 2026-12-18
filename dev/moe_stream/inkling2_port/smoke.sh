#!/bin/bash
# Inkling 2 Small (arch inkling2, 48 layers x 384 experts, 8 used) first load on the streaming tree (2026-12-17):
# greedy, plain-text prompt. The experts of layers 0-39 are NVFP4 with a per-expert scale (the per-slot scale,
# apply_slot_scale.py), those of layers 40-47 Q5_K / Q6_K; all are read straight from the GGUF: no pack.
# Layer split: upstream refuses tensor split for the Inkling architectures.
#   smoke.sh [slots] [ctx] [n] [extra llama-completion args...]     RAM_GB=<loader RAM cache, default 96>
#   UPLOAD_AHEAD=<guessed experts a layer uploaded ahead, default 1>; any other loader variable set outside is kept
# The weights were deleted 2026-12-18 (the model is dropped): the default path below no longer exists, set I2S_MODEL.
SLOTS=${1:-24}; CTX=${2:-4096}; N=${3:-64}; shift 3 2>/dev/null
B=${MOE_STREAM_BIN:-/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin}
M=${I2S_MODEL:-/mnt/stream/inkling-2-small/Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf}
export LD_LIBRARY_PATH=$B:$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
env LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1 \
    LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=${RAM_GB:-96} \
    LLAMA_MOE_STREAM_UPLOAD_AHEAD=${UPLOAD_AHEAD:-1} LLAMA_MOE_STREAM_STATS_AT_EXIT=1 \
    LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1 \
    LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1 \
  "$B/llama-completion" -m "$M" -ngl 99 -sm layer -ts 1,1 -c "$CTX" -fa on --temp 0 -n "$N" -no-cnv --no-warmup \
    --moe-stream-cache "${SLOTS}s" --moe-stream-io-threads 8 --moe-stream-direct \
    -p "${PROMPT:-The three most important ideas in thermodynamics are}" "$@"
