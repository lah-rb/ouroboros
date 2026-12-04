#!/bin/bash
# DeepSeek-V4.1-Flash-1017 first load on the ported streaming tree (2026-12-04): greedy, plain-text prompt.
SLOTS=${1:-24}; CTX=${2:-4096}; N=${3:-64}
B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
M=/mnt/rockolmo2/deepseek-v4.1-flash-1017/split-bf16engram/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
env LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1 \
    LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=64 \
    LLAMA_MOE_STREAM_PACKED=/mnt/stream/deepseek-v4.1-flash-1017-pack3 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 GGML_META_GRAPH_CACHE=1 \
    LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1 \
    LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1 \
  $B/llama-completion -m $M -ngl 99 -sm tensor -ts 1,1 -c $CTX -fa on --temp 0 -n $N -no-cnv --no-warmup \
    --moe-stream-cache ${SLOTS}s --moe-stream-io-threads 8 --moe-stream-direct \
    -p "The three most important ideas in thermodynamics are"
