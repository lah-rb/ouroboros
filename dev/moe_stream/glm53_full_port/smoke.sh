#!/bin/bash
# GLM-5.3 (the full model, arch glm-dsa) first load on the streaming tree (2026-12-07): greedy, plain-text prompt.
# The experts are K-quants (gate / up Q4_K, down Q5_K), read straight from the GGUF on the stripe: no pack.
#   smoke.sh [slots] [ctx] [n] [extra llama-completion args...]     SM=layer|tensor (default tensor), FA=on|off
SLOTS=${1:-8}; CTX=${2:-4096}; N=${3:-64}; shift 3 2>/dev/null
B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
M=${GLM_MODEL:-/mnt/stream/glm-5.3/GLM-5.3-UD-Q4_K_XL-00001-of-00011.gguf}
env LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1 \
    LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=${RAM_GB:-64} \
    LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 GGML_META_GRAPH_CACHE=1 \
    LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1 \
    LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1 \
  $B/llama-completion -m $M -ngl 99 -sm ${SM:-tensor} -ts 1,1 -c $CTX -fa ${FA:-on} --temp 0 -n $N -no-cnv --no-warmup \
    --moe-stream-cache ${SLOTS}s --moe-stream-io-threads 8 --moe-stream-direct \
    -p "${PROMPT:-The three most important ideas in thermodynamics are}" "$@"
