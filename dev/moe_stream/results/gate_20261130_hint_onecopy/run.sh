#!/bin/bash
# step 36 CPU gate: OLMoE with the read-ahead and the upload-ahead, with and without LLAMA_MOE_STREAM_HINT_ONECOPY
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp
P="The Raman spectrum of calcite shows a strong symmetric stretching band of the carbonate ion near 1086 cm-1. Summarize what the bands of calcite say about its structure, in detail:"
export CUDA_VISIBLE_DEVICES= LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 \
    LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=0.3 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_PREFETCH_POOL=8 \
    LLAMA_MOE_STREAM_UPLOAD_AHEAD=1
run() { # name build ub onecopy
    LLAMA_MOE_STREAM_HINT_ONECOPY=$4 "$L/$2/bin/llama-completion" -m "$M" -ngl 99 -c 2048 -n 96 -ub "$3" --moe-stream-cache 24s \
        --moe-stream-io-threads 8 --moe-stream-direct -p "$P" --temp 0 --top-k 1 --seed 1 --no-warmup -no-cnv -lv 4 > "$1.txt" 2> "$1.log"
    echo "$1: exit $? $(grep -o 'misses = [0-9]*' "$1.log") $(grep -o 'one copy' "$1.log" | head -1) $(md5sum < "$1.txt" | cut -c1-10)"
}
run ref_ub512 build 512 0
run hint_ub512_off build-hint 512 0
run hint_ub512_on build-hint 512 1
run ref_ub2 build 2 0
run hint_ub2_on build-hint 2 1
