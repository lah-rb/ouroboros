#!/bin/bash
# step 39 GPU gate: OLMoE on one card; batched prompts with the old parking waves and with SKIP_WAVES against no streaming
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
P="The Raman spectrum of calcite shows a strong symmetric stretching band of the carbonate ion near 1086 cm-1. Summarize what the bands of calcite say about its structure, in detail:"
export CUDA_VISIBLE_DEVICES=1
run() { # name ub skip slots(0 = no streaming)
    S=(); [ "$4" != 0 ] && S=(--moe-stream-cache "$4"s --moe-stream-io-threads 8)
    LLAMA_MOE_STREAM_SKIP_WAVES=$3 "$L/llama-completion" -m "$M" -ngl 99 -c 2048 -n 64 -ub "$2" "${S[@]}" -p "$P" \
        --temp 0 --top-k 1 --seed 1 --no-warmup -no-cnv -lv 4 > "$1.txt" 2> "$1.log"
    echo "$1: exit $? $(md5sum < "$1.txt" | cut -c1-10) $(grep -o 'waves = [0-9]*\|wave calls = [0-9]*' "$1.log" | head -1) $(grep -o 'skipping other waves' "$1.log" | head -1)"
}
run ref_ub512 512 0 0
run s64_ub512 512 0 64
run park24_ub512 512 0 24
run skip24_ub512 512 1 24
run skip16_ub512 512 1 16
run skip12_ub512 512 1 12
run ref_ub4 4 0 0
run skip16_ub4 4 1 16
