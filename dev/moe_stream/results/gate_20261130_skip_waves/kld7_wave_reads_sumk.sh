#!/bin/bash
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
export CUDA_VISIBLE_DEVICES=1
cmp() { env LLAMA_MOE_STREAM_SKIP_WAVES=1 "${@:4}" "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub "$2" --chunks 4 \
        --moe-stream-cache "$3"s --moe-stream-io-threads 8 --kl-divergence-base base_ub512.bin --kl-divergence -lv 4 > "$1.log" 2>&1
    echo "$1: exit $? KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4}') | $(grep -o 'wave read-ahead = [0-9]* experts queued' "$1.log")"; }
E="LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_RAM_CACHE_GB=2 LLAMA_MOE_STREAM_PREFETCH=2"


cmp sumk17 512 17 $E LLAMA_MOE_STREAM_WAVE_SUMK=1
cmp sumk16 512 16 $E LLAMA_MOE_STREAM_WAVE_SUMK=1
cmp sumk16_all 512 16 $E LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
