#!/bin/bash
# step 43 gate, part 2: MiMo on both cards, 2 chunks of 512 tokens, each one micro-batch in waves, with step 42's
# batched configuration. The per-wave exchange at 15 slots is the base (16 do not fit: llama-perplexity keeps every
# token's logits, 347 MiB more on card 1 than the server); the deferred exchange at 15 and 14 slots and the per-wave
# one at 14 slots (other waves, so the same sums in another order) are compared with it.
cd "$(dirname "$0")"
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
M=/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
export LD_LIBRARY_PATH=$L
export LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
export LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=96 LLAMA_MOE_STREAM_STATS_AT_EXIT=1
export LLAMA_MOE_STREAM_PACKED=/mnt/stream/mimo-v2.6-pro-rl-pack3 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1
export LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_HINT_TOPK=1 GGML_META_GRAPH_CACHE=1
export LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
export LLAMA_MOE_STREAM_WAVE_SUMK=1
P=(-m "$M" -f "$T" -ngl 99 -sm tensor -ts 1,1 -c 512 -b 512 -ub 512 --chunks 2 -fa on --moe-stream-io-threads 8 --moe-stream-direct -lv 4)
summ() { echo "$1: exit $2 $(grep -o 'Final estimate: PPL = [0-9.]*' "$1.log") | KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4, $5, $6}') | $(grep -c 'waves keep a layer' "$1.log") defer lines | $(grep -o 'prompt eval time = [^\n]*' "$1.log" | head -1)"; }
timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 15s --kl-divergence-base mimo_sumk15.bin > mimo_sumk15.log 2>&1; summ mimo_sumk15 $?
LLAMA_MOE_STREAM_WAVE_DEFER=1 timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 15s --kl-divergence-base mimo_sumk15.bin --kl-divergence > mimo_defer15.log 2>&1; summ mimo_defer15 $?
timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 14s --kl-divergence-base mimo_sumk15.bin --kl-divergence > mimo_sumk14.log 2>&1; summ mimo_sumk14 $?
LLAMA_MOE_STREAM_WAVE_DEFER=1 timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 14s --kl-divergence-base mimo_sumk15.bin --kl-divergence > mimo_defer14.log 2>&1; summ mimo_defer14 $?
echo "GATE2 DONE"
