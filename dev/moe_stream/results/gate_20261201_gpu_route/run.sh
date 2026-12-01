#!/bin/bash
# step 44 GPU gate: OLMoE on one card, one token a pass, read-ahead + upload-ahead + one copy; the routing as the host's
# CPU op (GPU_ROUTE=0) against the routing on the card (GPU_ROUTE=1). The remap is the same function on the same
# inputs, so the logits must be identical (KL divergence 0) and the generated text the same. Both arms load CUDA modules
# eagerly: the routing needs it (lazy loading deadlocks, spin_test.cu), and the arms should differ in the switch only.
cd "$(dirname "$0")"
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
P="The Raman spectrum of calcite shows a strong symmetric stretching band of the carbonate ion near 1086 cm-1. Summarize what the bands of calcite say about its structure, in detail:"
export CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32 GGML_CUDA_DISABLE_GRAPHS=1 CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$L LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 \
    LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=0.3 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_PREFETCH_POOL=8 \
    LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_STATS_AT_EXIT=1
S=(--moe-stream-cache 24s --moe-stream-io-threads 8 --moe-stream-direct -lv 4)
LLAMA_MOE_STREAM_GPU_ROUTE=0 timeout 600 "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub 1 --chunks 2 "${S[@]}" \
    --kl-divergence-base cpuop.bin > ppl_cpuop.log 2>&1
echo "ppl_cpuop: exit $? $(grep -o 'Final estimate: PPL = [0-9.]*' ppl_cpuop.log)"
LLAMA_MOE_STREAM_GPU_ROUTE=1 timeout 600 "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub 1 --chunks 2 "${S[@]}" \
    --kl-divergence-base cpuop.bin --kl-divergence > ppl_gpuroute.log 2>&1
echo "ppl_gpuroute: exit $? $(grep -o 'Final estimate: PPL = [0-9.]*' ppl_gpuroute.log) | KLD $(grep -E '^Mean +KLD' ppl_gpuroute.log | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' ppl_gpuroute.log | awk '{print $3}') | same top $(grep -E '^Same top p' ppl_gpuroute.log | awk '{print $4, $5, $6}') | $(grep -o 'served [0-9]* routing requests' ppl_gpuroute.log)"
for g in 0 1; do
    LLAMA_MOE_STREAM_GPU_ROUTE=$g timeout 600 "$L/llama-completion" -m "$M" -ngl 99 -c 2048 -n 96 -ub 1 "${S[@]}" -p "$P" --temp 0 --top-k 1 --seed 1 \
        --no-warmup -no-cnv > text_route$g.txt 2> text_route$g.log
    echo "text_route$g: exit $? $(md5sum < text_route$g.txt | cut -c1-10) | $(grep -o 'eval time = [^,]*, *[0-9.]* tokens per second' text_route$g.log | tail -1) | $(grep -o 'served [0-9]* routing requests' text_route$g.log)"
done
echo "GATE DONE"
