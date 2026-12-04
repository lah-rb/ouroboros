#!/bin/bash
# The bias-free gate (2026-12-04): Qwen3-30B-A3B Q4_K_M (128 experts, 8 used, no expert biases; like MiMo and DeepSeek),
# streamed against resident logits on the same text, new tree (ds41) and old tree (live MiMo build). Exact = KLD 0, top 100 %.
M=/home/lah-rb/models/moe_stream/qwen3-30b-a3b/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
T=/home/lah-rb/tmp/moe_stripe/lean_quality/text_code.txt
O=/home/lah-rb/build/moe_stream_ds41/gate/qwen; mkdir -p $O
PROD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
      LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=24 LLAMA_MOE_STREAM_PREFETCH=2
      LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_HINT_TOPK=1 GGML_META_GRAPH_CACHE=1
      LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
      LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1)
for tree in ds41 old; do
  B=/home/lah-rb/build/moe_stream_${tree/old/}/llama.cpp/build/bin; [ $tree = old ] && B=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
  [ $tree = ds41 ] && B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
  for sm in tensor layer; do
    C=(-m $M -f $T -ngl 99 -c 512 -b 512 -fa on --chunks 3 --no-warmup -sm $sm -ts 1,1)
    for ub in 1 4 512; do
      slots=$([ $ub = 1 ] && echo 16 || echo 32)
      base=$O/${tree}_${sm}_ub${ub}_base
      $B/llama-perplexity "${C[@]}" -ub $ub --kl-divergence-base $base.bin > $base.log 2>&1
      envs=(); [ $ub = 512 ] && envs=("${PROD[@]}")
      n=$O/${tree}_${sm}_ub${ub}_s${slots}
      env "${envs[@]}" $B/llama-perplexity "${C[@]}" -ub $ub --moe-stream-cache ${slots}s --moe-stream-io-threads 8 --moe-stream-direct \
          --kl-divergence-base $base.bin --kl-divergence > $n.log 2>&1
      rc=$?
      printf "%-5s %-6s ub %-3s %2s slots%s: exit %s | %s\n" $tree $sm $ub $slots "$([ $ub = 512 ] && echo ', prod')" $rc \
          "$(grep -E 'Mean    KLD|Same top p' $n.log | tr -s ' ' | sed 's/^ //' | tr '\n' ' ')"
    done
  done
done
echo "QWEN GATE DONE $(date +%T)"
