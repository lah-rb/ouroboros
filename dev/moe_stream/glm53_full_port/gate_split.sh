#!/bin/bash
# GLM-5.3 (glm-dsa): is TENSOR split correct? (2026-12-07)
#
# Upstream lists glm-dsa among the architectures tensor split is not implemented for. Our tree enables it (the
# MLA split rules and granularity of glm5-next, and the query heads on their own axis before the nope / rope views:
# README.md). This measures it: logits of each run against LAYER split, one token at a time, on the same text, all
# streamed. The floor is the same split at another micro-batch size (row F): a change of arithmetic order alone.
# The last pair is one 4,096-token chunk, so the sparse attention's top-k (2,048) actually selects.
B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
M=${GLM_MODEL:-/mnt/stream/glm-5.3/GLM-5.3-UD-Q4_K_XL-00001-of-00011.gguf}
T=${TEXT:-/home/lah-rb/tmp/moe_stripe/lean_quality/text_code.txt}
TL=${TEXT_LONG:-/home/lah-rb/tmp/moe_stripe/lean_quality/text_prose2.txt}
O=${OUT:-/home/lah-rb/tmp/glm53full_gate}; mkdir -p $O
SLOTS=${SLOTS:-12}
PROD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
      LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=96
      LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 GGML_META_GRAPH_CACHE=1
      LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
      LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1)
run() {  # name, split, ub, ctx, chunks, text, [base]
  local name=$1 sm=$2 ub=$3 ctx=$4 chunks=$5 text=$6 base=$7
  local C=(-m $M -f $text -ngl 99 -c $ctx -b $ctx -ub $ub -fa on --chunks $chunks --no-warmup -sm $sm -ts 1,1
           --moe-stream-cache ${SLOTS}s --moe-stream-io-threads 8 --moe-stream-direct)
  local t0=$(date +%s)
  if [ -z "$base" ]; then
    env "${PROD[@]}" $B/llama-perplexity "${C[@]}" --kl-divergence-base $O/$name.bin > $O/$name.log 2>&1
  else
    env "${PROD[@]}" $B/llama-perplexity "${C[@]}" --kl-divergence-base $O/$base.bin --kl-divergence > $O/$name.log 2>&1
  fi
  printf "%s %-24s exit %s %5ss | %s\n" "$(date +%T)" $name $? $(( $(date +%s) - t0 )) \
    "$(grep -E 'Final estimate|Mean PPL\(Q\)|Mean    KLD|Maximum KLD|Same top p' $O/$name.log | tr -s ' ' | sed 's/^ //' | tr '\n' ' ' | cut -c1-260)"
}
BASE=A_layer_ub1
run $BASE              layer  1   512 2 $T
run F_layer_ub512      layer  512 512 2 $T $BASE
run E_tensor_ub1       tensor 1   512 2 $T $BASE
run D_tensor_ub512     tensor 512 512 2 $T $BASE
run L_layer_c4096      layer  512 4096 1 $TL
run T_tensor_c4096     tensor 512 4096 1 $TL L_layer_c4096
echo "GLM-5.3 SPLIT GATE DONE $(date +%T)"
