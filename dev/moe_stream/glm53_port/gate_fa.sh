#!/bin/bash
# GLM-5.3-Flash: what in the flash-attention path moves the logits? (2026-12-06, after gate_flags.sh)
# Layer split so that flash attention can be switched off; 512-token micro-batches (90 s a run, against 13 min
# one token at a time), SKIP_WAVES only, which the port's gate found exact under layer split.
#   gate_fa.sh name "extra args" [base]
B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
M=${GLM_MODEL:-/mnt/stream/glm-5.3-flash/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf}
T=/home/lah-rb/tmp/moe_stripe/lean_quality/text_code.txt
O=${OUT:-/home/lah-rb/tmp/glm53_gate}; mkdir -p $O
name=$1; extra=$2; base=$3; sm=${SM:-layer}
C=(-m $M -f $T -ngl 99 -c 512 -b 512 -ub ${UB:-512} --chunks 3 --no-warmup -sm $sm -ts 1,1
   --moe-stream-cache ${SLOTS:-24}s --moe-stream-io-threads 8 --moe-stream-direct)
t0=$(date +%s)
if [ -z "$base" ]; then K=(--kl-divergence-base $O/$name.bin); else K=(--kl-divergence-base $O/$base.bin --kl-divergence); fi
env LLAMA_MOE_STREAM_RAM_CACHE_GB=64 LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_READ_CHUNK_KB=128 \
    LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 LLAMA_MOE_STREAM_PINNED=1 $ENVX \
  $B/llama-perplexity "${C[@]}" $extra "${K[@]}" > $O/$name.log 2>&1
printf "%s %-28s exit %s %4ss | %s\n" "$(date +%T)" $name $? $(( $(date +%s) - t0 )) \
  "$(grep -E 'Final estimate|Mean PPL\(Q\) |Mean    KLD|Maximum KLD|Same top p' $O/$name.log | tr -s ' ' | sed 's/^ //' | tr '\n' ' ' | cut -c1-230)"
