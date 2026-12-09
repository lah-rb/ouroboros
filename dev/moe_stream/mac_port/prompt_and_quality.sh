#!/bin/bash
# (1) prompt reading in batches on Metal (the PR's own waves; the box's skip-waves path is CUDA only)
# (2) what the leans cost on the Mac at 60 slots: teacher-forced against the Mac's own exact logits
cd ~/tmp/moe_stream_mac
R="LLAMA_MOE_STREAM_READ_CHUNK_KB=1024 LLAMA_MOE_STREAM_READ_THREADS=16 LLAMA_MOE_STREAM_OVERLAP=1"
A="LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=4"
UB=512 ./mimo_run.sh p_ub512 60 24 $R $A 2>/dev/null
UB=7 ./mimo_run.sh p_ub7 60 24 $R $A 2>/dev/null
echo "PROMPT DONE $(date +%T)"
B=$HOME/build/moe_stream_ds41/llama.cpp/build/bin
M=$HOME/models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
O=$HOME/tmp/moe_stream_mac/quality; mkdir -p $O
T=$HOME/tmp/moe_stream_mac/texts/text_code.txt
COMMON=(-m $M -f $T -ngl 99 -c 512 -b 512 -ub 1 -fa on --chunks 2 --no-warmup --moe-stream-cache 60s --moe-stream-io-threads 8)
q() { local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "== $name $(date +%T)"; env $R $A "${envs[@]}" $B/llama-perplexity "${COMMON[@]}" "$@" > $O/$name.log 2>&1; echo "   exit $?"
  grep -E "Mean    KLD|Same top p|Final estimate|Mean PPL\(Q\)/PPL\(base\)|Mean ln\(PPL" $O/$name.log | cut -c1-150 | sed 's/^/   /'; }
q exact -- --kl-divergence-base $O/exact.bin
q exact_again -- --kl-divergence-base $O/exact.bin --kl-divergence
q lean05 LLAMA_MOE_STREAM_ROUTE_LEAN=0.5 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=0.25 -- --kl-divergence-base $O/exact.bin --kl-divergence
q lean1 LLAMA_MOE_STREAM_ROUTE_LEAN=1 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=1 -- --kl-divergence-base $O/exact.bin --kl-divergence
q lean2 LLAMA_MOE_STREAM_ROUTE_LEAN=2 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=2 -- --kl-divergence-base $O/exact.bin --kl-divergence
echo "MORE DONE $(date +%T)"
