#!/bin/bash
# MiMo-V2.6-Pro on the box: the old streaming tree (bundle moe-stream, upstream 23deec025 + our patch) against the
# newer one (bundle moe-stream-ds41, upstream e5cd6e34b + the port), before the config moves. 2026-12-10, overnight.
#   A  the stream gate on each tree (ouro over its bundle == its own llama-completion), and the two trees' texts
#   B  cross-tree logits: the old tree's production-environment logits as the base, the new tree against them
#   C  speed through LLMVP's real backend, the same three configs on each bundle, two rounds, interleaved
# Nothing here changes a config. Logs and JSON land beside this script.
cd "$(dirname "$0")"; D=$PWD
REPO=/home/lah-rb/Repos/ouroboros
OLD=/home/lah-rb/build/moe_stream/llama.cpp
NEW=/home/lah-rb/build/moe_stream_ds41/llama.cpp
M=/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
T=$REPO/dev/moe_stream/results/lean_quality_texts_20261129/wikitext2_test_head.txt
say() { echo "$(date +%T) $*"; }

say "A: stream gates"
cd $REPO/llmvp
.venv/bin/python llmvp.py --stream-gate --n 128 --out $D/stream_gate_old.json > $D/stream_gate_old.log 2>&1; say "  old tree rc=$?"
.venv/bin/python llmvp.py --stream-gate --n 128 --tree $NEW --bundle moe-stream-ds41 --out $D/stream_gate_new.json > $D/stream_gate_new.log 2>&1; say "  new tree rc=$?"

say "B: cross-tree logits (2 chunks of 512, the production environment, 15 slots)"
cd $D
export LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
export LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=96 LLAMA_MOE_STREAM_STATS_AT_EXIT=1
export LLAMA_MOE_STREAM_PACKED=/mnt/stream/mimo-v2.6-pro-rl-pack3 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1
export LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_HINT_TOPK=1 GGML_META_GRAPH_CACHE=1
export LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
export LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1
P=(-m "$M" -f "$T" -ngl 99 -sm tensor -ts 1,1 -c 512 -b 512 -ub 512 --chunks 2 -fa on --moe-stream-io-threads 8 --moe-stream-direct -lv 4 --moe-stream-cache 15s)
summ() { say "  $1: exit $2 $(grep -o 'Final estimate: PPL = [0-9.]*' "$1.log") | KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4, $5, $6}')"; }
LD_LIBRARY_PATH=$OLD/build/bin timeout 1800 $OLD/build/bin/llama-perplexity "${P[@]}" --kl-divergence-base kld_old_base.bin > kld_old_base.log 2>&1; summ kld_old_base $?
LD_LIBRARY_PATH=$OLD/build/bin timeout 1800 $OLD/build/bin/llama-perplexity "${P[@]}" --kl-divergence-base kld_old_base.bin --kl-divergence > kld_old_again.log 2>&1; summ kld_old_again $?
LD_LIBRARY_PATH=$NEW/build/bin timeout 1800 $NEW/build/bin/llama-perplexity "${P[@]}" --kl-divergence-base kld_old_base.bin --kl-divergence > kld_new_vs_old.log 2>&1; summ kld_new_vs_old $?
LD_LIBRARY_PATH=$NEW/build/bin timeout 1800 $NEW/build/bin/llama-perplexity "${P[@]}" --kl-divergence-base kld_new_base.bin > kld_new_base.log 2>&1; summ kld_new_base $?
unset $(env | grep -o '^LLAMA_MOE_STREAM_[A-Z_]*' | tr '\n' ' ') GGML_META_PARALLEL_SET GGML_META_GRAPH_CACHE

say "C: speed through LLMVP (3 turns of 256 tokens an arm)"
cd $REPO/llmvp
quiet() {  # a test suite on this machine's CPU would slow the loader: wait it out
  local n=0
  while ps -eo args | awk '/python.* -m pytest/ && !/awk/ {f=1} END {exit !f}'; do n=$((n+1)); sleep 30; done
  [ $n -gt 0 ] && say "  waited $((n*30)) s for a test suite to end"
}
for r in 1 2; do
  for cfg in mimo-v2.6-pro mimo-v2.6-pro-lean05 mimo-v2.6-pro-lean1; do
    for b in moe-stream moe-stream-ds41; do
      tag=${cfg#mimo-v2.6-pro-}; [ "$tag" = "$cfg" ] && tag=exact; name=speed_${tag}_${b}_r$r
      [ -s $D/$name.json ] && { say "  skip $name"; continue; }
      quiet
      say "  start $name (load $(cut -d' ' -f1 /proc/loadavg))"
      timeout 3600 .venv/bin/python -u ../dev/moe_stream/mac_port/llmvp_spec.py --config $cfg --bundle $b --n 256 \
          --out $D/$name.json > $D/$name.log 2>&1 < /dev/null
      say "  done $name rc=$? $(grep -a '^RESULT' $D/$name.log | cut -c1-150)"
    done
  done
done
say "CHAIN DONE"
