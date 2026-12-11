#!/bin/bash
# After the lock on the two-card backend's split-state cache (tree 270bef8c9, bundle moe-stream-ds41 rebuilt
# 2026-12-11 01:40): the gate and the cross-tree logits again, the speed arms on the fixed bundle, then the boot
# hunt that crashed 2 of 37 times before the fix (lean 0.5, boot only, under gdb, 8 busy loops beside it).
cd "$(dirname "$0")"; D=$PWD
REPO=/home/lah-rb/Repos/ouroboros
OLD=/home/lah-rb/build/moe_stream/llama.cpp
NEW=/home/lah-rb/build/moe_stream_ds41/llama.cpp
M=/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
T=$REPO/dev/moe_stream/results/lean_quality_texts_20261129/wikitext2_test_head.txt
say() { echo "$(date +%T) $*"; }

say "A: stream gate, fixed tree"
cd $REPO/llmvp
.venv/bin/python llmvp.py --stream-gate --n 128 --tree $NEW --bundle moe-stream-ds41 --out $D/stream_gate_new_fixed.json > $D/stream_gate_new_fixed.log 2>&1
say "  rc=$? identical=$(python3 -c "import json;print(json.load(open('$D/stream_gate_new_fixed.json')).get('identical'))" 2>/dev/null)"

say "B: the fixed tree's logits against the old tree's base (was KLD 0.006389, same top 96.471)"
cd $D
(
export LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
export LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=96 LLAMA_MOE_STREAM_STATS_AT_EXIT=1
export LLAMA_MOE_STREAM_PACKED=/mnt/stream/mimo-v2.6-pro-rl-pack3 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1
export LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_HINT_TOPK=1 GGML_META_GRAPH_CACHE=1
export LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
export LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1
P=(-m "$M" -f "$T" -ngl 99 -sm tensor -ts 1,1 -c 512 -b 512 -ub 512 --chunks 2 -fa on --moe-stream-io-threads 8 --moe-stream-direct -lv 4 --moe-stream-cache 15s)
LD_LIBRARY_PATH=$NEW/build/bin timeout 1800 $NEW/build/bin/llama-perplexity "${P[@]}" --kl-divergence-base kld_old_base.bin --kl-divergence > kld_newfixed_vs_old.log 2>&1
say "  exit $? KLD $(grep -E '^Mean +KLD' kld_newfixed_vs_old.log | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' kld_newfixed_vs_old.log | awk '{print $3}') | same top $(grep -E '^Same top p' kld_newfixed_vs_old.log | awk '{print $4, $5, $6}')"
)

say "C: speed on the fixed bundle"
cd $REPO/llmvp
quiet() { local n=0; while ps -eo args | awk '/python.* -m pytest/ && !/awk/ {f=1} END {exit !f}'; do n=$((n+1)); sleep 30; done; [ $n -gt 0 ] && say "  waited $((n*30)) s for a test suite"; }
for r in 1 2; do
  for cfg in mimo-v2.6-pro mimo-v2.6-pro-lean05 mimo-v2.6-pro-lean1; do
    tag=${cfg#mimo-v2.6-pro-}; [ "$tag" = "$cfg" ] && tag=exact; name=speed_${tag}_moe-stream-ds41-fixed_r$r
    quiet
    timeout 3600 .venv/bin/python -u ../dev/moe_stream/mac_port/llmvp_spec.py --config $cfg --bundle moe-stream-ds41 --n 256 \
        --out $D/$name.json > $D/$name.log 2>&1 < /dev/null
    say "  $name rc=$? $(grep -a '^RESULT' $D/$name.log | grep -o '"write_tok_s": [0-9.]*')"
  done
done

say "D: the boot hunt on the fixed bundle (60 boots, lean 0.5, gdb, 8 busy loops)"
pids=(); for i in $(seq 1 8); do (while :; do :; done) & pids+=($!); done
trap 'kill "${pids[@]}" 2>/dev/null' EXIT
crashes=0
for i in $(seq 1 60); do
  log=$D/hunt_fixed_$i.log
  timeout 1500 gdb -q -batch -ex "set pagination off" -ex "set print thread-events off" \
      -ex "handle SIGPIPE SIGUSR1 SIG32 SIG33 SIG34 nostop noprint pass" -ex run \
      -ex "echo \n=== CRASH BACKTRACE ===\n" -ex bt -ex "echo \n=== ALL THREADS ===\n" -ex "thread apply all bt 16" \
      --args .venv/bin/python -u ../dev/moe_stream/mac_port/llmvp_spec.py --config mimo-v2.6-pro-lean05 \
      --bundle moe-stream-ds41 --n 32 --turns 0 --out $D/hunt_fixed_$i.json > $log 2>&1 < /dev/null
  if grep -aq "received signal SIG\(SEGV\|ABRT\|BUS\)" $log; then
    crashes=$((crashes+1)); say "  boot $i CRASH: $(grep -a 'received signal' $log | head -1 | cut -c1-120)"
    [ $crashes -ge 2 ] && break
  else
    say "  boot $i ok ($(grep -a -o 'boot [0-9.]*' $log | tail -1))"; rm -f $log $D/hunt_fixed_$i.json
  fi
done
say "fixed bundle, lean 0.5: $crashes crash(es) in $i boot(s)"
say "POSTFIX DONE"
