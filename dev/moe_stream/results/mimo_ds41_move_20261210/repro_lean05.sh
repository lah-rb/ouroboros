#!/bin/bash
# The lean-0.5 arm on the newer bundle segfaulted once (2026-12-10 23:21, 54 s in, inside libstdc++, address 0x10).
# Run that boot again and again under gdb until it crashes, for a backtrace; then the old bundle the same number of
# times as the control. One short turn a run: the crash came while the persona head was being read.
#   repro_lean05.sh <runs> [bundle ...]
cd "$(dirname "$0")"; D=$PWD
N=${1:-8}; shift; BUNDLES=${*:-"moe-stream-ds41 moe-stream"}
cd /home/lah-rb/Repos/ouroboros/llmvp
say() { echo "$(date +%T) $*"; }
for b in $BUNDLES; do
  crashes=0
  for i in $(seq 1 $N); do
    log=$D/repro_lean05_${b}_$i.log
    say "start $b run $i"
    timeout 1500 gdb -q -batch -ex "set pagination off" -ex "set print thread-events off" \
        -ex "handle SIGPIPE SIGUSR1 SIG32 SIG33 SIG34 nostop noprint pass" -ex run \
        -ex "echo \n=== CRASH BACKTRACE ===\n" -ex bt -ex "echo \n=== ALL THREADS ===\n" -ex "thread apply all bt 16" \
        --args .venv/bin/python -u ../dev/moe_stream/mac_port/llmvp_spec.py --config mimo-v2.6-pro-lean05 --bundle $b \
        --n 32 --turns 1 --out $D/repro_lean05_${b}_$i.json > $log 2>&1 < /dev/null
    if grep -aq "received signal SIG\(SEGV\|ABRT\|BUS\)" $log; then
      crashes=$((crashes+1)); say "  CRASH in run $i: $(grep -a 'received signal' $log | head -1 | cut -c1-120)"
      [ "$b" = moe-stream-ds41 ] && [ $crashes -ge 2 ] && break   # two backtraces are enough
    else
      say "  ok: $(grep -a '^RESULT' $log | cut -c1-110)"
    fi
  done
  say "$b: $crashes crash(es) in $i run(s)"
done
say "REPRO DONE"
