#!/bin/bash
# The lean-0.5 crash on the newer bundle, second hunt: 0 of 8 boots crashed under gdb (repro_lean05.sh), 1 of 2
# without it, and that one died at the start of the persona head's read. So: boot only (--turns 0), many times,
# under gdb, with a few busy loops on the CPU so that the loader's threads do not always win the same races (the
# one crash came while a test suite may have been running beside it).
#   repro2_lean05.sh <runs> [busy loops]
cd "$(dirname "$0")"; D=$PWD
N=${1:-60}; BUSY=${2:-8}
say() { echo "$(date +%T) $*"; }
pids=(); for i in $(seq 1 $BUSY); do (while :; do :; done) & pids+=($!); done
trap 'kill "${pids[@]}" 2>/dev/null' EXIT
cd /home/lah-rb/Repos/ouroboros/llmvp
crashes=0
for i in $(seq 1 $N); do
  log=$D/repro2_ds41_$i.log
  timeout 1500 gdb -q -batch -ex "set pagination off" -ex "set print thread-events off" \
      -ex "handle SIGPIPE SIGUSR1 SIG32 SIG33 SIG34 nostop noprint pass" -ex run \
      -ex "echo \n=== CRASH BACKTRACE ===\n" -ex bt -ex "echo \n=== ALL THREADS ===\n" -ex "thread apply all bt 16" \
      --args .venv/bin/python -u ../dev/moe_stream/mac_port/llmvp_spec.py --config mimo-v2.6-pro-lean05 \
      --bundle moe-stream-ds41 --n 32 --turns 0 --out $D/repro2_ds41_$i.json > $log 2>&1 < /dev/null
  if grep -aq "received signal SIG\(SEGV\|ABRT\|BUS\)" $log; then
    crashes=$((crashes+1)); say "run $i CRASH: $(grep -a 'received signal' $log | head -1 | cut -c1-120)"
    [ $crashes -ge 2 ] && break
  else
    say "run $i ok ($(grep -a -o 'boot [0-9.]*' $log | tail -1))"; rm -f $log  # a clean boot's log is not kept
  fi
done
say "ds41 lean 0.5: $crashes crash(es) in $i boot(s), $BUSY busy loops"
say "REPRO2 DONE"
