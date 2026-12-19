#!/bin/bash
# DeepSeek-V4.1-Flash-1214 on the rig (2026-12-18): the serving point with the turn checkpoint's spare stream.
# 31 slots at 114,688 (1017's point, before spares existed) ran card 0 out of memory at boot or inside a turn
# (gpu2/). $1 = the slot count to measure. TIMING: no suites while it runs. Waits for the floor run to end.
N=$1
D=/home/lah-rb/tmp/ds41_1214_20261218/gpu3_s$N
export PATH=/usr/local/bin:/usr/bin:/bin
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
while systemctl --user is-active -q ds1214-floor2; do sleep 10; done
mkdir -p $D
cd /home/lah-rb/Repos/ouroboros/llmvp
say() { echo "$(date +%T) $*"; }
for arm in "exact512 512" "exact 1024" "lean05 1024 --lean 0.5" "lean1 1024 --lean 1"; do
  set -- $arm; name=$1; n=$2; shift 2
  say "S6 sweep point at $N slots, $name ($n tokens)"
  .venv/bin/python -u llmvp.py --slot-sweep --config deepseek-v4.1-flash-1214 --slots $N --ctx 114688 --effort 75 --gen-tokens $n "$@" --out $D/sweep_$name > $D/sweep_$name.log 2>&1
  rc=$?
  say "   exit $rc $(tail -1 $D/sweep_$name.log | cut -c1-200) $(grep -o 'RESULT {.*' $D/sweep_$name/*.log 2>/dev/null | tail -1 | cut -c1-1200)"
  if grep -q "FAILED rc=" $D/sweep_$name.log; then say "   stopping: this slot count does not hold"; break; fi
done
say "DS1214 GPU CHAIN 3 ($N slots) DONE"
