#!/bin/bash
# Gate A: the tree's tail copy on DeepSeek-V4.1-Flash-1214, EXACT config, raw context ops (stale_body_probe.py).
# check_AA must equal old_A (max |delta| 0): the copy with nothing stale in it. stale_body against exact_B and
# noise_B is what the splice costs; the free runs say whether the level takes.  $1 = efforts A,B  $2 = out name
. /home/lah-rb/tmp/ds41_1214_20261219/gates/common.sh
say "probe $1 -> $2 (bundle moe-stream-ds41-tail_test)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
$PY -u ../dev/effort_line/stale_body_probe.py --config deepseek-v4.1-flash-1214 --bundle moe-stream-ds41-tail_test \
    --efforts $1 --hist ${3:-100,600,2000} --asks ${4:-2} --free ${5:-1500} --steps 64 --out $G/$2.json 2>&1 | tail -n 80
say "probe exit ${PIPESTATUS[0]}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
say "PROBE DONE"
