#!/bin/bash
# Gate A, the layout control (a bystander sequence beside the original): every build decoded ONE token a pass, the passes a streamed model repeats bit for bit, so
# old_A against itself must be 0 and check_AA against old_A must be 0 (the tail copy with nothing stale in it).
# $1 = efforts A,B  $2 = out name  $3 = body sizes
. /home/lah-rb/tmp/ds41_1214_20261219/gates/common.sh
say "probe (chunk 1) $1 -> $2 (bundle moe-stream-ds41-tail_test)"
$PY -u ../dev/effort_line/stale_body_probe.py --config deepseek-v4.1-flash-1214 --bundle moe-stream-ds41-tail_test \
    --efforts $1 --hist ${3:-613} --asks 1 --free 0 --steps 32 --chunk 1 --ways bystander,whole_copy,copy_back,check_AA,check_AA_back --out $G/$2.json 2>&1 | grep -a -v "llama_graph_n_input_tensors\|sched_graph_realloc" | tail -n 60
say "probe exit ${PIPESTATUS[0]}"
say "PROBE DONE"
