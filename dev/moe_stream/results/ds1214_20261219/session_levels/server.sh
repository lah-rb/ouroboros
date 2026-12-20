#!/bin/bash
# Gate C: boot the worktree's server on the lean 1 variant with the test bundle (a config variant written here,
# not tracked), run session_levels.py, stop the server, restore the worktree's active config.  $1 = out name
. /home/lah-rb/tmp/ds41_1214_20261219/gates/common.sh
V=deepseek-v4.1-flash-1214-lean1-tailtest
cat > configs/deepseek-v4.1-flash-1214/$V.yaml <<'YAML'
# NOT TRACKED: the lean 1 variant on the test bundle with the tail copy (2026-12-19, the session-level gate).
extends: deepseek-v4.1-flash-1214-lean1
model:
  name: "deepseek-v4.1-flash-1214-lean1-tailtest"
  ouro_bundle: moe-stream-ds41-tail_test
YAML
mkdir -p logs data
KEEP=$(cat active_config.txt 2>/dev/null)   # empty in a worktree: the file is not tracked
say "booting $V from the worktree (active config was $KEEP)"
echo $V > active_config.txt
$PY llmvp.py --backend > $G/boot_$1.log 2>&1
say "   boot: $(tail -1 $G/boot_$1.log | cut -c1-160)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
grep -a "Head effort\|turn checkpoints\|n_seq_max  \|restricted memory profile\|bundle" logs/llmvp_server.log | tail -6 | cut -c1-330
$PY -u $G/session_levels.py $G/$1.json 2>&1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
grep -a "reasoning head\|head read\|THINKING LOST\|scrubbed\|Traceback\|ERROR" logs/llmvp_server.log | tail -30 | cut -c1-260
cp logs/llmvp_server.log $G/server_$1.log
$PY llmvp.py --stop 2>&1 | tail -1
if [ -n "$KEEP" ]; then echo "$KEEP" > active_config.txt; else mv active_config.txt $G/active_config_$1.was; fi
say "active config restored: ${KEEP:-(none: the file is set aside)}"
say "SERVER DONE"
