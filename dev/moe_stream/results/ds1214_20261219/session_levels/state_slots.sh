#!/bin/bash
# Gate B: the session-history gate's stream + state arms through the worktree's backend and engine, a session whose
# first turn reads its level's head ($1 = efforts of the three answered turns, e.g. 37,0,37).
. /home/lah-rb/tmp/ds41_1214_20261219/gates/common.sh
say "session-history gate, state arm, efforts $1"
$PY -u llmvp.py --session-history-gate --config deepseek-v4.1-flash-1214 --arms state --efforts $1 \
    --bundle moe-stream-ds41-tail_test --set model.moe_stream_slots=${SLOTS:-29} --set model.n_ctx=16384 --set graphql.max_tokens=16384 \
    --set generation.max_tokens_default=16384 --out $G/state${SLOTS:+_s$SLOTS}_$(echo $1 | tr ',' '_').json 2>&1 | tail -n 60
say "gate exit ${PIPESTATUS[0]}"
say "STATE DONE"
