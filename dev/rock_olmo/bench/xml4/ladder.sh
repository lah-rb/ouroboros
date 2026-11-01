#!/bin/bash
# The ladder (operator 2026-11-01: "I noticed in the demo that the model almost never chooses 2. Can you run a set where the
# correct count is given to the model? I want to try to separate the performance of the steps"): probe_steps --ladder on the
# demo's own sets -- the unfloored xml4 mixture / sortmix / realmix sets (<= 8-band mixtures, where the count says 1) -- for the
# four demo models. Three rungs a model: nothing given, the count given, the count and the fills given (only the lookups the
# model's). Outputs bench/xml4/ladder_<label>.jsonl and report_ladder.md; logs ~/tmp/ladder.log, ~/tmp/ladder_<label>.log.
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
RO=/home/lah-rb/models/rock-olmo
V7=$(./.venv/bin/python -c "import corpus_xml4 as x4; print(x4.V7)")
LOG=/home/lah-rb/tmp/ladder.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
one() {  # label path device [--raw-libs]
    ./.venv/bin/python -u probe_steps.py --model "$2" --label "$1" --device "$3" --sets mixture,sortmix,realmix --ladder $4 \
        --realmix "$V7/stage2yb/real_multiphase.json" --out "bench/xml4/ladder_$1.jsonl" > "/home/lah-rb/tmp/ladder_$1.log" 2>&1 \
        && say "$1 done" || say "$1 FAILED (see ~/tmp/ladder_$1.log)"
}
say "START pid $$  V7 $V7"
( one p28b-s2a "$RO/p28b-c7-xml5-r46-s2a/final" cuda:0; one p27b "$RO/p27b-c7-xml4-r44-s2a/final" cuda:0 ) &
( one p28-s2a "$RO/p28-c7-xml5-r45-s2a/final" cuda:1; one p26f "$RO/p26f-c7-xml4-r42-s2a/final" cuda:1 --raw-libs ) &
wait
./.venv/bin/python probe_steps.py --report bench/xml4/ladder_p28b-s2a.jsonl bench/xml4/ladder_p28-s2a.jsonl bench/xml4/ladder_p27b.jsonl bench/xml4/ladder_p26f.jsonl \
    > bench/xml4/report_ladder.md 2>> "$LOG" && say "report: bench/xml4/report_ladder.md" || say "report FAILED"
say "ALL DONE"
