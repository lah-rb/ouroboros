#!/bin/bash
# The whitespace A/B (operator 2026-11-01): probe_whitespace.py on p28b-s2a and p27b, the first fill on gold inputs in three prompt
# forms (terse as trained / one element a line / nested). Outputs bench/xml4/whitespace_<label>.jsonl, report_whitespace.md.
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
RO=/home/lah-rb/models/rock-olmo
LOG=/home/lah-rb/tmp/whitespace.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
one() { ./.venv/bin/python -u probe_whitespace.py --model "$2" --label "$1" --device "$3" > "/home/lah-rb/tmp/whitespace_$1.log" 2>&1 && say "$1 done" || say "$1 FAILED (see ~/tmp/whitespace_$1.log)"; }
say "START pid $$"
one p28b-s2a "$RO/p28b-c7-xml5-r46-s2a/final" cuda:0 &
one p27b "$RO/p27b-c7-xml4-r44-s2a/final" cuda:1 &
wait
./.venv/bin/python probe_whitespace.py --report bench/xml4/whitespace_p28b-s2a.jsonl bench/xml4/whitespace_p27b.jsonl > bench/xml4/report_whitespace.md 2>> "$LOG" && say "report: bench/xml4/report_whitespace.md" || say "report FAILED"
say "ALL DONE"
