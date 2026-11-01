#!/bin/bash
# The composition probe (operator 2026-11-01: "how well it fills the elements tag in the phase wrapper given the species"):
# probe_composition.py on the whole records file (trained 1,666 / val 19 / untouched 100) for p28b-s2a, p28-s2a (xml5: the fact
# row trained) and p27b (xml4: no fact row, the control). Outputs bench/xml5/composition_<label>.jsonl, report_composition.md;
# logs ~/tmp/composition.log, ~/tmp/composition_<label>.log.
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
RO=/home/lah-rb/models/rock-olmo
LOG=/home/lah-rb/tmp/composition.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
one() {  # label path device
    ./.venv/bin/python -u probe_composition.py --model "$2" --label "$1" --device "$3" > "/home/lah-rb/tmp/composition_$1.log" 2>&1 \
        && say "$1 done" || say "$1 FAILED (see ~/tmp/composition_$1.log)"
}
say "START pid $$"
one p28b-s2a "$RO/p28b-c7-xml5-r46-s2a/final" cuda:0 &
( one p28-s2a "$RO/p28-c7-xml5-r45-s2a/final" cuda:1; one p27b "$RO/p27b-c7-xml4-r44-s2a/final" cuda:1 ) &
wait
./.venv/bin/python probe_composition.py --report bench/xml5/composition_p28b-s2a.jsonl bench/xml5/composition_p28-s2a.jsonl bench/xml5/composition_p27b.jsonl \
    > bench/xml5/report_composition.md 2>> "$LOG" && say "report: bench/xml5/report_composition.md" || say "report FAILED"
say "ALL DONE"
