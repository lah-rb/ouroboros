#!/bin/bash
# The attention-spectral diagnostic (operator 2026-11-01 "Proceed with the diagnostic"; ICC Table 6): probe_attention_spectral.py on
# p28b-s2a (the subject), p27b (xml4) and p27b-s1 (the stage-1 end, before any sort training), every two-phase sample of the
# unfloored xml4 mixture / sortmix sets, the fill and count prompts. Outputs bench/xml4/attention_spectral_<label>.jsonl, report.
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
RO=/home/lah-rb/models/rock-olmo
LOG=/home/lah-rb/tmp/attention_spectral.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
one() { ./.venv/bin/python -u probe_attention_spectral.py --model "$2" --label "$1" --device "$3" > "/home/lah-rb/tmp/attention_spectral_$1.log" 2>&1 && say "$1 done" || say "$1 FAILED (see ~/tmp/attention_spectral_$1.log)"; }
say "START pid $$"
one p28b-s2a "$RO/p28b-c7-xml5-r46-s2a/final" cuda:0 &
( one p27b "$RO/p27b-c7-xml4-r44-s2a/final" cuda:1; one p27b-s1 "$RO/p27b-c7-xml4-r44-s1/final" cuda:1 ) &
wait
./.venv/bin/python probe_attention_spectral.py --report bench/xml4/attention_spectral_p28b-s2a.jsonl bench/xml4/attention_spectral_p27b.jsonl bench/xml4/attention_spectral_p27b-s1.jsonl \
    > bench/xml4/report_attention_spectral.md 2>> "$LOG" && say "report: bench/xml4/report_attention_spectral.md" || say "report FAILED"
say "ALL DONE"
