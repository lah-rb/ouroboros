#!/bin/bash
# The two-minerals + LIBS readout (operator 2026-11-03: "Can you make a two minerals + LIBS section specifically over the same
# sets?"): probe_slots on the floored mixture sets' raman+libs twins at every two-phase share (probe_steps.build libs_all), seeds
# 1-3 x scale 2, p28c-s2a; the Raman-only rows of the same items are bench/xml6/slots_p28c-s2a_s{1,2,3}.jsonl.
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
M=/home/lah-rb/models/rock-olmo/p28c-c7-xml6-r47-s2a/final
LOG=/home/lah-rb/tmp/libs_twins.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
one() { ./.venv/bin/python -u probe_slots.py --model $M --label p28c-s2a --device $2 --seed $1 --scale 2 --floor --sets mixture --libs-all --subs raman+libs \
          --out bench/xml6/slots_p28c-s2a_libs_s$1.jsonl > /home/lah-rb/tmp/libs_twins_s$1.log 2>&1 && say "seed $1 done" || say "seed $1 FAILED"; }
say "START pid $$"
( one 1 cuda:0; one 3 cuda:0 ) & ( one 2 cuda:1 ) & wait
say "ALL DONE"
