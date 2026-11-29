#!/bin/bash
# One run of the best configuration with three perf recordings and a per-thread snapshot beside it (step 17).
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
O=/tmp/claude-1000/-home-lah-rb-Repos-ouroboros/89c0814e-2bf4-43de-a225-ceaa353d642d/scratchpad/perf_20261129_091105   # tmpfs: the recordings stay off the stripe's drives
R=$D/results/perf_20261129_091105
mkdir -p "$O"; cd "$D" || exit 1
mono() { "$P" -c 'import time; print(time.clock_gettime(time.CLOCK_MONOTONIC))'; }
perf record -a -e cycles -F 499 -g -m 32 -k CLOCK_MONOTONIC -o "$O/cpu.data" > "$O/rec_cpu.log" 2>&1 &
P1=$!
sleep 3
echo "window_start $(mono)" > "$R/marks.txt"
"$P" -u stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17 > "$R/window.log" 2>&1 &
W=$!
until LP=$(pgrep -x llama-completio); do sleep 0.2; done
echo "llama_pid $LP" >> "$R/marks.txt"; echo "llama_start $(mono)" >> "$R/marks.txt"
"$P" -u perf_profile.py snap --pid "$LP" --out "$R/snap.jsonl" > "$O/snap.log" 2>&1 &
sleep 110
echo "slice_start $(mono)" >> "$R/marks.txt"
perf record -p "$LP" -e cs -c 1 -g --switch-events -m 32 -k CLOCK_MONOTONIC -o "$O/cs.data" -- sleep 15 > "$O/rec_cs.log" 2>&1 &
P2=$!
perf record -t "$LP" --per-thread -e cycles -F 499 --call-graph dwarf,32768 -m 1024 -k CLOCK_MONOTONIC -o "$O/main.data" -- sleep 15 > "$O/rec_main.log" 2>&1 &
P3=$!
wait $P2 $P3
echo "slice_end $(mono)" >> "$R/marks.txt"
wait $W
echo "window_end $(mono)" >> "$R/marks.txt"
sleep 2
kill -INT $P1; wait $P1
tail -n 2 "$O"/rec_*.log
echo "perf window done $(date +%T)"
