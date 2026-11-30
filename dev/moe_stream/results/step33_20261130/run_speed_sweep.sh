#!/bin/bash
# step 33c / 32b: after the quality sweeps (PID in $1): the speed of every routing lean from 0.5 to 2 by tenths
# (format 3, lookahead lean = routing lean), with exact references; then the 18th slot in a window of its own
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe
cd "$D" || exit 1
B="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=3"
ORDER="$B"
for l in 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0; do ORDER="$ORDER,$B@lean=$l@lalean=$l"; done
ORDER="$ORDER,$B"
"$P" -u stripe_window.py --order "$ORDER" > "$T/window_speed_sweep.log" 2>&1
B18="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=18@pf=2@ua=1@pack=3"
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader -lms 500 > "$T/slots18_vram.csv" 2>&1 &
SM=$!
"$P" -u stripe_window.py --order "$B,$B18,$B18,$B,$B18@lean=0.5@lalean=0.5,$B@lean=0.5@lalean=0.5" > "$T/window_slots18.log" 2>&1
kill -TERM $SM; wait $SM 2>/dev/null
echo "ALL DONE $(date +%T)"
