#!/bin/bash
# step 32: the speed ceiling (experts frozen on the cards after the first token) and the cards' free memory
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe
cd "$D" || exit 1
STAMP=$(date +%Y%m%d_%H%M%S)
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -lms 500 > "$T/frozen_vram_$STAMP.csv" 2>&1 &
SM=$!
B="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17"
"$P" -u stripe_window.py --order "$B@pf=2@ua=1@pack=3,$B@lean=1000,$B@lean=1000@pack=3,$B@pf=2@ua=1@pack=3@lean=1000@lalean=1000" > "$T/window_frozen_$STAMP.log" 2>&1
kill -TERM $SM; wait $SM 2>/dev/null
echo "$STAMP" > "$T/frozen_window.stamp"
echo "frozen window done $(date +%T)"
