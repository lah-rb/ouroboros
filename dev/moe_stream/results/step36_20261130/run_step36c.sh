#!/bin/bash
# step 36c: after the code2 repeats (PID in $1): the frozen ablation window of the guessing paths' pieces
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/step36
cd "$D" || exit 1
W="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pack=3@build=hint@lean=1000"
F2="$W@pf=2@ua=1@lalean=1000@env.LLAMA_MOE_STREAM_HINT_ONECOPY=1"
D4="$F2@env.LLAMA_MOE_STREAM_HINT_DIAG=4"; D5="$F2@env.LLAMA_MOE_STREAM_HINT_DIAG=5"; D6="$F2@env.LLAMA_MOE_STREAM_HINT_DIAG=6"
"$P" -u stripe_window.py --order "$W,$F2,$D4,$D5,$D6,$D6,$D5,$D4,$F2,$W" > "$T/window_step36c.log" 2>&1
echo "ALL DONE $(date +%T)"
