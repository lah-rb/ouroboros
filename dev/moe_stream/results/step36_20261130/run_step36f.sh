#!/bin/bash
# step 36f: the lookahead's top-k (LLAMA_MOE_STREAM_HINT_TOPK=1) against its argsort, A B B A in pairs, all with one copy
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/step36
cd "$D" || exit 1
N="@env.LLAMA_MOE_STREAM_HINT_TOPK=1"; C="@env.LLAMA_MOE_STREAM_HINT_ONECOPY=1"
W="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pack=3@build=hint"
F0="$W@lean=1000"; F2="$W@lean=1000@pf=2@ua=1@lalean=1000$C"; E2="$W@pf=2@ua=1$C"; L2="$E2@lean=1@lalean=1"
"$P" -u stripe_window.py --order "$F0,$F2,$F2$N,$F2$N,$F2,$E2,$E2$N,$E2$N,$E2,$L2,$L2$N,$L2$N,$L2,$F0" > "$T/window_step36f.log" 2>&1
echo "ALL DONE $(date +%T)"
