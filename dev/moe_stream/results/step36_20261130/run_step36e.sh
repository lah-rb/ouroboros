#!/bin/bash
# step 36e: the argsort with shared keys against the old kernel (GGML_CUDA_ARGSORT_GLOBAL_KEYS=1), A B B A in pairs
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/step36
cd "$D" || exit 1
O="@env.GGML_CUDA_ARGSORT_GLOBAL_KEYS=1"; C="@env.LLAMA_MOE_STREAM_HINT_ONECOPY=1"
W="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pack=3@build=hint"
F0="$W@lean=1000"; F2="$W@lean=1000@pf=2@ua=1@lalean=1000$C"; E2="$W@pf=2@ua=1$C"; L2="$E2@lean=1@lalean=1"
"$P" -u stripe_window.py --order "$F0$O,$F0,$F0,$F0$O,$F2$O,$F2,$F2,$F2$O,$E2$O,$E2,$E2,$E2$O,$L2$O,$L2,$L2,$L2$O" > "$T/window_step36e.log" 2>&1
echo "ALL DONE $(date +%T)"
