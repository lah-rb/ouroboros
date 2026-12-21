# the head varied (paddle): the default persona head from 2,047 cells to a one-line file (measurement only)
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
export PYTHONDONTWRITEBYTECODE=1
cd $HOME/ouroboros-wt-v3remote/llmvp
export PYTHONPATH=$PWD
PY=$HOME/ouroboros/llmvp/.venv/bin/python
OUT=$HOME/tmp/vision_v3_remote/out
IMG=$HOME/tmp/vision_v3_remote/img
PAGE=$IMG/doi_10.1016_j.microc.2019.03.077__p4.png
P1=$IMG/doi_10.3390_min11010004__p1.png
D=$HOME/tmp/vision_v3_remote
echo "You read document pages." > $D/tiny_head.md
HEAD="--set prompt.persona_file=$D/tiny_head.md --set knowledge.tokens_bin=./data/paddle-v3tinyhead.tokens.bin"
run() { name=$1; shift; echo "=== $name start $(date +%H:%M:%S)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  "$@" > $OUT/$name.log 2>&1
  echo "=== $name exit $? $(date +%H:%M:%S)"; }
run paddle_v3_tinyhead $PY -u ../dev/batched_vision_mrope/probe.py --config paddle-ocr-vl-3060 $HEAD --image $PAGE --question "OCR:" --only batched --out $OUT/paddle_v3_tinyhead.json
run paddle_diag_tinyhead $PY -u $D/diag.py --config paddle-ocr-vl-3060 $HEAD --image $PAGE --question "OCR:" --other-image $P1 --held 8,150,1500 --empty 2 --no-text-control --out $OUT/paddle_diag_tinyhead.json
run paddle_routing2 $PY -u $D/routing_busy.py --config paddle-ocr-vl-3060 --image $PAGE --question "OCR:" --session-ttl 900 --out $OUT/paddle_routing2.json
echo ALLDONE $(date +%H:%M:%S)
