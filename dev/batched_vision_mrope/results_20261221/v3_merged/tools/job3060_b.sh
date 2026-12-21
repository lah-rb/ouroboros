# diagnostics where an arm differed, then routing + BUSY (vision-v3-remote agent)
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
run() { name=$1; shift; echo "=== $name start $(date +%H:%M:%S)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  "$@" > $OUT/$name.log 2>&1
  echo "=== $name exit $? $(date +%H:%M:%S)"; }
run paddle_diag $PY -u $D/diag.py --config paddle-ocr-vl-3060 --image $PAGE --question "OCR:" --other-image $P1 --held 8,150,1500 --empty 2 --out $OUT/paddle_diag.json
TWO="--set resources.max_concurrent_requests=2 --set model.vision_batched_max_streams=2"
Q2="Transcribe the title, the authors and the abstract of this paper."
run gemma_v3_b $PY -u ../dev/batched_vision_mrope/probe.py --config gemma-4-12b-3060-vl $TWO --image $P1 --question "$Q2" --other-image $PAGE --only batched --out $OUT/gemma_v3_b.json
run gemma_v3_c $PY -u ../dev/batched_vision_mrope/probe.py --config gemma-4-12b-3060-vl $TWO --image $P1 --question "$Q2" --beside-question "Transcribe all the text on this page." --only batched --out $OUT/gemma_v3_c.json
run gemma_diag $PY -u $D/diag.py --config gemma-4-12b-3060-vl $TWO --image $P1 --question "$Q2" --other-image $PAGE --held 8,150,1500 --empty 1 --out $OUT/gemma_diag.json
run paddle_routing $PY -u $D/routing_busy.py --config paddle-ocr-vl-3060 --image $PAGE --question "OCR:" --out $OUT/paddle_routing.json
echo ALLDONE $(date +%H:%M:%S)
