# V3 on the 3060, the four configs as committed at 391a5b68 (vision-v3-remote agent)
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
OVISQ="$(cat $HOME/tmp/vision_v3_remote/ovis_prompt.txt)"
Q2="Transcribe the title, the authors and the abstract of this paper."
TWO="--set resources.max_concurrent_requests=2 --set model.vision_batched_max_streams=2"
run() { name=$1; shift; echo "=== $name start $(date +%H:%M:%S)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  $PY -u ../dev/batched_vision_mrope/probe.py "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
  echo "=== $name exit $? $(date +%H:%M:%S)"; }
run paddle_v3 --config paddle-ocr-vl-3060 --image $PAGE --question "OCR:" --neighbour vision
run ovis_v3 --config ovis-ocr2-3060 $TWO --image $PAGE --question "$OVISQ" --neighbour vision
run qwen35_v3 --config qwen3.5-9b-3060-vl $TWO --image $P1 --question "$Q2"
run gemma_v3 --config gemma-4-12b-3060-vl $TWO --image $P1 --question "$Q2"
echo ALLDONE $(date +%H:%M:%S)
