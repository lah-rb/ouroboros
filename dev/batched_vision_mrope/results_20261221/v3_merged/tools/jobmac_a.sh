# V3 on the Mac, the four qwen3.8-27b configs as committed at 391a5b68 (vision-v3-remote agent)
cd ~/tmp/vision_v3_remote/wt/llmvp
PY=~/Repos/ouroboros/llmvp/.venv/bin/python
export PYTHONPATH=$PWD
export PYTHONDONTWRITEBYTECODE=1
OUT=~/tmp/vision_v3_remote/out
P1=~/tmp/vision_v3_remote/img/doi_10.3390_min11010004__p1.png
Q2="Transcribe the title, the authors and the abstract of this paper."
TWO="--set resources.max_concurrent_requests=2 --set model.vision_batched_max_streams=2"
run() { name=$1; shift; echo "=== $name start $(date +%H:%M:%S)"
  $PY -u ../dev/batched_vision_mrope/probe.py "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
  echo "=== $name exit $? $(date +%H:%M:%S)"; }
# the gate and the neighbour check on the production layout (no spares forced)...
run q38_v3 --config qwen3.8-27b $TWO --image $P1 --question "$Q2" --neighbour vision --only batched,neighbour
run q38b_v3 --config qwen3.8-27b-batched --image $P1 --question "$Q2" --neighbour vision --only batched,neighbour
run q38nt_v3 --config qwen3.8-27b-nothink $TWO --image $P1 --question "$Q2" --neighbour text --only batched,neighbour
run q38v_v3 --config qwen3.8-27b-vision $TWO --image $P1 --question "$Q2" --neighbour vision --only batched,neighbour
# ...and the session check with the spares this keep family does not plan (measurement only)
run q38_sess --config qwen3.8-27b $TWO --image $P1 --question "$Q2" --only session --force-spares
run q38b_sess --config qwen3.8-27b-batched --image $P1 --question "$Q2" --only session --force-spares
run q38nt_sess --config qwen3.8-27b-nothink $TWO --image $P1 --question "$Q2" --only session --force-spares
run q38v_sess --config qwen3.8-27b-vision $TWO --image $P1 --question "$Q2" --only session --force-spares
echo ALLDONE $(date +%H:%M:%S)
