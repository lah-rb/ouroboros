# the context probe's vision rung on qwen3.8-27b, --probe-no-write (vision-v3-remote agent)
cd ~/tmp/vision_v3_remote/wt/llmvp
PY=~/Repos/ouroboros/llmvp/.venv/bin/python
export PYTHONPATH=$PWD
export PYTHONDONTWRITEBYTECODE=1
# the probe finds its rung servers with `pgrep -f api/main.py`: this pgrep lists only its own descendants
export PATH=$HOME/tmp/vision_v3_remote/shim:$PATH
echo "pgrep is $(command -v pgrep)"
echo qwen3.8-27b > active_config.txt   # this worktree's pointer only
ls ~/ouroboros-runs | grep -c . ; ls -d ~/ouroboros-runs/ctx_probe_* 2>/dev/null | tail -2; ls ~/ouroboros-runs/wired_ctxprobe_* 2>/dev/null | tail -2
echo "=== ctxprobe start $(date +%H:%M:%S)"
$PY -u api/main.py --probe-context qwen3.8-27b --probe-no-write > ~/tmp/vision_v3_remote/out/ctxprobe_q38.log 2>&1
echo "=== ctxprobe exit $? $(date +%H:%M:%S)"
cat active_config.txt; echo
git -C ~/tmp/vision_v3_remote/wt status --short | head
echo ALLDONE
