#!/bin/bash
# The tree's own tests of a lean changed on a loaded model (tools/split-member/test-moe-lean.cpp), on the CPU: one machine, then a split
# whose member is this build's split-member on the loopback. About 2 minutes and 3 GB. No card, no server.
#
#   cpu_test.sh <tree> [model.gguf] [placement.json]
set -eu
export CUDA_VISIBLE_DEVICES=
T=${1:?the streaming tree}/build-cpu/bin
MODEL=${2:-$HOME/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf}
PLACEMENT=${3:-$HOME/tmp/rig_mac_split_20261222/merged2/olmoe/placement.json}
PORT=${PORT:-47833} CPUS=${CPUS:-16-31} W=$(mktemp -d)
"$T/test-moe-slots" 2> /dev/null
taskset -c "$CPUS" "$T/test-moe-lean" --model "$MODEL" --slots 24
taskset -c "$CPUS" "$T/split-member" --model "$MODEL" --placement "$PLACEMENT" --rig "127.0.0.1:$PORT" --address 127.0.0.1 \
    --refuse-if-port 0 --margin-mib 0 --device CPU > "$W/member.log" 2>&1 &
MEMBER=$!
trap 'kill "$MEMBER" 2> /dev/null || true' EXIT
for _ in $(seq 100); do grep -q LOADED "$W/member.log" && break; sleep 0.1; done
taskset -c "$CPUS" "$T/test-moe-lean" --model "$MODEL" --slots 24 --placement "$PLACEMENT" --member "127.0.0.1:$PORT" || { tail -5 "$W/member.log"; exit 1; }
