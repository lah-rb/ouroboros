#!/bin/bash
# What split_gate.sh needs beside the tree, made once a build (M7 in llmvp/configs/reference.yaml): the drivers, linked to the tree's own
# libraries, and for part ab the small gate model's placement and the experts its CPU mock holds. CPU only.
#
#   gate_inputs.sh <tree> [gate model.gguf]      the tree has build/ (CUDA) and build-cpu/; the model is rung4.py's GATE_MODEL,
#                                                Qwen3-30B-A3B with MXFP4 experts (gpt-oss-20b until 2026-12-26: rung4.py, step_4a)
#
# They go where the gate's windows look: $ROOT/rung4 and $ROOT/split_follow/cards (ROOT: ~/tmp/rig_mac_split_20261222). The drivers are always made again;
# an input that is there is kept.
set -eu
cd "$(dirname "$0")"
T=${1:?the streaming tree}
MODEL=${2:-${SINGLE_COPY_TESTS:-/mnt/rockolmo2/single_copy_test}/qwen3/src/qwen3-30b-a3b-MXFP4-00001-of-00006.gguf}
ROOT=${ROOT:-$HOME/tmp/rig_mac_split_20261222}
PY=${PY:-$HOME/Repos/ouroboros/llmvp/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=
A=$ROOT/rung4 B=$ROOT/split_follow/cards
mkdir -p "$A/bin" "$A/inputs" "$B/bin" "$B/inputs"
for x in cpu:build-cpu cuda:build; do
    L=$T/${x#*:}/bin
    g++ -w -O2 -std=c++17 -DRUNG3_SPLIT "-I$T/include" "-I$T/ggml/include" "-I$T/src" rung3_driver.cpp "-L$L" -lllama -lggml -lggml-base \
        "-Wl,-rpath,$L" -Wl,--allow-shlib-undefined -o "$A/bin/driver-${x%%:*}"
    cp "$A/bin/driver-${x%%:*}" "$B/bin/"
done
P=$A/inputs/qwen3.split-600m.json E=$A/inputs/qwen3.experts.npz
if [ ! -e "$P" ]; then
    printf 'You are a mineralogist. A white mineral effervesces in dilute acid and shows strong Raman bands at 1086, 712, 282 and 155 cm-1. Which is it, and why?' > "$A/inputs/qwen3.txt"
    # its micro-batches are planned in waves, which 16 slots for 8 experts a token hold only without parking slots
    LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_LOG_ROUTING=$A/inputs/qwen3_routing.bin "$A/bin/driver-cpu" --model "$MODEL" --text "$A/inputs/qwen3.txt" --slots 16 --read-one --predict 256 --out "$A/inputs/qwen3_run"
    "$PY" placement.py --model "$MODEL" --log "$A/inputs/qwen3_routing.bin" --budget-mib 600 --slots 8 --out "$P"
fi
[ -e "$E" ] || "$PY" mock_experts.py --model "$MODEL" --placement "$P" --out "$E"
for f in "$P" "$E"; do [ -e "$B/inputs/${f##*/}" ] || ln "$f" "$B/inputs/" 2>/dev/null || cp "$f" "$B/inputs/"; done
ls -la "$A/bin" "$A/inputs"
