#!/bin/bash
# The lookahead's own names 1, 2 and 3 layers ahead on the two texts guess_cards.py forces (arms free2, free3): routing_reader on the Mac, no card.
#   free_guesses.sh <mac.sh>        about 2 minutes; refuses beside a running member or reader (the Mac's lock)
set -eu
MAC=${1:?the ssh wrapper to the Mac}
O=$HOME/tmp/rig_mac_split_20261222; D=$O/rung1i; C=$O/split_follow/cards; W=tmp/rig_mac_split_20261222
mkdir -p "$D"
CUDA_VISIBLE_DEVICES='' "$HOME/Repos/ouroboros/llmvp/.venv/bin/python" - "$D" "$C" <<'P'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "Repos/ouroboros/llmvp"))
from ouro_llama import _lib
from ouro_llama.core import Model
D, C = Path(sys.argv[1]), Path(sys.argv[2])
_lib.load("moe-stream-split")
m = Model("/mnt/rockolmo/models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf", {"vocab_only": True})
lines = []
for name, run, stem in (("turn_exact", "follow2", "follow"), ("turn_lean", "lean1", "lean")):
    prompt = list(m.tokenize((C / run / f"{stem}.text.turn.txt").read_bytes(), add_special=True, parse_special=True))
    forced = (C / run / f"{stem}.fixed.turn.0.ids").read_text().split()[:384]
    (D / f"{name}.ids").write_text(" ".join(map(str, [*prompt, *forced])))
    lines.append(f"{name} {name}.ids {len(prompt)}")
    print(name, len(prompt), "+", len(forced), "tokens")
(D / "list.txt").write_text("\n".join(lines) + "\n")
P
tar cf - -C "$D" list.txt turn_exact.ids turn_lean.ids | "$MAC" "mkdir -p ~/$W/p1i/out && cd ~/$W/p1i && tar xf -"
"$MAC" 'bash -s' <<'M'
set -eu
cd ~/tmp/rig_mac_split_20261222/p1i
test ! -e ~/tmp/GPU_LOCK || { echo "the Mac's lock is held: $(cat ~/tmp/GPU_LOCK)"; exit 1; }
rm -f out/*
export LLAMA_MOE_STREAM_READ_CHUNK_KB=1024 LLAMA_MOE_STREAM_READ_THREADS=16 LLAMA_MOE_STREAM_OVERLAP=1
../p1d/routing_reader_all --saliency 0 --router ../p1d/router.bin --model ~/models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf \
    --list list.txt --out out --slots 58 --ub 2048 --ctx 8192 2> read.err &
c=$!
echo "routing_reader pid $c" > ~/tmp/GPU_LOCK
trap 'kill $c 2>/dev/null || true; rm -f ~/tmp/GPU_LOCK' EXIT
wait $c
M
"$MAC" "cd ~/$W/p1i/out && COPYFILE_DISABLE=1 tar cf - *" | tar xf - -C "$D"
ls -la "$D"
