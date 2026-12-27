#!/usr/bin/env bash
# The card gate of the single-copy pack: bundle moe-stream-split, Qwen3-30B-A3B MXFP4 as a trunk + pack.
#
#   bash dev/moe_stream/single_copy/card_gate.sh
#
# The two test models are under $SINGLE_COPY_TESTS (/mnt/rockolmo2/single_copy_test): qwen3/{src,pack,trunk}, made by
# `llmvp.py --single-copy pack` from a Qwen3-30B-A3B whose experts were requantised to MXFP4, and {src_gate,pack,trunk} of
# gpt-oss-20b, which the packer has refused since (its experts are not halved by two cards). BUNDLE: moe-stream-split.
#
# BOTH CARDS, 89 s on 2026-12-26, allow 10 minutes (seven loads and two refused ones).
# Refuses to start if a card holds more than 2,000 MiB, port 8008 answers, or less than 104 GiB of memory are free (MemFree).
#
# PASS means: (2) every expert the cards decoded from the pack files that are now the only copy is byte for byte the
# original GGUF's; (3, 4) the trunk + pack writes the same 64 greedy tokens as the original GGUF read without any pack,
# in the tree's llama-completion and through ouro_llama on the bundle (llmvp.py --stream-gate --packed); (5) without its
# pack the trunk is refused by name; (6) so is a pack whose halves are not the cards',
# and where the whole GGUF is there too, that is read instead and writes the text it writes without a pack. (0) looks at the
# pack's own cut before anything loads. The settings are the gate's own: MiMo's served streaming environment, tensor split; gpt-oss-20b
# reads its prompt 4 tokens at a time, since its experts have biases (card_gate.py, OLD_UB).
# A FAIL of a text comparison with (2) passing is not a decode fault: read where the two part before blaming the pack.
set -u
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/Repos/ouroboros/llmvp/.venv/bin/python}
O=${OUT:-$HOME/tmp/single_copy_gate}/card_gate_$(date +%Y%m%d_%H%M%S)
export OURO_CUDA_LIBS=${OURO_CUDA_LIBS:-$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib}
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS PYTHONDONTWRITEBYTECODE=1
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || { echo "REFUSED: nvidia-smi does not answer"; exit 2; }
[ "$(wc -l <<<"$used")" -eq 2 ] || { echo "REFUSED: two cards wanted, nvidia-smi lists: $used"; exit 2; }
for m in $used; do [ "$m" -le 2000 ] || { echo "REFUSED: a card holds $m MiB (limit 2000)"; exit 2; }; done
if (exec 3<>/dev/tcp/127.0.0.1/8008) 2>/dev/null; then echo "REFUSED: port 8008 answers"; exit 2; fi
gib=$(( $(awk '/^MemFree/ {print $2}' /proc/meminfo) / 1048576 ))
[ "$gib" -ge 104 ] || { echo "REFUSED: $gib GiB of memory are free, 104 wanted: leg 4 pins the 96 GiB loader cache of MiMo's config, twice in turn (split/drop_cache.py)"; exit 2; }
mkdir -p "$O"; echo "logs: $O"
t0=$(date +%s)
systemd-run --user --scope -q "$PY" -u card_gate.py "$O" 2>&1 | tee "$O/card_gate.log"
rc=${PIPESTATUS[0]}
echo "$(( $(date +%s) - t0 )) s on the cards" | tee -a "$O/card_gate.log"
exit "$rc"
