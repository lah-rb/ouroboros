#!/bin/bash
B=/tmp/claude-1000/-home-lah-rb-Repos-ouroboros/89c0814e-2bf4-43de-a225-ceaa353d642d/scratchpad/glm_bench
M=/home/lah-rb/models/GLM-OCR-GGUF
cd "$B" || exit 1
for f in pages/*.png; do
  n=$(basename "$f" .png)
  [ -s "glm/$n.txt" ] && continue
  s=$(date +%s)
  timeout 900 /home/lah-rb/Repos/llama.cpp/build/bin/llama-mtmd-cli -m $M/GLM-OCR-Q8_0.gguf --mmproj $M/mmproj-GLM-OCR-Q8_0.gguf \
    --image "$f" -p "Text Recognition:" -ngl 0 --no-mmproj-offload -t 16 --temp 0 -n 6000 -c 12288 2>"glm/$n.err" > "glm/$n.txt.part"
  mv "glm/$n.txt.part" "glm/$n.txt"
  echo "$n $(( $(date +%s) - s ))s $(wc -c < glm/$n.txt) bytes"
done
echo ALLDONE
