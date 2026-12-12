#!/bin/bash
# Set up the fig_review sidecar venv (deliberately LIGHT — mlx-vlm +
# pillow only; pdf_extract's paddle stack stays in its own venv).
set -euo pipefail
cd "$(dirname "$0")/../tools/fig_review"

if [ ! -d .venv ]; then
    uv venv .venv
fi
uv pip install --python .venv/bin/python -e .
echo "fig_review venv ready: tools/fig_review/.venv"
echo "The default backend is llmvp (the fleet's GraphQL; nothing to pass)."
echo "--vl-backend mlx spawns a private mlx_vlm.server and needs --model: an MLX"
echo "model dir or an HF repo id (auto-downloads to the HF cache)."
