"""The reference tool alone on the gate's prompt, with and without its warm-up decode (which fills expert slots
before the prompt is read): does the tool's own text depend on what the slots held?"""
import sys
from pathlib import Path
LLMVP = Path("/home/lah-rb/Repos/ouroboros/llmvp"); sys.path.insert(0, str(LLMVP)); sys.path.insert(0, str(LLMVP / "onboarding"))
import os, subprocess
import stream_gate as g
M = "/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"
a = g.resolve(g.build_parser().parse_args(["--which", "ref", "--model", M, "--packed", "/mnt/stream/deepseek-v4.1-flash-1214-pack3", "--n", "12"]))
env = dict(os.environ, LD_LIBRARY_PATH=str(a.bin_dir), **a.env)
for label, extra in (("with its warm-up (as the gate runs it)", []), ("--no-warmup", ["--no-warmup"])):
    r = subprocess.run(g.tool_cmd(a) + extra, env=env, capture_output=True, text=True, errors="replace", timeout=900)
    print(f"TOOL {label:<40} rc {r.returncode} | {r.stdout[:50]!r}", flush=True)
