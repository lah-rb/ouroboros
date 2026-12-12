"""What the onboarding gates share: where LLMVP is, which machine this is, the CUDA runtime a worker
needs, the cards' memory, and running a worker process into a log."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

LLMVP = Path(__file__).resolve().parents[1]
REPO = LLMVP.parent
#: The Mac (Metal, one device, unified memory): no CUDA runtime to point a worker at.
MAC = sys.platform == "darwin"
#: The CUDA runtime libraries LLMVP loads (cuBLAS 12.9 here); a colon list where they are split (the 3060 box:
#: ~/cuda-libs/nvidia/cublas/lib:~/cuda-libs/nvidia/cuda_runtime/lib).
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")


def worker_env(**extra: str) -> dict:
    """A worker's environment: this one, with the CUDA runtime on Linux (the bundle's own libraries are found by
    ouro_llama), and ``extra`` over both."""
    env = dict(os.environ)
    if not MAC:
        env["LD_LIBRARY_PATH"] = str(CUDA_LIBS)
    env.update(extra)
    return env


def vram() -> list[int]:
    """Per-card MiB in use (nvidia-smi); empty where there is no nvidia-smi (the Mac)."""
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        return [int(x) for x in q.split()]
    except Exception:  # noqa: BLE001
        return []


def run_worker(cmd: Sequence[str], log: Path, cwd: Path, env: dict) -> int:
    """Run ``cmd`` in ``cwd`` with its stdout and stderr written to ``log``; its exit code."""
    with open(log, "w") as fh:
        r = subprocess.run(
            list(cmd), env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(cwd)
        )
    return r.returncode
