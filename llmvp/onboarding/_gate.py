"""What the onboarding gates share: where LLMVP is, which machine this is, the CUDA runtime a worker
needs, the cards' memory, running a worker process into a log, a split mode as a llama.cpp tool's flags and as
ouro model options, and a printed flash-attention setting as ouro's option."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

LLMVP = Path(__file__).resolve().parents[1]
REPO = LLMVP.parent
#: The interpreter every gate's worker runs on: the one running the gate. A gate starts as
#: `.venv/bin/python llmvp.py --<gate>` and has imported LLMVP's packages already, so its worker can too.
PYTHON = sys.executable
#: The Mac (Metal, one device, unified memory): no CUDA runtime to point a worker at.
MAC = sys.platform == "darwin"
#: The CUDA runtime libraries LLMVP loads (cuBLAS 12.9 here); a colon list where they are split (the 3060 box:
#: ~/cuda-libs/nvidia/cublas/lib:~/cuda-libs/nvidia/cuda_runtime/lib).
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")


#: llama.cpp's printed names for a context's flash-attention setting (llama_flash_attn_type_name: the
#: `llama_context: flash_attn = ...` line) -> ouro's flash_attn option, auto | on | off (ouro_llama.h).
FLASH_ATTN_PRINTED = {"auto": "auto", "enabled": "on", "disabled": "off"}


def flash_attn_option(printed: str) -> str:
    """ouro's flash_attn option for the setting a llama.cpp tool printed; a name llama.cpp does not print is
    refused (never passed on for the shim to guess)."""
    try:
        return FLASH_ATTN_PRINTED[printed]
    except KeyError:
        raise ValueError(
            f"flash_attn {printed!r}: llama.cpp prints one of {sorted(FLASH_ATTN_PRINTED)}"
        ) from None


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
    """Run ``cmd`` in ``cwd`` with its stdout and stderr written to ``log``; its exit code. A line there that says the
    bundle's attention is unproven (inference/attention_record.py) is shown here too: the gate's reader must see it.
    """
    with open(log, "w") as fh:
        r = subprocess.run(
            list(cmd), env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(cwd)
        )
    from inference.attention_record import notices

    for line in notices(Path(log).read_text(errors="replace")):
        print(line, flush=True)
    return r.returncode


def split_flags(
    split: Optional[str],
    *,
    tensor_split: Optional[Sequence[float]] = None,
    main_gpu: Optional[int] = None,
) -> list[str]:
    """A llama.cpp tool's placement flags for a split mode as a config names it ("none" | "layer" | "tensor"; None
    passes none): tensor proportions default to one share a card of two, and a pinned card goes with "none".
    """
    if split is None:
        return []
    flags = ["-sm", split]
    if split == "tensor":
        flags += ["-ts", ",".join(f"{float(x):g}" for x in (tensor_split or (1, 1)))]
    elif split == "none" and main_gpu is not None:
        flags += ["-mg", str(main_gpu)]
    return flags


def split_options(
    split: Optional[str],
    *,
    tensor_split: Optional[Sequence[float]] = None,
    main_gpu: Optional[int] = None,
) -> dict:
    """The same split as ouro model options."""
    if split is None:
        return {}
    options: dict = {"split_mode": split}
    if split == "tensor":
        options["tensor_split"] = [float(x) for x in (tensor_split or (1, 1))]
    elif split == "none" and main_gpu is not None:
        options["main_gpu"] = int(main_gpu)
    return options
