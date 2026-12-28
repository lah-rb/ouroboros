"""What the onboarding gates share: where LLMVP is, which machine this is, the CUDA runtime a worker
needs, the cards' memory, running a worker process into a log, a split mode as a llama.cpp tool's flags and as
ouro model options, a streamed config's whole run as both (config_run, tool_flags), and a printed flash-attention
setting as ouro's option."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence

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


# ── a streamed config's run, outside the server ──────────────────────────────


class ShapeRefused(SystemExit):
    """A run cannot be the config's, or a tool cannot be told it: said by name, never run in another shape."""


class Run(NamedTuple):
    """How a streamed config's model is loaded: what the server's own translation makes of the config
    (inference/load_options.py), so that a gate's ouro side, its tool (``tool_flags``) and a calibration pass cannot
    be placed differently from each other or from what is served."""

    model: dict  # ouro model options
    context: dict  # ouro context options, one sequence
    env: dict  # the loader's switches, and what CUDA reads as the bundle comes up
    tiers: Any  # inference/moe_tiers.TierPlan, or None


def config_run(config: Any, *, n_ctx: int, n_ubatch: Optional[int] = None) -> Run:
    """The run of ``config`` (a whole Config) with a context of ``n_ctx`` cells, and micro-batches of ``n_ubatch`` in
    place of its own. Exact, on this machine alone: a lean or a split is refused, since neither repeats outside the
    server as it runs in it."""
    from inference.load_options import (
        bundle_environment,
        context_options,
        cuda_environment,
        model_options,
    )
    from inference.moe_tiers import TiersRefused, plan

    m = config.model
    for field, stated, why in (
        ("moe_stream: false", not m.moe_stream, "this runs a streamed model's config"),
        ("moe_stream_split", m.moe_stream_split is not None, "a member would be needed: use the config it extends"),
        ("moe_stream_lean", m.moe_stream_lean is not None, "leaned routing depends on what is loaded: use the exact config"),
        ("kv_overrides", bool(m.kv_overrides), "the tools are not given them"),
    ):  # fmt: skip
        if stated:
            raise ShapeRefused(f"{m.name}: model.{field}: {why}")
    try:
        tiers = plan(m)
    except TiersRefused as exc:
        raise ShapeRefused(str(exc)) from exc
    context = context_options(m, n_threads=config.resources.cpu_threads)
    context["n_ctx"] = int(n_ctx)
    if n_ubatch is not None:
        context["n_batch"] = context["n_ubatch"] = int(n_ubatch)
    return Run(
        model_options(m),
        context,
        {**bundle_environment(m, tiers), **cuda_environment(m)},
        tiers,
    )


_NO_FLAG = object()
#: What a tool does without being told, by ouro's name for it: an option at this value needs no flag.
_UNTOLD_MODEL = {
    "load_mode": "auto", "lazy_mode": "auto", "vocab_only": False, "check_tensors": False, "use_extra_bufts": True,
    "no_host": False, "no_alloc": False, "load_mtp": False,
}  # fmt: skip
_UNTOLD_CONTEXT = {
    "n_seq_max": 1, "n_rs_seq": 0, "n_outputs_max": 0, "n_outputs_max_per_seq": 1, "rope_scaling_type": "unspecified",
    "rope_freq_base": 0.0, "rope_freq_scale": 0.0, "yarn_ext_factor": -1.0, "yarn_attn_factor": 1.0,
    "yarn_beta_fast": 32.0, "yarn_beta_slow": 1.0, "yarn_orig_ctx": 0, "embeddings": False, "offload_kqv": True,
    "no_perf": False,
    "kv_unified": True,  # one sequence: one pool of cells either way
}  # fmt: skip


def tool_flags(run: Run) -> list[str]:
    """``run`` as a llama.cpp tool's flags; its environment is ``run.env``. An option that has neither a flag here nor
    the value a tool takes untold is refused by name."""
    m, c = dict(run.model), dict(run.context)
    layers = m.pop("n_gpu_layers")
    flags = ["-ngl", "99" if layers < 0 else str(layers)]
    split, main_gpu = m.pop("split_mode"), m.pop("main_gpu")
    flags += ["-sm", split]
    if shares := m.pop("tensor_split", None):
        flags += ["-ts", ",".join(f"{x:g}" for x in shares)]
    if split == "none":
        flags += ["-mg", str(main_gpu)]
    if m.pop("moe_stream", False):
        slots = m.pop("moe_stream_slots", None)
        # without a count the tiers' switches in the environment say them
        flags += ["--moe-stream-cache", f"{slots}s"] if slots else ["--moe-stream"]
        if threads := m.pop("moe_stream_io_threads", None):
            flags += ["--moe-stream-io-threads", str(threads)]
        if m.pop("moe_stream_direct", False):
            flags += ["--moe-stream-direct"]
    for key, flag in (("n_ctx", "-c"), ("n_batch", "-b"), ("n_ubatch", "-ub"), ("n_threads", "-t"),
                      ("n_threads_batch", "-tb"), ("flash_attn", "-fa")):  # fmt: skip
        flags += [flag, str(c.pop(key))]
    if c.pop("swa_full", False):
        flags += ["--swa-full"]
    left = [f"model option {k} = {v!r}" for k, v in m.items() if _UNTOLD_MODEL.get(k, _NO_FLAG) != v]  # fmt: skip
    left += [f"context option {k} = {v!r}" for k, v in c.items() if _UNTOLD_CONTEXT.get(k, _NO_FLAG) != v]  # fmt: skip
    if left:
        raise ShapeRefused(f"a llama.cpp tool cannot be told {', '.join(left)}: its run would not be the config's")  # fmt: skip
    # the tools fit what is not stated to the cards' free memory; everything is stated
    return [*flags, "-fit", "off"]
