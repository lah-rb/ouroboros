"""The llama.cpp binding seam: the objects LLMVP builds through its binding, ``ouro_llama`` (a C shim per
llama.cpp tree, loaded from a bundle; dev/llama_bindings/PLAN.md). Everything LLMVP takes from the binding --
the Llama class, batches, the sampling classes, the end-of-generation test -- comes from here, which is also the
one place the test suite replaces with fakes (tests/conftest.py, ``ouro_test_binding``).

Two facts live here:

- The bundle is ``model.ouro_bundle``, else $OURO_LLAMA_BUNDLE, else the machine's default, and it is fixed for
  the process at first use: two libggml copies cannot share a process.
- ``model.kv_rows`` reaches llama.cpp through the environment (apply_kv_rows): llama.cpp reads
  LLAMA_KV_ROWS_DISABLE when a context is made and has no parameter for it.

soft_reset rewinds a Llama's ledger and never its native memory: LLMVP owns its sequences explicitly (seq_rm /
seq_cp on named bands), and ``OuroLlama.reset()`` also clears every sequence of the context (every pinned head and
band). A call site that wants native memory cleared says so with an explicit ``memory_clear``, as the vision
pool's release does.
"""

from __future__ import annotations

import functools
import os
import threading
from types import SimpleNamespace
from typing import Any, Callable, MutableMapping, Optional

_lock = threading.Lock()
_bundle_fixed = False
_bundle: Optional[str] = None


def soft_reset(llama: Any) -> None:
    """Rewind a Llama's ledger, never its native memory: n_tokens and the eval
    cursors (where the last decode's output rows start and how many there
    are; OuroLlama.generate samples from them)."""
    llama.n_tokens = 0
    llama._last_eval_output_start = 0
    llama._last_eval_output_count = 0


#: llama.cpp (llama-context.cpp): set, at any value, it drops the per-sequence
#: attention slices of a unified cache for one dense-mask attention.
KV_ROWS_DISABLE = "LLAMA_KV_ROWS_DISABLE"


def apply_kv_rows(
    setting: Optional[bool], environ: Optional[MutableMapping[str, str]] = None
) -> Optional[bool]:
    """Carry ``model.kv_rows`` into the environment llama.cpp reads when it
    makes a context. Call it BEFORE the first context of the process: every
    context made after it (the drafter's too) reads the same switch.

    None leaves the environment as the operator set it. Returns what the next
    context will get: True = per-sequence slices (llama.cpp's default),
    False = one dense-mask attention."""
    env = os.environ if environ is None else environ
    if setting is False:
        env[KV_ROWS_DISABLE] = "1"
    elif setting is True:
        env.pop(KV_ROWS_DISABLE, None)
    return KV_ROWS_DISABLE not in env


def kv_rows_known(lib_dir: "os.PathLike[str] | str | None") -> Optional[bool]:
    """Does the llama.cpp in ``lib_dir`` (a bundle's lib/) read the kv_rows
    switch? A tree older than kv_rows ignores the switch silently (fork-b11372,
    the box's default bundle until 2026-12-26), and ``model.kv_rows: false``
    then does nothing."""
    return switch_known(lib_dir, KV_ROWS_DISABLE)


def switch_known(
    lib_dir: "os.PathLike[str] | str | None", switch: str
) -> Optional[bool]:
    """Does the llama.cpp in ``lib_dir`` (a bundle's lib/) name the environment
    variable ``switch``? True / False from its libllama, None when that cannot
    be told (no directory, no library). One that does not ignores it silently."""
    if not lib_dir:
        return None
    try:
        from pathlib import Path

        libs = [
            p
            for p in Path(lib_dir).iterdir()
            if p.name.startswith("libllama.") and p.is_file() and not p.is_symlink()
        ]
        if not libs:
            return None
        needle = switch.encode()
        return any(needle in p.read_bytes() for p in libs)
    except OSError:
        return None


def bundle_lib_dir() -> Optional[str]:
    """lib/ of the ouro_llama bundle this process serves on, or None (no bundle
    resolved)."""
    try:
        _fix_bundle()
        import ouro_llama

        return str(ouro_llama.resolve_bundle(_bundle) / "lib")
    except Exception:  # noqa: BLE001 -- advisory
        return None


# ---- the process's bundle -----------------------------------------------------------------------------------------


def _configured() -> Optional[str]:
    """The config's ``model.ouro_bundle`` (None: no config yet, or none named)."""
    try:
        from core.config import get_config

        return get_config().model.ouro_bundle
    except Exception:  # no config yet (unit tests)
        return None


def _set_cuda_environment() -> None:
    """The installed config's variables that CUDA reads once, as the bundle is loaded."""
    try:
        from core.config import get_config

        model = get_config().model
    except Exception:  # no config yet (unit tests)
        return
    from inference.load_options import cuda_environment

    os.environ.update(cuda_environment(model))


def _fix_bundle() -> None:
    """On first use, fix the process's bundle from the config installed then (model.ouro_bundle)."""
    global _bundle_fixed, _bundle
    with _lock:
        if not _bundle_fixed:
            _bundle, _bundle_fixed = _configured(), True
            _set_cuda_environment()


def ouro_module():
    """ouro_llama with the process's bundle loaded (model.ouro_bundle, else $OURO_LLAMA_BUNDLE, else the machine's
    default bundle); the first call fixes the bundle."""
    _fix_bundle()
    import ouro_llama

    ouro_llama.load(_bundle)
    return ouro_llama


def _reset_for_tests() -> None:
    global _bundle_fixed, _bundle
    with _lock:
        _bundle_fixed, _bundle = False, None


# ---- what LLMVP builds through the binding ---------------------------------------------------------------------


def llama_class() -> Callable[..., Any]:
    """OuroLlama (ouro_llama/compat.py: a model, its context and the token ledger), bound to the process's
    bundle."""
    ouro_module()
    from ouro_llama.compat import OuroLlama

    return functools.partial(OuroLlama, bundle=_bundle)


def mtmd_class() -> Callable[..., Any]:
    """ouro's Mtmd (a projector context on a loaded model), bound to the process's bundle."""
    ouro_module()
    from ouro_llama import Mtmd

    return Mtmd


def make_batch(n_tokens: int, embd: int, n_seq_max: int) -> Any:
    """ouro's Batch on the process's bundle: the batched engine's token and embedding batches."""
    return ouro_module().Batch(n_tokens, embd, n_seq_max)


def sampling() -> SimpleNamespace:
    """The sampling classes: SamplingParams, SamplingContext, CustomSampler, CommonSamplerType, logit_bias()."""
    ol = ouro_module()
    return SimpleNamespace(
        SamplingParams=ol.SamplingParams,
        SamplingContext=ol.SamplingContext,
        CustomSampler=ol.CustomSampler,
        CommonSamplerType=ol.CommonSamplerType,
        logit_bias=lambda token, bias: ol.LogitBias(int(token), float(bias)),
    )


def is_eog(model: Any, token: int) -> bool:
    """End of generation for this model's vocab (the model is a Llama's ``_model``)."""
    return bool(model.token_is_eog(int(token)))


def fill_embd_batch(
    batch: Any, embd: Any, row: int, take: int, n_embd: int, pos0: int, seq: int
) -> None:
    """Load rows [row, row + take) of a float32 (n_rows x n_embd) buffer into an embedding batch at positions
    pos0.., sequence seq, no logits (one copy in C)."""
    batch.reset()
    import numpy as np

    rows = np.asarray(embd, dtype=np.float32).reshape(-1, n_embd)[row : row + take]
    batch.add_embeddings(rows, list(range(pos0, pos0 + take)), [seq], [False] * take)
