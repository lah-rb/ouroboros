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

#: The eval cursors that go with the ledger: where the last decode's output
#: rows start and how many there are (OuroLlama.generate samples from them).
_CURSORS = (
    ("_last_eval_output_start", 0),
    ("_last_eval_output_count", 0),
)


def soft_reset(llama: Any) -> None:
    """Rewind a Llama's ledger (n_tokens and the eval cursors), never its
    native memory."""
    llama.n_tokens = 0
    for attr, value in _CURSORS:
        if hasattr(llama, attr):
            setattr(llama, attr, value)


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
    switch? True / False from its libllama, None when that cannot be told (no
    directory, no library). A tree older than kv_rows ignores the switch
    silently (fork-b11372, the box's default bundle until it is bumped), and
    ``model.kv_rows: false`` then does nothing."""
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
        needle = KV_ROWS_DISABLE.encode()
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


def _fix_bundle() -> None:
    """On first use, fix the process's bundle from the config installed then (model.ouro_bundle)."""
    global _bundle_fixed, _bundle
    with _lock:
        if not _bundle_fixed:
            _bundle, _bundle_fixed = _configured(), True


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
    """ouro's compat Llama, bound to the process's bundle."""
    ouro_module()
    from ouro_llama.compat import OuroLlama

    return functools.partial(OuroLlama, bundle=_bundle)


def compat_classes() -> SimpleNamespace:
    """ouro's compat Model, Context and Batch, bound to the process's bundle: what the DFlash drafter builds its
    own model and context from."""
    ouro_module()
    from ouro_llama.compat import CompatBatch, CompatContext, CompatModel

    return SimpleNamespace(Model=CompatModel, Context=CompatContext, Batch=CompatBatch)


def mtmd_class() -> Callable[..., Any]:
    """ouro's Mtmd (a projector context on a loaded model), bound to the process's bundle."""
    ouro_module()
    from ouro_llama import Mtmd

    return Mtmd


def make_batch(n_tokens: int, embd: int, n_seq_max: int) -> Any:
    ouro_module()
    from ouro_llama.compat import CompatBatch

    return CompatBatch(n_tokens=n_tokens, embd=embd, n_seq_max=n_seq_max)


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


def ggml_lib() -> Any:
    """A loaded library handle that resolves libggml's backend symbols (device enumeration)."""
    return ouro_module().loaded().llama_lib


def fill_embd_batch(
    batch: Any, embd: Any, row: int, take: int, n_embd: int, pos0: int, seq: int
) -> None:
    """Load rows [row, row + take) of a float32 (n_rows x n_embd) buffer into an embedding batch at positions
    pos0.., sequence seq, no logits (one copy in C)."""
    batch.reset()
    import numpy as np

    rows = np.asarray(embd, dtype=np.float32).reshape(-1, n_embd)[row : row + take]
    batch.add_embeddings(rows, list(range(pos0, pos0 + take)), [seq], [False] * take)
