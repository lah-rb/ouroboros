"""The llama.cpp binding seam: the objects LLMVP builds through its binding, ``ouro_llama``.

``ouro_llama`` (dev/llama_bindings/PLAN.md, 2026-12-01) is LLMVP's own binding: a C shim per llama.cpp tree, loaded
from a bundle. It is the only one since 2026-12-11, when the JamePeng llama-cpp-python fork LLMVP ran on before was
removed (dev/llama_bindings/RESULTS.md); a config naming it is refused at load (core/config.py). The bundle is
``model.ouro_bundle``, else $OURO_LLAMA_BUNDLE, else the machine's default, and it is fixed for the process at first
use: two libggml copies cannot share a process. Everything LLMVP takes from the binding -- batches, the sampling
classes, the end-of-generation test, a few model queries -- comes from here.

soft_reset -- ``Llama.reset()`` CHANGED MEANING in fork 0.4.0 (upstream e40b507, 2026-09-17 "align generation and
embedding state cleanup"): 0.3.46 only zeroed the Python token cursor, 0.4.x also ``memory_clear(True)``s the
native context -- EVERY sequence, so every pinned persona/reasoning head, band and (through its KV mirror) the
DFlash drafter's cache. LLMVP owns its sequences explicitly (seq_rm / seq_cp on named bands) and every one of its
reset() calls was written against the 0.3.46 meaning; on 0.4.2 the head pinning loop wiped the drafter and DFlash
drafted nothing (2026-10-10). A call site that wants native memory cleared says so with an explicit
``memory_clear`` -- as the vision pool's release already does. ouro's compat Llama keeps the 0.4.x meaning for
reset(), so soft_reset is the call.

apply_kv_rows -- llama.cpp reads LLAMA_KV_ROWS_DISABLE when a context is made and has no parameter for it, so
``model.kv_rows`` reaches it through the environment, before the first context of the process.
"""

from __future__ import annotations

import functools
import os
import threading
from types import SimpleNamespace
from typing import Any, Callable, MutableMapping, Optional

OURO = "ouro"

_lock = threading.Lock()
_kind: Optional[str] = None
_bundle: Optional[str] = None

#: Python-side generation cursors that 0.4.x's reset() also clears; harmless
#: to reset on 0.3.46, where most of them do not exist.
_CURSORS = (
    ("_last_eval_output_start", 0),
    ("_last_eval_output_count", 0),
    ("_restored_logits", None),
    ("_prefilled_prompt", None),
    ("_state_needs_speculative_reset", False),
)


def soft_reset(llama: Any) -> None:
    """Reset a Llama's Python-side token state ONLY -- never its native KV
    (the 0.3.46 ``Llama.reset()`` meaning, on every binding version)."""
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
        backend_kind()
        import ouro_llama

        return str(ouro_llama.resolve_bundle(_bundle) / "lib")
    except Exception:  # noqa: BLE001 -- advisory
        return None


# ---- the process's bundle -----------------------------------------------------------------------------------------


def _configured() -> Optional[str]:
    """The config's ``model.ouro_bundle`` (None: no config yet, or none named)."""
    try:
        from core.config import get_config

        return getattr(get_config().model, "ouro_bundle", None)
    except Exception:  # no config yet (unit tests)
        return None


def binding_note() -> str:
    """How the config came by its binding ("stated in the config", "by default"), for the boot log; empty when
    unknown."""
    try:
        from core.config import get_config

        return str(getattr(get_config(), "_binding_note", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def backend_kind() -> str:
    """The process's binding, "ouro" (the only one since 2026-12-11). The first call fixes the process's bundle from
    the config installed then (model.ouro_bundle)."""
    global _kind, _bundle
    with _lock:
        if _kind is None:
            _kind, _bundle = OURO, _configured()
        return _kind


def ouro_module():
    """ouro_llama with the process's bundle loaded (model.ouro_bundle, else $OURO_LLAMA_BUNDLE, else the machine's
    default bundle); the first call fixes the bundle (backend_kind)."""
    backend_kind()
    import ouro_llama

    ouro_llama.load(_bundle)
    return ouro_llama


def _reset_for_tests() -> None:
    global _kind, _bundle
    with _lock:
        _kind, _bundle = None, None


# ---- what LLMVP builds through the binding ---------------------------------------------------------------------


def llama_class() -> Callable[..., Any]:
    """ouro's compat Llama, bound to the process's bundle."""
    ouro_module()
    from ouro_llama.compat import OuroLlama

    return functools.partial(OuroLlama, bundle=_bundle)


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


def model_is_hybrid_or_recurrent(model: Any) -> bool:
    return bool(model.flag("hybrid") or model.flag("recurrent"))


def model_rope_is_mrope(model: Any) -> bool:
    """M-RoPE / IM-RoPE attention (positions that a K-shift cannot move)."""
    # llama.h: LLAMA_ROPE_TYPE_MROPE = GGML_ROPE_TYPE_MROPE (8), IMROPE = GGML_ROPE_TYPE_IMROPE (40)
    return model.int("rope_type") in (8, 40)


def model_n_swa(model: Any) -> int:
    """The model's sliding window (0 = no sliding-window layers, or unaskable)."""
    try:
        return int(model.int("n_swa"))
    except Exception:  # noqa: BLE001
        return 0


def n_rs_seq(ctx: Any) -> int:
    """The context's recurrent-state snapshots per sequence (0 when unaskable)."""
    try:
        return int(ctx.n_rs_seq())
    except Exception:  # noqa: BLE001
        return 0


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
    return
