"""The llama.cpp binding seam: which binding this process runs, and the few objects LLMVP builds through it.

Two bindings (dev/llama_bindings/PLAN.md, 2026-12-01):

  * "fork" -- the JamePeng llama-cpp-python fork (``llama_cpp``);
  * "ouro" -- LLMVP's own bindings (``ouro_llama``): a C shim per llama.cpp tree, loaded from a bundle.

``model.llama_backend`` chooses, and since 2026-12-09 its default is ouro wherever ouro serves the config
(core/config.py: "auto", resolved by the config's validator before anything here reads it). The choice is fixed for the process at first use: two libggml copies cannot
share a process, so a later config naming the other binding (a model swap) is refused, and nothing on the ouro
path may import ``llama_cpp``. Everything LLMVP used to take from the fork directly -- batches, the sampling
classes, the end-of-generation test, log forwarding, a few model queries -- comes from here, so call sites stay
the same on both bindings.

soft_reset -- ``Llama.reset()`` CHANGED MEANING in fork 0.4.0 (upstream e40b507, 2026-09-17 "align generation and
embedding state cleanup"): 0.3.46 only zeroed the Python token cursor, 0.4.x also ``memory_clear(True)``s the
native context -- EVERY sequence, so every pinned persona/reasoning head, band and (through its KV mirror) the
DFlash drafter's cache. LLMVP owns its sequences explicitly (seq_rm / seq_cp on named bands) and every one of its
reset() calls was written against the 0.3.46 meaning; on 0.4.2 the head pinning loop wiped the drafter and DFlash
drafted nothing (2026-10-10). A call site that wants native memory cleared says so with an explicit
``memory_clear`` -- as the vision pool's release already does. ouro's compat Llama keeps the 0.4.x meaning for
reset() too, so soft_reset is the call on both.

apply_kv_rows -- llama.cpp reads LLAMA_KV_ROWS_DISABLE when a context is made and has no parameter for it, so
``model.kv_rows`` reaches it through the environment, before the first context of the process.
"""

from __future__ import annotations

import ctypes
import functools
import os
import threading
from types import SimpleNamespace
from typing import Any, Callable, MutableMapping, Optional

FORK = "fork"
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
    """lib/ of the ouro_llama bundle this process serves on, or None (the fork,
    or no bundle resolved)."""
    try:
        if backend_kind() != OURO:
            return None
        import ouro_llama

        return str(ouro_llama.resolve_bundle(_bundle) / "lib")
    except Exception:  # noqa: BLE001 -- advisory
        return None


# ---- which binding ----------------------------------------------------------------------------------------------


def _configured() -> tuple[str, Optional[str]]:
    try:
        from core.config import get_config

        m = get_config().model
        return str(getattr(m, "llama_backend", FORK) or FORK), getattr(
            m, "ouro_bundle", None
        )
    except Exception:  # no config yet (unit tests): the fork, as before
        return FORK, None


def binding_note() -> str:
    """How the config came by its binding ("stated in the config", "by default", "by default: ouro_llama does not
    serve decode_mode pool"), for the boot log; empty when unknown."""
    try:
        from core.config import get_config

        return str(getattr(get_config(), "_binding_note", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def backend_kind() -> str:
    """The process's binding: fixed at first use from model.llama_backend; a later mismatch is an error."""
    global _kind, _bundle
    want, bundle = _configured()
    with _lock:
        if _kind is None:
            _kind, _bundle = want, bundle
        elif want != _kind:
            raise RuntimeError(
                f"this process runs the {_kind!r} llama.cpp binding; a config asking for {want!r} needs its own "
                "process (two libggml copies cannot share one)"
            )
        return _kind


def is_ouro() -> bool:
    return backend_kind() == OURO


def ouro_module():
    """ouro_llama with the configured bundle loaded (model.ouro_bundle, else $OURO_LLAMA_BUNDLE)."""
    import ouro_llama

    ouro_llama.load(_bundle)
    return ouro_llama


def _reset_for_tests() -> None:
    global _kind, _bundle
    with _lock:
        _kind, _bundle = None, None


# ---- what LLMVP builds through the binding ---------------------------------------------------------------------


def llama_class() -> Callable[..., Any]:
    """The Llama class: the fork's, or ouro's compat Llama bound to the configured bundle."""
    if is_ouro():
        ouro_module()
        from ouro_llama.compat import OuroLlama

        return functools.partial(OuroLlama, bundle=_bundle)
    from llama_cpp import Llama

    return Llama


def make_batch(n_tokens: int, embd: int, n_seq_max: int) -> Any:
    if is_ouro():
        ouro_module()
        from ouro_llama.compat import CompatBatch

        return CompatBatch(n_tokens=n_tokens, embd=embd, n_seq_max=n_seq_max)
    from llama_cpp import internals

    return internals.LlamaBatch(
        n_tokens=n_tokens, embd=embd, n_seq_max=n_seq_max, verbose=False
    )


def sampling() -> SimpleNamespace:
    """The sampling classes: SamplingParams, SamplingContext, CustomSampler, CommonSamplerType, logit_bias()."""
    if is_ouro():
        ol = ouro_module()
        return SimpleNamespace(
            SamplingParams=ol.SamplingParams,
            SamplingContext=ol.SamplingContext,
            CustomSampler=ol.CustomSampler,
            CommonSamplerType=ol.CommonSamplerType,
            logit_bias=lambda token, bias: ol.LogitBias(int(token), float(bias)),
        )
    import llama_cpp
    from llama_cpp import _internals

    return SimpleNamespace(
        SamplingParams=_internals.LlamaSamplingParams,
        SamplingContext=_internals.LlamaSamplingContext,
        CustomSampler=_internals.CustomSampler,
        CommonSamplerType=_internals.CommonSamplerType,
        logit_bias=lambda token, bias: llama_cpp.llama_logit_bias(
            token=int(token), bias=float(bias)
        ),
    )


def is_eog(model: Any, token: int) -> bool:
    """End of generation for this model's vocab (the model is a Llama's ``_model``)."""
    if is_ouro():
        return bool(model.token_is_eog(int(token)))
    import llama_cpp

    # llama_vocab_is_eog: the name fork 0.4.2 and 0.4.8 both export (the Mac's line, 9cb2ca4c); 0.4.8 dropped
    # llama_token_is_eog
    return bool(llama_cpp.llama_vocab_is_eog(model.vocab, int(token)))


def install_log_callback(cb: Callable[[int, bytes], None]) -> Any:
    """Route llama.cpp / ggml logging to cb(level, text_bytes); returns what must be kept alive (or None)."""
    if is_ouro():
        b = ouro_module().loaded()
        b.set_log(lambda level, text: cb(level, text.encode("utf-8", errors="replace")))
        return None
    import llama_cpp

    ref = llama_cpp.llama_log_callback(
        lambda level, text, _user: cb(int(level), text or b"")
    )
    llama_cpp.llama_log_set(ref, ctypes.c_void_p(0))
    return ref


def model_is_hybrid_or_recurrent(model: Any) -> bool:
    if is_ouro():
        return bool(model.flag("hybrid") or model.flag("recurrent"))
    import llama_cpp as lc

    return bool(
        lc.llama_model_is_hybrid(model.model)
        or lc.llama_model_is_recurrent(model.model)
    )


def model_rope_is_mrope(model: Any) -> bool:
    """M-RoPE / IM-RoPE attention (positions that a K-shift cannot move)."""
    if is_ouro():
        # llama.h: LLAMA_ROPE_TYPE_MROPE = GGML_ROPE_TYPE_MROPE (8), IMROPE = GGML_ROPE_TYPE_IMROPE (40)
        return model.int("rope_type") in (8, 40)
    import llama_cpp as _lc

    rt = int(_lc.llama_model_rope_type(model.model))
    return rt in (
        int(_lc.llama_rope_type.LLAMA_ROPE_TYPE_MROPE),
        int(_lc.llama_rope_type.LLAMA_ROPE_TYPE_IMROPE),
    )


def model_n_swa(model: Any) -> int:
    """The model's sliding window (0 = no sliding-window layers, or unaskable)."""
    try:
        if is_ouro():
            return int(model.int("n_swa"))
        import llama_cpp as _lc

        return int(_lc.llama_model_n_swa(model.model))
    except Exception:  # noqa: BLE001
        return 0


def n_rs_seq(ctx: Any) -> int:
    """The context's recurrent-state snapshots per sequence (0 when unaskable)."""
    try:
        if is_ouro():
            return int(ctx.n_rs_seq())
        import llama_cpp as _lc

        return int(_lc.llama_n_rs_seq(ctx.ctx))
    except Exception:  # noqa: BLE001
        return 0


def ggml_lib() -> Any:
    """A loaded library handle that resolves libggml's backend symbols (device enumeration)."""
    if is_ouro():
        return ouro_module().loaded().llama_lib
    import llama_cpp.llama_cpp as C

    return C._lib


def fill_embd_batch(
    batch: Any, embd: Any, row: int, take: int, n_embd: int, pos0: int, seq: int
) -> None:
    """Load rows [row, row + take) of a float32 (n_rows x n_embd) buffer into an embedding batch at positions
    pos0.., sequence seq, no logits. The fork's batch takes one memmove into its raw arrays; ouro's one copy in C.
    """
    batch.reset()
    if is_ouro():
        import numpy as np

        rows = np.asarray(embd, dtype=np.float32).reshape(-1, n_embd)[row : row + take]
        batch.add_embeddings(
            rows, list(range(pos0, pos0 + take)), [seq], [False] * take
        )
        return
    raw = batch.batch
    fsize = 4  # float32
    ctypes.memmove(
        raw.embd, embd.ctypes.data + row * n_embd * fsize, take * n_embd * fsize
    )
    for j in range(take):
        raw.pos[j] = pos0 + j
        raw.n_seq_id[j] = 1
        raw.seq_id[j][0] = seq
        raw.logits[j] = 0
    raw.n_tokens = take
