"""OuroLlama's Python over ouro's Context (ouro_llama/compat.py, core.py): the
decode contract every engine double assumes, ``eval``'s chunking and context
shift, and ``sibling``'s ownership of the shared weights.

Nothing here needs the shim: the Context, Batch and Model the code calls are
recorders, and OuroLlama is built without its loader (``object.__new__``).

- ``Context.decode`` maps llama_decode's code: 0 done, 1 no KV slot
  (recoverable), 2 aborted (DecodeAbort), negative fatal (DecodeError carrying
  the code, which the backend's ``_is_fatal_decode`` reads).
- ``eval`` decodes every pinned head, the head graft, the vision heads and the
  private path. On "no KV slot" it halves the chunk and continues: a slip
  there writes later chunks at the wrong positions, silent KV corruption seen
  only under memory pressure, which no gate provokes.
- ``sibling`` is the private vision context on the primary's weights: closing
  or collecting it must never free them under the live engine.
"""

from __future__ import annotations

import ctypes
import gc
from types import SimpleNamespace

import numpy as np
import pytest

from inference.backends.llama_cpp_backend import LlamaCppBackend
from ouro_llama import compat
from ouro_llama.compat import OuroLlama
from ouro_llama.core import Context, DecodeAbort, DecodeError

N_VOCAB = 50


# ── Context.decode ────────────────────────────────────────────────────


def _decoding(rc: int):
    ctx = Context.__new__(Context)
    ctx.lib = SimpleNamespace(ouro_decode=lambda h, b: rc)
    ctx.h = "ctx"
    return ctx.decode(SimpleNamespace(h="batch"))


@pytest.mark.parametrize("rc", [0, 1], ids=["done", "no-kv-slot"])
def test_decode_returns_the_codes_a_caller_recovers_from(rc):
    assert _decoding(rc) == rc


def test_decode_raises_an_abort_on_two():
    with pytest.raises(DecodeAbort):
        _decoding(2)


@pytest.mark.parametrize("rc", [-1, -2, -3])
def test_a_negative_code_is_fatal_and_carries_its_code(rc):
    with pytest.raises(DecodeError) as err:
        _decoding(rc)
    assert err.value.rc == rc and f"code {rc}" in str(err.value)
    assert LlamaCppBackend._is_fatal_decode(err.value)


# ── OuroLlama.eval ────────────────────────────────────────────────────


class _Ctx:
    """Context double: decode codes from ``script`` (0 when it runs out; an
    exception is raised), the rows of every decode, the shift's memory ops."""

    def __init__(self, script=()):
        self.script = list(script)
        self.decoded: list[list[tuple]] = []
        self.ops: list[tuple] = []
        self.logits = (ctypes.c_float * N_VOCAB)(*range(N_VOCAB))

    def decode(self, batch):
        self.decoded.append(list(batch.rows))
        rc = self.script.pop(0) if self.script else 0
        if isinstance(rc, Exception):
            raise rc
        return rc

    def memory_can_shift(self):
        return True

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq, p0, p1))
        return True

    def memory_seq_add(self, seq, p0, p1, delta):
        self.ops.append(("add", seq, p0, p1, delta))

    def memory_clear(self, data):
        self.ops.append(("clear", data))

    def get_logits_ith(self, i):
        return ctypes.cast(self.logits, ctypes.POINTER(ctypes.c_float))


class _Batch:
    """ouro's Batch as eval fills it: (token, pos, seq_ids, logits) rows."""

    def __init__(self):
        self.rows: list[tuple] = []

    def reset(self):
        self.rows = []

    def add_sequence(self, tokens, positions, seq_ids, logits):
        self.rows += [
            (int(t), int(p), tuple(seq_ids), bool(lg))
            for t, p, lg in zip(tokens, positions, logits)
        ]


def _llama(ctx, *, n_batch=4, n_ctx=16, n_tokens=0, n_keep=None) -> OuroLlama:
    llm = object.__new__(OuroLlama)
    llm._ctx, llm._batch = ctx, _Batch()
    llm._n_vocab, llm.n_batch, llm._n_ctx = N_VOCAB, n_batch, n_ctx
    llm.input_ids = np.zeros(n_ctx, dtype=np.intc)
    llm.input_ids[:n_tokens] = np.arange(1, n_tokens + 1)
    llm.n_tokens = n_tokens
    llm.scores = np.zeros((1, N_VOCAB), dtype=np.single)
    if n_keep is not None:
        llm.n_keep = n_keep
    return llm


def _rows(tokens, start, last):
    """(token, pos) rows at consecutive positions; logits on the last only
    when ``last`` (the chunk ends the eval)."""
    n = len(tokens)
    return [(t, start + j, (0,), last and j == n - 1) for j, t in enumerate(tokens)]


def test_eval_chunks_by_n_batch_with_logits_on_the_last_token_only():
    ctx = _Ctx()
    llm = _llama(ctx)
    toks = [11, 12, 13, 14, 15, 16]
    llm.eval(toks)
    assert ctx.decoded == [_rows(toks[:4], 0, False), _rows(toks[4:], 4, True)]
    assert llm.n_tokens == 6 and list(llm.input_ids[:6]) == toks
    assert llm.scores[0, 7] == 7.0  # the last row's logits copied


def test_no_kv_slot_halves_the_chunk_and_continues_at_the_right_positions():
    ctx = _Ctx(script=[1])  # the first chunk finds no slot
    llm = _llama(ctx)
    toks = [11, 12, 13, 14, 15, 16]
    llm.eval(toks, copy_logits=False)
    assert ctx.decoded == [
        _rows(toks[:4], 0, False),  # refused
        _rows(toks[:2], 0, False),  # its first half
        _rows(toks[2:4], 2, False),  # and on at the halved size
        _rows(toks[4:], 4, True),
    ]
    assert llm.n_tokens == 6 and list(llm.input_ids[:6]) == toks
    assert (llm._last_eval_output_start, llm._last_eval_output_count) == (4, 2)


def test_no_kv_slot_for_a_single_token_is_an_error():
    llm = _llama(_Ctx(script=[1, 1, 1]))
    with pytest.raises(RuntimeError, match="no KV slot even for a single token"):
        llm.eval([11, 12, 13, 14])


def test_an_abort_resets_and_raises_as_itself():
    ctx = _Ctx(script=[DecodeAbort("stopped")])
    llm = _llama(ctx, n_tokens=3)
    with pytest.raises(DecodeAbort):
        llm.eval([11])
    assert llm.n_tokens == 0 and ("clear", True) in ctx.ops


def test_a_fatal_decode_resets_and_carries_the_code():
    ctx = _Ctx(script=[DecodeError("llama_decode failed (code -3)", -3)])
    llm = _llama(ctx, n_tokens=3)
    with pytest.raises(DecodeError) as err:
        llm.eval([11])
    assert err.value.rc == -3 and "at Pos 3" in str(err.value)
    assert llm.n_tokens == 0 and ("clear", True) in ctx.ops


def test_past_n_ctx_the_context_shifts_keeping_the_front():
    """14 of 16 cells used, 4 more asked: keep the first n_keep (4), drop at
    least half of the rest (5), slide the tail down, decode after it."""
    ctx = _Ctx()
    llm = _llama(ctx, n_tokens=14, n_keep=4)
    llm.eval([31, 32, 33, 34], copy_logits=False)
    assert ctx.ops == [("rm", 0, 4, 9), ("add", 0, 9, 14, -5)]
    assert list(llm.input_ids[:9]) == [1, 2, 3, 4, 10, 11, 12, 13, 14]
    assert ctx.decoded == [_rows([31, 32, 33, 34], 9, True)]
    assert llm.n_tokens == 13


@pytest.mark.parametrize("bad", [-1, N_VOCAB])
def test_a_token_outside_the_vocabulary_is_refused_before_any_decode(bad):
    ctx = _Ctx()
    with pytest.raises(RuntimeError, match="invalid token ids"):
        _llama(ctx).eval([1, bad])
    assert ctx.decoded == []


# ── OuroLlama.sibling ─────────────────────────────────────────────────


class _Closing:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def close(self):
        self.log.append(self.name)


def test_a_sibling_never_frees_the_shared_weights(monkeypatch):
    log: list[str] = []
    built: list[dict] = []

    class _SibCtx(_Closing):
        def __init__(self, model, options):
            super().__init__(log, "sibling ctx")
            built.append(dict(options, model=model))

        def n_ctx(self):
            return built[-1]["n_ctx"]

        def int(self, key):
            return {"n_batch": 512, "n_ubatch": 512}.get(key, built[-1].get(key))

    monkeypatch.setattr(compat, "Context", _SibCtx)
    monkeypatch.setattr(compat, "Batch", lambda n, embd, n_seq: _Closing(log, "batch"))

    primary = object.__new__(OuroLlama)
    primary._model = _Closing(log, "model")
    primary._owns_model, primary._n_vocab = True, N_VOCAB
    primary.context_options = {"n_ctx": 32768, "n_seq_max": 8, "flash_attn": True}
    primary._ctx = _Closing(log, "primary ctx")
    primary._batch = None

    sib = primary.sibling(n_ctx=64)
    assert built == [
        {"n_ctx": 64, "n_seq_max": 1, "flash_attn": True, "model": primary._model}
    ]
    assert primary.context_options["n_ctx"] == 32768  # the primary's untouched

    sib.close()
    del sib
    gc.collect()
    assert "model" not in log and "sibling ctx" in log
    primary.close()
    assert log[-2:] == ["primary ctx", "model"]
