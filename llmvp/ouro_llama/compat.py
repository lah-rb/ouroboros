"""OuroLlama: one model and its context as LLMVP's backend holds them, on ouro_llama.

What it adds to ouro's own Model / Context / Batch (ouro_llama/core.py), which callers reach as ``_model``,
``_ctx`` and ``_batch`` and call by ouro's names: the token ledger (``n_tokens``, ``input_ids``, ``scores``) with
``eval()`` over it (sequence 0, chunked by n_batch, the chunk halved on "no KV slot", the context shift past
n_ctx), ``generate()``'s sampling loop on that ledger, ``sibling()`` (a second context on the same weights: the
private vision path's) and ``rebuild_context()``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np

from ._lib import load
from .core import Batch, Context, DecodeAbort, DecodeError, Model


class OuroLlama:
    """One model and its context, as LLMVP's backend uses them, on ouro_llama.

    ``model_options`` and ``context_options`` are ouro's own (ouro_llama/shim/ouro_llama.h; LLMVP builds them from a
    config in inference/load_options.py); ``context_options`` is None for a vocab-only model, which has no context.
    """

    #: tokens a context shift keeps at the front (eval)
    n_keep = 256

    def __init__(
        self,
        model_path: str,
        model_options: dict,
        context_options: Optional[dict] = None,
        *,
        bundle: Optional[str] = None,
        seed: Optional[int] = None,
        kv_overrides: Optional[dict] = None,
        verbose: bool = False,
    ):
        load(bundle)
        self.model_path = str(model_path)
        self.verbose = bool(verbose)
        self._seed = int(seed) if seed is not None and int(seed) >= 0 else 0xFFFFFFFF
        self.model_options = dict(model_options)
        self.context_options = dict(context_options or {})
        self._model = Model(
            self.model_path, self.model_options, kv_overrides=kv_overrides
        )
        self._owns_model = True
        self._n_vocab = int(self._model.n_vocab)
        self.vocab_only = bool(self.model_options.get("vocab_only"))
        self._ctx: Optional[Context] = None
        self._batch: Optional[Batch] = None
        self.n_tokens = 0
        self._last_eval_output_start = 0
        self._last_eval_output_count = 0
        self.input_ids = np.ndarray((0,), dtype=np.intc)
        self.scores = np.ndarray((1, self._n_vocab), dtype=np.single)
        self._sampling_ctx = None
        if not self.vocab_only:
            self._build_context()

    # ---- context lifecycle ----------------------------------------------------------------------------------------

    def _build_context(self) -> None:
        self._ctx = Context(self._model, self.context_options)
        self._n_ctx = self._ctx.n_ctx()
        self.n_batch = self._ctx.int("n_batch")
        self.n_ubatch = self._ctx.int("n_ubatch")
        n_seq_max = self._ctx.int("n_seq_max")
        self._batch = Batch(self.n_batch, 0, n_seq_max)
        self.input_ids = np.ndarray((self._n_ctx,), dtype=np.intc)
        self.scores = np.ndarray((1, self._n_vocab), dtype=np.single)
        self.n_tokens = 0
        # the sizes the context was built with (the session-strategy log, the per-seq window's arithmetic)
        self.context_params = SimpleNamespace(
            n_seq_max=n_seq_max,
            n_ctx=self._n_ctx,
            n_batch=self.n_batch,
            n_ubatch=self.n_ubatch,
        )

    def rebuild_context(self) -> None:
        """Drop the context and its batch and build both again from the same options (the weights stay)."""
        for obj in (self._batch, self._ctx):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self._ctx = None
        self._batch = None
        self._build_context()

    def sibling(self, *, n_ctx: int, n_seq_max: int = 1) -> "OuroLlama":
        """A second context on the same weights, built from this one's context options with ``n_ctx`` and
        ``n_seq_max`` replaced: the private vision path's context. The sibling never frees the shared model.
        """
        sib = object.__new__(OuroLlama)
        skip = (
            "_ctx",
            "_batch",
            "context_params",
            "input_ids",
            "scores",
            "_sampling_ctx",
        )
        sib.__dict__.update({k: v for k, v in self.__dict__.items() if k not in skip})
        sib.context_options = dict(
            self.context_options, n_ctx=int(n_ctx), n_seq_max=int(n_seq_max)
        )
        sib._owns_model = False
        sib._ctx = None
        sib._batch = None
        sib._sampling_ctx = None
        sib._build_context()
        return sib

    def close(self) -> None:
        names = (
            ("_batch", "_ctx", "_model")
            if getattr(self, "_owns_model", True)
            else ("_batch", "_ctx")
        )
        for name in names:
            obj = getattr(self, name, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, name, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- the ledger -----------------------------------------------------------------------------------------------

    def reset(self) -> None:
        """The ledger AND every sequence's native memory (eval's error path; LLMVP's callers use
        llama_compat.soft_reset, which rewinds the ledger only)."""
        self.n_tokens = 0
        if self._ctx is not None:
            self._ctx.memory_clear(True)

    # ---- eval --------------------------------------------------------------------------------------------------------

    def eval(self, tokens: Sequence[int], copy_logits: bool = True) -> None:
        """Decode tokens into sequence 0 after the ledger's n_tokens, n_batch at a time, logits on the last token
        only; on "no KV slot" halve the chunk and continue; past n_ctx shift the context: keep ``n_keep`` tokens at
        the front, drop at least half of the rest.
        """
        n_eval = len(tokens)
        if n_eval == 0:
            return
        bad = [t for t in tokens if not 0 <= int(t) < self._n_vocab]
        if bad:
            raise RuntimeError(
                f"Llama.eval: invalid token ids {bad[:8]} (n_vocab {self._n_vocab})"
            )
        ctx = self._ctx
        if self.n_tokens + n_eval > self._n_ctx:
            if not ctx.memory_can_shift():
                raise RuntimeError(
                    f"Llama.eval: Context Shift is explicitly disabled by the C++ backend. You MUST increase n_ctx "
                    f"(currently {self._n_ctx}) to fit the dialogue."
                )
            required = (self.n_tokens + n_eval) - self._n_ctx
            if required > self.n_tokens:
                raise RuntimeError(
                    f"Llama.eval: Context shift failed. The incoming chunk ({n_eval} tokens) is "
                    f"larger than the entire context window ({self._n_ctx})."
                )
            n_keep = min(
                min(self.n_keep, self.n_tokens), max(0, self.n_tokens - required)
            )
            n_discard = max(required, (self.n_tokens - n_keep) // 2)
            if n_discard > 0:
                if not ctx.memory_seq_rm(0, n_keep, n_keep + n_discard):
                    raise RuntimeError(
                        "Llama.eval context shift: memory_seq_rm refused"
                    )
                ctx.memory_seq_add(0, n_keep + n_discard, self.n_tokens, -n_discard)
                remaining = self.n_tokens - (n_keep + n_discard)
                if remaining > 0:
                    self.input_ids[n_keep : n_keep + remaining] = self.input_ids[
                        n_keep + n_discard : self.n_tokens
                    ]
                self.n_tokens -= n_discard
        max_batch = self.n_batch
        i = 0
        while i < n_eval:
            n_chunk = min(n_eval - i, max_batch)
            n_past = self.n_tokens
            done = 0
            size = n_chunk
            while size > 0:
                chunk = list(tokens[i : i + size])
                self._batch.reset()
                last = i + size == n_eval
                self._batch.add_sequence(
                    chunk,
                    [n_past + j for j in range(size)],
                    [0],
                    [False] * (size - 1) + [last],
                )
                try:
                    status = ctx.decode(self._batch)
                except DecodeAbort:
                    self.reset()
                    raise
                except Exception as exc:
                    failed = self.n_tokens
                    self.reset()
                    raise DecodeError(
                        f"Llama.eval(decode): Fatal Decode Error at Pos {failed}, Batch size {size}: "
                        f"{exc}",
                        getattr(exc, "rc", 0),
                    ) from exc
                if status == 0:
                    done = size
                    break
                if size == 1:
                    raise RuntimeError(
                        "Llama.eval(decode): no KV slot even for a single token"
                    )
                size //= 2  # no KV slot: retry the first half
            max_batch = min(max_batch, done)
            self._last_eval_output_start = n_past
            self._last_eval_output_count = done
            self.input_ids[n_past : n_past + done] = tokens[i : i + done]
            self.n_tokens += done
            i += done
        if copy_logits:
            self.scores[0, :] = np.ctypeslib.as_array(
                ctx.get_logits_ith(-1), shape=(self._n_vocab,)
            )

    # ---- generate ------------------------------------------------------------------------------------------------

    def generate(self, tokens: Sequence[int], params: Any):
        """Append tokens after the ledger, then yield tokens sampled with ``params`` (ouro's SamplingParams),
        evaluating each before the next is sampled. A token yielded last is sampled but not evaluated. Tokens sent
        into the generator are evaluated after the sampled one."""
        from .sampling import SamplingContext

        if self._sampling_ctx is not None:
            self._sampling_ctx.close()
            self._sampling_ctx = None
        self._sampling_ctx = SamplingContext(params, self._model)
        accept_grammar = bool(params.grammar)
        sample_idx = self.n_tokens + len(tokens) - 1
        tokens = list(tokens)
        while True:
            if tokens:
                self.eval(tokens, copy_logits=False)
            while sample_idx < self.n_tokens:
                out_idx = sample_idx - self._last_eval_output_start
                if not 0 <= out_idx < self._last_eval_output_count:
                    raise RuntimeError(
                        "Llama.generate: sampling index is outside the most recent decode output batch"
                    )
                token = self._sampling_ctx.sample(self._ctx, idx=out_idx)
                self._sampling_ctx.accept(token, accept_grammar)
                sample_idx += 1
                tokens_or_none = yield token
                tokens.clear()
                tokens.append(token)
                if tokens_or_none is not None:
                    tokens.extend(tokens_or_none)
