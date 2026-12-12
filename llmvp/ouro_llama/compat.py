"""LLMVP's ``Llama``, on ouro_llama (PLAN.md, M3).

LLMVP's batched backend holds one primary ``Llama`` and reaches through it: ``_ctx`` (decode, memory ops, logits,
per-sequence state), ``_model`` (vocab, tokenize, n_vocab()), ``_batch``, ``eval()`` (persona and reasoning heads
are pinned with it), the token ledger (``n_tokens``, ``input_ids``, ``scores``) and a few sizes; the private vision
path adds ``sibling()`` and ``generate()``. ``OuroLlama`` holds that: the method names LLMVP was written against
(those of the llama-cpp-python binding it ran on until 2026-12-11) on ouro's Model / Context / Batch, ``eval()``
(chunking by n_batch, halving on "no KV slot", the context shift, the ledger) and ``generate()``'s sampling loop.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional, Sequence

import numpy as np

from ._lib import load
from .core import Batch, Context, DecodeAbort, DecodeError, Model


class _CallableInt(int):
    """An int that can also be called: the fork's LlamaModel.n_vocab() is a method, ouro's Model.n_vocab a value."""

    def __call__(self) -> int:
        return int(self)


class CompatModel(Model):
    """ouro's Model with the fork's LlamaModel method names."""

    def __init__(self, path: str, options=None, kv_overrides=None):
        super().__init__(path, options, kv_overrides)
        self.n_vocab = _CallableInt(self.n_vocab)

    def n_embd(self) -> int:
        return self.int("n_embd")

    def is_hybrid_or_recurrent(self) -> bool:
        return bool(self.flag("hybrid") or self.flag("recurrent"))

    def rope_is_mrope(self) -> bool:
        """M-RoPE / IM-RoPE attention (positions that a K-shift cannot move)."""
        # llama.h: LLAMA_ROPE_TYPE_MROPE = GGML_ROPE_TYPE_MROPE (8), IMROPE = GGML_ROPE_TYPE_IMROPE (40)
        return self.int("rope_type") in (8, 40)

    def n_swa(self) -> int:
        """The sliding window (0 = no sliding-window layers, or the tree cannot say)."""
        try:
            return max(0, int(self.int("n_swa")))
        except Exception:  # noqa: BLE001
            return 0

    def n_embd_inp(self) -> int:
        return self.int("n_embd_inp")

    def token_bos(self) -> int:
        return self.special("bos")

    def token_eos(self) -> int:
        return self.special("eos")

    def token_get_text(self, token: int) -> str:
        """The fork's: the vocab's text for a token, decoded (inference/metadata.py)."""
        return self.token_text(int(token)).decode("utf-8")

    # the fork's signatures: tokenize(text, add_bos, special), detokenize(tokens, special=...)
    def tokenize(self, text, add_bos: bool = True, special: bool = False) -> List[int]:  # type: ignore[override]
        return super().tokenize(text, add_special=add_bos, parse_special=special)

    def detokenize(
        self, tokens: Sequence[int], special: bool = False, remove_special: bool = False
    ) -> bytes:
        return super().detokenize(
            tokens, special=special, remove_special=remove_special
        )


class CompatBatch(Batch):
    """ouro's Batch with the fork's LlamaBatch constructor (keywords) and methods."""

    def __init__(
        self,
        *,
        n_tokens: int,
        embd: int = 0,
        n_seq_max: int = 1,
        n_pos_per_token: int = 1,
    ):
        super().__init__(n_tokens, embd, n_seq_max, n_pos_per_token)


class CompatContext(Context):
    """ouro's Context with the sizes LLMVP reads as methods."""

    def n_batch(self) -> int:
        return self.int("n_batch")

    def n_ubatch(self) -> int:
        return self.int("n_ubatch")

    def n_seq_max(self) -> int:
        return self.int("n_seq_max")

    def n_ctx_seq(self) -> int:
        return self.int("n_ctx_seq")

    def n_rs_seq(self) -> int:
        try:
            return self.int("n_rs_seq")
        except Exception:
            return 0


class OuroLlama:
    """One model and its context, as LLMVP's backend uses them, on ouro_llama.

    ``model_options`` and ``context_options`` are ouro's own (ouro_llama/shim/ouro_llama.h; LLMVP builds them from a
    config in inference/load_options.py); ``context_options`` is None for a vocab-only model, which has no context.
    """

    def __init__(
        self,
        model_path: str,
        model_options: dict,
        context_options: Optional[dict] = None,
        *,
        bundle: Optional[str] = None,
        seed: Optional[int] = None,
        n_keep: int = 256,
        kv_overrides: Optional[dict] = None,
        verbose: bool = False,
    ):
        load(bundle)
        self.model_path = str(model_path)
        self.verbose = bool(verbose)
        self._seed = int(seed) if seed is not None and int(seed) >= 0 else 0xFFFFFFFF
        self.model_options = dict(model_options)
        self.context_options = dict(context_options or {})
        self._model = CompatModel(
            self.model_path, self.model_options, kv_overrides=kv_overrides
        )
        self._owns_model = True
        self.metadata = self._model.metadata()  # GGUF key -> value strings
        self._n_vocab = int(self._model.n_vocab)
        self.vocab_only = bool(self.model_options.get("vocab_only"))
        self.n_keep = int(n_keep)  # tokens a context shift keeps at the front
        self._ctx: Optional[CompatContext] = None
        self._batch: Optional[CompatBatch] = None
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
        self._ctx = CompatContext(self._model, self.context_options)
        self._n_ctx = self._ctx.n_ctx()
        self.n_batch = self._ctx.n_batch()
        self.n_ubatch = self._ctx.n_ubatch()
        self._batch = CompatBatch(
            n_tokens=self.n_batch, embd=0, n_seq_max=self._ctx.n_seq_max()
        )
        self.input_ids = np.ndarray((self._n_ctx,), dtype=np.intc)
        self.scores = np.ndarray((1, self._n_vocab), dtype=np.single)
        self.n_tokens = 0
        # the sizes the context was built with (the session-strategy log, the per-seq window's arithmetic)
        self.context_params = SimpleNamespace(
            n_seq_max=self._ctx.n_seq_max(),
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

    # ---- sizes ----------------------------------------------------------------------------------------------------

    def n_ctx(self) -> int:
        return self._n_ctx

    def n_vocab(self) -> int:
        return self._n_vocab

    def n_embd(self) -> int:
        return self._model.n_embd()

    def token_bos(self) -> int:
        return self._model.token_bos()

    def token_eos(self) -> int:
        return self._model.token_eos()

    # ---- text -----------------------------------------------------------------------------------------------------

    def tokenize(
        self, text: bytes, add_bos: bool = True, special: bool = False
    ) -> List[int]:
        return self._model.tokenize(text, add_bos, special)

    def detokenize(
        self,
        tokens: List[int],
        prev_tokens: Optional[List[int]] = None,
        special: bool = False,
    ) -> bytes:
        return self._model.detokenize(tokens, special=special)

    def reset(self) -> None:
        """The ledger AND every sequence's native memory (eval's error path; LLMVP's callers use
        llama_compat.soft_reset, which rewinds the ledger only)."""
        self.n_tokens = 0
        if self._ctx is not None:
            self._ctx.memory_clear(True)

    # ---- eval (a port of the fork's Llama.eval for the batched path) ----------------------------------------------

    def eval(
        self, tokens: Sequence[int], copy_logits: bool = True, **_ignored: Any
    ) -> None:
        """Decode tokens into sequence 0 after the ledger's n_tokens, n_batch at a time, logits on the last token
        only; on "no KV slot" halve the chunk and continue; past n_ctx shift the context as the fork does.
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
