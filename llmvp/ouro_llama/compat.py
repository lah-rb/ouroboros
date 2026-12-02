"""The slice of the llama-cpp-python fork's ``Llama`` that LLMVP's batched path uses, on ouro_llama (PLAN.md, M3).

LLMVP's batched backend holds one primary ``Llama`` and reaches through it: ``_ctx`` (decode, memory ops, logits,
per-sequence state), ``_model`` (vocab, tokenize, n_vocab()), ``_batch``, ``eval()`` (persona and reasoning heads
are pinned with it), the token ledger (``n_tokens``, ``input_ids``, ``scores``) and a few sizes. ``OuroLlama`` is
that slice as our own code: the fork's method names on ouro's Model / Context / Batch, and a port of ``eval()``
(chunking by n_batch, halving on "no KV slot", the context shift, the ledger). Pool mode (``Llama.generate``,
chat handlers, n-gram drafts, hybrid checkpoint caches) is not here: the operator dropped those paths, and pool
configs stay on the fork.
"""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence

import numpy as np

from ._lib import OuroError, load, loaded
from .core import Batch, Context, DecodeAbort, Model

_SPLIT = {0: "none", 1: "layer", 2: "row", 3: "tensor"}
_FLASH = {-1: "auto", 0: "off", 1: "on"}
_ROPE_SCALING = {-1: "unspecified", 0: "none", 1: "linear", 2: "yarn", 3: "longrope"}
_GGML_TYPE = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    30: "bf16",
}


class _CallableInt(int):
    """An int that can also be called: the fork's LlamaModel.n_vocab() is a method, ouro's Model.n_vocab a value."""

    def __call__(self) -> int:
        return int(self)


class CompatModel(Model):
    """ouro's Model with the fork's LlamaModel method names."""

    def __init__(self, path: str, options=None, kv_overrides=None):
        super().__init__(path, options, kv_overrides)
        self.n_vocab = _CallableInt(self.n_vocab)

    @property
    def model(self) -> int:  # the fork exposes the raw llama_model *
        return self.raw

    def n_ctx_train(self) -> int:
        return self.int("n_ctx_train")

    def n_embd(self) -> int:
        return self.int("n_embd")

    def n_embd_inp(self) -> int:
        return self.int("n_embd_inp")

    def n_layer(self) -> int:
        return self.int("n_layer")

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
        verbose: bool = False,
        n_pos_per_token: int = 1,
    ):
        super().__init__(n_tokens, embd, n_seq_max, n_pos_per_token)
        self.n_tokens_capacity = n_tokens


class CompatContext(Context):
    """ouro's Context with the fork's LlamaContext names: sizes as methods, the flagged per-sequence state calls
    with caller-owned buffers, and checkpoint-cache registration (the fork's invalidation hook).
    """

    def __init__(self, model, options=None, other=None):
        super().__init__(
            model, options, on_memory_change=self._invalidate_caches, other=other
        )
        self._checkpoint_caches: list = []

    @property
    def ctx(self) -> int:  # the fork exposes the raw llama_context *
        return self.raw

    # sizes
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

    # the fork's checkpoint-cache hook (inference/turn_checkpoint.py registers itself)
    def _register_checkpoint_cache(self, cache) -> None:
        if cache not in self._checkpoint_caches:
            self._checkpoint_caches.append(cache)

    def _invalidate_caches(
        self, seq_id=-1, *, suffix_start=None, keep_seq_id=None, device_only=False
    ) -> None:
        for cache in list(getattr(self, "_checkpoint_caches", ())):
            if device_only and not getattr(cache, "on_device", False):
                continue
            inv = getattr(cache, "_invalidate_memory", None)
            if inv is not None:
                inv(seq_id, suffix_start, keep_seq_id)

    # per-sequence state with flags, into / out of caller-owned ctypes buffers (the fork's signatures)
    def get_state_seq_size_ext(self, seq_id: int, flags: int) -> int:
        return self.state_seq_size(seq_id, int(flags))

    def get_state_seq_data_ext(self, dst, size: int, seq_id: int, flags: int) -> int:
        if int(flags) & 2:
            self._changed(seq_id, device_only=True)
        buf = ctypes.cast(dst, ctypes.POINTER(ctypes.c_uint8))
        return int(self.lib.ouro_state_seq_get(self.h, buf, size, seq_id, int(flags)))

    def set_state_seq_data_ext(
        self, src, size: int, dest_seq_id: int, flags: int
    ) -> int:
        self._changed(dest_seq_id)
        buf = ctypes.cast(src, ctypes.POINTER(ctypes.c_uint8))
        return int(
            self.lib.ouro_state_seq_set(self.h, buf, size, dest_seq_id, int(flags))
        )

    def get_state_size(self) -> int:
        return self.state_size()

    def print_timings(self) -> None:
        p = self.perf()
        if p:
            print(f"ouro perf: {p}", file=sys.stderr)

    def reset_timings(self) -> None:
        self.perf_reset()


def _fork_kwargs_to_options(kw: dict) -> tuple[dict, dict]:
    """The keyword arguments LLMVP gives the fork's Llama(...), as ouro model / context options, with the fork's
    own defaults for what is not given (llama-cpp-python 0.4.2, Llama.__init__), so both build the same structs.
    """
    import multiprocessing

    ngl = kw.get("n_gpu_layers", "auto")
    if isinstance(ngl, str):
        ngl = {"auto": -1, "all": -2}.get(ngl.strip().lower(), ngl)
    mo: dict = {
        "n_gpu_layers": int(ngl),
        "split_mode": _SPLIT[int(kw.get("split_mode", 1))],
        "load_mode": "auto",
        "lazy_mode": "auto",
        "main_gpu": int(kw.get("main_gpu", 0) or 0),
        "vocab_only": bool(kw.get("vocab_only", False)),
        "check_tensors": bool(kw.get("check_tensors", False)),
        "use_extra_bufts": bool(kw.get("use_extra_bufts", True)),
        "no_host": bool(kw.get("no_host", False)),
        "no_alloc": bool(kw.get("no_alloc", False)),
        "load_mtp": bool(kw.get("load_mtp", False)),
    }
    if kw.get("tensor_split"):
        mo["tensor_split"] = [float(x) for x in kw["tensor_split"]]
    # MoE expert streaming (a streaming bundle; LLMVP's model.moe_stream*)
    if kw.get("moe_stream"):
        mo["moe_stream"] = True
        for key in ("moe_stream_slots", "moe_stream_io_threads"):
            if kw.get(key):
                mo[key] = int(kw[key])
        if kw.get("moe_stream_direct"):
            mo["moe_stream_direct"] = True
    n_ctx = int(kw.get("n_ctx", 512))
    n_batch = min(n_ctx, int(kw.get("n_batch", 2048)))
    co: dict = {
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "n_ubatch": min(n_batch, int(kw.get("n_ubatch", 512))),
        "n_seq_max": max(1, int(kw.get("n_seq_max", 1))),
        "n_rs_seq": max(int(kw.get("n_rs_seq", 0)), 0),
        "n_outputs_max": max(int(kw.get("n_outputs_max", 0)), 0),
        "n_outputs_max_per_seq": max(int(kw.get("n_outputs_max_per_seq", 1)), 0),
        "n_threads": int(
            kw.get("n_threads") or max(multiprocessing.cpu_count() // 2, 1)
        ),
        "n_threads_batch": int(
            kw.get("n_threads_batch") or multiprocessing.cpu_count()
        ),
        "rope_scaling_type": _ROPE_SCALING[int(kw.get("rope_scaling_type", -1))],
        "flash_attn": _FLASH[int(kw.get("flash_attn_type", -1))],
        "rope_freq_base": float(kw.get("rope_freq_base", 0.0)),
        "rope_freq_scale": float(kw.get("rope_freq_scale", 0.0)),
        "yarn_ext_factor": float(kw.get("yarn_ext_factor", -1.0)),
        "yarn_attn_factor": float(kw.get("yarn_attn_factor", 1.0)),
        "yarn_beta_fast": float(kw.get("yarn_beta_fast", 32.0)),
        "yarn_beta_slow": float(kw.get("yarn_beta_slow", 1.0)),
        "yarn_orig_ctx": int(kw.get("yarn_orig_ctx", 0)),
        "embeddings": bool(kw.get("embeddings", False)),
        "offload_kqv": bool(kw.get("offload_kqv", True)),
        "no_perf": bool(kw.get("no_perf", False)),
    }
    for key in (
        "op_offload",
        "swa_full",
        "kv_unified",
    ):  # None = llama.cpp's default, as the fork leaves it
        if kw.get(key) is not None:
            co[key] = bool(kw[key])
    for key in ("type_k", "type_v"):
        if kw.get(key) is not None:
            v = kw[key]
            co[key] = _GGML_TYPE[int(v)] if isinstance(v, int) else str(v)
    return mo, co


class OuroLlama:
    """The batched path's slice of the fork's Llama, on ouro_llama.

    Accepts the keyword arguments LLMVP passes the fork. Rejected: a draft model (n-gram speculation was dropped)
    and hybrid checkpoints (``ctx_checkpoints`` > 0; LLMVP passes 0 and rolls back with turn_checkpoint.py).
    """

    _ACCEPTED = {
        "n_gpu_layers",
        "split_mode",
        "main_gpu",
        "tensor_split",
        "vocab_only",
        "check_tensors",
        "use_extra_bufts",
        "no_host",
        "no_alloc",
        "load_mtp",
        "n_ctx",
        "n_batch",
        "n_ubatch",
        "n_seq_max",
        "n_rs_seq",
        "n_outputs_max",
        "n_outputs_max_per_seq",
        "n_threads",
        "n_threads_batch",
        "rope_scaling_type",
        "flash_attn_type",
        "rope_freq_base",
        "rope_freq_scale",
        "yarn_ext_factor",
        "yarn_attn_factor",
        "yarn_beta_fast",
        "yarn_beta_slow",
        "yarn_orig_ctx",
        "embeddings",
        "offload_kqv",
        "no_perf",
        "op_offload",
        "swa_full",
        "kv_unified",
        "type_k",
        "type_v",
        "seed",
        "verbose",
        "ctx_checkpoints",
        "draft_model",
        "n_keep",
        "logits_all",
        "moe_stream",
        "moe_stream_slots",
        "moe_stream_io_threads",
        "moe_stream_direct",
    }

    def __init__(self, model_path: str, *, bundle: Optional[str] = None, **kw: Any):
        unknown = sorted(set(kw) - self._ACCEPTED)
        if unknown:
            raise TypeError(f"OuroLlama: unsupported keyword argument(s) {unknown}")
        load(bundle)
        if kw.get("draft_model") is not None:
            raise OuroError(
                "ouro_llama: draft_model (n-gram speculation) is not supported; it was dropped"
            )
        if int(kw.get("ctx_checkpoints") or 0) > 0:
            raise OuroError(
                "ouro_llama: ctx_checkpoints > 0 (the fork's hybrid checkpoint cache) is not ported"
            )
        if kw.get("logits_all"):
            raise OuroError(
                "ouro_llama: logits_all is not supported (the batched path reads rows by index)"
            )
        self.model_path = str(model_path)
        self.verbose = bool(kw.get("verbose", False))
        self._seed = (
            int(kw["seed"])
            if kw.get("seed") is not None and int(kw["seed"]) >= 0
            else 0xFFFFFFFF
        )
        self._kwargs = dict(kw)
        self._model_options, self._context_options = _fork_kwargs_to_options(kw)
        self._model = CompatModel(self.model_path, self._model_options)
        self._owns_model = True
        self.metadata = (
            self._model.metadata()
        )  # the fork's Llama.metadata: GGUF key -> value strings
        self._n_vocab = int(self._model.n_vocab)
        self.vocab_only = bool(kw.get("vocab_only"))
        self._logits_all = False
        self.n_keep = int(kw.get("n_keep", 256))  # the fork's default
        self._ctx: Optional[CompatContext] = None
        self._batch: Optional[CompatBatch] = None
        self.n_tokens = 0
        self._last_eval_output_start = 0
        self._last_eval_output_count = 0
        self.input_ids = np.ndarray((0,), dtype=np.intc)
        self.scores = np.ndarray((1, self._n_vocab), dtype=np.single)
        self._candidates = None
        self._sampler = None
        self._sampling_ctx = None
        self._hybrid_cache_mgr = None
        self.draft_model = None
        self.chat_handler = None
        self.cache = None
        if not self.vocab_only:
            self._build_context()

    # ---- context lifecycle ----------------------------------------------------------------------------------------

    def _build_context(self) -> None:
        self._ctx = CompatContext(self._model, self._context_options)
        self._n_ctx = self._ctx.n_ctx()
        self.n_batch = self._ctx.n_batch()
        self.n_ubatch = self._ctx.n_ubatch()
        self._batch = CompatBatch(
            n_tokens=self.n_batch, embd=0, n_seq_max=self._ctx.n_seq_max()
        )
        self.input_ids = np.ndarray((self._n_ctx,), dtype=np.intc)
        self.scores = np.ndarray((1, self._n_vocab), dtype=np.single)
        self.n_tokens = 0
        # the fork's struct views LLMVP reads (n_seq_max) or copies (the DFlash drafter: compat options instead)
        self.context_params = SimpleNamespace(
            n_seq_max=self._ctx.n_seq_max(),
            n_ctx=self._n_ctx,
            n_batch=self.n_batch,
            n_ubatch=self.n_ubatch,
            options=dict(self._context_options),
        )
        self.model_params = SimpleNamespace(options=dict(self._model_options))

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
        """A second context on the same weights: the dedicated vision path's private context (the fork's
        _create_vision_instance copies the primary and builds a context with n_ctx / n_seq_max changed; this is
        that, with the shared model never freed by the sibling)."""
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
        sib._context_options = dict(
            self._context_options, n_ctx=int(n_ctx), n_seq_max=int(n_seq_max)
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

    def n_ctx_train(self) -> int:
        return self._model.n_ctx_train()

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
        """The fork 0.4.x meaning: the ledger AND every sequence's native memory (LLMVP calls soft_reset instead)."""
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
                    raise RuntimeError(
                        f"Llama.eval(decode): Fatal Decode Error at Pos {failed}, Batch size {size}: "
                        f"{exc}"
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

    # ---- generate (a port of the fork's Llama.generate for reset=False, no speculation) ---------------------------

    def generate(
        self,
        tokens: Sequence[int],
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        temp: float = 0.80,
        dynatemp_range: float = 0.0,
        dynatemp_exponent: float = 1.0,
        top_n_sigma: float = -1.00,
        min_keep: int = 0,
        penalty_last_n: int = 64,
        repeat_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        present_penalty: float = 0.0,
        reset: bool = True,
        mirostat_mode: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        xtc_threshold: float = 0.1,
        xtc_probability: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n: int = 64,
        dry_seq_breakers: Optional[List[str]] = None,
        adaptive_target: float = -1.0,
        adaptive_decay: float = 0.9,
        use_infill: bool = False,
        ignore_eos: bool = False,
        logit_bias: Optional[dict] = None,
        logits_processor: Any = None,
        stopping_criteria: Any = None,
        grammar: Any = None,
        grammar_lazy: bool = False,
        seed: Optional[int] = None,
        reasoning_budget: int = -1,
        reasoning_start: str = "<think>",
        reasoning_end: str = "</think>",
        reasoning_budget_message: Optional[str] = None,
        reasoning_start_in_prompt: bool = False,
        reasoning_start_max_tokens: Optional[int] = 32,
    ):
        """Append tokens after the ledger (reset=False), then yield sampled tokens, evaluating each before the next
        is sampled: the fork's loop without its prefix matching, speculation, LoRAs or checkpoints. A token yielded
        last is sampled but not evaluated, as in the fork. The same signature as the fork's, so an argument the
        fork would refuse is refused here too."""
        from .sampling import (
            CommonSamplerType,
            CustomSampler,
            LogitBias,
            SamplingContext,
            SamplingParams,
        )

        if reset:
            raise NotImplementedError(
                "OuroLlama.generate: reset=True (the fork's prefix matching) is not ported; LLMVP passes reset=False"
            )
        gram = ""
        root = "root"
        triggers: list = []
        if grammar:
            if isinstance(grammar, str):
                gram = grammar
            else:
                gram = getattr(grammar, "grammar", "") or getattr(
                    grammar, "_grammar", ""
                )
                root = getattr(grammar, "root", "root")
                triggers = list(getattr(grammar, "triggers", []) or [])
        params = SamplingParams(
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            typical_p=typical_p,
            temp=temp,
            top_n_sigma=top_n_sigma,
            min_keep=min_keep,
            dynatemp_range=dynatemp_range,
            dynatemp_exponent=dynatemp_exponent,
            penalty_last_n=penalty_last_n,
            penalty_repeat=repeat_penalty,
            penalty_freq=frequency_penalty,
            penalty_present=present_penalty,
            mirostat=mirostat_mode,
            mirostat_tau=mirostat_tau,
            mirostat_eta=mirostat_eta,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            dry_sequence_breakers=(
                list(dry_seq_breakers)
                if dry_seq_breakers is not None
                else ["\n", ":", '"', "*"]
            ),
            adaptive_target=adaptive_target,
            adaptive_decay=adaptive_decay,
            ignore_eos=ignore_eos,
            logit_bias=[
                LogitBias(int(t), float(b)) for t, b in (logit_bias or {}).items()
            ],
            grammar=gram,
            grammar_root=root,
            grammar_triggers=triggers,
            grammar_lazy=grammar_lazy,
            seed=seed if seed is not None else self._seed,
            reasoning_budget=reasoning_budget,
            reasoning_start=reasoning_start,
            reasoning_end=reasoning_end,
            reasoning_budget_message=reasoning_budget_message,
            reasoning_start_in_prompt=reasoning_start_in_prompt,
            reasoning_start_max_tokens=reasoning_start_max_tokens,
        )
        if logits_processor:

            def adapter(cur) -> None:
                new_scores = logits_processor(self.input_ids, self.scores[0, :])
                for i in range(int(cur.size)):
                    tid = cur.data[i].id
                    if tid < len(new_scores):
                        cur.data[i].logit = new_scores[tid]

            params.custom_samplers.append(CustomSampler(adapter))
            if CommonSamplerType.CUSTOM not in params.samplers:
                params.samplers.insert(3, CommonSamplerType.CUSTOM)
        if self._sampling_ctx is not None:
            self._sampling_ctx.close()
            self._sampling_ctx = None
        self._sampling_ctx = SamplingContext(params, self._model)
        copy_logits = logits_processor is not None or stopping_criteria is not None
        sample_idx = self.n_tokens + len(tokens) - 1
        tokens = list(tokens)
        while True:
            if tokens:
                self.eval(tokens, copy_logits=copy_logits)
            while sample_idx < self.n_tokens:
                out_idx = sample_idx - self._last_eval_output_start
                if not 0 <= out_idx < self._last_eval_output_count:
                    raise RuntimeError(
                        "Llama.generate: sampling index is outside the most recent decode output batch"
                    )
                token = self._sampling_ctx.sample(self._ctx, idx=out_idx)
                self._sampling_ctx.accept(token, grammar is not None)
                sample_idx += 1
                if stopping_criteria is not None and stopping_criteria(
                    self.input_ids[:sample_idx], self.scores[0, :]
                ):
                    return
                tokens_or_none = yield token
                tokens.clear()
                tokens.append(token)
                if tokens_or_none is not None:
                    tokens.extend(tokens_or_none)
