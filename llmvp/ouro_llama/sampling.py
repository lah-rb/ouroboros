"""Sampling over the shim: a port of the llama-cpp-python fork's LlamaSamplingParams / LlamaSamplingContext,
LlamaSampler, CustomSampler, GrammarSampler and LlamaTokenDataArray (fork 0.4.2, _internals.py), kept step for step
so LLMVP's batched engine samples exactly as before (dev/llama_bindings/PLAN.md, M2).

Carried over on purpose, to be changed only after the migration: the logit bias is applied twice when set (once
by the chain's logit-bias sampler, once added to the candidates before the chain runs, as the fork's sample()
does), so a finite bias counts double; -inf bans are unaffected.

Fixed rather than carried: a sampler that narrows the candidates by moving their data pointer (XTC does) made the
fork read the token at the unmoved index (a wrong token) and, since the pointer was never reset, write past its
buffer on the next step (heap corruption; dev/llama_bindings/RESULTS.md, M2). Here the pointer is reset with the
logits and the token is read through it, as llama.cpp's own sampling does; for every chain that does not move the
pointer (all LLMVP uses: XTC is off unless xtc_probability > 0) this is the fork's result exactly.

Not ported: the fork's ReasoningBudgetSampler (no LLMVP config sets reasoning_budget, and the fork's version turns
logits into NaN); a SamplingParams with reasoning_budget >= 0 raises. Lazy grammars take their triggers directly
(regex strings or token ids) rather than through the fork's Python GBNF parser.
"""

from __future__ import annotations

import ctypes
import enum
from collections import deque
from ctypes import c_char_p, c_float, c_int32
from dataclasses import dataclass, field
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Set

import numpy as np

from ._lib import (
    ACCEPT_CB,
    APPLY_CB,
    RESET_CB,
    OuroError,
    TokenData,
    TokenDataArray,
    loaded,
)

DEFAULT_SEED = 0xFFFFFFFF  # LLAMA_DEFAULT_SEED


class CommonSamplerType(enum.IntEnum):
    NONE = 0
    DRY = 1
    TOP_K = 2
    TOP_P = 3
    MIN_P = 4
    TYPICAL_P = 6
    TEMPERATURE = 7
    XTC = 8
    INFILL = 9
    PENALTIES = 10
    TOP_N_SIGMA = 11
    ADAPTIVE_P = 12
    CUSTOM = 99


class LogitBias(NamedTuple):
    token: int
    bias: float


@dataclass
class SamplingParams:
    """The fork's LlamaSamplingParams, field for field (defaults included)."""

    seed: int = DEFAULT_SEED
    n_prev: int = 64
    n_probs: int = 0
    min_keep: int = 0
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    typical_p: float = 1.00
    temp: float = 0.80
    dynatemp_range: float = 0.00
    dynatemp_exponent: float = 1.00
    penalty_last_n: int = 64
    penalty_repeat: float = 1.0
    penalty_freq: float = 0.00
    penalty_present: float = 0.00
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 64
    adaptive_target: float = -1.0
    adaptive_decay: float = 0.90
    mirostat: int = 0
    top_n_sigma: float = -1.00
    mirostat_tau: float = 5.00
    mirostat_eta: float = 0.10
    ignore_eos: bool = False
    no_perf: bool = False
    timing_per_token: bool = False
    backend_sampling: bool = False
    user_sampling_config: int = 0
    dry_sequence_breakers: List[str] = field(
        default_factory=lambda: ["\n", ":", '"', "*"]
    )
    reasoning_budget: int = -1
    reasoning_start: str = "<think>"
    reasoning_end: str = "</think>"
    reasoning_budget_message: Optional[str] = None
    reasoning_start_in_prompt: bool = False
    reasoning_start_max_tokens: Optional[int] = 32
    custom_samplers: List["CustomSampler"] = field(default_factory=list)
    samplers: List[CommonSamplerType] = field(
        default_factory=lambda: [
            CommonSamplerType.PENALTIES,
            CommonSamplerType.DRY,
            CommonSamplerType.TOP_N_SIGMA,
            CommonSamplerType.TOP_K,
            CommonSamplerType.TYPICAL_P,
            CommonSamplerType.TOP_P,
            CommonSamplerType.MIN_P,
            CommonSamplerType.XTC,
            CommonSamplerType.TEMPERATURE,
        ]
    )
    grammar: str = ""
    grammar_lazy: bool = False
    grammar_triggers: List[Any] = field(default_factory=list)
    preserved_tokens: Set[int] = field(default_factory=set)
    logit_bias: List[Any] = field(default_factory=list)  # items with .token and .bias
    logit_bias_eog: List[Any] = field(default_factory=list)
    grammar_root: str = "root"

    @property
    def has_logit_bias(self) -> bool:
        return len(self.logit_bias) > 0


class TokenDataArrayBuffer:
    """The fork's LlamaTokenDataArray: a numpy buffer of (id, logit, p) and the C array struct over it."""

    def __init__(self, *, n_vocab: int):
        self.n_vocab = n_vocab
        self.candidates_data = np.empty(
            self.n_vocab,
            dtype=np.dtype(
                [("id", np.intc), ("logit", np.single), ("p", np.single)], align=True
            ),
        )
        self._id_view = self.candidates_data["id"]
        self._logit_view = self.candidates_data["logit"]
        self._p_view = self.candidates_data["p"]
        self._default_ids = np.arange(self.n_vocab, dtype=np.intc)
        self._id_view[:] = self._default_ids
        self._base = self.candidates_data.ctypes.data_as(ctypes.POINTER(TokenData))
        self.candidates = TokenDataArray(
            data=self._base,
            size=self.n_vocab,
            selected=-1,
            sorted=False,
        )

    def copy_logits(self, logits) -> None:
        self._logit_view[:] = logits
        self._id_view[:] = self._default_ids
        self.candidates.data = self._base  # a sampler may have moved it (XTC)
        self.candidates.size = self.n_vocab
        self.candidates.sorted = False
        self.candidates.selected = -1

    def close(self) -> None:
        self.candidates_data = None
        self._id_view = self._logit_view = self._p_view = None
        self._default_ids = None
        self._base = None
        self.candidates = None


class CustomSampler:
    """A sampler backed by Python callbacks (the fork's CustomSampler). apply_func gets the TokenDataArray struct
    (`.data[i].id`, `.data[i].logit`, `.size`); accept_func the accepted token; reset_func nothing.
    """

    def __init__(
        self,
        apply_func: Callable[[TokenDataArray], None],
        accept_func: Optional[Callable[[int], None]] = None,
        reset_func: Optional[Callable[[], None]] = None,
        free_func: Optional[Callable[[], None]] = None,
        clone_func: Optional[Callable[[], Any]] = None,
        name: str = "custom",
    ):
        if not callable(apply_func):
            raise TypeError("apply_func must be callable")
        self.b = loaded()
        self.apply_func = apply_func
        self.name_bytes = name.encode("utf-8")
        self._free_func = free_func

        def _apply(cur_p, _user):
            if cur_p:
                self.apply_func(cur_p.contents)

        def _accept(token, _user):
            if accept_func:
                accept_func(int(token))

        def _reset(_user):
            if reset_func:
                reset_func()

        self._cb_apply = APPLY_CB(_apply)
        self._cb_accept = ACCEPT_CB(_accept)
        self._cb_reset = RESET_CB(_reset)
        self.sampler_p = self.b.lib.ouro_sampler_custom(
            self.name_bytes, self._cb_apply, self._cb_accept, self._cb_reset, None
        )
        if not self.sampler_p:
            raise RuntimeError("Failed to initialize custom sampler")
        self.owned_by_chain = False

    def get_sampler(self):
        return self.sampler_p

    def close(self) -> None:
        # a sampler added to a chain is freed with the chain; the callbacks stay referenced until then
        if getattr(self, "sampler_p", None) and not self.owned_by_chain:
            self.b.lib.ouro_sampler_free(self.sampler_p)
            if self._free_func:
                self._free_func()
        self.sampler_p = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Sampler:
    """A sampler chain (the fork's LlamaSampler)."""

    def __init__(self, existing=None):
        self.b = loaded()
        self.lib = self.b.lib
        # the fork builds its chain with no_perf = False whatever the params say
        self.sampler = existing if existing else self.lib.ouro_sampler_chain_new(False)
        if not self.sampler:
            raise OuroError(self.b.last_error())
        self.samplers: list = []
        self.custom_samplers: list = []
        self._keep_alive: list = []

    def _add_sampler(self, s) -> None:
        if not s:
            raise RuntimeError(f"Failed to initialize sampler: {self.b.last_error()}")
        self.lib.ouro_sampler_chain_add(self.sampler, s)
        self.samplers.append(s)

    def accept(self, token: int) -> None:
        if token is None:
            raise RuntimeError("Sampler returned None token")
        if token < 0:
            raise RuntimeError(f"Invalid token sampled: {token}")
        self.lib.ouro_sampler_accept(self.sampler, token)

    def clone(self) -> "Sampler":
        if self.custom_samplers:
            raise RuntimeError(
                "a chain holding a custom (Python) sampler cannot be cloned"
            )
        c = self.lib.ouro_sampler_clone(self.sampler)
        if not c:
            raise RuntimeError(f"Failed to clone sampler chain: {self.b.last_error()}")
        return Sampler(existing=c)

    def sample(self, ctx, idx: int = -1) -> int:
        return int(self.lib.ouro_sampler_sample(self.sampler, ctx.h, idx))

    def reset(self) -> None:
        self.lib.ouro_sampler_reset(self.sampler)

    def close(self) -> None:
        if getattr(self, "sampler", None):
            self.lib.ouro_sampler_free(self.sampler)
            self.sampler = None
        self.samplers = []
        self.custom_samplers = []
        self._keep_alive = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def add_greedy(self):
        self._add_sampler(self.lib.ouro_sampler_greedy())

    def add_dist(self, seed: int):
        self._add_sampler(self.lib.ouro_sampler_dist(seed & 0xFFFFFFFF))

    def add_top_k(self, k: int):
        self._add_sampler(self.lib.ouro_sampler_top_k(k))

    def add_top_p(self, p: float, min_keep: int):
        self._add_sampler(self.lib.ouro_sampler_top_p(p, min_keep))

    def add_min_p(self, p: float, min_keep: int):
        self._add_sampler(self.lib.ouro_sampler_min_p(p, min_keep))

    def add_typical(self, p: float, min_keep: int):
        self._add_sampler(self.lib.ouro_sampler_typical(p, min_keep))

    def add_temp(self, temp: float):
        self._add_sampler(self.lib.ouro_sampler_temp(temp))

    def add_temp_ext(self, t: float, delta: float, exponent: float):
        self._add_sampler(self.lib.ouro_sampler_temp_ext(t, delta, exponent))

    def add_xtc(self, p: float, t: float, min_keep: int, seed: int):
        self._add_sampler(self.lib.ouro_sampler_xtc(p, t, min_keep, seed & 0xFFFFFFFF))

    def add_top_n_sigma(self, n: float):
        self._add_sampler(self.lib.ouro_sampler_top_n_sigma(n))

    def add_mirostat(self, n_vocab: int, seed: int, tau: float, eta: float, m: int):
        self._add_sampler(
            self.lib.ouro_sampler_mirostat(n_vocab, seed & 0xFFFFFFFF, tau, eta, m)
        )

    def add_mirostat_v2(self, seed: int, tau: float, eta: float):
        self._add_sampler(
            self.lib.ouro_sampler_mirostat_v2(seed & 0xFFFFFFFF, tau, eta)
        )

    def add_grammar(self, model, grammar: str, root: str = "root"):
        self._add_sampler(
            self.lib.ouro_sampler_grammar(model.h, grammar.encode(), root.encode())
        )

    def add_penalties(
        self, n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present
    ):
        self._add_sampler(
            self.lib.ouro_sampler_penalties(
                n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present
            )
        )

    def add_dry(
        self, model, multiplier, base, allowed_len, last_n, breakers: Sequence[str]
    ):
        c_breakers = (c_char_p * len(breakers))(*[b.encode("utf-8") for b in breakers])
        self._add_sampler(
            self.lib.ouro_sampler_dry(
                model.h,
                multiplier,
                base,
                allowed_len,
                last_n,
                c_breakers,
                len(breakers),
            )
        )

    def add_logit_bias(self, n_vocab: int, biases: Sequence[Any]):
        if not biases:
            return
        toks = (c_int32 * len(biases))(*[int(b.token) for b in biases])
        vals = (c_float * len(biases))(*[float(b.bias) for b in biases])
        self._add_sampler(
            self.lib.ouro_sampler_logit_bias(n_vocab, len(biases), toks, vals)
        )

    def add_infill(self, model):
        self._add_sampler(self.lib.ouro_sampler_infill(model.h))

    def add_adaptive_p(self, target: float, decay: float, seed: int):
        self._add_sampler(
            self.lib.ouro_sampler_adaptive_p(target, decay, seed & 0xFFFFFFFF)
        )

    def add_custom(self, custom: CustomSampler):
        if not isinstance(custom, CustomSampler):
            raise TypeError("add_custom expects a CustomSampler instance")
        self._add_sampler(custom.get_sampler())
        custom.owned_by_chain = True
        self.custom_samplers.append(
            [self.lib.ouro_sampler_chain_n(self.sampler) - 1, custom]
        )
        self._keep_alive.append(custom)

    def get_seed(self) -> int:
        return int(self.lib.ouro_sampler_get_seed(self.sampler))


class GrammarSampler:
    """A grammar kept outside the chain (the fork's GrammarSampler): applied first or used to reject."""

    def __init__(
        self,
        model,
        grammar_str: str,
        lazy: bool = False,
        triggers=None,
        root: str = "root",
    ):
        if model is None:
            raise ValueError("model must not be None")
        self.b = loaded()
        lib = self.b.lib
        self.model = model
        if lazy:
            if not triggers:
                raise ValueError("lazy grammar requires at least one trigger")
            patterns, tokens = [], []
            for t in triggers:
                if isinstance(t, str):
                    if "\x00" in t:
                        raise ValueError(
                            "trigger patterns must contain no NUL characters"
                        )
                    patterns.append(t.encode("utf-8"))
                elif type(t) is int:
                    tokens.append(t)
                else:
                    raise TypeError(
                        "grammar triggers must be regex strings or token integers"
                    )
            c_pat = (c_char_p * len(patterns))(*patterns)
            c_tok = (c_int32 * len(tokens))(*tokens)
            self.grammar = lib.ouro_sampler_grammar_lazy(
                model.h,
                grammar_str.encode(),
                root.encode(),
                c_pat,
                len(patterns),
                c_tok,
                len(tokens),
            )
        else:
            self.grammar = lib.ouro_sampler_grammar(
                model.h, grammar_str.encode(), root.encode()
            )
        if not self.grammar:
            raise RuntimeError("Failed to initialize grammar sampler")

    def apply(self, token_data) -> None:
        self.b.lib.ouro_sampler_apply(self.grammar, token_data)

    def accept(self, token: int) -> None:
        self.b.lib.ouro_sampler_accept(self.grammar, token)

    def reset(self) -> None:
        self.b.lib.ouro_sampler_reset(self.grammar)

    def close(self) -> None:
        if getattr(self, "grammar", None):
            self.b.lib.ouro_sampler_free(self.grammar)
        self.grammar = None
        self.model = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class SamplingContext:
    """The fork's LlamaSamplingContext: the chain built as llama.cpp's common_sampler_init builds it, the grammar
    beside it, sample() / accept() with the fork's exact order of operations."""

    def __init__(
        self,
        params: Optional[SamplingParams] = None,
        model=None,
        _existing_sampler=None,
    ):
        if model is None:
            raise RuntimeError("SamplingContext: model must not be None")
        params = params if params is not None else SamplingParams()
        self.model = model
        self.params = params
        self.prev = None
        self._cur_p = None
        self.sampler_chain = None
        self.grammar_sampler = None
        self.reasoning_budget_sampler = None
        self._logits_view = None
        self._logits_ptr_addr = None
        self.n_vocab = model.n_vocab
        self.b = loaded()
        if self.params.penalty_last_n == -1:
            self.params.penalty_last_n = model.int("n_ctx_train")
        if self.params.penalty_last_n > 0:
            self.params.n_prev = max(self.params.n_prev, self.params.penalty_last_n)
        self.prev = deque(maxlen=max(self.params.n_prev, 32))
        self._single_token = TokenData()
        self._single_array = TokenDataArray(
            data=ctypes.pointer(self._single_token), size=1, selected=-1, sorted=False
        )
        if _existing_sampler:
            self.sampler_chain = _existing_sampler
        else:
            self.sampler_chain = Sampler()
            self._build_sampler_chain()
        if params.grammar:
            self.grammar_sampler = GrammarSampler(
                model,
                params.grammar,
                params.grammar_lazy,
                params.grammar_triggers,
                root=params.grammar_root,
            )

    def _build_sampler_chain(self) -> None:
        s, p, m = self.sampler_chain, self.params, self.model
        use_adaptive_p = False
        if p.logit_bias:
            s.add_logit_bias(m.n_vocab, p.logit_bias)
        if CommonSamplerType.INFILL in p.samplers:
            s.add_infill(m)
        if CommonSamplerType.PENALTIES in p.samplers:
            s.add_penalties(
                self.n_vocab,
                p.penalty_last_n,
                p.penalty_repeat,
                p.penalty_freq,
                p.penalty_present,
            )
        if CommonSamplerType.DRY in p.samplers:
            s.add_dry(
                m,
                p.dry_multiplier,
                p.dry_base,
                p.dry_allowed_length,
                p.dry_penalty_last_n,
                p.dry_sequence_breakers,
            )
        if p.reasoning_budget < -1:
            raise ValueError(
                "SamplingContext: reasoning_budget must be -1, 0, or a positive integer"
            )
        if p.reasoning_budget >= 0:
            raise NotImplementedError(
                "reasoning_budget is not ported to ouro_llama (no LLMVP config sets it; see sampling.py)"
            )
        for stype in p.samplers:
            if stype == CommonSamplerType.CUSTOM:
                for cs in p.custom_samplers or []:
                    s.add_custom(cs)
            elif stype == CommonSamplerType.TOP_K:
                s.add_top_k(p.top_k)
            elif stype == CommonSamplerType.TOP_P:
                s.add_top_p(p.top_p, p.min_keep)
            elif stype == CommonSamplerType.MIN_P:
                s.add_min_p(p.min_p, p.min_keep)
            elif stype == CommonSamplerType.TYPICAL_P:
                s.add_typical(p.typical_p, p.min_keep)
            elif stype == CommonSamplerType.TEMPERATURE:
                s.add_temp(p.temp)
            elif stype == CommonSamplerType.XTC:
                s.add_xtc(p.xtc_probability, p.xtc_threshold, p.min_keep, p.seed)
            elif stype == CommonSamplerType.TOP_N_SIGMA:
                s.add_top_n_sigma(p.top_n_sigma)
            elif stype == CommonSamplerType.ADAPTIVE_P:
                use_adaptive_p = True
        if p.mirostat == 1:
            s.add_mirostat(m.n_vocab, p.seed, p.mirostat_tau, p.mirostat_eta, 100)
        elif p.mirostat == 2:
            s.add_mirostat_v2(p.seed, p.mirostat_tau, p.mirostat_eta)
        elif use_adaptive_p:
            s.add_adaptive_p(p.adaptive_target, p.adaptive_decay, p.seed)
        elif p.temp == 0:
            s.add_greedy()
        else:
            s.add_dist(p.seed)

    def reset(self) -> None:
        self.prev.clear()
        if self.grammar_sampler:
            self.grammar_sampler.reset()
        if self.sampler_chain:
            self.sampler_chain.reset()

    def cp(self) -> "SamplingContext":
        new = SamplingContext(
            self.params, self.model, _existing_sampler=self.sampler_chain.clone()
        )
        new.prev = self.prev.copy()
        return new

    def accept(self, token: int, accept_grammar: bool) -> None:
        if self.grammar_sampler and accept_grammar:
            self.grammar_sampler.accept(token)
        self.sampler_chain.accept(token)
        self.prev.append(token)

    def sample(
        self, ctx, idx: int = -1, grammar_first: bool = True, logits=None
    ) -> int:
        lib = self.b.lib
        # (the fork first asks for a backend-sampled token; ouro_llama never attaches backend samplers)
        if logits is None:
            ptr = ctx.get_logits_ith(idx)
            addr = ctypes.addressof(ptr.contents)
            if self._logits_ptr_addr != addr:
                self._logits_view = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))
                self._logits_ptr_addr = addr
            logits_array = self._logits_view
        else:
            if logits.shape != (self.n_vocab,):
                raise ValueError("Sampling logits must contain the full vocabulary")
            logits_array = logits
        if self._cur_p is None:
            self._cur_p = TokenDataArrayBuffer(n_vocab=self.n_vocab)
        cur_p = self._cur_p
        cur_p.copy_logits(logits_array)
        if (
            self.params.logit_bias
        ):  # the fork adds the bias here as well as in the chain (see the module note)
            for item in self.params.logit_bias:
                cur_p._logit_view[item.token] += item.bias
        chain = self.sampler_chain.sampler
        if self.grammar_sampler and grammar_first:
            lib.ouro_sampler_apply(
                self.grammar_sampler.grammar, ctypes.byref(cur_p.candidates)
            )
            lib.ouro_sampler_apply(chain, ctypes.byref(cur_p.candidates))
            return int(cur_p.candidates.data[cur_p.candidates.selected].id)
        lib.ouro_sampler_apply(chain, ctypes.byref(cur_p.candidates))
        token = int(cur_p.candidates.data[cur_p.candidates.selected].id)
        if self.grammar_sampler:
            self._single_token.id = token
            self._single_token.logit = 1.0
            self._single_token.p = 0.0
            self._single_array.selected = -1
            self._single_array.sorted = False
            lib.ouro_sampler_apply(
                self.grammar_sampler.grammar, ctypes.byref(self._single_array)
            )
            if not np.isneginf(self._single_token.logit):
                return token
            cur_p.copy_logits(logits_array)
            lib.ouro_sampler_apply(
                self.grammar_sampler.grammar, ctypes.byref(cur_p.candidates)
            )
            lib.ouro_sampler_apply(chain, ctypes.byref(cur_p.candidates))
            token = int(cur_p.candidates.data[cur_p.candidates.selected].id)
        return token

    def close(self) -> None:
        if getattr(self, "grammar_sampler", None):
            self.grammar_sampler.close()
            self.grammar_sampler = None
        if getattr(self, "sampler_chain", None):
            self.sampler_chain.close()
            self.sampler_chain = None
        if getattr(self, "_cur_p", None) is not None:
            self._cur_p.close()
            self._cur_p = None
        if getattr(self, "prev", None) is not None:
            self.prev.clear()
            self.prev = None
        self._logits_view = None
        self._logits_ptr_addr = None
        self._single_token = None
        self._single_array = None
        self.model = None
        self.params = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def last(self) -> Optional[int]:
        return self.prev[-1] if self.prev else None

    def prev_str(self, ctx_main, n: int) -> str:
        if not self.prev:
            return ""
        last_n = list(self.prev)[-n:]
        return self.model.detokenize(last_n).decode("utf-8", errors="replace")
