"""The sampler chain ouro_llama builds and applies (ouro_llama/sampling.py).

Every stream the batched engine samples, and the private vision loop, goes
through ``SamplingContext``: ``_build_sampler_chain`` turns SamplingParams into
llama.cpp's chain, in common_sampler_init's order, and ``sample`` applies the
grammar first, then the chain. None of it is seen elsewhere: the suite's test
binding samples nothing, the parity gate runs this same Python on both sides
and the stream gate compares at temperature 0 only. A reordered or dropped
sampler (the logit bias, the penalties, DRY, CUSTOM in its slot, the final
mirostat / adaptive-p / greedy / dist) changes every answer at temperature > 0
with nothing failing anywhere.

The shim is replaced by a recording library: each ``ouro_sampler_<kind>``
returns a handle naming its kind and arguments, the chain records what is
added to it, and applying the chain adds its logit bias (as the shim's
logit-bias sampler does) and selects the best logit.
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from ouro_llama import sampling as S
from ouro_llama.sampling import CommonSamplerType as T

N_VOCAB = 8


class _Lib:
    """The shim's sampler calls, recorded."""

    def __init__(self) -> None:
        self.chain: list = []  # what was added to the chain, in order
        self.applied: list = []  # handles applied by sample(), in order
        self.chose_from: dict = {}  # token -> logit, as the chain selected

    def ouro_sampler_chain_new(self, no_perf):
        return "chain"

    def ouro_sampler_chain_add(self, chain, handle):
        self.chain.append(handle)

    def ouro_sampler_chain_n(self, chain):
        return len(self.chain)

    def ouro_sampler_grammar(self, model, text, root):
        return ("grammar", text.decode())

    def ouro_sampler_apply(self, handle, ref):
        self.applied.append(handle[0] if isinstance(handle, tuple) else handle)
        arr = ref._obj
        if handle == "chain":
            for added in self.chain:  # the chain's logit-bias sampler
                if added[0] == "logit_bias":
                    bias = dict(zip(added[2], added[3]))
                    for i in range(arr.size):
                        arr.data[i].logit += bias.get(arr.data[i].id, 0.0)
            logits = [arr.data[i].logit for i in range(arr.size)]
            self.chose_from = {arr.data[i].id: logits[i] for i in range(arr.size)}
            arr.selected = int(np.argmax(logits))
        elif isinstance(handle, tuple) and handle[0] == "grammar":
            for i in range(arr.size):  # the grammar allows token 5 alone
                if arr.data[i].id != 5:
                    arr.data[i].logit = float("-inf")

    def __getattr__(self, name):
        if not name.startswith("ouro_sampler_"):
            raise AttributeError(name)
        kind = name[len("ouro_sampler_") :]

        def make(*args):
            if kind == "logit_bias":
                n_vocab, n, toks, vals = args
                return (kind, n_vocab, list(toks)[:n], list(vals)[:n])
            return (kind, *args)

        return make


@pytest.fixture
def lib(monkeypatch):
    rec = _Lib()
    bundle = SimpleNamespace(lib=rec, last_error=lambda: "")
    monkeypatch.setattr(S, "loaded", lambda: bundle)
    return rec


def _model():
    return SimpleNamespace(n_vocab=N_VOCAB, h="model", int=lambda key: 4096)


def _chain(lib, **params) -> list:
    S.SamplingContext(S.SamplingParams(**params), _model())
    return [h[0] for h in lib.chain]


TRUNCATORS = ["top_n_sigma", "top_k", "typical", "top_p", "min_p", "xtc", "temp"]


@pytest.mark.parametrize(
    "params, tail",
    [
        ({}, "dist"),
        ({"temp": 0.0}, "greedy"),
        ({"mirostat": 1}, "mirostat"),
        ({"mirostat": 2}, "mirostat_v2"),
        ({"samplers": [*S.SamplingParams().samplers, T.ADAPTIVE_P]}, "adaptive_p"),
    ],
    ids=["dist", "temp-0-greedy", "mirostat-1", "mirostat-2", "adaptive-p"],
)
def test_the_chain_is_common_sampler_inits_order(lib, params, tail):
    assert _chain(lib, **params) == ["penalties", "dry", *TRUNCATORS, tail]


def test_each_sampler_gets_its_own_settings(lib):
    S.SamplingContext(
        S.SamplingParams(
            seed=11,
            top_k=20,
            top_p=0.9,
            min_p=0.05,
            min_keep=1,
            temp=0.7,
            penalty_last_n=128,
            repeat_penalty=1.1,
            penalty_freq=0.2,
            presence_penalty=0.3,
            dry_multiplier=0.8,
            dry_base=1.75,
            dry_allowed_length=3,
            dry_penalty_last_n=-1,
        ),
        _model(),
    )
    got = {h[0]: h[1:] for h in lib.chain}
    assert got["penalties"] == (N_VOCAB, 128, 1.1, 0.2, 0.3)
    assert got["dry"][:5] == ("model", 0.8, 1.75, 3, -1)
    assert (got["top_k"], got["top_p"], got["min_p"]) == ((20,), (0.9, 1), (0.05, 1))
    assert got["temp"] == (0.7,) and got["dist"] == (11,)


def test_a_custom_sampler_sits_in_its_slot(lib):
    custom = S.CustomSampler(apply_func=lambda arr: None, name="ban")
    samplers = list(S.SamplingParams().samplers)
    samplers.insert(3, T.CUSTOM)
    chain = _chain(lib, samplers=samplers, custom_samplers=[custom])
    assert chain == [
        "penalties",
        "dry",
        "top_n_sigma",
        "custom",
        *TRUNCATORS[1:],
        "dist",
    ]
    assert custom.owned_by_chain


def test_the_logit_bias_leads_the_chain(lib):
    bias = [S.LogitBias(3, float("-inf")), S.LogitBias(4, 2.0)]
    assert _chain(lib, logit_bias=bias)[0] == "logit_bias"
    assert lib.chain[0][1:] == (N_VOCAB, [3, 4], [float("-inf"), 2.0])


def test_penalty_last_n_minus_one_is_the_trained_context(lib):
    S.SamplingContext(S.SamplingParams(penalty_last_n=-1), _model())
    assert lib.chain[0] == ("penalties", N_VOCAB, 4096, 1.0, 0.0, 0.0)


# ── sample(): the grammar, then the chain (the bias leads it) ─────────


class _Ctx:
    """A context whose logits row is ``logits`` for every index."""

    def __init__(self, logits):
        self.row = (ctypes.c_float * N_VOCAB)(*logits)

    def get_logits_ith(self, idx):
        return ctypes.cast(self.row, ctypes.POINTER(ctypes.c_float))


def test_sample_applies_the_bias_and_the_chain(lib):
    sc = S.SamplingContext(
        S.SamplingParams(logit_bias=[S.LogitBias(7, float("-inf"))]), _model()
    )
    # token 7 has the best logit and is banned: the chain picks the next best
    assert sc.sample(_Ctx([0, 1, 2, 3, 4, 5, 6, 9]), idx=0) == 6
    assert lib.applied == ["chain"]


def test_a_finite_bias_counts_once(lib):
    """A moderate bias is the bias once. Until 2026-12-14 sample() added it to
    the candidates and the chain's own sampler added it again: +4 on token 3
    read as +8 and overtook token 7, which +4 does not reach."""
    sc = S.SamplingContext(S.SamplingParams(logit_bias=[S.LogitBias(3, 4.0)]), _model())
    assert sc.sample(_Ctx([0, 1, 2, 3, 4, 5, 6, 9]), idx=0) == 7
    assert lib.chose_from[3] == 3 + 4.0 and lib.chose_from[7] == 9


def test_a_grammar_narrows_the_candidates_before_the_chain(lib):
    sc = S.SamplingContext(S.SamplingParams(grammar="root ::= x"), _model())
    assert sc.sample(_Ctx([0, 1, 2, 3, 4, 5, 6, 9]), idx=0) == 5
    assert lib.applied == ["grammar", "chain"]
