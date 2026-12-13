"""The private vision path's sampling: the backend's sampling dict, as the
vision loop (``generate_stream_sync``) hands it to ``OuroLlama.generate``,
reaches ouro's ``SamplingParams`` for every knob a config can set."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import RecordingCtx, make_config, make_generate_backend
from ouro_llama import compat
from ouro_llama import sampling as ol_sampling


class _ScriptedSamplingContext:
    """ouro's SamplingContext without the shim: records the params it was
    built with and samples the class's script."""

    built: list = []
    script: list = []

    def __init__(self, params, model) -> None:
        self.params = params
        self._left = list(self.script)
        type(self).built.append(params)

    def sample(self, ctx, idx=-1) -> int:
        return self._left.pop(0)

    def accept(self, token, accept_grammar) -> None:
        pass

    def close(self) -> None:
        pass


class _VisionOuro(compat.OuroLlama):
    """A private vision context with the real ``generate`` and a ledger-only
    ``eval`` (nothing is decoded)."""

    def __init__(self) -> None:
        self._n_vocab = 100
        self._n_ctx = 4096
        self.n_tokens = 0
        self.n_keep = 256
        self.input_ids = np.zeros(self._n_ctx, dtype=np.intc)
        self.scores = np.zeros((1, self._n_vocab), dtype=np.single)
        self._model = SimpleNamespace(vocab=object())
        self._ctx = RecordingCtx(can_shift=True)
        self._batch = None
        self._seed = 1234
        self._sampling_ctx = None
        self._owns_model = False
        self._persona = "default"

    def eval(self, tokens, copy_logits=True, **_ignored) -> None:
        tokens = [int(t) for t in tokens]
        self._last_eval_output_start = self.n_tokens
        self._last_eval_output_count = len(tokens)
        self.input_ids[self.n_tokens : self.n_tokens + len(tokens)] = tokens
        self.n_tokens += len(tokens)

    def detokenize(self, tokens, prev_tokens=None, special=False) -> bytes:
        return b"x" * len(list(tokens))


@pytest.fixture
def scripted(monkeypatch, ouro_test_binding):
    """Token 0 ends the generation; the sampler yields 7 then 0."""
    ouro_test_binding.eog = lambda t: t == 0
    _ScriptedSamplingContext.built = []
    _ScriptedSamplingContext.script = [7, 0]
    monkeypatch.setattr(ol_sampling, "SamplingContext", _ScriptedSamplingContext)
    return _ScriptedSamplingContext


def _vision_params(generation: dict):
    backend = make_generate_backend(make_config(generation_extra=generation))
    list(
        backend.generate_stream_sync(
            _VisionOuro(), [5, 6], 10, 0.7, static_in_prompt=False
        )
    )
    assert len(_ScriptedSamplingContext.built) == 1
    return _ScriptedSamplingContext.built[0]


def test_a_config_with_penalty_freq_serves_a_vision_request(scripted):
    params = _vision_params({"penalty_freq": 0.3})
    assert params.penalty_freq == pytest.approx(0.3)


def test_every_configured_knob_reaches_the_vision_sampler(scripted):
    params = _vision_params(
        {
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.1,
            "penalty_last_n": 256,
            "penalty_freq": 0.2,
            "dry_multiplier": 0.8,
            "logit_bias": {19: -100.0},
        }
    )
    assert (params.temp, params.top_p, params.top_k, params.min_p) == (
        pytest.approx(0.7),
        pytest.approx(0.8),
        20,
        0.0,
    )
    assert params.presence_penalty == pytest.approx(1.5)
    assert params.repeat_penalty == pytest.approx(1.1)
    assert params.penalty_last_n == 256
    assert params.penalty_freq == pytest.approx(0.2)
    assert (params.dry_multiplier, params.dry_base, params.dry_allowed_length) == (
        pytest.approx(0.8),
        pytest.approx(1.75),
        2,
    )
    assert params.dry_penalty_last_n == -1
    assert [(b.token, b.bias) for b in params.logit_bias] == [(19, -100.0)]
    assert params.seed == 1234


#: (generation config, temperature) -> the SamplingParams fields the vision
#: path samples with, beyond SamplingParams' own defaults and the context's
#: seed (1234). Pinned when the vision loop's sampler moved from
#: OuroLlama.generate's own keyword translation to build_sampling_params,
#: the one the batched engine uses: both gave exactly these.
_PINNED = [
    ({}, 0.7, {"temp": 0.7}),
    (
        {"top_k": 0, "min_p": 0.0, "top_p": 1.0},
        1.0,
        {"temp": 1.0, "top_k": 0, "min_p": 0.0, "top_p": 1.0},
    ),
    (
        {
            "presence_penalty": 1.5,
            "repeat_penalty": 1.1,
            "penalty_last_n": 256,
            "penalty_freq": 0.2,
        },
        0.6,
        {
            "temp": 0.6,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.1,
            "penalty_last_n": 256,
            "penalty_freq": 0.2,
        },
    ),
    (
        {"dry_multiplier": 0.8},
        0.7,
        {
            "temp": 0.7,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": -1,
        },
    ),
    (
        {
            "dry_multiplier": 0.5,
            "dry_base": 2.0,
            "dry_allowed_length": 4,
            "dry_penalty_last_n": 512,
        },
        0.7,
        {
            "temp": 0.7,
            "dry_multiplier": 0.5,
            "dry_base": 2.0,
            "dry_allowed_length": 4,
            "dry_penalty_last_n": 512,
        },
    ),
    (
        {"logit_bias": {19: -100.0, 25: float("-inf")}},
        0.7,
        {
            "temp": 0.7,
            "logit_bias": [
                ol_sampling.LogitBias(19, -100.0),
                ol_sampling.LogitBias(25, float("-inf")),
            ],
        },
    ),
    (
        {
            "top_k": 20,
            "top_p": 0.8,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.05,
            "penalty_last_n": 512,
            "penalty_freq": 0.1,
            "dry_multiplier": 0.8,
            "dry_penalty_last_n": 0,
            "logit_bias": {7: 2.0},
        },
        0.9,
        {
            "temp": 0.9,
            "top_k": 20,
            "top_p": 0.8,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.05,
            "penalty_last_n": 512,
            "penalty_freq": 0.1,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 0,
            "logit_bias": [ol_sampling.LogitBias(7, 2.0)],
        },
    ),
]


@pytest.mark.parametrize("generation,temperature,fields", _PINNED)
def test_the_vision_sampler_is_pinned(scripted, generation, temperature, fields):
    backend = make_generate_backend(make_config(generation_extra=generation))
    list(
        backend.generate_stream_sync(
            _VisionOuro(), [5, 6], 10, temperature, static_in_prompt=False
        )
    )
    (params,) = scripted.built
    assert params == ol_sampling.SamplingParams(seed=1234, **fields)
