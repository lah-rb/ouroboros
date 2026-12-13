"""Shared builders for the llmvp suite (TESTING.md roadmap, 2026-07-21).

``make_config`` is the canonical minimal-valid Config builder (promoted
from test_batched_engine's local ``_cfg``); ``schema_config`` builds an
unvalidated double from the real schema (every unset field the schema's
default) for backend doubles that set only a few fields; ``installed_config`` installs
it as the process config and restores the prior one afterwards — the
pattern for API-layer tests that exercise module-level config views.
New shared fakes/fixtures go here, not in individual files.

The suite runs without the llama-cpp-python fork (2026-12-11, the fork-drop
plan's stage 2f; the fork left LLMVP itself in stage 4, the same day): every
test sees ``inference.llama_compat`` pinned to the test binding below
(``ouro_test_binding``), and a test that imports ``llama_cpp`` fails (the fork
guard, at the end of this file; no exceptions). A test that needs a real ouro
bundle runs it in a subprocess (test_ouro_llama.py, ``OURO_LLAMA_TEST_BUNDLE``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.config import Config, get_config, set_config
from inference import llama_compat

#: What cache_strategy batched (the full profile) needs on the model
#: (core/config.py's validator).
BATCHED_MODEL = {"swa_full": True}


def make_config(
    model_extra: dict | None = None,
    resources_extra: dict | None = None,
    generation_extra: dict | None = None,
) -> Config:
    """Minimal valid Config with targeted overrides per section.

    cache_strategy batched (the full profile), with the swa_full it needs
    (``model_extra`` overrides it)."""
    return Config.model_validate(
        {
            "cache_strategy": "batched",
            "app": {"host": "0.0.0.0", "port": 1, "log_level": "info"},
            "model": {
                "name": "m",
                "family": "harmony",
                "path": "/nonexistent.gguf",
                "n_ctx": 4096,
                "n_gpu_layers": 0,
                "seed": -1,
                "verbose": False,
                **BATCHED_MODEL,
                **(model_extra or {}),
            },
            "prompt": {"persona_file": "./knowledge/SOUL.md"},
            "generation": {**(generation_extra or {})},
            "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
            "resources": {
                "cpu_threads": 1,
                "max_concurrent_requests": 2,
                **(resources_extra or {}),
            },
            "logging": {"enabled": False},
        }
    )


def schema_config(sections: Any = None, **given: Any) -> Config:
    """A Config double built from the real schema without validation (pydantic
    ``model_construct``): every field a test does not set carries the schema's
    default, as on a loaded Config, so code that reads a field directly reads
    what production would. ``sections`` is an object or a dict whose
    attributes / keys are section names ("model", "resources", ...), each a
    SimpleNamespace or dict of the fields the test sets; ``given`` the same as
    keywords. A section left out is absent, as is a required field left unset
    (reading either raises AttributeError); a key that is no schema field is
    dropped. A value that is neither a SimpleNamespace nor a dict (None, a
    test's own object) is kept as it is."""
    from pydantic import BaseModel

    if sections is None:
        values: dict = {}
    elif isinstance(sections, dict):
        values = dict(sections)
    else:
        values = dict(vars(sections))
    values.update(given)
    built: dict = {}
    for name, value in values.items():
        info = Config.model_fields.get(name)
        cls = info.annotation if info is not None else None
        if isinstance(value, SimpleNamespace):
            value = dict(vars(value))
        if (
            isinstance(value, dict)
            and isinstance(cls, type)
            and issubclass(cls, BaseModel)
        ):
            value = cls.model_construct(**value)
        built[name] = value
    return Config.model_construct(**built)


class FakeTok:
    """Minimal tokenizer: maps a few marker strings to single ids.

    Promoted from test_session_framing (2026-07-25). It is the standing
    answer to "that test needs a real tokenizer" — it does not; it needs
    these four markers to resolve to stable ids.
    """

    _IDS = {
        "</think>": [99],
        "<think>\n": [88, 10],
        "<channel|>": [101],
        "<|channel|>": [200005],
    }

    def tokenize(self, b, add_special=False, parse_special=False):
        return self._IDS.get(b.decode("utf-8"), [1, 2, 3])


class RecordingCtx:
    """llama context double that records the seq ops performed on it.

    ``memory_can_shift`` is constructor-controlled: the reasoning strip and
    the snapshot machinery both branch on it, and a hybrid/recurrent model
    (Qwen3.5/Qwen3-Next) reports False, which must read as "skip" rather
    than "corrupt the recurrent state".
    """

    def __init__(self, can_shift: bool = True) -> None:
        self.ops: list[tuple] = []
        self._can_shift = can_shift

    def memory_can_shift(self) -> bool:
        return self._can_shift

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq, p0, p1))

    def memory_seq_cp(self, src, dst, p0, p1):
        self.ops.append(("cp", src, dst, p0, p1))

    def memory_seq_add(self, seq, p0, p1, delta):
        self.ops.append(("add", seq, p0, p1, delta))


def make_instance(n_tokens: int = 8, n_ctx: int = 4096, can_shift: bool = True):
    """A llama-instance double with a recording ctx and a working ``eval``.

    ``eval`` appends to ``eval_calls`` and advances ``n_tokens`` the way the
    real one does, so truncate-and-replay arithmetic is observable.
    """
    import numpy as np
    from collections import OrderedDict
    from types import SimpleNamespace

    inst = SimpleNamespace(
        _ctx=RecordingCtx(can_shift=can_shift),
        input_ids=np.zeros(n_ctx, dtype=np.intc),
        n_tokens=n_tokens,
        _n_ctx=n_ctx,
        _snap_seqs=OrderedDict(),
        _flow_seqs=OrderedDict(),
    )
    seed = [11, 12, 13, 40, 41, 42, 43, 44][:n_tokens]
    inst.input_ids[: len(seed)] = np.array(seed, dtype=np.intc)
    inst.eval_calls = []
    inst.eval = lambda toks: (
        inst.eval_calls.append(list(toks)),
        setattr(inst, "n_tokens", inst.n_tokens + len(toks)),
    )
    return inst


class PieceModel:
    """ouro's Model as a generation loop reads it: every token detokenizes to
    the same piece."""

    def __init__(self, piece: bytes = b"x") -> None:
        self.vocab = object()
        self.piece = piece

    def detokenize(self, tokens, special=False, remove_special=False) -> bytes:
        return self.piece * len(list(tokens))


class FakeGenLlama:
    """Private-context double (the path generate_stream_sync drives) whose
    ``generate`` mirrors the binding's order.

    The binding's ``Llama.generate`` evaluates the prompt, then for each
    sampled token YIELDS it and evaluates it only when the consumer RESUMES
    the generator. A consumer that breaks after a yield (budget, stop text)
    therefore leaves the last yielded token UNEVALUATED — the KV is one short
    of the completion. The double keeps that order so the off-by-one is
    observable in tests; ``input_ids``/``n_tokens`` advance exactly as the
    real eval does.
    """

    def __init__(
        self,
        script: list[int],
        *,
        n_tokens: int = 0,
        n_ctx: int = 4096,
        piece: bytes = b"x",
    ) -> None:
        import numpy as np

        self.script = list(script)
        self.n_tokens = n_tokens
        self._n_ctx = n_ctx
        self._seed = 1234
        self.input_ids = np.zeros(n_ctx, dtype=np.intc)
        self._model = PieceModel(piece)
        self._ctx = RecordingCtx(can_shift=True)
        self._persona = "default"
        self.eval_calls: list[list[int]] = []
        self.generate_params = None

    def eval(self, toks) -> None:
        toks = [int(t) for t in toks]
        self.eval_calls.append(toks)
        self.input_ids[self.n_tokens : self.n_tokens + len(toks)] = toks
        self.n_tokens += len(toks)

    def generate(self, tokens, params):
        self.generate_params = params
        self.eval(tokens)
        for t in self.script:
            yield t
            self.eval([t])  # only on resume — the binding's yield-then-eval

    def reset(self) -> None:
        self.n_tokens = 0


def make_generate_backend(config=None):
    """A real ``LlamaCppBackend`` that never loads a model — for driving
    ``generate_stream_sync`` (the private vision path's generation) against a
    ``FakeGenLlama``."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    backend = LlamaCppBackend(config or make_config())
    backend._resident_static_len = 0
    # initialize() opens the readiness gate; generation_guard waits on it.
    backend._ready_event.set()
    return backend


@pytest.fixture
def installed_config():
    """Install a make_config() as the process config; restore afterwards."""
    prev = getattr(get_config, "_config", None)
    cfg = make_config()
    set_config(cfg)
    yield cfg
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


# ── the test binding ──────────────────────────────────────────────────
#
# inference.llama_compat as ouro_llama serves it, with no bundle: ouro's pure-
# Python sampling types (ouro_llama/sampling.py) and fakes for everything that
# would call into the shim. Production never runs this; a test that needs the
# real shim runs a bundle in a subprocess (test_ouro_llama.py).


class FakeCustomSampler:
    """ouro's CustomSampler without the shim: keeps the callbacks it was
    armed with (the real one hands them to C)."""

    def __init__(
        self,
        apply_func,
        accept_func=None,
        reset_func=None,
        free_func=None,
        name="custom",
    ):
        if not callable(apply_func):
            raise TypeError("apply_func must be callable")
        self.apply_func = apply_func
        self.accept_func = accept_func
        self.reset_func = reset_func
        self.name = name


class FakeSamplingContext:
    """ouro's SamplingContext without the shim: the params and model it was
    built with, and the tokens accepted. It samples nothing: a test that
    decodes injects its own sampler (BatchedEngine's sampler_factory)."""

    def __init__(self, params=None, model=None):
        if model is None:
            raise RuntimeError("SamplingContext: model must not be None")
        self.params = params
        self.model = model
        self.accepted: list[int] = []

    def accept(self, token: int, accept_grammar: bool) -> None:
        self.accepted.append(int(token))

    def reset(self) -> None:
        self.accepted.clear()

    def sample(self, *args, **kwargs) -> int:
        raise NotImplementedError("the test binding samples nothing")

    def close(self) -> None:
        pass


class FakeBatch:
    """ouro's Batch without the shim: what was added since the last
    reset, as (token, pos, seq_ids, logits) rows and the embedding call."""

    def __init__(self, n_tokens: int, embd: int, n_seq_max: int) -> None:
        self.n_tokens_capacity = n_tokens
        self.embd = embd
        self.n_seq_max = n_seq_max
        self.tokens: list[tuple] = []
        self.embeddings: tuple | None = None  # (rows, positions, seq_ids, logits)

    def reset(self) -> None:
        self.tokens = []
        self.embeddings = None

    def add_token(self, token, pos, seq_ids, logits) -> int:
        self.tokens.append((int(token), int(pos), list(seq_ids), bool(logits)))
        return len(self.tokens) - 1

    def add_embeddings(self, rows, positions, seq_ids, logits) -> None:
        self.embeddings = (rows, list(positions), list(seq_ids), list(logits))

    def n_tokens(self) -> int:
        if self.embeddings is not None:
            return len(self.embeddings[1])
        return len(self.tokens)

    def close(self) -> None:
        pass


class FakeBundle:
    """The loaded bundle as LLMVP reads it: its name, manifest and log hook."""

    path = Path("test-binding")
    manifest = {"tree": "test-binding", "commit": "-", "built": "-"}

    def __init__(self) -> None:
        self.log = None

    def set_log(self, fn) -> None:
        self.log = fn


class NoModelLlama:
    """``llama_class()`` and ouro's ``Model`` under the test binding: a load
    fails as ouro's does when it cannot load (the suite loads no model)."""

    def __init__(self, model_path: str = "", *args, **kwargs) -> None:
        from ouro_llama import OuroError

        raise OuroError(f"test binding: the llmvp suite loads no model ({model_path})")


class OuroTestBinding:
    """What ``ouro_test_binding`` pins. ``eog`` is the end-of-generation hook:
    set it (token -> bool) where a test's model double has no
    ``token_is_eog``."""

    def __init__(self) -> None:
        from ouro_llama import sampling as ol_sampling

        self.bundle = FakeBundle()
        self.eog = None
        self.batches: list[FakeBatch] = []
        self.module = SimpleNamespace(
            SamplingParams=ol_sampling.SamplingParams,
            CommonSamplerType=ol_sampling.CommonSamplerType,
            LogitBias=ol_sampling.LogitBias,
            SamplingContext=FakeSamplingContext,
            CustomSampler=FakeCustomSampler,
            Model=NoModelLlama,
            load=lambda bundle=None: self.bundle,
            loaded=lambda: self.bundle,
        )

    def make_batch(self, n_tokens: int, embd: int, n_seq_max: int) -> FakeBatch:
        batch = FakeBatch(n_tokens, embd, n_seq_max)
        self.batches.append(batch)
        return batch

    def is_eog(self, model, token: int) -> bool:
        if self.eog is not None:
            return bool(self.eog(int(token)))
        return bool(model.token_is_eog(int(token)))


# THE SUITE NEVER RUNS UNDER A CONFIG IT DID NOT CHOOSE. core.config loads the
# operator's active config (active_config.txt) at import, and load_config
# installs whatever it loads as the process config. So a test that installed
# no config of its own ran under the model the operator was serving, or under
# the last config an earlier test happened to load: its result could change
# with the pointer or with test order, and with logging on by default its
# completions were appended to the log directory of the checkout, which is the
# operator's interaction log (found 2026-12-13: four records per run from
# test_raw_completion_reasoning.py). Every test starts from the minimal test
# config (logging off); one that needs another installs it
# (``installed_config``, ``set_config``, ``load_config``) and it lasts for
# that test.
set_config(make_config())


@pytest.fixture(autouse=True)
def the_process_config_is_the_tests_own():
    set_config(make_config())
    yield
    set_config(make_config())


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_binding_seam: run with inference.llama_compat unpinned (the "
        "binding-latch tests; they must not reach a binding's objects)",
    )


@pytest.fixture(autouse=True)
def ouro_test_binding(request, monkeypatch):
    """Pin inference.llama_compat to the test binding: the process's binding
    latched (ouro, no bundle) whatever config is installed, ouro_module() ->
    OuroTestBinding.module, and llama_class / make_batch / is_eog, which reach
    the shim without going through ouro_module(), to the fakes above."""
    if request.node.get_closest_marker("real_binding_seam"):
        yield None
        return
    binding = OuroTestBinding()
    monkeypatch.setattr(llama_compat, "_bundle_fixed", True)
    monkeypatch.setattr(llama_compat, "_bundle", None)
    monkeypatch.setattr(llama_compat, "_configured", lambda: None)
    monkeypatch.setattr(llama_compat, "ouro_module", lambda: binding.module)
    monkeypatch.setattr(llama_compat, "llama_class", lambda: NoModelLlama)
    monkeypatch.setattr(llama_compat, "make_batch", binding.make_batch)
    monkeypatch.setattr(llama_compat, "is_eog", binding.is_eog)
    yield binding


# ── the fork guard ────────────────────────────────────────────────────
#
# A test (or the collection of a test file) that imports llama_cpp fails, and
# its report names it. No file is exempt since 2026-12-11 (stage 4 of the
# fork-drop plan: the fork left LLMVP; test_no_fork_import.py scans the
# source for the statement itself). The fork's modules are held out of
# sys.modules after a failure, so an import anywhere else is still seen.

_held_fork: dict = {}


def _fork_modules() -> list[str]:
    """The fork's modules actually loaded (a None entry blocks an import: it
    is not one)."""
    return [
        n
        for n, m in list(sys.modules.items())
        if m is not None and (n == "llama_cpp" or n.startswith("llama_cpp."))
    ]


def _hold_fork() -> None:
    for name in _fork_modules():
        _held_fork.setdefault(name, sys.modules.pop(name))


_FORK_HINT = (
    "LLMVP's tests run without the llama-cpp-python fork (it left LLMVP on "
    "2026-12-11): use the ouro_test_binding fixture (tests/conftest.py), or a "
    "subprocess for a real bundle"
)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    if not _fork_modules():
        return
    _hold_fork()
    report = outcome.get_result()
    report.outcome = "failed"
    report.longrepr = f"collecting {collector.nodeid} imported llama_cpp. {_FORK_HINT}."


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.when != "teardown" or not _fork_modules():
        return
    _hold_fork()
    report = outcome.get_result()
    report.outcome = "failed"
    report.longrepr = f"{item.nodeid} imported llama_cpp. {_FORK_HINT}."


def pytest_sessionfinish(session, exitstatus):
    if _fork_modules():  # imported outside every test and every collection
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                f"llama_cpp was imported outside any test: {_fork_modules()[:5]}",
                red=True,
            )
