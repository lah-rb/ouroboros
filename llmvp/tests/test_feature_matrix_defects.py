"""Six defects surfaced by the 2026-07-30 FEATURE × STRATEGY audit.

They share a shape: a config requests a feature, the run does not deliver it,
and nothing reconciles the two. Same class as the transient-files declaration
drift — the record and the behaviour disagree, silently.

The serious one is the seat leak. The rest are observability: at the default
log level a batched config could claim four features it never received.

See dev/caching/FEATURE_MATRIX.md §5.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from conftest import PieceModel, make_config

# ── 1. the seat leak ──────────────────────────────────────────────────


class _ForkFailed(Exception):
    """What the snapshot fork raised (the persona guard, a cold rebuild)."""


class _SeatLeakBackend:
    """A backend whose snapshot fork raises after ``start_session`` acquired
    and pinned the seat. ``release_instance`` is a coroutine, so a release
    that is called but never awaited records nothing. Each release records
    whether the seat was still pinned: the batched backend's release of a
    pinned seat is a no-op, which re-leaks it."""

    _resident_active = True

    def __init__(self, release_raises: bool) -> None:
        self.seat = SimpleNamespace(seq=3, pinned=False)
        self._snap_registry = {"doc:a": {"dyn_tokens": [7, 8], "turn_count": 1}}
        self.releases: list[bool] = []
        self._release_raises = release_raises

    async def acquire_instance(self, persona=None):
        return self.seat

    def fork_snapshot_seq(self, inst, key):
        raise _ForkFailed(key)

    async def release_instance(self, inst) -> None:
        self.releases.append(inst.pinned)
        if self._release_raises:
            raise OSError("the release failed as well")


@pytest.mark.parametrize(
    "release_raises", [False, True], ids=["release-ok", "release-raises"]
)
def test_a_failed_snapshot_fork_gives_the_seat_back(release_raises):
    """`start_session` acquires a seat and marks it `pinned` BEFORE forking.
    Under batched a cold snapshot entry made the fork raise, and every entry
    goes cold after any context refresh. The exception escaped before the
    session was registered, so nothing ever released the seat, and the reaper
    skips pinned seats by design: one of 128, permanently, per call.

    The seat is unpinned, then released exactly once; the caller still sees
    the fork's own error, also when the release itself fails."""
    from core.session_manager import SessionManager

    backend = _SeatLeakBackend(release_raises)
    with pytest.raises(_ForkFailed):
        asyncio.run(SessionManager(backend).start_session(from_snapshot="doc:a"))
    assert backend.releases == [False]
    assert backend.seat.pinned is False


# ── 4. a model the full profile cannot serve is refused ───────────────


def test_a_model_without_the_resident_cache_is_refused_with_the_strategies_that_serve_it(
    monkeypatch,
):
    """A model whose cache cannot shift is refused at load (the full profile
    needs the resident cache); no fallback runs. The refusal names what
    serves the model."""
    from inference.backends import llama_cpp_backend as lcb

    class _Model:  # neither hybrid nor sliding-window, no M-RoPE
        def flag(self, name):
            return False

        def int(self, key):
            return 0

    class _Ctx:
        def memory_can_shift(self):
            return False

    def _warmed():
        raise AssertionError("the full profile warmed a model it cannot serve")

    be = lcb.LlamaCppBackend(make_config())
    be._kv_preflight = lambda: None
    be._create_primary_instance = lambda: SimpleNamespace(
        _model=_Model(), _ctx=_Ctx(), _n_ctx=4096
    )
    be._warm_batched = _warmed
    monkeypatch.setattr(lcb, "_install_ggml_log_forwarding", lambda: None)
    with pytest.raises(RuntimeError) as err:
        asyncio.run(be.initialize())
    for serves in (
        "cache_strategy: hybrid_batched",
        "cache_strategy: windowed_batched",
    ):
        assert serves in str(err.value)


# ── 5. an inert flow cache is refused at load ─────────────────────────


class TestInertFlowCacheWarns:
    """The flow cache pins onto the flow band, which the restricted profile
    does not allocate: there it serves from the static base and counts a
    fallback forever — a flag that reads as a feature and buys nothing."""

    BASE = """
cache_strategy: %s
app: {host: 0.0.0.0, port: 8008, log_level: info, cors_origins: ['*'], backend_timeout: 180}
model:
  name: t
  family: chatml
  path: /tmp/t.gguf
  n_ctx: 4096
  n_gpu_layers: -1
  seed: -1
  verbose: false
  thinking: false
  flow_kv_cache: %s
  swa_full: true
prompt: {}
generation: {max_tokens_default: 512, temperature_default: 1.0}
knowledge: {tokens_bin: ./data/t.tokens.bin, token_limit: 1024}
resources: {cpu_threads: 2}
logging: {enabled: true, directory: ./logs}
"""

    def _load(self, tmp_path, flow: bool, resident: bool):
        import yaml

        from core.config import Config

        strategy = "batched" if resident else "hybrid_batched"
        body = self.BASE % (strategy, str(flow).lower())
        return Config(**yaml.safe_load(body))

    def test_flow_on_without_resident_warns(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._load(tmp_path, flow=True, resident=False)
        assert any("flow_kv_cache is ON" in r.message for r in caplog.records)

    def test_flow_on_with_resident_is_quiet(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._load(tmp_path, flow=True, resident=True)
        assert not any("flow_kv_cache is ON" in r.message for r in caplog.records)

    def test_flow_off_is_quiet(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            self._load(tmp_path, flow=False, resident=False)
        assert not any("flow_kv_cache is ON" in r.message for r in caplog.records)


# ── 6. the fleet has no inert flags left ──────────────────────────────


def _served_configs():
    from pathlib import Path

    from core.config import kind_configs

    root = Path(__file__).resolve().parents[1] / "configs"
    # every root config, family folders included (2026-10-15: a flat glob silently dropped them)
    return [p for p in kind_configs("", root) if p.name != "reference.yaml"]


@pytest.mark.parametrize("path", _served_configs(), ids=lambda p: p.stem)
def test_no_served_config_requests_an_inert_flow_cache(path):
    """The fleet-wide form of the validation above. qwen3.6-35b-a3 carried
    flow_kv_cache: true with resident off until 2026-07-30.

    READS THE EFFECTIVE CONFIG, NOT ONE FILE: the strategy and the flag may
    each come from a base the config extends. The invariant is about what
    gets SERVED: a flow band exists only in the full profile."""
    from core.config import _load_raw_with_inheritance

    raw, _base, _over = _load_raw_with_inheritance(path)
    if (raw.get("model") or {}).get("flow_kv_cache"):
        assert raw.get("cache_strategy") == "batched", (
            f"{path.name}: flow_kv_cache is on under cache_strategy "
            f"{raw.get('cache_strategy')} — the restricted profile has no flow "
            "band: it will serve from the static base and count a fallback per "
            "request"
        )


# ── 7. an evicted generation must not lose its text ───────────────────


class _Ctx:
    def decode(self, batch):
        return 0

    def memory_seq_rm(self, seq, p0, p1):
        pass

    def memory_seq_cp(self, src, dst, p0, p1):
        pass

    def memory_seq_pos_max(self, seq):
        return -1  # every seq reads as agreeing with its seat


class _EndlessSampler:
    """Never samples an end: a stream lives until something retires it."""

    def sample(self, ctx, idx):
        return 10

    def accept(self, token, accept_grammar):
        pass


class _Bridge:
    closed = False

    def __init__(self) -> None:
        self.error = None

    def emit(self, text):
        pass

    def finish(self, error=None):
        self.error = error


def test_an_evicted_stream_leaves_its_text_and_a_short_one_does_not(tmp_path):
    """The 2026-07-30 sweep's most interesting generation left NO record.

    laguna-s-2.1 produced 60,659 tokens over 33 minutes on the batch
    structural step and was guillotined by the 1800s timed context refresh.
    Only the consumer-abandoned path captured partial text, so an
    eviction-retired stream dropped its tokens on the floor: nothing in the
    trace, nothing in runaway_captures, nothing in interactions.jsonl. That
    text is the whole question: token-level guards cannot tell "elaborately
    writing seven files" from "writing forty nobody asked for".

    Eviction uses the abandoned path's floor (CHECK_INTERVAL tokens), so a
    trivial stream does not fill the capture directory; every victim is
    retired retriable either way. The engine runs its decode thread here:
    eviction is a control op on it, and the streams keep decoding until the
    op lands (each has room for many times the floor)."""
    from inference import runaway_capture
    from inference.batched_engine import (
        BatchedEngine,
        EngineOptions,
        PersonaHead,
        RetriableEngineError,
        SeqSlot,
        StreamRequest,
        plan_seq_map,
    )

    floor = runaway_capture.CHECK_INTERVAL
    n_ctx = 64 * floor
    eng = BatchedEngine(
        SimpleNamespace(_ctx=_Ctx(), _seed=1, _n_ctx=n_ctx, _model=PieceModel()),
        plan_seq_map(2, [], []),
        n_batch=8,
        persona_heads={"default": PersonaHead(name="default", seq=2, tokens=[1, 2])},
        capture_dir=str(tmp_path),
        sampler_factory=lambda req: _EndlessSampler(),
        is_eog=lambda tok: False,
        options=EngineOptions(
            family="",
            count_shared_head_once=False,
            long_cycle_guard=False,
            model_name="",
            repetition_guard=lambda: None,
        ),
    )

    def _request(seq: int, rid: str) -> StreamRequest:
        seat = SeqSlot(
            seq=seq, _n_ctx=n_ctx, n_tokens=2, static_len=2, input_ids=[1, 2]
        )
        return StreamRequest(
            prompt_tokens=[100],
            max_tokens=n_ctx // 2,
            sampling_kwargs={"temp": 0.0},
            out=_Bridge(),
            slot=seat,
            request_id=rid,
        )

    long, short = _request(0, "long"), _request(1, "short")
    eng._admit(long)
    for _ in range(floor + 1):  # the long one passes the floor alone
        eng._step()
    eng._admit(short)
    eng._step()

    eng.start()
    try:
        assert eng.evict_all_streams("context refresh drain deadline") == 2
    finally:
        eng.shutdown()

    assert isinstance(long.out.error, RetriableEngineError)
    assert isinstance(short.out.error, RetriableEngineError)
    captures = list((tmp_path / "runaway_captures").iterdir())
    assert len(captures) == 1
    record = json.loads(captures[0].read_text())
    assert record["meta"]["request_id"] == "long"
    assert record["tokens_generated"] > floor and record["text"]
    assert eng.h_runaway_captures == 1
