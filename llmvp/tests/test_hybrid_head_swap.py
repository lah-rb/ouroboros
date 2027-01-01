"""The reasoning head swap on the RESTRICTED (hybrid) profile: the stale-body
splice (2026-12-15; inference/batched_engine.py, HEAD SWAP ON THE RESTRICTED
PROFILE; dev/effort_line/HYBRID_CHECK.md §3).

CellCtx (conftest) models a hybrid memory: attention cells tagged with the
sequences that hold them, and one recurrent TAIL a sequence. The first
section holds the fake to the three llama.cpp behaviours the splice rests
on. The rest run the real engine, the real backend and the real session
manager over it, on the inkling family: its level is a system message of its
own, four graded points (10 / 50 / 75 / 100) render heads of one length and
the 0 point a shorter one that does not think. The heads here are tokens
made up to those shapes (three tokens a graded point, two for 0), each pinned
on its band sequence with cells of its own.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

import core.session_manager as sm
from conftest import (
    EOG,
    CellCtx,
    FakeLlama,
    MropeCtx,
    Rig,
    RowBatch,
    TextTok,
    engine_options,
    inline_control,
    make_config,
    schema_config,
)
from core.config import Config, get_config, set_config
from formats.effort import resolve_effort
from formats.registry import get_renderer, load_schema
from formats.renderer import join_segments
from inference.batched_engine import (
    BatchedEngine,
    CacheProfile,
    HeadSplice,
    MediaGap,
    PersonaHead,
    SeqSlot,
    plan_seq_map,
)


def head_of(at: int) -> list:
    """A graded point's head: three tokens, its point in the last."""
    return [1, 2, 1000 + at]


#: The 0 point's head: shorter, as inkling's is (10 tokens against 12).
ZERO_HEAD = [1, 1000]

#: What inkling writes on a turn that thinks, and on one whose gate is shut
#: (the generation prompt has opened its answer).
THINKS = (
    "<|content_thinking|>{think}<|end_message|>"
    "<|message_model|><|content_text|>{say}<|end_message|>"
)
SHUT = "{say}<|end_message|>"


def thinks(think: str, say: str) -> str:
    return THINKS.format(think=think, say=say)


# ── the fake, held to llama.cpp ───────────────────────────────────────


def _decode(ctx, seq, positions):
    batch = RowBatch()
    for pos in positions:
        batch.add_token(500 + pos, pos, [seq], False)
    assert ctx.decode(batch) == 0


def test_a_ranged_copy_gives_the_range_cells_and_the_sources_recurrent_tail():
    """llama_memory_recurrent::seq_cp ignores the range: the destination's
    recurrent state is the SOURCE's tail, while the attention half takes only
    the cells in the range. The stale-body splice is built on exactly this."""
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))  # the seat: a head [0, 2) and a body [2, 6)
    _decode(ctx, 1, range(0, 2))  # another head
    ctx.memory_seq_cp(1, 2, -1, -1)  # the new head onto an empty seq
    seat_cells, seat_tail = ctx.holds(0), ctx.tail(0)
    ctx.memory_seq_cp(0, 2, 2, -1)
    body = {c for c in seat_cells if ctx.cells[c][0] >= 2}
    assert ctx.holds(2) == ctx.holds(1) | body
    assert ctx.tail(2) == seat_tail  # the source's whole tail, head A's rows in it
    assert ctx.memory_seq_pos_max(2) == 5


def test_a_whole_copy_gives_the_cells_and_replaces_the_tail():
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))
    _decode(ctx, 1, range(0, 2))
    ctx.memory_seq_cp(1, 0, -1, -1)  # onto a seq that holds a state already
    assert ctx.tail(0) == ctx.tail(1)  # replaced, not merged
    assert ctx.holds(1) <= ctx.holds(0)
    ctx.memory_seq_rm(0, 0, -1)
    assert ctx.tail(0) == () and ctx.holds(0) == frozenset()
    ctx.memory_seq_cp(1, 0, -1, -1)
    assert ctx.holds(0) == ctx.holds(1) and ctx.tail(0) == ctx.tail(1)


def test_a_front_rm_is_accepted_and_leaves_the_recurrent_state_wrong():
    """A front seq_rm is accepted; the attention cells go, the recurrent state
    stays as it was and still integrates them. llama.cpp's splice (that rm,
    then a whole copy of the head) therefore LOSES the body's state: the seat
    ends where the head does (HYBRID.md §6: pos_max after it is the head's
    end)."""
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))
    _decode(ctx, 1, range(0, 2))
    tail = ctx.tail(0)
    assert ctx.memory_seq_rm(0, 0, 2) is True
    assert ctx.positions(0) == [2, 3, 4, 5]
    assert ctx.tail(0) == tail  # rows 0 and 1 are gone, and still in the state
    ctx.memory_seq_cp(1, 0, -1, -1)
    assert ctx.positions(0) == [0, 1, 2, 3, 4, 5]
    assert ctx.tail(0) == ctx.tail(1)  # the body's state is lost
    assert ctx.memory_seq_pos_max(0) == 1


def test_a_tail_cut_is_refused_and_any_other_partial_copy_fails_the_test():
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))
    assert ctx.memory_seq_rm(0, 3, -1) is False
    with pytest.raises(pytest.fail.Exception, match="partial seq_cp"):
        ctx.memory_seq_cp(0, 3, 0, 4)  # a partial pin: no state exists at 4
    _decode(ctx, 1, range(0, 3))
    with pytest.raises(pytest.fail.Exception, match="partial seq_cp"):
        ctx.memory_seq_cp(0, 1, 2, -1)  # a destination that holds more than [0, 2)


def test_a_memory_that_copies_whole_sequences_only_fails_the_splices_ranged_copy():
    """llama_memory_hybrid_idx::seq_cp (Kimi K3.1's) asserts on every range,
    the shape the plain hybrid takes included."""
    ctx = CellCtx(recurrent=True, whole_copies=True)
    _decode(ctx, 0, range(0, 6))
    _decode(ctx, 1, range(0, 2))
    ctx.memory_seq_cp(1, 2, -1, -1)
    assert ctx.holds(2) == ctx.holds(1) and ctx.tail(2) == ctx.tail(1)
    with pytest.raises(pytest.fail.Exception, match="whole sequences only"):
        ctx.memory_seq_cp(0, 2, 2, -1)


# ── the rig: inkling on the restricted profile, the swap on ────────────


def swap_backend(
    *,
    key=True,
    strategy="hybrid_batched",
    family="inkling",
    default_effort=75,
    **model,
):
    """A real LlamaCppBackend (no model) for an inkling config on the
    restricted profile, the primary, one seat."""
    from formats.registry import clear_cache
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    clear_cache()
    config = schema_config(
        cache_strategy=strategy,
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            name="inkling-test",
            family=family,
            path="/nonexistent.gguf",
            n_ctx=4096,
            reasoning_head_swap=key,
            default_effort=default_effort,
            thinking="per_request",
            thinking_available=True,
            **model,
        ),
        generation=SimpleNamespace(token_record=False),  # no vocabulary here
        logging=SimpleNamespace(),
        personas={},
    )
    return LlamaCppBackend(config, primary=True)


def swap_engine(b, ctx, heads=None, resting=None):
    """A real BatchedEngine on ``ctx`` laid out by the backend's own seq map:
    the default persona head (the 75 point's), a head per pinned line
    (``heads`` overrides a line's tokens, ``resting`` the persona head's), the
    seat prepared and pinned."""
    seq_map = b._batched_seq_map()
    persona = PersonaHead(
        "default", seq_map.persona_seqs["default"], resting or head_of(75)
    )
    pinned = {}
    for line, seq in seq_map.reasoning_seqs.items():
        at = b._reasoning_pins[line]
        toks = (heads or {}).get(line) or (ZERO_HEAD if at == 0 else head_of(at))
        pinned[line] = PersonaHead(f"effort@{at}", seq, list(toks), line=line)
    for head in (persona, *pinned.values()):
        ctx.seed(head.seq, head.n_tokens)
    seats = [
        SeqSlot(
            seq=i,
            _n_ctx=4096,
            spare_seq=seq_map.spare_seqs[i] if seq_map.spare_seqs else None,
        )
        for i in range(seq_map.n_working)
    ]
    eng = BatchedEngine(
        FakeLlama(ctx),
        seq_map,
        n_batch=64,
        persona_heads={"default": persona},
        reasoning_heads=pinned,
        capture_dir="/tmp/llmvp-test-captures",
        sampler_factory=lambda req: None,
        is_eog=lambda tok: tok == EOG,
        seats=seats,
        # a cache that keeps a stream per sequence reads as recurrent state
        # with no window, as llama.cpp reports DeepSeek-V4's
        profile=CacheProfile(
            restricted=True,
            recurrent=True,
            seq_streams=bool(getattr(ctx, "seq_streams", False)),
        ),
        options=engine_options(repetition_guard=lambda: None, long_cycle_guard=False),
    )
    eng._batch = RowBatch()
    eng.control = inline_control
    for seat in seats:
        eng.prepare_seat(seat, "default")
        seat.pinned = True
    return eng, seats


def wired(b, ctx=None, heads=None, resting=None):
    """The backend over a real engine on a hybrid cell cache: (ctx, engine,
    seat)."""
    ctx = ctx or CellCtx(recurrent=True)
    eng, seats = swap_engine(b, ctx, heads, resting)
    b._engine = eng
    b._is_hybrid = True
    return ctx, eng, seats[0]


def head(b, at):
    """The pinned head of point ``at``'s line (the persona head for 75)."""
    line = b._resolve_head(at).line
    return b._head_for_line(SimpleNamespace(persona="default"), line)


class SwapRig(Rig):
    """conftest's Rig (test_session_history_form.py's) on the inkling config
    above: the real session manager and backend, the engine over a hybrid
    cell cache, the head swap on (``key``). Each stream records the head the
    seat held. Another ``family`` states its resting effort and, as
    ``level_heads``, each point's head (effort -> tokens)."""

    def __init__(
        self,
        *,
        key=True,
        heads=None,
        ctx=None,
        prepare=None,
        family="inkling",
        default_effort=75,
        level_heads=None,
    ):
        self.tok = TextTok()
        self.ctx = ctx or CellCtx(recurrent=True)
        b = swap_backend(key=key, family=family, default_effort=default_effort)
        resting = None
        if level_heads is not None:
            heads = {line: level_heads[at] for line, at in b._reasoning_pins.items()}
            resting = list(level_heads[default_effort])
        if prepare is not None:
            prepare(b)  # before the seq map is planned
        b._ready_event.set()
        # the backend counts a turn's reasoning with the model's tokenizer
        b._primary_instance = SimpleNamespace(_model=self.tok)
        self.ctx, self.eng, self.seat = wired(b, self.ctx, heads, resting)
        self.eng._llama._model = self.tok
        b._resident_active = False
        self.released: list = []

        async def acquire(persona=None):
            return self.seat

        async def release(inst):
            self.released.append(inst)

        b.acquire_instance = acquire
        b.release_instance = release
        b.generate_stream_async = self.generate
        self.backend = b
        self.mgr = sm.SessionManager(b)
        self.renderer = get_renderer(family).for_config(b.config.model)
        self.scripts: list = []
        self.submitted: list = []
        self.after_stream = None
        self.degenerate = False
        # (the seat's head tokens, its tracked line) as each stream started
        self.heads_seen: list = []

    async def generate(self, *, instance, prompt_tokens, **kw):
        self.heads_seen.append(
            (
                list(instance.input_ids[: instance.static_len]),
                instance._reasoning_current,
            )
        )
        async for chunk in super().generate(
            instance=instance, prompt_tokens=prompt_tokens, **kw
        ):
            yield chunk

    def rebuild(self):
        """A context rebuild: every cell and recurrent state goes, the heads
        are pinned again."""
        heads = [*self.eng._persona_heads.values(), *self.eng._reasoning_heads.values()]
        self.ctx.clear()
        for h in heads:
            self.ctx.seed(h.seq, h.n_tokens)
        self.eng.repin(dict(self.eng._persona_heads), dict(self.eng._reasoning_heads))
        self.eng._batch = RowBatch()

    def counts(self) -> dict:
        return {
            k: v
            for k, v in self.backend.get_health_status().items()
            if k.startswith("reasoning_head_")
        }


@pytest.fixture
def swap_rig(monkeypatch):
    """SwapRig(...), with inkling's config installed as the process config
    (the FSM reads the active family) and the rig's TextTok as the session's
    tokenizer."""
    prev = getattr(get_config, "_config", None)

    def build(**kw):
        set_config(make_config(model_extra={"family": "inkling", "default_effort": 75}))
        made = SwapRig(**kw)
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: made.tok)
        return made

    yield build
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


# ── the band: planned and priced only with the key ─────────────────────


def test_the_scratch_is_one_sequence_after_the_spares():
    plain = plan_seq_map(2, [], ["a", "b"], spares=True)
    m = plan_seq_map(2, [], ["a", "b"], spares=True, splice_scratch=True, swa_reserve=1)
    assert plain.splice_scratch is None
    assert m.splice_scratch == m.spare_seqs.stop == 7
    assert m.n_seq_max == plain.n_seq_max + 2  # the scratch, the reserve id


@pytest.mark.parametrize("key", [True, False])
@pytest.mark.parametrize("strategy", ["hybrid_batched", "batched"])
def test_the_band_is_planned_on_the_restricted_profile_only_with_the_key(key, strategy):
    b = swap_backend(key=key, strategy=strategy, swa_full=True)
    m = b._batched_seq_map()
    lines = sorted(m.reasoning_seqs)
    assert lines == (sorted(["0", "0.2", "0.7", "0.99"]) if key else [])
    assert m.splice_scratch == (
        max(m.spare_seqs, default=max(m.reasoning_seqs.values(), default=0)) + 1
        if key and strategy == "hybrid_batched"
        else None
    )
    assert b._reasoning_head_swap is key


class _StateCtx:
    def __init__(self, size):
        self.size = size
        self.asked: list = []

    def state_seq_size(self, seq, flags):
        self.asked.append((seq, flags))
        return self.size


@pytest.mark.parametrize("arch, states", [("inkling2", 5), ("kimi-k31", 4)])
def test_the_warmup_logs_what_the_band_costs(monkeypatch, caplog, arch, states):
    """The band and the scratch are a recurrent state each, measured as the
    spare band's are (one state's size on the default head's sequence). A
    cache that takes no splice has the band alone."""
    from ouro_llama import STATE_SEQ_PARTIAL

    b = swap_backend()
    monkeypatch.setattr(b, "_header_arch", lambda: arch)
    ctx = _StateCtx(3_879_731)  # ~3.7 MiB, Inkling's (HYBRID_CHECK.md §1)
    b._primary_instance = SimpleNamespace(
        _n_ctx=4096, _ctx=ctx, _seed=1, _model=object()
    )
    b._is_hybrid = True
    m = b._batched_seq_map()
    persona = PersonaHead("default", m.persona_seqs["default"], head_of(75))
    pinned = {
        line: PersonaHead(
            f"effort@{b._reasoning_pins[line]}", seq, [1, 2, 3], line=line
        )
        for line, seq in m.reasoning_seqs.items()
    }
    monkeypatch.setattr(b, "_pin_batched_heads", lambda: ({"default": persona}, pinned))
    with caplog.at_level(logging.INFO):
        b._warm_batched()
    try:
        lines = [
            r.getMessage() for r in caplog.records if "reasoning band" in r.getMessage()
        ]
        assert len(lines) == 1
        first = min(m.reasoning_seqs.values())
        assert f"{states} sequence(s) (seqs {first}-" in lines[0]
        assert ("scratch" in lines[0]) is (m.splice_scratch is not None)
        assert (m.splice_scratch is None) is (arch == "kimi-k31")
        cost = f"{states * 3.7:.1f} MiB for the band"
        assert "3.7 MiB measured" in lines[0] and cost in lines[0]
        assert (persona.seq, STATE_SEQ_PARTIAL) in ctx.asked
    finally:
        b._engine.shutdown()


# ── refusals at load ──────────────────────────────────────────────────


def _raw(family, strategy="hybrid_batched", **model) -> dict:
    return {
        "cache_strategy": strategy,
        "model": {
            "name": "m",
            "family": family,
            "path": "/nonexistent.gguf",
            "n_ctx": 4096,
            "n_gpu_layers": 0,
            "seed": -1,
            "verbose": False,
            "reasoning_head_swap": True,
            "swa_full": True,
            **model,
        },
        "prompt": {"persona_file": "./knowledge/SOUL.md"},
        "generation": {"token_record": False},
        "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
        "resources": {"cpu_threads": 1, "max_concurrent_requests": 1},
        "logging": {"enabled": False},
    }


def test_the_load_refuses_the_key_where_the_level_lives_in_the_turn():
    """The GDN qwens carry their level in each turn's generation prompt: on
    the restricted profile the key would pin a band (a recurrent state each)
    and swap nothing. A family with a slot whose policy serves one point is
    refused the same way; inkling loads."""
    with pytest.raises(ValueError, match="does not live in its system head"):
        Config.model_validate(_raw("qwen"))
    with pytest.raises(ValueError, match="same head at every effort point"):
        Config.model_validate(_raw("inkling", thinking="on", default_effort=75))
    assert Config.model_validate(_raw("inkling")).model.reasoning_head_swap
    # the full profile keeps its old reading: nothing to swap is no error
    assert Config.model_validate(_raw("qwen", strategy="batched"))


@pytest.mark.parametrize(
    "hybrid, window, refused",
    [
        (True, 0, None),
        (False, 512, "no recurrent state"),
        (True, 1024, "attention cache is windowed"),
    ],
)
def test_the_load_refuses_the_swap_on_a_cache_it_was_not_measured_on(
    hybrid, window, refused
):
    b = swap_backend()
    b._is_hybrid, b._swa_window = hybrid, window
    if refused is None:
        b._refuse_a_head_swap_this_cache_cannot_take()
        return
    with pytest.raises(RuntimeError, match=refused):
        b._refuse_a_head_swap_this_cache_cannot_take()
    swap_backend(key=False)._refuse_a_head_swap_this_cache_cannot_take()


@pytest.mark.parametrize("arch, streams", [("deepseek41", True), ("deepseek4", True), ("inkling2", False)])  # fmt: skip
def test_a_cache_that_keeps_a_stream_per_sequence_gets_no_reasoning_band(
    monkeypatch, ouro_test_binding, arch, streams
):
    """A pinned head there is one more set of the architecture's caches, and
    the family that has such a cache writes a native range no band could
    hold. So with the key on, that cache gets no band and no splice scratch,
    and its load is not refused: nothing can be spliced on it. (llama.cpp
    reports it as recurrent state with no window; until 2026-12-18 the two
    readings of the test above let its splice through, and the ranged copy
    would have aborted the server.)"""
    ouro_test_binding.bundle.has = lambda cap: True
    b = swap_backend(swa_full=True)
    b._is_hybrid, b._swa_window = True, 0  # as llama.cpp reports that cache
    monkeypatch.setattr(b, "_header_arch", lambda: arch)
    b._refuse_a_head_swap_this_cache_cannot_take()
    m = b._batched_seq_map()
    assert b._reasoning_head_swap is True
    assert bool(m.reasoning_seqs) is (not streams)
    assert (m.splice_scratch is None) is streams
    assert b._reasoning_band_levels() == ([] if streams else b._reasoning_pin_levels)


def test_a_native_range_carries_the_level_in_the_head():
    """deepseek41 writes every integer of 1-100 into its head. Until
    2026-12-18 only POINTS counted, the family's one point (0) made one line,
    and the load refused the key there as having nothing to swap."""
    from formats.effort import head_carries_level
    from formats.registry import load_schema

    schema = load_schema("deepseek41")

    def model(thinking):
        return SimpleNamespace(
            thinking=thinking,
            thinking_available=True,
            default_effort=75,
            effort_points=None,
            post_system_line=None,
        )

    assert head_carries_level(schema, model("per_request")) is True
    # "on" serves the default to every request: one line, nothing to follow
    assert head_carries_level(schema, model("on")) is False
    assert Config.model_validate(_raw("deepseek41")).model.reasoning_head_swap
    with pytest.raises(ValueError, match="same head at every effort point"):
        Config.model_validate(_raw("deepseek41", thinking="on"))


def test_a_stateless_completion_reads_its_levels_head_on_a_cache_with_no_band(
    monkeypatch, ouro_test_binding
):
    """The real backend over the real engine on a cache that keeps a stream
    per sequence: a completion at a level other than the head's empties the
    seat, its stream prefills the level's head and the request's own tokens
    from position 0, and the persona head is forked back whole. No ranged
    copy anywhere (the fake fails the test on one)."""
    from inference.generate_options import GenerateOptions

    ouro_test_binding.bundle.has = lambda cap: True
    b = swap_backend(family="deepseek41")
    monkeypatch.setattr(b, "_header_arch", lambda: "deepseek41")
    b._ready_event.set()
    ctx = CellCtx(recurrent=False, seq_streams=True)
    eng, seats = swap_engine(b, ctx)
    b._engine, b._is_hybrid = eng, True
    seat = seats[0]
    assert eng._reasoning_heads == {} and eng._seq_map.splice_scratch is None
    # a head of another length than the persona's: nothing has to line up
    monkeypatch.setattr(
        b, "_level_head_tokens", lambda at, persona: [1, 2, 3, 1000 + at]
    )
    seen: list = []

    def submit(req):
        seen.append(
            (
                list(req.slot.input_ids),
                ctx.positions(req.slot.seq),
                list(req.prompt_tokens),
                int(req.kv_base),
            )
        )
        req.out.finish()
        return "s"

    eng.submit = submit
    eng.cancel = lambda sid: None
    out = asyncio.run(
        b.generate_async(
            seat,
            head_of(75) + [77],
            max_tokens=8,
            temperature=0.0,
            options=GenerateOptions(effort=100),
        )
    )
    assert out == ""
    assert seen == [([], [], [1, 2, 3, 1100, 77], 0)]
    assert seat.input_ids == head_of(75) and seat._reasoning_current is None
    assert ctx.positions(seat.seq) == [0, 1, 2]
    health = b.get_health_status()
    assert health["reasoning_head_reads"] == 1
    assert health["reasoning_head_installs"] == 0


# ── a session's level on a cache with no band: the head is read ────────
#
# The real backend over the real engine on a cache that keeps a stream per
# sequence (CellCtx seq_streams; tests/test_stream_head_read.py holds the
# engine's own tests). The level heads here are three tokens, the persona
# head's length, each with its level in its last token.

STREAM_WINDOW = 4


def stream_backend(monkeypatch, binding, *, tail=True):
    """deepseek41 as its cache serves it, the swap on: (backend, ctx, engine,
    seat). ``tail``: whether the bundle has the tail copy."""
    binding.bundle.has = lambda cap: tail or cap != "seq_cp_tail"
    b = swap_backend(family="deepseek41")
    monkeypatch.setattr(b, "_header_arch", lambda: "deepseek41")
    b._ready_event.set()
    ctx = CellCtx(
        recurrent=False, seq_streams=True, tail_window=STREAM_WINDOW if tail else None
    )
    eng, seats = swap_engine(b, ctx)
    assert eng.profile.seq_streams
    b._engine, b._is_hybrid = eng, True
    monkeypatch.setattr(b, "_level_head_tokens", lambda at, persona: [1, 2, 1000 + at])
    assert seats[0].spare_seq is not None and eng._reasoning_heads == {}
    return b, ctx, eng, seats[0]


def _stream_counts(b) -> dict:
    health = b.get_health_status()
    return {
        k.removeprefix("reasoning_head_"): v
        for k, v in health.items()
        if k.startswith("reasoning_head_") and v
    }


def test_a_sessions_first_turn_reads_the_head_at_its_level(
    monkeypatch, ouro_test_binding
):
    """Turn 0 at a value inside the range: the seat is cleared and reads the
    head written at that level, and the session runs on it (its base, its
    prefix check and its telemetry all say that head). Until 2026-12-19 the
    session kept the default head."""
    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    mark = len(ctx.ops)
    assert b._install_reasoning_head(seat, 37) is True
    assert ctx.ops[mark:] == [
        ("rm", seat.seq, 0, -1),
        ("decode", tuple((seat.seq, p) for p in range(3))),
    ]
    assert seat.input_ids == [1, 2, 1037] and seat.static_len == 3
    assert b._current_reasoning_line(seat) == b._resolve_head(37).line
    assert b.reasoning_head_point(seat) == 37
    assert (
        b._session_head(seat).tokens == [1, 2, 1037] and b.session_base_len(seat) == 3
    )
    assert b.session_kv_prefix(seat, [70, 71]) == 0
    # a cold seat (the gate's, a restore's) stands on the same head by its line
    line = b._current_reasoning_line(seat)
    assert b.head_of_line(seat, line) is b._session_head(seat)
    assert b.head_of_line(seat, b._resolve_head(90).line) is None  # never read
    assert _stream_counts(b) == {"installs": 1, "reads": 1}


def test_a_later_turn_puts_its_levels_head_under_the_sessions_body(
    monkeypatch, ouro_test_binding, caplog
):
    """A body at least a raw window long: the new level's head is read onto
    the seat's spare, the body comes above it by the tail copy, and the seat
    takes the assembly. The body's rows are the ones decoded under the old
    head."""
    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    _body(eng, seat, STREAM_WINDOW)
    rows, ids = ctx.origins(seat.seq), list(seat.input_ids)
    with caplog.at_level(logging.INFO):
        assert b._splice_reasoning_head(seat, 90) is True
    assert seat.input_ids == [1, 2, 1090] + ids[3:]
    after = ctx.origins(seat.seq)
    assert all(after[p] == rows[p] for p in range(3, len(ids)))
    assert all(after[p] not in rows.values() for p in range(3))
    assert b.reasoning_head_point(seat) == 90
    assert _stream_counts(b) == {"splices": 1, "reads": 1}
    assert "head read, body kept stale: its rows are the old head's" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_turn_with_no_level_puts_the_pinned_default_head_back(
    monkeypatch, ouro_test_binding
):
    """After a turn at a level, a turn that asks none follows back to the
    default: that head is pinned, so it is copied and nothing is read."""
    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    assert b._install_reasoning_head(seat, 37) is True
    _body(eng, seat, STREAM_WINDOW)
    assert b._splice_reasoning_head(seat, None) is True
    assert seat.input_ids[:3] == head_of(75) and seat._reasoning_current is None
    assert _stream_counts(b) == {"installs": 1, "splices": 1, "reads": 1}
    assert b._splice_reasoning_head(seat, None) is False  # already there


def test_a_short_body_changes_level_by_a_replay(monkeypatch, ouro_test_binding, caplog):
    """A body shorter than the raw window: the cache's tail copy cannot run
    (rows of the old head would still be read), so the seat takes the new
    head alone and the session replays its history under it. Exact."""
    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    _body(eng, seat, STREAM_WINDOW - 1)
    with caplog.at_level(logging.INFO):
        assert b._splice_reasoning_head(seat, 90) is True
    assert seat.input_ids == [1, 2, 1090] and ctx.positions(seat.seq) == [0, 1, 2]
    assert b.session_kv_prefix(seat, [60, 61, 62]) == 0  # the whole body to replay
    assert _stream_counts(b) == {"replays": 1, "reads": 1}
    assert "its cache could not copy the body's tail now" in caplog.text


def test_a_bundle_without_the_tail_copy_keeps_a_later_turns_head(
    monkeypatch, ouro_test_binding, caplog
):
    """The first turn still reads its head (nothing sits above it). A later
    turn keeps the head it has, counted under its own reason and said at
    INFO: this bundle has no way to put another head under a body, and a
    replay of the body on every level change is not asked of it."""
    from inference.backends.llama_cpp_backend import HeadKept

    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding, tail=False)
    assert b._install_reasoning_head(seat, 37) is True
    _body(eng, seat, STREAM_WINDOW)
    mark = len(ctx.ops)
    with caplog.at_level(logging.INFO):
        assert b._splice_reasoning_head(seat, 90) is False
        assert b._splice_reasoning_head(seat, None) is False
    assert ctx.ops[mark:] == [] and seat.input_ids[:3] == [1, 2, 1037]
    assert b._h_reasoning_kept[HeadKept.NO_BAND] == 2
    assert b._h_reasoning_kept[HeadKept.NO_PIN] == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_turn_at_0_keeps_the_sessions_head_on_that_cache(
    monkeypatch, ouro_test_binding
):
    from inference.backends.llama_cpp_backend import HeadKept

    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    _body(eng, seat, STREAM_WINDOW)
    mark = len(ctx.ops)
    assert b._install_reasoning_head(seat, 0) is False
    assert b._splice_reasoning_head(seat, 0) is False
    assert ctx.ops[mark:] == [] and b._h_reasoning_kept[HeadKept.NOT_THINKING] == 2


def test_a_level_head_of_another_length_keeps_the_head_and_reads_nothing(
    monkeypatch, ouro_test_binding
):
    from inference.backends.llama_cpp_backend import HeadKept

    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    monkeypatch.setattr(
        b, "_level_head_tokens", lambda at, persona: [1, 2, 3, 1000 + at]
    )
    _body(eng, seat, STREAM_WINDOW)
    mark = len(ctx.ops)
    assert b._splice_reasoning_head(seat, 90) is False
    assert ctx.ops[mark:] == [] and b._h_reasoning_kept[HeadKept.UNEQUAL_LENGTH] == 1
    assert seat.input_ids[:3] == head_of(75)


def test_a_restore_reads_the_head_the_session_runs_on(monkeypatch, ouro_test_binding):
    """A session on a level's head whose seat must be rebuilt (a dirty turn,
    a context refresh): the restore reads that head again, not the default,
    and the replay that follows is under it."""
    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    assert b._install_reasoning_head(seat, 37) is True
    _body(eng, seat, STREAM_WINDOW)
    mark = len(ctx.ops)
    b.restore_session_static(seat)
    assert ctx.ops[mark:] == [
        ("rm", seat.seq, 0, -1),
        ("decode", tuple((seat.seq, p) for p in range(3))),
    ]
    assert seat.input_ids == [1, 2, 1037] and b.reasoning_head_point(seat) == 37
    assert _stream_counts(b) == {"installs": 1, "reads": 2}


def test_a_restore_waits_as_long_as_a_read_may_take(monkeypatch, ouro_test_binding):
    """A copy is done inside the control op's usual bound; a read of a head is
    a decode of its tokens (20 s for DeepSeek-V4.1-Flash-1214's on the rig),
    and a restore that gave up after the copy's bound would fail a session
    whose seat was being rebuilt correctly."""
    from inference.batched_engine import CONTROL_TIMEOUT_S, HEAD_READ_TIMEOUT_S

    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    waited: list = []

    def control(fn):
        fn()
        return SimpleNamespace(result=lambda timeout: waited.append(timeout))

    assert b._install_reasoning_head(seat, 37) is True
    eng.control = control
    b.restore_session_static(seat)
    seat._reasoning_current = None  # a session on the default head: a copy
    b.restore_session_static(seat)
    assert waited == [HEAD_READ_TIMEOUT_S, CONTROL_TIMEOUT_S]


def test_a_level_head_is_built_once_a_persona_and_line(monkeypatch, ouro_test_binding):
    b, ctx, eng, seat = stream_backend(monkeypatch, ouro_test_binding)
    built: list = []
    monkeypatch.setattr(
        b,
        "_level_head_tokens",
        lambda at, persona: built.append((at, persona)) or [1, 2, 1000 + at],
    )
    first = b._head_for_point(seat, b._resolve_head(37))
    assert b._head_for_point(seat, b._resolve_head(37)) is first
    assert not first.pinned and first.line == b._resolve_head(37).line
    assert b._head_for_point(seat, b._resolve_head(90)) is not first
    assert built == [(37, "default"), (90, "default")]
    # the default level's head is the pinned persona head; a point that does
    # not think has none to read
    assert b._head_for_point(seat, b._resolve_head(None)).pinned
    assert b._head_for_point(seat, b._resolve_head(0)) is None


def test_the_boot_line_says_how_a_level_reaches_a_session(
    monkeypatch, ouro_test_binding
):
    for tail, said in ((True, "goes under a session's body by the tail copy"),
                       (False, "this bundle has no tail copy")):  # fmt: skip
        b, *_ = stream_backend(monkeypatch, ouro_test_binding, tail=tail)
        assert b._reads_level_heads() is True and b._seq_cp_tail() is tail
        assert said in b._restricted_reasoning_clause()


@pytest.fixture
def stream_rig(monkeypatch, ouro_test_binding, swap_rig):
    """swap_rig on a cache that keeps a stream per sequence: the real session
    manager, backend and engine, no reasoning band, so every level's head is
    read (the inkling family's graded points here: what matters is that none
    is pinned). ``window``: the raw window a body must reach for the tail
    copy; ``tail`` False: a bundle without that copy."""

    def build(*, tail=True, window=1):
        ouro_test_binding.bundle.has = lambda cap: tail or cap != "seq_cp_tail"

        def prepare(b):
            monkeypatch.setattr(b, "_header_arch", lambda: "deepseek41")
            monkeypatch.setattr(
                b, "_level_head_tokens", lambda at, persona: head_of(at)
            )

        r = swap_rig(
            ctx=CellCtx(
                recurrent=False,
                seq_streams=True,
                tail_window=window if tail else None,
            ),
            prepare=prepare,
        )
        assert r.eng.profile.seq_streams and r.eng._reasoning_heads == {}
        return r

    return build


def test_a_session_follows_each_turns_effort_where_heads_are_read(stream_rig):
    """Turns at 10, 100, 0, 50 and none through the real session manager: the
    first turn reads its head, 100 and 50 are read and go under the body, the
    0 turn keeps the 100 head with its gate closed, and the turn with no
    effort takes the pinned default back by a copy. After every turn the
    session holds the template's conversation."""
    r = stream_rig()
    sid = r.start()
    turns = [
        (10, "Hi?", thinks("Greet.", "Hello."), "Hello."),
        (100, "2+2?", thinks("Add.", "4."), "4."),
        (0, "3+3?", SHUT.format(say="6."), "6."),
        (50, "4+4?", thinks("Add again.", "8."), "8."),
        (None, "5+5?", thinks("Once more.", "10."), "10."),
    ]
    done: list = []
    for effort, prompt, text, content in turns:
        r.turn(sid, prompt, text, effort=effort)
        done.append((prompt, content))
        assert r.held(sid) == r.history_form(done), effort
    assert [h for h, _ in r.heads_seen] == [
        head_of(at) for at in (10, 100, 100, 50, 75)
    ]
    assert r.mgr._sessions[sid].last_head_point == 75
    assert r.counts() == {
        "reasoning_head_installs": 1,
        "reasoning_head_splices": 3,
        "reasoning_head_replays": 0,
        "reasoning_head_reads": 3,
        "reasoning_head_kept_not_thinking": 1,
        "reasoning_head_kept_unequal_length": 0,
        "reasoning_head_kept_no_pin": 0,
        "reasoning_head_kept_no_band": 0,
        "reasoning_head_kept_no_splice": 0,
        "reasoning_head_kept_copy_failed": 0,
    }


def test_a_session_changes_level_by_a_replay_where_the_tail_copy_cannot_run(
    stream_rig,
):
    """A body shorter than the raw window: the seat takes the new head alone
    and the session's earlier turns are replayed under it. After the turn the
    session holds the template's conversation, as after a splice."""
    r = stream_rig(window=10_000)
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    assert r.heads_seen[-1][0] == head_of(100)
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])
    counts = r.counts()
    assert counts["reasoning_head_replays"] == 1
    assert counts["reasoning_head_splices"] == 0
    assert counts["reasoning_head_reads"] == 2


def test_a_session_keeps_its_first_head_on_a_bundle_without_the_tail_copy(
    stream_rig,
):
    r = stream_rig(tail=False)
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    r.turn(sid, "3+3?", thinks("Add.", "6."), effort=None)
    assert [h for h, _ in r.heads_seen] == [head_of(10)] * 3
    assert r.held(sid) == r.history_form(
        [("Hi?", "Hello."), ("2+2?", "4."), ("3+3?", "6.")]
    )
    counts = r.counts()
    assert counts["reasoning_head_kept_no_band"] == 2
    assert counts["reasoning_head_reads"] == 1 and counts["reasoning_head_splices"] == 0


# ── a cache that copies whole sequences only: a session keeps its head ─
#
# Kimi K3.1's (architecture kimi-k31). Its boot of 2026-12-29 let the splice
# through, since llama.cpp reports that cache as the plain hybrid (recurrent
# state, no window), and the first session to change level aborted the server on
# the splice's ranged copy.


@pytest.fixture
def whole_copy_rig(monkeypatch, swap_rig):
    """swap_rig on a cache that copies whole sequences only: the level heads
    pinned on the band as on any hybrid, and a fake that fails the test on a
    ranged copy."""

    def build(**kw):
        return swap_rig(
            ctx=CellCtx(recurrent=True, whole_copies=True),
            prepare=lambda b: monkeypatch.setattr(b, "_header_arch", lambda: "kimi-k31"),
            **kw,
        )  # fmt: skip

    return build


def test_a_cache_that_copies_whole_sequences_only_plans_the_band_and_no_scratch(
    monkeypatch,
):
    """Kimi as it is served: its seat, its persona head and three pinned
    levels. The scratch would be a sixth recurrent state (443 MiB) that
    nothing uses."""
    b = swap_backend(family="kimi3", swa_full=True)
    monkeypatch.setattr(b, "_header_arch", lambda: "kimi-k31")
    b._is_hybrid, b._swa_window = True, 0  # as llama.cpp reports that cache
    b._refuse_a_head_swap_this_cache_cannot_take()
    m = b._batched_seq_map()
    assert len(m.reasoning_seqs) == 3 and m.splice_scratch is None
    assert m.n_working == 1 and not m.spare_seqs and m.n_seq_max == 5


@pytest.mark.parametrize("arch", ["kimi-k31", "glm5-next", "qwen4exp"])
def test_every_architecture_with_that_memory_is_held_to_whole_copies(monkeypatch, arch):
    """The tree builds the memory that asserts on a ranged copy for three
    architectures (src/llama-model.cpp, create_memory); the abort was caught on
    one. A fourth that gets it must be added here and to the set."""
    b = swap_backend(family="kimi3", swa_full=True)
    monkeypatch.setattr(b, "_header_arch", lambda: arch)
    b._is_hybrid, b._swa_window = True, 0
    assert b._copies_whole_sequences_only()
    assert b._batched_seq_map().splice_scratch is None


def test_a_hybrid_that_can_copy_a_range_still_splices(monkeypatch):
    b = swap_backend(family="kimi3", swa_full=True)
    monkeypatch.setattr(b, "_header_arch", lambda: "inkling2")
    b._is_hybrid, b._swa_window = True, 0
    assert not b._copies_whole_sequences_only()
    assert b._batched_seq_map().splice_scratch is not None


def test_a_later_turn_at_another_level_reaches_no_ranged_copy_there(
    whole_copy_rig, caplog
):
    """The abort of 2026-12-29: turns at 10, 100 and none through the real
    session manager. The first takes its level's head whole; the others keep
    it, each counted under this reason and said once at INFO, and the session
    holds the template's conversation after every turn."""
    r = whole_copy_rig()
    sid = r.start()
    done: list = []
    with caplog.at_level(logging.INFO):
        for effort, prompt, think, say in (
            (10, "Hi?", "Greet.", "Hello."),
            (100, "2+2?", "Add.", "4."),
            (None, "3+3?", "Add again.", "6."),
        ):
            r.turn(sid, prompt, thinks(think, say), effort=effort)
            done.append((prompt, say))
            assert r.held(sid) == r.history_form(done), effort
    assert not [op for op in r.ctx.ops if op[0] == "cp" and op[3:] != (-1, -1)]
    assert r.heads_seen == [(head_of(10), "0.2")] * 3
    assert r.mgr._sessions[sid].last_head_point == 10
    assert {k: v for k, v in r.counts().items() if v} == {
        "reasoning_head_installs": 1,
        "reasoning_head_kept_no_splice": 2,
    }
    kept = [x for x in caplog.records if "reasoning head kept" in x.getMessage()]
    assert [x.levelno for x in kept] == [logging.INFO] * 2
    assert "copies whole sequences only" in kept[0].getMessage()
    assert "head '0.2' stays (no_splice #1)" in kept[0].getMessage()


def test_a_turn_at_the_level_the_session_has_keeps_nothing_and_counts_nothing_there(
    whole_copy_rig,
):
    r = whole_copy_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=100)
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    r.turn(sid, "3+3?", SHUT.format(say="6."), effort=0)  # the gate's, as ever
    assert [h for h, _ in r.heads_seen] == [head_of(100)] * 3
    assert {k: v for k, v in r.counts().items() if v} == {
        "reasoning_head_installs": 1,
        "reasoning_head_kept_not_thinking": 1,
    }


def test_a_session_keeps_its_first_head_through_a_rebuild_there(whole_copy_rig):
    """The seat holds nothing after a rebuild, and a turn at another level
    still keeps the head the session started on: its history replays under
    that head."""
    r = whole_copy_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=100)
    r.rebuild()
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=50)
    assert r.heads_seen[-1] == (head_of(100), "0.99")
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])
    assert {k: v for k, v in r.counts().items() if v} == {
        "reasoning_head_installs": 1,
        "reasoning_head_kept_no_splice": 1,
    }


def test_the_boot_line_says_a_session_keeps_the_head_it_started_on_there(monkeypatch):
    b = swap_backend()
    assert "stale-body splice" in b._restricted_reasoning_clause()
    b = swap_backend()
    monkeypatch.setattr(b, "_header_arch", lambda: "kimi-k31")
    said = b._restricted_reasoning_clause()
    assert "installed whole for a stateless request and at a session's first" in said
    assert "a session keeps the head it started on" in said
    assert "splice" not in said


def test_admission_counts_the_reasoning_band_on_the_restricted_profile():
    """Each pinned level head is a whole copy on its own sequence: cells no
    seat's sum visits. Uncounted, admission promised them to a long session
    (2026-12-16: a turn cut by KV pressure at 512 tokens). Counted once each
    under count_shared_head_once, by _head_cells, so not twice."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    band = sum(h.n_tokens for h in eng._reasoning_heads.values())
    assert band > 0
    assert eng._band_occupancy() == band
    free = eng._free_cells(4096)
    eng._reasoning_heads.clear()
    assert eng._free_cells(4096) == free + band
    b2 = swap_backend()
    ctx2, eng2, seat2 = wired(b2)
    eng2.options.count_shared_head_once = True
    assert eng2._band_occupancy() == 0
    assert eng2._head_cells() >= band


def test_a_turn_the_band_leaves_no_room_for_is_refused_and_says_so():
    """The band's heads are held for the server's life: no session ending or
    snapshot purge frees them. A prompt that does not fit above the pinned
    seats AND the band can never be admitted, so admission says so at once
    (IMPOSSIBLE: a PromptTooLarge whose occupancy holds the band). Until
    2026-12-16 the floor left the band out: on the rig a session at 99,455
    cells asked a 3,082-token turn with 2,923 cells left, was queued behind
    nothing, and was failed as retriable after the 30 s grace by a message
    whose cells (seats 99,455, slack 4,096 of 114,688) left out the band's
    8,214."""
    from conftest import FakeBridge
    from core.errors import PromptTooLarge
    from inference.batched_engine import StreamRequest, _AdmitVerdict

    b = swap_backend()
    ctx, eng, seat = wired(b)
    band = eng._reasoning_band_cells()
    assert band > 0
    seat.n_tokens = 2_000  # a long session, its seat pinned between turns
    free = eng._free_cells(eng._pool_for(seat._n_ctx))  # band and slack out
    # room for this prompt above the seats alone, none above seats and band
    prompt = [5] * (free + band - 512)
    req = StreamRequest(
        prompt_tokens=prompt,
        max_tokens=1024,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=seat,
        request_id="edge",
        session_mode=True,
    )
    total = seat.n_tokens + len(prompt)
    verdict = eng._size_against_pool(req, seat._n_ctx, total)[1]
    assert verdict is _AdmitVerdict.IMPOSSIBLE
    assert eng._pinned_occupancy() >= seat.n_tokens + band
    eng._admit(req)
    assert isinstance(req.out.error, PromptTooLarge)
    assert f"reasoning band {band}" in eng._stall_message(req, seat._n_ctx)


# ── the engine's splice ───────────────────────────────────────────────


def _body(eng, seat, n=5):
    eng.eval_tokens_on_slot(seat, [60 + i for i in range(n)])


def test_the_splice_puts_the_new_head_under_the_old_body_and_keeps_its_state():
    """[new head][body]: the head's cells are the pinned level's, the body's
    are the seat's own (computed under the old head: stale), and the
    recurrent tail is the seat's (the old head's rows in it). Nothing else
    about the seat moves; the scratch is empty again."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    high = head(b, 100)
    n, ids = seat.n_tokens, list(seat.input_ids)
    body = {c for c in ctx.holds(seat.seq) if ctx.cells[c][0] >= 3}
    tail = ctx.tail(seat.seq)
    assert eng.splice_stale_body_sync(seat, high) is HeadSplice.SPLICED
    assert ctx.holds(seat.seq) == ctx.holds(high.seq) | body
    assert ctx.tail(seat.seq) == tail
    assert ctx.positions(eng._seq_map.splice_scratch) == []
    assert ctx.tail(eng._seq_map.splice_scratch) == ()
    assert (seat.n_tokens, seat.static_len) == (n, 3)
    assert seat.input_ids == high.tokens + ids[3:]
    assert seat._reasoning_current == "0.99"
    scratch = eng._seq_map.splice_scratch
    assert ctx.ops[-6:] == [
        ("rm", scratch, 0, -1),
        ("cp", high.seq, scratch, -1, -1),
        ("cp", seat.seq, scratch, 3, -1),
        ("rm", seat.seq, 0, -1),
        ("cp", scratch, seat.seq, -1, -1),
        ("rm", scratch, 0, -1),
    ]


def test_the_splice_verifies_a_body_that_ends_on_an_m_rope_image():
    """A seat whose body ends on an M-RoPE image (a turn put back to the
    image's end; MediaGap, 2026-12-21): the KV ends at the image's cells, below
    the seat's last position, on the scratch and on the seat alike. The
    splice's two checks ask the seat where it ends; asked for n - 1, the
    scratch read as UNVERIFIED and the level never took."""
    b = swap_backend()
    ctx, eng, seat = wired(b, MropeCtx(recurrent=True))
    _body(eng, seat, 2)
    at = seat.n_tokens

    def image(pos):
        ctx.decode_image(seat.seq, pos, 12)
        return pos + 4  # a 3 x 4 grid: 12 cells over 4 positions

    eng.eval_image_on_slot(seat, 12, image)
    assert seat.kv_end() == at == ctx.memory_seq_pos_max(seat.seq)
    gaps, debt = seat.media_gaps, seat.cell_debt
    assert eng.splice_stale_body_sync(seat, head(b, 100)) is HeadSplice.SPLICED
    assert seat.n_tokens == at + 4 and ctx.memory_seq_pos_max(seat.seq) == at
    assert (
        (seat.media_gaps, seat.cell_debt)
        == (gaps, debt)
        == (
            (MediaGap(at, at + 4, 8),),
            8,
        )
    )


def test_llama_cpps_splice_stays_refused_on_the_restricted_profile():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    ops = len(ctx.ops)
    assert eng.splice_head_sync(seat, head(b, 100)) is False
    assert len(ctx.ops) == ops and eng.h_hybrid_refusals == 1


@pytest.mark.parametrize("how", ["head only", "scrubbed", "cells lost"])
def test_a_seat_with_no_body_takes_the_head_whole(how):
    b = swap_backend()
    ctx, eng, seat = wired(b)
    if how != "head only":
        _body(eng, seat)
        if how == "scrubbed":
            eng._scrub_seat(seat, "test")
        else:
            eng.lose_cells()
    high = head(b, 100)
    assert eng.splice_stale_body_sync(seat, high) is HeadSplice.INSTALLED
    assert ctx.holds(seat.seq) == ctx.holds(high.seq)
    assert ctx.tail(seat.seq) == ctx.tail(high.seq)
    assert seat.input_ids == high.tokens and seat.n_tokens == 3
    assert seat.cells_lost is None and not seat._needs_context_refresh
    assert seat._reasoning_current == "0.99"


def test_an_unequal_head_is_refused_and_the_seat_untouched():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    before = (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq))
    ops = len(ctx.ops)
    assert eng.splice_stale_body_sync(seat, head(b, 0)) is HeadSplice.UNEQUAL
    assert (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq)) == before
    assert len(ctx.ops) == ops


def test_a_seat_with_a_ring_cut_pending_is_cleared_and_takes_the_head_whole():
    """With a drafter: the seat's last decode had rejected draft rows cut
    inside the rollback ring, and llama.cpp applies that cut only at the
    seat's next decode. A splice now would copy the body's recurrent state
    from before the cut. The seat is refreshed instead: cleared (the pending
    cut goes with its cells), the head forked whole; nothing of the old body
    or its tail stays, and its session replays its history under the head."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng._ring_cut_seqs.add(int(seat.seq))
    high = head(b, 100)
    assert eng.splice_stale_body_sync(seat, high) is HeadSplice.REPLAYED
    assert ctx.holds(seat.seq) == ctx.holds(high.seq)
    assert ctx.tail(seat.seq) == ctx.tail(high.seq)
    assert (seat.n_tokens, seat.static_len) == (high.n_tokens, high.n_tokens)
    assert seat.input_ids == list(high.tokens)
    assert seat._reasoning_current == "0.99"
    assert seat.checkpoint is None
    assert int(seat.seq) not in eng._ring_cut_seqs
    assert ctx.positions(eng._seq_map.splice_scratch) == []


def test_a_pending_ring_cut_changes_the_level_by_a_replay_and_is_counted():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng._ring_cut_seqs.add(int(seat.seq))
    assert b._splice_reasoning_head(seat, 100) is True
    assert b._current_reasoning_line(seat) == "0.99"
    health = b.get_health_status()
    assert health["reasoning_head_replays"] == 1
    assert health["reasoning_head_splices"] == 0


def test_a_session_whose_seat_has_a_cut_pending_follows_the_level_by_replay(swap_rig):
    """The whole path: the turn's level changes while the seat has a ring cut
    pending. The seat is cleared onto the new head, the session's earlier
    turns are replayed under it, and after the turn the session holds the
    template's conversation, as after a splice."""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.eng._ring_cut_seqs.add(int(r.seat.seq))
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    assert r.heads_seen[-1] == (head_of(100), "0.99")
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])
    counts = r.counts()
    assert counts["reasoning_head_replays"] == 1
    assert counts["reasoning_head_splices"] == 0


def test_a_copy_that_does_not_verify_leaves_the_seat_as_it_was(monkeypatch):
    """The ranged copy refused (here: it brought no body): the scratch ends at
    the head, not where the seat does. The scratch is cleared and the seat
    was never touched."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    before = (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq))
    real = ctx.memory_seq_cp

    def lossy(src, dst, p0, p1):
        if (p0, p1) != (-1, -1):
            ctx.ops.append(("cp", src, dst, p0, p1))
            return  # the ranged copy did nothing
        real(src, dst, p0, p1)

    monkeypatch.setattr(ctx, "memory_seq_cp", lossy)
    assert eng.splice_stale_body_sync(seat, head(b, 100)) is HeadSplice.UNVERIFIED
    assert (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq)) == before
    assert ctx.positions(eng._seq_map.splice_scratch) == []
    assert seat._reasoning_current is None


def test_a_move_that_does_not_verify_scrubs_the_seat(monkeypatch):
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    real = ctx.memory_seq_cp
    scratch = eng._seq_map.splice_scratch

    def lost_move(src, dst, p0, p1):
        if src == scratch:
            ctx.ops.append(("cp", src, dst, p0, p1))
            return  # the move brought nothing onto the seat
        real(src, dst, p0, p1)

    monkeypatch.setattr(ctx, "memory_seq_cp", lost_move)
    assert eng.splice_stale_body_sync(seat, head(b, 100)) is HeadSplice.SCRUBBED
    assert seat.n_tokens == 0 and seat._needs_context_refresh
    assert ctx.holds(seat.seq) == frozenset() and eng.h_hybrid_scrubs == 1
    assert seat._reasoning_current is None  # the head the session replays on


class _Restarts:
    """The engine's drafter: records restarts (drafting is not exercised)."""

    enabled = True

    def __init__(self):
        self.restarted: list = []

    def restart(self, seq):
        self.restarted.append(seq)


def test_the_drafter_restarts_its_copy_of_the_seat_after_a_splice():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    eng._spec = _Restarts()
    eng.splice_stale_body_sync(seat, head(b, 100))  # no body: installed whole
    assert eng._spec.restarted == []
    _body(eng, seat)
    eng.splice_stale_body_sync(seat, head(b, 10))
    assert eng._spec.restarted == [seat.seq]


def test_the_drafters_restart_drops_its_copy_and_resumes_at_the_targets_next():
    from inference.speculative_dflash import DFlashDrafter

    own, target = CellCtx(recurrent=False), CellCtx(recurrent=True)
    _decode(own, 4, range(0, 6))
    _decode(target, 4, range(0, 6))
    d = DFlashDrafter.__new__(DFlashDrafter)
    d.enabled, d.ctx, d.target = True, own, target
    d._resume, d.h_restarted = {}, 0
    d.restart(4)
    assert own.positions(4) == [] and d._resume == {4: 6} and d.h_restarted == 1
    assert d._end(4) == 5  # the next injected row of seq 4 starts the copy at 6


def test_a_checkpoint_taken_after_the_splice_restores_the_spliced_seat():
    """The splice never touches the spare: a turn's checkpoint taken after it
    copies [new head][body] onto the spare, and its restore brings that
    back, the line with it."""
    from conftest import FakeBridge, FakeSampler
    from inference.batched_engine import StreamRequest

    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng.splice_stale_body_sync(seat, head(b, 100))
    sampler = FakeSampler([10, 11, EOG])
    eng._sampler_factory = lambda req: sampler
    req = StreamRequest(
        prompt_tokens=[70, 71, 72, 73],
        max_tokens=8,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=seat,
        request_id="t",
        session_mode=True,
        checkpoint_at=2,
    )
    eng._admit(req)
    while eng._has_active_streams():
        eng._step()
    boundary = 8 + 2  # head 3 + body 5, then two prompt tokens
    seat._reasoning_current = "elsewhere"  # whatever came after the capture
    assert seat.rollback_to(boundary) is True
    assert seat.input_ids == head(b, 100).tokens + [60, 61, 62, 63, 64, 70, 71]
    assert seat._reasoning_current == "0.99"
    assert ctx.memory_seq_pos_max(seat.seq) == boundary - 1


# ── the backend's decisions ───────────────────────────────────────────


def test_the_0_point_and_an_unequal_head_keep_the_head_and_are_counted(caplog):
    """inkling's 0 does not think on a gated family: option (b) keeps the
    head, the gate closes the turn. A graded point whose head came out of
    another length (here 0.7's) is refused by the splice. Each is counted
    by its reason and logged; neither touches the seat."""
    b = swap_backend()
    ctx, eng, seat = wired(b, heads={"0.7": [1, 2, 3, 1050]})
    _body(eng, seat)
    ops = len(ctx.ops)
    with caplog.at_level(logging.INFO):
        assert b._splice_reasoning_head(seat, 0) is False
        assert b._splice_reasoning_head(seat, 50) is False
    assert len(ctx.ops) == ops and b._current_reasoning_line(seat) == "0.9"
    health = b.get_health_status()
    assert health["reasoning_head_kept_not_thinking"] == 1
    assert health["reasoning_head_kept_unequal_length"] == 1
    assert health["reasoning_head_splices"] == 0
    msgs = [r.getMessage() for r in caplog.records]
    assert any("not_thinking #1" in m for m in msgs)
    assert any("4-token head vs its 3-token static" in m for m in msgs)


def test_a_failed_copy_keeps_the_head_and_is_counted(monkeypatch):
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    monkeypatch.setattr(
        eng, "splice_stale_body_sync", lambda slot, h: HeadSplice.UNVERIFIED
    )
    assert b._splice_reasoning_head(seat, 100) is False
    assert b._current_reasoning_line(seat) == "0.9"
    assert b.get_health_status()["reasoning_head_kept_copy_failed"] == 1


def test_health_and_graphql_carry_every_swap_counter():
    from api.graphql_api import HealthStatus
    from inference.backends.llama_cpp_backend import REASONING_HEAD_HEALTH

    b = swap_backend()
    wired(b)
    health = b.get_health_status()
    fields = set(HealthStatus.__dataclass_fields__)
    for key in REASONING_HEAD_HEALTH:
        assert health[key] == 0 and key in fields, key


def test_the_graphql_health_query_answers_every_swap_counter_with_its_value(
    monkeypatch,
):
    """A field the resolver never fills reads 0 for ever: each counter the
    backend reports comes out of the health query with its own value."""
    import asyncio

    import api.graphql_api as gql
    from inference.backends.llama_cpp_backend import REASONING_HEAD_HEALTH

    def camel(key: str) -> str:
        first, *rest = key.split("_")
        return first + "".join(part.title() for part in rest)

    counts = {key: n for n, key in enumerate(REASONING_HEAD_HEALTH, start=1)}
    monkeypatch.setattr(
        gql,
        "get_health_status",
        lambda: {"status": "ready", "pool_size": 1, "available_instances": 1, **counts},
    )
    query = "{ health { %s } }" % " ".join(camel(key) for key in counts)
    result = asyncio.run(gql.schema.execute(query))
    assert result.errors is None, result.errors
    assert result.data["health"] == {camel(key): n for key, n in counts.items()}


@pytest.mark.parametrize("arch", ["inkling2", "kimi-k31"])
def test_a_stateless_completion_installs_the_level_whole_and_puts_the_persona_back(
    monkeypatch, arch
):
    """A completion with an effort, on the restricted profile: the level's head
    forked onto the fresh seat for the request (exact), the persona head
    forked back after it. Both are whole copies, so a cache that copies whole
    sequences only serves it the same."""
    from inference.generate_options import GenerateOptions

    b = swap_backend()
    monkeypatch.setattr(b, "_header_arch", lambda: arch)
    b._ready_event.set()
    ctx = CellCtx(recurrent=True, whole_copies=arch == "kimi-k31")
    ctx, eng, seat = wired(b, ctx)
    seen: list = []

    def submit(req):
        seen.append(list(req.slot.input_ids))
        req.out.finish()
        return "s"

    eng.submit = submit
    eng.cancel = lambda sid: None
    out = asyncio.run(
        b.generate_async(
            seat,
            head_of(75) + [77],
            max_tokens=8,
            temperature=0.0,
            options=GenerateOptions(effort=100),
        )
    )
    assert out == "" and seen == [head(b, 100).tokens]
    assert seat.input_ids == head_of(75) and seat._reasoning_current is None
    assert ctx.holds(seat.seq) == ctx.holds(head(b, 75).seq)
    assert b.get_health_status()["reasoning_head_installs"] == 1


# ── sessions: the level follows each turn ─────────────────────────────


def test_a_session_follows_each_turns_effort(swap_rig):
    """Turns at 10, 100, 0, 50 and none: the turn-0 install, a splice to 100,
    the 0 turn kept on the 100 head (option (b): its gate closes it), a
    splice to 50, and a turn without an effort back to the default (75).
    After every turn the session holds the template's conversation."""
    r = swap_rig()
    sid = r.start()
    turns = [
        (10, "Hi?", thinks("Greet.", "Hello."), "Hello."),
        (100, "2+2?", thinks("Add.", "4."), "4."),
        (0, "3+3?", SHUT.format(say="6."), "6."),
        (50, "4+4?", thinks("Add again.", "8."), "8."),
        (None, "5+5?", thinks("Once more.", "10."), "10."),
    ]
    done: list = []
    for effort, prompt, text, content in turns:
        r.turn(sid, prompt, text, effort=effort)
        done.append((prompt, content))
        assert r.held(sid) == r.history_form(done), effort
    want = [10, 100, 100, 50, 75]
    assert [h for h, _ in r.heads_seen] == [head_of(at) for at in want]
    assert [line for _, line in r.heads_seen] == ["0.2", "0.99", "0.99", "0.7", None]
    assert r.mgr._sessions[sid].last_head_point == 75
    assert r.counts() == {
        "reasoning_head_installs": 1,
        "reasoning_head_splices": 3,
        "reasoning_head_replays": 0,
        "reasoning_head_reads": 0,
        "reasoning_head_kept_not_thinking": 1,
        "reasoning_head_kept_unequal_length": 0,
        "reasoning_head_kept_no_pin": 0,
        "reasoning_head_kept_no_band": 0,
        "reasoning_head_kept_no_splice": 0,
        "reasoning_head_kept_copy_failed": 0,
    }


def test_without_the_key_every_turn_runs_on_the_default_head(swap_rig):
    """With the key off the same session keeps the default (75) head at
    every turn; only the gate follows."""
    r = swap_rig(key=False)
    sid = r.start()
    for effort in (10, 100, 50):
        r.turn(sid, "Hi?", thinks("Think.", "Hello."), effort=effort)
    assert [h for h, _ in r.heads_seen] == [head_of(75)] * 3
    assert r.counts()["reasoning_head_splices"] == 0


def test_the_session_completion_reports_the_head_and_the_reasoning(swap_rig):
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    text, _n, cache = r.complete(sid, "2+2?", thinks("Add it up.", "4."), effort=100)
    assert text == "4."
    assert cache["effort_point"] == 100 and cache["head_effort_point"] == 100
    assert cache["reasoning_tokens"] == len("Add it up.")  # TextTok: one id a char
    _t, _n, cache = r.complete(sid, "3+3?", SHUT.format(say="6."), effort=0)
    assert cache["effort_point"] == 0 and cache["head_effort_point"] == 100
    assert cache["reasoning_tokens"] == 0


def test_a_replay_after_a_swap_rebuilds_on_the_installed_head(swap_rig):
    """A context rebuild drops the seat's cells. The next turn asks for 0,
    which keeps the head the session runs on (option (b)), so nothing swaps:
    the seat is restored on that head, the 100 head, not the persona's, and
    the history replays under it, the exact route. (The seat keeps its line
    through the rebuild: lose_cells.)"""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    r.rebuild()
    mark = len(r.ctx.ops)
    r.turn(sid, "3+3?", SHUT.format(say="6."), effort=0)
    high = head(r.backend, 100)
    assert ("cp", high.seq, r.seat.seq, -1, -1) in r.ctx.ops[mark:]
    assert r.heads_seen[-1] == (high.tokens, "0.99")
    pos, prompt, _at = r.submitted[-1]
    before = r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])
    assert pos == 3 and prompt[: len(before)] == before  # replayed from the head
    assert r.held(sid) == r.history_form(
        [("Hi?", "Hello."), ("2+2?", "4."), ("3+3?", "6.")]
    )
    assert r.counts()["reasoning_head_splices"] == 1
    assert r.counts()["reasoning_head_kept_not_thinking"] == 1


def test_a_rebuild_then_a_new_level_installs_it_and_replays(swap_rig):
    """The seat holds nothing after a rebuild: a turn at another level takes
    its head whole (no body to splice under) and replays onto it."""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=100)
    r.rebuild()
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=50)
    assert r.heads_seen[-1] == (head_of(50), "0.7")
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])
    assert r.counts()["reasoning_head_installs"] == 2  # turn 0, and this one
    assert r.counts()["reasoning_head_splices"] == 0


def test_a_rewind_after_a_swap_replays_on_the_installed_head(swap_rig):
    """The rewound turn comes off the history; the seat still holds it, so the
    next turn's check fails and the seat is restored on the head the session
    runs on (the 100 head the rewound turn spliced in), and the history
    replays under it. (Sent again with the SAME prompt at a thinking effort,
    an inkling turn has nothing left to decode past its boundary; the
    session manager's _replay_base handles that case since 2026-12-15.)"""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.turn(sid, "2+2?", thinks("Add.", "5."), effort=100)
    sess = r.mgr._sessions[sid]
    got = asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert got["ok"] and got["reason"] == "history_truncated"
    mark = len(r.ctx.ops)
    r.turn(sid, "Two plus two?", thinks("Add.", "4."), effort=100)
    high = head(r.backend, 100)
    assert ("cp", high.seq, r.seat.seq, -1, -1) in r.ctx.ops[mark:]
    assert r.heads_seen[-1] == (high.tokens, "0.99")
    assert r.submitted[-1][0] == 3  # the head alone: a replay
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("Two plus two?", "4.")])


def test_the_put_back_follows_the_head_the_turn_ran_on(swap_rig):
    """Each turn's checkpoint was taken under the head the turn ran on, and
    the put-back restores the seat to its boundary with that head: the seat
    is a prefix of the conversation and its head is the turn's."""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    assert r.restores() == 2 and r.mgr.h_history_rollback_failures == 0
    assert r.seat.input_ids[:3] == head_of(100)
    assert r.seat._reasoning_current == "0.99"
    form = r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])
    assert r.seat_tokens() == form[: len(r.seat_tokens())]


def test_the_pending_replay_is_decoded_under_the_new_head(swap_rig):
    """A put-back leaves the turn's replay R pending in the history while the
    seat stops at the turn's boundary. The next turn's swap splices the new
    head under what the seat holds, and the turn then submits R ahead of its
    own tokens: the pending answer is not lost, it is decoded under the new
    head."""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    held_before = r.seat.n_tokens
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=100)
    pos, prompt, _at = r.submitted[1]
    assert pos == held_before
    assert prompt == r.replay("Hello.") + r.turn_tokens("2+2?", 100, first=False)
    assert r.heads_seen[1] == (head_of(100), "0.99")
    assert r.counts()["reasoning_head_splices"] == 1


def test_an_abandoned_turn_is_put_back_before_the_next_turns_swap(
    swap_rig, monkeypatch
):
    """A turn that did not commit left its checkpoint armed (taken under the
    100 head it ran on). The next turn restores it first, the head coming
    back with the seat, and only then swaps to its own level (50): the
    restore never brings an old head back over a newer one."""
    r = swap_rig()
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.abandon(sid, "2+2?", thinks("Add.", "4."), effort=100)
    assert r.seat.checkpoint is not None
    assert r.seat.checkpoint.reasoning_line == "0.99"
    order: list = []
    rollback = r.seat.rollback_to
    swap = r.backend._splice_reasoning_head
    monkeypatch.setattr(
        r.seat, "rollback_to", lambda pos: order.append("restore") or rollback(pos)
    )
    monkeypatch.setattr(
        r.backend,
        "_splice_reasoning_head",
        lambda inst, e: order.append(("swap", inst._reasoning_current))
        or swap(inst, e),
    )
    r.turn(sid, "3+3?", thinks("Add.", "6."), effort=50)
    assert order[:2] == ["restore", ("swap", "0.99")]
    assert r.heads_seen[-1] == (head_of(50), "0.7")
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("3+3?", "6.")])
    assert r.counts()["reasoning_head_splices"] == 2  # to 100, then to 50


def test_a_purge_to_the_head_reforks_the_installed_head():
    """A restricted purge back to the head re-forks the head the seat runs
    on, a level's after a swap, not the persona's."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    high = head(b, 100)
    eng.splice_stale_body_sync(seat, high)
    eng._purge_seat(seat, 3)
    assert seat.input_ids == high.tokens and seat._reasoning_current == "0.99"
    assert ctx.holds(seat.seq) == ctx.holds(high.seq)


def test_the_session_prefix_reads_the_installed_head():
    """After a swap the seat's prefix is measured past the level's head, and
    a seat whose first tokens are not that head holds nothing the session can
    append to."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng.splice_stale_body_sync(seat, head(b, 100))
    b._stamp_line(seat, "0.99")
    body = [60, 61, 62, 63, 64]
    assert b.session_base_len(seat) == 3
    assert b.session_kv_prefix(seat, body + [9]) == 5
    seat.input_ids[:3] = head_of(75)  # the persona's head under a 0.99 record
    assert b.session_kv_prefix(seat, body + [9]) is None


def test_a_head_of_another_length_keeps_the_sessions_arithmetic_true(swap_rig):
    """A turn-0 install is a whole fork and takes a head of any length (here
    the 10 point's made one token longer than the persona's). Every later
    position the session computes (its prefix, the put-back's boundary) is
    counted past THAT head, so each turn is put back where its checkpoint
    was taken and the conversation stays the template's."""
    r = swap_rig(heads={"0.2": [1, 2, 3, 1010]})
    sid = r.start()
    r.turn(sid, "Hi?", thinks("Greet.", "Hello."), effort=10)
    r.turn(sid, "2+2?", thinks("Add.", "4."), effort=10)
    assert r.heads_seen[-1] == ([1, 2, 3, 1010], "0.2")
    assert r.mgr.h_history_rollback_failures == 0 and r.restores() == 2
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("2+2?", "4.")])


def test_a_family_that_keeps_its_reasoning_swaps_before_the_append_check(
    swap_rig, monkeypatch
):
    """The restricted profile's other session path (a family whose template
    keeps earlier reasoning: no checkpoints, the append check): the swap runs
    first, the seat's KV still holds the session under the new head, and the
    turn appends; turn 0 installs."""
    import inference.backends.llama_cpp_backend as lcb

    monkeypatch.setattr(sm, "drops_prior_reasoning", lambda model_cfg: False)
    monkeypatch.setattr(lcb, "drops_prior_reasoning", lambda model_cfg: False)
    r = swap_rig()
    sid = r.start()
    sess = r.mgr._sessions[sid]
    held: list = []
    for effort in (10, 100, 50):
        r.turn(sid, "Hi?", thinks("Think.", "Hello."), effort=effort)
        held.append(len(sess.token_history))
    assert [line for _, line in r.heads_seen] == ["0.2", "0.99", "0.7"]
    # each turn after the first appends where the last one ended: no replay
    assert [pos for pos, _p, _a in r.submitted] == [3, 3 + held[0], 3 + held[1]]
    assert r.seat.input_ids[3 : r.seat.n_tokens] == sess.token_history
    assert r.counts()["reasoning_head_splices"] == 2
    assert r.restores() == 0 and r.seat.checkpoint is None


# ── Qwen 3.8: the official medium at 50, heads of one length, sessions that follow (2026-12-31) ──
#
# The operator, 2026-12-31: "I would just pad them to equal lengths", and "Qwen 3.8 does support a proper medium that could fill
# 50 and a no think for 0". The official medium writes NO sentence (tests/fixtures/qwen38_chat_template.jinja:66-70 has a
# sentence for xhigh and low alone), so its head is the thinking-off head: three heads, not four.

FILLER = "<|audio_pad|>"
QWEN_EFFORTS = (0, 10, 50, 75, 100)

#: The two sentences in the 27B's own vocabulary (qwen35's pre-tokenizer and merges, read from the header of
#: Qwen3.8-27B-UD-IQ4_XS.gguf, 2026-12-31), the blank line after each included: 26 tokens and 38. HEAD_SWAP.md §4's whole
#: heads of 18 / 44 / 56 tokens differ by the same.
LOW = (
    "Reason|ing| effort| is| set| to| low|.| Keep| your| thinking| brief| and| focused|,| moving| directly| to| the"
    "| conclusion| without| unnecessary| elabor|ation|.|\n\n"
).split("|")
XHIGH = (
    "Reason|ing| effort| is| set| to| x|high|.| Please| think| carefully| through| the| task|,| validate| key"
    "| assumptions|,| consider| plausible| alternatives|,| and| prioritize| correctness|,| consistency|,| and| clarity"
    "| in| the| final| answer|.|\n\n"
).split("|")


class RealSentences:
    """The family's sentences cut as the model's vocabulary cuts them, the filler and the frame whole, every other character a
    token of its own."""

    def tokenize(self, b, add_special=False, parse_special=False):
        text, out = b.decode(), []
        whole = {"".join(LOW): LOW, "".join(XHIGH): XHIGH}
        for mark in (FILLER, "<|im_start|>", "<|im_end|>") if parse_special else ():
            whole[mark] = [mark]
        while text:
            for known, pieces in whole.items():
                if text.startswith(known):
                    out += pieces
                    text = text[len(known) :]
                    break
            else:
                out.append(text[0])
                text = text[1:]
        return out

    def token_is_eog(self, t):
        return t == "<|im_end|>"


@pytest.fixture
def qwen_heads(monkeypatch, tmp_path):
    """padding -> {effort: the head as the builder makes it, in RealSentences' tokens}."""
    import inference.metadata as metadata
    import inference.tokenizer as tokenizer
    import preprocessing.builder as builder

    (tmp_path / "SOUL.md").write_text("You help in a kitchen garden.")
    nothing = {f: None for f in metadata.ModelMetadata.__dataclass_fields__}
    monkeypatch.setattr(
        metadata, "read_metadata", lambda t: metadata.ModelMetadata(**nothing)
    )
    for quiet in ("log_metadata", "log_metadata_vs_config"):
        monkeypatch.setattr(metadata, quiet, lambda m: None)
    monkeypatch.setattr(builder, "maybe_generate_tools_txt", lambda *a: None)
    monkeypatch.setattr(tokenizer, "create_tokenizer", lambda c: RealSentences())

    def build(padding: bool) -> dict:
        config = make_config(
            {
                "family": "qwen38",
                "default_effort": 100,
                "reasoning_head_swap": True,
                "reasoning_head_padding": padding,
            }
        )
        config.prompt.persona_file = str(tmp_path / "SOUL.md")
        return {e: builder.build_static_tokens(config, effort=e) for e in QWEN_EFFORTS}

    return build


# ── the points ────────────────────────────────────────────────────────


def test_fifty_is_the_official_medium_and_thinks_under_no_sentence():
    schema = load_schema("qwen38")
    got = {e: resolve_effort(schema, e, model_cfg=None) for e in QWEN_EFFORTS}
    assert [got[e].think for e in QWEN_EFFORTS] == [False, True, True, True, True]
    assert got[50].line == got[0].line == ""
    assert got[10].line.startswith("Reasoning effort is set to low.")
    assert got[75].line == got[100].line
    assert got[100].line.startswith("Reasoning effort is set to xhigh.")


# ── the padding, token by token ───────────────────────────────────────


def test_every_levels_head_has_one_length_and_differs_by_fillers_alone(qwen_heads):
    """38 fillers where no sentence stands, 12 after the brief one, none after the top one, which is the template's own."""
    plain, padded = qwen_heads(False), qwen_heads(True)
    assert {e: h.count(FILLER) for e, h in padded.items()} == {
        0: 38,
        10: 12,
        50: 38,
        75: 0,
        100: 0,
    }
    assert len({len(h) for h in padded.values()}) == 1
    assert len({len(h) for h in plain.values()}) == 3
    for e in QWEN_EFFORTS:
        assert [t for t in padded[e] if t != FILLER] == plain[e]


def test_the_fillers_stand_where_the_sentence_does():
    """Inside the system message, after the sentence and its blank line or in their place, before the identity line."""
    r = get_renderer("qwen38").for_config(make_config({"family": "qwen38"}))
    opened, body = "<|im_start|>system\n", "You are a helpful assistant.\nP<|im_end|>\n"

    def text(effort, n):
        return join_segments(
            r.render_system_segments(persona="P", effort=effort, fillers=n)
        )

    low = "".join(LOW)
    assert text(10, 2) == opened + low + FILLER * 2 + body
    assert text(50, 3) == opened + FILLER * 3 + body
    assert text(0, 3) == text(50, 3)
    segments = r.render_system_segments(persona=FILLER, effort=50, fillers=1)
    assert (FILLER, True) in segments  # parsed as the control token
    assert not [s for s, framing in segments if framing and "helpful" in s]


# ── a session follows each turn ───────────────────────────────────────


@pytest.fixture
def qwen_session(monkeypatch, qwen_heads):
    """padding -> a SwapRig on qwen38, resting at 100, whose pinned heads are the builder's."""
    prev = getattr(get_config, "_config", None)

    def build(padding=True, arch="qwen35"):
        ids: dict = {}
        built = {
            e: [ids.setdefault(t, 1 + len(ids)) for t in h]
            for e, h in qwen_heads(padding).items()
        }
        set_config(make_config({"family": "qwen38", "default_effort": 100}))
        made = SwapRig(
            family="qwen38",
            default_effort=100,
            level_heads=built,
            prepare=lambda b: monkeypatch.setattr(b, "_header_arch", lambda: arch),
        )
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: made.tok)
        made.built = built
        return made

    yield build
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


def _walk(r, efforts) -> list:
    """The effort whose head each turn of one session ran on (the first that renders it)."""
    sid = r.start()
    for effort in efforts:
        said = "Yes." if effort == 0 else "I look.\n</think>\n\nYes."
        r.turn(sid, "Well?", said, effort=effort)
    by_head = {tuple(h): e for e, h in reversed(r.built.items())}
    return [by_head[tuple(head)] for head, _line in r.heads_seen]


#: What the sessions of the flows ask, turn by turn, and the head each turn must run on. A turn at 0 has no head of its own: its
#: gate closes it under whichever head stands. 50's head is found as 0's, the same tokens; 100's as 75's.
SESSIONS = {
    "run_session, then the verdict": ([10, 10, 75], [10, 10, 75]),
    "run_session, then the UX verdict": ([10, 10, 50], [10, 10, 0]),
    "diagnose_issue": ([50, 10, 50, 75, 75], [0, 10, 0, 75, 75]),
    "deep_search": ([10, 10], [10, 10]),
    "escalate": ([50, 50, 10], [0, 0, 10]),
    "classify": ([0, 0, 50], [75, 75, 0]),
    "consumer_session, then the polish questions": ([0, 10, 50], [75, 10, 0]),
    "patch": ([75, 75, 0], [75, 75, 75]),
    "a turn that names no effort": ([10, None], [10, 75]),
}


@pytest.mark.parametrize("asked, ran_on", SESSIONS.values(), ids=list(SESSIONS))
def test_every_turn_of_a_session_is_served_at_its_level(qwen_session, asked, ran_on):
    r = qwen_session()
    assert _walk(r, asked) == ran_on
    counts = r.counts()
    assert counts["reasoning_head_kept_unequal_length"] == 0
    kept = {k: v for k, v in counts.items() if "_kept_" in k and v}
    assert set(kept) <= {"reasoning_head_kept_not_thinking"}
    assert r.restores() == 0  # the seat's body stays: no history read again


def test_without_the_padding_the_session_keeps_its_first_head(qwen_session):
    r = qwen_session(padding=False)
    assert _walk(r, [10, 10, 75]) == [10, 10, 10]
    assert r.counts()["reasoning_head_kept_unequal_length"] == 1


def test_a_cache_that_copies_whole_sequences_keeps_it_whatever_the_length(qwen_session):
    """Flash-Next's memory (qwen4exp): equal heads do not help there, so its config does not pad."""
    r = qwen_session(arch="qwen4exp")
    assert _walk(r, [10, 10, 75]) == [10, 10, 10]
    assert r.counts()["reasoning_head_kept_no_splice"] == 1


def test_the_medium_costs_no_sequence():
    """Medium and thinking-off render one line, so one pinned head serves both: two pinned heads and the splice's scratch."""
    b = swap_backend(family="qwen38", default_effort=100, swa_full=True)
    assert len(b._reasoning_pin_levels) == 2 and "" in b._reasoning_pin_levels
    m = b._batched_seq_map()
    assert len(m.reasoning_seqs) == 2 and m.splice_scratch is not None
