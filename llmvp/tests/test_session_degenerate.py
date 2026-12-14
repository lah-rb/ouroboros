"""Session-layer behavior on a degenerate turn (the Gemma-4 repetition gate).

Guards the safety-critical invariant: when the backend raises
DegenerateGenerationError mid-generation, ``session_turn`` must
  * NOT persist the degenerate turn (history never extended, no state saved),
  * leave turn_count untouched,
  * re-raise so the failure surfaces cleanly upstream.

And the happy path advances the turn. Non-resident sessions are FULL REPLAY
by construction since 2026-07-30 (the legacy save_state/load_state splice
was deleted, OPEN_TASKS §4): a replay turn restores the persona's static
through the backend (restore_session_static) and re-feeds the history.

The tokenizer/renderer/config are stubbed so the test needs no model.
"""

import ast
import asyncio
import dataclasses
from pathlib import Path

import pytest

import core.session_manager as sm
from conftest import session_turn_stubs
from core.config import GenerationConfig
from core.session_manager import SessionManager, SessionState
from inference.repetition import DegenerateGenerationError
from ouro_llama.core import Context


class FakeInstance:
    """A seat as the session layer sees it: no context rebuild under it."""

    cells_lost = None


class FakeBackend:
    """Backend whose generate_stream_async is supplied per-test; it records
    every persona-static restore (the seat's head fork) by the seat restored.

    Carries its own config (Phase 2a: the manager reads
    self._backend.config, never the global)."""

    def __init__(self, gen_factory, config=None):
        self._gen_factory = gen_factory
        self.config = config if config is not None else _FakeConfig()
        self.restores: list = []

    def restore_session_static(self, instance):
        self.restores.append(instance)

    def generate_stream_async(self, **kwargs):
        return self._gen_factory()


class _FakeModel:
    family = "chatml"


class _FakeConfig:
    model = _FakeModel()
    generation = GenerationConfig.model_construct()  # the schema's defaults


@pytest.fixture(autouse=True)
def _stub_session_deps(monkeypatch):
    """Stub the model-dependent helpers session_turn calls (thinking on, as
    the per_request policy was)."""
    session_turn_stubs(monkeypatch, [1, 2, 3])


def _make_session(mgr):
    inst = FakeInstance()
    sess = SessionState(instance=inst)
    mgr._sessions["s1"] = sess
    return inst, sess


def test_degenerate_turn_never_persists_and_never_splices():
    async def degen_gen():
        yield "partial-before-collapse"
        raise DegenerateGenerationError("run-length 48 of token 5", tokens_generated=48)

    backend = FakeBackend(degen_gen)
    mgr = SessionManager(backend)
    inst, sess = _make_session(mgr)

    async def drive():
        chunks = []
        with pytest.raises(DegenerateGenerationError):
            async for c in mgr.session_turn(
                "s1", "hello", max_tokens=64, temperature=0.7
            ):
                chunks.append(c)
        return chunks

    chunks = asyncio.run(drive())

    assert chunks == ["partial-before-collapse"]  # partial yielded, then abort
    assert backend.restores == [inst], "the turn started from the static"
    assert sess.token_history == [], "a degenerate turn never enters history"
    assert sess.turn_count == 0, "a degenerate turn must not advance turn_count"


def test_normal_turn_advances_without_state_surgery():
    async def good_gen():
        for ch in ("hello ", "world"):
            yield ch

    mgr = SessionManager(FakeBackend(good_gen))
    inst, sess = _make_session(mgr)

    async def drive():
        return [
            c
            async for c in mgr.session_turn("s1", "hi", max_tokens=64, temperature=0.7)
        ]

    chunks = asyncio.run(drive())

    assert "".join(chunks) == "hello world"
    assert sess.token_history == [1, 2, 3], "the turn enters history instead"
    assert sess.turn_count == 1
    assert sess.last_assistant_text == "hello world"


def test_a_streamed_turn_hands_its_thinking_to_the_tracker():
    """A streamed turn yields raw chunks; its reasoning still has to reach the
    tracker's last-thinking channel (the GraphQL thinking endpoint). Until
    2026-12-11 that happened only as a by-product of the prior-turn strip,
    which went with pool mode."""
    from unittest.mock import patch

    import core.inference as ci
    from core.generation_tracker import get_tracker

    async def thinking_gen():
        for ch in (
            "<|channel>thought\nweigh the two ",
            "options<channel|>",
            "Take the first.",
        ):
            yield ch

    mgr = SessionManager(FakeBackend(thinking_gen))
    _inst, sess = _make_session(mgr)

    async def drive():
        return [
            c
            async for c in mgr.session_turn(
                "s1", "which one?", max_tokens=64, temperature=0.7
            )
        ]

    with (
        patch.object(ci, "_get_fsm_family", return_value="gemma"),
        patch.object(ci, "_get_delimiter", return_value="<channel|>"),
    ):
        chunks = asyncio.run(drive())

    assert "".join(chunks).endswith("Take the first."), "the stream is still raw"
    got = (get_tracker().get_thinking() or {}).get("content", "")
    assert "weigh the two options" in got
    assert sess.turn_count == 1


#: The state (de)serialization ops: every ``state_*`` method of ouro_llama's
#: Context (state_get / state_set / state_seq_get / ...), read from the class
#: so a new one is covered, and the shim's own ``ouro_state_*`` functions.
_STATE_OPS = {name for name in vars(Context) if name.startswith("state_")}


def _state_op_uses(tree: ast.AST) -> list:
    """(line, op) for every use of a state op in *tree*: an attribute or a
    name (called or passed by reference) and ``getattr(x, "<op>")``. Comments
    and docstrings are not code and never count."""

    def is_op(name: str) -> bool:
        return name in _STATE_OPS or name.startswith("ouro_state_")

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and is_op(node.attr):
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.Name) and is_op(node.id):
            found.append((node.lineno, node.id))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and is_op(node.args[1].value)
        ):
            found.append((node.lineno, node.args[1].value))
    return found


def test_state_serialization_stays_in_the_backend():
    """The session layer never (de)serializes a sequence's state: that is the
    backend's (the per-turn save_state/load_state splice was deleted
    2026-07-30, and SessionState has no field to carry one). Read from the
    session layer's syntax trees (core/session*.py), so a comment naming an
    op is not a use and a reference passed without a call is one."""
    assert "current_state" not in {f.name for f in dataclasses.fields(SessionState)}
    assert _STATE_OPS >= {"state_seq_get", "state_seq_set"}, _STATE_OPS
    session_layer = sorted(Path(sm.__file__).parent.glob("session*.py"))
    assert Path(sm.__file__) in session_layer
    hits = [
        f"core/{path.name}:{line}: {op}"
        for path in session_layer
        for line, op in _state_op_uses(ast.parse(path.read_text()))
    ]
    assert not hits, "state serialization belongs to the backend:\n" + "\n".join(hits)


@pytest.mark.parametrize(
    "source,found",
    [
        ("ctx.state_seq_get(0)", True),
        ("blob = inst._ctx.state_get()", True),
        ("restore = ctx.state_seq_set", True),
        ('getattr(ctx, "state_seq_set")(blob, 0)', True),
        ("lib.ouro_state_seq_get(h, buf, n, 0, 0)", True),
        ("# ctx.state_seq_get(0) is the backend's", False),
        ('"""state_seq_set restores a sequence"""', False),
        ("self.state_cache = {}", False),
    ],
    ids=[
        "call",
        "whole-state",
        "reference",
        "getattr",
        "shim",
        "comment",
        "docstring",
        "other-name",
    ],
)
def test_the_state_rule_reads_every_form(source, found):
    assert bool(_state_op_uses(ast.parse(source))) is found


# ── session temperature floor ─────────────────────────────────────────


def test_session_temp_floor_engages_at_depth():
    from core.session_manager import _effective_session_temperature

    from core.config import GenerationConfig

    Cfg = lambda: GenerationConfig(session_temp_floor=0.5)  # noqa: E731

    # Shallow turns keep the requested temperature (the schema's default
    # session_temp_floor_after_turn: 2).
    assert _effective_session_temperature(0.2, 0, Cfg()) == 0.2
    assert _effective_session_temperature(0.2, 1, Cfg()) == 0.2
    # Third turn onward is floored.
    assert _effective_session_temperature(0.2, 2, Cfg()) == 0.5
    assert _effective_session_temperature(0.2, 7, Cfg()) == 0.5
    # Requested temps above the floor are untouched.
    assert _effective_session_temperature(0.8, 7, Cfg()) == 0.8


def test_session_temp_floor_disabled_when_unset():
    from core.session_manager import _effective_session_temperature

    class Cfg:
        session_temp_floor = None
        session_temp_floor_after_turn = None

    assert _effective_session_temperature(0.1, 9, Cfg()) == 0.1


def test_session_temp_floor_custom_depth():
    from core.session_manager import _effective_session_temperature

    class Cfg:
        session_temp_floor = 0.4
        session_temp_floor_after_turn = 0  # every session turn

    assert _effective_session_temperature(0.1, 0, Cfg()) == 0.4


def test_floored_deep_turn_completes_through_session_turn():
    """REGRESSION: the floor's log line referenced an undefined name
    (`logger` vs this module's `log`), so the first time the floor ever
    APPLIED in production it raised NameError mid-turn, leaked the
    pinned session, and active=1/limit=1 deadlocked every session flow.
    The pure-function tests above never execute the logging branch —
    this drives the floor through session_turn itself."""

    class _FloorConfig(_FakeConfig):
        # session_temp_floor_after_turn unset: the third turn on
        generation = GenerationConfig.model_construct(session_temp_floor=0.5)

    async def good_gen(**kwargs):
        yield "ok"

    seen_temps = []

    class _SpyBackend(FakeBackend):
        def generate_stream_async(self, **kwargs):
            seen_temps.append(kwargs.get("temperature"))
            return self._gen_factory()

    mgr = SessionManager(_SpyBackend(good_gen, config=_FloorConfig()))
    inst, sess = _make_session(mgr)
    sess.turn_count = 2  # third turn — floor engages

    async def drive():
        return [
            c
            async for c in mgr.session_turn("s1", "hi", max_tokens=64, temperature=0.2)
        ]

    chunks = asyncio.run(drive())

    assert chunks == ["ok"]  # the turn completes (no NameError)
    assert seen_temps == [0.5]  # and the floored temperature reached the backend


# ── full-replay session policy (hybrid/recurrent models) ─────────────


class _ReplayModel(_FakeModel):
    pass


class _ReplayConfig(_FakeConfig):
    model = _ReplayModel()


class _SpyBackend(FakeBackend):
    """Records every generate call's prompt_tokens."""

    def __init__(self, gen_factory):
        super().__init__(gen_factory)
        self.prompts_seen: list[list[int]] = []

    def generate_stream_async(self, **kwargs):
        self.prompts_seen.append(list(kwargs.get("prompt_tokens") or []))
        return self._gen_factory()


class _ReplayInstance(FakeInstance):
    def __init__(self):
        self._last_completion_tokens = [9]  # generated ids each turn


def _with_replay_config(backend, fn):
    # Phase 2a: the manager reads its backend's config, so the replay
    # policy is injected there — no global swapping.
    backend.config = _ReplayConfig()
    return fn()


def test_full_replay_reprefills_history_and_skips_state_surgery():
    """Turn N's prompt_tokens = full history + new turn, from the persona's
    static restored once per turn. The one rollback a recurrent model
    supports."""

    async def good_gen(**kwargs):
        yield "ok"

    backend = _SpyBackend(good_gen)
    mgr = SessionManager(backend)
    inst = _ReplayInstance()
    sess = SessionState(instance=inst)
    mgr._sessions["s1"] = sess

    def drive():
        async def turns():
            out = []
            for prompt in ("first", "second"):
                out.append(
                    [
                        c
                        async for c in mgr.session_turn(
                            "s1", prompt, max_tokens=8, temperature=0.7
                        )
                    ]
                )
            return out

        return asyncio.run(turns())

    _with_replay_config(backend, drive)

    # tokenize_segments is stubbed to [1,2,3] per turn.
    assert backend.prompts_seen[0] == [1, 2, 3]
    # Turn 2 re-prefills turn 1's tokens + its generated ids, then turn 2.
    assert backend.prompts_seen[1] == [1, 2, 3, 9, 1, 2, 3]
    assert backend.restores == [inst, inst], "the static restored once per turn"
    assert sess.turn_count == 2
    assert sess.token_history == [1, 2, 3, 9, 1, 2, 3, 9]


def test_full_replay_degenerate_turn_drops_from_history():
    calls = {"n": 0}

    def gen_factory(**kwargs):
        async def degen():
            yield "partial"
            raise DegenerateGenerationError("cycle period 3 x 12", tokens_generated=36)

        async def good(**kw):
            yield "ok"

        calls["n"] += 1
        return degen() if calls["n"] == 1 else good()

    backend = _SpyBackend(gen_factory)
    mgr = SessionManager(backend)
    inst = _ReplayInstance()
    sess = SessionState(instance=inst)
    mgr._sessions["s1"] = sess

    def drive():
        async def run():
            with pytest.raises(DegenerateGenerationError):
                async for _ in mgr.session_turn(
                    "s1", "bad", max_tokens=8, temperature=0.7
                ):
                    pass
            return [
                c
                async for c in mgr.session_turn(
                    "s1", "good", max_tokens=8, temperature=0.7
                )
            ]

        return asyncio.run(run())

    _with_replay_config(backend, drive)

    assert sess.turn_count == 1, "degenerate turn must not advance"
    # The degenerate turn's tokens never entered history: the good turn's
    # prompt is pristine (no [1,2,3] residue from the failed attempt).
    assert backend.prompts_seen[1] == [1, 2, 3]


def test_global_temperature_floor_clamps_any_request():
    from core.session_manager import _global_temperature_floor

    class Cfg:
        temperature_floor = 0.4

    assert _global_temperature_floor(0.08, Cfg()) == 0.4
    assert _global_temperature_floor(0.24, Cfg()) == 0.4
    assert _global_temperature_floor(0.7, Cfg()) == 0.7

    class Off:
        temperature_floor = None

    assert _global_temperature_floor(0.08, Off()) == 0.08


# ══════════════════════════════════════════════════════════════════════
# Append fast path (2026-08-18) — full-replay sessions CONTINUE forward
# ══════════════════════════════════════════════════════════════════════
#
# The replay stream is append-only (turn N+1 == turn N + new tokens), so a
# session whose live KV still matches token_history can feed ONLY the new
# turn instead of restoring the static snapshot and re-feeding everything.
# Measured on a memory_can_shift=False model (qwen3.8, 2026-08-18):
# 17.4x fewer tokens fed at depth 24, needle recalled identically on both
# paths. `memory_can_shift` gates REMOVAL/SHIFTING, which continuing does not
# need. The one divergence source is a degenerate turn: its span stays in the
# KV while token_history never took it, so the session is marked dirty and the
# NEXT turn restores + replays once before resuming the fast path.


def _ok_gen_factory(text="fine"):
    async def gen():
        yield text

    return gen


def _drive(mgr, prompt="hi"):
    async def run():
        return [
            c
            async for c in mgr.session_turn(
                "s1", prompt, max_tokens=16, temperature=0.7
            )
        ]

    return asyncio.run(run())


def test_first_turn_restores_static_then_later_turns_append():
    backend = FakeBackend(_ok_gen_factory())
    mgr = SessionManager(backend)
    inst, sess = _make_session(mgr)

    _drive(mgr)
    assert backend.restores == [inst], "turn 0 must establish the static prefix"
    assert sess.token_history, "history must record turn 0"

    # Turn 1: KV is live and clean — no restore, and the fed stream is the new
    # turn only (not history + turn).
    inst.n_tokens = 128
    _drive(mgr)
    assert backend.restores == [inst], "clean continuation must NOT restore"


def test_a_degenerate_turn_dirties_the_kv_and_forces_one_replay():
    """The degenerate span is resident in the KV but absent from history, so
    continuing forward would decode against poisoned state."""

    async def degen():
        yield "collapse"
        raise DegenerateGenerationError("long-cycle", tokens_generated=48)

    backend = FakeBackend(_ok_gen_factory())
    mgr = SessionManager(backend)
    inst, sess = _make_session(mgr)
    _drive(mgr)  # turn 0 — clean
    inst.n_tokens = 128

    mgr._backend._gen_factory = degen
    with pytest.raises(DegenerateGenerationError):
        _drive(mgr)
    assert sess.kv_dirty is True, "degenerate turn must dirty the KV"

    # Next turn restores the static snapshot and replays the clean history,
    # then clears the flag so the fast path resumes.
    mgr._backend._gen_factory = _ok_gen_factory()
    _drive(mgr)
    assert backend.restores == [inst, inst], "dirty session must restore"
    assert sess.kv_dirty is False, "flag must clear after the replay turn"


def test_a_fatal_decode_on_a_parked_context_ends_the_session_after_the_turn():
    """The engine parked instead of rebuilding (the seat flagged, no cells-lost
    mark): nothing can replay the session, so it is ended, or its seat would
    stay pinned to a dead session. Deferred, never inline: inside the failing
    turn its generation guard is still counted, and an inline end stalled the
    heal's drain for 180 s (observed live)."""

    async def fatal():
        raise RuntimeError("shared context failed: llama_decode -3")
        yield  # pragma: no cover — an async generator

    mgr = SessionManager(FakeBackend(fatal))
    inst, _sess = _make_session(mgr)
    inst._needs_context_refresh = True
    ended: list = []

    async def _end(sid):
        ended.append(sid)

    mgr.end_session = _end

    async def run():
        with pytest.raises(RuntimeError, match="shared context failed"):
            async for _ in mgr.session_turn("s1", "hi", max_tokens=8, temperature=0.7):
                pass
        assert ended == [], "not while the failing turn unwinds"
        for _ in range(100):
            await asyncio.sleep(0.02)
            if ended:
                break
        return ended

    assert asyncio.run(run()) == ["s1"]
