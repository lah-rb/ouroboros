"""Sessions of a model whose chat template drops an earlier turn's reasoning
end every turn with the template's form of it (core/session_manager.py, THE
TEMPLATE'S HISTORY; design ~/tmp/test_audit/apply/s-rollback_design.md §4.1,
§4.4-4.5 and §5, its tests E2 and E4). The last section pins a config that
keeps its unreasoned turns as decoded (model.unreasoned_turns: as_decoded,
2026-12-15): there a turn with no reasoning stays as decoded.

The engine is the real one over CellCtx (test_turn_checkpoint.py): a unified
cache by cells whose recurrent form refuses a tail cut, as a hybrid model's
does, and whose positions the engine's own checks read. The backend's
session surface, the renderer, the FSM and the session manager are the real
ones. TextTok reads a framing segment's angle-bracket tokens as single
special ids and every other character as an id of its own, as llama.cpp's
special parsing does; the model's scripted text is sampled token by token
through the engine's stream.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
from typing import NamedTuple

import pytest

import core.session_manager as sm
from conftest import (
    CELL_HEAD as HEAD,
    EOG,
    CellCtx,
    FakeBridge,
    FakeSampler,
    RowBatch,
    make_config,
    make_engine,
    seat_backend,
)
from core.config import get_config, set_config
from core.inference import Extraction
from core.session_manager import SessionManager, answer_boundary, answer_replay
from formats.registry import get_renderer
from inference.batched_engine import StreamRequest
from inference.repetition import DegenerateGenerationError
from inference.tokenizer import tokenize_segments

_SPECIAL = re.compile(r"<[^<>\n]{1,48}>")


class TextTok:
    """A tokenizer double: plain text is one id per character; with special
    parsing, every angle-bracket token is one id of its own (from 1,000,000
    up). ``detokenize`` reverses both."""

    def __init__(self) -> None:
        self.ids: dict = {}
        self.names: dict = {}

    def _special(self, text: str) -> int:
        if text not in self.ids:
            self.ids[text] = 1_000_000 + len(self.ids)
            self.names[self.ids[text]] = text
        return self.ids[text]

    def tokenize(self, b, add_special=False, parse_special=False):
        text = b.decode("utf-8")
        if not parse_special:
            return [ord(c) for c in text]
        out: list = []
        at = 0
        for m in _SPECIAL.finditer(text):
            out += [ord(c) for c in text[at : m.start()]]
            out.append(self._special(m.group()))
            at = m.end()
        return out + [ord(c) for c in text[at:]]

    def detokenize(self, tokens, special=False, remove_special=False) -> bytes:
        return "".join(self.names.get(t) or chr(t) for t in tokens).encode()

    def says(self, text: str) -> list:
        """The model's tokens for ``text``: its markers are special tokens."""
        return self.tokenize(text.encode(), parse_special=True)

    def text(self, tokens) -> str:
        return self.detokenize(tokens).decode()


def _inline(fn):
    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result(fn())
    return fut


class Kept(NamedTuple):
    """A turn the session keeps as decoded (a config that keeps its
    unreasoned turns, and the FSM found no reasoning in it): its prompt, the
    effort its generation prompt was rendered at, and what the model wrote."""

    prompt: str
    effort: int
    text: str


class Rig:
    """One session seat on a real engine (``resident`` False: the restricted
    profile, a recurrent cache and the seat's spare; True: the full profile,
    where the seat stays live between turns), the real backend's session
    surface, and a generation that runs the engine's stream to its end."""

    def __init__(
        self, family, *, resident, thinking_available=True, unreasoned_turns="template"
    ):
        self.tok = TextTok()
        self.ctx = CellCtx(recurrent=not resident)
        self.eng, slots = make_engine(self.ctx, restricted=not resident, seats=1)
        self.eng.control = _inline
        self.eng._llama._model = self.tok
        self.seat = slots[0]
        b = seat_backend()
        b.config.model.family = family
        b.config.model.thinking_available = thinking_available
        b.config.model.unreasoned_turns = unreasoned_turns
        b._engine = self.eng
        b._resident_active = resident
        self.released: list = []

        async def acquire(persona=None):
            return self.seat

        async def release(inst):
            self.released.append(inst)

        b.acquire_instance = acquire
        b.release_instance = release
        b.generate_stream_async = self.generate
        self.backend = b
        self.mgr = SessionManager(b)
        self.renderer = get_renderer(family).for_config(b.config.model)
        self.scripts: list = []  # what the model writes, one text per stream
        self.submitted: list = []  # (seat position, prompt, checkpoint_at)
        self.after_stream = None  # run once, when the next stream has ended
        self.degenerate = False  # the next stream ends degenerate

    async def generate(
        self, *, instance, prompt_tokens, max_tokens, temperature, options
    ):
        sampler = FakeSampler(self.tok.says(self.scripts.pop(0)) + [EOG])
        self.eng._sampler_factory = lambda req: sampler
        self.submitted.append(
            (int(instance.n_tokens), list(prompt_tokens), options.checkpoint_at)
        )
        req = StreamRequest(
            prompt_tokens=list(prompt_tokens),
            max_tokens=max_tokens,
            sampling_kwargs={"temp": 0.0},
            out=FakeBridge(),
            slot=instance,
            stop_texts=list(options.stop_texts or ()),
            session_mode=True,
            request_id="turn",
            checkpoint_at=options.checkpoint_at,
        )
        self.eng._admit(req)
        while self.eng._has_active_streams():
            self.eng._step()
        if req.out.error is not None:
            raise req.out.error
        if self.after_stream is not None:
            hook, self.after_stream = self.after_stream, None
            hook()
        if self.degenerate:
            self.degenerate = False
            raise DegenerateGenerationError("test: a degenerate turn")
        for chunk in req.out.chunks:
            yield chunk

    # -- driving -------------------------------------------------------
    def start(self) -> str:
        async def run():
            sid = (await self.mgr.start_session()).session_id
            for task in self.mgr._expiry_tasks.values():
                task.cancel()
            return sid

        return asyncio.run(run())

    def turn(self, sid, prompt, text, effort=100, max_tokens=64):
        self.scripts.append(text)

        async def run():
            return [
                c
                async for c in self.mgr.session_turn(
                    sid, prompt, max_tokens, 0.7, effort=effort
                )
            ]

        return "".join(asyncio.run(run()))

    def complete(self, sid, prompt, *texts, effort=100):
        self.scripts.extend(texts)
        return asyncio.run(
            self.mgr.session_turn_complete(sid, prompt, 64, 0.7, effort=effort)
        )

    def abandon(self, sid, prompt, text, effort=100):
        """A turn whose consumer walks away after its first chunk."""
        self.scripts.append(text)

        async def run():
            agen = self.mgr.session_turn(sid, prompt, 64, 0.7, effort=effort)
            await agen.__anext__()
            await agen.aclose()

        asyncio.run(run())

    def rebuild(self):
        """A context rebuild: every cell goes, the heads are pinned again."""
        head = self.eng._persona_heads["default"]
        self.ctx.cells.clear()
        self.ctx.seed(head.seq, len(HEAD))
        self.eng.repin(dict(self.eng._persona_heads), dict(self.eng._reasoning_heads))
        self.eng._batch = RowBatch()  # the rebuilt context's batch, as CellCtx reads it

    # -- what the template writes ---------------------------------------
    def history_form(self, turns) -> list:
        """The conversation's history form, ``turns`` (prompt, content): every
        turn's transition, user message and earlier-answer form
        (prior_answer_segments), tokenized segment by segment. A turn given
        as ``Kept`` holds its generation prompt and the model's tokens
        instead."""
        out: list = []
        for i, turn in enumerate(turns):
            segs = self.renderer.render_turn_transition_segments() if i else []
            segs += self.renderer.render_user_segments(turn[0])
            if isinstance(turn, Kept):
                segs += self.renderer.render_generation_prompt_segments(turn.effort)
                out += tokenize_segments(self.tok, segs) + self.tok.says(turn.text)
            else:
                segs += self.renderer.prior_answer_segments(turn[1])
                out += tokenize_segments(self.tok, segs)
        return out

    def turn_tokens(self, prompt, effort, *, first) -> list:
        segs = [] if first else self.renderer.render_turn_transition_segments()
        segs += self.renderer.render_user_segments(prompt)
        segs += self.renderer.render_generation_prompt_segments(effort)
        return tokenize_segments(self.tok, segs)

    def boundary(self, prompt, effort, *, first) -> int:
        """b_turn: the turn's tokens up to its generation prompt, and the
        family's boundary inside it."""
        gp = tokenize_segments(
            self.tok, self.renderer.render_generation_prompt_segments(effort)
        )
        return (
            len(self.turn_tokens(prompt, effort, first=first))
            - len(gp)
            + answer_boundary(self.renderer, self.tok)
        )

    def replay(self, content) -> list:
        return answer_replay(
            self.renderer, self.tok, content, answer_boundary(self.renderer, self.tok)
        )

    def seat_tokens(self) -> list:
        return list(self.seat.input_ids[self.seat.static_len : self.seat.n_tokens])

    def held(self, sid) -> list:
        """What the session holds past its head: the seat's tokens, then the
        replay a resident session has pending."""
        sess = self.mgr._sessions[sid]
        if not self.backend._resident_active:
            return list(sess.token_history)
        assert sess.replay_at in (None, self.seat.n_tokens)
        pending = sess.token_history if sess.kv_dirty else []
        return self.seat_tokens() + list(pending)

    def restores(self) -> int:
        """The spare's sequence copied back onto the seat, so far."""
        seat = self.seat
        return self.ctx.ops.count(("cp", seat.spare_seq, seat.seq, -1, -1))


@pytest.fixture
def rig(monkeypatch):
    """Rig(family, resident=...), with the family's config installed as the
    process config (the FSM reads the active family) and the rig's TextTok as
    the session's tokenizer."""
    prev = getattr(get_config, "_config", None)

    def build(
        family, *, resident, thinking_available=True, unreasoned_turns="template"
    ):
        set_config(
            make_config(
                model_extra={
                    "family": family,
                    "thinking_available": thinking_available,
                    "unreasoned_turns": unreasoned_turns,
                    **({} if thinking_available else {"thinking": "off"}),
                }
            )
        )
        made = Rig(
            family,
            resident=resident,
            thinking_available=thinking_available,
            unreasoned_turns=unreasoned_turns,
        )
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: made.tok)
        return made

    yield build
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


PROFILES = pytest.mark.parametrize(
    "resident", [False, True], ids=["replay", "resident"]
)

#: (prompt, what the model writes at effort 100 / 0 / 100, the content) per
#: family, in the family's own output syntax.
CONVERSATIONS = {
    "qwen": [
        ("What is 2+2?", "Let me add.</think>\n\nIt is 4.", "It is 4."),
        ("And 3+3?", "Six.", "Six."),
        ("And 5+5?", "Again.</think>\n\nTen.", "Ten."),
    ],
    "gemma": [
        (
            "What is 2+2?",
            "<|channel>thought\nLet me add.<channel|>It is 4.",
            "It is 4.",
        ),
        ("And 3+3?", "Six.", "Six."),
        ("And 5+5?", "<|channel>thought\nAgain.<channel|>Ten.", "Ten."),
    ],
    "harmony": [
        (
            "What is 2+2?",
            "<|channel|>analysis<|message|>Let me add.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>It is 4.",
            "It is 4.",
        ),
        (
            "And 3+3?",
            "<|channel|>analysis<|message|>Quick.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Six.",
            "Six.",
        ),
        (
            "And 5+5?",
            "<|channel|>analysis<|message|>Again.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Ten.",
            "Ten.",
        ),
    ],
    "hunyuan3": [
        ("What is 2+2?", "Let me add.</think:opensource>It is 4.", "It is 4."),
        ("And 3+3?", "Six.", "Six."),
        ("And 5+5?", "Again.</think:opensource>Ten.", "Ten."),
    ],
}
EFFORTS = (100, 0, 100)


# ── E2: the session holds the template's conversation ─────────────────


@PROFILES
@pytest.mark.parametrize("family", sorted(CONVERSATIONS))
def test_a_session_holds_its_templates_conversation(rig, family, resident):
    """Three turns at efforts 100, 0, 100 (a thinking-off turn between two
    that think): after every turn the session holds exactly the
    tokenization of the conversation's history form, each earlier answer
    without its reasoning. The seat never holds more of it than that."""
    r = rig(family, resident=resident)
    sid = r.start()
    done: list = []
    for (prompt, text, content), effort in zip(CONVERSATIONS[family], EFFORTS):
        r.turn(sid, prompt, text, effort=effort)
        done.append((prompt, content))
        assert r.held(sid) == r.history_form(done), (family, len(done))
        form = r.history_form(done)
        assert r.seat_tokens() == form[: len(r.seat_tokens())]


@PROFILES
def test_the_next_turn_prefills_the_replay_ahead_of_its_own_tokens(rig, resident):
    """The seat goes back to the turn's boundary (restricted: exactly there;
    full: past it by what the kept tail shares with R), and the next turn
    submits the rest of R, then its own turn, with its checkpoint at its own
    boundary."""
    r = rig("qwen", resident=resident)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1, effort=100)
    b1 = r.boundary(p1, 100, first=True)
    assert r.seat.n_tokens == len(HEAD) + b1  # qwen's R shares nothing
    r.turn(sid, p2, t2, effort=0)
    pos, prompt, at = r.submitted[1]
    t2_tokens = r.turn_tokens(p2, 0, first=False)
    assert (pos, prompt) == (len(HEAD) + b1, r.replay(c1) + t2_tokens)
    assert at == len(r.replay(c1)) + r.boundary(p2, 0, first=False)


@PROFILES
def test_a_full_profile_seat_keeps_what_its_tail_shares_with_the_replay(rig, resident):
    """hunyuan3 thinking off, the answer after a newline the template does not
    keep: the kept tail starts with the closer the replay starts with too
    (the generation prompt wrote it). The full profile's cut keeps that
    closer and only the content is prefilled again; the restricted profile
    can only go back to the boundary, and prefills the whole replay."""
    r = rig("hunyuan3", resident=resident)
    sid = r.start()
    r.turn(sid, "Hi?", "\nHello.", effort=0)
    b = r.boundary("Hi?", 0, first=True)
    close = r.tok.says("</think:opensource>")
    kept = close if resident else []
    assert r.seat_tokens() == r.turn_tokens("Hi?", 0, first=True)[:b] + kept
    assert r.held(sid) == r.history_form([("Hi?", "Hello.")])
    r.turn(sid, "Bye?", "Bye.", effort=0)
    assert r.submitted[-1][1] == (
        r.replay("Hello.")[len(kept) :] + r.turn_tokens("Bye?", 0, first=False)
    )


@PROFILES
def test_a_tail_the_replay_starts_with_is_not_cut(rig, resident):
    """hunyuan3 thinking off, the model answering at once: the turn as decoded
    already is the template's form. Nothing is cut or restored, the
    checkpoint goes, and the next turn submits only its own tokens."""
    r = rig("hunyuan3", resident=resident)
    sid = r.start()
    r.turn(sid, "Hi?", "Hello.", effort=0)
    assert r.held(sid) == r.history_form([("Hi?", "Hello.")])
    assert r.seat_tokens() == r.history_form([("Hi?", "Hello.")])
    assert r.seat.checkpoint is None and r.restores() == 0
    sess = r.mgr._sessions[sid]
    assert sess.kv_dirty is False and sess.replay_at is None  # nothing pending
    if not resident:
        assert r.ctx.positions(r.seat.spare_seq) == []
    assert r.eng.h_checkpoint_drops == 1
    r.turn(sid, "Bye?", "Bye.", effort=0)
    assert r.submitted[1][1] == r.turn_tokens("Bye?", 0, first=False)


@PROFILES
def test_a_thinking_off_turn_is_put_back_too(rig, resident):
    """qwen at effort 0: the generation prompt's closed think block is not
    what the template writes for an earlier answer, so the turn goes back
    like any other (the owner's ruling: every turn of a drop family)."""
    r = rig("qwen", resident=resident)
    sid = r.start()
    r.turn(sid, "Hi?", "Hello.", effort=0)
    form = r.history_form([("Hi?", "Hello.")])
    assert r.held(sid) == form
    assert r.tok.says("<think>\n\n</think>\n\n")[0] not in r.held(sid)
    b = r.boundary("Hi?", 0, first=True)
    assert r.seat.n_tokens == len(HEAD) + b
    assert r.restores() == (0 if resident else 1)


@PROFILES
def test_a_turn_cut_mid_thought_keeps_its_prompt_with_the_empty_answer(rig, resident):
    """The budget ends the turn inside its reasoning: the FSM's content is
    empty, and the session holds the turn's prompt with the family's empty
    answer form; the unfinished thought leaves the context."""
    r = rig("qwen", resident=resident)
    sid = r.start()
    r.turn(sid, "Think hard.", "Step one, step two, step three", max_tokens=10)
    assert r.held(sid) == r.history_form([("Think hard.", "")])


@PROFILES
def test_a_turn_that_starts_inside_its_answer_keeps_the_answer(rig, resident):
    """inkling thinking off: the generation prompt ends with the answer's
    header, so the stream starts inside the answer. The content (and so the
    caller's answer and the turn's replay) is read with THIS turn's header,
    not the default effort's: on a config whose default thinks, the answer
    came back empty (and the history would have held an empty answer)."""
    r = rig("inkling", resident=resident)
    # inkling-2-mini's resting point, on the backend and the process config
    r.backend.config.model.default_effort = 75
    set_config(make_config(model_extra={"family": "inkling", "default_effort": 75}))
    sid = r.start()
    out = r.turn(sid, "What is 2+2?", "It is 4.<|end_message|>", effort=0)
    assert out == "It is 4.<|end_message|>"
    assert r.mgr._sessions[sid].last_extraction == Extraction("It is 4.", "")
    assert r.held(sid) == r.history_form([("What is 2+2?", "It is 4.")])


# ── the turns that never commit ──────────────────────────────────────


def test_an_abandoned_turn_is_put_back_at_the_next_turns_start(rig):
    """The consumer walks away: nothing commits, the checkpoint stays armed,
    and the next turn restores it inside its guard before the prefix check.
    The same prompt sent again then appends from the boundary."""
    r = rig("qwen", resident=False)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.abandon(sid, p2, "Wandering", effort=0)
    sess = r.mgr._sessions[sid]
    assert sess.token_history == r.history_form([(p1, c1)]) and sess.kv_dirty
    assert r.seat.checkpoint is not None
    before = r.restores()
    r.turn(sid, p2, t2, effort=0)
    assert r.restores() == before + 2  # the stale checkpoint, then this turn's
    b2 = r.boundary(p2, 0, first=False)
    pos, prompt, at = r.submitted[-1]
    history = r.history_form([(p1, c1)])
    assert pos == len(HEAD) + len(history) + b2
    assert (prompt, at) == (r.turn_tokens(p2, 0, first=False)[b2:], 0)
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


def test_after_an_abandoned_turn_another_prompt_replays_the_history(rig):
    r = rig("qwen", resident=False)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.abandon(sid, "Something else?", "Wandering", effort=0)
    r.turn(sid, p2, t2, effort=0)
    pos, prompt, _ = r.submitted[-1]
    history = r.history_form([(p1, c1)])
    assert (pos, prompt) == (len(HEAD), history + r.turn_tokens(p2, 0, first=False))
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


def test_a_stale_checkpoint_that_does_not_restore_sends_the_turn_to_replay(rig):
    r = rig("qwen", resident=False)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.abandon(sid, p2, "Wandering", effort=0)
    ck = r.seat.checkpoint
    r.ctx.lose(r.seat.spare_seq, ck.pos - 1)  # the spare lost its last cell
    r.turn(sid, p2, t2, effort=0)
    assert r.eng.h_checkpoint_restore_failures == 1
    pos, prompt, _ = r.submitted[-1]
    history = r.history_form([(p1, c1)])
    assert (pos, prompt) == (len(HEAD), history + r.turn_tokens(p2, 0, first=False))
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


def test_a_seat_that_holds_the_turn_past_its_boundary_replays(rig):
    """No checkpoint can be taken behind what the seat holds: the prefix
    check sends such a seat back to its head."""
    r = rig("qwen", resident=False)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    history = r.history_form([(p1, c1)])
    b2 = r.boundary(p2, 0, first=False)
    held = r.seat_tokens()
    extra = (history + r.turn_tokens(p2, 0, first=False))[len(held) :][
        : len(history) - len(held) + b2 + 1
    ]
    r.eng.eval_tokens_on_slot(r.seat, extra)  # one token past the boundary
    r.turn(sid, p2, t2, effort=0)
    pos, prompt, at = r.submitted[-1]
    assert pos == len(HEAD) and at == len(history) + b2
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


@PROFILES
def test_a_degenerate_turn_is_retried_on_the_same_turn(rig, resident):
    """session_turn_complete's retry: on the restricted profile the retry
    restores the checkpoint and appends the same prompt from its boundary;
    on the full profile the degenerate span is purged as before. Either way
    the session ends with the template's form."""
    r = rig("qwen", resident=resident)
    r.backend.config.generation.degen_retry_enabled = True
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.degenerate = True
    text, _, _ = r.complete(sid, p2, "loop loop loop", t2, effort=0)
    assert text == c2
    b2 = r.boundary(p2, 0, first=False)
    first, retry = r.submitted[-2:]
    if resident:
        # the purge keeps the replayed R (the last turn's), and the retry
        # sends this turn alone
        r1 = r.replay(c1)
        assert first[1] == r1 + r.turn_tokens(p2, 0, first=False)
        assert retry == (first[0] + len(r1), first[1][len(r1) :], b2)
    else:
        assert retry[0] == len(HEAD) + len(r.history_form([(p1, c1)])) + b2
        assert retry[1:] == (r.turn_tokens(p2, 0, first=False)[b2:], 0)
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


@PROFILES
def test_a_degenerate_turn_leaves_the_turns_before_it(rig, resident):
    """The degenerate turn never enters the session; the replay of the turn
    before it, which this turn prefilled, stays (full profile: on the seat,
    nothing left pending; restricted: in the history, the checkpoint armed
    for the retry)."""
    r = rig("qwen", resident=resident)
    sid = r.start()
    (p1, t1, c1), (p2, _, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.degenerate = True
    with pytest.raises(DegenerateGenerationError):
        r.turn(sid, p2, "loop loop loop", effort=0)
    assert r.held(sid) == r.history_form([(p1, c1)])
    if resident:
        assert r.seat_tokens() == r.held(sid)
    else:
        assert r.seat.checkpoint is not None


# ── rewinds ──────────────────────────────────────────────────────────


def test_rewinding_a_put_back_replay_turn_and_sending_it_again(rig):
    """Replay: the rewound turn's T[:b] + R come off the history, the seat
    still holds the history and that turn up to its boundary, so the same
    prompt appends from there; the turn before keeps its R."""
    r = rig("qwen", resident=False)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    sess = r.mgr._sessions[sid]
    out = asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert out["ok"] and sess.token_history == r.history_form([(p1, c1)])
    r.turn(sid, p2, "Six!", effort=0)
    b2 = r.boundary(p2, 0, first=False)
    pos, prompt, _ = r.submitted[-1]
    assert pos == len(HEAD) + len(r.history_form([(p1, c1)])) + b2
    assert prompt == r.turn_tokens(p2, 0, first=False)[b2:]
    assert r.held(sid) == r.history_form([(p1, c1), (p2, "Six!")])


INKLING_REASONED = (
    "<|content_thinking|>Let me add.<|end_message|>"
    "<|message_model|><|content_text|>It is 4.<|end_message|>"
)


def test_a_turn_whose_boundary_is_its_whole_prompt_is_sent_again_by_replay(rig):
    """inkling at a thinking effort: the answer boundary is the END of the
    generation prompt (the one token the history header and every generation
    prompt share), so a seat put back to that turn's boundary already holds
    the whole turn. Sent again after a rewind, the turn had nothing left to
    append and the engine refused the stream ("empty dynamic prompt"; found
    2026-12-15 on 5f5d2b85, on the rewind, the abandoned turn and the
    degenerate retry alike). It restores the head and replays: exact, at the
    replay's cost."""
    r = rig("inkling", resident=False)
    r.backend.config.model.default_effort = 75
    set_config(make_config(model_extra={"family": "inkling", "default_effort": 75}))
    sid = r.start()
    r.turn(sid, "What is 1+1?", INKLING_REASONED.replace("4", "2"), effort=75)
    r.turn(sid, "What is 2+2?", INKLING_REASONED, effort=75)
    sess = r.mgr._sessions[sid]
    out = asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert out["ok"]
    assert r.boundary("What is 2+2?", 75, first=False) == len(
        r.turn_tokens("What is 2+2?", 75, first=False)
    ), "the case under test: the boundary is the whole prompt"
    r.turn(sid, "What is 2+2?", INKLING_REASONED, effort=75)
    pos, prompt, _ = r.submitted[-1]
    assert prompt, "the turn sent again must have tokens to decode"
    assert r.held(sid) == r.history_form(
        [("What is 1+1?", "It is 2."), ("What is 2+2?", "It is 4.")]
    )


def test_rewinding_the_turn_a_resident_seat_has_pending_takes_its_replay(rig):
    """Full profile, the first turn rewound right after its commit: its
    pending R goes with it, and the next turn starts on the head."""
    r = rig("qwen", resident=True)
    sid = r.start()
    p1, t1, c1 = CONVERSATIONS["qwen"][0]
    r.turn(sid, p1, t1)
    sess = r.mgr._sessions[sid]
    assert sess.replay_at is not None and sess.token_history
    out = asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert out["ok"] and sess.token_history == [] and sess.replay_at is None
    assert r.seat.n_tokens == len(HEAD)
    r.turn(sid, "Hi?", "Hm.</think>\n\nHello.")
    assert r.submitted[-1][:2] == (len(HEAD), r.turn_tokens("Hi?", 100, first=True))
    assert r.held(sid) == r.history_form([("Hi?", "Hello.")])


def test_rewinding_the_next_resident_turn_keeps_the_replay_it_prefilled(rig):
    r = rig("qwen", resident=True)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    sess = r.mgr._sessions[sid]
    asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert r.seat_tokens() == r.history_form([(p1, c1)])
    assert sess.token_history == [] and sess.replay_at is None
    r.turn(sid, p3, t3)
    assert r.submitted[-1][1] == r.turn_tokens(p3, 100, first=False)
    assert r.held(sid) == r.history_form([(p1, c1), (p3, c3)])


# ── context rebuilds ─────────────────────────────────────────────────


@PROFILES
def test_a_rebuild_between_the_copy_and_the_restore(rig, resident):
    """A latch heal after the stream and before the put-back: the checkpoint
    went with the cells, the put-back fails (logged and counted), the
    session still takes the template's form, and the next turn rebuilds it
    on the head: a replay session replays its history, a resident one
    merges what the seat held with its pending replay."""
    r = rig("qwen", resident=resident)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.after_stream = r.rebuild
    r.turn(sid, p1, t1)
    assert r.mgr.h_history_rollback_failures == 1
    assert r.mgr._sessions[sid].kv_dirty is True
    r.turn(sid, p2, t2, effort=0)
    pos, prompt, _ = r.submitted[-1]
    history = r.history_form([(p1, c1)])
    assert (pos, prompt) == (len(HEAD), history + r.turn_tokens(p2, 0, first=False))
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


def test_a_failed_cut_with_nothing_left_to_replay_still_cuts(rig):
    """Full profile: R is all inside the kept tail (the model wrote a newline
    after its answer), so nothing is pending, but the seat must still lose
    that newline. A rebuild under the cut leaves the cut to the next turn:
    the merge takes what the seat held up to the cut, not the turn as
    decoded."""
    r = rig("hunyuan3", resident=True)
    sid = r.start()
    r.after_stream = r.rebuild
    r.turn(sid, "Hi?", "Hello.\n", effort=0)
    sess = r.mgr._sessions[sid]
    assert sess.token_history == [] and sess.replay_at is not None
    r.turn(sid, "Bye?", "Bye.", effort=0)
    assert r.submitted[-1][:2] == (
        len(HEAD),
        r.history_form([("Hi?", "Hello.")]) + r.turn_tokens("Bye?", 0, first=False),
    )
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), ("Bye?", "Bye.")])


def test_a_rebuild_between_turns_merges_the_seat_with_the_pending_replay(rig):
    """Full profile: the seat lost its cells while the last turn's R was
    pending. The next turn replays what the seat held up to replay_at, then
    the pending R, then its own turn."""
    r = rig("qwen", resident=True)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    r.rebuild()
    r.turn(sid, p3, t3)
    pos, prompt, _ = r.submitted[-1]
    history = r.history_form([(p1, c1), (p2, c2)])
    assert (pos, prompt) == (len(HEAD), history + r.turn_tokens(p3, 100, first=False))
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2), (p3, c3)])


def test_a_rewind_after_a_rebuild_takes_the_turn_off_the_merge(rig):
    r = rig("qwen", resident=True)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    r.rebuild()
    sess = r.mgr._sessions[sid]
    assert asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))["ok"]
    r.turn(sid, p3, t3)
    history = r.history_form([(p1, c1)])
    assert r.submitted[-1][:2] == (
        len(HEAD),
        history + r.turn_tokens(p3, 100, first=False),
    )
    assert r.held(sid) == r.history_form([(p1, c1), (p3, c3)])


# ── snapshots and windows (full profile) ─────────────────────────────


def test_a_snapshot_flushes_the_pending_replay_before_it_pins(rig):
    r = rig("qwen", resident=True)
    sid = r.start()
    (p1, t1, c1), (p2, t2, c2) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    pinned: list = []

    def snapshot_working_seq(seat, key):
        pinned.append(list(seat.input_ids[seat.static_len : seat.n_tokens]))
        r.backend._snap_registry[key] = {"turn_count": 0}
        return {"tokens": seat.n_tokens, "resident": True}

    r.backend.snapshot_working_seq = snapshot_working_seq
    asyncio.run(r.mgr.session_snapshot(sid, "doc:a"))
    assert pinned == [r.history_form([(p1, c1)])]
    sess = r.mgr._sessions[sid]
    assert (sess.token_history, sess.replay_at, sess.kv_dirty) == ([], None, False)
    r.turn(sid, p2, t2, effort=0)
    assert r.submitted[-1][1] == r.turn_tokens(p2, 0, first=False)
    assert r.held(sid) == r.history_form([(p1, c1), (p2, c2)])


def test_a_resident_seat_with_a_pending_replay_slides_its_window(rig):
    """A pending R follows a seat that holds the session, which can slide;
    only a record that starts at the head (nothing to slide) ends it."""
    r = rig("qwen", resident=True)
    r.eng._llama._n_ctx_pool = 4096  # the shared pool; the seat's window is small
    sid = r.start()
    (p1, t1, _), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    slid: list = []

    def window(inst, n_keep):
        slid.append(inst.n_tokens)
        inst.purge_to(len(HEAD))  # a slide, at its widest
        return int(inst.n_tokens)

    r.backend._window_resident_seq = window
    # the next turn fits, but not with the reserve kept free for generation
    r.seat._n_ctx = (
        r.seat.n_tokens
        + len(r.replay(CONVERSATIONS["qwen"][0][2]))
        + len(r.turn_tokens(p2, 0, first=False))
        + 16
    )
    r.turn(sid, p2, t2, effort=0)
    assert slid and sid in r.mgr._sessions


# ── models that keep their turns ─────────────────────────────────────


@PROFILES
@pytest.mark.parametrize(
    "family, thinking_available",
    [("qwen38", True), ("qwen", False)],
    ids=["a-keep-family", "a-model-that-cannot-think"],
)
def test_a_model_that_keeps_its_turns_is_not_put_back(
    rig, resident, family, thinking_available
):
    r = rig(family, resident=resident, thinking_available=thinking_available)
    sid = r.start()
    effort = 100 if thinking_available else 0
    text = "Let me add.</think>\n\nIt is 4." if thinking_available else "It is 4."
    r.turn(sid, "What is 2+2?", text, effort=effort)
    turn = r.turn_tokens("What is 2+2?", effort, first=True)
    assert r.submitted[0][2] is None, "no checkpoint is asked for"
    assert r.seat_tokens() == turn + r.tok.says(text)
    assert r.seat.checkpoint is None and r.eng.h_checkpoint_captures == 0
    sess = r.mgr._sessions[sid]
    assert sess.token_history == ([] if resident else turn + r.tok.says(text))
    assert (sess.history_tokens_dropped, sess.history_replay_tokens) == (0, 0)


# ── what the turn reports ────────────────────────────────────────────


@PROFILES
def test_the_turn_reports_what_left_the_history_and_what_it_replays(
    rig, monkeypatch, resident
):
    logged: list = []
    monkeypatch.setattr(sm, "log_interaction", lambda **kw: logged.append(kw))
    monkeypatch.setattr("core.interaction_logger.log_raw_generation", lambda **kw: None)
    r = rig("hunyuan3", resident=resident)
    sid = r.start()
    _, _, cache = r.complete(sid, "Hi?", "Let me see.</think:opensource>Hello.")
    # the reasoning left the history (the closer stays: the template keeps
    # its empty pair), and R is prefilled again, whole
    assert cache["history_tokens_dropped"] == len("Let me see.")
    assert cache["history_replay_tokens"] == len(r.replay("Hello."))
    # thinking off, the answer after a newline: the newline left; the full
    # profile keeps the closer its cut does not need to take
    _, _, cache = r.complete(sid, "Bye?", "\nBye.", effort=0)
    assert cache["history_tokens_dropped"] == len("\n")
    assert cache["history_replay_tokens"] == len(r.replay("Bye.")) - resident
    extra = logged[-1]["extra"]
    assert extra["history_tokens_dropped"] == cache["history_tokens_dropped"]
    assert extra["history_replay_tokens"] == cache["history_replay_tokens"]
    # the log is unchanged by the put-back: the raw text and the reasoning
    first = logged[0]["extra"]
    assert first["raw_text"] == "Let me see.</think:opensource>Hello."
    assert first["thinking"] == "Let me see."


def test_a_turn_kept_whole_reports_nothing_dropped(rig, monkeypatch):
    monkeypatch.setattr(sm, "log_interaction", lambda **kw: None)
    monkeypatch.setattr("core.interaction_logger.log_raw_generation", lambda **kw: None)
    r = rig("hunyuan3", resident=False)
    sid = r.start()
    _, _, cache = r.complete(sid, "Hi?", "Hello.", effort=0)
    assert (cache["history_tokens_dropped"], cache["history_replay_tokens"]) == (0, 0)


@pytest.mark.asyncio
async def test_session_completion_returns_the_two_history_fields(monkeypatch):
    import api.graphql_api as gql

    class _Manager:
        async def session_turn_complete(self, **kw):
            return "A", 3, {"history_tokens_dropped": 12, "history_replay_tokens": 5}

    monkeypatch.setattr(gql, "_get_session_manager", lambda: _Manager())
    monkeypatch.setattr(gql, "resolve_max_tokens", lambda m: 64)
    monkeypatch.setattr(gql, "requested_temperature", lambda t: 0.7)
    req = gql.SessionTurnRequest(session_id="s", prompt="p")
    out = await gql.Query().session_completion(request=req)
    assert (out.history_tokens_dropped, out.history_replay_tokens) == (12, 5)
    sdl = str(gql.schema)
    assert "historyTokensDropped: Int!" in sdl and "historyReplayTokens: Int!" in sdl


# ── where the put-back runs ──────────────────────────────────────────


@PROFILES
def test_every_put_back_runs_inside_the_turns_outer_guard(rig, resident):
    """The stale restore, the rollback, the checkpoint's drop and a snapshot's
    flush are GPU work on a held seat that is not a generation: each runs
    while the turn's (or the snapshot's) own generation guard is held, never
    as a stream's (design s-rollback §4.5: a polite refresh waits for that
    guard, so it cannot land between the copy and the restore)."""
    r = rig("qwen", resident=resident)
    b, seat, eng = r.backend, r.seat, r.eng
    seen: list = []

    def watched(name, fn):
        def run(*a, **k):
            seen.append((name, b._active_generations, b._stream_guards))
            return fn(*a, **k)

        return run

    seat.rollback_to = watched("rollback", seat.rollback_to)
    seat.purge_to = watched("purge", seat.purge_to)
    eng.drop_checkpoint_sync = watched("drop", eng.drop_checkpoint_sync)
    eng.eval_tokens_on_slot = watched("flush", eng.eval_tokens_on_slot)
    sid = r.start()
    (p1, t1, _), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    if resident:

        def snapshot_working_seq(seat, key):
            r.backend._snap_registry[key] = {"turn_count": 0}
            return {"tokens": seat.n_tokens, "resident": True}

        b.snapshot_working_seq = snapshot_working_seq
        asyncio.run(r.mgr.session_snapshot(sid, "doc:a"))
        expected = {"rollback", "purge", "flush"}
    else:
        r.abandon(sid, p2, "Wandering", effort=0)
        r.turn(sid, p2, t2, effort=0)
        r.turn(sid, "Hi?", "Hello.", effort=0)
        r2 = rig("hunyuan3", resident=False)  # a tail kept: the drop alone
        r2.eng.drop_checkpoint_sync = watched("drop", r2.eng.drop_checkpoint_sync)
        b = r2.backend
        r2.turn(r2.start(), "Hi?", "Hello.", effort=0)
        expected = {"rollback", "drop"}
    assert {name for name, _, _ in seen} == expected
    assert all((held, streams) == (1, 0) for _, held, streams in seen), seen


@pytest.mark.asyncio
async def test_a_streamed_turn_completes_after_the_seat_is_put_back(rig, monkeypatch):
    """sessionTurn: the client's completion event comes once session_turn
    has returned, so after the put-back (design §5, streaming)."""
    import api.graphql_api as gql

    r = rig("qwen", resident=False)

    async def start():
        sid = (await r.mgr.start_session()).session_id
        for task in r.mgr._expiry_tasks.values():
            task.cancel()
        return sid

    sid = await start()
    monkeypatch.setattr(gql, "_get_session_manager", lambda: r.mgr)
    monkeypatch.setattr(gql, "resolve_max_tokens", lambda m: 64)
    monkeypatch.setattr(gql, "requested_temperature", lambda t: 0.7)
    prompt, text, content = CONVERSATIONS["qwen"][0]
    r.scripts.append(text)
    req = gql.SessionTurnRequest(session_id=sid, prompt=prompt, effort=100)
    at_completion = None
    async for chunk in gql.Subscription().session_turn(request=req):
        if chunk.is_complete:
            at_completion = (r.seat.n_tokens, r.restores())
    assert at_completion == (len(HEAD) + r.boundary(prompt, 100, first=True), 1)
    assert r.held(sid) == r.history_form([(prompt, content)])


# ── the FSM gives no content ─────────────────────────────────────────


@PROFILES
def test_a_turn_the_fsm_cannot_read_is_committed_as_decoded(rig, monkeypatch, resident):
    """The FSM's raw-text fallback is not content: the turn stays as decoded
    (an error, counted), never R built from the raw text."""
    import core.fsm_labeller as fsm

    def broken(*a, **k):
        raise RuntimeError("test: the labeller fails")

    r = rig("qwen", resident=resident)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    restores = r.restores()
    monkeypatch.setattr(fsm, "fsm_extract_phases", broken)
    r.turn(sid, p2, t2, effort=0)
    decoded = r.turn_tokens(p2, 0, first=False) + r.tok.says(t2)
    assert r.held(sid) == r.history_form([(p1, c1)]) + decoded
    assert r.seat_tokens() == r.held(sid)
    assert r.mgr.h_history_raw_commits == 1 and r.seat.checkpoint is None
    assert r.restores() == restores


# ── the boundary and the replay, per family (design §4.1's table) ─────


@pytest.mark.parametrize(
    "family, boundary_text, replay_text",
    [
        ("qwen", "<|im_start|>assistant\n", "A"),
        ("gemma", "<|turn>model\n", "A"),
        ("harmony", "<|start|>assistant", "<|channel|>final<|message|>A"),
        ("muse-glimmer", "<|start|>assistant", " to=user<|message|>A"),
        (
            "inkling",
            "<|message_model|>",
            "<|content_text|>A<|end_message|>",
        ),
        (
            "hunyuan3",
            "<｜hy_Assistant:opensource｜><think:opensource>",
            "</think:opensource>A",
        ),
        ("deepseek41", "<｜Assistant｜>", "</think>A"),
    ],
)
def test_the_boundary_and_the_replay_of_each_shape(
    rig, family, boundary_text, replay_text
):
    """The boundary is what every generation prompt of the family shares with
    its history form's header (at every effort: thinking and not), and R is
    the rest of the history form."""
    r = rig(family, resident=True)
    L = answer_boundary(r.renderer, r.tok)
    assert L == len(r.tok.says(boundary_text))
    assert r.tok.text(r.replay("A")) == replay_text


def test_a_model_that_only_runs_thinking_off_keeps_the_header_it_shares(rig):
    """The boundary is over the generation prompts the model renders: a
    hunyuan3 config whose policy is off renders the closed pair, which is
    the template's empty form, so R is the content alone."""
    r = rig("hunyuan3", resident=True)
    r.backend.config.model.thinking = "off"
    r.renderer = get_renderer("hunyuan3").for_config(r.backend.config.model)
    assert r.tok.text(r.replay("A")) == "A"


# ── a config that keeps its unreasoned turns as decoded (2026-12-15) ──

#: The rig's keyword for a config stating model.unreasoned_turns: as_decoded.
AS_DECODED = {"unreasoned_turns": "as_decoded"}
#: Whether the FSM finds reasoning in each turn of CONVERSATIONS at EFFORTS
#: (harmony reasons at every effort: its 0 is "Reasoning: low").
REASONED = {
    "qwen": (True, False, True),
    "gemma": (True, False, True),
    "harmony": (True, True, True),
    "hunyuan3": (True, False, True),
}


@PROFILES
def test_an_unreasoned_turn_is_kept_as_decoded_where_the_config_says_so(rig, resident):
    """qwen at effort 0 on a config that keeps its unreasoned turns: the
    stream holds no reasoning (the empty think block is the generation
    prompt's), so the turn is committed as decoded: the seat keeps what it
    decoded, the empty block included; nothing is rolled back or left to
    replay, the checkpoint goes, nothing is reported dropped or replayed, and
    it is no error. (test_a_thinking_off_turn_is_put_back_too is the same
    turn under the default.)"""
    r = rig("qwen", resident=resident, **AS_DECODED)
    sid = r.start()
    r.turn(sid, "Hi?", "Hello.", effort=0)
    decoded = r.turn_tokens("Hi?", 0, first=True) + r.tok.says("Hello.")
    assert r.held(sid) == r.seat_tokens() == decoded
    assert decoded == r.history_form([Kept("Hi?", 0, "Hello.")])
    assert r.tok.says("</think>")[0] in r.held(sid)
    sess = r.mgr._sessions[sid]
    assert sess.last_extraction == Extraction("Hello.", "")
    assert r.restores() == 0 and r.seat.checkpoint is None
    assert (r.eng.h_checkpoint_captures, r.eng.h_checkpoint_drops) == (1, 1)
    if not resident:
        assert r.ctx.positions(r.seat.spare_seq) == []
    assert (sess.kv_dirty, sess.replay_at) == (False, None)
    assert sess.token_history == ([] if resident else decoded)
    assert (sess.history_tokens_dropped, sess.history_replay_tokens) == (0, 0)
    assert (r.mgr.h_history_raw_commits, r.mgr.h_history_rollback_failures) == (0, 0)
    # the next turn appends its own tokens to the seat, and nothing else
    r.turn(sid, "Bye?", "Bye.", effort=0)
    assert r.submitted[-1][:2] == (
        len(HEAD) + len(decoded),
        r.turn_tokens("Bye?", 0, first=False),
    )


@PROFILES
@pytest.mark.parametrize(
    "unreasoned_turns, family, effort, text, put_back",
    [
        ("template", "gemma", 0, "<|channel>thought\nHmm.<channel|>Hello.", True),
        ("template", "qwen", 100, "\n</think>\n\nHello.", True),
        ("as_decoded", "gemma", 0, "<|channel>thought\nHmm.<channel|>Hello.", True),
        ("as_decoded", "qwen", 100, "\n</think>\n\nHello.", False),
    ],
    ids=[
        "default-reasoned-anyway",
        "default-no-reasoning",
        "kept-reasoned-anyway",
        "kept-no-reasoning",
    ],
)
def test_the_option_reads_the_turn_not_its_effort(
    rig, resident, unreasoned_turns, family, effort, text, put_back
):
    """gemma at effort 0 closes the thought channel in its generation prompt
    and the model opens one anyway: the FSM finds its reasoning, and the turn
    is put back under either value. qwen at effort 100 opens the think block
    and the model closes it at once: a block of whitespace is no reasoning, so
    the default puts the turn back and a config that keeps its unreasoned
    turns keeps it, the block included."""
    r = rig(family, resident=resident, unreasoned_turns=unreasoned_turns)
    sid = r.start()
    r.turn(sid, "Hi?", text, effort=effort)
    turn = ("Hi?", "Hello.") if put_back else Kept("Hi?", effort, text)
    assert r.held(sid) == r.history_form([turn])
    reasoned = family == "gemma"
    assert bool(r.mgr._sessions[sid].last_extraction.reasoning) is reasoned
    held = r.boundary("Hi?", effort, first=True) if put_back else len(r.held(sid))
    assert r.seat.n_tokens == len(HEAD) + held
    assert r.restores() == (0 if resident else int(put_back))


@PROFILES
@pytest.mark.parametrize("family", sorted(CONVERSATIONS))
def test_a_session_keeps_its_unreasoned_turns_and_the_templates_form_of_the_rest(
    rig, family, resident
):
    """Three turns at efforts 100, 0, 100 on a config that keeps its
    unreasoned turns: after every turn the session holds the template's form
    of each turn that reasoned and each turn that did not as decoded (harmony
    reasons at every effort, so all three are put back). The seat never holds
    more of it than that."""
    r = rig(family, resident=resident, **AS_DECODED)
    sid = r.start()
    done: list = []
    for (prompt, text, content), effort, reasoned in zip(
        CONVERSATIONS[family], EFFORTS, REASONED[family]
    ):
        r.turn(sid, prompt, text, effort=effort)
        done.append((prompt, content) if reasoned else Kept(prompt, effort, text))
        assert r.held(sid) == r.history_form(done), (family, len(done))
        form = r.history_form(done)
        assert r.seat_tokens() == form[: len(r.seat_tokens())]


@PROFILES
def test_a_session_that_mixes_put_back_and_kept_turns_stays_consistent(rig, resident):
    """qwen on a config that keeps its unreasoned turns, turns that reasoned,
    did not, reasoned, then one that did not: after each the session holds the
    turns that reasoned in the template's form and the others as decoded; each
    turn submits exactly what the seat lacks (the replay the turn before left,
    if it was put back, then its own tokens), with its checkpoint at its own
    boundary; a kept turn is never rolled back and reports nothing dropped or
    replayed."""
    r = rig("qwen", resident=resident, **AS_DECODED)
    sid = r.start()
    sess = r.mgr._sessions[sid]
    (p1, t1, c1), (p2, t2, _), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1, effort=100)
    assert sess.history_replay_tokens == len(r.replay(c1))
    assert sess.history_tokens_dropped > 0
    put_back = r.restores()
    assert put_back == (0 if resident else 1)
    r.turn(sid, p2, t2, effort=0)
    b1 = r.boundary(p1, 100, first=True)
    assert r.submitted[1] == (
        len(HEAD) + b1,
        r.replay(c1) + r.turn_tokens(p2, 0, first=False),
        len(r.replay(c1)) + r.boundary(p2, 0, first=False),
    )
    assert r.restores() == put_back
    assert (sess.history_tokens_dropped, sess.history_replay_tokens) == (0, 0)
    assert (sess.kv_dirty, sess.replay_at) == (False, None)
    two = [(p1, c1), Kept(p2, 0, t2)]
    assert r.held(sid) == r.seat_tokens() == r.history_form(two)
    r.turn(sid, p3, t3, effort=100)
    assert r.submitted[2] == (
        len(HEAD) + len(r.history_form(two)),
        r.turn_tokens(p3, 100, first=False),
        r.boundary(p3, 100, first=False),
    )
    three = [*two, (p3, c3)]
    assert r.held(sid) == r.history_form(three)
    assert r.restores() == 2 * put_back
    r.turn(sid, "And?", "Done.", effort=0)
    assert r.submitted[3][1] == r.replay(c3) + r.turn_tokens("And?", 0, first=False)
    assert r.held(sid) == r.seat_tokens()
    assert r.held(sid) == r.history_form([*three, Kept("And?", 0, "Done.")])
    assert (r.mgr.h_history_rollback_failures, r.mgr.h_history_raw_commits) == (0, 0)


def test_an_abandoned_turn_sent_again_appends_from_its_boundary_and_is_kept(rig):
    """Replay seat, a config that keeps its unreasoned turns: the abandoned
    turn's checkpoint is restored at the next turn's start, the same prompt
    appends from its boundary, and with no reasoning in it the turn is kept
    (one restore: the stale checkpoint's)."""
    r = rig("qwen", resident=False, **AS_DECODED)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.abandon(sid, p2, "Wandering", effort=0)
    before = r.restores()
    r.turn(sid, p2, t2, effort=0)
    assert r.restores() == before + 1
    b2 = r.boundary(p2, 0, first=False)
    pos, prompt, at = r.submitted[-1]
    assert pos == len(HEAD) + len(r.history_form([(p1, c1)])) + b2
    assert (prompt, at) == (r.turn_tokens(p2, 0, first=False)[b2:], 0)
    assert r.held(sid) == r.seat_tokens()
    assert r.held(sid) == r.history_form([(p1, c1), Kept(p2, 0, t2)])


@PROFILES
def test_a_degenerate_unreasoned_turn_retried_is_kept(rig, resident):
    """session_turn_complete's retry of a degenerate turn, on a config that
    keeps its unreasoned turns: the retry has no reasoning, and is kept."""
    r = rig("qwen", resident=resident, **AS_DECODED)
    r.backend.config.generation.degen_retry_enabled = True
    sid = r.start()
    (p1, t1, c1), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.degenerate = True
    text, _, _ = r.complete(sid, p2, "loop loop loop", t2, effort=0)
    assert text == t2
    assert r.held(sid) == r.history_form([(p1, c1), Kept(p2, 0, t2)])


def test_rewinding_a_kept_replay_turn_replays_the_history(rig):
    """Replay seat: a turn kept as decoded dropped its checkpoint when it
    committed, so after its rewind the seat holds the turn past its boundary
    with no checkpoint behind it. The history loses the turn, and the next
    turn restores the head and replays the history, as a model that keeps its
    turns does after a rewind."""
    r = rig("qwen", resident=False, **AS_DECODED)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    sess = r.mgr._sessions[sid]
    out = asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert out["ok"] and sess.token_history == r.history_form([(p1, c1)])
    assert r.seat.checkpoint is None
    r.turn(sid, p2, "Six!", effort=0)
    history = r.history_form([(p1, c1)])
    assert r.submitted[-1][:2] == (
        len(HEAD),
        history + r.turn_tokens(p2, 0, first=False),
    )
    assert r.held(sid) == r.history_form([(p1, c1), Kept(p2, 0, "Six!")])


def test_rewinding_a_kept_resident_turn_cuts_it_off_the_seat(rig):
    r = rig("qwen", resident=True, **AS_DECODED)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    sess = r.mgr._sessions[sid]
    asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))
    assert r.seat_tokens() == r.history_form([(p1, c1)])
    assert sess.token_history == [] and sess.replay_at is None
    r.turn(sid, p3, t3)
    assert r.submitted[-1][1] == r.turn_tokens(p3, 100, first=False)
    assert r.held(sid) == r.history_form([(p1, c1), (p3, c3)])


def test_a_rebuild_after_a_kept_turn_replays_it_as_decoded(rig):
    """Full profile: the seat lost its cells after a turn kept as decoded,
    with nothing pending. The next turn replays what the seat held, the kept
    turn as it was decoded."""
    r = rig("qwen", resident=True, **AS_DECODED)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    r.rebuild()
    r.turn(sid, p3, t3)
    pos, prompt, _ = r.submitted[-1]
    history = r.history_form([(p1, c1), Kept(p2, 0, t2)])
    assert (pos, prompt) == (len(HEAD), history + r.turn_tokens(p3, 100, first=False))
    assert r.held(sid) == r.history_form([(p1, c1), Kept(p2, 0, t2), (p3, c3)])


def test_a_kept_turns_rewind_after_a_rebuild_takes_it_off_the_merge(rig):
    r = rig("qwen", resident=True, **AS_DECODED)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _), (p3, t3, c3) = CONVERSATIONS["qwen"]
    r.turn(sid, p1, t1)
    r.turn(sid, p2, t2, effort=0)
    r.rebuild()
    sess = r.mgr._sessions[sid]
    assert asyncio.run(r.mgr.rewind_turn(sid, sess.last_turn.turn_id))["ok"]
    r.turn(sid, p3, t3)
    assert r.submitted[-1][:2] == (
        len(HEAD),
        r.history_form([(p1, c1)]) + r.turn_tokens(p3, 100, first=False),
    )
    assert r.held(sid) == r.history_form([(p1, c1), (p3, c3)])


@PROFILES
def test_a_kept_turn_reports_nothing_dropped_or_replayed(rig, monkeypatch, resident):
    """hunyuan3 on a config that keeps its unreasoned turns: the turn that
    reasons reports as under the default; the thinking-off turn whose answer
    follows a newline the template does not keep is kept, newline and all,
    and reports 0 and 0 (under the default it reports the newline dropped:
    test_the_turn_reports_what_left_the_history_and_what_it_replays)."""
    monkeypatch.setattr(sm, "log_interaction", lambda **kw: None)
    monkeypatch.setattr("core.interaction_logger.log_raw_generation", lambda **kw: None)
    r = rig("hunyuan3", resident=resident, **AS_DECODED)
    sid = r.start()
    _, _, cache = r.complete(sid, "Hi?", "Let me see.</think:opensource>Hello.")
    assert cache["history_tokens_dropped"] == len("Let me see.")
    assert cache["history_replay_tokens"] == len(r.replay("Hello."))
    _, _, cache = r.complete(sid, "Bye?", "\nBye.", effort=0)
    assert (cache["history_tokens_dropped"], cache["history_replay_tokens"]) == (0, 0)
    assert r.held(sid) == r.history_form([("Hi?", "Hello."), Kept("Bye?", 0, "\nBye.")])


@PROFILES
def test_an_inkling_turn_that_starts_inside_its_answer_is_kept_whole(rig, resident):
    """inkling thinking off on a config that keeps its unreasoned turns: the
    content is read with this turn's header (as under the default), there is
    no reasoning (the empty reasoning message is the prompt's), and the turn
    stays as decoded, the empty message and the closer the model wrote
    included."""
    r = rig("inkling", resident=resident, **AS_DECODED)
    r.backend.config.model.default_effort = 75
    set_config(
        make_config(
            model_extra={"family": "inkling", "default_effort": 75, **AS_DECODED}
        )
    )
    sid = r.start()
    out = r.turn(sid, "What is 2+2?", "It is 4.<|end_message|>", effort=0)
    assert out == "It is 4.<|end_message|>"
    assert r.mgr._sessions[sid].last_extraction == Extraction("It is 4.", "")
    assert r.held(sid) == r.history_form(
        [Kept("What is 2+2?", 0, "It is 4.<|end_message|>")]
    )


@PROFILES
def test_a_turn_the_fsm_cannot_read_is_an_error_under_either_value(
    rig, monkeypatch, resident
):
    """The raw commit stays an error, counted, on a config that keeps its
    unreasoned turns too: a turn nobody read is not a turn without
    reasoning."""
    import core.fsm_labeller as fsm

    def broken(*a, **k):
        raise RuntimeError("test: the labeller fails")

    r = rig("qwen", resident=resident, **AS_DECODED)
    sid = r.start()
    (p1, t1, c1), (p2, t2, _) = CONVERSATIONS["qwen"][:2]
    r.turn(sid, p1, t1)
    monkeypatch.setattr(fsm, "fsm_extract_phases", broken)
    r.turn(sid, p2, t2, effort=0)
    assert r.held(sid) == r.history_form([(p1, c1), Kept(p2, 0, t2)])
    assert r.mgr.h_history_raw_commits == 1 and r.seat.checkpoint is None
