"""The typed request between core/ and the backend (inference/generate_options.py).

A session turn says it is one (``GenerateOptions.session``, set by the session
turn alone); the backend no longer infers it from the presence of stop strings.
Both vision paths pass the family's vision stop strings, so before this every
vision request ran as a session turn: the final-channel stop armed on the
private loop and ``StreamRequest.session_mode`` was True on the batched path.
"""

from __future__ import annotations

import pytest

from conftest import FakeGenLlama, make_generate_backend


@pytest.fixture
def eog(ouro_test_binding):
    """Token 0 is end-of-generation; everything else is ordinary."""
    ouro_test_binding.eog = lambda t: t == 0


@pytest.fixture
def armed(monkeypatch):
    """The final-channel stop each private-loop generation armed."""
    import inference.backends.llama_cpp_backend as lcb

    seen: list = []
    real = lcb.TokenPipeline

    class _Recording(real):
        def __init__(self, *a, final_stop=None, **k):
            seen.append(final_stop)
            super().__init__(*a, final_stop=final_stop, **k)

    monkeypatch.setattr(lcb, "TokenPipeline", _Recording)
    return seen


class _Engine:
    """The batched stream's engine: records the submitted StreamRequest and
    ends the stream at once."""

    @staticmethod
    def make():
        from conftest import SeatEngine

        class _E(SeatEngine):
            def submit(self, req):
                self.submitted.append(req)
                req.out.finish()
                return "stream-1"

        return _E()


# ── the type ──────────────────────────────────────────────────────────


def test_an_unknown_option_is_a_type_error_at_construction():
    from inference.generate_options import GenerateOptions

    with pytest.raises(TypeError):
        GenerateOptions(reasoning=50)
    with pytest.raises(TypeError, match="stop_texts must be a tuple"):
        GenerateOptions(stop_texts=["<|end|>"])
    assert GenerateOptions().set_fields() == []
    assert GenerateOptions(session=True, request_id="r").set_fields() == [
        "session",
        "request_id",
    ]


def test_the_private_loop_refuses_an_option_it_does_not_serve(eog):
    from inference.generate_options import GenerateOptions

    backend = make_generate_backend()
    for options in (
        GenerateOptions(grammar="root ::= ."),
        GenerateOptions(effort=50),
        GenerateOptions(think_hold={"close_id": 1}),
        GenerateOptions(flow_key="k", flow_prefix_len=3),
        GenerateOptions(sampling_overrides={"presence_penalty": 1.5}),
        GenerateOptions(checkpoint_at=1),
    ):
        with pytest.raises(ValueError, match="does not serve"):
            backend.generate_sync(FakeGenLlama([7, 0]), [5, 6], 10, 0.7, options)
    # what it serves runs
    served = GenerateOptions(
        session=True,
        static_in_prompt=False,
        stop_texts=("<|end|>",),
        request_id="r",
        nested_guard=True,
    )
    assert backend.generate_sync(FakeGenLlama([7, 0]), [5, 6], 10, 0.7, served)


# ── a vision request is not a session turn ────────────────────────────


@pytest.mark.asyncio
async def test_a_batched_vision_request_with_stop_strings_is_not_a_session(
    monkeypatch,
):
    from conftest import batched_vision_rig, seat_backend, wire_seats

    from core import inference as ci
    from inference.vision_text import stop_strings

    be, engine = seat_backend(), _Engine.make()  # harmony: session turns arm a stop
    (seat,) = wire_seats(be, engine)

    async def generate(**kw):
        kw["instance"] = seat  # the real backend's seat
        return await be.generate_async(**kw)

    rig = batched_vision_rig(monkeypatch, generate)
    stops = stop_strings(rig.mcfg.family)
    assert stops, "the family has vision stop strings"
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, None, stops, 100, 0.0
    )
    assert out is not None
    (req,) = engine.submitted
    assert req.stop_texts == list(stops)
    assert req.session_mode is False


@pytest.mark.asyncio
async def test_a_private_vision_request_with_stop_strings_arms_no_final_stop(
    monkeypatch, eog, armed
):
    from conftest import private_vision_rig

    from inference.vision_text import stop_strings

    real = make_generate_backend()  # harmony: its session turns arm the stop
    r = private_vision_rig(monkeypatch)

    def generate_sync(instance, toks, max_tokens, temperature, **kw):
        instance._last_completion_tokens = [7]
        return real.generate_sync(
            FakeGenLlama([7, 0]), toks, max_tokens, temperature, **kw
        )

    r.backend.generate_sync = generate_sync
    stops = stop_strings(r.mcfg.family)
    assert stops, "the family has vision stop strings"
    out = await r.ci._run_vision_private(
        r.backend, r.mcfg, r.msgs, None, stops, 400, 0.0
    )
    assert out is not None
    assert armed == [None]


# ── a session turn is one ─────────────────────────────────────────────


def test_a_session_turn_on_the_engine_is_submitted_as_one():
    import asyncio

    from conftest import seat_backend, wire_seats

    from inference.generate_options import GenerateOptions

    be, engine = seat_backend(), _Engine.make()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        for options in (
            GenerateOptions(session=True, stop_texts=("<|end|>",)),
            GenerateOptions(stop_texts=("<|end|>",)),
        ):
            await be.generate_async(seat, [1, 2, 3], 8, 0.7, options)

    asyncio.run(scenario())
    assert [r.session_mode for r in engine.submitted] == [True, False]
    assert [r.stop_texts for r in engine.submitted] == [["<|end|>"]] * 2


def test_the_turn_boundary_reaches_the_engine_counted_in_its_dynamic_tokens():
    """``checkpoint_at`` counts in the prompt passed; the engine prefills the
    tokens past the seat's head, so a prompt that starts with the head has the
    boundary moved by the head's length."""
    import asyncio

    from conftest import seat_backend, wire_seats

    from inference.generate_options import GenerateOptions

    be, engine = seat_backend(), _Engine.make()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        seat.static_len = seat.n_tokens = 2
        seat.input_ids = [1, 2]
        for options in (
            GenerateOptions(session=True, static_in_prompt=False, checkpoint_at=3),
            GenerateOptions(checkpoint_at=4),  # the prompt carries the head [1, 2]
            GenerateOptions(session=True, static_in_prompt=False),
        ):
            await be.generate_async(seat, [1, 2, 3, 4, 5], 8, 0.7, options)

    asyncio.run(scenario())
    assert [r.checkpoint_at for r in engine.submitted] == [3, 2, None]
    assert [len(r.prompt_tokens) for r in engine.submitted] == [5, 3, 5]


def test_a_session_turn_on_the_private_loop_arms_the_final_stop(eog, armed):
    from inference.final_channel_stop import FinalChannelStop
    from inference.generate_options import GenerateOptions

    backend = make_generate_backend()  # harmony
    session = GenerateOptions(session=True, stop_texts=("<|end|>",))
    backend.generate_sync(FakeGenLlama([7, 0]), [5, 6], 10, 0.7, session)
    backend.generate_sync(FakeGenLlama([7, 0]), [5, 6], 10, 0.7)
    assert isinstance(armed[0], FinalChannelStop) and armed[1] is None
