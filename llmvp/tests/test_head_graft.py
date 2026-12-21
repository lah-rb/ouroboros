"""Short-window graft pins (inference/head_graft.py, 2026-12-04): the plan, the
op sequence and its ledger, and the config knobs. The backend's use of them
(the batched pins, the fallbacks, the boot line) runs in
_pin_batched_heads, beside the other head-swap code (test_effort_head_swap.py
holds the head-swap tests)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from inference.head_graft import GraftPlan, build_grafted_head, plan_graft
from conftest import RecordingCtx, make_config, make_instance

L = 40
DEFAULT = [1000 + i for i in range(L)]


def _head(**changes: int) -> list:
    """DEFAULT with positions replaced: _head(p5=600) changes position 5."""
    out = list(DEFAULT)
    for k, v in changes.items():
        out[int(k[1:])] = v
    return out


def _ledger_instance(n_ctx: int = 64):
    """make_instance whose eval also writes input_ids, as both bindings' do."""
    inst = make_instance(n_tokens=0, n_ctx=n_ctx)

    def _eval(toks):
        toks = list(toks)
        inst.eval_calls.append(toks)
        inst.input_ids[inst.n_tokens : inst.n_tokens + len(toks)] = toks
        inst.n_tokens += len(toks)

    inst.eval = _eval
    return inst


# ── plan_graft ────────────────────────────────────────────────────────


def test_plan_recomputes_the_changed_token_plus_the_window():
    plan = plan_graft(DEFAULT, _head(p5=600), 16)
    assert plan == GraftPlan(p0=5, p1=6, q=22, length=L)
    assert plan.recomputed == 17
    assert plan.shared == L - 17


def test_plan_spans_every_changed_token():
    """Two changed regions (a line rendered twice): one span from the first
    to the last, plus the window."""
    plan = plan_graft(DEFAULT, _head(p3=7, p9=8), 4)
    assert (plan.p0, plan.p1, plan.q) == (3, 10, 14)


def test_plan_clamps_the_window_at_the_head_end():
    """A level at the END of the head (muse-glimmer, tekken, hunyuan3): the
    window reaches the end, so the graft is an exact recompute of the tail
    that shares the prefix."""
    plan = plan_graft(DEFAULT, _head(p37=7), 16)
    assert (plan.p0, plan.q, plan.recomputed, plan.shared) == (37, L, 3, 37)


def test_plan_refuses_unequal_lengths_and_empty_heads():
    assert (
        plan_graft(DEFAULT, DEFAULT + [5], 16) == f"head length {L + 1} != default {L}"
    )
    assert plan_graft([], [], 16) == "empty default head"


def test_identical_heads_plan_a_whole_copy():
    plan = plan_graft(DEFAULT, list(DEFAULT), 16)
    assert (plan.p0, plan.q, plan.recomputed) == (L, L, 0)


def test_the_one_token_graft_is_never_planned():
    """Window 0 is the measured failure (KL 0.15-0.28, reasons like its
    source)."""
    with pytest.raises(ValueError):
        plan_graft(DEFAULT, _head(p5=600), 0)


# ── build_grafted_head ────────────────────────────────────────────────


def test_graft_ops_and_ledger_match_a_full_build():
    target = _head(p5=600)
    full = _ledger_instance()
    full.eval(target)

    inst = _ledger_instance()
    inst.n_tokens = 9  # whatever the seq held before
    build_grafted_head(inst, inst._ctx, 1, target, plan_graft(DEFAULT, target, 16))
    assert inst._ctx.ops == [
        ("rm", 0, 0, -1),
        ("cp", 1, 0, 0, 5),  # the default head's prefix
        ("cp", 1, 0, 22, L),  # and everything after the window
    ]
    assert inst.eval_calls == [target[5:22]]  # the changed token + 16
    assert inst.n_tokens == full.n_tokens == L
    assert list(inst.input_ids[:L]) == list(full.input_ids[:L]) == target


def test_graft_at_the_head_end_copies_no_tail():
    target = _head(p37=7)
    inst = _ledger_instance()
    build_grafted_head(inst, inst._ctx, 4, target, plan_graft(DEFAULT, target, 16))
    assert inst._ctx.ops == [("rm", 0, 0, -1), ("cp", 4, 0, 0, 37)]
    assert inst.eval_calls == [target[37:]]
    assert inst.n_tokens == L and list(inst.input_ids[:L]) == target


def test_graft_at_position_zero_copies_no_prefix():
    target = _head(p0=7)
    inst = _ledger_instance()
    build_grafted_head(inst, inst._ctx, 1, target, plan_graft(DEFAULT, target, 2))
    assert inst._ctx.ops == [("rm", 0, 0, -1), ("cp", 1, 0, 3, L)]
    assert inst.eval_calls == [target[:3]]


def test_identical_heads_copy_whole_and_evaluate_nothing():
    inst = _ledger_instance()
    build_grafted_head(inst, inst._ctx, 1, DEFAULT, plan_graft(DEFAULT, DEFAULT, 16))
    assert inst._ctx.ops == [("rm", 0, 0, -1), ("cp", 1, 0, 0, L)]
    assert inst.eval_calls == []
    assert inst.n_tokens == L and list(inst.input_ids[:L]) == DEFAULT


def test_graft_builds_only_on_the_eval_seq():
    inst = _ledger_instance()
    target = _head(p5=600)
    with pytest.raises(ValueError):
        build_grafted_head(
            inst, RecordingCtx(), 1, target, plan_graft(DEFAULT, target, 16), work_seq=3
        )


# ── config ────────────────────────────────────────────────────────────


def test_config_defaults_graft_on_with_window_16():
    m = make_config().model
    assert m.reasoning_head_graft is True
    assert m.reasoning_head_graft_window == 16


def test_config_accepts_graft_off_and_a_window_of_one():
    m = make_config(
        model_extra={"reasoning_head_graft": False, "reasoning_head_graft_window": 1}
    ).model
    assert m.reasoning_head_graft is False
    assert m.reasoning_head_graft_window == 1


@pytest.mark.parametrize("window", [0, -4])
def test_config_refuses_a_window_below_one(window):
    with pytest.raises(ValidationError, match="reasoning_head_graft_window"):
        make_config(model_extra={"reasoning_head_graft_window": window})


# ── the backend's pins (_pin_batched_heads) and their fallbacks ───────


def _pinning(monkeypatch, head=(5, 6, 7, 8), reasoning=(5, 6, 9, 8), **model_extra):
    """A backend pinning ``head`` as the default persona's static head and
    ``reasoning`` as every reasoning point's (a callable: what building one
    does), head-swap on, over a recording primary."""
    import preprocessing.builder as builder
    import preprocessing.static_tokens as static_tokens
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    b = LlamaCppBackend(make_config(model_extra=model_extra))
    b._reasoning_head_swap, b._batched_map = True, None
    b._primary_instance = make_instance(n_tokens=0)
    monkeypatch.setattr(
        static_tokens,
        "get_static_tokens",
        lambda persona, config=None, raw=False: list(head),
    )
    build = reasoning if callable(reasoning) else (lambda *a, **k: list(reasoning))
    monkeypatch.setattr(builder, "build_static_tokens", build)
    return b


def test_a_reasoning_head_is_grafted_onto_the_default_heads_cells(monkeypatch):
    b = _pinning(monkeypatch)
    heads, reasoning = b._pin_batched_heads()
    assert heads["default"].tokens == [5, 6, 7, 8]
    assert [h.tokens for h in reasoning.values()] == [[5, 6, 9, 8]] * 2
    # the default head whole, then only each point's changed tail
    assert b._primary_instance.eval_calls == [[5, 6, 7, 8], [9, 8], [9, 8]]


def test_with_no_default_head_to_graft_from_each_point_is_evaluated_whole(
    monkeypatch,
):
    b = _pinning(monkeypatch, head=())
    _heads, reasoning = b._pin_batched_heads()
    assert len(reasoning) == 2
    assert b._primary_instance.eval_calls == [[5, 6, 9, 8]] * 2


def test_a_default_head_holding_image_cells_is_never_grafted_onto(monkeypatch):
    """Head images (preprocessing/head_images.py) leave the default head's
    cells not position-dense, which the graft's cell arithmetic assumes: each
    reasoning point is evaluated whole, its images with it. (The image eval
    itself needs a projector: inference/vision_head.py's tests run it.)"""
    import inference.vision_head as vision_head
    import preprocessing.head_images as head_images
    import preprocessing.static_tokens as static_tokens
    from preprocessing.head_images import IMAGE_SLOT

    image_evals = []

    def eval_with_images(llama, tokens, images, encoder, sentinel):
        image_evals.append(list(tokens))
        pinned = [sentinel if t == IMAGE_SLOT else t for t in tokens]
        llama.eval(pinned)
        return pinned, 3, []  # one image: 3 more cells than positions

    monkeypatch.setattr(vision_head, "eval_head_with_images", eval_with_images)
    monkeypatch.setattr(head_images, "persona_images", lambda persona_file: ["a.png"])
    # the pin records the head as expanded: kept to this test
    monkeypatch.setattr(static_tokens.manager, "_expanded", {})
    b = _pinning(
        monkeypatch, head=(5, IMAGE_SLOT, 7, 8), reasoning=(5, IMAGE_SLOT, 9, 8)
    )
    b._head_image_encoder = lambda: None  # the projector: a gate
    heads, reasoning = b._pin_batched_heads()
    assert heads["default"].cell_debt == 3
    # the default head, then each point whole, through the image eval
    assert image_evals == [[5, IMAGE_SLOT, 7, 8]] + [[5, IMAGE_SLOT, 9, 8]] * 2
    assert [h.cell_debt for h in reasoning.values()] == [3, 3]


def test_a_reasoning_head_that_cannot_be_built_turns_head_swap_off(monkeypatch, caplog):
    """Never the boot's failure: the persona heads stand, the swap is off."""

    def fails(*a, **k):
        raise RuntimeError("effort line unresolvable")

    b = _pinning(monkeypatch, reasoning=fails)
    with caplog.at_level("WARNING"):
        heads, reasoning = b._pin_batched_heads()
    assert reasoning == {} and heads["default"].tokens == [5, 6, 7, 8]
    assert "head-swap off" in caplog.text


def test_batched_vision_gets_an_empty_head_that_takes_no_band_seq(monkeypatch):
    """Every model with a projector serves images on the batched path (the
    projector is the one switch since 2026-12-21: vision_batched went), so it
    gets the vision head; a model without one does not."""
    b = _pinning(monkeypatch, mmproj_path="/p.gguf")
    heads, _ = b._pin_batched_heads()
    assert (heads["vision"].seq, heads["vision"].tokens) == (-1, [])
    heads, _ = _pinning(monkeypatch)._pin_batched_heads()
    assert "vision" not in heads


def test_heads_past_the_planned_window_reserve_are_refused(monkeypatch):
    """A windowed sliding-window cache planned its reserve from the heads at
    planning; a head that grew since would put out-of-window cells into the
    window on every request. Refused loudly at the pin."""
    b = _pinning(monkeypatch)
    b._swa_window, b._swa_reserve_cells = 2, 0
    b._per_seq_window_streams_cached = False
    with pytest.raises(RuntimeError, match="windowed sliding-window cache"):
        b._pin_batched_heads()
