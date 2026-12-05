"""Short-window graft pins (inference/head_graft.py, 2026-12-04): the plan, the
op sequence and its ledger, and the config knobs. The backend's use of them
(pool and batched pins, the fallbacks, the boot line) is in
test_pool_scaling.py beside the other head-swap tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from inference.head_graft import GraftPlan, build_grafted_head, plan_graft
from tests.conftest import RecordingCtx, make_config, make_instance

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


def test_config_refuses_a_misspelt_graft_key():
    with pytest.raises(ValidationError):
        make_config(model_extra={"reasoning_head_graft_windw": 8})
