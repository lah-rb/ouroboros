"""Unit tests for agent.reasoning_router (adaptive_thinking Phase F wiring).

Covers the resolution ladder (explicit config > high-steps > router > None),
the dormant-flag gate, session-path-only behavior, threshold routing against a
real (tiny) artifact, and fail-open on a missing artifact.

Since 2026-12-04 (dev/effort_line) every rung answers an EFFORT on the 0-100
line: explicit `effort` as authored, the high-steps list 75, the trained
classifier's low/medium classes 10/50 by LLMVP's fixed table.
"""

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import agent.reasoning_router as rr


@pytest.fixture()
def tiny_artifact(tmp_path):
    """A real vectorizer+clf trained on separable toy data.

    'alpha'-heavy texts are low, 'omega'-heavy texts are medium — so
    P(medium | 'omega omega omega') is high and P(medium | 'alpha alpha') low.
    """
    texts = [
        "alpha beta run list",
        "alpha gamma cat file",
        "alpha beta print",
        "omega think strategy plan",
        "omega omega tradeoff design",
        "omega analyze compare plan",
    ]
    labels = ["low", "low", "low", "medium", "medium", "medium"]
    vec = TfidfVectorizer()
    X = vec.fit_transform(texts)
    clf = LogisticRegression(class_weight="balanced").fit(X, labels)
    path = tmp_path / "router.joblib"
    joblib.dump(
        {
            "vectorizer": vec,
            "clf": clf,
            "medium_idx": list(clf.classes_).index("medium"),
            "meta": {"built": "test"},
        },
        path,
    )
    return str(path)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (
        "OURO_ADAPTIVE_REASONING",
        "OURO_REASONING_ROUTER",
        "OURO_ROUTER_THR",
        "OURO_ROUTER_STEPS",
        "OURO_REASONING_HIGH_STEPS",
        "OURO_REASONING_OFF",
    ):
        monkeypatch.delenv(var, raising=False)
    rr._artifact_cache.clear()
    yield
    rr._artifact_cache.clear()


def _on(monkeypatch, artifact=None, **env):
    monkeypatch.setenv("OURO_ADAPTIVE_REASONING", "1")
    if artifact:
        monkeypatch.setenv("OURO_REASONING_ROUTER", artifact)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_dormant_without_flag(tiny_artifact, monkeypatch):
    # the ADAPTIVE machinery (router + high-steps list) is flag-gated...
    monkeypatch.setenv("OURO_REASONING_ROUTER", tiny_artifact)
    monkeypatch.setenv("OURO_REASONING_HIGH_STEPS", "judge_step")
    assert rr.resolve_effort("plan_interaction", {}, "omega omega", True) is None
    assert rr.resolve_effort("judge_step", {}, "x", True) is None


def test_kill_switch_overrides_everything(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact, OURO_REASONING_HIGH_STEPS="judge_step")
    monkeypatch.setenv("OURO_REASONING_OFF", "1")
    assert rr.resolve_effort("verify_completion", {"effort": 75}, "x", True) is None
    assert rr.resolve_effort("judge_step", {}, "x", True) is None
    assert rr.resolve_effort("plan_interaction", {}, "omega omega", True) is None


def test_explicit_config_works_without_flag(monkeypatch):
    # ...but explicit cue-authored effort is static config, honored always —
    # on sessions AND stateless completions (server carries the field on both)
    assert rr.resolve_effort("verify_completion", {"effort": 75}, "x", True) == 75
    assert rr.resolve_effort("verify_completion", {"effort": 75}, "x", False) == 75


def test_stateless_gating(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact, OURO_REASONING_HIGH_STEPS="design_gate")
    # explicit + high-steps rungs work stateless (completion head-swap)...
    assert rr.resolve_effort("design_gate", {}, "anything", False) == 75
    # ...but the TRAINED router is session-domain only
    assert rr.resolve_effort("plan_interaction", {}, "omega", False) is None


def test_explicit_step_config_wins(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact, OURO_REASONING_HIGH_STEPS="plan_interaction")
    # explicit config outranks even the high-steps list
    assert rr.resolve_effort("plan_interaction", {"effort": 10}, "x", True) == 10
    # an unreadable value is ignored (loudly) and the ladder carries on
    assert (
        rr.resolve_effort(
            "plan_interaction", {"effort": 150}, "omega omega omega", True
        )
        == 75
    )


def test_explicit_zero_is_a_request_not_an_absence(tiny_artifact, monkeypatch):
    """0 = "no thinking" (2026-12-04). A truth test would read it as "nothing
    authored" and let the high-steps list or the router replace the author's
    choice — the mechanical steps that ask 0 would then think."""
    _on(monkeypatch, tiny_artifact, OURO_REASONING_HIGH_STEPS="plan_interaction")
    assert rr.resolve_effort("plan_interaction", {"effort": 0}, "omega", True) == 0
    assert rr.resolve_effort("plan_interaction", {"effort": 0}, "x", False) == 0


def test_a_leftover_level_name_is_read_through_the_fixed_table(monkeypatch, caplog):
    """CUE refuses `reasoning` since 2026-12-04, but a Python-built config can
    still carry one: it is read by LLMVP's fixed table (low 10 ... xhigh 100)
    with a warning, never silently dropped to the server default."""
    import logging

    with caplog.at_level(logging.WARNING):
        assert rr.resolve_effort("s", {"reasoning": "LOW"}, "x", True) == 10
        assert rr.resolve_effort("s", {"reasoning": "xhigh"}, "x", False) == 100
        assert rr.resolve_effort("s", {"reasoning": "bogus"}, "x", True) is None
    assert any("migrate it to `effort`" in r.message for r in caplog.records)
    # effort wins when both are present
    assert rr.resolve_effort("s", {"effort": 50, "reasoning": "high"}, "x", True) == 50


def test_high_steps_sprinkle(tiny_artifact, monkeypatch):
    _on(
        monkeypatch,
        tiny_artifact,
        OURO_REASONING_HIGH_STEPS="write_charter,design_gate",
    )
    assert rr.resolve_effort("write_charter", {}, "trivial text", True) == 75
    assert rr.resolve_effort("design_gate", None, "trivial text", True) == 75


def test_router_threshold_routing(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact)
    assert (
        rr.resolve_effort("plan_interaction", {}, "alpha alpha beta list", True) == 10
    )
    assert (
        rr.resolve_effort("plan_interaction", {}, "omega omega tradeoff strategy", True)
        == 50
    )


def test_threshold_env_moves_the_cut(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact, OURO_ROUTER_THR="0.999")
    # impossible bar -> everything routes low
    assert rr.resolve_effort("plan_interaction", {}, "omega omega tradeoff", True) == 10
    monkeypatch.setenv("OURO_ROUTER_THR", "0.0")
    assert rr.resolve_effort("plan_interaction", {}, "alpha alpha", True) == 50


def test_unrouted_step_untouched(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact)
    assert rr.resolve_effort("execute_interaction", {}, "omega omega", True) is None


def test_missing_artifact_fails_open(monkeypatch):
    _on(monkeypatch, "/nonexistent/router.joblib")
    assert rr.resolve_effort("plan_interaction", {}, "omega omega", True) is None
    # negative-cached: second call also None, no exception
    assert rr.resolve_effort("plan_interaction", {}, "alpha", True) is None


def test_bad_threshold_falls_back(tiny_artifact, monkeypatch):
    _on(monkeypatch, tiny_artifact, OURO_ROUTER_THR="not-a-float")
    assert (
        rr.resolve_effort("plan_interaction", {}, "omega omega tradeoff strategy", True)
        == 50
    )


def test_activation_rate_is_logged_so_a_dead_router_is_visible(
    monkeypatch, tiny_artifact, caplog
):
    """The monitoring the 2026-07-25 demotion rests on.

    "Decided low" and "cannot decide anything" log identically per call — only
    the RATE separates them, which is why the router going inert around
    2026-07-17 went unnoticed for nine days (dev/ADAPTIVE_THINKING_STATUS.md
    §4.1). Every decision must carry the running activation tally.
    """
    import logging

    import agent.reasoning_router as rr

    rr._decisions.update({"low": 0, "medium": 0})
    _on(monkeypatch, tiny_artifact)
    with caplog.at_level(logging.INFO):
        for _ in range(4):
            rr.resolve_effort("plan_interaction", None, "some turn prompt", True)

    lines = [
        r.message for r in caplog.records if "reasoning_router: step=" in r.message
    ]
    assert lines, "router logged no decisions at all"
    assert "activation" in lines[-1], (
        "no activation rate in the decision log — an inert router is then "
        "indistinguishable from a decisive one"
    )
    assert rr._decisions["low"] + rr._decisions["medium"] == 4
