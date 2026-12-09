"""The effort line: reasoning requested as one integer, 0-100 (2026-12-04).

dev/effort_line/DESIGN.md. A request carries ``effort``; each family places
its native settings on the line; formats/effort.resolve_effort is the ONE
resolution every render site uses. Pinned here:

  * nearest-point resolution and its tie rule (ties go to the HIGHER point);
  * a native range (DeepSeek-V4.1's 1-100) serves the value itself;
  * the policy (on / off / unavailable) and default_effort;
  * a config's effort_points override;
  * LEGACY_NAMES — the deprecated `reasoning` names, defined once;
  * every family's declared points, and that each old level renders as
    before at the effort that corresponds to it (wave 2 converted the last
    families and retired the transition shim, 2026-12-04);
  * that no request value ever renders as literal text;
  * the API's `effort` field and its alias, and the served-point report.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from formats.effort import (
    LEGACY_NAMES,
    config_default_effort,
    parse_effort,
    request_effort,
    resolve_effort,
)
from formats.registry import available_families, clear_cache, load_schema
from formats.renderer import FormatRenderer
from formats.schema import EffortSpec, FormatSchema


def _mcfg(**kw):
    base = dict(thinking="per_request", thinking_available=True, default_effort=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _probe_schema(**extra) -> FormatSchema:
    raw = {
        "family": "probe",
        "tokens": {
            "msg_open": "<s>",
            "msg_content": "\n",
            "msg_close": "</s>",
            "gen_stop": "</s>",
            "history_close": "</s>",
        },
        "roles": {"system": "system", "user": "user", "assistant": "model"},
        "thinking": {"style": "inline_tags", "open_tag": "<t>", "close_tag": "</t>"},
        "system_block": {
            "template": "{reasoning_prefix}{persona}",
            "reasoning_prefix": "[{reasoning}]",
        },
        "effort": {"points": [{"at": 0, "think": False, "line": "OFF"}]},
    }
    thinking = extra.pop("thinking", None)
    if thinking:
        raw["thinking"].update(thinking)
    raw.update(extra)
    return FormatSchema.model_validate(raw)


# ── LEGACY_NAMES and parsing ───────────────────────────────────────────


def test_legacy_names_are_the_designs_one_table():
    assert LEGACY_NAMES == {
        "none": 0,
        "low": 10,
        "medium": 50,
        "high": 75,
        "xhigh": 100,
        "max": 100,
    }


def test_parse_effort_accepts_ints_digit_strings_and_legacy_names():
    assert parse_effort(None) is None
    assert parse_effort("") is None
    assert parse_effort(0) == 0
    assert parse_effort(100) == 100
    assert parse_effort("37") == 37
    assert parse_effort(" High ") == 75
    for bad in (-1, 101, "101", "ultra", True, 7.5, [10]):
        with pytest.raises(ValueError):
            parse_effort(bad)


def test_request_effort_effort_wins_over_the_alias():
    assert request_effort(effort=5, reasoning="high") == 5
    assert request_effort(effort=0, reasoning="high") == 0  # 0 is not absent
    assert request_effort(reasoning="medium") == 50
    assert request_effort(reasoning="42") == 42  # a digit string is an effort
    assert request_effort() is None
    with pytest.raises(ValueError):
        request_effort(reasoning="banana")


def test_config_default_effort_alias_for_duck_typed_configs():
    assert config_default_effort(None) is None
    assert config_default_effort(SimpleNamespace(default_effort=30)) == 30
    # DEPRECATED alias, for a config object predating the field
    assert config_default_effort(SimpleNamespace(thinking_mode="medium")) == 50
    assert config_default_effort(SimpleNamespace(thinking_mode=None)) is None
    # the real field wins
    assert (
        config_default_effort(SimpleNamespace(default_effort=5, thinking_mode="high"))
        == 5
    )


# ── resolution ─────────────────────────────────────────────────────────


def test_nearest_point_and_the_tie_rule():
    """harmony: 10 low / 50 medium / 100 high. Ties go to the HIGHER point
    (the caller asked for at least that much)."""
    h = load_schema("harmony")
    cases = {
        0: (10, "low"),
        29: (10, "low"),  # 19 vs 21
        30: (50, "medium"),  # tie 10/50 -> 50
        31: (50, "medium"),
        74: (50, "medium"),  # 24 vs 26
        75: (100, "high"),  # tie 50/100 -> 100
        100: (100, "high"),
    }
    for effort, (at, line) in cases.items():
        r = resolve_effort(h, effort, model_cfg=_mcfg())
        assert (r.at, r.line, r.native) == (at, line, False), effort
        assert r.requested == effort and r.effort == effort


def test_gemma_tie_at_50_thinks():
    g = load_schema("gemma")
    assert resolve_effort(g, 49, model_cfg=_mcfg()).think is False
    assert resolve_effort(g, 50, model_cfg=_mcfg()).think is True  # tie -> 100


def test_range_resolution_is_native():
    d = load_schema("deepseek41")
    r = resolve_effort(d, 37, model_cfg=_mcfg())
    assert (r.at, r.native, r.think) == (37, True, True)
    assert r.line == (
        "Reasoning Effort: 37 (range 1-100, the higher the value, the more "
        "thorough the reasoning)\n\n"
    )
    zero = resolve_effort(d, 0, model_cfg=_mcfg())
    assert (zero.at, zero.native, zero.think, zero.line) == (0, False, False, "")


def test_default_effort_serves_an_unrouted_request():
    h = load_schema("harmony")
    assert resolve_effort(h, None, model_cfg=_mcfg()).line == "low"  # unset -> 0
    r = resolve_effort(h, None, model_cfg=_mcfg(default_effort=50))
    assert (r.requested, r.effort, r.line) == (None, 50, "medium")
    # an explicit request still wins over the default
    assert resolve_effort(h, 0, model_cfg=_mcfg(default_effort=50)).line == "low"


def test_policy_on_off_and_unavailable():
    d = load_schema("deepseek41")
    on = resolve_effort(d, 0, model_cfg=_mcfg(thinking="on"))
    assert (on.at, on.think, on.native) == (100, True, True)  # the top
    off = resolve_effort(d, 90, model_cfg=_mcfg(thinking="off"))
    assert (off.at, off.think, off.line) == (0, False, "")  # the bottom
    # off CLOSES the gate even where the lowest point thinks (step-3.7's
    # shallow low; harmony cannot switch off, but the gate is still closed)
    c = resolve_effort(load_schema("chatml"), 90, model_cfg=_mcfg(thinking="off"))
    assert (c.line, c.think) == ("low", False)
    # legacy bool policies coerce
    assert resolve_effort(d, 0, model_cfg=_mcfg(thinking=True)).at == 100
    gone = resolve_effort(d, 75, model_cfg=_mcfg(thinking_available=False))
    assert (gone.available, gone.at, gone.think, gone.line) == (False, None, False, "")
    assert gone.requested == 75


def test_policy_on_serves_the_configs_default_effort_to_every_request():
    """D4 (operator, 2026-12-04: "on would be best set in the config
    itself"): "on" serves default_effort's point whatever the request asks;
    unset keeps the family's top point (back-compat, asserted above)."""
    h = load_schema("harmony")
    on50 = _mcfg(thinking="on", default_effort=50)
    for effort in (None, 0, 10, 75, 100):
        r = resolve_effort(h, effort, model_cfg=on50)
        assert (r.at, r.line, r.think, r.effort) == (50, "medium", True, 50), effort
        assert r.requested == effort and r.mode == "on"
    # a value inside a native range renders natively under "on" too
    d = load_schema("deepseek41")
    r = resolve_effort(d, 0, model_cfg=_mcfg(thinking="on", default_effort=37))
    assert (r.at, r.native, r.think) == (37, True, True)
    assert r.line.startswith("Reasoning Effort: 37 ")
    # the nearest-point rule applies to the stated default (tie -> higher)
    q = resolve_effort(
        load_schema("qwen"), 0, model_cfg=_mcfg(thinking="on", default_effort=50)
    )
    assert (q.at, q.think) == (100, True)
    # the config's override is what "on" resolves against
    cfg = _mcfg(
        thinking="on",
        default_effort=60,
        effort_points=[
            {"at": 0, "think": True, "line": "low"},
            {"at": 90, "think": True, "line": "high"},
        ],
    )
    assert resolve_effort(h, 0, model_cfg=cfg).line == "high"
    # policy "off" is unchanged: it ignores default_effort
    off = resolve_effort(h, 100, model_cfg=_mcfg(thinking="off", default_effort=50))
    assert (off.at, off.line, off.think) == (10, "low", False)


def test_config_override_replaces_the_points_and_keeps_the_range():
    d = load_schema("deepseek41")
    cfg = _mcfg(effort_points=[{"at": 0, "think": False, "line": "OVERRIDE"}])
    assert resolve_effort(d, 0, model_cfg=cfg).line == "OVERRIDE"
    assert resolve_effort(d, 37, model_cfg=cfg).native is True  # range stays
    h = load_schema("harmony")
    cfg = _mcfg(
        effort_points=[
            {"at": 0, "think": True, "line": "low"},
            {"at": 90, "think": True, "line": "high"},
        ]
    )
    assert resolve_effort(h, 50, model_cfg=cfg).line == "high"  # 50 vs 40


def test_the_renderer_resolves_against_the_active_config(monkeypatch):
    import core.config as ccfg

    monkeypatch.setattr(
        ccfg, "get_config", lambda: SimpleNamespace(model=_mcfg(default_effort=100))
    )
    clear_cache()
    r = FormatRenderer(load_schema("gemma"))
    assert r.resolve(None).line == "<|think|>"
    # a pre-resolved point passes straight through (the builder / vision use
    # this to resolve against a SPECIFIC model config)
    pinned = resolve_effort(r.s, 0, model_cfg=_mcfg())
    assert r.resolve(pinned) is pinned
    assert "  \n" in r.render_system(persona="P", effort=pinned)


# ── no value ever renders as literal text ─────────────────────────────


@pytest.mark.parametrize("family", available_families())
def test_every_effort_resolves_to_one_of_the_familys_own_lines(family):
    s = load_schema(family)
    allowed = {p.line for p in s.effort.points}
    for effort in range(0, 101):
        r = resolve_effort(s, effort, model_cfg=_mcfg())
        if r.native:
            assert r.line == s.effort.range.render(effort)
        else:
            assert r.line in allowed, (family, effort, r.line)
    for name in LEGACY_NAMES:
        r = resolve_effort(s, name, model_cfg=_mcfg())
        assert r.line in allowed or r.native, (family, name)
        # the old failure: a name with no entry rendered AS the name
        if name not in allowed:
            assert r.line != name, (family, name)


def test_junk_never_reaches_a_render():
    r = FormatRenderer(load_schema("harmony"))
    for bad in ("ultra", "xhigh-ish", 101, -5):
        with pytest.raises(ValueError):
            r.render_system(persona="P", effort=bad)
        with pytest.raises(ValueError):
            r.render_generation_prompt(bad)


# ── every family declares its points ───────────────────────────────────


@pytest.mark.parametrize("family", available_families())
def test_every_family_declares_an_effort_block_and_no_retired_field(family):
    """Wave 2 (2026-12-04) converted the last families; the transition shim
    that derived points from reasoning.levels + thinking.gate_levels is gone,
    so a family's yaml IS its points."""
    import yaml

    from formats.registry import _FORMATS_DIR

    raw = yaml.safe_load((_FORMATS_DIR / f"{family}.yaml").read_text())
    assert "effort" in raw, family
    assert "reasoning" not in raw, family
    assert "gate_levels" not in raw.get("thinking", {}), family
    assert "reasoning_default" not in raw.get("system_block", {}), family
    s = load_schema(family)
    assert not hasattr(s, "reasoning") and not hasattr(s.thinking, "gate_levels")


def test_reference_family_points_match_the_design_table():
    pts = lambda f: [(p.at, p.think, p.line) for p in load_schema(f).effort.points]
    assert pts("gemma") == [(0, False, "  "), (100, True, "<|think|>")]
    assert pts("harmony") == [
        (10, True, "low"),
        (50, True, "medium"),
        (100, True, "high"),
    ]
    d = load_schema("deepseek41").effort
    assert pts("deepseek41") == [(0, False, "")]
    assert (d.range.lo, d.range.hi, d.range.think) == (1, 100, True)


# Wave 2's placements (dev/effort_line/questions/formats.md has the MAP entry
# for each one that is not the design's default table). Lines are pinned in
# full where short; the long prose lines by their opening words (the golden
# template tests pin those bytes).
_QWEN38_LOW = "Reasoning effort is set to low."
_QWEN38_XHIGH = "Reasoning effort is set to xhigh."
_DS4_HIGH = "Reasoning Effort: Absolute maximum with no shortcuts permitted."
_DS4_MAX = "Reasoning Effort: Beyond maximum"

_WAVE2_POINTS = {
    # binary: 0 off / 100 on, no reasoning slot (lines empty)
    "glm4": [(0, False, ""), (100, True, "")],
    "laguna": [(0, False, ""), (100, True, "")],
    "mimo2": [(0, False, ""), (100, True, "")],
    "nemotron": [(0, False, ""), (100, True, "")],
    "qwen": [(0, False, ""), (100, True, "")],
    # step-3.7: the measured omit-the-opener off state + low/medium/high
    "chatml": [
        (0, False, "low"),
        (10, True, "low"),
        (50, True, "medium"),
        (100, True, "high"),
    ],
    # off, then DeepSeek's own high (75) and max (100) paragraphs
    "deepseek4": [(0, False, ""), (75, True, _DS4_HIGH), (100, True, _DS4_MAX)],
    # each setting by its own name
    "hunyuan3": [(0, False, "no_think"), (10, True, "low"), (100, True, "high")],
    # the card's four strengths, padded; no off setting
    "muse-glimmer": [
        (10, True, "low  "),
        (50, True, "medium  "),
        (75, True, "high  "),
        (100, True, "xhigh"),
    ],
    # one setting each
    "olmo": [(100, True, "")],
    "paddleocr": [(0, False, "")],
    # the operator's "0||10||50||75||100": off, low, medium->low, high->xhigh
    "qwen38": [
        (0, False, ""),
        (10, True, _QWEN38_LOW),
        (50, True, _QWEN38_LOW),
        (75, True, _QWEN38_XHIGH),
        (100, True, _QWEN38_XHIGH),
    ],
    # none|high, the old medium collapse kept; think everywhere (head-borne)
    "tekken": [(0, True, "none"), (50, True, "none"), (100, True, "high")],
    # GLM-5.3-Flash (2026-12-06): the template's Low / High / Max; no off form
    "glm5": [
        (10, True, "Reasoning Effort: Low"),
        (75, True, "Reasoning Effort: High"),
        (100, True, "Reasoning Effort: Max"),
    ],
    # The Mac's three families, placed on the line at the 2026-12-07 sync from
    # their level maps (none 0, low 10, medium 50, high 75, xhigh 100).
    # Recursive Flint: a gate, no reasoning slot
    "flint": [(0, False, ""), (100, True, "")],
    # Inkling 2: the template's own effort number; 0 is its minimum and the
    # off form (an empty reasoning message, the answer opened after it)
    "inkling": [
        (0, False, "0"),
        (10, True, "0.2"),
        (50, True, "0.7"),
        (75, True, "0.9"),
        (100, True, "0.99"),
    ],
    # Qwen 4: off / low / high / xhigh sentences; medium reads high, high xhigh
    "qwen4": [
        (0, False, "Reasoning effort is set to off."),
        (10, True, "Reasoning effort is set to low."),
        (50, True, "Reasoning effort is set to high."),
        (75, True, "Reasoning effort is set to xhigh."),
        (100, True, "Reasoning effort is set to xhigh."),
    ],
}


@pytest.mark.parametrize("family", sorted(_WAVE2_POINTS))
def test_wave2_family_points(family):
    got = load_schema(family).effort.points
    want = _WAVE2_POINTS[family]
    assert [(p.at, p.think) for p in got] == [(a, t) for a, t, _ in want], family
    for p, (_, _, line) in zip(got, want):
        assert p.line == line or (len(line) > 25 and p.line.startswith(line)), (
            family,
            p.at,
            p.line[:60],
        )
    assert load_schema(family).effort.range is None


def test_every_family_is_pinned_somewhere():
    assert set(available_families()) == set(_WAVE2_POINTS) | {
        "deepseek41",
        "gemma",
        "harmony",
    }


# What each family's OLD level rendered (its reasoning.levels text and its
# gate), and the effort that corresponds to it now. This replaces the
# transition shim's compatibility test: every old level still renders its
# old line and gate, at the effort a caller now asks for. (olmo / paddleocr
# had identity maps that rendered nowhere — no slot — so only `think` is
# compared there, and paddleocr has no tags for `think` to reach.)
_OLD_LEVELS = {
    "glm4": {"low": (0, False), "medium": (100, True), "high": (100, True)},
    "laguna": {"low": (0, False), "medium": (100, True), "high": (100, True)},
    "mimo2": {"low": (0, False), "medium": (100, True), "high": (100, True)},
    "nemotron": {"low": (0, False), "medium": (100, True), "high": (100, True)},
    "qwen": {"low": (0, False), "medium": (100, True), "high": (100, True)},
    "chatml": {
        "low": (10, True, "low"),
        "medium": (50, True, "medium"),
        "high": (100, True, "high"),
    },
    "deepseek4": {
        "low": (0, False, ""),
        "medium": (75, True, _DS4_HIGH),
        "high": (100, True, _DS4_MAX),
    },
    "hunyuan3": {
        "low": (0, False, "no_think"),
        "medium": (10, True, "low"),
        "high": (100, True, "high"),
    },
    "muse-glimmer": {
        "low": (10, True, "low  "),
        "medium": (50, True, "medium  "),
        "high": (75, True, "high  "),
        "xhigh": (100, True, "xhigh"),
    },
    "olmo": {"low": (100, True), "medium": (100, True), "high": (100, True)},
    "qwen38": {
        "low": (10, True, _QWEN38_LOW),
        "medium": (50, True, _QWEN38_LOW),
        "high": (75, True, _QWEN38_XHIGH),
        "xhigh": (100, True, _QWEN38_XHIGH),
    },
    "tekken": {
        "low": (0, True, "none"),
        "medium": (50, True, "none"),
        "high": (100, True, "high"),
    },
}


@pytest.mark.parametrize("family", sorted(_OLD_LEVELS))
def test_old_levels_render_as_before_at_their_efforts(family):
    s = load_schema(family)
    for level, want in _OLD_LEVELS[family].items():
        r = resolve_effort(s, want[0], model_cfg=_mcfg())
        assert (r.at, r.think) == want[:2], (family, level)
        if len(want) == 3:
            line = want[2]
            assert r.line == line or (len(line) > 25 and r.line.startswith(line)), (
                family,
                level,
                r.line[:60],
            )


# ── schema validation ──────────────────────────────────────────────────


def test_the_retired_level_fields_are_refused():
    """reasoning.levels, thinking.gate_levels and system_block.
    reasoning_default were retired with the shim (2026-12-04): a yaml that
    still carries one is refused by name, with or without an effort block,
    rather than read as live while doing nothing."""
    with pytest.raises(Exception, match="reasoning.levels"):
        _probe_schema(reasoning={"levels": {"low": "x"}})
    with pytest.raises(Exception, match="gate_levels"):
        _probe_schema(thinking={"gate_levels": ["high"]})
    raw_sb = {
        "template": "{persona}",
        "reasoning_default": "medium",
    }
    with pytest.raises(Exception, match="reasoning_default"):
        _probe_schema(system_block=raw_sb)


def test_an_effort_block_is_required():
    with pytest.raises(Exception):
        _probe_schema(effort=None)


def test_effort_spec_validation():
    with pytest.raises(Exception):
        EffortSpec(points=[])
    with pytest.raises(Exception):
        EffortSpec(points=[{"at": 5, "think": True}, {"at": 5, "think": False}])
    with pytest.raises(Exception):  # a point the range would shadow
        EffortSpec(
            points=[{"at": 50, "think": True}],
            range={"lo": 1, "hi": 100, "think": True, "line": "{effort}"},
        )
    with pytest.raises(Exception):
        EffortSpec(
            points=[{"at": 0, "think": False}],
            range={"lo": 60, "hi": 40, "think": True, "line": "{effort}"},
        )
    s = EffortSpec(points=[{"at": 90, "think": True}, {"at": 0, "think": False}])
    assert [p.at for p in s.points] == [0, 90] and (s.bottom, s.top) == (0, 90)


# ── the session strip decision ─────────────────────────────────────────


def test_strip_follows_the_turns_resolved_point():
    from core.session_manager import _strip_think_on

    cfg = SimpleNamespace(model=_mcfg())
    assert _strip_think_on(True, cfg) is True
    assert _strip_think_on(False, cfg) is False  # a gate-closed turn
    # before any turn rendered, the policy decides (as it did alone)
    assert _strip_think_on(None, cfg) is True
    assert _strip_think_on(None, SimpleNamespace(model=_mcfg(thinking="off"))) is False


# ── the API ────────────────────────────────────────────────────────────


def test_every_reasoning_request_type_carries_effort_and_its_alias():
    import api.graphql_api as gql

    for cls in (gql.CompletionRequest, gql.SessionTurnRequest):
        req = cls(
            **{
                "prompt": "p",
                **({"session_id": "s"} if "Session" in cls.__name__ else {}),
            }
        )
        assert req.effort is None and req.reasoning is None
    v = gql.VisionCompletionRequest(prompt="p", images=[])
    assert v.effort is None and v.reasoning is None
    for resp in (gql.CompletionResponse, gql.RawCompletionResponse):
        fields = resp.__annotations__
        assert "requested_effort" in fields and "effort_point" in fields
    assert "effort_point" in gql.VisionCompletionResponse.__annotations__


def test_request_effort_validation_at_the_api():
    import api.graphql_api as gql

    req = gql.CompletionRequest(prompt="p", effort=37, reasoning="high")
    assert gql._request_effort(req) == 37
    assert gql._request_effort(gql.CompletionRequest(prompt="p", reasoning="low")) == 10
    assert gql._request_effort(gql.CompletionRequest(prompt="p", reasoning="80")) == 80
    for bad in (dict(effort=101), dict(effort=-1), dict(reasoning="ultra")):
        with pytest.raises(ValueError):
            gql._request_effort(gql.CompletionRequest(prompt="p", **bad))


@pytest.mark.asyncio
async def test_completion_forwards_effort_and_reports_the_served_point(
    installed_config, monkeypatch
):
    import api.graphql_api as gql
    from core.inference import CompletionOutcome

    seen = {}

    async def fake_run_completion(**kwargs):
        seen.update(kwargs)
        return CompletionOutcome(
            text="hi",
            tokens_generated=1,
            requested_effort=kwargs.get("effort"),
            effort_point=100,
        )

    async def no_remote(request):
        return None

    monkeypatch.setattr(gql, "run_completion", fake_run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", no_remote)
    resp = await gql.Query().completion(
        request=gql.CompletionRequest(prompt="p", reasoning="high")
    )
    assert seen["effort"] == 75 and "reasoning" not in seen
    assert (resp.requested_effort, resp.effort_point) == (75, 100)


def test_effort_report_resolves_the_served_point(installed_config):
    from core.inference import _effort_report

    # installed_config is harmony with no default_effort
    assert _effort_report(75) == (75, 100)
    assert _effort_report(None) == (None, 10)
