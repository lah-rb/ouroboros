"""design_gate — the adversarial blueprint-coherence gate.

Pins: the grounding action (achievability filter, evidence-based over-block
guard, tighten-only union, fail-open budget), the critic step's fresh-but-
sufficient context, and the compiled flow wiring incl. the BLOCK-on-exhaustion
edge (→ failed) — the user's decision that no incoherent build ever proceeds.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.mission_actions import action_ground_design_gate_verdict
from agent.effects.mock import MockEffects
from agent.formatters import PRE_COMPUTE_FORMATTERS, format_architecture_listing
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests.conftest import REPO_ROOT
from tests.conftest import compiled_flows as _compiled


def _incoherent_arch() -> ArchitectureState:
    # The thompson blueprint: package import scheme + `python -m` from root, but
    # modules under src/ + run-from-source (no install) — unrunnable by construction.
    return ArchitectureState(
        import_scheme="package",
        run_command="python -m regex_engine.cli",
        working_directory="project root",
        modules=[
            ModuleSpec(file="src/regex_engine/cli.py", responsibility="cli entry"),
            ModuleSpec(file="src/regex_engine/parser.py", responsibility="parser"),
        ],
    )


def _coherent_arch() -> ArchitectureState:
    return ArchitectureState(
        import_scheme="flat",
        run_command="python main.py",
        working_directory="project root",
        modules=[ModuleSpec(file="main.py", responsibility="entry")],
    )


def _mission(arch) -> MissionState:
    m = MissionState(
        objective="build a regex engine with a CLI",
        status="active",
        config=MissionConfig(working_directory="/tmp/x", flow_set="code_core"),
    )
    m.architecture = arch
    return m


def _si(mission, response) -> StepInput:
    return StepInput(
        context={"mission": mission, "inference_response": response},
        params={},
        meta=FlowMeta(flow_name="design_and_plan", step_id="design_gate_ground"),
        effects=MockEffects(),
    )


def _fenced(obj) -> str:
    return "```json\n" + json.dumps(obj) + "\n```"


# ── grounding action behaviour ────────────────────────────────────────


@pytest.mark.asyncio
async def test_incoherent_verdict_grounds_persists_and_loops():
    m = _mission(_incoherent_arch())
    resp = _fenced(
        {
            "coherent": False,
            "reason": "python -m regex_engine.cli needs regex_engine at root but modules are under src/",
            "criteria": [
                "move modules from src/regex_engine/ to a top-level regex_engine/ package for python -m"
            ],
        }
    )
    out = await action_ground_design_gate_verdict(_si(m, resp))
    assert out.result["coherent"] is False
    a = m.architecture
    assert a.coherence_criteria and any(
        "src" in c.lower() for c in a.coherence_criteria
    )
    assert a.coherence_attempts == 1 and a.coherence_grounded is True
    assert any(
        n.category == "architecture_blueprint" and "rejected" in n.content
        for n in m.notes
    )


@pytest.mark.asyncio
async def test_coherent_verdict_passes_and_clears():
    m = _mission(_coherent_arch())
    resp = _fenced(
        {
            "coherent": True,
            "reason": "flat main.py at root matches python main.py",
            "criteria": [],
        }
    )
    out = await action_ground_design_gate_verdict(_si(m, resp))
    assert out.result["coherent"] is True
    assert m.architecture.coherence_criteria == []
    assert m.architecture.coherence_grounded is True


@pytest.mark.asyncio
async def test_grounding_drops_hallucinated_and_flips_when_all_hallucinated():
    # A real (blueprint-anchored) criterion survives; a hallucinated one is dropped.
    m = _mission(_incoherent_arch())
    resp = _fenced(
        {
            "coherent": False,
            "reason": "layout mismatch",
            "criteria": [
                "flatten src/ modules to root for python -m",
                "add caching to nonexistent_widget.py",
            ],
        }
    )
    out = await action_ground_design_gate_verdict(_si(m, resp))
    assert out.result["coherent"] is False
    assert m.architecture.coherence_criteria == [
        "flatten src/ modules to root for python -m"
    ]

    # ALL criteria hallucinated → no concrete incoherence survives → flip to
    # coherent (evidence-based over-block guard: never BLOCK on a vague critique).
    m2 = _mission(_incoherent_arch())
    resp2 = _fenced(
        {
            "coherent": False,
            "reason": "vague",
            "criteria": ["improve error handling in nonexistent_widget.py"],
        }
    )
    out2 = await action_ground_design_gate_verdict(_si(m2, resp2))
    assert out2.result["coherent"] is True


@pytest.mark.asyncio
async def test_unparseable_loops_then_fails_open_after_budget():
    # attempt 1: unparseable → loop (coherent False, gives the critic another pass)
    m = _mission(_incoherent_arch())
    out = await action_ground_design_gate_verdict(_si(m, "not json at all"))
    assert out.result["coherent"] is False and m.architecture.coherence_attempts == 1
    # attempt 3 (budget spent): unparseable → fail OPEN (a parse glitch must not BLOCK)
    m2 = _mission(_incoherent_arch())
    m2.architecture.coherence_attempts = 2
    out2 = await action_ground_design_gate_verdict(_si(m2, "still not json"))
    assert out2.result["coherent"] is True and m2.architecture.coherence_attempts == 3


@pytest.mark.asyncio
async def test_no_architecture_passes():
    m = MissionState(
        objective="x",
        status="active",
        config=MissionConfig(working_directory="/tmp/x", flow_set="code_core"),
    )
    out = await action_ground_design_gate_verdict(
        _si(m, _fenced({"coherent": False, "reason": "x", "criteria": ["y"]}))
    )
    assert out.result["coherent"] is True


# ── where the flow goes ───────────────────────────────────────────────
#
# Each step's compiled rules, resolved by the real rule resolver: (step, its
# result, the context, the step's attempt) -> the next step. Pins the gate's
# shape: research BEFORE a first design, every parse funnelled through the
# gate, the critic failing OPEN, and the BLOCK on budget exhaustion (-> failed,
# the user's decision that no incoherent build ever proceeds).


def _ctx(web_research=False, deep_research=False) -> dict:
    m = _mission(None)
    m.config.web_research = web_research
    m.config.deep_research = deep_research
    return {"mission": m}


_DESIGN_FLOW = {
    "the repomap goes to the route": ("build_repomap", {}, {}, 1, "design_gate_route"),
    # A first design researches the domain BEFORE designing.
    "route: first design, research on": (
        "design_gate_route",
        {"has_architecture": False},
        _ctx(web_research=True),
        1,
        "domain_research",
    ),
    "route: first design": (
        "design_gate_route",
        {"has_architecture": False},
        _ctx(),
        1,
        "design_initial",
    ),
    "route: drift": (
        "design_gate_route",
        {"has_architecture": True, "drift_detected": True, "has_tasks": True},
        _ctx(),
        1,
        "design_reconcile",
    ),
    "route: no drift": (
        "design_gate_route",
        {"has_architecture": True, "drift_detected": False, "has_tasks": True},
        _ctx(),
        1,
        "derive_goals",
    ),
    # Research ran AFTER the design gate until 2026-09-24 (a porting leftover
    # from promoting design to a full phase): the blueprint was fixed before a
    # single search and the summary reached no prompt. Every research exit now
    # leads into design_initial, never to derive_goals.
    "research: deep": (
        "domain_research",
        {},
        _ctx(deep_research=True),
        1,
        "deep_domain_research",
    ),
    "research: quick": ("domain_research", {}, _ctx(), 1, "quick_domain_research"),
    "quick research found": (
        "quick_domain_research",
        {"status": "success"},
        {},
        1,
        "save_research",
    ),
    "quick research failed": (
        "quick_domain_research",
        {"status": "failed"},
        {},
        1,
        "design_initial",
    ),
    "deep research found": (
        "deep_domain_research",
        {"status": "success"},
        {},
        1,
        "save_research",
    ),
    "deep research failed": (
        "deep_domain_research",
        {"status": "failed"},
        {},
        1,
        "design_initial",
    ),
    "research saved": ("save_research", {}, {}, 1, "design_initial"),
    # Both parse paths funnel through the gate.
    "design parsed": (
        "parse_architecture",
        {"architecture_parsed": True},
        {},
        1,
        "design_gate_facts",
    ),
    "reconcile parsed": (
        "parse_architecture_reconcile",
        {"architecture_parsed": True},
        {},
        1,
        "design_gate_facts",
    ),
    "facts go to the critic": ("design_gate_facts", {}, {}, 1, "design_gate_critique"),
    "the critic answered": (
        "design_gate_critique",
        {"tokens_generated": 900},
        {},
        1,
        "design_gate_ground",
    ),
    # An unreachable critic must not block missions: it fails OPEN.
    "the critic could not run": (
        "design_gate_critique",
        {"tokens_generated": 0},
        {},
        1,
        "derive_goals",
    ),
    "coherent": ("design_gate_ground", {"coherent": True}, {}, 1, "design_gate_pass"),
    "incoherent, attempt 2": (
        "design_gate_ground",
        {"coherent": False},
        {},
        2,
        "design_reconcile",
    ),
    "incoherent, budget spent: BLOCK": (
        "design_gate_ground",
        {"coherent": False},
        {},
        3,
        "failed",
    ),
    # The pass goes straight to goals: research already ran, before design.
    "the pass": ("design_gate_pass", {}, {}, 1, "derive_goals"),
}


@pytest.mark.parametrize("case", list(_DESIGN_FLOW))
def test_the_design_flow_routes(case):
    from agent.resolvers.rule import resolve_rule
    from tests.conftest import StubStepOutput

    step, result, context, attempt, expected = _DESIGN_FLOW[case]
    resolver = _compiled()["design_and_plan"]["steps"][step]["resolver"]
    out = resolve_rule(resolver, StubStepOutput(result), context, {"attempt": attempt})
    assert out == expected


# The route's facts come from the real drift check: the files on disk that the
# design does not name, infrastructure (manifests, READMEs, __init__) aside.
_DRIFT = {
    "a file the design does not name": (
        {"main.py": "", "extra.py": "", "pyproject.toml": ""},
        ["extra.py"],
        "design_reconcile",
    ),
    "infrastructure only": (
        {"main.py": "", "pyproject.toml": "", "README.md": ""},
        [],
        "derive_goals",
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_DRIFT))
async def test_the_drift_check_finds_files_the_design_does_not_name(case):
    from agent.actions.mission_actions import action_design_gate
    from agent.persistence.models import GoalRecord
    from agent.resolvers.rule import resolve_rule

    manifest, new_files, route = _DRIFT[case]
    m = _mission(_coherent_arch())  # names main.py
    m.goals = [GoalRecord(description="g", type="structural")]
    outs = {}
    for mode in ("route", "facts"):
        outs[mode] = await action_design_gate(
            StepInput(
                context={"mission": m, "project_manifest": manifest},
                params={"mode": mode},
                meta=FlowMeta(
                    flow_name="design_and_plan", step_id=f"design_gate_{mode}"
                ),
                effects=MockEffects(mission=m),
            )
        )
    out = outs["route"]
    assert out.result["new_files"] == new_files
    assert out.result["drift_detected"] is bool(new_files)
    # The facts pass publishes the same facts for the critic's bundle.
    assert outs["facts"].context_updates["drift_facts"] == out.result
    resolver = _compiled()["design_and_plan"]["steps"]["design_gate_route"]["resolver"]
    assert resolve_rule(resolver, out, {"mission": m}, {"attempt": 1}) == route


def test_the_design_template_renders_research_only_when_present():
    import yaml

    tpl = yaml.safe_load(
        (REPO_ROOT / "prompts/design_and_plan/design_architecture.yaml").read_text()
    )
    secs = [s for s in tpl["sections"] if "research_summary" in str(s)]
    assert len(secs) == 1 and secs[0].get("when") == "context.research_summary"


def test_critique_context_is_fresh_and_bundle_is_sufficient():
    steps = _compiled()["design_and_plan"]["steps"]
    ctx = steps["design_gate_critique"]["context"]
    declared = set(ctx.get("required", []) + ctx.get("optional", []))
    # FRESH: the design step's reasoning + repomap are NOT declared → _build_step_input strips them.
    assert "inference_response" not in declared and "repo_map_formatted" not in declared
    # SUFFICIENT (starvation guard): the rendered blueprint carries the src path + run/smoke/wd,
    # so the critic can actually see the src/-vs-`python -m` mismatch.
    listing = format_architecture_listing({"source": _incoherent_arch()}, {})
    assert (
        "src/regex_engine/cli.py" in listing and "python -m regex_engine.cli" in listing
    )
    assert "Smoke command" in listing and "Working directory" in listing
    # the new formatters are registered
    for f in (
        "format_tooling_convention",
        "format_drift_facts",
        "format_prior_rejection",
    ):
        assert f in PRE_COMPUTE_FORMATTERS


class TestBarrenGenerationRetries:
    """A degenerate abort on the FIRST inference must not kill the mission.

    THE BUG (observed 2026-07-30, tier_20260730-220500 arm 7): gemma-4-31b hit
    a run-length degeneration abort at `design_initial`. A server-side abort
    returns 0 tokens, `design_initial` had only a `true -> failed` fallback, and
    the whole arm ended one minute in with zero files written.

    The asymmetry that made it wrong is in this same flow: `design_gate_critique`
    fails OPEN on the identical condition, with a comment saying a critic that
    could not run must not BLOCK. `design_initial` cannot fail open — there is no
    architecture yet to carry forward — so the equivalent is a bounded retry.
    That a retry is sufficient was shown the same night by glm-4.7-flash, whose
    degenerate abort at a CONTENT step retried on the same prompt and completed:
    lethality was positional, not intrinsic.
    """

    _ROWS = {
        "a design was written": ({"tokens_generated": 4000}, 1, "parse_architecture"),
        # A barren generation retries the step, not ends the mission...
        "barren, attempt 1": ({"tokens_generated": 0}, 1, "design_initial"),
        "barren, attempt 2": ({"tokens_generated": 0}, 2, "design_initial"),
        # ...bounded: an unbounded self-loop would trade a dead arm for a
        # spinning one, so `failed` stays reachable.
        "barren, budget spent": ({"tokens_generated": 0}, 3, "failed"),
    }

    @pytest.mark.parametrize("case", list(_ROWS))
    def test_zero_token_generation_retries_before_failing(self, case):
        from agent.resolvers.rule import resolve_rule
        from tests.conftest import StubStepOutput

        result, attempt, expected = self._ROWS[case]
        resolver = _compiled()["design_and_plan"]["steps"]["design_initial"]["resolver"]
        out = resolve_rule(resolver, StubStepOutput(result), {}, {"attempt": attempt})
        assert out == expected


class TestTheGateVerdictReachesTheReconcile:
    """The gate names a SPECIFIC defect; the reconcile step must be told it.

    Regression for a dead channel found 2026-08-05: `design_gate_ground`
    published `design_gate_feedback` and NOTHING consumed it — not a step
    context, not a prompt template, not an action. So every reconcile
    attempt was blind to the defect it existed to fix, and a model could
    burn its whole attempt budget re-emitting the same incoherence and DNF
    at the design gate. Observed on gemma-4-26b-a4b: three attempts, the
    same run_command-vs-import-path complaint each time, zero cycles.
    """

    def test_reconcile_renders_the_feedback_in_its_prompt(self):
        """Declaring it is not enough — it has to reach the model. Pins both
        ends (the gate publishes it, the reconcile renders it), so renaming
        one side fails loudly here. That a rendered key is also declared is
        test_flow_contract's tree-wide rule."""
        steps = _compiled()["design_and_plan"]["steps"]
        assert "design_gate_feedback" in steps["design_gate_ground"]["publishes"]
        keys = steps["design_reconcile"]["prompt_template"]["context_keys"]
        assert (
            "design_gate_feedback" in keys
        ), "a declared-but-unrendered key is exactly the bug this guards"

    def test_the_prompt_template_has_a_section_for_it(self):
        """The context key is inert unless the template renders it, and the
        section must be conditional so design_initial (which gets "") does
        not emit an empty feedback heading on a first attempt."""
        import yaml

        tpl = yaml.safe_load(
            (REPO_ROOT / "prompts/design_and_plan/design_architecture.yaml").read_text()
        )
        secs = [s for s in tpl["sections"] if "design_gate_feedback" in str(s)]
        assert secs, "no section renders design_gate_feedback"
        assert any(
            s.get("when") == "context.design_gate_feedback" for s in secs
        ), "the feedback section must be conditional on the key being non-empty"
