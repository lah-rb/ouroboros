"""A diagnosis conclusion the project itself contradicts is re-asked, not
dispatched.

THE INCIDENTS (tier_20260924-191710 — FIX_LIST §16.6, §20.2).
Conclusion 83727 (goal 40ab721a) targeted `GameEngine._dispatch_command` as
a `code_fix`; engine.py never defined it, file_ops routed to add_symbol, and
a method nobody needed was written on a false premise. Conclusion 104251
(goal e042a55b) rewrote both NPCs' dialogue because
`test_npc_dialogue_hints_that_the_hollow_bishop_is_esp` "fails" — the test
passed, in every regression sweep. Both facts were one lookup away.

Now, before anything dispatches on a conclusion, the project is asked two
things, and the answers do not weigh the same (operator ruling, 2026-11-16):

  A `fix` whose target symbol its file neither defines nor mentions is told
  so once, with the file's own symbol list. That is a FACT about the file.
  A different target is a new conclusion; the SAME missing target named again
  ends the round failed, keeping what the round learned, and the sweep books
  it as an attempt so repeated rejections reach the stuck-goal escalation.

  A test the conclusion says IS FAILING is run, and when it passes the model
  is shown the command and its output once. That is a CHALLENGE: one run at
  one moment — conclusion 69442's test really had failed in the session,
  under bare `pytest`, and passes under `python -m pytest`. If the model
  stands by the claim the conclusion is accepted, and the contradiction rides
  the report to the fixer and the next diagnosis.

Re-asks go back through the budget gate: a re-ask is a lap, bounded by the
session's one engine guard, with no count of its own.

THE CORPUS IS THE CONTRACT. The first version of the cited-test check read
any failure word within 120 characters of a test name. Replayed over this
run's 95 conclusions it flagged 8 and was right about 2: the other 6 were
retest verdicts saying the test PASSES ("the regression test … passes. The
interact session failed because…"), which it would have contradicted. Three
of the eight also name the test's FILE, not a function. The eight real
sentences are the table below; every one must classify the way a reader
does. Only a test that was run and passed refutes — one that cannot be
found, resolved uniquely or run is unjudged.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.diagnosis_session_actions import (
    _cited_failing_tests,
    _resolve_cited_test,
    _stated_symbol,
    action_conclude_diagnosis,
    action_goal_search_gate,
    action_start_diagnosis_session,
    repeat_target_warning,
)
from agent.actions.mission_actions import action_functional_sweep_next
from agent.actions.reporting_actions import action_compile_directive_report
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flows, gives, reads

ENGINE = (
    "COMMAND_ALIASES = {'x': 'examine'}\n"
    "\n"
    "\n"
    "class GameEngine:\n"
    "    def _handle_combat_command(self, cmd):\n"
    "        self._announce(cmd)\n"  # called, never defined
    "        return self.combat.handle_command(cmd)\n"
    "\n"
    "    def _look(self):\n"
    "        return 'room'\n"
)
HINT_FILE = "tests/test_npc_dialogue_hints_that_the_hollow_bishop_is_esp.py"
HINT_FN = "test_hollow_bishop_dialogue_hint_mentions_second_phase_vulnerability"
DEFENSIVE_FILE = "tests/test_hollow_bishop_first_phase_is_defensive.py"
DEFENSIVE_FN = "test_hollow_bishop_first_phase_is_defensive_does_not_attack"
LIST_OUT = (
    f"./{HINT_FILE}:3:def {HINT_FN}\n"
    f"./{DEFENSIVE_FILE}:5:def {DEFENSIVE_FN}\n"
    "./tests/test_misc.py:1:def test_other\n"
)
PYTEST = "python -m pytest -q --no-header -p no:cacheprovider"


def _sh(target: str) -> str:
    return f"/bin/sh -c {PYTEST} {target}"


def _conclusion(**fields) -> str:
    body = {
        "target_file": "engine.py",
        "target_symbol": "GameEngine._handle_combat_command",
        "root_cause": "combat commands never reach the combat engine",
        "change_spec": "route use/attack to combat_engine.handle_command",
        "kind": "fix",
        "confidence": "HIGH",
        "recommended_flow": "file_ops",
    }
    body.update(fields)
    return "```json\n" + json.dumps(body) + "\n```"


def _effects(conclusion: str, *, runs: dict | None = None, list_out=LIST_OUT, **kw):
    """`runs` maps a pytest target to (rc, output)."""
    commands = {}
    if list_out is not None:
        commands["grep"] = CommandResult(
            return_code=0, stdout=list_out, stderr="", command="grep"
        )
    for target, (rc, out) in (runs or {}).items():
        commands[_sh(target)] = CommandResult(
            return_code=rc, stdout=out, stderr="", command=_sh(target)
        )
    return MockEffects(
        inference_responses=[conclusion],
        files={"engine.py": ENGINE},
        commands=commands,
        **kw,
    )


def _step(effects, inputs=None, **context) -> StepInput:
    base = {
        "diagnosis_session_id": "sess1",
        "investigation_turn": 3,
        "traced_symbols": [],
    }
    base.update(context)
    return StepInput(
        context=base,
        inputs=dict(inputs or {}),
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="conclude", attempt=1),
        effects=effects,
    )


def _injections(out) -> str:
    return "\n".join(
        str(x) for x in (out.context_updates or {}).get("session_injections") or []
    )


def _pytest_runs(effects) -> list[str]:
    return [
        c.args["command"][-1]
        for c in effects.calls_to("run_command")
        if c.args["command"][0] == "/bin/sh"
    ]


# ── 20.2: a fix on a symbol the file neither defines nor mentions ───────


@pytest.mark.asyncio
async def test_a_fix_on_a_symbol_the_file_does_not_hold_is_re_asked():
    fx = _effects(_conclusion(target_symbol="GameEngine._dispatch_command"))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("conclusion_refuted") is True
    text = _injections(out)
    assert "GameEngine._dispatch_command" in text
    assert "GameEngine._handle_combat_command" in text  # the file's own list
    assert out.context_updates["conclusion_refuted"] == [
        "engine.py:GameEngine._dispatch_command"
    ]
    # The name joins the not-in-this-project list (the trace step refuses it).
    assert out.context_updates["unresolved_symbols"] == [
        "engine.py:GameEngine._dispatch_command"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"target_symbol": "COMMAND_ALIASES"},
        {"target_symbol": "engine.py:GameEngine._look"},
        {"target_symbol": "GameEngine._look()"},
        {"target_symbol": "GameEngine._announce"},
        {"target_symbol": "GameEngine._look healing logic"},
        {"target_symbol": "GameEngine._dispatch_command", "kind": "enhancement"},
        {
            "target_symbol": "GameEngine._dispatch_command",
            "recommended_flow": "retest",
        },
    ],
    ids=[
        "defined",
        "module-constant",
        "file-qualified",
        "written-as-a-call",
        "called-but-undefined-is-a-real-fix",
        "prose-is-not-a-name",
        "enhancement-may-create",
        "retest-edits-nothing",
    ],
)
async def test_a_conclusion_the_file_supports_or_cannot_judge_is_accepted(fields):
    fx = _effects(_conclusion(**fields))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True
    assert out.context_updates["target_file"] == "engine.py"


@pytest.mark.asyncio
async def test_a_symbol_a_resolved_trace_showed_is_not_looked_up_again():
    fx = _effects(_conclusion(target_symbol="GameEngine._shown"))

    out = await action_conclude_diagnosis(
        _step(fx, traced_symbols=["engine.py:GameEngine._shown"])
    )

    assert out.result.get("concluded") is True


@pytest.mark.asyncio
async def test_a_fix_on_a_file_that_does_not_exist_is_re_asked():
    fx = _effects(_conclusion(target_file="dispatcher.py", target_symbol="dispatch"))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("conclusion_refuted") is True
    assert "dispatcher.py" in _injections(out)
    assert out.context_updates["unresolved_symbols"] == ["dispatcher.py"]
    assert out.context_updates["conclusion_refuted"] == ["dispatcher.py"]


@pytest.mark.asyncio
@pytest.mark.parametrize("symbol", ["", "dispatch", "the end of the file"])
@pytest.mark.parametrize("kind", ["fix", "code_fix", "enhancement", "module_fix", ""])
async def test_only_a_new_file_may_be_one_that_does_not_exist(kind, symbol):
    """An edit of a file that is not there became its creation, out of a
    sentence about code nobody wrote (operator, 2027-01-01)."""
    named = {"target_file": "dispatcher.py", "target_symbol": symbol}

    out = await action_conclude_diagnosis(
        _step(_effects(_conclusion(**named, kind=kind)))
    )
    assert out.result.get("conclusion_refuted") is True
    assert "`dispatcher.py` does not exist" in _injections(out)
    assert "`new_file`" in _injections(out)

    made = _effects(_conclusion(**named, kind="new_file"))
    out = await action_conclude_diagnosis(_step(made))
    assert out.result.get("concluded") is True
    assert out.context_updates["target_file"] == "dispatcher.py"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"target_file": "gone.py", "recommended_flow": "retest"},
        {"target_file": "gone.py", "recommended_flow": "project_ops"},
        {"target_file": "", "target_symbol": ""},
        {"target_file": "unknown", "target_symbol": ""},
    ],
    ids=["edits nothing", "sets the environment up", "none named", "a placeholder"],
)
async def test_a_target_no_edit_will_open_is_not_looked_for(fields):
    out = await action_conclude_diagnosis(_step(_effects(_conclusion(**fields))))
    assert out.result.get("concluded") is True


def test_the_investigation_offers_a_new_file_as_a_kind():
    from agent.loader import load_prompt_text

    said = load_prompt_text("diagnose_issue/investigate_instruction")
    assert '"kind": "<code_fix | module_fix | enhancement | new_file>"' in said


@pytest.mark.parametrize(
    "target_symbol, stated",
    [
        ("GameEngine._look", "GameEngine._look"),
        ("`GameEngine._look`", "GameEngine._look"),
        ("engine.py:GameEngine._look", "GameEngine._look"),
        ("src/engine.py:run", "run"),
        ("run()", "run"),
        ("other.py:run", ""),  # qualified by a different file: not ours to judge
        ("run_combat.player_turn healing logic", ""),
        ("", ""),
    ],
)
def test_stated_symbol_reads_the_forms_models_write(target_symbol, stated):
    assert _stated_symbol("src/engine.py", target_symbol) == stated


# ── 16.6: which citations claim a failure — the run's eight sentences ───

CORPUS = [
    # (seq, the sentence as the model wrote it, the names it claims are failing)
    (
        16776,
        "The test file tests/test_healing_items_can_be_used_during_combat.py does "
        "not exist in the project (trace returned 'file not found'), so pytest "
        "fails with a file-not-found error.",
        ["test_healing_items_can_be_used_during_combat"],
    ),
    (
        45724,
        "The boss is placed in room_hidden_reliquary, and the regression test "
        "test_hollow_bishop_final_boss_exists.py passes along with the full "
        "suite. The prior interact sessions failed simply because the player quit.",
        [],
    ),
    (
        46172,
        "The regression test test_shrieking_ghost_shriek_debuff_is_consumed_so_"
        "hollow_bishop_is_reachable passes. The interact run that 'died before "
        "the Hidden Reliquary' did not fail because the boss is unreachable.",
        [],
    ),
    (
        60280,
        "_monster_should_attack returns False when behavior contains 'defensive', "
        "and the unit test test_hollow_bishop_first_phase_is_defensive passes. "
        "The behavioral verification failed because the agent never reached the "
        "Hollow Bishop.",
        [],
    ),
    (
        64395,
        "The unit test test_hollow_bishop_first_phase_is_defensive_does_not_attack "
        "directly verifies this with a _Phase('defensive') object — it should "
        "pass. The interact session fails because the tester never got there.",
        [],
    ),
    (
        68539,
        "The focused test tests/test_hollow_bishop_first_phase_is_defensive.py "
        "asserts exactly this (behavior='defensive' -> False for turns 0-9) and "
        "passes. The repeated 'file_ops failed' rounds changed nothing.",
        [],
    ),
    (
        69442,
        "The focused test fails during collection because "
        "`tests/test_hollow_bishop_first_phase_is_defensive.py` imports the "
        "top-level module with `from combat import CombatEngine`, but pytest "
        "does not automatically place the project root on sys.path.",
        ["test_hollow_bishop_first_phase_is_defensive"],
    ),
    (
        104251,
        "A player following the hints cannot identify the boss or how to open "
        "it, and test_npc_dialogue_hints_that_the_hollow_bishop_is_esp (which "
        "asserts 'hollow bishop' appears in the rendered hint and that the hint "
        "conveys its exposed/vulnerable state) fails.",
        ["test_npc_dialogue_hints_that_the_hollow_bishop_is_esp"],
    ),
]


@pytest.mark.parametrize(
    "seq, sentence, claimed", CORPUS, ids=[str(c[0]) for c in CORPUS]
)
def test_the_runs_own_citations_classify_the_way_a_reader_does(seq, sentence, claimed):
    assert _cited_failing_tests(sentence) == claimed


@pytest.mark.parametrize(
    "sentence, claimed",
    [
        ("because test_a fails at the assert", ["test_a"]),
        ("test_a is failing on main", ["test_a"]),
        ("test_a is red; test_b does not pass either", ["test_a", "test_b"]),
        ("the failing test test_a pins it", ["test_a"]),
        ("test_a passes and test_b is green", []),
        ("test_a passes but test_b fails", []),  # whose failure? unjudged
        ("test_a would fail if the guard were removed", []),
        ("test_a fails if the weakness is ignored", []),
        ("this keeps test_a from failing", []),
        ("test_a failed before the last fix", []),  # the past is not a claim
        ("test_a does not fail any more", []),
        ("the regression test test_a asserts the hint text", []),
        # A test's own name says nothing about it.
        ("test_error_on_bad_input_fails_fast covers the guard", []),
    ],
)
def test_only_a_present_tense_failure_is_a_claim(sentence, claimed):
    assert _cited_failing_tests(sentence) == claimed


# ── 16.6: what a citation names ─────────────────────────────────────────

FUNCTIONS = {
    HINT_FN: [HINT_FILE],
    DEFENSIVE_FN: [DEFENSIVE_FILE],
    "test_other": ["tests/test_misc.py"],
    "test_twice": ["tests/a.py", "tests/b.py"],
}
STEMS = {
    "test_npc_dialogue_hints_that_the_hollow_bishop_is_esp": [HINT_FILE],
    "test_hollow_bishop_first_phase_is_defensive": [DEFENSIVE_FILE],
    "test_misc": ["tests/test_misc.py"],
}


@pytest.mark.parametrize(
    "cited, target",
    [
        (HINT_FN, f"{HINT_FILE}::{HINT_FN}"),  # a function, exactly
        ("test_npc_dialogue_hints_that_the_hollow_bishop_is_esp", HINT_FILE),  # a file
        ("test_hollow_bishop_dialogue_hint", f"{HINT_FILE}::{HINT_FN}"),  # truncated
        ("test_npc_dialogue_hints", HINT_FILE),  # a truncated file name
        # Exact file beats a function it prefixes (seq 69442).
        ("test_hollow_bishop_first_phase_is_defensive", DEFENSIVE_FILE),
        ("test_twice", ""),  # defined in two files: not unique
        ("test_hollow_bishop", ""),  # prefixes two tests: not unique
        ("test_healing_items_can_be_used_during_combat", ""),  # names nothing
    ],
)
def test_a_citation_resolves_to_a_function_a_file_or_nothing(cited, target):
    assert _resolve_cited_test(cited, FUNCTIONS, STEMS) == target


# ── 16.6: the conclude step ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_cited_failing_test_that_passes_is_challenged_with_the_run():
    """Seq 104251: cited by its truncated FILE name."""
    fx = _effects(
        _conclusion(root_cause=CORPUS[7][1]),
        runs={HINT_FILE: (0, "1 passed in 0.01s")},
    )

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("conclusion_refuted") is True
    text = _injections(out)
    assert f"$ {PYTEST} {HINT_FILE}" in text
    assert "1 passed in 0.01s" in text  # the run's own output, whole
    # How the model is told to stand by a claim the run cannot see is an
    # earned rule, watched in tests/test_earned_prompt_rules.py.
    assert out.context_updates["conclusion_refuted"] == [
        "test_npc_dialogue_hints_that_the_hollow_bishop_is_esp"
    ]
    assert out.context_updates["unresolved_symbols"] == []  # a test is not a symbol


@pytest.mark.asyncio
async def test_a_cited_test_that_really_fails_is_accepted():
    fx = _effects(
        _conclusion(root_cause=f"{HINT_FN} fails on the hint text"),
        runs={
            f"{HINT_FILE}::{HINT_FN}": (
                1,
                f"FAILED {HINT_FILE}::{HINT_FN} - AssertionError\n1 failed in 0.03s",
            )
        },
    )

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_cause",
    [
        CORPUS[0][1],  # 16776: the cited file does not exist — the model's own point
        "test_hollow_bishop fails every time",  # prefixes two tests
        "test_bishop_phase_two fails every time",  # names nothing
    ],
    ids=["missing-file-is-the-point", "ambiguous", "names-nothing"],
)
async def test_a_citation_that_names_no_test_uniquely_is_unjudged(root_cause):
    fx = _effects(_conclusion(root_cause=root_cause))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True
    assert _pytest_runs(fx) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("seq", [45724, 46172, 60280, 64395, 68539])
async def test_a_retest_verdict_that_says_the_test_passes_is_never_contradicted(seq):
    """The six false positives of the first version, as conclusions: nothing
    is run, nothing is re-asked."""
    sentence = next(c[1] for c in CORPUS if c[0] == seq)
    fx = _effects(
        _conclusion(
            root_cause=sentence,
            recommended_flow="retest",
        ),
        runs={HINT_FILE: (0, "1 passed"), DEFENSIVE_FILE: (0, "1 passed")},
    )

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True
    assert fx.calls_to("run_command") == []


@pytest.mark.asyncio
async def test_a_project_whose_tests_cannot_be_listed_is_left_unjudged():
    fx = _effects(_conclusion(root_cause=f"{HINT_FN} fails"), list_out=None)

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True


# ── a missing symbol: a fact — told once, then the same again ends the round ─

MISSING = "engine.py:GameEngine._dispatch_command"


def _mission_with_goal(**goal_fields) -> MissionState:
    fields = {
        "id": "g1",
        "description": "Hollow Bishop is vulnerable to the chalice",
        "type": "functional",
        "status": "incomplete",
        "interaction_mode": "exploratory",
        "diagnosis_traced": ["combat.py:CombatEngine.handle_command"],
    }
    fields.update(goal_fields)
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=[GoalRecord(**fields)],
    )


@pytest.mark.asyncio
async def test_the_same_missing_target_again_is_rejected_and_its_ledgers_kept():
    m = _mission_with_goal()
    fx = _effects(_conclusion(target_symbol="GameEngine._dispatch_command"), mission=m)

    out = await action_conclude_diagnosis(
        _step(
            fx,
            inputs={"goal_id": "g1"},
            conclusion_refuted=[MISSING],  # told once already
            traced_symbols=["engine.py:GameEngine._look"],
            unresolved_symbols=["engine.py:GameEngine._handle_use", MISSING],
        )
    )

    assert out.result.get("conclusion_rejected") is True
    cu = out.context_updates
    assert "GameEngine._dispatch_command" in cu["bail_reason"]
    assert cu["conclusion_rejected"] is True
    # The refuted target rides out for the attempt the sweep books.
    assert (cu["target_file"], cu["target_symbol"]) == (
        "engine.py",
        "GameEngine._dispatch_command",
    )
    goal = m.goals[0]
    assert goal.diagnosis_traced == [
        "combat.py:CombatEngine.handle_command",
        "engine.py:GameEngine._look",
    ]
    assert goal.diagnosis_unresolved == [MISSING, "engine.py:GameEngine._handle_use"]


@pytest.mark.asyncio
async def test_a_different_missing_target_is_a_new_conclusion_and_is_re_asked():
    """Told about one name, the model moved to another that is also absent:
    that is movement, not a repeat — checked afresh, shown the file again."""
    fx = _effects(_conclusion(target_symbol="GameEngine._dispatch_command"))

    out = await action_conclude_diagnosis(
        _step(fx, conclusion_refuted=["engine.py:GameEngine._handle_use"])
    )

    assert out.result.get("conclusion_refuted") is True
    assert not out.result.get("conclusion_rejected")
    assert out.context_updates["conclusion_refuted"] == [
        "engine.py:GameEngine._handle_use",
        MISSING,
    ]
    assert out.context_updates["investigation_turn"] == 4  # a re-ask is a lap


# ── a passing test: a challenge — shown once, then the model may stand by it ─

CITED = "test_npc_dialogue_hints_that_the_hollow_bishop_is_esp"


@pytest.mark.asyncio
async def test_a_model_that_stands_by_its_claim_is_accepted_with_the_contradiction():
    m = _mission_with_goal()
    fx = _effects(
        _conclusion(root_cause=CORPUS[7][1]),
        runs={HINT_FILE: (0, "1 passed in 0.01s")},
        mission=m,
    )

    out = await action_conclude_diagnosis(
        _step(fx, inputs={"goal_id": "g1"}, conclusion_refuted=[CITED])
    )

    assert out.result.get("concluded") is True
    assert not out.result.get("conclusion_refuted")
    assert _injections(out) == ""  # not shown the same run twice
    contradiction = out.context_updates["diagnosis_contradiction"]
    assert f"`{CITED}` passes when run" in contradiction
    assert f"$ {PYTEST} {HINT_FILE}" in contradiction
    assert out.context_updates["target_file"] == "engine.py"  # the conclusion stands


@pytest.mark.asyncio
async def test_only_a_citation_not_yet_shown_is_challenged():
    """Stood by one test, then cited a second that also passes: the second is
    new evidence to show; the first is not repeated."""
    two = (
        f"{CITED} fails. "
        "test_hollow_bishop_first_phase_is_defensive fails during collection."
    )
    fx = _effects(
        _conclusion(root_cause=two),
        runs={
            HINT_FILE: (0, "1 passed in 0.01s"),
            DEFENSIVE_FILE: (0, "1 passed in 0.02s"),
        },
    )

    out = await action_conclude_diagnosis(_step(fx, conclusion_refuted=[CITED]))

    assert out.result.get("conclusion_refuted") is True
    text = _injections(out)
    assert DEFENSIVE_FILE in text and HINT_FILE not in text
    assert out.context_updates["conclusion_refuted"] == [
        CITED,
        "test_hollow_bishop_first_phase_is_defensive",
    ]


# ── the report: a rejection verbatim, a contradiction carried ───────────


def _compile(effects, status: str, **ctx) -> StepInput:
    return StepInput(
        context=dict(ctx),
        params={"flow_name": "diagnose_issue", "status": status},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="compile_report"),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_a_rejection_is_the_report_verbatim_and_carries_its_target():
    reason = (
        "the conclusion named, again after being told, a target the project "
        "does not hold: `GameEngine._dispatch_command` is not defined in `engine.py`"
    )
    fx = MockEffects(inference_responses=["A re-telling of the reason."])

    out = await action_compile_directive_report(
        _compile(
            fx,
            "failed",
            bail_reason=reason,
            conclusion_rejected=True,
            target_file="engine.py",
            target_symbol="GameEngine._dispatch_command",
        )
    )

    rep = DirectiveReport(**out.context_updates["directive_report"])
    assert rep.summary == f"The diagnosis ended without a usable conclusion: {reason}"
    assert rep.conclusion_rejected is True
    assert (rep.target_file, rep.target_symbol) == (
        "engine.py",
        "GameEngine._dispatch_command",
    )
    assert fx.calls_to("run_inference") == []


@pytest.mark.asyncio
async def test_a_contradiction_the_diagnosis_stood_by_rides_the_summary():
    """The summary is what the fix directive ("Diagnosis: …") and the next
    seed's prior-attempt record carry, so the contradiction is appended to it
    verbatim, after any summarizing."""
    contradiction = f"`{CITED}` passes when run:\n$ {PYTEST} {HINT_FILE}\n1 passed"
    fx = MockEffects(inference_responses=["The hint nodes never name the Bishop."])

    out = await action_compile_directive_report(
        _compile(
            fx,
            "diagnosed",
            diagnosis={"root_cause": "the hints never name the Bishop"},
            diagnosis_contradiction=contradiction,
        )
    )

    rep = DirectiveReport(**out.context_updates["directive_report"])
    assert rep.summary.startswith("The hint nodes never name the Bishop.")
    assert rep.summary.endswith(contradiction)


# ── the sweep: a rejected round is an attempt ───────────────────────────

PLAY_TEST = "the chalice did nothing to the Bishop"
REJECTED = (
    "The diagnosis ended without a usable conclusion: the conclusion named, "
    "again after being told, a target the project does not hold"
)


def _sweep(mission) -> StepInput:
    return StepInput(
        context={"mission": mission},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
        effects=MockEffects(mission=mission),
    )


def _failed_diagnosis(rejected: bool) -> list[DirectiveReport]:
    return [
        DirectiveReport(
            flow="interact", status="failed", summary=PLAY_TEST, headline="no weakness"
        ),
        DirectiveReport(
            flow="diagnose_issue",
            status="failed",
            summary=REJECTED if rejected else "diagnosis session could not start",
            conclusion_rejected=rejected,
            target_file="engine.py" if rejected else "",
            target_symbol="GameEngine._dispatch_command" if rejected else "",
        ),
    ]


@pytest.mark.asyncio
async def test_a_rejected_conclusion_is_booked_and_re_diagnosed_from_the_play_test():
    m = _mission_with_goal(reports=_failed_diagnosis(rejected=True), retest_streak=3)
    goal = m.goals[0]

    out = await action_functional_sweep_next(_sweep(m))

    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert dc["what_happened"].startswith(PLAY_TEST)
    assert REJECTED in dc["what_happened"]
    (attempt,) = goal.failed_attempts
    assert attempt.flow == "diagnose_issue"
    assert (attempt.target_file, attempt.target_symbol) == (
        "engine.py",
        "GameEngine._dispatch_command",
    )
    assert attempt.reason == REJECTED
    assert attempt.pre_headline == "no weakness"
    assert goal.retest_streak == 3  # no code changed
    assert dc["failed_attempts_context"][-1]["flow"] == "diagnose_issue"


@pytest.mark.asyncio
async def test_a_diagnosis_that_never_started_books_nothing():
    m = _mission_with_goal(reports=_failed_diagnosis(rejected=False))

    await action_functional_sweep_next(_sweep(m))

    assert m.goals[0].failed_attempts == []


@pytest.mark.asyncio
async def test_two_rejected_rounds_reach_the_stuck_goal_escalation():
    """What booking is for: without it reject → re-diagnose cycles with
    nothing counting."""
    m = _mission_with_goal(reports=_failed_diagnosis(rejected=True))
    goal = m.goals[0]
    fx = MockEffects(mission=m)
    await action_functional_sweep_next(_sweep(m))
    goal.reports.append(_failed_diagnosis(rejected=True)[1])
    await action_functional_sweep_next(_sweep(m))
    assert len(goal.failed_attempts) == 2

    out = await action_goal_search_gate(
        StepInput(
            context={},
            inputs={"goal_id": "g1"},
            params={},
            meta=FlowMeta(flow_name="diagnose_issue", step_id="search_gate"),
            effects=fx,
        )
    )

    assert out.result["should_search"] is True
    assert "diagnose_issue on engine.py:GameEngine._dispatch_command" in (
        out.context_updates["search_brief"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flow, edited",
    [("diagnose_issue", False), ("file_ops", True)],
    ids=["rejected-conclusion", "edit"],
)
async def test_the_seed_says_no_edit_was_made_and_does_not_count_a_repeat_edit(
    flow, edited
):
    """A booked rejected conclusion edited nothing: the seed presents it so
    (the step's `prior_attempts`), and two of them are not two failed edits
    of one target. Two real edits of one target are."""
    attempt = {
        "target_file": "engine.py",
        "target_symbol": "GameEngine._dispatch_command",
        "flow": flow,
        "reason": REJECTED,
        "diagnosis_summary": "",
        "pre_headline": "no weakness",
    }
    out = await action_start_diagnosis_session(
        StepInput(
            context={
                "goal_description": "Hollow Bishop is vulnerable to the chalice",
                "error_headline": "no weakness",
                "failed_attempts_context": [attempt, dict(attempt)],
            },
            params={},
            meta=FlowMeta(flow_name="diagnose_issue", step_id="start_session"),
            effects=MockEffects(),
        )
    )

    assert (
        out.result["prior_attempts"]
        == [{"target": "engine.py:GameEngine._dispatch_command", "edited": edited}] * 2
    )
    seed = _injections(out)
    assert "engine.py:GameEngine._dispatch_command" in seed
    # Two rejections of one name are not two failed EDITS of it.
    assert (
        repeat_target_warning("engine.py:GameEngine._dispatch_command", 2) in seed
    ) is edited


# ── compiled flow graph ─────────────────────────────────────────────────


def test_the_flow_carries_the_split_end_to_end():
    steps = compiled_flows()["diagnose_issue"]["steps"]
    conclude = steps["conclude"]
    rules = conclude["resolver"]["rules"]
    where = {
        key: next(i for i, r in enumerate(rules) if key in r["condition"])
        for key in ("conclusion_rejected", "conclusion_refuted")
    }
    assert rules[where["conclusion_rejected"]]["transition"] == "end_session_failure"
    # A re-ask is a lap: it returns through the budget gate, not straight to
    # the menu, so the session's one engine guard bounds it.
    assert rules[where["conclusion_refuted"]]["transition"] == "check_budget"
    assert where["conclusion_rejected"] < where["conclusion_refuted"]
    assert {"conclusion_refuted", "unresolved_symbols"} <= reads(conclude)
    for key in (
        "conclusion_refuted",
        "conclusion_rejected",
        "bail_reason",
        "diagnosis_contradiction",
        "unresolved_symbols",
    ):
        assert key in gives(conclude), key
    failure = reads(steps["compile_report_failure"])
    for key in ("bail_reason", "conclusion_rejected", "target_file", "target_symbol"):
        assert key in failure, key
    assert (
        "diagnosis_contradiction" in steps["compile_report_done"]["context"]["optional"]
    )
