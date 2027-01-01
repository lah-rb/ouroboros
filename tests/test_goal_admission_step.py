"""agent/goal_admission: what the step is shown (view.py) and its two turns (step.py).

No model: the effects answer from a list.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from agent.effects.protocol import FailureKind, InferenceResult
from agent.goal_admission import contract, step, view
from agent.goal_admission.contract import Cause, New, Same
from agent.goal_admission.proposal import nameable
from agent.goal_admission.step import AdmissionFailed, EndpointFailed, Turn
from agent.goal_factory import functional_goal, structural_goal
from agent.goal_wording import headline
from agent.loader import PromptRenderer
from agent.paths import prompts_dir
from agent.persistence.models import (
    AddedCriterion,
    DirectiveReport,
    GoalRecord,
    Proposal,
)

SESSION = """\
[Turn 0] (shell_command)
  > python convert.py
Units ready.
[Turn 1] (send_input)
  > convert 5 mi km
8.05
[Turn 2] (send_input)

8.05
[Turn 3] (send_input)
  > Convert  2 kg lb
4.41
"""


def goal(text="`convert` prints the unit", origin="design", **kw):
    g = functional_goal(description=text, origin=origin, finding_signature="s", **kw)
    g.status = "complete"
    return g


def proposal(**kw):
    base = dict(
        description="the answer states the rate",
        type="functional",
        origin="polish_gate",
        signature="polish:rate",
        at="2026-01-01T00:00:00+00:00",
        round=4,
        pass_criteria="The user types `convert 5 mi km`, then `rates`.",
    )
    return Proposal(**{**base, **kw})


# ── the view ──────────────────────────────────────────────────────────


def test_every_goal_is_listed_with_its_id_status_and_wording():
    fixed = functional_goal(
        description="`rates` prints nothing",
        origin="quality_gate",
        finding_signature="r",
    )
    fixed.status = "complete"
    still = goal("`rates` lists every rate")
    still.status = "incomplete"
    text = view.goal_list([goal(), fixed, still])
    lines = text.splitlines()
    assert len(lines) == 3
    assert fixed.id in lines[1] and headline(fixed) in lines[1]
    assert "incomplete" in lines[2] and "incomplete" not in lines[1]


def test_goals_that_cannot_be_named_are_shown_apart():
    module = structural_goal(description="Reads units.", associated_files=["u.py"])
    ruled = goal("the answer is the bare number")
    ruled.superseded_by = "other"
    plain = goal()
    text = view.goal_list([module, plain, ruled])
    above, below = text.split(view.NOT_TO_BE_NAMED)
    assert plain.id in above and plain.id not in below
    assert module.id in below and ruled.id in below and "other" in below
    assert nameable([module, plain, ruled]) == [plain]


def test_a_candidate_is_shown_with_all_that_is_known_of_it():
    g = goal(
        origin="polish_gate",
        pass_criteria="It prints km.\n" + "long " * 2000 + "END",
        round=1,
        finding="the number stands alone",
    )
    g.acceptance_checks = [{"command": "pytest -q", "name": "unit", "required": True}]
    reports = [
        DirectiveReport(flow="interact", status="failed", summary="no unit"),
        DirectiveReport(
            flow="file_ops", status="success", summary="edited", change_spec="add it"
        ),
        DirectiveReport(flow="interact", status="success", summary="8.05 km"),
        DirectiveReport(flow="file_ops", status="failed", summary="broke"),
    ]
    text = view.candidate_details([g], {g.id: reports})
    for part in (g.id, g.pass_criteria, "round 1", g.filed.finding, "add it"):
        assert part in text
    assert "8.05 km" in text
    for part in ("no unit", "edited", "broke"):
        assert part not in text


def test_the_finding_behind_an_added_criterion_is_shown():
    g = goal(pass_criteria="It prints km.")
    g.added_criteria.append(
        AddedCriterion(
            text="The rate too.", by="polish_gate", at="t", finding="which rate?"
        )
    )
    assert "which rate?" in view.candidate_details([g], {})


def test_a_candidates_added_criteria_are_part_of_what_it_requires():
    g = goal(pass_criteria="It prints km.")
    before = view.candidate_details([g], {})
    g.added_criteria.append(
        AddedCriterion(text="The rate too.", by="polish_gate", at="t", round=3)
    )
    after = view.candidate_details([g], {})
    assert "The rate too." in after and "consumer session, round 3" in after
    assert "The rate too." not in before


def test_the_reports_still_on_the_goal_count_too():
    g = goal()
    g.reports = [DirectiveReport(flow="interact", status="success", summary="now km")]
    old = [DirectiveReport(flow="interact", status="failed", summary="no unit")]
    assert "now km" in view.candidate_details([g], {g.id: old})
    g.reopen()
    assert "now km" in view.candidate_details([g], {g.id: old}), "not archived yet"


def test_what_is_not_on_record_is_said_to_be():
    g = GoalRecord(description="made before goals said where they came from")
    text = view.candidate_details([g], {})
    assert text.count(view.NOT_ON_RECORD) >= 3


@pytest.mark.parametrize(
    "origin,round_,said",
    [
        ("polish_gate", 4, "consumer session, round 4"),
        ("directive", 4, "directive planner, from consumer session, round 4"),
        ("directive", None, "directive planner"),
        ("quality_gate", None, "quality gate of 2026-01-01 00:00"),
        ("design", None, "mission's first design"),
    ],
)
def test_who_filed_a_goal_is_said_in_words(origin, round_, said):
    assert view.made_by(origin, round_, "2026-01-01T00:00:00+00:00") == said


def test_the_commands_a_person_typed_are_read_with_their_turns():
    typed = view.typed_commands(SESSION)
    assert typed == [
        (0, "python convert.py"),
        (1, "convert 5 mi km"),
        (3, "Convert  2 kg lb"),
    ]


def test_the_evidence_says_which_quoted_commands_were_typed():
    p = proposal(
        pass_criteria="`convert 5 mi km`, `convert 2 KG lb`, `rates`, `convert <n>`",
    )
    tried = view.commands_tried(p, SESSION)
    assert tried == {
        "convert 5 mi km": [1],
        "convert 2 KG lb": [3],
        "rates": [],
        "convert <n>": [1, 3],
    }
    text = view.evidence(p, SESSION)
    assert SESSION.strip() in text, "the session is shown whole"


def test_a_probe_and_no_evidence_read_differently():
    probed = view.evidence(proposal(observed="8.05\nno unit"))
    assert "8.05\nno unit" in probed
    assert view.evidence(proposal()) != probed


def test_a_probe_is_not_said_to_have_shown_what_it_may_not_have_reached():
    """The probe's judge confirms a claim it could not disprove: on 2026-12-22 the
    evidence of a "confirmed" defect read that the run never got as far."""
    text = view.evidence(proposal(observed="never got there"))
    assert text.startswith(view.PROBED)
    assert "shown the failure" not in view.PROBED


def test_a_proposal_that_marks_no_command_is_not_said_to_be_untried():
    p = proposal(pass_criteria="The user types rates.")
    assert view.commands_tried(p, SESSION) == {}
    assert view.NO_COMMAND_MARKED in view.evidence(p, SESSION)


# ── the turns ─────────────────────────────────────────────────────────


class Effects:
    def __init__(self, *replies, window=100_000):
        self.replies = list(replies)
        self.sent: list[dict] = []
        self.window = window

    async def cache_health(self):
        return {"nCtxSeq": self.window}

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.sent.append(
            {"text": kw.get("static_prefix", "") + prompt, "config": config_overrides}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, InferenceResult):
            return reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return InferenceResult(text=text, tokens_generated=9)


async def no_reports(goal_id):
    return []


def admit(effects, goals, session=""):
    ask = step.asker(effects)
    return asyncio.run(step.admit(ask, proposal(), goals, no_reports, session))


def same(g):
    return {
        "about": "a",
        "verdict": "same",
        "goal": g.id,
        "requirement": headline(g),
        "failing": None,
    }


def test_the_model_names_the_closest_goals_and_then_decides_on_their_details():
    near = goal(pass_criteria="NEAR CRITERIA")
    far = goal("`rates` lists every rate", pass_criteria="FAR CRITERIA")
    fx = Effects({"candidates": [near.id]}, same(near))
    got = admit(fx, [near, far], SESSION)
    assert got.verdict == Same(**same(near))
    assert got.candidates == (near.id,)
    first, second = (s["text"] for s in fx.sent)
    assert headline(far) in first and "NEAR CRITERIA" not in first
    assert "NEAR CRITERIA" in second and "FAR CRITERIA" not in second
    assert SESSION.strip() in second and SESSION.strip() not in first


def test_a_verdict_may_only_name_a_goal_it_was_shown_in_full():
    near, far = goal(), goal("`rates` lists every rate")
    fx = Effects({"candidates": [near.id]}, same(far), same(near))
    assert admit(fx, [near, far]).verdict.goal == near.id
    assert far.id in fx.sent[2]["text"], "the second asking says what was wrong"
    assert len(fx.sent) == 3


BARREN = InferenceResult(
    text="", tokens_generated=0, error="x", failure=FailureKind.DEGENERATE
)
CUT = InferenceResult(text='{"candidates": ["', tokens_generated=9, truncated=True)


@pytest.mark.parametrize(
    "bad,cause",
    [
        ("no idea", Cause.NOT_JSON),
        (BARREN, Cause.DEGENERATE),
        (CUT, Cause.TRUNCATED),
        ("", Cause.EMPTY),
    ],
    ids=["prose", "degenerate", "truncated", "empty"],
)
@pytest.mark.parametrize("turn", list(Turn))
def test_two_refused_replies_are_a_failure_and_never_new(bad, cause, turn):
    g = goal()
    before = [] if turn is Turn.NOMINATE else [{"candidates": [g.id]}]
    fx = Effects(*before, bad, bad)
    with pytest.raises(AdmissionFailed) as e:
        admit(fx, [g])
    assert (e.value.turn, e.value.refusal.cause) == (turn, cause)
    assert fx.replies == []


def test_an_endpoint_that_fails_is_not_the_models_reply():
    down = InferenceResult(
        text="", tokens_generated=0, error="no", failure=FailureKind.TRANSPORT
    )
    fx = Effects(down)
    with pytest.raises(EndpointFailed):
        admit(fx, [goal()])


def test_a_mission_with_nothing_to_compare_is_not_asked_about():
    fx = Effects()
    assert isinstance(admit(fx, []).verdict, New)
    assert fx.sent == []


def test_a_prompt_the_window_cannot_hold_fails_before_it_is_sent():
    fx = Effects(window=9000)
    with pytest.raises(step.PromptTooLarge, match="9000"):
        admit(fx, [goal(f"goal {i} " + "word " * 100) for i in range(60)])
    assert fx.sent == []


def test_each_request_carries_what_makes_it_the_same_request():
    g = goal()
    fx = Effects({"candidates": [g.id]}, same(g))
    seen = []

    async def ask(request):
        seen.append(request)
        return await step.asker(fx)(request)

    asyncio.run(step.admit(ask, proposal(), [g], no_reports))
    assert [(r.turn, r.attempt) for r in seen] == [
        (Turn.NOMINATE, 1),
        (Turn.DECIDE, 1),
    ]
    assert seen[0].digest != seen[1].digest
    assert seen[0].text == fx.sent[0]["text"]


def test_the_requirement_is_checked_against_what_the_goal_asks_and_nothing_else():
    """What was changed for a goal, and how its last play-test went, are shown beside it
    and are not what it requires."""
    g = goal(pass_criteria="The answer ends in km.")
    g.acceptance_checks = [{"command": "x", "name": "the authored unit check"}]
    told = {**same(g), "requirement": "the authored unit check"}
    fx = Effects({"candidates": [g.id]}, told, same(g))
    got = admit(fx, [g])
    assert "the authored unit check" in fx.sent[1]["text"]
    (refusal,) = got.refusals
    assert refusal.cause is Cause.QUOTE_NOT_IN_GOAL and refusal.verdict == "same"


def test_a_criterion_added_to_a_goal_can_be_quoted_as_its_requirement():
    g = goal(pass_criteria="It prints km.")
    g.added_criteria.append(
        AddedCriterion(text="The rate is printed too.", by="polish_gate", at="t")
    )
    reply = {**same(g), "requirement": "The rate is printed too."}
    assert admit(Effects({"candidates": [g.id]}, reply), [g]).refusals == ()


def test_the_failure_is_quoted_from_what_was_typed_and_printed():
    g = goal()
    nomination = {"candidates": [g.id]}
    shown = {**same(g), "failing": "8.05"}
    got = admit(Effects(nomination, shown), [g], SESSION)
    assert got.verdict.failing == "8.05"
    fx = Effects(nomination, shown, shown)
    with pytest.raises(AdmissionFailed) as e:
        admit(fx, [g])
    assert [x.cause for x in e.value.refusals] == [Cause.QUOTE_NOT_IN_EVIDENCE] * 2


# ── a proposal that reports a defect ──────────────────────────────────


DEFECT = "`rates` prints every rate twice"


@pytest.mark.parametrize(
    "fields,defect",
    [
        ({"origin": "quality_gate"}, True),
        ({"origin": "polish_gate"}, True),
        ({"origin": "polish_gate", "pass_criteria": "Each once."}, False),
        ({"origin": "polish_gate", "type": "quality"}, False),
        ({"origin": "directive"}, False),
    ],
    ids=["gate", "untriaged", "triaged", "quality", "planner"],
)
def test_what_is_wanted_is_said_where_the_sentence_reports_what_is_wrong(
    fields, defect
):
    """A gate's sentence is the fault it saw. Given bare, it was taken twice for what
    the program must do, and the criteria written from it demanded the fault."""
    p = proposal(**{"description": DEFECT, "pass_criteria": "", **fields})
    text = view.wanted(p)
    assert DEFECT in text
    assert ("Wanted:" in text) is defect


def test_a_report_that_something_was_not_tried_wants_it_tried():
    p = proposal(
        origin="quality_gate",
        description="untested: `rates` was not run",
        pass_criteria="",
    )
    text = view.wanted(p)
    assert "Wanted:" in text and "untested:" not in text and "no longer" not in text


def test_the_first_turn_shows_the_proposal_as_it_was_written():
    """Which goals a defect has to be compared with does not turn on its direction."""
    g = goal()
    p = proposal(origin="quality_gate", description=DEFECT, pass_criteria="")
    first = step.nominate_request(p, [g]).text
    second = step.decide_request(p, [g], {}).text
    assert "Wanted:" not in first and "Wanted:" in second


# ── the prompts ───────────────────────────────────────────────────────

_FENCED = re.compile(r"(✅|❌)([^\n]*)\n\s*```json\n(.*?)```", re.DOTALL)
#: What the decision prompt's examples quote from, as the prompt itself gives it.
_ASKED = {
    "g-4c": "`convert 5 mi km` prints the result with its unit\n"
    "The user types `convert 5 mi km`. The answer is the number followed by km.",
    "g-9a": "`rates` lists the rates\n"
    "The user types `rates`. Every rate is printed on a line with both its units.",
}
_SEEN = "> rates\nmi km 1.609\nmi km 1.609\nkg lb 2.205"


def _template(turn) -> str:
    sections = PromptRenderer(prompts_dir()).load_template(turn.template)["sections"]
    return "\n".join(s["content"] for s in sections)


def test_the_first_prompts_examples_are_what_the_reader_takes_and_refuses():
    """The spelling of the reply cannot drift between the prompt and the schema."""
    text = _template(Turn.NOMINATE)
    shown = set(re.findall(r"\bg-\w+", text))
    marks = set()
    for mark, _, body in _FENCED.findall(text):
        marks.add(mark)
        if mark == "✅":
            contract.read_nomination(body, shown)
        else:
            with pytest.raises(contract.ReplyRefused):
                contract.read_nomination(body, shown)
    assert marks == {"✅", "❌"}


def test_the_second_prompts_examples_are_what_the_reader_takes_and_refuses():
    text = _template(Turn.DECIDE)
    spaced = " ".join(text.split())
    for asked in (*_ASKED.values(), _SEEN):
        for line in asked.splitlines():
            assert " ".join(line.split()) in spaced, "an example quotes what is shown"
    taken, refused, harmful = [], [], []
    for mark, said, body in _FENCED.findall(text):
        if mark == "❌" and "refused" in said:
            with pytest.raises(contract.ReplyRefused) as e:
                contract.read_verdict(body, _ASKED, _SEEN)
            refused.append(e.value.cause)
        else:
            (taken if mark == "✅" else harmful).append(
                contract.read_verdict(body, _ASKED, _SEEN)
            )
    assert {type(v).__name__ for v in taken} == {
        "New",
        "Same",
        "AddCriteria",
        "Reverses",
    }
    assert {v.failing is None for v in taken if isinstance(v, Same)} == {True, False}
    assert Cause.QUOTE_NOT_IN_GOAL in refused
    assert harmful, "a reply that reads and does harm is shown as one"
