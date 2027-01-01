"""dev/goal_admission: a finished mission's added goals, put to the admission step.

The mission is a small one built here: a history repository, an archive and a turn
table in the shapes the agent writes. The endpoint is a fake; no model, no network.
"""

from __future__ import annotations

import asyncio
import json
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agent.effects.protocol import FailureKind, InferenceResult
from agent.goal_admission.step import EndpointFailed
from agent.goal_factory import functional_goal, quality_goal
from agent.persistence.models import DirectiveReport
from dev.goal_admission import replay, world
from dev.goal_admission.replay import ReplayError, Store

SESSION = """\
[Turn 0] (shell_command)
  > python convert.py
Ready.
[Turn 1] (send_input)
  > rates
Nothing.
"""


def _goal(make=functional_goal, status="incomplete", **kw):
    kw.setdefault("finding_signature", kw["description"])
    g = make(**kw)
    g.status = status
    return g


def _triage_prompt() -> str:
    return (
        "What the user reported:\n"
        "- (functional) no way to see the rate\n"
        "- (functional) the list of rates is hidden\n"
        "\n\nHow this project is built:\nconvert.py\n"
        "The person's session, as the terminal showed it — each turn is what they\n"
        "typed (after `>`) and what the program printed:\n"
        f"{SESSION}\n\n"
        "What the person said afterwards, question by question:\nQ1.\n"
    )


def _finding(description, route):
    return {"description": description, "class": "functional", "route": route}


@pytest.fixture
def mission(tmp_path):
    """Four goals: one designed, then a gate's, then a triaged one with a planner's."""
    agent = tmp_path / "work" / ".agent"
    repo = agent / "history" / "repo"
    (repo / ".agent").mkdir(parents=True)

    def git(*args, at=None):
        env = {
            "PATH": "/usr/bin:/bin",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        }
        if at:
            env |= {"GIT_COMMITTER_DATE": at, "GIT_AUTHOR_DATE": at}
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)

    def commit(hour, *goals):
        rows = [g.model_dump(mode="json") for g in goals]
        (repo / ".agent" / "mission.json").write_text(json.dumps({"goals": rows}))
        git("add", "-A")
        git("commit", "-qm", f"at {hour}", at=f"2026-01-01T{hour:02}:00:00Z")

    git("init", "-q", "-b", "history")
    design = _goal(description="converts miles", origin="design", status="complete")
    commit(1, design)
    gate = _goal(
        quality_goal, description="`rates` prints nothing", origin="quality_gate"
    )
    commit(2, design, gate)
    gate.status = "complete"
    commit(3, design, gate)
    polish = _goal(
        description="the answer states the rate",
        origin="polish_gate",
        pass_criteria="It is printed.",
    )
    directive = _goal(
        description="`rates` lists all rates\n\nPlacement: convert.py",
        origin="directive",
        pass_criteria="The user types `rates`.",
        capability_absent=True,
    )
    commit(5, design, gate, polish, directive)
    polish.status = directive.status = "complete"
    commit(6, design, gate, polish, directive)
    git("clone", "-q", "--bare", ".", str(agent / "history" / "repo.git"))

    goals = [design, gate, polish, directive]
    rows = [g.model_dump(mode="json") for g in goals]
    (agent / "mission.json").write_text(json.dumps({"id": "m1", "goals": rows}))
    archive = agent / "archive" / "goals"
    archive.mkdir(parents=True)

    def report(hour, summary, flow):
        row = DirectiveReport(flow=flow, status="success", summary=summary)
        row.timestamp = f"2026-01-01T{hour:02}:30:00+00:00"
        row.change_spec = f"spec: {summary}"
        return json.dumps({"kind": "report", **row.model_dump(mode="json")})

    (archive / f"{gate.id}.jsonl").write_text(
        "\n".join(
            [
                report(2, "rates now prints", "file_ops"),
                report(5, "LATER THAN THE CASE", "file_ops"),
            ]
        )
    )
    turns = agent / "history" / "turns" / "run=1"
    turns.mkdir(parents=True)
    findings = [
        _finding("the answer states the rate", "fix"),
        _finding("the rates can be listed", "design"),
    ]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "wall_time": "2026-01-01T04:00:00+00:00",
                    "flow": "polish_gate",
                    "step": "triage_findings",
                    "prompt_content": _triage_prompt(),
                    "response_content": json.dumps({"findings": findings}),
                }
            ]
        ),
        turns / "part.parquet",
    )
    return agent


@pytest.fixture
def reference(tmp_path, mission):
    goals = json.loads((mission / "mission.json").read_text())["goals"]
    rows = {
        "1": {"reading": "new"},
        "2": {"reading": "new"},
        "3": {"reading": "repeats", "goals": [1]},
    }
    for i, row in rows.items():
        row["id"] = goals[int(i)]["id"]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"strictness": "strict", "readings": rows}))
    return path


# ── the world as it was ───────────────────────────────────────────────


def test_each_case_sees_the_goals_as_they_stood_when_it_was_proposed(mission):
    cases = {c.index: c for c in world.load_cases(mission)}
    assert sorted(cases) == [1, 2, 3]
    assert [g.status for g in cases[1].goals] == ["complete"]
    assert [g.status for g in cases[2].goals] == ["complete", "complete"]
    # Its batch was filed one after the other: the third saw the second, still open.
    assert [g.status for g in cases[3].goals] == ["complete", "complete", "incomplete"]


def test_the_proposal_is_rebuilt_as_it_was_made(mission):
    cases = {c.index: c for c in world.load_cases(mission)}
    polish, directive = cases[2].proposal, cases[3].proposal
    assert polish.pass_criteria == "It is printed."
    assert (polish.round, directive.round, cases[1].proposal.round) == (1, 1, None)
    assert "Placement" in directive.description
    assert cases[2].session == SESSION.strip() == cases[3].session
    assert cases[1].session == ""


def test_a_goals_history_holds_nothing_that_came_later(mission):
    case = {c.index: c for c in world.load_cases(mission)}[3]
    gate, polish = case.goals[1], case.goals[2]
    assert [r.summary for r in case.archived[gate.id]] == ["rates now prints"]
    assert polish.filed.finding == "no way to see the rate"
    assert case.archived[polish.id] == ()


# ── run ───────────────────────────────────────────────────────────────


class Endpoint:
    """Names the first goal, and calls everything the same as it."""

    def __init__(self, bad=()):
        self.sent = 0
        self.bad = list(bad)

    async def cache_health(self):
        return {"nCtxSeq": 100_000}

    async def fetch_thinking(self, request_id=""):
        return "because"

    async def run_inference(self, prompt, static_prefix="", **kw):
        self.sent += 1
        if self.bad:
            reply = self.bad.pop(0)
            if isinstance(reply, InferenceResult):
                return reply
            return InferenceResult(text=reply, tokens_generated=1)
        text = static_prefix + prompt
        marker = "## The goals the project has\n- "
        if marker in text:
            body = {"candidates": [text.split(marker)[1].split()[0]]}
        else:
            head, sentence = text.split("=== GOAL ")[1].splitlines()[:2]
            body = {
                "about": "a",
                "verdict": "same",
                "goal": head.split()[0],
                "requirement": sentence,
                "failing": None,
            }
        return InferenceResult(
            text=json.dumps(body), tokens_generated=7, generated_tokens=7
        )


def _run(mission, out, client, **kw):
    cases = world.load_cases(mission)
    asyncio.run(replay.run(Store(out), client, cases, kw.pop("label", "m"), **kw))


def test_a_finished_call_is_never_made_again(mission, tmp_path):
    out, client = tmp_path / "out", Endpoint()
    _run(mission, out, client, only={1})
    assert client.sent == 2
    _run(mission, out, client)
    assert client.sent == 6
    _run(mission, out, client, concurrency=2)
    assert client.sent == 6
    saved = json.loads((out / "calls" / "001" / "decide-1.json").read_text())
    assert saved["thinking"] == "because" and saved["reply"] and saved["prompt"]


def test_an_endpoint_failure_stops_the_run_and_is_not_saved(mission, tmp_path):
    down = InferenceResult(
        text="", tokens_generated=0, error="gone", failure=FailureKind.TRANSPORT
    )
    out, client = tmp_path / "out", Endpoint(bad=[down])
    with pytest.raises(EndpointFailed):
        _run(mission, out, client)
    assert not list(out.glob("calls/*/*"))
    _run(mission, out, client)
    assert len(list(out.glob("calls/*/*"))) == 6


def test_an_endpoint_that_does_not_say_its_window_is_not_asked(mission, tmp_path):
    """Down, or not LLMVP. Its window would be a guess, and the prompts sized by it."""
    client = Endpoint()

    async def silent():
        return {}

    client.cache_health = silent
    with pytest.raises(ReplayError, match="window"):
        _run(mission, tmp_path / "out", client)
    assert client.sent == 0 and not (tmp_path / "out").exists()


def test_a_run_keeps_to_one_model_and_one_wording(mission, tmp_path):
    out = tmp_path / "out"
    _run(mission, out, Endpoint())
    with pytest.raises(ReplayError, match="label"):
        _run(mission, out, Endpoint(), label="another")
    path = out / "calls" / "001" / "nominate-1.json"
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "digest": "0"}))
    with pytest.raises(ReplayError, match="nominate-1"):
        _run(mission, out, Endpoint())


def test_the_replies_stay_out_of_the_repository():
    with pytest.raises(ReplayError, match="outside"):
        Store(replay.ROOT / "dev" / "goal_admission" / "out")


# ── show ──────────────────────────────────────────────────────────────


def test_the_agreement_and_every_disagreement_are_shown(mission, reference, tmp_path):
    out = tmp_path / "out"
    _run(mission, out, Endpoint(bad=["prose", "prose"]))
    cases = world.load_cases(mission)
    judged = asyncio.run(replay.judge(Store(out), cases, replay.Reference(reference)))
    assert [j.reading for j in judged] == ["new", "new", "repeats"]
    assert [j.given for j in judged] == ["failed", "repeats", "repeats"]
    # The third names the designed goal, and the reference the gate's.
    assert [j.agrees for j in judged] == [False, False, True]
    assert [j.same_goal for j in judged] == [None, None, False]
    text = replay.table(judged, replay.Reference(reference))
    assert "strict" in text
    assert "not_json" in text, "a failure is shown with its cause"
    assert "the answer states the rate" in text
    assert "converts miles" in text, "the goal the model named is shown"


def test_the_replies_refused_are_counted_by_verdict_and_cause(
    mission, reference, tmp_path
):
    """A reply whose quote is nowhere in the goal is asked for again; how often, and of
    which verdict, says whether the model argues a goal into what it is not."""
    out = tmp_path / "out"
    cases = world.load_cases(mission)
    first = json.dumps({"candidates": [cases[0].goals[0].id]})
    unfounded = json.dumps(
        {
            "about": "a",
            "verdict": "same",
            "goal": cases[0].goals[0].id,
            "requirement": "it prints whatever is proposed",
            "failing": None,
        }
    )
    _run(mission, out, Endpoint(bad=[first, unfounded]), only={1})
    _run(mission, out, Endpoint(bad=["prose"]), only={2})
    judged = asyncio.run(replay.judge(Store(out), cases, replay.Reference(reference)))
    assert replay.refusals(judged) == {
        ("same", "quote_not_in_goal"): [1],
        ("no verdict", "not_json"): [2],
    }
    text = replay.table(judged, replay.Reference(reference))
    line = next(x for x in text.splitlines() if "quote_not_in_goal" in x)
    assert "same" in line and "1" in line


def test_the_first_turn_of_another_run_is_used_again(mission, tmp_path):
    """Its prompt has not changed, so only the second turn is asked."""
    old, new = tmp_path / "old", tmp_path / "new"
    _run(mission, old, Endpoint())
    cases = world.load_cases(mission)
    stale = old / "calls" / "003" / "nominate-1.json"
    stale.write_text(json.dumps({**json.loads(stale.read_text()), "digest": "0"}))
    assert replay.reuse(Store(old), Store(new), cases) == (2, 1)
    client = Endpoint()
    _run(mission, new, client)
    assert client.sent == 2 + 2, "two decisions, and both turns of the stale one"


def test_a_case_not_run_yet_is_not_a_failure(mission, reference, tmp_path):
    out = tmp_path / "out"
    _run(mission, out, Endpoint(), only={1})
    cases = world.load_cases(mission)
    judged = asyncio.run(replay.judge(Store(out), cases, replay.Reference(reference)))
    assert [j.given for j in judged] == ["repeats", "not run", "not run"]


def test_a_reference_of_another_mission_is_refused(mission, reference):
    data = json.loads(reference.read_text())
    data["readings"]["2"]["id"] = "other"
    reference.write_text(json.dumps(data))
    with pytest.raises(ReplayError, match="2"):
        replay.Reference(reference).check(world.load_cases(mission))


def test_the_reference_kept_here_counts_what_its_text_says():
    kept = replay.Reference(replay.REFERENCE)
    counts = kept.counts()
    assert counts == {"new": 42, "extends": 38, "repeats": 19, "reverses": 13}
    for index, row in kept.readings.items():
        assert bool(row.goals) is (row.reading != "new")
        assert all(g < index for g in row.goals)


# ── plan ──────────────────────────────────────────────────────────────


def test_a_plan_prices_what_is_still_to_be_made(mission, reference, tmp_path):
    out = tmp_path / "out"
    cases, ref = world.load_cases(mission), replay.Reference(reference)
    price = replay.price(cases, ref, Store(out), nominate_tokens=100, decide_tokens=200)
    assert (price.calls, price.written) == (6, 900)
    assert price.read > 0
    slow, fast = price.seconds(50, 1000), price.seconds(100, 1000)
    assert slow - fast == pytest.approx(9)
    _run(mission, out, Endpoint(), only={1})
    left = replay.price(cases, ref, Store(out), nominate_tokens=100, decide_tokens=200)
    assert (left.calls, left.written) == (4, 28), "saved replies give the real length"


def test_the_command_line_plans_without_an_endpoint(mission, reference, capsys):
    args = ["plan", "--mission", str(mission), "--reference", str(reference)]
    assert replay.main([*args, "--write-tps", "60", "--write-tps", "100"]) == 0
    printed = capsys.readouterr().out
    assert "60" in printed and "100" in printed
    bad = ["plan", "--mission", str(mission / "nowhere"), "--write-tps", "60"]
    assert replay.main(bad) == 1
