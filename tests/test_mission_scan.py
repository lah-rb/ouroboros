"""The scan behind the mission table (agent/mission_scan.py): what a write does
to a field, and the reads a name hides.

The functions scanned are small stand-ins for shapes the actions use."""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from agent.mission_scan import Const, Rec, Scanner
from agent.persistence.models import GoalRecord, MissionState

GOAL = "mission.goals[]"


def _kinds(fn) -> set[tuple[str, str]]:
    return {(w.path, w.kind) for w in Scanner().scan(fn).writes if not w.fresh}


# ── what a write does ────────────────────────────────────────────────


def _counts(mission, goal):
    goal.retest_streak += 1
    goal.round_failures = int(getattr(goal, "round_failures", 0) or 0) + 1
    goal.escalation_count = max(0, goal.escalation_count - 1)
    goal.gate_failures = 0
    goal.acceptance_conflicts["water"] = goal.acceptance_conflicts.get("water", 0) + 1
    goal.creation_parked_at = len(goal.failed_attempts)


def test_a_count_goes_up_down_or_back_to_nothing():
    assert _kinds(_counts) == {
        (f"{GOAL}.retest_streak", "raise"),
        (f"{GOAL}.round_failures", "raise"),
        (f"{GOAL}.escalation_count", "lower"),
        (f"{GOAL}.gate_failures", "clear"),
        (f"{GOAL}.acceptance_conflicts", "raise"),
        (f"{GOAL}.creation_parked_at", "set"),
    }


def _lists(mission, goal):
    goal.retired_reports += goal.reports
    goal.reports = []
    goal.acceptance_checks = [c for c in goal.acceptance_checks if c]
    mission.notes = mission.notes[-20:]
    mission.goals = [GoalRecord(description="Waters the beds")]
    mission.common_cause_seen = [*mission.common_cause_seen, "dry"]
    goal.associated_files.remove("bed.py")
    goal.milestone["wet"] = True
    del goal.milestone["dry"]


def test_a_list_grows_shrinks_or_is_replaced():
    assert _kinds(_lists) == {
        (f"{GOAL}.retired_reports", "append"),
        (f"{GOAL}.reports", "clear"),
        (f"{GOAL}.acceptance_checks", "remove"),
        ("mission.notes", "remove"),
        ("mission.goals", "replace"),
        ("mission.common_cause_seen", "append"),
        (f"{GOAL}.associated_files", "remove"),
        (f"{GOAL}.milestone", "change"),
        (f"{GOAL}.milestone", "remove"),
    }


def _marks(mission, goal):
    mission.quality_verified = True
    mission.tests_verified = False
    goal.verification_evidence = ""
    goal.status = "complete"
    goal.verification_evidence, goal.capability_absent = "Look at the soil", False
    setattr(goal, "batch_triaged", True)


def test_a_value_is_told_from_taking_it_back():
    assert _kinds(_marks) == {
        ("mission.quality_verified", "set"),
        ("mission.tests_verified", "clear"),
        (f"{GOAL}.verification_evidence", "clear"),
        (f"{GOAL}.status", "set"),
        (f"{GOAL}.verification_evidence", "set"),
        (f"{GOAL}.capability_absent", "clear"),
        (f"{GOAL}.batch_triaged", "set"),
    }


async def _ops(effects):
    from agent.persistence.models import CounterIncOp, FieldSetOp, NoteAppendOp

    await effects.mission_apply(
        [
            CounterIncOp(field="polish_entries"),
            FieldSetOp(key="tests_verified", value=False),
            NoteAppendOp(entry={"content": "The bed is dry"}),
        ]
    )


def test_an_op_says_what_it_does_too():
    found = Scanner().scan(_ops).writes
    assert {(w.path, w.kind, w.op) for w in found if not w.fresh} == {
        ("mission.polish_entries", "raise", True),
        ("mission.tests_verified", "clear", True),
        ("mission.notes", "append", True),
    }


# ── reads a name hides ───────────────────────────────────────────────


def _field_of(params, namespaces):
    current = params.get("mission")
    for part in params.get("field", "").split("."):
        current = getattr(current, part)
    return current


def test_a_field_named_by_a_param_is_read():
    given = {
        "mission": frozenset({Rec(MissionState)}),
        "field": frozenset({Const("config.working_directory")}),
    }
    reads = Scanner().scan(_field_of, params=given).reads
    assert reads == {"mission.config", "mission.config.working_directory"}


def _by_rule(mission, rules):
    return [getattr(mission, rule.flag, None) for rule in rules]


@pytest.mark.parametrize("known, found", [({}, 0), ({"flag": {"tests_verified"}}, 1)])
def test_a_field_named_by_a_rule_table_is_read_when_the_table_is_given(known, found):
    scan = Scanner(names=known).scan(_by_rule)
    assert ("mission.tests_verified" in scan.reads) is bool(found)
    assert bool(scan.unseen) is not bool(found)


def _last_lost(goal):
    row = list(itertools.takewhile(lambda r: r.verdict_lost, reversed(goal.reports)))
    return row[-1].terminal_failure


def test_a_record_taken_from_a_row_is_followed():
    assert f"{GOAL}.reports[].terminal_failure" in Scanner().scan(_last_lost).reads


def _as_record(goal):
    rec = GoalRecord.model_validate(goal) if isinstance(goal, dict) else goal
    return rec.description


def test_a_record_validated_again_is_the_record():
    found = Scanner().scan(_as_record)
    assert found.reads == {f"{GOAL}.description"} and not found.unseen


def _filed_by(goal):
    filed = goal.filed and f"by {goal.filed.by}"
    return f"{filed or 'nobody'}"


def test_a_guard_hands_on_what_follows_it():
    """``record and text`` is the text: the record is not printed."""
    assert Scanner().scan(_filed_by).reads == {f"{GOAL}.filed", f"{GOAL}.filed.by"}


class Almanac:
    """Not a record: a table the code asks about one."""

    def due(self, goal):
        return bool(goal.expected_error)


def almanac() -> Almanac:
    return Almanac()


def _asks_a_table(goal):
    return almanac().due(goal)


def test_a_record_handed_to_a_method_of_another_class_is_followed():
    assert Scanner().scan(_asks_a_table).reads == {f"{GOAL}.expected_error"}


@dataclasses.dataclass(frozen=True)
class Found:
    bed: str
    goal: GoalRecord


def _find(mission):
    return Found("north", mission.goals[0])


def _writes_through_a_result(mission):
    found = _find(mission)
    found.goal.gate_failures = 1


def test_a_record_inside_a_result_object_is_followed():
    assert _kinds(_writes_through_a_result) == {(f"{GOAL}.gate_failures", "set")}


def _counts_by_a_name(mission):
    entry = mission.polish_entries + 1
    mission.polish_entries = entry
    tries = mission.refuted_claims.get("dry", 0)
    mission.refuted_claims["dry"] = tries + 1
    beds = []
    beds.append(GoalRecord(description="Waters the beds"))
    mission.goals = beds


def test_a_count_that_goes_through_a_name_is_still_one():
    assert _kinds(_counts_by_a_name) == {
        ("mission.polish_entries", "raise"),
        ("mission.refuted_claims", "raise"),
        ("mission.goals", "replace"),
    }


def _one_name_for_two_things(mission):
    texts = [str(x) for x in mission.goals[0].associated_files]
    return texts, {x.id: x.origin for x in mission.goals}


def test_a_name_inside_a_comprehension_stays_there():
    found = Scanner().scan(_one_name_for_two_things)
    assert found.reads == {
        "mission.goals",
        f"{GOAL}.associated_files",
        f"{GOAL}.id",
        f"{GOAL}.origin",
    }


def _makes_from_a_reply(mission, reply):
    mission.goals.append(GoalRecord(**reply))


def test_a_record_made_from_a_reply_may_have_every_field():
    made = {w.path for w in Scanner().scan(_makes_from_a_reply).writes if w.fresh}
    assert made == {f"{GOAL}.*"}


async def _archives(effects, mission):
    await effects.archive_overflow(mission)


def test_what_the_archive_moves_away_is_written_by_the_step_that_calls_it():
    found = _kinds(_archives)
    assert (f"{GOAL}.failed_attempts", "clear") in found
    assert (f"{GOAL}.last_escalation_attempts", "clear") in found
    assert ("mission.notes", "remove") in found
