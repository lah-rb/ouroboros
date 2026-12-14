"""`mission message --as-goal` — live-mission goal injection via the event
pipeline.

Before this round the messaging system could only deliver advisory notes,
and notes are addressed to file-scoped readers — a scaffolding-removal
directive would surface to nobody (the flush-tripwire addressing problem
all over again). The reopen path can append goals but refuses active
missions. So the event pipeline gains a goal-bearing message: the CLI
stamps ``as_goal`` on the ``user_message`` event, and ``handle_events``
creates the goal INSIDE the running process at the cycle boundary — the
only write that survives against the process's in-memory mission state
(the CLI's direct mission.json save loses to the process's next save).
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import (
    action_handle_events,
    action_load_mission_state,
)
from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import Event, MissionConfig, MissionState
from tests.conftest import RecordingEffects, WriteCrash


def _mission() -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
    )


def _handle(mission, events):
    return asyncio.run(
        action_handle_events(
            StepInput(
                context={"mission": mission, "events": events},
                params={},
                meta=FlowMeta(flow_name="mission_control", step_id="handle_events"),
                effects=MockEffects(mission=mission),
            )
        )
    )


DIRECTIVE = "Game starts interactive-first: remove the scripted demo from main()"


def test_a_goal_message_appends_a_directive_goal_and_a_note():
    m = _mission()
    _handle(
        m,
        [Event(type="user_message", payload={"message": DIRECTIVE, "as_goal": True})],
    )
    assert len(m.goals) == 1
    g = m.goals[0]
    assert g.description == DIRECTIVE
    assert g.origin == "directive"
    assert g.type == "functional"
    assert g.status == "incomplete"
    assert g.interaction_mode == "exploratory"
    assert any(n.content == DIRECTIVE for n in m.notes)


def test_a_plain_message_stays_a_note_only():
    m = _mission()
    _handle(m, [Event(type="user_message", payload={"message": "just fyi"})])
    assert m.goals == []
    assert any(n.content == "just fyi" for n in m.notes)


def test_a_duplicate_goal_message_records_only_the_note():
    m = _mission()
    ev = Event(type="user_message", payload={"message": DIRECTIVE, "as_goal": True})
    _handle(m, [ev])
    _handle(
        m,
        [Event(type="user_message", payload={"message": DIRECTIVE, "as_goal": True})],
    )
    assert len(m.goals) == 1, "re-sending the directive must not fork the goal"


def test_a_note_that_already_carries_the_events_id_is_not_written_again():
    """`mission message` writes its own note, carrying the event's id, before
    it queues the event: applying the event adds no second note."""
    from agent.persistence.models import NoteRecord

    m = _mission()
    ev = Event(type="user_message", payload={"message": "just fyi"})
    m.notes.append(
        NoteRecord(content="just fyi", source_flow="user_message", event_id=ev.id)
    )
    _handle(m, [ev])
    assert [n.content for n in m.notes] == ["just fyi"]
    # another event with the same words is another message
    _handle(m, [Event(type="user_message", payload={"message": "just fyi"})])
    assert [n.content for n in m.notes] == ["just fyi", "just fyi"]


def test_goal_messages_coexist_with_pause_handling():
    """The goal append must not disturb the existing abort/pause contract."""
    m = _mission()
    out = _handle(
        m,
        [
            Event(type="pause", payload={}),
            Event(
                type="user_message",
                payload={"message": DIRECTIVE, "as_goal": True},
            ),
        ],
    )
    assert out.result["pause_requested"] is True
    assert m.status == "paused"
    assert len(m.goals) == 1


class TestDirectiveGoalsSweepFirst:
    """List position is dispatch priority in the functional sweep — and an
    operator-injected goal starved at the back of the list on hy3 while the
    grind it would have ended ran 100+ reports. Directive-origin goals now
    sort first (stable: everything else keeps its order)."""

    @staticmethod
    def _sweep(mission):
        from agent.actions.mission_actions import action_functional_sweep_next

        return asyncio.run(
            action_functional_sweep_next(
                StepInput(
                    context={"mission": mission},
                    params={},
                    meta=FlowMeta(flow_name="mission_control", step_id="x"),
                    effects=MockEffects(mission=mission),
                )
            )
        )

    def test_a_directive_goal_preempts_earlier_organic_goals(self):
        from agent.persistence.models import GoalRecord

        m = _mission()
        m.goals = [
            GoalRecord(
                description="organic goal that would otherwise dispatch first",
                type="functional",
                status="incomplete",
                origin="design",
                interaction_mode="exploratory",
            ),
            GoalRecord(
                description=DIRECTIVE,
                type="functional",
                status="incomplete",
                origin="directive",
                interaction_mode="exploratory",
            ),
        ]
        out = self._sweep(m)
        dc = out.context_updates["dispatch_config"]
        assert dc["goal_id"] == m.goals[1].id, (
            "the directive-origin goal must dispatch ahead of the earlier "
            "organic goal"
        )

    def test_organic_order_is_otherwise_preserved(self):
        from agent.persistence.models import GoalRecord

        m = _mission()
        m.goals = [
            GoalRecord(
                description="first organic",
                type="functional",
                status="incomplete",
                origin="design",
                interaction_mode="exploratory",
            ),
            GoalRecord(
                description="second organic",
                type="functional",
                status="incomplete",
                origin="design",
                interaction_mode="exploratory",
            ),
        ]
        out = self._sweep(m)
        assert out.context_updates["dispatch_config"]["goal_id"] == m.goals[0].id


# ── the queue is cleared only after the mission it changed is saved ────
#
# handle_events applies the queued events to the mission, saves it, and only
# then removes them from the queue. A stop between the two writes must leave
# the events to be applied again next cycle (a goal is deduplicated, a pause
# is a status), never a queue already emptied of an operator's pause or goal
# that the saved mission never received. Found by the 2026-12-13 audit: the
# queue was cleared first, so that stop lost them for good.


class _QueueRecording(RecordingEffects):
    RECORDED = ("save_mission", "ack_events")


def _queued(tmp_path) -> PersistenceManager:
    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    pm.save_mission(
        MissionState(
            objective="t",
            status="active",
            config=MissionConfig(working_directory=str(tmp_path)),
        )
    )
    pm.push_event(Event(type="pause", payload={}))
    pm.push_event(
        Event(type="user_message", payload={"message": DIRECTIVE, "as_goal": True})
    )
    return pm


async def _cycle(fx):
    loaded = await action_load_mission_state(StepInput(effects=fx))
    return await action_handle_events(
        StepInput(
            effects=fx,
            context=dict(loaded.context_updates),
            meta=FlowMeta(flow_name="mission_control", step_id="handle_events"),
        )
    )


def test_the_mission_is_saved_before_its_events_leave_the_queue(tmp_path):
    _queued(tmp_path)
    fx = _QueueRecording(LocalEffects(str(tmp_path), history_mode="off"))
    asyncio.run(_cycle(fx))
    assert fx.writes == [("save_mission", ""), ("ack_events", "")]


def test_a_stop_between_the_save_and_the_ack_applies_the_events_once_next_cycle(
    tmp_path,
):
    _queued(tmp_path)
    fx = _QueueRecording(LocalEffects(str(tmp_path), history_mode="off"), crash_at=2)
    with pytest.raises(WriteCrash):
        asyncio.run(_cycle(fx))

    after = PersistenceManager(str(tmp_path))  # the next process
    m = after.load_mission()
    assert m.status == "paused" and [g.description for g in m.goals] == [DIRECTIVE]
    assert [e.type for e in after.read_events()] == ["pause", "user_message"]

    asyncio.run(_cycle(LocalEffects(str(tmp_path), history_mode="off")))
    after = PersistenceManager(str(tmp_path))
    m = after.load_mission()
    assert m.status == "paused" and [g.description for g in m.goals] == [DIRECTIVE]
    assert [n.content for n in m.notes if n.source_flow == "user_message"] == [
        DIRECTIVE
    ], "the replayed event adds no second note"
    assert after.read_events() == []


def test_a_message_sent_while_no_agent_runs_is_one_note(tmp_path):
    """`mission message` writes the note at once and queues the event; the
    next cycle's handle_events finds the note by the event's id (the
    2026-12-13 audit: every message was recorded twice)."""
    import argparse

    import ouroboros

    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    pm.save_mission(
        MissionState(
            objective="t",
            status="active",
            config=MissionConfig(working_directory=str(tmp_path)),
        )
    )
    ouroboros.cmd_mission_message(
        argparse.Namespace(working_dir=str(tmp_path), message="fyi", as_goal=False)
    )
    asyncio.run(_cycle(LocalEffects(str(tmp_path), history_mode="off")))
    m = PersistenceManager(str(tmp_path)).load_mission()
    assert [n.content for n in m.notes if n.source_flow == "user_message"] == ["fyi"]
