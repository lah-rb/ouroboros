"""The research controller yields the event loop while the lanes hold the work.

Measured 2026-09-01: the gate asked "is the corpus covered?" over a full
backlog, reported a shortfall, `harvest_research_findings` reopened the
aspect, discovery found nothing new (its queries were exhausted), and the
gate was re-asked — 1,479 gate_fails against 96 curate rounds, both engines
idle, 2 packs in 6 hours while 1,548 papers sat ready. The controller had
taken the event loop from the lanes that could have cleared the shortfall.
These tests pin that its stand-down is paced and that the loop guard tells
a paced stand-down from a hot loop.
"""

from __future__ import annotations

import json
import types

import pytest

from agent.effects.mock import MockEffects
from agent.loop import run_agent
from tests.conftest import compiled_flow


def test_the_controllers_stand_down_yields_the_cycle_with_a_delay():
    """While the lanes hold the work, the controller's stand-down must yield
    the cycle with a delay, or it spins."""
    stand_down = compiled_flow("research_control_v3")["steps"]["await_lanes"]
    assert (
        float(stand_down["tail_call"]["delay"]) > 0
    ), "stand-down without a delay still spins the controller"


# ── the loop guard must tell a paced stand-down from a hot loop ───────


def _spinning_controller(tmp_path, delay: float) -> str:
    """A flows directory whose one flow stands down by tail-calling itself."""
    tail = {"flow": "spin", "input_map": {"mission_id": {"$ref": "input.mission_id"}}}
    if delay:
        tail["delay"] = delay
    spin = {"flow": "spin", "version": 1, "description": "stand down",
            "context_tier": "project_goal", "entry": "stand_down",
            "input": {"required": ["mission_id"], "optional": []},
            "steps": {"stand_down": {"action": "noop", "description": "stand down",
                                     "status": "waiting", "tail_call": tail}}}  # fmt: skip
    (tmp_path / "compiled.json").write_text(json.dumps({"spin": spin}))
    return str(tmp_path)


class _PausedAfter(MockEffects):
    """A mission the operator pauses after `cycles` controller cycles: the
    loop's clean drain then ends the run."""

    def __init__(self, cycles: int) -> None:
        super().__init__(mission=types.SimpleNamespace(status="active"))
        self.cycles, self.loads = cycles, 0

    async def load_mission(self):
        self.loads += 1
        mission = await super().load_mission()
        if self.loads > self.cycles:
            mission.status = "paused"
        return mission


@pytest.mark.asyncio
async def test_a_paced_stand_down_outlives_the_hot_loop_limit(tmp_path):
    """CAUGHT LIVE. The self-loop guard predates the worker pool: it read ANY
    non-dispatching controller cycle as a livelock. With the gate standing down
    so the lanes can run, that killed a healthy mission after 50 stand-downs
    (2026-09-01) while curate lanes were packing throughout: 'ran 51 times
    without dispatching work'. A stand-down that asks to sleep is not a spin."""
    fx = _PausedAfter(cycles=60)
    result = await run_agent("m", fx, flows_dir=_spinning_controller(tmp_path, 0.0001),
                             entry_flow="spin", max_cycles=None)  # fmt: skip
    assert result.status == "paused_drain" and fx.loads == 61


@pytest.mark.asyncio
async def test_a_hot_loop_still_trips_at_fifty(tmp_path):
    """The same controller with no delay is a spin: the guard stops it after 50
    cycles, long before the operator would pause it."""
    fx = _PausedAfter(cycles=60)
    with pytest.raises(RuntimeError, match="without dispatching"):
        await run_agent("m", fx, flows_dir=_spinning_controller(tmp_path, 0),
                        entry_flow="spin", max_cycles=None)  # fmt: skip
    assert fx.loads == 51
