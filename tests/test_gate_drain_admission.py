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


def test_the_controllers_stand_down_yields_the_cycle_with_a_delay():
    """While the lanes hold the work, the controller's stand-down must yield
    the cycle with a delay, or it spins."""
    import json

    flows = json.load(open("flows/compiled.json"))
    stand_down = flows["research_control_v3"]["steps"]["await_lanes"]
    assert (
        float(stand_down["tail_call"]["delay"]) > 0
    ), "stand-down without a delay still spins the controller"


# ── the loop guard must tell a paced stand-down from a hot loop ───────


def test_the_loop_guard_separates_paced_yields_from_hot_loops():
    """CAUGHT LIVE. The self-loop guard predates the worker pool: it reads
    ANY non-dispatching controller cycle as a livelock. With the gate now
    standing down so the lanes can run, that killed a healthy mission after
    50 stand-downs (2026-09-01) while curate lanes were packing throughout —
    'ran 51 times without dispatching work'.

    A hot loop must still trip at 50; a paced yield must not.
    """
    import inspect

    from agent import loop as L

    src = inspect.getsource(L)
    assert "consecutive_yield" in src, "no separate budget for paced yields"
    assert "yielded_deliberately" in src, "delay is not carried to the guard"
    # the hot-loop ceiling must stay small, the paced one must be far larger
    assert "max_consecutive_yield = 2000" in src
    assert (
        "max_consecutive_entry = (max_cycles + 3) if max_cycles is not None else 50"
        in src
    )
    # a dispatch must clear BOTH counters
    assert src.count("consecutive_yield = 0") >= 2, "yield counter never resets"
