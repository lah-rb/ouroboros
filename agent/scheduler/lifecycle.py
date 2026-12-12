"""Starting and stopping the worker pool around a mission run.

WHERE THIS LIVES AND WHY. The pool is scoped to a mission run, so it is
started and stopped around `run_agent` in mission_runner's `_run_with_drain`
— the one scope every entry point funnels through and whose `finally`
reliably runs. It must be created INSIDE the mission thread's own event
loop: that thread exists because anyio cancel scopes are task-bound, and
a pool created on the caller's loop could not be cancelled from within
the mission's.

WHY THIS IS A SEPARATE MODULE. mission_runner should not learn what a
lane is, and the pool should not learn how missions are launched. This
is the seam between them, and it is also the single place that decides
whether a given mission gets continuous workers at all.

OPT-IN BY FLOW SET. A set runs the pool when its CUE declaration says
`pooled: true` (flows/<set>/set.cue; today scraper_v3). A mission on any
other set, or on a name that is no registered set, gets no pool, no capacity
feed, no behavioural change of any kind.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, AsyncIterator, Optional

logger = logging.getLogger(__name__)


def is_pooled(flow_set: str) -> bool:
    """Does a mission on ``flow_set`` run the worker pool?"""
    from agent.flow_sets import FLOW_SETS

    spec = FLOW_SETS.get(flow_set)
    return bool(spec is not None and spec.pooled)


async def _mission_flow_set(effects) -> str:
    try:
        mission = await effects.load_mission()
        return str(getattr(getattr(mission, "config", None), "flow_set", "") or "")
    except Exception:  # noqa: BLE001 — an unreadable mission simply gets no pool
        return ""


@contextlib.asynccontextmanager
async def worker_pool_for(
    effects,
    *,
    flows_dir: str,
    max_wall_clock_s: Optional[float] = None,
    working_directory: Optional[str] = None,
) -> AsyncIterator[Any]:
    """Run continuous lane workers for the duration of a pooled mission.

    Yields the pool, or None when this mission is not pooled. A pooled
    mission without a fleet block does not start: FleetError names what to
    add (its lanes are the fleet's). Every other failure path yields None: a
    scheduler that cannot start must not stop a mission from running,
    because the controller alone is still a working pipeline — just a
    slower one.
    """
    flow_set = await _mission_flow_set(effects)
    if not is_pooled(flow_set):
        yield None
        return

    from agent.scheduler.fleet import host_models_for, lanes_for_mission

    lanes, caps = lanes_for_mission(effects)
    pool = None
    started_feed = False
    # STARTUP ONLY. The yield must sit OUTSIDE this guard: wrapping it
    # would catch whatever the mission body raises — including the
    # budget-park RuntimeError that is the normal end of a bounded run —
    # report it as a startup failure, and then yield a second time, which
    # breaks the context-manager protocol and replaces the real error with
    # "generator didn't stop after athrow()". Caught live on the first v2
    # run, where it masked a clean cycle-limit park.
    try:
        from agent.actions.registry import build_action_registry
        from agent.loop import _load_flows
        from agent.scheduler.capacity_model import CapacityModel
        from agent.scheduler.worker_pool import WorkerPool

        # The capacity feed is what makes admission real rather than a
        # guess. Without it the model degrades to width 1 — slower, never
        # broken — so a feed that will not start is not fatal.
        feed = None
        if hasattr(effects, "capacity_start"):
            effects.capacity_start()
            started_feed = True
            feed = getattr(effects, "_capacity", None)

        pool = WorkerPool(
            effects=effects,
            lanes=lanes,
            max_inflight=caps,
            capacity_model=CapacityModel(feed),
            # per-host admission for fleet hosts at liveness|full (P3)
            host_models=host_models_for(effects, lanes),
            flow_registry=_load_flows(flows_dir),
            action_registry=build_action_registry(),
            # Read off the effects rather than accepted from the caller.
            # Making the caller extract it is one more thing to get wrong,
            # and the first version of this wiring did get it wrong — it
            # passed a nonexistent attribute and silently handed the lanes
            # an empty path.
            inputs={
                "working_directory": (
                    working_directory
                    if working_directory is not None
                    else str(getattr(effects, "working_directory", "") or "")
                )
            },
            # The pool honours the run's wall clock too. The loop's budget
            # park only fires at a flow boundary, so without this a lane
            # would keep working past a budget the controller has stopped
            # respecting.
            deadline=(
                time.monotonic() + max_wall_clock_s if max_wall_clock_s else None
            ),
        )
        pool.start()
        logger.info(
            "worker pool started for %s: lanes=%s",
            flow_set,
            [ln.name for ln in pool.lanes],
        )
    except Exception:  # noqa: BLE001 — never block the mission on the pool
        logger.exception("worker pool failed to start — running controller-only")
        pool = None

    try:
        yield pool
    finally:
        if pool is not None:
            with contextlib.suppress(Exception):
                await pool.stop()
            logger.info(
                "worker pool stopped: %s",
                {
                    n: f"{s.units_done} done/{s.units_idle} idle/{s.units_failed} failed"
                    for n, s in pool.state.items()
                },
            )
        if started_feed and hasattr(effects, "capacity_stop"):
            with contextlib.suppress(Exception):
                await effects.capacity_stop()
