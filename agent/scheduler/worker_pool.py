"""Continuous lane workers — the replacement for the parallel barrier.

WHAT WAS WRONG. Drains rode a `parallel` step: N branch flows gathered
under one `asyncio.gather`, so a window lasted as long as its SLOWEST
branch and every lane did exactly ONE unit of work inside it. A 26-minute
paddle batch of German dissertations meant 26 minutes in which muse ran
one curate paper and then idled. Every fix attempted from inside that
shape — bigger budgets, partial progress, smaller batches — was really an
attempt to guess how long the window would be.

WHAT THIS DOES INSTEAD. Each lane is a long-lived task that loops:

    claim a unit -> wait until it FITS -> run it -> book it -> release

There is no window and no barrier. A lane that finishes early starts its
next unit immediately; a lane with nothing to do sleeps without holding
anyone. Budgets stop being window guesses and become what they always
should have been: how much work one unit is.

PER-LANE, NOT WORK-STEALING. The lanes already have disjoint claim sets,
disjoint resources, and different starvation policies (needs-reextract
first for OCR, smallest-first for curate, relevance-first for translate).
Work-stealing solves imbalance between INTERCHANGEABLE workers; these are
not interchangeable, and a global queue would re-derive per-item what the
four existing selectors already know.

BACKPRESSURE IS THE ADMISSION GATE, and it comes from the server: a lane
waits on `CapacityModel.admit`, which reads a snapshot LLMVP pushed. When
nothing fits, the lane waits for the next capacity change — which is a
stream retiring, i.e. exactly the event that could make it fit — rather
than polling a timer.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, replace as _dc_replace
from typing import Any, Dict, List, Optional

from agent.scheduler.capacity_claim import Claim, claim_scope

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Lane:
    """One resource-bound stream of work."""

    name: str
    flow: str  # the drain flow this lane runs
    resource: (
        str  # "text_seat" | "vision_ctx" | "paddle" | "remote_vision_seat" | "network"
    )
    # Estimated KV a unit draws. Lanes whose work never touches the text
    # seats (paddle OCR, vision figure reads) declare 0 and are gated on
    # their own resource instead.
    est_kv: int = 0
    # TEXT SEATS this unit occupies. 0 for lanes served by something other
    # than the batched text pool — paddle OCR runs on its own device and
    # figure reads run on muse's separate vision contexts. Declaring 1 for
    # those refuses them whenever muse's text seats fill, which starves
    # GPU1 work on a GPU0 constraint; caught on the first mileage run,
    # where "ocr: no free seat" was refusing paddle work while paddle sat
    # idle. Those lanes are bounded by max_inflight for their own
    # resource instead.
    seats: int = 1
    # How long to wait before re-checking an empty queue. Idle lanes must
    # not spin: there is no work-arrival signal from the databank.
    idle_backoff_s: float = 20.0
    #: Does this lane size its unit against whatever is free, rather than a
    #: fixed estimate? A dynamic lane claims the pool it was admitted
    #: against and hands back what its work did not need
    #: (agent/scheduler/capacity_claim.py). For these lanes `est_kv` is the
    #: MINIMUM VIABLE UNIT — the admission gate, not the expected draw.
    dynamic_kv: bool = False
    #: Inference domain (mission config `llmvp_domains`) this lane's work
    #: runs on. "" = the mission's default server. A lane pointed at another
    #: host must ALSO declare est_kv=0/seats=0 and its own `resource`, or it
    #: will be admitted against local cells it never spends — which is
    #: exactly the no-op that routing alone produced: the tokens moved, the
    #: accounting did not, and the lane stayed throttled by a local pool it
    #: had stopped using.
    domain: str = ""
    #: Fleet host this lane runs on (agent/scheduler/fleet.py); "" for a lane
    #: built by the legacy builders. Per-host admission keys on it (P3).
    host: str = ""


# Measured N* per resource comes from the throughput sweep; until it runs
# these are the conservative shapes already proven in production.
DEFAULT_LANE_MAX_INFLIGHT: Dict[str, int] = {
    # 2 -> 5 (2026-08-22): the cap predates the 6-seat split engine; at 2
    # the curate pair saturated it and curate3 AND both translate lanes
    # sat blocked all night — the cap, not the pool, was the ceiling.
    # 5 leaves one seat for the acquire flow's catalog turns; the
    # engine's admission remains the correctness backstop.
    # 7 -> 9 (2026-09-18, operator approval): two more translate lanes. The
    # cap is a lane-admission ceiling, not a seat count — the engine's own
    # admission stays the correctness backstop, and the deliberate
    # over-subscription (nine text lanes, six seats) is what lets whichever
    # side has work win a seat instead of a static split freezing it.
    "text_seat": 9,
    # 1 -> 2 (2026-08-26 figtext campaign): the server now holds a POOL of
    # two vision contexts (vision_pool_size: 2, muse-glimmer-30b-cuda) —
    # two concurrent figure streams pipeline image-encode on the 3060
    # projector against decode on the split model. With one context this
    # cap was correct: a second request only queued at the server.
    # 4 -> 5 (2026-10-03): the local translate lane's text seat went to a
    # third table_triage lane, and the server's vision_batched_max_streams
    # rose 3 -> 4 with it.
    # 5 -> 8 (2026-10-14, dev/bench_seats_vision.py on the two 3090s): the server's vision_batched_max_streams
    # rose 4 -> 8 with VRAM flat (22.1 GB on GPU0 from 2 to 8 streams); the balancer's per-drain limits
    # (figtext 4, table_triage 3) decide how much of it runs.
    "vision_ctx": 8,  # tracks vision_batched_max_streams
    "paddle": 1,
    # The ocr lane when it is ROUTED to another fleet (llmvp_domains["ocr"]):
    # one tool subprocess, which fans its region crops out itself; the real
    # bound is the remote's vision_pool_size, and extra requests queue there.
    "remote_vision_seat": 1,
    "network": 1,
    # Remote curate seats. The mac holds 128, so this is not a seat limit.
    # An earlier value of 3 rested on a bench reading that total docs/hour
    # FELL with concurrency; re-analysis (2026-09-01) showed that arm had
    # been handed 35% larger documents, and normalised to tokens the
    # aggregate is FLAT (gpt-oss 621/621/581 tok/s, muse 176/177/184 at
    # 1/2/4). Prefill saturates the device, so concurrency buys no aggregate
    # throughput -- and costs none. It does cover the gaps where a lane is
    # booking or running gates, so every remote lane may run; a lane that
    # can never dispatch is dead weight.
    "remote_text_seat": 4,
    # The repack lane's engine (llmvp_domains["repack_remote"], the 3060 box's
    # gemma-4-12b): ONE seat (max_concurrent_requests: 1). A second stream
    # only queues there and times out as a transport fault.
    "remote_repack_seat": 1,
    # The box's TRANSLATE engine (llmvp_domains["translate_3060"],
    # qwen3.5-9b-3060): one seat, the same single-stream engine as repack.
    "box_translate_seat": 1,
    # The Mac's muse (llmvp_domains["table_triage_remote"], muse-glimmer-30b-mac):
    # one dedicated vision context there (vision_pool_size 1).
    "remote_table_triage_seat": 1,
    # translate_r on the curate_remote route: one stream (its own route's
    # `seats` sizes the in-round fan-out). Was absent -> .get(..., 1).
    "remote_translate_seat": 1,
}


@dataclass
class WorkSample:
    """One round that did work (the balancer's rates): its drain flow, the
    host and model it ran on, the units its summary reports, the seconds."""

    at: float
    lane: str
    flow: str
    host: str
    model: str
    units: float
    seconds: float


@dataclass
class LaneState:
    last_dispatch_at: float = 0.0
    units_done: int = 0  # rounds that actually moved work
    units_idle: int = 0  # rounds that found nothing to do
    units_failed: int = 0
    fast_units: int = 0  # consecutive suspiciously-quick "successes"
    inflight: int = 0
    idle_reason: str = ""  # the last decline reason logged (digits folded)


class WorkerPool:
    """Runs lanes until told to stop.

    Lifecycle is an async context manager so that a `finally` somewhere
    above cannot forget to stop it — the drain path for the mission thread
    is the only thing that reliably runs at shutdown.
    """

    def __init__(
        self,
        effects,
        lanes: List[Lane],
        *,
        capacity_model=None,
        flow_registry: Optional[dict] = None,
        action_registry: Any = None,
        inputs: Optional[dict] = None,
        max_inflight: Optional[Dict[str, int]] = None,
        deadline: Optional[float] = None,
        host_models: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.effects = effects
        self.lanes = list(lanes)
        self.model = capacity_model
        #: Per-host admission (symmetric lanes P3): fleet host -> its
        #: CapacityModel (policy liveness|full). A remote host absent here is
        #: admission "none" -- bounded by its resource cap only, as before.
        self.host_models: Dict[str, Any] = dict(host_models or {})
        self.flow_registry = flow_registry or {}
        self.action_registry = action_registry
        self.inputs = dict(inputs or {})
        self.max_inflight = dict(max_inflight or DEFAULT_LANE_MAX_INFLIGHT)
        # Each remote OCR lane is one tool run: the remote seat cap follows
        # the lane count (OUROBOROS_OCR_LANES), or extra lanes only queue.
        n_remote_ocr = sum(
            1 for ln in self.lanes if ln.resource == "remote_vision_seat"
        )
        if n_remote_ocr > self.max_inflight.get("remote_vision_seat", 1):
            self.max_inflight["remote_vision_seat"] = n_remote_ocr
        self.deadline = deadline

        self.state: Dict[str, LaneState] = {ln.name: LaneState() for ln in lanes}
        self._tasks: List[asyncio.Task] = []
        # Per-lane task and retire signal (reconcile): a lane leaves the set
        # cooperatively -- it finishes the unit in hand, then exits.
        self._lane_tasks: Dict[str, asyncio.Task] = {}
        self._retire: Dict[str, asyncio.Event] = {}
        #: every lane definition this pool has run, by name (the fleet
        #: supervisor drains a host's retiring lanes by it)
        self._all_lanes: Dict[str, Lane] = {}
        self._stopping = asyncio.Event()
        self._resource_inflight: Dict[str, int] = {}
        # Lanes refused for a full resource: resource -> {lane: first refused,
        # last asked} (see _may_dispatch).
        self._turns: Dict[str, Dict[str, List[float]]] = {}
        # Rounds that did work, for the balancer's rate book (take_work_samples)
        self._work_samples: List[WorkSample] = []
        self._last_units: Dict[str, float] = {}
        self._last_decline: Dict[str, str] = {}

        # Timing knobs as instance attributes (TESTING.md) so tests drive
        # the real loop rather than a rewritten one.
        self._admit_wait_s = 5.0
        self._stop_grace_s = 30.0
        self._report_every_s = 300.0
        # A real unit is a document, a figure batch, or a translation
        # round — none complete in under a second.
        self._min_unit_s = 1.0
        self._last_refusal = ""
        # The previous vision_phases() read: each report prints the averages
        # between two reads (agent/effects/capacity.vision_phase_brief).
        self._vision_prev: Optional[dict] = None
        self._now = time.monotonic

    # -- lifecycle -------------------------------------------------------

    async def __aenter__(self) -> "WorkerPool":
        self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    def start(self) -> None:
        self.reconcile(list(self.lanes))
        # LIVE FLEET CHANGES (symmetric lanes P5): reconcile on fleet events,
        # host model swaps, adoption of models changed outside the pool.
        if self.effects is not None:
            from agent.scheduler.fleet_supervisor import FleetSupervisor

            self.supervisor = FleetSupervisor(self)
            self._tasks.append(
                asyncio.create_task(self.supervisor.run(), name="lane:fleet")
            )
        # A pool that only reports at shutdown is unobservable for exactly
        # as long as it matters. One line per interval is enough to answer
        # "is anything moving, and what is refusing admission".
        self._tasks.append(asyncio.create_task(self._report_loop(), name="lane:stats"))

    async def _report_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                await asyncio.wait_for(
                    self._stopping.wait(), timeout=self._report_every_s
                )
                return  # stopping
            except asyncio.TimeoutError:
                pass
            try:
                snap = self._emit_report(await self._vision_brief())
                await self._emit_capacity_trace(snap)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — telemetry never kills itself
                # Unguarded, a raise here ends the reporting task while the
                # pool keeps running, and the SILENCE looks exactly like a
                # healthy quiet pool. That is the worst possible failure
                # mode for the one thing whose job is to tell us otherwise.
                logger.exception("lane report failed (continuing)")

    async def _vision_brief(self) -> str:
        """Average batched-vision requests per phase since the last report
        ("" when the server has no phase counters). WHY: muse's four vision
        streams averaged 2.7 decoding while five lanes were live; the gap was
        inside the server -- seat, encoder, install -- and only these
        counters say which (2026-10-06)."""
        feed = getattr(self.model, "_feed", None) if self.model else None
        read = getattr(feed, "vision_phases", None)
        if read is None:
            return ""
        try:
            cur = await read()
        except Exception:  # noqa: BLE001 — telemetry never stops the report
            return ""
        if cur is None:
            return ""
        prev, self._vision_prev = self._vision_prev, cur
        if prev is None:
            return ""
        from agent.effects.capacity import vision_phase_brief

        return vision_phase_brief(prev, cur)

    def _emit_report(self, vision: str = ""):
        """Log one lane/capacity line. Returns the snapshot for the tracer."""
        snap = (
            self.model._feed.snapshot() if getattr(self.model, "_feed", None) else None
        )
        hosts = (
            " | hosts "
            + ", ".join(
                f"{h}[{m._feed.link_state() if getattr(m, '_feed', None) is not None and hasattr(m._feed, 'link_state') else 'no feed'} {getattr(m, 'policy', 'full')}]"
                for h, m in sorted(self.host_models.items())
            )
            if self.host_models
            else ""
        )
        logger.info(
            "lanes %s | capacity %s%s%s | last refusal: %s",
            {
                n: f"{s.units_done}d/{s.units_idle}i/{s.units_failed}f"
                + (f" [{s.inflight} live]" if s.inflight else "")
                for n, s in self.state.items()
            },
            (
                f"free={snap.free_cells} seats={snap.seats_free}"
                f" wait={snap.waiting} src={snap.source}"
                if snap
                else "no signal (degraded)"
            ),
            f" | vision {vision}" if vision else "",
            hosts,
            self._last_refusal or "none",
        )
        return snap

    async def _emit_capacity_trace(self, snap) -> None:
        """Persist the same reading the log line shows.

        The log line answers "is anything moving" for a human watching
        live; this answers it for anyone reading the run afterwards. They
        are deliberately fed from ONE snapshot read — two reads would let
        the log and the trace disagree about the same instant, and the
        resulting "the log said seats were free" argument is unwinnable.

        Never raises: `effects` is None in unit tests and a degraded feed
        returns no snapshot at all, and neither is a reason to take down
        the reporting task (see the sibling guard in `_report_loop`).
        """
        if snap is None or self.effects is None:
            return
        emit = getattr(self.effects, "emit_trace", None)
        if emit is None:
            return
        pool = int(getattr(snap, "kv_pool_tokens", 0) or 0)
        live = int(getattr(snap, "live_occupancy", 0) or 0)
        pinned = int(getattr(snap, "pinned_occupancy", 0) or 0)
        try:
            from agent.trace import CapacitySample

            await emit(
                CapacitySample(
                    # The pool is handed a working_directory, not an id;
                    # LocalEffects already tracks the run's mission id from
                    # the first event that carried one, so borrow that
                    # rather than threading a second copy through.
                    mission_id=str(
                        self.inputs.get("mission_id")
                        or getattr(self.effects, "_traced_mission_id", "")
                        or ""
                    ),
                    cycle=-1,  # out-of-band: never 0, which is a real cycle
                    seats_total=int(getattr(snap, "seats_total", 0) or 0),
                    seats_free=int(getattr(snap, "seats_free", 0) or 0),
                    kv_pool_tokens=pool,
                    free_cells=int(getattr(snap, "free_cells", 0) or 0),
                    live_occupancy=live,
                    pinned_occupancy=pinned,
                    pool_slack=int(getattr(snap, "pool_slack", 0) or 0),
                    active_streams=int(getattr(snap, "active_streams", 0) or 0),
                    waiting=int(getattr(snap, "waiting", 0) or 0),
                    serving=bool(getattr(snap, "serving", True)),
                    source=str(getattr(snap, "source", "") or ""),
                    seq=int(getattr(snap, "seq", 0) or 0),
                    # free_cells clamps at 0, so the overshoot that idles
                    # seats is only visible as a ratio above 1.0.
                    occupancy_ratio=round((live + pinned) / pool, 4) if pool else 0.0,
                    lanes={
                        n: f"{s.units_done}d/{s.units_idle}i/{s.units_failed}f"
                        + (f"/{s.inflight} live" if s.inflight else "")
                        for n, s in self.state.items()
                    },
                    last_refusal=self._last_refusal or "",
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — telemetry never kills itself
            logger.debug("capacity trace emit skipped", exc_info=True)

    def reconcile(
        self, desired: List[Lane], caps: Optional[Dict[str, int]] = None
    ) -> Dict[str, List[str]]:
        """Make the running lane set `desired` (symmetric lanes, 2026-10-08).

        Lanes not running are started; running lanes no longer desired are
        RETIRED -- cooperatively: each finishes the unit in hand (its claims
        release in the drain's own `finally`, the same path a stop takes) and
        exits. A lane whose definition changed under the same name keeps
        running until a later reconcile finds it gone (live redefinition is
        the live-reassignment phase). Idempotent.
        """
        if caps:
            self.max_inflight.update(caps)
        want = {ln.name: ln for ln in desired}
        current = {ln.name: ln for ln in self.lanes}
        started: List[str] = []
        retired: List[str] = []
        for name, task in self._lane_tasks.items():
            if name not in want and not task.done() and not self._retire[name].is_set():
                self._retire[name].set()
                retired.append(name)
        keep = [ln for ln in self.lanes if ln.name in want]
        for ln in desired:
            task = self._lane_tasks.get(ln.name)
            if task is not None and not task.done():
                if ln.name not in current:
                    keep.append(ln)
                continue
            self.state.setdefault(ln.name, LaneState())
            self._retire[ln.name] = asyncio.Event()
            self._all_lanes[ln.name] = ln
            task = asyncio.create_task(self._run_lane(ln), name=f"lane:{ln.name}")
            self._lane_tasks[ln.name] = task
            self._tasks.append(task)
            started.append(ln.name)
            if ln.name not in {k.name for k in keep}:
                keep.append(ln)
        self.lanes = keep
        if started or retired:
            logger.info(
                "lanes reconciled: started %s; retiring %s",
                ", ".join(started) or "-",
                ", ".join(retired) or "-",
            )
        return {"started": started, "retired": retired}

    def _model_for(self, lane: Lane):
        """The capacity model that admits this lane: its fleet host's, the
        local model for a local lane, none for an unadmitted remote lane."""
        if lane.host and lane.host in self.host_models:
            return self.host_models[lane.host]
        # Unchanged for every lane on THIS machine's engine or none: network
        # lanes have always been admitted against the local model (its queue
        # depth gates them too -- a separate decision, kept out of this change).
        if lane.host in ("", "local", "network") and not lane.domain:
            return self.model
        return None

    def _retiring(self, name: str) -> bool:
        ev = self._retire.get(name)
        return bool(ev and ev.is_set())

    async def stop(self) -> None:
        """Ask lanes to finish the unit in hand, then cancel what is left.

        A unit in flight is real work with a claim held against it, so it
        gets a grace period to book. Past that the task is cancelled, and
        the drain action's own `finally` releases its claim — the same
        release path a crash would take.
        """
        self._stopping.set()
        if not self._tasks:
            return
        done, pending = await asyncio.wait(self._tasks, timeout=self._stop_grace_s)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    # -- the loop --------------------------------------------------------

    async def _run_lane(self, lane: Lane) -> None:
        """One lane, until stopped.

        THE WHOLE BODY IS GUARDED, including the idle wait. An earlier
        version guarded only the unit and left `_idle` outside, so a raise
        there killed the lane SILENTLY — the task holds a reference in
        self._tasks, so asyncio never reports the exception, and the pool
        went on looking alive with a dead lane inside it. The comment said
        "a lane never dies" while the code allowed exactly that.
        """
        st = self.state[lane.name]
        reason = "stopping"
        try:
            while not self._stopping.is_set():
                if self._retiring(lane.name):
                    reason = "retired"
                    return
                if self.deadline is not None and self._now() > self.deadline:
                    reason = "deadline"
                    return
                try:
                    ran = await self._one_unit(lane, st)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    st.units_failed += 1
                    logger.warning(
                        "lane %s: unit failed (%s: %s)",
                        lane.name,
                        type(exc).__name__,
                        str(exc)[:160],
                    )
                    ran = False
                # RATE FLOOR, independent of the work verdict. Whatever
                # `_did_work` concludes, a unit that returned in under a
                # second did not do a document's worth of work, and a lane
                # that believes otherwise burns a CPU against a broken
                # dependency. This is the backstop for a
                # classification bug rather than a substitute for one:
                # 2,864 rounds ran against a dead server before it existed.
                elapsed = self._now() - st.last_dispatch_at
                if ran and elapsed < self._min_unit_s:
                    st.fast_units += 1
                    if st.fast_units >= 3:
                        logger.warning(
                            "lane %s: %d units in under %.1fs each — treating "
                            "as a stall and backing off",
                            lane.name,
                            st.fast_units,
                            self._min_unit_s,
                        )
                        ran = False
                elif ran:
                    st.fast_units = 0

                if not ran:
                    # Nothing to do, or nothing fits. Either way, wait —
                    # and prefer waiting on the CAPACITY signal, because a
                    # stream retiring is the event that changes the answer.
                    try:
                        await self._idle(lane)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "lane %s: idle wait failed (%s) — backing off",
                            lane.name,
                            type(exc).__name__,
                        )
                        await asyncio.sleep(lane.idle_backoff_s)
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        except Exception:  # noqa: BLE001
            reason = "CRASHED"
            logger.exception("lane %s died", lane.name)
            raise
        finally:
            # A lane leaving is always worth a line: a pool with a dead
            # lane looks identical to a pool with an idle one.
            logger.info(
                "lane %s exited (%s): %dd/%di/%df",
                lane.name,
                reason,
                st.units_done,
                st.units_idle,
                st.units_failed,
            )

    async def _idle(self, lane: Lane) -> None:
        """Wait out an idle round.

        A lane that competes for THIS engine's capacity wakes early on a
        capacity change -- a stream retiring is the event that changes its
        answer. A lane whose resource is elsewhere (network, remote_*) waits its
        full backoff: on a busy muse the feed changes every 30-60 s, and waking
        on it erased that lane's backoff entirely (measured 2026-10-02: the
        recover lane re-ran every ~60 s instead of every 300 s, re-checking
        papers against Wayback and CORE several times faster than intended).
        """
        # Wake on capacity changes only for a lane whose engine's FULL
        # admission the feed drives; network lanes wait their full backoff
        # (2026-10-02: waking on the local feed re-ran recover every ~60 s
        # instead of every 300 s).
        model = self._model_for(lane)
        feed = (
            getattr(model, "_feed", None)
            if getattr(model, "policy", "full") == "full" and lane.resource != "network"
            else None
        )
        waited = None
        # Local = served by THIS machine's engine: no domain and not a network
        # lane. By resource name, translate_b's box_translate_seat (no
        # "remote_" prefix) counted as local and woke on the local feed.
        if feed is not None and hasattr(feed, "wait_for_change"):
            waited = await feed.wait_for_change(timeout=lane.idle_backoff_s)
        if waited is None:
            # a stop OR this lane's retirement ends the wait (a retired idle
            # lane must not sleep out a 600 s backoff before it leaves)
            waits = [asyncio.ensure_future(self._stopping.wait())]
            retire = self._retire.get(lane.name)
            if retire is not None:
                waits.append(asyncio.ensure_future(retire.wait()))
            try:
                await asyncio.wait(
                    waits,
                    timeout=lane.idle_backoff_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for w in waits:
                    w.cancel()

    async def _one_unit(self, lane: Lane, st: LaneState) -> bool:
        """Admit, run, book. Returns whether work actually happened."""
        if not self._may_dispatch(lane):
            return False

        token = None
        # Admission is PER HOST (_model_for, symmetric lanes P3). A lane with a
        # DOMAIN and no host model runs its tokens on another engine, so the
        # local capacity model has no jurisdiction over it -- not for cells, not for
        # seats, and not for the `waiting`/`serving` checks that admit() runs
        # BEFORE it looks at cells. Measured 2026-09-01: with est_kv=0/seats=0
        # alone, remote lanes were still refused whenever the LOCAL queue was
        # non-empty, because those early checks read the local feed. Such a
        # lane is bounded by max_inflight for its own resource, nothing else.
        model = self._model_for(lane)
        if model is not None:
            verdict = model.admit(lane.name, lane.est_kv, lane.seats)
            if not verdict.admitted:
                # Kept for the periodic report: "nothing is moving" and
                # "nothing is being ADMITTED" are different diagnoses, and
                # only the refusal reason separates them.
                self._last_refusal = f"{lane.name}: {verdict.reason}"
                logger.debug("lane %s not admitted: %s", lane.name, verdict.reason)
                return False
            claim_kv = lane.est_kv
            if lane.dynamic_kv:
                # Claim the pool we were just admitted against — the SAME
                # reading admit() used, so the next lane's admit() sees it
                # already spent rather than racing on a stale number. The
                # unit trims this as soon as it knows its real cost.
                claim_kv = max(lane.est_kv, int(verdict.free_cells or 0))
            token = model.reserve(lane.name, claim_kv, lane.seats)

        st.inflight += 1
        st.last_dispatch_at = self._now()
        self._resource_inflight[lane.resource] = (
            self._resource_inflight.get(lane.resource, 0) + 1
        )
        claim = None
        if token is not None and model is not None:
            claim = Claim(
                tokens=int(claim_kv), lane=lane.name, _model=model, _token=token
            )
        t_run = time.monotonic()
        model_at = self._host_model(lane)  # the round's model, before any swap
        try:
            with claim_scope(claim):
                result = await self._run_flow(lane)
        finally:
            st.inflight -= 1
            self._resource_inflight[lane.resource] = max(
                0, self._resource_inflight.get(lane.resource, 1) - 1
            )
            if token is not None and model is not None:
                model.release(token)

        # A drain that declined (nothing pending, tool missing, server
        # unreachable) did no work — treat it as idle so the lane backs off
        # instead of spinning on an empty queue. Counted separately from
        # work: a shutdown line reporting "9 units" for nine declines
        # against an empty databank is the kind of number that misleads
        # exactly when someone is trying to find out why nothing happened.
        did = bool(result)
        if did:
            st.units_done += 1
            self._sample(lane, time.monotonic() - t_run, model_at)
        else:
            st.units_idle += 1
            self._note_decline(lane, st, self._last_decline.get(lane.name, ""))
        self._last_units.pop(lane.name, None)
        self._last_decline.pop(lane.name, None)
        return did

    @staticmethod
    def _note_decline(lane: Lane, st: LaneState, reason: str) -> None:
        """Log WHY a lane stood down, once per change of reason.

        The lanes line counts declines but never says what they were, so a
        lane declining on a broken record looked exactly like a lane with an
        empty queue (2026-10-14: the translate lanes booked ~1,700 idle
        rounds each overnight, every one "markdown unreadable" on the same
        head paper, while 42 papers waited behind it). Digits are folded for
        the comparison so a count inside a reason does not re-log it."""
        folded = re.sub(r"\d+", "N", reason)
        if reason and folded != st.idle_reason:
            st.idle_reason = folded
            logger.info("lane %s idle: %s", lane.name, reason[:240])

    def _host_model(self, lane: Lane) -> str:
        fleet = getattr(self.effects, "_fleet", None) or {}
        return str(((fleet.get("hosts") or {}).get(lane.host) or {}).get("model") or "")

    def _sample(self, lane: Lane, seconds: float, model: str = "") -> None:
        """Book a round that did work for the balancer's rates: units from the
        drain's own summary (_work_units), the model the round STARTED on (a
        repack round finishing after its host swapped to paddle was booked
        as paddle's, 2026-10-08)."""
        self._work_samples.append(
            WorkSample(
                time.time(),
                lane.name,
                lane.flow,
                lane.host,
                model or self._host_model(lane),
                float(self._last_units.get(lane.name, 0.0)),
                seconds,
            )
        )
        if len(self._work_samples) > 5000:
            del self._work_samples[:1000]

    def lane_activity(self) -> Dict[str, tuple]:
        """{lane: (flow, host, units_done, units_idle)} for the running lanes --
        the balancer's stall check reads the change between two of these."""
        return {
            ln.name: (ln.flow, ln.host, st.units_done, st.units_idle)
            for ln in self.lanes
            if (st := self.state.get(ln.name)) is not None
        }

    def take_work_samples(self) -> List[WorkSample]:
        out, self._work_samples = self._work_samples, []
        return out

    #: A refused lane that has not asked again for this long has stopped
    #: asking (stopped, disabled, deadline) and holds no turn.
    _TURN_STALE_S = 120.0

    def _may_dispatch(self, lane: Lane) -> bool:
        """Is there a slot of this lane's resource FOR THIS LANE?

        TURNS, not a race (2026-10-03). A lane that finishes a unit asks again
        at once, while a refused lane sleeps out its backoff, so under a full
        cap the lanes already running re-took every freed slot: the two new
        table_triage lanes never ran a round beside four busy figtext lanes.
        A refused lane now queues, and a free slot goes to the lanes that
        have waited longest; a lane may take one only while fewer waiters
        than free slots stand ahead of it."""
        cap = self.max_inflight.get(lane.resource, 1)
        free = cap - self._resource_inflight.get(lane.resource, 0)
        now = self._now()
        turns = self._turns.setdefault(lane.resource, {})
        for name in [
            n for n, (_, seen) in turns.items() if now - seen > self._TURN_STALE_S
        ]:
            del turns[name]
        if lane.name in turns:
            turns[lane.name][1] = now
        ahead = sorted((t[0], n) for n, t in turns.items() if n != lane.name)
        mine = turns.get(lane.name, [float("inf")])[0]
        ahead = [n for t, n in ahead if t < mine]
        if free > len(ahead):
            turns.pop(lane.name, None)
            return True
        turns.setdefault(lane.name, [now, now])
        return False

    async def _run_flow(self, lane: Lane) -> bool:
        """Run this lane's drain flow once. True if it did work.

        Runs the real FLOW rather than calling the action directly, so
        trace emission, the ChildEffects ownership contract and branch
        stamping all keep working exactly as they do under the parallel
        step — and the drains stay inspectable as flows.
        """
        from agent.effects.child import ChildEffects
        from agent.runtime import execute_flow

        flow_def = self.flow_registry.get(lane.flow)
        if flow_def is None:
            raise KeyError(f"lane {lane.name}: unknown flow {lane.flow!r}")

        child_fx = ChildEffects(
            self.effects,
            branch=f"lane:{lane.name}",
            inference_domain=lane.domain,
        )
        out = await execute_flow(
            flow_def=flow_def,
            inputs=dict(self.inputs),
            action_registry=self.action_registry,
            effects=child_fx,
            flow_registry=self.flow_registry,
            max_steps=200,
        )
        result, context = dict(out.result or {}), dict(out.context or {})
        self._last_units[lane.name] = _work_units(lane.flow, result, context)
        self._last_decline[lane.name] = _decline_reason(result, context)
        return _did_work(result, context)


#: Where each balanced drain's round summary lives in its flow's context.
_WORK_SUMMARY = {
    "figtext_drain": "figtext_summary",
    "table_triage_drain": "table_triage_summary",
    "translate_drain": "translate_summary",
    "curate_drain": "curate_drain_summary",
    "repack_drain": "repack_drain_summary",
    "ocr_drain": "ocr_summary",
}


def _work_units(flow: str, result: dict, context: dict) -> float:
    """What one round moved, in its drain's balancer unit (balancer.UNITS):
    figures read, tables read, source characters translated, papers reviewed
    or packed (a decline is not work), OCR pages cleared (the drain books
    `work_units`; `attempted` papers is the pre-2026-10-11 fallback). 0 when
    unknown."""
    blob = context.get(_WORK_SUMMARY.get(flow, ""))
    if not isinstance(blob, dict):
        blob = result
    try:
        if "work_units" in blob:
            return float(blob.get("work_units") or 0)
        if flow == "figtext_drain":
            return float(blob.get("figures") or 0)
        if flow == "ocr_drain":
            return float(blob.get("attempted") or 0)
        outcomes = [o for o in blob.get("outcomes") or [] if isinstance(o, dict)]
        if flow == "table_triage_drain":
            return float(sum(int(o.get("read") or 0) for o in outcomes))
        if flow in ("curate_drain", "repack_drain"):
            return float(
                sum(
                    1
                    for o in outcomes
                    if not str(o.get("outcome") or "").startswith(
                        ("declined", "deferred")
                    )
                )
            )
    except (TypeError, ValueError):
        return 0.0
    return 0.0


def _decline_reason(result: dict, context: dict) -> str:
    """The reason a drain gave for standing down ('' when it gave none) --
    the same `reason` field _did_work reads as an explicit decline."""
    for blob in (result, *(v for v in context.values() if isinstance(v, dict))):
        if isinstance(blob, dict) and blob.get("reason"):
            return str(blob["reason"])
    return ""


def _did_work(result: dict, context: dict) -> bool:
    """Did this drain round actually move anything?

    ATTEMPTED IS NOT ACCOMPLISHED. An earlier version counted `attempted`
    alone, so when the inference server died the OCR drain kept reporting
    "attempted 4", failing instantly, and the lane looped as fast as the
    toolchain could fail — 2,864 rounds against a dead server, hammering
    a machine that could not answer. A round only counts as work if it
    was neither an explicit DECLINE (drains set `reason` when they stand
    down) nor an outright FAILURE.
    """
    for blob in (result, *(v for v in context.values() if isinstance(v, dict))):
        if not isinstance(blob, dict):
            continue
        if blob.get("reason"):
            continue  # the drain said why it did nothing
        if str(blob.get("status") or "") == "failed":
            continue  # it tried and nothing landed
        if blob.get("outcomes"):
            return True
        # "mined"/"promoted"/"recovered": the network lanes' work verbs.
        # Live 2026-08-21: the biblio lane's first 8 rounds mined 90
        # papers and promoted 63 candidates while the report showed
        # 0d/8i — productive rounds counted idle, backoff throttled a
        # healthy lane, and the telemetry lied in the pessimistic
        # direction (the one direction this classifier must not lie in
        # is the OTHER one; still, a lane that works should count).
        for key in (
            "done",
            "figures",
            "chunks",
            "attempted_papers",
            "attempted",
            "mined",
            "promoted",
            "recovered",
        ):
            try:
                if int(blob.get(key) or 0) > 0:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _remote_curate_lanes() -> int:
    """How many dedicated remote curate lanes to run (default 4, 0 disables).

    Sized to the REMOTE engine's seats, which the pool cannot see: muse's
    swarm config serves many streams, qwen3-next's 256k config serves ONE.
    Four lanes against a single-seat engine would refuse three of every four
    rounds and book them idle. OUROBOROS_REMOTE_CURATE_LANES=1 for that case.
    """
    import os

    raw = os.environ.get("OUROBOROS_REMOTE_CURATE_LANES", "").strip()
    if not raw:
        return 4
    try:
        return max(0, min(8, int(raw)))
    except ValueError:
        return 4


def _curate_remote_lanes(domains: Optional[dict]) -> List[Lane]:
    """curate_r1.. on llmvp_domains["curate_remote"] (2026-09-01).

    These run the same curate_drain against another host's engine. They are
    ADDITIVE: curate..curate5 keep the local seats, and _CURATE_CLAIMS is
    shared in-process, so local and remote lanes claim different papers by
    the same construction that makes curate2-5 safe.

    est_kv=0 / seats=0 / their own `resource` is the load-bearing part, and
    the lesson from the first attempt: routing the tokens alone changed
    nothing, because the lanes were still admitted against local cells and
    still held local seats they no longer spent.

    BUILT ONLY WHEN ROUTED (2026-10-08), like every other remote family. They
    used to be built unconditionally (default 4): without the route,
    _get_inference falls back to the LOCAL server while the lane skips local
    admission (it has a domain), so four unadmitted lanes would have run on
    local muse.
    """
    if not (isinstance(domains, dict) and "curate_remote" in domains):
        return []
    return [
        Lane(
            name=f"curate_r{i}",
            flow="curate_drain",
            resource="remote_text_seat",
            est_kv=0,
            seats=0,
            domain="curate_remote",
            idle_backoff_s=30.0,
        )
        for i in range(1, _remote_curate_lanes() + 1)
    ]


def _remote_repack_lanes() -> int:
    """How many pack-only repack lanes to run on llmvp_domains["repack_remote"].

    OUROBOROS_REMOTE_REPACK_LANES, default 0: the lane is opt-in, and it is
    built only when the mission routes the domain (_repack_lanes), so a set
    count without a route is a no-op rather than a lane that falls back to the
    local server.
    """
    import os

    raw = os.environ.get("OUROBOROS_REMOTE_REPACK_LANES", "").strip()
    try:
        return max(0, min(4, int(raw))) if raw else 0
    except ValueError:
        return 0


def _repack_lanes(domains: Optional[dict]) -> List[Lane]:
    """repack_r1.. on the repack_remote domain (2026-10-01).

    Same construction as the curate_r* lanes -- est_kv=0 / seats=0 and their
    own resource, gated on the engine that serves them -- running the
    repack_drain flow: pack-only, no review turn, and a failed pack books
    nothing (agent/actions/curation_actions.py, the remote repack lane block).
    """
    if not (isinstance(domains, dict) and "repack_remote" in domains):
        return []
    return [
        Lane(
            name=f"repack_r{i}",
            flow="repack_drain",
            resource="remote_repack_seat",
            est_kv=0,
            seats=0,
            domain="repack_remote",
            idle_backoff_s=60.0,
        )
        for i in range(1, _remote_repack_lanes() + 1)
    ]


def _remote_translate_lanes() -> int:
    """How many translate lanes to run on llmvp_domains["curate_remote"] (the
    Mac's qwen3-next). OUROBOROS_REMOTE_TRANSLATE_LANES, default 0 (opt-in);
    qwen3-next's 256k config serves one stream, so one lane fills it."""
    import os

    raw = os.environ.get("OUROBOROS_REMOTE_TRANSLATE_LANES", "").strip()
    try:
        return max(0, min(4, int(raw))) if raw else 0
    except ValueError:
        return 0


def _translate_remote_lanes(domains: Optional[dict]) -> List[Lane]:
    """translate_r1.. on the curate_remote domain (2026-10-03, operator: the
    Mac finished a week-long job; qwen3-next cleans up the last translations
    and the local translate lane closes). Same construction as repack_r*:
    their own resource, gated on the engine that serves them, built only when
    the mission routes the domain."""
    if not (isinstance(domains, dict) and "curate_remote" in domains):
        return []
    return [
        Lane(
            name=f"translate_r{i}",
            flow="translate_drain",
            resource="remote_translate_seat",
            est_kv=0,
            seats=0,
            domain="curate_remote",
            idle_backoff_s=60.0,
        )
        for i in range(1, _remote_translate_lanes() + 1)
    ]


#: The 3060 box's translate route (2026-10-05, operator: once its tests are
#: done the box helps translate with qwen3.5-9b-3060 -- benched on par with
#: the Mac's qwen3-next, 91 % pass, 44 chunks/h, single stream).
BOX_TRANSLATE_DOMAIN = "translate_3060"


def _box_translate_lane_count() -> int:
    """OUROBOROS_BOX_TRANSLATE_LANES, default 0 (opt-in): the box serves ONE
    model at a time, so tools/transition_3060.py sets this only on the profile
    that puts qwen3.5-9b on the box."""
    raw = os.environ.get("OUROBOROS_BOX_TRANSLATE_LANES", "").strip()
    try:
        return max(0, min(2, int(raw))) if raw else 0
    except ValueError:
        return 0


def _translate_box_lanes(domains: Optional[dict]) -> List[Lane]:
    """translate_b1.. on the box's translate route, built only when the
    mission routes BOX_TRANSLATE_DOMAIN -- the translate_r* construction
    with the box's own one-seat resource."""
    if not (isinstance(domains, dict) and BOX_TRANSLATE_DOMAIN in domains):
        return []
    return [
        Lane(
            name=f"translate_b{i}",
            flow="translate_drain",
            resource="box_translate_seat",
            est_kv=0,
            seats=0,
            domain=BOX_TRANSLATE_DOMAIN,
            idle_backoff_s=60.0,
        )
        for i in range(1, _box_translate_lane_count() + 1)
    ]


#: Table triage on ANOTHER host's muse (operator, 2026-10-05: the Mac moves to
#: its muse config to help). Same model as the local lanes, so the validated
#: prompt and gate carry over unchanged; table triage is the drain's critical
#: path (~4.6 papers/h on the local vision seats it shares with figtext).
TABLE_TRIAGE_REMOTE_DOMAIN = "table_triage_remote"


def _remote_table_triage_lane_count() -> int:
    """OUROBOROS_REMOTE_TABLE_TRIAGE_LANES, default 0 (opt-in)."""
    raw = os.environ.get("OUROBOROS_REMOTE_TABLE_TRIAGE_LANES", "").strip()
    try:
        return max(0, min(4, int(raw))) if raw else 0
    except ValueError:
        return 0


def _table_triage_remote_lanes(domains: Optional[dict]) -> List[Lane]:
    """table_triage_r1.. on TABLE_TRIAGE_REMOTE_DOMAIN, built only when the
    mission routes it. The drain's vision call follows the lane's domain
    (ChildEffects.run_vision) and a remote server gets the page inline;
    _TRIAGE_CLAIMS keeps local and remote lanes on different papers."""
    if not (isinstance(domains, dict) and TABLE_TRIAGE_REMOTE_DOMAIN in domains):
        return []
    return [
        Lane(
            name=f"table_triage_r{i}",
            flow="table_triage_drain",
            resource="remote_table_triage_seat",
            est_kv=0,
            seats=0,
            domain=TABLE_TRIAGE_REMOTE_DOMAIN,
            idle_backoff_s=60.0,
        )
        for i in range(1, _remote_table_triage_lane_count() + 1)
    ]


def _disabled_lanes() -> set:
    """Lane names switched off for THIS run: OUROBOROS_DISABLE_LANES, a
    comma-separated list (e.g. "ocr"). Empty means every lane runs.

    WHY AN ENV SWITCH. The 3060 layer-split rung ([40,12] @ 131,072 cells,
    measured stable 2026-08-22) needs paddle NOT resident on CUDA1, and
    paddle is loaded on demand by the ocr lane's extract_batch subprocess.
    The lane list was hardcoded, so the only way to hold paddle off was to
    edit code -- which is what the experiment leg did, and why re-applying
    the rung was never a config-only operation. This makes it one: the
    operator names the lane, the pool never builds it, nothing ever asks
    for paddle. Same shape as OUROBOROS_REMOTE_CURATE_LANES.

    Two-3090 rig (2026-09-29): KEEP the ocr lane disabled while muse is
    tensor-split. Paddle fits beside it on CUDA0, but the first mission run
    with both in one LLMVP process wedged muse's decode thread within a minute
    (muse-glimmer-30b-cuda.yaml, "BUT THE FIRST MISSION RUN").
    """
    raw = os.environ.get("OUROBOROS_DISABLE_LANES", "")
    return {s.strip() for s in raw.split(",") if s.strip()}


def lanes_for_scraper(domains: Optional[dict] = None) -> List[Lane]:
    """The scraper's lanes, minus any the operator disabled for this run.

    `domains` is the mission's `llmvp_domains`; it decides whether the ocr
    lane is built against the local paddle device or as a remote lane."""
    off = _disabled_lanes()
    lanes = _all_scraper_lanes(domains)
    if "ocr" in off:
        # "ocr" names the FAMILY: ocr2.. are the same drain, and leaving one
        # running would defeat the switch that keeps paddle off this host.
        off |= {ln.name for ln in lanes if ln.flow == "ocr_drain"}
    if off:
        known = {ln.name for ln in lanes}
        for name in sorted(off - known):
            logger.warning(
                "OUROBOROS_DISABLE_LANES names %r, which is not a lane (known: %s)",
                name,
                ", ".join(sorted(known)),
            )
        kept = [ln for ln in lanes if ln.name not in off]
        logger.info(
            "lanes disabled for this run: %s", ", ".join(sorted(off & known)) or "-"
        )
        return kept
    return lanes


def _ocr_lane_count() -> int:
    """OUROBOROS_OCR_LANES: OCR tool runs at once when the ocr lane is REMOTE.

    Default 1, at most 4. Added 2026-09-30 for the 3060 box: one tool run left
    its paddle idle about a third of the time (the tool renders and lays out
    pages on this host between crops), so a second run keeps it fed. Local
    paddle always gets ONE lane: a second in-process paddle is the pairing
    that wedges tensor-split muse.
    """
    try:
        return max(1, min(4, int(os.environ.get("OUROBOROS_OCR_LANES", "1"))))
    except ValueError:
        return 1


def _ocr_lanes(domains: Optional[dict]) -> List[Lane]:
    """[ocr, ocr2, ...] when routed remote (claims are shared, so they take
    disjoint papers); the single local lane otherwise."""
    first = _ocr_lane(domains)
    if first.resource != "remote_vision_seat":
        return [first]
    return [first] + [
        _dc_replace(first, name=f"ocr{i}") for i in range(2, _ocr_lane_count() + 1)
    ]


def _ocr_lane(domains: Optional[dict]) -> Lane:
    """The ocr lane: local paddle by default; a REMOTE lane iff the mission
    config carries an `ocr` domain.

    Same construction rule as the curate_r* lanes: a lane served by another
    engine must be gated on THAT engine — est_kv=0 / seats=0 (already true
    for paddle) and its OWN resource, or it is admitted against local cells
    it never spends. The extraction action reads the same domain to hand the
    tool `--llmvp-url`/`--model`; without the domain nothing here changes.
    """
    if isinstance(domains, dict) and "ocr" in domains:
        return Lane(
            name="ocr",
            flow="ocr_drain",
            resource="remote_vision_seat",
            est_kv=0,
            seats=0,
            domain="ocr",
        )
    # Paddle OCR: no text seat, its own resource. One at a time — the tool is
    # a subprocess and paddle serves one page batch (on the 3060 until
    # 2026-09-28, on CUDA0 beside muse since).
    return Lane(name="ocr", flow="ocr_drain", resource="paddle", est_kv=0, seats=0)


def _vision_drain_lanes(base: str, flow: str, env: str, default: int) -> List[Lane]:
    """`base`, `base2`, ... on vision_ctx: `env` lanes (0-8), default `default`.
    Lane names are stable, so the first lane keeps its historical name."""
    raw = os.environ.get(env, "").strip()
    try:
        n = max(0, min(8, int(raw))) if raw else default
    except ValueError:
        n = default
    return [
        Lane(
            name=base if i == 1 else f"{base}{i}",
            flow=flow,
            resource="vision_ctx",
            est_kv=0,
            seats=0,
        )
        for i in range(1, n + 1)
    ]


def _all_scraper_lanes(domains: Optional[dict] = None) -> List[Lane]:
    """The scraper's four drains as lanes.

    est_kv values are the measured p95 context per turn plus that lane's
    per-call budget; they size ADMISSION, not the request itself.
    """
    return [
        *_ocr_lanes(domains),
        # Figure reads run on muse's vision contexts, which are separate
        # from the batched text cell (measured vision/text serialization
        # 0.068 — effectively free against text).
        #
        # FIGTEXT LANES (default 4). figtext2 (2026-08-26 campaign): same
        # drain, safe by the same construction as curate2 — _FIGTEXT_CLAIMS
        # is shared in-process, so the lanes claim disjoint papers. figtext3
        # (P5 ramp, 2026-08-26 22:05): at vision_batched_max_streams 3, TWO
        # lanes were the limiter — each sends one figure at a time. figtext4
        # (P5 ramp step 2, 2026-08-27): feeds the 4th server stream; decode
        # bandwidth is the contended stage, so expect-modest / revert-if-flat.
        #
        # TABLE TRIAGE LANES (default 3; 2026-10-03, operator: "plumb the
        # proper lane"). Muse reads each OCR'd table against its page and the
        # gate applies a correction only when it keeps every number and the
        # grid's shape (fresh 60-table validation: 26 applied, 125 -> 8 wrong
        # rows). An accepted paper with tables waits for these lanes before
        # its pack (table_triage_actions); _TRIAGE_CLAIMS keeps them on
        # different papers. The third lane took the local translate lane's
        # seat (4,194 tables owed at 15.7/h, ~11 days).
        #
        # Both drains share vision_ctx admission, and turns hand a freed slot
        # to the lane that has waited longest, so each drain's share of muse's
        # vision streams follows its LANE COUNT. (Stream count itself: 4
        # measured flat against 3 on ONE 3090 with the projector on the 3060,
        # 2026-08-27; the raise to 4 on the two-3090 tensor split, 2026-10-03,
        # rested on a DFlash text bench and was never re-measured for vision.)
        # The counts are the balance knob: OUROBOROS_FIGTEXT_LANES and
        # OUROBOROS_TABLE_TRIAGE_LANES (operator, 2026-10-06: favour table
        # triage until its backlog clears).
        *_vision_drain_lanes("figtext", "figtext_drain", "OUROBOROS_FIGTEXT_LANES", 4),
        *_vision_drain_lanes(
            "table_triage", "table_triage_drain", "OUROBOROS_TABLE_TRIAGE_LANES", 3
        ),
        # ── TRANSLATE LANES REOPENED (2026-08-29, operator) — as the
        # POST-ACCEPT gated lanes the 2026-08-22 closure prescribed. The
        # closure's two findings now shape the selection instead of
        # closing the lane: (1) the curator reviews originals fine, so
        # extract_lingual joined _EXTRACTION_USABLE and lingual papers
        # pay the acceptance tax untranslated; (2) translation was being
        # spent on papers the curator then denied, so
        # _translation_pending now requires review_status == "accepted".
        # The lanes idle until the curate lanes accept lingual papers —
        # that ordering IS the design, not a bug. The .parts.jsonl
        # banking carried every in-flight chunk across the closure.
        Lane(
            name="translate",
            flow="translate_drain",
            resource="text_seat",
            est_kv=12_000,
        ),
        # SECOND TRANSLATE LANE, restored 2026-08-30 after an overnight
        # measurement. Cutting to one lane the previous evening did lift
        # curate (accepted 7.5 -> 10.0/h) but it CUT TRANSLATION 84%
        # (5.7 -> 0.9/h) and the accepted-lingual backlog grew 6 -> 25.
        #
        # The mechanism is admission, not seats. A dynamic_kv lane claims
        # `max(est_kv, free_cells)` — the WHOLE free pool — so five dynamic
        # curate lanes leave a fixed 12k translate lane no window, and
        # _one_unit returns False on refusal, which _run_lane books as
        # IDLE. That is why the single lane read 17 done / 81 idle while
        # 25 selectable papers waited: it was refused, not empty.
        #
        # Two lanes give translation two admission attempts per cycle
        # instead of one. Seven text lanes against six engine seats is
        # DELIBERATE over-subscription (text_seat inflight is 7): whichever
        # side has work wins the seat, so the split rebalances itself
        # instead of being frozen by a static lane count — the failure both
        # of the previous two configurations shared.
        Lane(
            name="translate2",
            flow="translate_drain",
            resource="text_seat",
            est_kv=12_000,
        ),
        # THIRD AND FOURTH TRANSLATE LANES (2026-09-18, operator approval).
        # OCR and figtext have drained; translation is the one substantive
        # queue left (142 accepted papers, ~2,900 chunks) and two lanes moved
        # ~50 chunks/h against a pool that now runs at 131k cells with paddle
        # unloaded. Same fixed 12k claim as the first two: four admission
        # attempts per cycle, and the shared _TRANSLATE_CLAIMS keeps the
        # lanes on different papers. text_seat inflight rises 7 -> 9 with
        # them (DEFAULT_LANE_MAX_INFLIGHT).
        Lane(
            name="translate3",
            flow="translate_drain",
            resource="text_seat",
            est_kv=12_000,
        ),
        Lane(
            name="translate4",
            flow="translate_drain",
            resource="text_seat",
            est_kv=12_000,
        ),
        Lane(
            name="curate",
            flow="curate_drain",
            resource="text_seat",
            # MINIMUM VIABLE UNIT, not the expected draw: the smallest
            # doc worth curating (4k tok) plus one turn's overhead
            # (14k). Keep in step with _CURATE_MIN_DOC_TOKENS +
            # _CURATE_TURN_OVERHEAD_TOKENS in curation_actions.py.
            est_kv=18_000,
            dynamic_kv=True,
            idle_backoff_s=30.0,
        ),
        # Second curate lane (overnight guidance, 2026-08-22): review is
        # the corpus long tail (~1,100 pending), and the layer-split pool
        # (131k cells) ran with ~80k cells free while a single curate
        # lane churned 20 units/window on the auto-scaled doc budget.
        # Shared _CURATE_CLAIMS keeps the lanes on different papers; the
        # engine QUEUE verdict arbitrates when two big docs collide.
        Lane(
            name="curate2",
            flow="curate_drain",
            resource="text_seat",
            # MINIMUM VIABLE UNIT, not the expected draw: the smallest
            # doc worth curating (4k tok) plus one turn's overhead
            # (14k). Keep in step with _CURATE_MIN_DOC_TOKENS +
            # _CURATE_TURN_OVERHEAD_TOKENS in curation_actions.py.
            est_kv=18_000,
            dynamic_kv=True,
            idle_backoff_s=30.0,
        ),
        # Third curate lane (2026-08-22 03:xx): two lanes ran 59d/59d
        # zero-idle at ~70 verdicts/h while 4 seats and 92k cells sat
        # free — the pool still outruns curate submission.
        Lane(
            name="curate3",
            flow="curate_drain",
            resource="text_seat",
            # MINIMUM VIABLE UNIT, not the expected draw: the smallest
            # doc worth curating (4k tok) plus one turn's overhead
            # (14k). Keep in step with _CURATE_MIN_DOC_TOKENS +
            # _CURATE_TURN_OVERHEAD_TOKENS in curation_actions.py.
            est_kv=18_000,
            dynamic_kv=True,
            idle_backoff_s=30.0,
        ),
        Lane(
            name="curate4",
            flow="curate_drain",
            resource="text_seat",
            # MINIMUM VIABLE UNIT, not the expected draw: the smallest
            # doc worth curating (4k tok) plus one turn's overhead
            # (14k). Keep in step with _CURATE_MIN_DOC_TOKENS +
            # _CURATE_TURN_OVERHEAD_TOKENS in curation_actions.py.
            est_kv=18_000,
            dynamic_kv=True,
            idle_backoff_s=30.0,
        ),
        # Fifth curate lane, taking the seat translate2 gave back
        # (2026-08-29 evening). Curate is the pipeline's true bottleneck
        # now — it gates acceptance, which gates translation, and its own
        # refusals were majority seat-bound. Safe by the same construction
        # as curate2-4: _CURATE_CLAIMS is shared in-process, so the lanes
        # claim different papers. Six text lanes against six engine seats.
        Lane(
            name="curate5",
            flow="curate_drain",
            resource="text_seat",
            est_kv=18_000,
            dynamic_kv=True,
            idle_backoff_s=30.0,
        ),
        # Dedicated REMOTE curate lanes (_curate_remote_lanes): additive,
        # on the curate_remote route only.
        *_curate_remote_lanes(domains),
        # Remote REPACK lanes: pack-only work on another engine (opt-in).
        *_repack_lanes(domains),
        # Remote TRANSLATE lanes: the translation tail on the Mac's qwen3-next.
        *_translate_remote_lanes(domains),
        *_translate_box_lanes(domains),
        *_table_triage_remote_lanes(domains),
        # OA recovery: pure network I/O (Wayback / CORE / meta-tag routes)
        # — no muse seat, no KV, paced by the shared per-host politeness
        # state. Long idle backoff: each record is walked ONCE (stamped),
        # so once the pool is swept the lane is a cheap periodic no-op
        # until new unresolved records arrive from cataloging.
        Lane(
            name="recover",
            flow="oa_recover_drain",
            resource="network",
            est_kv=0,
            seats=0,
            idle_backoff_s=300.0,
        ),
        # Bibliography snowball: mine accepted papers' reference DOIs and
        # walk the repeatedly-cited backlog into candidates. Network-only,
        # like recover; long backoff — its work arrives at curation speed
        # (a few accepted papers an hour), not network speed.
        Lane(
            name="biblio",
            flow="biblio_drain",
            resource="network",
            est_kv=0,
            seats=0,
            idle_backoff_s=600.0,
        ),
    ]
