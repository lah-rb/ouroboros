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
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.scheduler.capacity_claim import Claim, claim_scope

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Lane:
    """One resource-bound stream of work."""

    name: str
    flow: str  # the drain flow this lane runs
    # "text_seat" | "vision_ctx" | "paddle" | "network" on this machine;
    # "<pool>@<host>" or "any@<host>" for a remote host (agent/scheduler/fleet.py)
    resource: str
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
    #: built by hand (tests). Per-host admission keys on it (P3).
    host: str = ""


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
        if not max_inflight:
            from agent.scheduler.fleet import local_default_caps

            max_inflight = local_default_caps()
        self.max_inflight = dict(max_inflight)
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
        answer. A lane whose resource is elsewhere (network, another host) waits
        its full backoff: on a busy muse the feed changes every 30-60 s, and waking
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
        from agent.flow_facts import flow_max_steps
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
            max_steps=flow_max_steps(lane.flow),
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
