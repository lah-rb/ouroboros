"""Live fleet changes inside the worker pool (symmetric lanes P5, 2026-10-08).

The operator changes the fleet while the mission runs (`ouroboros.py fleet
...` -> a `fleet` event -> mission_actions._apply_fleet_event bumps
effects._fleet_version). This loop turns that into lanes:

  RECONCILE  on a version change (and every poll): the desired lane set from
             the fleet -> WorkerPool.reconcile (cooperative retire / spawn),
             caps and per-host admission models refreshed.
  SWAP       a set_model patch queues the host in effects._fleet_swaps: its
             lanes retire and drain (bounded), swapModel runs on the host,
             the active model is confirmed, its lanes are rebuilt. A failed
             swap records the model the host ACTUALLY serves (adopt_model).
  ADOPT      every few minutes each remote host's active model is read; one
             changed outside the pool is recorded in the fleet (an
             adopt_model event, persisted by the controller) so lanes follow
             what the host really serves; a model not in the host's catalog
             idles that host's lanes until it serves one that is.
  BALANCE    the makespan balancer (agent/scheduler/balancer.py) reads the
             pool's rounds every tick and, when the fleet's balancer is
             enabled, decides the assignments every period_s -- through the
             same fleet events as the operator's commands.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class FleetSupervisor:
    """Runs beside the pool's lanes; owns the fleet -> lanes translation."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.effects = pool.effects
        self.poll_s = 15.0
        self.live_check_s = 300.0
        self.drain_timeout_s = 900.0
        self.swap_drain_s = 600
        self._seen = int(getattr(self.effects, "_fleet_version", 0) or 0)
        # -inf: the first live check runs at start. Monotonic time counts from
        # boot, so 0.0 skipped it for live_check_s after every reboot.
        self._last_live = float("-inf")
        self._idled: set[str] = set()  # hosts serving an uncatalogued model
        from agent.scheduler.balancer import Balancer

        self.balancer = Balancer(self)

    # -- the loop ----------------------------------------------------------

    async def run(self) -> None:
        stopping = self.pool._stopping
        while not stopping.is_set():
            try:
                await asyncio.wait_for(stopping.wait(), timeout=self.poll_s)
            except asyncio.TimeoutError:
                pass
            if stopping.is_set():
                return
            try:
                await self.tick()
            except Exception:  # noqa: BLE001 -- the loop must outlive one bad tick
                logger.exception("fleet supervisor tick failed")

    async def tick(self) -> None:
        if not (getattr(self.effects, "_fleet", None) or {}):
            return
        swaps = getattr(self.effects, "_fleet_swaps", None)
        for host in sorted(swaps or ()):
            swaps.discard(host)
            await self.swap(host)
        ver = int(getattr(self.effects, "_fleet_version", 0) or 0)
        if ver != self._seen:
            self._seen = ver
            self.reconcile()
        if time.monotonic() - self._last_live >= self.live_check_s:
            self._last_live = time.monotonic()
            await self.check_live_models()
        try:
            await self.balancer.cycle()
        except Exception:  # noqa: BLE001 -- a balancer fault never stops the fleet
            logger.exception("fleet: balancer cycle failed")

    # -- reconcile -----------------------------------------------------------

    def reconcile(self, *, exclude_hosts: set[str] = frozenset()) -> dict:
        from agent.scheduler.fleet import host_models_for, lanes_for_mission

        # a host with a swap queued or under way keeps its routes and gets no
        # lanes until the swap is confirmed (a version bump can land first)
        held = set(exclude_hosts) | set(
            getattr(self.effects, "_fleet_swaps", None) or ()
        )
        lanes, caps = lanes_for_mission(self.effects, hold_hosts=frozenset(held))
        skip = held | self._idled
        lanes = [ln for ln in lanes if ln.host not in skip]
        fresh = host_models_for(self.effects, lanes)
        for host in list(self.pool.host_models):
            if host not in fresh:
                self.pool.host_models.pop(host)
        for host, model in fresh.items():
            cur = self.pool.host_models.get(host)
            if cur is None or getattr(cur, "policy", "") != model.policy:
                self.pool.host_models[host] = model
        return self.pool.reconcile(lanes, caps)

    # -- swaps -----------------------------------------------------------------

    def _client(self, host: str):
        """An inference client on `host`'s endpoint (LocalEffects.inference_client;
        "" is the local server), or None when the effects reach no host."""
        fleet = getattr(self.effects, "_fleet", None) or {}
        h = (fleet.get("hosts") or {}).get(host) or {}
        client_of = getattr(self.effects, "inference_client", None)
        if client_of is None:
            return None
        return client_of(str(h.get("endpoint") or ""), str(h.get("model") or ""))

    async def live_model(self, host: str) -> Optional[str]:
        client = self._client(host)
        if client is None:
            return None
        try:
            return await client.active_model(timeout=30.0)
        except Exception as e:  # noqa: BLE001 -- unreachable: unknown, not a change
            logger.info(
                "fleet: %s unreachable for the models check (%s)", host, str(e)[:80]
            )
            return None

    async def _drain(self, host: str) -> None:
        """Wait (bounded) for the host's retiring lanes to finish their unit."""
        defs = self.pool._all_lanes
        tasks = [
            t for name, t in self.pool._lane_tasks.items()
            if not t.done() and getattr(defs.get(name), "host", "") == host
        ]  # fmt: skip
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=self.drain_timeout_s)
            if pending:
                logger.warning(
                    "fleet: %d %s lane(s) still finishing a unit after %.0fs -- swapping anyway",
                    len(pending), host, self.drain_timeout_s,
                )  # fmt: skip

    async def swap(self, host: str) -> bool:
        (getattr(self.effects, "_fleet_swaps", None) or set()).discard(host)
        fleet = getattr(self.effects, "_fleet", None) or {}
        h = (fleet.get("hosts") or {}).get(host) or {}
        want = str(h.get("model") or "")
        live = await self.live_model(host)
        if live == want:
            self.reconcile()
            return True
        logger.info(
            "fleet: swapping %s %s -> %s (its lanes retire first)", host, live, want
        )
        client = self._client(host)
        refusal = await self._refusal(client, host, want)
        if refusal:
            # As a failed swap: the fleet records what the host really serves,
            # so its lanes are the ones that model serves.
            logger.error("fleet: %s not swapped to %s: %s", host, want, refusal)
            if live:
                await self._adopt(host, live)
            self.reconcile()
            return False
        self.reconcile(exclude_hosts={host})
        await self._drain(host)
        ok, err = False, ""
        try:
            data = await client.swap_model(want, self.swap_drain_s, timeout=1800.0)
            res = ((data or {}).get("data") or {}).get("swapModel") or {}
            ok, err = bool(res.get("ok")), str(
                res.get("error") or (data or {}).get("errors") or ""
            )
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
        now = await self.live_model(host)
        if ok and now == want:
            logger.info("fleet: %s now serves %s", host, want)
            self.reconcile()
            return True
        logger.error(
            "fleet: swap of %s to %s FAILED (%s); it serves %s",
            host,
            want,
            err[:160],
            now,
        )
        if now and now != want:
            await self._adopt(host, now)
        self.reconcile()
        return False

    async def _refusal(self, client, host: str, want: str) -> str:
        """Why the fleet must not load `want` on `host` on its own initiative, or ""
        (llmvp_wire.servable_action, the rule every such client follows): a model
        unloaded on purpose (2026-12-22: a swap would load it back), one the host's
        registry lacks, a state LLMVP does not send. An unreachable host is left to
        the swap's own failure, as before."""
        from agent.paths import pdf_extract_lib

        wire = pdf_extract_lib("llmvp_wire")
        if client is None:
            return ""
        try:
            states = await client.model_states(timeout=30.0)
        except Exception as e:  # noqa: BLE001 -- unreachable: the swap reports it
            logger.info(
                "fleet: %s unreachable for the models check (%s)", host, str(e)[:80]
            )
            return ""
        try:
            wire.servable_action(want, states)
        except (wire.UnloadedOnPurpose, KeyError, ValueError) as e:
            return str(e.args[0]) if isinstance(e, KeyError) else str(e)
        return ""

    async def _adopt(self, host: str, model: str) -> None:
        """Record the model the host really serves -- through the event queue,
        so the controller persists it (the pool never writes the mission)."""
        from agent.scheduler.fleet import FleetError, apply_patch, push_fleet

        fleet = getattr(self.effects, "_fleet", None) or {}
        patch = {"op": "adopt_model", "host": host, "model": model}
        try:
            new, _ = apply_patch(fleet, patch)
        except FleetError as e:
            logger.error(
                "fleet: %s serves %r, which cannot be recorded (%s) -- its lanes idle",
                host,
                model,
                e,
            )
            self._idled.add(host)
            return
        self._idled.discard(host)
        self.effects._fleet = new  # lanes follow at once; the event persists it
        self.effects._fleet_version = (
            int(getattr(self.effects, "_fleet_version", 0) or 0) + 1
        )
        await push_fleet(self.effects, patch)

    async def check_live_models(self) -> None:
        fleet = getattr(self.effects, "_fleet", None) or {}
        pending = getattr(self.effects, "_fleet_swaps", None) or set()
        for host, h in (fleet.get("hosts") or {}).items():
            if (
                host in ("local", "network")
                or host in pending
                or not isinstance(h, dict)
            ):
                continue
            live = await self.live_model(host)
            if not live:
                continue
            if live in (h.get("models") or {}):
                was_idled = host in self._idled
                self._idled.discard(host)
                if live != h.get("model"):
                    logger.warning(
                        "fleet: %s serves %s, fleet said %s -- adopting",
                        host,
                        live,
                        h.get("model"),
                    )
                    await self._adopt(host, live)
                    self.reconcile()
                elif was_idled:
                    self.reconcile()
            elif host not in self._idled:
                logger.error(
                    "fleet: %s serves %r, not in its catalog -- its lanes idle",
                    host,
                    live,
                )
                self._idled.add(host)
                self.reconcile()
