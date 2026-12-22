"""Live fleet changes (symmetric lanes P5, 2026-10-08): reassign any drain to
any host while the mission runs -- no restart.

  CLI -> `fleet` event -> handle_events applies + bumps the version ->
  the pool's FleetSupervisor reconciles lanes (cooperative retire/spawn),
  swaps host models it is asked to, and adopts models changed outside it.
"""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from agent.effects.inference import InferenceEffect
from agent.scheduler import fleet as F
from agent.scheduler.fleet_supervisor import FleetSupervisor
from agent.scheduler.worker_pool import WorkerPool
from tests.conftest import fleet_domains

MUSE, QWEN = "muse-glimmer-30b-mac", "qwen3-next-80b-a3"


def _fleet(mac=MUSE):
    f = F.derive_fleet({}, fleet_domains(mac, "repack"))
    f["lanes"]["figtext"] = {"local": 3}
    f["lanes"]["translate"] = {"mac": 1}
    f["lanes"]["curate"] = {"local": 5, "mac": 1}
    f["hosts"]["mac"]["model"] = mac
    # the catalog's POLICY drains (derive from an empty env widens them)
    f["hosts"]["mac"]["models"] = copy.deepcopy(F.CATALOG["mac"])
    return f


# ── patches ─────────────────────────────────────────────────────────


def test_patches_apply_or_are_rejected_whole():
    f = _fleet()
    new, swap = F.apply_patch(
        f, {"op": "assign", "drain": "figtext", "host": "mac", "n": 1}
    )
    assert new["lanes"]["figtext"] == {"local": 3, "mac": 1} and swap == ""
    assert f["lanes"]["figtext"] == {"local": 3}, "the input is never mutated"
    new, swap = F.apply_patch(f, {"op": "set_model", "host": "mac", "model": QWEN})
    assert new["hosts"]["mac"]["model"] == QWEN and swap == "mac"
    new, swap = F.apply_patch(f, {"op": "adopt_model", "host": "mac", "model": QWEN})
    assert swap == "", "adopting records, it never swaps"
    new, _ = F.apply_patch(
        f, {"op": "set_admission", "host": "mac", "admission": "liveness"}
    )
    assert new["hosts"]["mac"]["admission"] == "liveness"
    for bad in (
        {"op": "assign", "drain": "nope", "host": "mac", "n": 1},
        {"op": "assign", "drain": "figtext", "host": "mac", "n": 99},
        {"op": "set_model", "host": "mac", "model": "not-in-catalog"},
        {"op": "set_model", "host": "local", "model": "muse-glimmer-30b-cuda"},
        {"op": "set_admission", "host": "mac", "admission": "maybe"},
        {"op": "explode"},
    ):
        with pytest.raises(F.FleetError):
            F.apply_patch(f, bad)


# ── the controller applies events ───────────────────────────────────


class _Mission:
    class _Cfg:
        pass

    def __init__(self, fleet):
        self.config = self._Cfg()
        self.config.fleet = fleet


class _Eff:
    pass


def test_a_fleet_event_is_applied_and_the_version_bumped():
    from agent.actions.mission_actions import _apply_fleet_event
    from agent.persistence.models import Event

    m, eff = _Mission(_fleet()), _Eff()
    _apply_fleet_event(
        eff,
        m,
        Event(
            type="fleet",
            payload={"op": "assign", "drain": "figtext", "host": "mac", "n": 1},
        ),
    )
    assert (
        m.config.fleet["lanes"]["figtext"]["mac"] == 1 and eff._fleet is m.config.fleet
    )
    assert eff._fleet_version == 1
    _apply_fleet_event(
        eff,
        m,
        Event(type="fleet", payload={"op": "set_model", "host": "mac", "model": QWEN}),
    )
    assert eff._fleet_swaps == {"mac"} and eff._fleet_version == 2
    before = copy.deepcopy(m.config.fleet)
    _apply_fleet_event(
        eff,
        m,
        Event(
            type="fleet", payload={"op": "assign", "drain": "x", "host": "mac", "n": 1}
        ),
    )
    assert (
        m.config.fleet == before and eff._fleet_version == 2
    ), "an invalid patch changes nothing"


def test_an_unreadable_event_never_hides_the_queue(tmp_path):
    from agent.persistence.manager import PersistenceManager

    pm = PersistenceManager(str(tmp_path))
    (tmp_path / ".agent").mkdir(exist_ok=True)
    (tmp_path / ".agent" / "events.json").write_text(
        json.dumps({"events": [{"type": "from_the_future"}, {"type": "pause"}]})
    )
    assert [e.type for e in pm.read_events()] == ["pause"]


# ── the supervisor ───────────────────────────────────────────────────


class _Client:
    """A host's GraphQL endpoint; the admin calls are the effect's own."""

    model_states = InferenceEffect.model_states
    active_model = InferenceEffect.active_model
    swap_model = InferenceEffect.swap_model

    def __init__(self, host):
        self.host, self.calls = host, []

    async def raw_graphql(self, query, timeout=10.0, variables=None):
        self.calls.append(query)
        if "swapModel" in query:
            want = variables["name"]
            if self.host.fail_swap:
                return {"data": {"swapModel": {"ok": False, "error": "refused"}}}
            self.host.model = want
            return {"data": {"swapModel": {"ok": True, "name": want}}}
        states = {**self.host.states, self.host.model: "active"}
        models = [{"name": n, "state": s} for n, s in states.items()]
        return {"data": {"models": models}}


class _Host:
    def __init__(self, model):
        self.model, self.fail_swap = model, False
        # the host's other registry entries (the models query lists them all)
        self.states = {MUSE: "cold", QWEN: "cold"}


class _FleetEff:
    def __init__(self, fleet, live):
        self._fleet = fleet
        self._fleet_version = 0
        self._llmvp_domains = {}
        self._llmvp_endpoint = "http://localhost:8008/graphql"
        self.host = _Host(live)
        self.client = _Client(self.host)
        self.events = []
        self.clients_asked: list[tuple[str, str]] = []

    def inference_client(self, endpoint="", model=""):
        self.clients_asked.append((endpoint, model))
        return self.client

    async def push_event(self, event):
        self.events.append(event.payload)
        return True


async def _pool(eff):
    lanes, caps = F.lanes_for_mission(eff)
    pool = WorkerPool(effects=None, lanes=lanes, max_inflight=caps)
    pool.effects = eff

    async def idle(lane):
        return None

    pool._run_flow = idle  # type: ignore[method-assign]
    pool.reconcile(list(pool.lanes))
    sup = FleetSupervisor(pool)
    sup.live_check_s = 1e9
    return pool, sup


def _names(pool):
    return {ln.name for ln in pool.lanes}


@pytest.mark.asyncio
async def test_an_assignment_change_spawns_and_retires_lanes_live():
    eff = _FleetEff(_fleet(), MUSE)
    pool, sup = await _pool(eff)
    assert "figtext_mac1" not in _names(pool)
    eff._fleet, _ = F.apply_patch(
        eff._fleet, {"op": "assign", "drain": "figtext", "host": "mac", "n": 1}
    )
    eff._fleet_version += 1
    await sup.tick()
    assert "figtext_mac1" in _names(pool) and "figtext_mac1" in pool._lane_tasks
    eff._fleet, _ = F.apply_patch(
        eff._fleet, {"op": "assign", "drain": "figtext", "host": "mac", "n": 0}
    )
    eff._fleet_version += 1
    await sup.tick()
    assert "figtext_mac1" not in _names(pool)
    await asyncio.wait_for(pool._lane_tasks["figtext_mac1"], timeout=2.0)
    await pool.stop()


@pytest.mark.asyncio
async def test_a_swap_drains_swaps_and_rebuilds_the_hosts_lanes():
    eff = _FleetEff(_fleet(MUSE), MUSE)
    pool, sup = await _pool(eff)
    assert "translate_r1" in _names(pool) and "curate_r1" not in _names(pool)
    eff._fleet, swap = F.apply_patch(
        eff._fleet, {"op": "set_model", "host": "mac", "model": QWEN}
    )
    eff._fleet_swaps = {swap}
    routes = dict(eff._llmvp_domains)
    await sup.tick()
    assert eff.host.model == QWEN
    assert any("swapModel" in q for q in eff.client.calls)
    # Each host is reached by its own endpoint and model; no route is made up.
    hosts = eff._fleet["hosts"]
    assert (hosts["mac"]["endpoint"], QWEN) in eff.clients_asked
    assert set(eff.clients_asked) <= {
        (h.get("endpoint", ""), h.get("model", "")) for h in hosts.values()
    }
    assert set(eff._llmvp_domains) == set(routes)
    assert "curate_r1" in _names(pool) and "translate_r1" not in _names(pool)
    await pool.stop()


@pytest.mark.asyncio
async def test_a_swapping_hosts_routes_name_the_model_it_serves_until_the_swap():
    """2026-10-16: the swap's first reconcile pointed the Mac's routes at the new
    model while its old lanes were still finishing a unit; every one of them
    asked the Mac for a model it had not loaded."""
    eff = _FleetEff(_fleet(MUSE), MUSE)
    pool, sup = await _pool(eff)
    mac = eff._fleet["hosts"]["mac"]["endpoint"]

    def mac_models():
        return {r["model"] for r in eff._llmvp_domains.values() if r["endpoint"] == mac}

    assert mac_models() == {MUSE}
    eff._fleet, swap = F.apply_patch(
        eff._fleet, {"op": "set_model", "host": "mac", "model": QWEN}
    )
    eff._fleet_swaps = {swap}
    eff._fleet_version += 1
    sup.reconcile()  # a version-bump reconcile before the swap is taken up
    assert mac_models() == {MUSE} and "curate_r1" not in _names(pool)
    seen = []
    real = eff.client.raw_graphql

    async def spy(query, timeout=10.0, variables=None):
        if "swapModel" in query:
            seen.append(mac_models())
        return await real(query, timeout, variables)

    eff.client.raw_graphql = spy
    await sup.tick()
    assert seen == [{MUSE}], "routes held through the drain"
    assert QWEN in mac_models() and "curate_r1" in _names(pool)
    await pool.stop()


@pytest.mark.asyncio
async def test_a_failed_swap_records_what_the_host_really_serves():
    eff = _FleetEff(_fleet(MUSE), MUSE)
    eff.host.fail_swap = True
    pool, sup = await _pool(eff)
    eff._fleet, swap = F.apply_patch(
        eff._fleet, {"op": "set_model", "host": "mac", "model": QWEN}
    )
    eff._fleet_swaps = {swap}
    ok = await sup.swap("mac")
    assert ok is False
    assert eff._fleet["hosts"]["mac"]["model"] == MUSE
    assert eff.events == [
        {"op": "adopt_model", "host": "mac", "model": MUSE}
    ], "persisted via the queue"
    assert "translate_r1" in _names(pool), "the lanes of the model it serves are back"
    await pool.stop()


@pytest.mark.asyncio
async def test_a_model_changed_outside_the_pool_is_adopted_or_idles_its_host():
    eff = _FleetEff(_fleet(MUSE), QWEN)  # someone swapped the Mac by hand
    pool, sup = await _pool(eff)
    await sup.check_live_models()
    assert eff._fleet["hosts"]["mac"]["model"] == QWEN and "curate_r1" in _names(pool)
    eff.host.model = "some-uncatalogued-model"
    await sup.check_live_models()
    assert not {
        ln.name for ln in pool.lanes if ln.host == "mac"
    }, "an unknown model idles the host"
    eff.host.model = QWEN
    await sup.check_live_models()
    assert "curate_r1" in _names(pool), "back on a catalogued model: lanes return"
    await pool.stop()


@pytest.mark.asyncio
async def test_an_unreachable_host_is_not_a_model_change():
    """A Mac that does not answer the models check is UNKNOWN, not changed:
    were it read as a change, its lanes would idle on every network blip."""
    eff = _FleetEff(_fleet(MUSE), MUSE)
    pool, sup = await _pool(eff)
    fleet, lanes = copy.deepcopy(eff._fleet), _names(pool)

    async def unreachable(query, timeout=10.0, variables=None):
        raise ConnectionError("the Mac is asleep")

    eff.client.raw_graphql = unreachable
    await sup.check_live_models()
    assert eff._fleet == fleet and _names(pool) == lanes and eff.events == []
    await pool.stop()


@pytest.mark.asyncio
async def test_the_supervisor_outlives_a_failing_tick_and_stops_with_the_pool():
    """One bad tick must not end the loop: without it the mission runs on with
    no reconcile, no swaps and no balancer. A stopping pool ends it."""
    eff = _FleetEff(_fleet(), MUSE)
    pool, sup = await _pool(eff)
    sup.poll_s = 0
    ticks: list[int] = []

    async def tick():
        ticks.append(len(ticks))
        if len(ticks) == 1:
            raise RuntimeError("one bad tick")
        pool._stopping.set()

    sup.tick = tick
    await asyncio.wait_for(sup.run(), timeout=5)
    assert ticks == [0, 1]
    # a pool that stops while the loop waits ends it at once, with no last tick
    pool._stopping.clear()
    sup.poll_s = 60
    running = asyncio.create_task(sup.run())
    await asyncio.sleep(0)
    pool._stopping.set()
    await asyncio.wait_for(running, timeout=5)
    assert ticks == [0, 1]
    await pool.stop()


def test_the_cli_queues_a_valid_change_and_refuses_an_invalid_one(tmp_path, capsys):
    import argparse

    from agent.scheduler.fleet_cli import cmd_mission_fleet

    from agent.persistence.manager import PersistenceManager
    from agent.persistence.models import MissionConfig, MissionState

    pm = PersistenceManager(str(tmp_path))
    pm.save_mission(
        MissionState(
            objective="x",
            config=MissionConfig(working_directory=str(tmp_path), fleet=_fleet()),
        )
    )
    args = argparse.Namespace(
        working_dir=str(tmp_path),
        fleet_command="assign",
        drain="figtext",
        host="mac",
        n=1,
    )
    cmd_mission_fleet(args)
    (ev,) = pm.read_events()
    assert ev.type == "fleet" and ev.payload["host"] == "mac"
    bad = argparse.Namespace(
        working_dir=str(tmp_path),
        fleet_command="assign",
        drain="bogus",
        host="mac",
        n=1,
    )
    with pytest.raises(SystemExit):
        cmd_mission_fleet(bad)
    assert len(pm.read_events()) == 1


def test_a_transition_in_fleet_mode_is_queued_live_never_a_restart(monkeypatch):
    """Symmetric lanes P6: in fleet mode the transition tool only queues live
    changes -- the mission keeps running and its supervisor swaps hosts."""
    import sys

    import tools.transition_3060 as T

    calls = []
    monkeypatch.setattr(T, "fleet_mode", lambda: True)
    monkeypatch.setattr(T, "mission", lambda *a: calls.append(a) or "Queued\n")
    monkeypatch.setattr(
        T, "stop_mission", lambda: (_ for _ in ()).throw(AssertionError("stopped"))
    )
    monkeypatch.setattr(
        T,
        "start_mission",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("started")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transition_3060.py",
            "to",
            "ocr",
            "--mac-reviews",
            "--assign",
            "figtext:mac:0",
        ],
    )
    assert T.main() == 0
    assert calls == [
        ("fleet", "set-model", "box", "paddle-ocr-vl-3060"),
        # the batched config is the review default since 2026-10-11 (dev/caching/HYBRID.md)
        ("fleet", "set-model", "mac", "qwen3-next-80b-a3-batched"),
        ("fleet", "assign", "figtext", "mac", "0"),
    ]


def test_provenance_names_the_fleets_local_model():
    from agent.actions.curate_doc import provenance_model

    class _E:
        _fleet = {"hosts": {"local": {"model": "muse-glimmer-30b-cuda"}}}
        _llmvp_domains = {}

    assert provenance_model(_E()) == "muse-glimmer-30b-cuda"


def test_a_fleet_mode_start_injects_no_lane_disables(monkeypatch, tmp_path):
    """Lanes are the fleet's (and the balancer's) to decide: a start's own
    disables silently vetoed local translate and box OCR (2026-10-08). Only the
    operator's own shell value passes through."""
    import subprocess

    import tools.transition_3060 as T

    seen = {}

    class _Popen:
        def __init__(self, cmd, env=None, **kw):
            seen["env"] = env

    monkeypatch.setattr(subprocess, "Popen", _Popen)
    monkeypatch.setattr(T, "mission", lambda *a: "")
    monkeypatch.setattr(T, "log", lambda msg: None)
    monkeypatch.setattr(T.os.path, "expanduser", lambda p: str(tmp_path / "run.log"))
    monkeypatch.delenv("OUROBOROS_DISABLE_LANES", raising=False)
    monkeypatch.setattr(T, "fleet_mode", lambda: True)
    T.start_mission("repack")
    assert seen["env"]["OUROBOROS_DISABLE_LANES"] == ""
    monkeypatch.setenv("OUROBOROS_DISABLE_LANES", "curate5")
    T.start_mission("repack")
    assert seen["env"]["OUROBOROS_DISABLE_LANES"] == "curate5", "the emergency switch"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state, says",
    [
        ("unloaded", f"{QWEN} was unloaded on purpose; loadModel it to resume"),
        (None, f"unknown model {QWEN!r}"),
    ],
    ids=["unloaded-on-purpose", "not-in-its-registry"],
)
async def test_the_fleet_does_not_load_a_model_unloaded_on_purpose(state, says, caplog):
    """2026-12-22: the fleet swaps a host's model on its own initiative, so it
    follows the rule every such client does (llmvp_wire.servable_action): a
    model the operator unloaded on purpose is not loaded back. Nothing is
    drained or swapped; the host keeps its lanes; the reason is logged."""
    import logging

    eff = _FleetEff(_fleet(MUSE), MUSE)
    if state is None:
        del eff.host.states[QWEN]
    else:
        eff.host.states[QWEN] = state
    pool, sup = await _pool(eff)
    eff._fleet, swap = F.apply_patch(
        eff._fleet, {"op": "set_model", "host": "mac", "model": QWEN}
    )
    eff._fleet_swaps = {swap}
    with caplog.at_level(logging.ERROR, logger="agent.scheduler.fleet_supervisor"):
        assert await sup.swap("mac") is False
    assert not any("swapModel" in q for q in eff.client.calls)
    assert eff.host.model == MUSE and "translate_r1" in _names(pool)
    assert eff._fleet["hosts"]["mac"]["model"] == MUSE
    assert eff.events == [{"op": "adopt_model", "host": "mac", "model": MUSE}]
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if r.name == "agent.scheduler.fleet_supervisor" and r.levelno >= logging.ERROR
    ]
    assert line.startswith(f"fleet: mac not swapped to {QWEN}: ") and says in line
    await pool.stop()
