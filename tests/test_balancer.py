"""The makespan balancer (operator, 2026-10-08): decide the fleet's assignments
on its own, inside hard operator limits, through the same fleet events as the
operator's commands -- traced cycle by cycle."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys

import pytest

from agent import flow_facts
from agent.scheduler import balancer as B
from agent.scheduler import fleet as F
from agent.actions import curate_doc as cd
from tests.conftest import databank_files

MUSE, MAC, QWEN = "muse-glimmer-30b-cuda", "muse-glimmer-30b-mac", "qwen3-next-80b-a3"
GEMMA, PADDLE, Q35 = "gemma-4-12b-3060", "paddle-ocr-vl-3060", "qwen3.5-9b-3060"

#: The throughput priors the live mission's fleet catalog carries
#: (config.fleet.hosts.<host>.models.<model>.rates; B.fleet_priors reads them).
PRIORS: dict[tuple[str, str], float] = {
    ("figtext", MUSE): 68.0, ("figtext", MAC): 25.0,
    ("table_triage", MUSE): 16.0, ("table_triage", MAC): 12.0,
    ("translate", MUSE): 120_000.0, ("translate", MAC): 70_000.0, ("translate", Q35): 70_000.0,
    ("curate", MUSE): 3.6, ("curate", QWEN): 0.5,
    ("translate", "qwen3.5-9b-3060-batched"): 34_000.0,
    ("translate", "qwen3-next-80b-a3-batched"): 38_000.0,
    ("curate", "qwen3-next-80b-a3-batched"): 0.5,
    ("repack", GEMMA): 3.8, ("repack", MUSE): 3.8, ("repack", MAC): 1.5,
    ("repack", "qwen3-next-80b-a3-batched"): 1.5,
    ("ocr", PADDLE): 300.0,
}  # fmt: skip


def _with_rates(models: dict) -> dict:
    """A catalog with each model's priors as its `rates`."""
    for m, spec in models.items():
        rates = {d: r for (d, mm), r in PRIORS.items() if mm == m}
        if rates:
            spec["rates"] = rates
    return models


LIMITS = {
    "total": 15,
    "hosts": {
        "local": {"total": 12, "drains": {"curate": 6, "translate": 5, "figtext": 4,
                                          "table_triage": 3, "ocr": 0}},
        "mac": {"total": 2, "drains": {"figtext": 1, "table_triage": 1,
                                       "translate": 1, "curate": 1}},
        "box": {"total": 2, "drains": {"ocr": 2, "repack": 1, "translate": 1}},
    },
}  # fmt: skip


def _fleet(mac=MAC, box=GEMMA, lanes=None, **bal):
    hosts = {
        "local": {"admission": "full", "model": MUSE,
                  "models": _with_rates(copy.deepcopy(F.CATALOG["local"]))},
        "mac": {"endpoint": "http://mac/graphql", "admission": "none", "model": mac,
                "models": _with_rates(copy.deepcopy(F.CATALOG["mac"]))},
        "box": {"endpoint": "http://box/graphql", "admission": "none", "model": box,
                "models": _with_rates(copy.deepcopy(F.CATALOG["box"]))},
        "network": {"kind": "network"},
    }  # fmt: skip
    f = {
        "hosts": hosts,
        "lanes": lanes
        or {"figtext": {"local": 3}, "curate": {"local": 5},
            "repack": {"box": 1}, "recover": {"network": 1}},
        "balancer": {"enabled": True, "limits": copy.deepcopy(LIMITS), **bal},
    }  # fmt: skip
    assert F.validate(f) == []
    return f


def _raw(**kw):
    base = {"figures_all": 0, "figures_accepted": 0, "tables": 0,
            "translate_chars": 0, "reviews": 0, "packs": 0, "ocr_papers": 0}  # fmt: skip
    base.update(kw)
    base["papers_all"] = base["reviews"] + base["packs"]
    # the OCR queue is in PAGES (2026-10-11); unless a test says otherwise,
    # a paper waiting for OCR is a typical one
    base.setdefault("ocr_pages", base["ocr_papers"] * B.SIM_PAGES_PER_PAPER)
    return base


def _decide(fleet, raw, **kw):
    args = dict(disabled=set(), last_change={}, last_swap={},
                swappable={"mac", "box"}, now=1e9)  # fmt: skip
    args.update(kw)
    return B.decide(fleet, raw, B.RateBook(priors=PRIORS), **args)


# ── rates ────────────────────────────────────────────────────────────


def test_rates_start_at_the_prior_and_learn_from_rounds():
    rb = B.RateBook(priors=PRIORS)
    r, src, _ = rb.rate("figtext", MUSE, now=0)
    assert r == PRIORS[("figtext", MUSE)] and src == "prior"
    for i in range(20):  # 20 rounds of 12 figures in 6 min: 120 figs per lane-hour
        rb.add("figtext", MUSE, 12, 360, now=i)
    r, src, h = rb.rate("figtext", MUSE, now=20)
    # 2 h measured at 120/h, blended with the 68/h prior worth 0.5 h: 109.6
    assert (
        src == "measured"
        and r == pytest.approx((240 + 68 * 0.5) / 2.5, rel=1e-3)
        and h == 2.0
    )
    # observations decay: a day later the prior has its say again
    assert rb.rate("figtext", MUSE, now=20 + 86400)[0] < r
    assert B.RateBook(rb.state(), PRIORS).rate("figtext", MUSE, now=20)[
        0
    ] == pytest.approx(r, rel=1e-3)


def test_the_priors_are_the_fleet_catalogs_rates():
    f = _fleet()
    assert B.fleet_priors(f) == PRIORS
    f["hosts"]["box"]["models"][GEMMA]["rates"] = {"repack": "fast"}
    assert any("rates must map known drains" in e for e in F.validate(f))
    assert B.fleet_priors({"hosts": {}}) == {}
    assert B.RateBook().prior("figtext", MUSE) == 0.0, "no catalog rates: no prior"


def test_an_unknown_pair_is_half_the_slowest_known_model():
    assert B.RateBook(priors=PRIORS).prior(
        "figtext", "some-new-model"
    ) == pytest.approx(0.5 * PRIORS[("figtext", MAC)])


# ── the solver ───────────────────────────────────────────────────────


def test_every_limit_holds_and_the_last_queue_gets_the_lanes():
    f = _fleet()
    rb = B.RateBook(priors=PRIORS)
    raw = _raw(translate_chars=5_000_000, figures_all=2000, tables=300, packs=20)
    best, _ = B.best_plan(f, LIMITS, rb, B.profile_queues(raw, "finish_all"),
                          set(), {}, set(), 0.25)  # fmt: skip
    lanes = best.lanes
    assert lanes[("translate", "local")] == 5, "translation is the long pole"
    assert sum(lanes.values()) <= 15
    for host, lim in LIMITS["hosts"].items():
        on = {d: n for (d, h), n in lanes.items() if h == host}
        assert sum(on.values()) <= lim["total"]
        assert all(n <= lim["drains"].get(d, 0) for d, n in on.items())
    vision = lanes.get(("figtext", "local"), 0) + lanes.get(
        ("table_triage", "local"), 0
    )
    cap = F.CATALOG["local"]["muse-glimmer-30b-cuda"]["pools"][
        "vision"
    ]  # 8 since the 2026-10-14 bench
    assert vision <= cap, "the local vision pool's tested concurrency"
    assert sum(n for (d, h), n in lanes.items() if h == "mac" and d in
               ("figtext", "table_triage")) <= 1, "the Mac has one vision seat"  # fmt: skip
    assert all(math.isfinite(t) for t in best.finish_h.values())


def test_a_drain_the_limits_do_not_name_gets_no_lane():
    lim = copy.deepcopy(LIMITS)
    del lim["hosts"]["local"]["drains"]["translate"]
    f = _fleet()
    f["balancer"]["limits"] = lim
    best, _ = B.best_plan(f, lim, B.RateBook(priors=PRIORS),
                          B.profile_queues(_raw(translate_chars=10**6), "finish_all"),
                          set(), {}, set(), 0.25)  # fmt: skip
    assert ("translate", "local") not in best.lanes


def test_disabled_lane_names_cap_their_family():
    opts, _ = B.options_for(_fleet(), {"local": MUSE, "mac": MAC, "box": GEMMA},
                            LIMITS, B.RateBook(priors=PRIORS), {"translate3"})  # fmt: skip
    cap = {(o.drain, o.host): o.cap for o in opts}
    assert (
        cap[("translate", "local")] == 2
    ), "translate, translate2 -- then translate3 is off"


def test_a_swap_is_chosen_when_it_pays_and_only_one_per_cycle():
    f = _fleet(box=GEMMA)
    raw = _raw(translate_chars=20_000_000)
    row = _decide(f, raw)
    assert row["best"]["swaps"] == ["box"] and row["best"]["models"]["box"] == Q35
    assert row["actions"][0] == {"op": "set_model", "host": "box", "model": Q35,
                                 "by": "balancer"}  # fmt: skip
    assert sum(1 for a in row["actions"] if a["op"] == "set_model") == 1


# ── decisions ────────────────────────────────────────────────────────


def test_a_limit_breach_is_fixed_whatever_the_gain():
    lanes = {"figtext": {"local": 3, "mac": 1}, "table_triage": {"mac": 1},
             "translate": {"mac": 1}, "curate": {"local": 5}}  # fmt: skip
    row = _decide(_fleet(lanes=lanes), _raw(figures_all=10, tables=10,
                                             translate_chars=1000, packs=5))  # fmt: skip
    assert row["decision"].startswith(
        "act: current lanes break the limits (mac total 3"
    )
    after = B.apply_actions(_fleet(lanes=lanes), row["actions"])
    mac = sum(n for d, per in after["lanes"].items() for h, n in per.items()
              if h == "mac" and d in ("figtext", "table_triage", "translate"))  # fmt: skip
    assert mac <= 2


def test_a_small_gain_holds_and_dwell_fixes_recent_changes():
    f = _fleet(lanes={"figtext": {"local": 4}})
    raw = _raw(figures_all=1000)
    row = _decide(f, raw)
    assert row["decision"].startswith("hold"), row["decision"]
    assert row["act"] is False and row["actions"] == []
    # a pair changed 10 min ago is held fixed even when the plan would move it
    f2 = _fleet(lanes={"figtext": {"local": 1}, "curate": {"local": 6}})
    raw2 = _raw(figures_all=5000, packs=1)
    held = _decide(f2, raw2, last_change={"figtext|local": 1e9 - 600})
    assert "figtext@local" in held["held"]
    assert not any(a.get("drain") == "figtext" and a["host"] == "local"
                   for a in held["actions"])  # fmt: skip


def test_owed_work_with_no_lane_acts():
    row = _decide(_fleet(lanes={"figtext": {"local": 2}}),
                  _raw(figures_all=100, translate_chars=500_000))  # fmt: skip
    assert row["decision"].startswith("act") and row["act"] is True
    assert any(a.get("drain") == "translate" and a["n"] > 0 for a in row["actions"])


def test_an_idle_host_may_swap_inside_its_swap_dwell():
    f = _fleet(box=PADDLE, lanes={"ocr": {"box": 1}, "translate": {"local": 5}})
    raw = _raw(translate_chars=20_000_000)  # OCR done: paddle has nothing left
    row = _decide(f, raw, last_swap={"box": 1e9 - 600})
    assert "box" in row["idle_hosts"] and row["best"]["models"]["box"] == Q35


def test_work_no_permitted_host_can_serve_never_freezes_the_balancer():
    lim = copy.deepcopy(LIMITS)
    lim["hosts"]["box"]["drains"]["ocr"] = 0
    f = _fleet(lanes={"figtext": {"local": 1}}, min_batch={})  # no batch hold here
    f["balancer"]["limits"] = lim
    row = _decide(f, _raw(ocr_papers=3, figures_all=5000))
    assert row["unservable"] == {"ocr": 60.0}  # 3 papers, in pages
    assert row["decision"].startswith("act"), row["decision"]


def test_ocr_below_its_batch_is_held_and_the_box_goes_back_to_work():
    """Operator, 2026-10-10: OCR waits for 50 papers, so two recovered PDFs no
    longer pin the box to paddle while other work is owed."""
    f = _fleet(box=PADDLE, lanes={"ocr": {"box": 1}, "translate": {"local": 5}})
    row = _decide(f, _raw(ocr_papers=2, translate_chars=20_000_000))
    assert row["held_below_batch"] == {"ocr": 40.0}  # pages
    assert "ocr" not in row["decision"].split("[")[0], "OCR is not staffed as owed"
    assert "[below batch: ocr 40/1000]" in row["decision"]
    assert "box" in row["idle_hosts"] and row["best"]["models"]["box"] == Q35


def test_a_full_ocr_batch_is_owed():
    f = _fleet(box=PADDLE, lanes={"ocr": {"box": 1}, "translate": {"local": 5}})
    row = _decide(f, _raw(ocr_papers=60, translate_chars=20_000_000))
    assert row["held_below_batch"] == {} and row["queues"]["ocr"] == 1200


def test_the_last_ocr_papers_are_never_stranded():
    f = _fleet(lanes={"figtext": {"local": 1}})
    row = _decide(f, _raw(ocr_papers=2))
    assert row["held_below_batch"] == {} and row["queues"]["ocr"] == 40
    assert row["best"]["models"]["box"] == PADDLE


def test_min_batch_is_validated():
    hosts = _fleet()["hosts"]
    errs = B.validate_balancer({"min_batch": {"bogus": 5, "ocr": -1}}, hosts)
    assert any("'bogus' is not balanced" in e for e in errs)
    assert any("min_batch.ocr must be a number >= 0" in e for e in errs)
    assert B.validate_balancer({"min_batch": {"ocr": 50}}, hosts) == []


def test_profiles_change_what_counts():
    raw = _raw(reviews=40, packs=5, ocr_papers=10)
    q = B.profile_queues(raw, "finish_all")
    assert q["reviews"] == 40 and q["packs"] == 5
    q = B.profile_queues(raw, "corpus_ready")
    assert q["packs"] == 5 and "ocr" not in q and "reviews" not in q


# ── the patch op and validation ──────────────────────────────────────


def test_the_balancer_patch_merges_and_must_validate():
    f = _fleet()
    new, _ = F.apply_patch(
        f,
        {
            "op": "balancer",
            "set": {"limits": {"hosts": {"local": {"drains": {"translate": 3}}}}},
        },
    )
    assert new["balancer"]["limits"]["hosts"]["local"]["drains"] == {
        **LIMITS["hosts"]["local"]["drains"],
        "translate": 3,
    }
    assert new["balancer"]["limits"]["total"] == 15, "a merge, not a replace"
    for bad in ({"profile": "fastest"}, {"limits": {"hosts": {"moon": {"total": 1}}}},
                {"limits": {"hosts": {"local": {"drains": {"recover": 1}}}}}, {"period_s": -1}):  # fmt: skip
        with pytest.raises(F.FleetError):
            F.apply_patch(f, {"op": "balancer", "set": bad})


# ── work units: the balanced drains' declared return ─────────────────

#: A productive round's summary with every counter a drain books -- the work
#: verbs _did_work reads, outcomes with tables read -- and no work_units.
_COUNTERS = {
    "attempted": 4, "attempted_papers": 2, "figures": 12, "mined": 9,
    "promoted": 3, "recovered": 2, "chunks": 40,
    "outcomes": [{"paper_key": "a", "outcome": "done", "read": 3}],
}  # fmt: skip


def _drain_flows():
    from agent.loader import load_compiled
    from agent.paths import flows_dir

    flows = load_compiled(flows_dir())
    return {d: flows[f] for d, (f, _) in flow_facts.drain_lanes().items()}


async def _recorded_units(monkeypatch, drain: str, flow_def, summary: dict) -> float:
    """The units WorkerPool._run_flow records for one round of `drain` whose
    action published `summary` under each of its flow's declared returns,
    with the flow result built as the runtime builds it: every drain flow
    ends its round at a noop terminal, so the result is the assembled returns
    alone (a round that found no mission did no work and is not this one)."""
    from agent.loader import assemble_returns
    from agent.models import FlowResult
    from agent.scheduler.worker_pool import Lane, WorkerPool

    assert all(
        s.action == "noop"
        for n, s in flow_def.steps.items()
        if s.terminal and n != "no_mission"
    )
    keys = [k for k in flow_def.returns if k != flow_facts.WORK_UNITS]
    context = {k: dict(summary) for k in keys}

    async def runtime(**kw):
        returns = assemble_returns(kw["flow_def"], "success", context)
        return FlowResult(status="success", returns=returns, context=context)

    monkeypatch.setattr("agent.runtime.execute_flow", runtime)
    lane = Lane(name=drain, flow=flow_def.flow, resource="r")
    pool = WorkerPool(
        effects=object(), lanes=[lane], flow_registry={flow_def.flow: flow_def}
    )
    await pool._run_flow(lane)
    return pool._last_units[drain]


@pytest.mark.parametrize("drain", sorted(B.QUEUES_OF))
def test_a_balanced_drain_returns_its_summarys_work_units(drain):
    flow_def = _drain_flows()[drain]
    (summary_key,) = [k for k in flow_def.returns if k != flow_facts.WORK_UNITS]
    assert flow_def.returns[flow_facts.WORK_UNITS] == {
        "type": "int", "from": f"context.{summary_key}.work_units",
    }  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", sorted(B.QUEUES_OF))
async def test_a_balanced_round_records_the_work_units_it_booked(monkeypatch, drain):
    flow_def = _drain_flows()[drain]
    booked = {**_COUNTERS, "work_units": 7}
    assert await _recorded_units(monkeypatch, drain, flow_def, booked) == 7
    # a decline books none: no counter stands in for it
    declined = {**_COUNTERS, "reason": "nothing unclaimed pending"}
    assert await _recorded_units(monkeypatch, drain, flow_def, declined) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "drain", sorted(set(flow_facts.drain_lanes()) - set(B.QUEUES_OF))
)
async def test_a_network_drain_records_no_work_units(monkeypatch, drain):
    """The drains the balancer does not staff (biblio, recover, discover,
    catalog, ocr_loops, oversize) recorded 0 for every round before their units
    were read from the flows' declarations, and still do -- whatever their
    summaries count, a work_units field included."""
    flow_def = _drain_flows()[drain]
    assert flow_def.lane.pool == "network" and not flow_def.lane.balanced
    for summary in (_COUNTERS, {**_COUNTERS, "work_units": 5}):
        assert await _recorded_units(monkeypatch, drain, flow_def, summary) == 0


@pytest.mark.asyncio
async def test_a_round_through_the_runtime_records_the_flows_work_units():
    """The real runtime resolves the declared return from the summary."""
    from agent.actions.registry import ActionRegistry
    from agent.effects.mock import MockEffects
    from agent.models import StepOutput
    from agent.scheduler.worker_pool import Lane, WorkerPool

    flows = _drain_flows()

    def publishes(key: str, summary: dict):
        async def action(step_input):
            return StepOutput(result=summary, context_updates={key: summary})

        return action

    async def noop(step_input):
        return StepOutput()

    reg = ActionRegistry()
    reg.register("noop", noop)
    reg.register(
        "figtext_drain_batch",
        publishes("figtext_summary", {**_COUNTERS, "work_units": 3}),
    )
    reg.register(
        "ocr_loop_batch", publishes("ocr_loop_summary", {**_COUNTERS, "work_units": 5})
    )
    for drain, units in (("figtext", 3.0), ("ocr_loops", 0.0)):
        flow = flows[drain]
        lane = Lane(name=drain, flow=flow.flow, resource="r")
        pool = WorkerPool(
            effects=MockEffects(), lanes=[lane], flow_registry={flow.flow: flow},
            action_registry=reg, inputs={"working_directory": "/tmp/x"},
        )  # fmt: skip
        assert await pool._run_flow(lane) is True
        assert pool._last_units[drain] == units


def test_a_balanced_lane_without_the_work_units_return_does_not_load():
    from agent.models import FlowDefinition

    base = _drain_flows()["figtext"].model_dump()
    no_return = copy.deepcopy(base)
    del no_return["returns"][flow_facts.WORK_UNITS]
    del no_return["ends"]["success"]["may_return"][flow_facts.WORK_UNITS]
    with pytest.raises(ValueError, match="balanced but it declares no 'work_units'"):
        FlowDefinition.model_validate(no_return)
    not_balanced = copy.deepcopy(base)
    not_balanced["lane"]["balanced"] = False
    with pytest.raises(ValueError, match="declares no balanced lane"):
        FlowDefinition.model_validate(not_balanced)
    FlowDefinition.model_validate(base)


def test_the_balancer_reads_its_drains_queues_and_order_from_the_lanes():
    """One listing: each balanced lane's `balance` block. The order is the one
    the balancer's table had (its options' order, which breaks rate ties),
    and the queues are the table's."""
    assert B.BALANCED == (
        "figtext",
        "table_triage",
        "translate",
        "curate",
        "repack",
        "ocr",
    )
    assert B.QUEUES_OF == {
        "figtext": ("figures",),
        "table_triage": ("tables",),
        "translate": ("translate",),
        "curate": ("reviews", "packs"),
        "repack": ("packs", "repairs"),
        "ocr": ("ocr",),
    }


def _lanes(*lanes):
    return {
        f"{lane['drain']}_drain": {"flow": f"{lane['drain']}_drain", "lane": lane}
        for lane in lanes
    }


def test_two_drains_in_one_place_or_a_balance_missing_is_refused(monkeypatch):
    def lane(drain, order):
        return {
            "drain": drain,
            "pool": "text",
            "balanced": True,
            "balance": {"order": order, "queues": [drain]},
        }

    monkeypatch.setattr(
        flow_facts, "compiled", lambda: _lanes(lane("a", 2), lane("b", 1))
    )
    assert flow_facts.drain_queues() == {"b": ("b",), "a": ("a",)}
    monkeypatch.setattr(
        flow_facts, "compiled", lambda: _lanes(lane("a", 1), lane("b", 1))
    )
    with pytest.raises(flow_facts.FlowFactsError, match="share a place"):
        flow_facts.drain_queues()
    bare = {"drain": "c", "pool": "text", "balanced": True}
    monkeypatch.setattr(flow_facts, "compiled", lambda: _lanes(bare))
    with pytest.raises(flow_facts.FlowFactsError, match="declares no balance"):
        flow_facts.drain_queues()


def test_a_rate_tie_goes_to_the_drain_declared_first():
    """curate (place 4) and repack (place 5) both serve packs. At an equal
    rate the allocator's max() keeps the first option, and options follow the
    declared order: the one lane goes to curate. Reversed, it would go to
    repack, which is why the order is declared rather than left to the
    compiled order (curate_drain compiles before figtext_drain)."""
    packers = [d for d in B.BALANCED if "packs" in B.QUEUES_OF[d]]
    assert packers == ["curate", "repack"]
    opts = [B.Option(d, "local", "m", 2.0, 3, "", B.QUEUES_OF[d]) for d in packers]
    limits = {"total": 1, "hosts": {"local": {"total": 1}}}
    assert B.allocate(opts, {}, {"packs": 10.0}, limits, {}) == {("curate", "local"): 1}
    assert B.allocate(opts[::-1], {}, {"packs": 10.0}, limits, {}) == {
        ("repack", "local"): 1
    }


# ── the in-mission cycle ─────────────────────────────────────────────


class _Pool:
    def __init__(self, samples):
        self.samples = samples
        self._stopping = None

    def take_work_samples(self):
        out, self.samples = self.samples, []
        return out


class _Fx:
    def __init__(self, fleet, root):
        self._fleet = fleet
        self.working_directory = str(root)
        self.events = []

    async def push_event(self, ev):
        self.events.append(ev.payload)


class _Sup:
    def __init__(self, pool, fx):
        self.pool, self.effects, self._idled = pool, fx, set()


@pytest.mark.asyncio
async def test_a_cycle_learns_logs_and_acts_through_fleet_events(tmp_path, monkeypatch):
    from agent.scheduler.worker_pool import WorkSample

    (tmp_path / ".agent").mkdir()
    f = _fleet(lanes={"figtext": {"local": 1}})
    fx = _Fx(f, tmp_path)
    import time

    samples = [
        WorkSample(time.time(), "figtext", "figtext_drain", "local", MUSE, 12, 360)
    ]
    bal = B.Balancer(_Sup(_Pool(samples), fx))

    async def queues(effects):
        return _raw(figures_all=3000, translate_chars=2_000_000)

    monkeypatch.setattr(B, "measure_queues", queues)
    row = await bal.cycle()
    assert row["decision"].startswith("act")
    assert fx.events and all(e.get("by") == "balancer" for e in fx.events)
    assert bal.rates.rate("figtext", MUSE)[2] > 0, "the round was booked"
    logged = [
        json.loads(x)
        for x in (tmp_path / ".agent" / "balancer.jsonl").read_text().splitlines()
    ]
    assert logged[-1]["decision"] == row["decision"] and "rates" in logged[-1]
    state = json.loads((tmp_path / ".agent" / "balancer_state.json").read_text())
    assert "figtext|" + MUSE in state["rates"]["obs"]
    # the next tick inside the period does nothing
    assert await bal.cycle() is None


@pytest.mark.asyncio
async def test_a_disabled_balancer_learns_but_never_acts(tmp_path, monkeypatch):
    (tmp_path / ".agent").mkdir()
    f = _fleet(lanes={"figtext": {"local": 1}})
    f["balancer"]["enabled"] = False
    fx = _Fx(f, tmp_path)
    bal = B.Balancer(_Sup(_Pool([]), fx))

    read = []

    async def queues(effects):  # observed, not raised: cycle() holds on any error
        read.append(effects)
        return {}

    monkeypatch.setattr(B, "measure_queues", queues)
    assert await bal.cycle() is None and fx.events == []
    assert read == [], "a disabled balancer reads no queues"


# ── the CLI ───────────────────────────────────────────────────────────


def test_the_cli_queues_balancer_changes(tmp_path, capsys):
    import argparse

    from agent.scheduler.fleet_cli import cmd_mission_fleet

    from agent.persistence.manager import PersistenceManager
    from agent.persistence.models import MissionConfig, MissionState

    pm = PersistenceManager(str(tmp_path))
    pm.save_mission(MissionState(objective="x", config=MissionConfig(
        working_directory=str(tmp_path), fleet=_fleet())))  # fmt: skip

    def run(action, *values, file=None):
        cmd_mission_fleet(argparse.Namespace(
            working_dir=str(tmp_path), fleet_command="balancer",
            balancer_action=action, values=list(values), file=file))  # fmt: skip

    run("profile", "corpus_ready")
    run("limit", "local", "translate", "3")
    run("off")
    ops = [e.payload for e in pm.read_events()]
    assert ops == [
        {"op": "balancer", "set": {"profile": "corpus_ready"}},
        {
            "op": "balancer",
            "set": {"limits": {"hosts": {"local": {"drains": {"translate": 3}}}}},
        },
        {"op": "balancer", "set": {"enabled": False}},
    ]
    with pytest.raises(SystemExit):
        run("limit", "moon", "9")  # an unknown host: rejected, nothing queued
    assert len(pm.read_events()) == 3
    run("show")
    assert "balancer: ON" in capsys.readouterr().out


def test_a_round_is_booked_to_the_model_it_started_on():
    from agent.scheduler.worker_pool import Lane, WorkerPool

    class _E:
        _fleet = {"hosts": {"box": {"model": PADDLE}}}

    pool = WorkerPool(effects=_E(), lanes=[])
    lane = Lane(
        "repack_r1", "repack_drain", "any@box", domain="repack_remote", host="box"
    )
    pool._last_units["repack_r1"] = 1.0
    pool._sample(lane, 300.0, GEMMA)  # swapped to paddle while the pack ran
    (s,) = pool.take_work_samples()
    assert s.model == GEMMA and s.units == 1.0


def test_ocr_arriving_inside_the_swap_dwell_never_freezes_other_decisions():
    """18:15Z 2026-10-08: one OCR paper while the box translated inside its
    swap dwell made every plan "never" -- the balancer held everything."""
    f = _fleet(
        box=Q35, lanes={"translate": {"box": 1, "local": 5}, "figtext": {"local": 1}}
    )
    raw = _raw(translate_chars=8_000_000, figures_all=3000, ocr_papers=1)
    row = _decide(f, raw, last_swap={"box": 1e9 - 600})
    assert row["current"]["finish_h"]["ocr"] is not None, "deferred, not never"
    assert row["decision"].startswith("act"), row["decision"]
    assert any(a.get("drain") == "figtext" for a in row["actions"])
    assert not any(a["op"] == "set_model" for a in row["actions"])


def test_one_ocr_paper_waits_rather_than_pulling_the_box_off_heavy_translation():
    f = _fleet(box=Q35, lanes={"translate": {"box": 1, "local": 5}})
    row = _decide(f, _raw(translate_chars=8_000_000, ocr_papers=1))
    assert row["best"]["models"]["box"] == Q35 and not row["best"]["swaps"]
    # ...and once translation is done the box is idle: it swaps for the OCR
    done = _decide(f, _raw(ocr_papers=1), last_swap={"box": 1e9 - 600})
    assert done["best"]["models"]["box"] == PADDLE


# ── intake accounting (2026-10-08) ───────────────────────────────────

RATIOS = {"r_p_acc": 0.5, "r_figs_per_new": 20.0, "r_tables_per_acc": 4.0,
          "r_p_ling": 0.2, "r_chars_per_ling": 100_000.0}  # fmt: skip


def test_future_inflow_carries_what_unreviewed_papers_will_bring():
    raw = _raw(ocr_papers=10, **RATIOS)
    raw.update(unreviewed=4, reviews_waiting=1, unrev_heavy_figs=100,
               unrev_tables=6, unrev_lingual_chars=50_000)  # fmt: skip
    f = B.future_inflow(raw, "finish_all")
    assert f["figures"] == 10 * 20 + 0.5 * 100
    assert f["tables"] == 10 * 0.5 * 4 + 0.5 * 6
    assert f["translate"] == 10 * 0.5 * 0.2 * 100_000 + 0.5 * 50_000
    assert f["reviews"] == 10 + 1  # every OCR'd paper, + one waiting on figures
    assert f["packs"] == 10 * 0.5 + 0.5 * 4  # every paper not through review
    assert B.future_inflow(raw, "corpus_ready") == {}, "accepted papers only"


def test_a_stage_cannot_empty_before_the_one_feeding_it():
    opts = [B.Option("curate", "local", MUSE, 10.0, 6, "text@local"),
            B.Option("ocr", "box", PADDLE, 1.0, 2, "")]  # fmt: skip
    lanes = {("curate", "local"): 1, ("ocr", "box"): 1}
    queues = {"reviews": 10.0, "ocr": 20.0}
    bind: dict = {}
    t = B.finish_hours(lanes, opts, queues, items={"reviews": 1.0}, binding=bind)
    assert t["ocr"] == 20.0 and t["reviews"] == pytest.approx(20.0 + 1 / 10)
    assert bind == {"reviews": "ocr"}, "reviews are held back by OCR"


def test_a_batch_staffs_the_follow_on_work_before_it_arrives():
    """Tight limit, a backlog of figures, a batch that brings reviews and
    packs: the old logic staffs what is owed now, intake accounting staffs
    what the batch will need -- and says how long it really takes."""
    f = _fleet(box=PADDLE, lanes={"ocr": {"box": 2}, "figtext": {"local": 2}})
    f["balancer"]["limits"]["hosts"]["local"]["total"] = 4
    ratios = dict(RATIOS, r_figs_per_new=0.0, r_tables_per_acc=0.0, r_p_ling=0.0)
    raw = _raw(ocr_papers=500, figures_all=1500, **ratios)
    raw.update(unreviewed=0, reviews_waiting=0)
    new = _decide(f, raw)
    old = B.decide(f, raw, B.RateBook(priors=PRIORS), disabled=set(), last_change={}, last_swap={},
                   swappable={"mac", "box"}, now=1e9, intake=False)  # fmt: skip
    assert new["best"]["lanes"].get("curate@local", 0) > old["best"]["lanes"].get(
        "curate@local", 0
    ), (new["best"]["lanes"], old["best"]["lanes"])
    assert new["future"]["reviews"] == 500 and new["future"]["packs"] == 500 * 0.5
    # the honest ETA: OCR alone said ~42 h, the batch's reviews and packs ~60 h
    # (66 h before the solver was seeded and moved lanes after the fill)
    assert new["best"]["makespan_h"] > 1.4 * old["best"]["makespan_h"]
    assert new["best"]["makespan_backlog_h"] <= new["best"]["makespan_h"]


def test_a_burst_is_a_jump_not_drift_and_lifts_the_swap_dwell():
    assert B.bursts({}, _raw(ocr_papers=500)) == [], "no baseline on the first cycle"
    assert B.bursts(_raw(ocr_papers=3), _raw(ocr_papers=10)) == [], "under the floor"
    jump = B.bursts(_raw(ocr_papers=3), _raw(ocr_papers=503))
    assert jump and jump[0].startswith("ocr_papers")
    f = _fleet(box=Q35, lanes={"translate": {"box": 1, "local": 5}})
    raw = _raw(ocr_papers=503, translate_chars=1_000_000, **RATIOS)
    held = _decide(f, raw, last_swap={"box": 1e9 - 600})
    lifted = _decide(f, raw, last_swap={"box": 1e9 - 600}, burst=jump)
    assert held["best"]["models"]["box"] == Q35, "inside the swap dwell"
    assert lifted["best"]["models"]["box"] == PADDLE and lifted["burst"] == jump


def test_the_rebalance_moves_lanes_to_the_bottleneck_within_limits():
    opts = [B.Option("translate", "local", MUSE, 100.0, 5, "text@local"),
            B.Option("curate", "local", MUSE, 1.0, 6, "text@local")]  # fmt: skip
    lim = {"total": 4, "hosts": {"local": {"total": 4}}}
    bad = {("translate", "local"): 3, ("curate", "local"): 1}
    queues = {"translate": 300.0, "reviews": 8.0}
    fixed_up = B._rebalance(
        bad, opts, {"text@local": 9}, queues, lim, {}, None, 0.0, None
    )
    # 1 translate (3 h) + 3 curate (2.7 h) beats 3+1 (8 h) and 2+2 (4 h)
    assert fixed_up == {("translate", "local"): 1, ("curate", "local"): 3}
    assert B._feasible(fixed_up, opts, {"text@local": 9}, lim)


# ── mission fleet eta (2026-10-08) ───────────────────────────────────


def _cycle(at, ms, backlog_ms=None, profile="finish_all", finish=None, **extra):
    cur = {"makespan_h": ms, "finish_h": finish or {"papers": ms, "figures": ms - 1}}
    if backlog_ms is not None:
        cur["makespan_backlog_h"] = backlog_ms
    return {"at": at, "profile": profile, "current": cur, "decision": "hold: x",
            "queues": {"papers": 50.0, "figures": 2000.0},
            "future": {"papers": 4.0}, "best": {"makespan_h": ms}, **extra}  # fmt: skip


def test_the_eta_ages_the_last_estimate_and_names_the_bottleneck():
    rep = B.eta_report([_cycle(1e9, 11.0, 10.5)], now=1e9 + 1800)
    assert rep["hours_left"] == 10.5 and rep["hours_left_backlog_only"] == 10.0
    assert rep["bottleneck"] == "papers" and rep["finish_at"] == 1e9 + 11 * 3600
    lines = B.format_eta(rep)
    assert lines[0].startswith("Hours left: 10.5 h") and "<- bottleneck" in "\n".join(
        lines
    )


def test_the_trend_compares_like_with_like():
    rows = [
        _cycle(1e9 - 7200, 30.0),  # an older estimator (no backlog-only field)
        _cycle(1e9 - 7200, 13.0, 12.5, profile="corpus_ready"),  # another profile
        _cycle(1e9 - 7000, 13.0, 12.6),  # comparable, ~2 h back
        _cycle(1e9, 11.0, 10.6),
    ]
    t = B.eta_report(rows, now=1e9)["trend"]
    assert t["estimate_then_h"] == 13.0 and t["fell_h"] == 2.0
    assert t["pace"] == pytest.approx(2.0 / (7000 / 3600), abs=0.01)
    assert "trend" not in B.eta_report(
        rows[:2] + rows[3:], now=1e9
    ), "nothing comparable"


def test_owed_work_with_no_lane_reads_never():
    row = _cycle(1e9, None, finish={"papers": None, "figures": 3.0})
    rep = B.eta_report([row], now=1e9)
    assert rep["hours_left"] is None and rep["never"] == ["papers"]
    assert B.format_eta(rep)[0].startswith("Hours left: NEVER")
    assert B.eta_report([], now=1e9) == {
        "error": "no balancer cycle with a projection yet"
    }


def test_the_cli_reports_the_eta(tmp_path, capsys):
    import argparse

    from agent.scheduler.fleet_cli import cmd_mission_fleet

    from agent.persistence.manager import PersistenceManager
    from agent.persistence.models import MissionConfig, MissionState

    pm = PersistenceManager(str(tmp_path))
    pm.save_mission(MissionState(objective="x", config=MissionConfig(
        working_directory=str(tmp_path), fleet=_fleet())))  # fmt: skip
    (tmp_path / ".agent" / "balancer.jsonl").write_text(
        json.dumps(_cycle(__import__("time").time(), 9.0, 8.5)) + "\n"
    )
    cmd_mission_fleet(argparse.Namespace(working_dir=str(tmp_path), fleet_command="eta",
                                         fresh=False, json=False))  # fmt: skip
    out = capsys.readouterr().out
    assert out.startswith("Hours left: 9.0 h") and "backlog alone: 8.5 h" in out


# ── review/pack stages, calibrated acceptance, lending (2026-10-11) ──────


def _verdict(key, ok, at, label=None, rearm_at="2026-10-11T00:00"):
    r = {"paper_key": key, "review_status": "accepted" if ok else "denied",
         "charter_review": {"at": at}}  # fmt: skip
    if label:
        r["rearm"] = {"at": rearm_at, "screen": {"label": label}}
    return r


def test_acceptance_reads_recent_fresh_verdicts_and_each_cohort_apart():
    db = {f"old{i}": {"review_status": "accepted"} for i in range(60)}  # no timestamp
    db.update(
        {f"f{i}": _verdict(f"f{i}", i < 40, f"2026-10-11T{i:04d}") for i in range(100)}
    )
    db.update(
        {
            f"l{i}": _verdict(f"l{i}", i < 6, "2026-10-11T05", "likely")
            for i in range(10)
        }
    )
    # a re-armed paper's verdict from BEFORE the re-arm is not its cohort's
    db["stale"] = _verdict("stale", True, "2026-10-10T01", "possible")
    p_fresh, p_life, cohorts = B.acceptance(db)
    assert p_life == pytest.approx(107 / 171)
    assert p_fresh == pytest.approx(
        (40 + p_life * B.ACCEPT_PRIOR_N) / (100 + B.ACCEPT_PRIOR_N)
    )
    assert cohorts["likely"] == pytest.approx((6 + p_fresh * 20) / 30)
    assert "possible" not in cohorts, "no verdict since its re-arm: the fresh rate"


def test_unreviewed_papers_count_at_their_own_acceptance_chance():
    raw = _raw(ocr_papers=0, **RATIOS)
    raw.update(unreviewed=10, unrev_tables=100, unrev_exp_tables=20.0,
               unrev_exp_accepts=3.0, unrev_exp_lingual_chars=0.0, unrev_exp_heavy_figs=0.0)  # fmt: skip
    f = B.future_inflow(raw, "finish_all")
    assert f["tables"] == 20.0 and f["packs"] == 3.0, "the weighted sums, not p x raw"


def test_review_feeds_the_stages_it_brings_work_to():
    up = B.chain_upstream(
        _raw(unrev_exp_heavy_figs=0.0), {"tables": 50.0, "translate": 0.0}
    )
    assert "reviews" in up["tables"] and "reviews" not in up["translate"]
    assert (
        "reviews" not in up["figures"]
    ), "figures read before review do not wait for it"
    assert "reviews" in B.chain_upstream(_raw(unrev_exp_heavy_figs=40.0), {})["figures"]
    # the papers only a larger seat reviews are packed after their review too (2026-10-15)
    assert up["packs"] == (
        "ocr",
        "reviews",
        "reviews_big",
        "figures",
        "tables",
        "translate",
    )


def test_a_slow_review_holds_its_tables_back_and_gets_the_lane():
    opts = [B.Option("curate", "local", MUSE, 10.0, 6, "text@local"),
            B.Option("table_triage", "local", MUSE, 100.0, 3, "vision@local")]  # fmt: skip
    queues = {"reviews": 200.0, "tables": 300.0}
    up = {**B.UPSTREAM, "tables": ("ocr", "reviews")}
    bind: dict = {}
    lanes = {("curate", "local"): 1, ("table_triage", "local"): 3}
    t = B.finish_hours(lanes, opts, queues, items={"reviews": 1.0, "tables": 4.0},
                       binding=bind, upstream=up)  # fmt: skip
    assert t["reviews"] == 20.0 and t["tables"] == pytest.approx(20.0 + 4 / 300)
    assert bind == {
        "tables": "reviews"
    }, "300 tables in 1 h of triage wait on 20 h of review"
    got = B.allocate(opts, {"text@local": 9, "vision@local": 5}, queues,
                     {"total": 9, "hosts": {"local": {"total": 9}}}, {},
                     items={"reviews": 1.0, "tables": 4.0}, upstream=up)  # fmt: skip
    assert got[("curate", "local")] == 6, got


def test_curate_shares_its_lanes_between_reviews_and_packs():
    opts = [B.Option("curate", "local", MUSE, 10.0, 6, "text@local"),
            B.Option("repack", "box", GEMMA, 5.0, 1, "any@box")]  # fmt: skip
    t = B.finish_hours({("curate", "local"): 2, ("repack", "box"): 1}, opts,
                       {"reviews": 100.0, "packs": 50.0})  # fmt: skip
    assert t["reviews"] == 5.0 and t["packs"] == pytest.approx(150 / 25)


def test_idle_lanes_are_lent_within_their_host_and_seat_pool():
    opts = [B.Option("translate", "local", MUSE, 100.0, 5, "text@local"),
            B.Option("curate", "local", MUSE, 10.0, 6, "text@local"),
            B.Option("table_triage", "local", MUSE, 20.0, 3, "vision@local"),
            B.Option("figtext", "local", MUSE, 90.0, 4, "vision@local"),
            B.Option("figtext", "mac", MAC, 60.0, 1, "vision@mac")]  # fmt: skip
    lanes = {("translate", "local"): 4, ("curate", "local"): 3,
             ("table_triage", "local"): 3, ("figtext", "local"): 2}  # fmt: skip
    backlog = {
        "translate": 120.0,
        "reviews": 700.0,
        "packs": 5.0,
        "tables": 0.0,
        "figures": 2000.0,
    }
    out, loans = B.lend_idle_lanes(lanes, opts, backlog, 0.75)
    # translate keeps 2 (120 chars need 1.6 lanes over 45 min); 2 go to curate
    assert out[("translate", "local")] == 2 and out[("curate", "local")] == 5
    # triage owes nothing: it keeps ONE lane for arrivals, two read figures
    assert out[("table_triage", "local")] == 1 and out[("figtext", "local")] == 4
    assert ("figtext", "mac") not in out, "never across hosts"
    assert sum(out.values()) == sum(lanes.values())
    assert {(x.lender, x.borrower, x.n) for x in loans} == {
        (("translate", "local"), ("curate", "local"), 2),
        (("table_triage", "local"), ("figtext", "local"), 2)}  # fmt: skip
    frozen_out, frozen_loans = B.lend_idle_lanes(
        lanes, opts, backlog, 0.75, frozen={("curate", "local")}
    )
    assert frozen_out[("curate", "local")] == 3 and all(
        x.borrower != ("curate", "local") for x in frozen_loans
    ), "a pair inside the dwell neither lends nor borrows"
    assert B.undo_loans(out, loans)[0] == lanes
    assert B.undo_loans({("translate", "local"): 2}, loans)[1] == [], "undone by hand"


def _tie_loans() -> list[tuple]:
    """Two idle lenders of equal rate on one host and seat pool, nothing owed to
    either, and a borrower with room for one more lane."""
    opts = [B.Option(d, "local", MUSE, 10.0, cap, "text@local")
            for d, cap in (("translate", 5), ("table_triage", 5), ("curate", 2))]  # fmt: skip
    lanes = {("translate", "local"): 2, ("table_triage", "local"): 2, ("curate", "local"): 1}  # fmt: skip
    _, loans = B.lend_idle_lanes(lanes, opts, {"reviews": 700.0}, 0.75)
    return [(x.lender[0], x.borrower[0], x.n) for x in loans]


@pytest.mark.parametrize("seed", range(6))
def test_a_tie_between_idle_lenders_goes_to_the_drain_declared_first(seed):
    """table_triage is declared before translate, so at an equal rate it lends.
    The loan step used to take the drains from a set, so the lender followed the
    hash seed (2026-12-13 audit: translate under seeds 0, 3 and 4, table_triage
    under 1, 2 and 5): a restarted mission could lend from the other drain, and
    the dwell logic saw a change that was not real. A process's seed is fixed
    when it starts, so each seed runs in its own interpreter."""
    from tests.conftest import REPO_ROOT

    assert B.BALANCED.index("table_triage") < B.BALANCED.index("translate")
    run = subprocess.run(
        [sys.executable, "-c", "from tests.test_balancer import _tie_loans; print(_tie_loans())"],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONHASHSEED": str(seed)},
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert run.stdout.strip() == str([("table_triage", "curate", 1)])


def _lending_case():
    f = _fleet(box=PADDLE, lanes={"translate": {"local": 4}, "curate": {"local": 3},
                                  "figtext": {"local": 2}, "table_triage": {"local": 3},
                                  "ocr": {"box": 2}})  # fmt: skip
    raw = _raw(
        reviews=600, translate_chars=50_000, figures_all=3000, ocr_papers=60, **RATIOS
    )
    raw.update(unreviewed=600, reviews_waiting=0, unrev_exp_accepts=300.0,
               unrev_exp_tables=4000.0, unrev_exp_lingual_chars=20_000_000.0,
               unrev_exp_heavy_figs=0.0)  # fmt: skip
    return f, raw


def test_lent_lanes_count_at_their_lender_and_the_loans_hold_steady():
    f, raw = _lending_case()
    row = _decide(f, raw)
    assert row["loans"] and row["actions"], row["decision"]
    assert row["estimator"] == B.ESTIMATOR
    assigned = row["assigned"]
    assert assigned.get("curate@local", 0) > row["best"]["lanes"].get("curate@local", 0)
    f2 = B.apply_actions(f, row["actions"])
    row2 = _decide(f2, raw, loans=row["loans"])
    assert row2["actions"] == [], row2["decision"]
    assert row2["loans"] == row["loans"]
    assert row2["current"]["lanes_long_run"] == row["best"]["lanes"]
    assert (
        row2["current"]["makespan_h"] == row["best"]["makespan_h"]
    ), "the projection (and the runway discovery reads) is the long-run lanes'"
    # the predicted translation arrives: translate's loans come back
    raw3 = dict(raw, translate_chars=6_000_000)
    row3 = _decide(f2, raw3, loans=row2["loans"])
    assert all(x["lender"] != "translate@local" for x in row3["loans"]), row3[
        "decision"
    ]
    assert (
        row3["assigned"]["translate@local"]
        > row2["current"]["lanes"]["translate@local"]
    )


def test_a_loan_inside_the_dwell_stands():
    f, raw = _lending_case()
    row = _decide(f, raw)
    f2 = B.apply_actions(f, row["actions"])
    changed = {f"{a['drain']}|{a['host']}": 1e9 - 60 for a in row["actions"]}
    raw3 = dict(raw, translate_chars=6_000_000)
    row3 = _decide(f2, raw3, loans=row["loans"], last_change=changed)
    assert row3["loans"] == row["loans"] and row3["actions"] == [], row3["decision"]


def test_the_eta_trend_compares_one_estimator_with_itself():
    def r(at, ms, est):
        return {"at": at, "profile": "finish_all", "estimator": est,
                "current": {"makespan_h": ms, "makespan_backlog_h": 1.0, "finish_h": {}}}  # fmt: skip

    rows = [r(1e9, 60.0, None), r(1e9 + 7200, 45.0, B.ESTIMATOR)]
    assert "trend" not in B.eta_report(
        rows, now=1e9 + 7200
    ), "a new estimator is not progress"


# ── seeded plans and idle hosts (operator, 2026-10-11) ────────────────

LIVE_LIMITS = {"total": 24, "hosts": {
    "local": {"total": 12, "drains": {"curate": 6, "translate": 5, "figtext": 4,
                                      "table_triage": 3, "ocr": 0}},
    "mac": {"total": 8, "drains": {"figtext": 1, "table_triage": 1, "translate": 4,
                                   "curate": 4}},
    "box": {"total": 4, "drains": {"ocr": 2, "repack": 1, "translate": 4}}}}  # fmt: skip
Q35B, QNB = "qwen3.5-9b-3060-batched", "qwen3-next-80b-a3-batched"
LIVE_RATES = {("curate", MUSE): 14.36, ("curate", QNB): 0.5, ("figtext", MUSE): 78.3,
              ("figtext", MAC): 95.69, ("ocr", PADDLE): 17.51, ("repack", GEMMA): 4.4,
              ("table_triage", MUSE): 20.24, ("table_triage", MAC): 18.69,
              ("translate", MUSE): 111_061.0, ("translate", MAC): 65_993.0,
              ("translate", QNB): 38_000.0, ("translate", Q35B): 34_000.0}  # fmt: skip


def _live_1907(**raw_over):
    """The live cycle of 2026-10-11 19:07Z: the lane dwell had just expired,
    nothing was pinned, and the from-scratch solver scored 63.0 h against the
    running lanes' 48.2 h (live rates as priors)."""
    lanes = {"curate": {"local": 3}, "figtext": {"local": 2}, "ocr": {"box": 2},
             "table_triage": {"local": 3, "mac": 1}, "translate": {"local": 4}}  # fmt: skip
    f = _fleet(box=PADDLE, lanes=lanes)
    f["balancer"]["limits"] = copy.deepcopy(LIVE_LIMITS)
    raw = {"figures_all": 1435.0, "figures_accepted": 487.0, "tables": 60.0,
           "translate_chars": 804_993.0, "reviews": 611.0, "packs": 34.0,
           "ocr_papers": 83, "unreviewed": 635.0, "reviews_waiting": 24.0,
           "unrev_heavy_figs": 6186.0, "unrev_tables": 7810.0,
           "unrev_lingual_chars": 35_701_420.0, "unrev_exp_accepts": 291.876,
           "unrev_exp_heavy_figs": 2971.585, "unrev_exp_tables": 3595.312,
           "unrev_exp_lingual_chars": 15_936_058.887, "papers_all": 645.0,
           "r_p_acc": 0.49976, "r_p_acc_lifetime": 0.5988, "r_p_acc_likely": 0.58477,
           "r_p_acc_possible": 0.3333, "r_figs_per_new": 18.528,
           "r_tables_per_acc": 4.14456, "r_p_ling": 0.17636,
           "r_chars_per_ling": 127_485.7}  # fmt: skip
    raw.update(raw_over)
    raw.setdefault("ocr_pages", raw["ocr_papers"] * B.SIM_PAGES_PER_PAPER)
    return B.decide(f, raw, B.RateBook(priors=LIVE_RATES), disabled=set(),
                    last_change={}, last_swap={}, swappable={"mac", "box"}, now=1e9)  # fmt: skip


def test_the_plan_is_never_worse_than_the_lanes_running():
    row = _live_1907()
    assert row["best"]["makespan_h"] <= row["current"]["makespan_h"] + 1e-6, (
        row["best"],
        row["current"],
    )
    assert row["decision"].startswith("hold"), row["decision"]
    # what the from-scratch solver lost: the Mac's vision seat on tables
    assert row["best"]["lanes"].get("table_triage@mac") == 1


def test_an_idle_host_takes_owed_work_when_the_makespan_is_set_elsewhere():
    """OCR drained, the makespan set by tables -> packs on local muse: no plan
    shortens it, but the box's batched translate clears the work owed now
    sooner and frees local lanes for reviews."""
    row = _live_1907(ocr_papers=0)
    assert row["decision"].startswith("act: idle host takes work"), row["decision"]
    assert row["best"]["models"]["box"] == Q35B and row["best"]["swaps"] == ["box"]
    assert row["best"]["lanes"]["translate@box"] == 4
    assert row["best"]["makespan_h"] <= row["current"]["makespan_h"] + 1e-6
    assert row["best"]["makespan_backlog_h"] < row["current"]["makespan_backlog_h"]
    assert {"op": "set_model", "host": "box", "model": Q35B, "by": "balancer"} in (
        row["actions"]
    )
    # ...and an OCR batch still owed keeps the box on paddle
    owed = _live_1907(ocr_papers=60)
    assert owed["best"]["models"]["box"] == PADDLE and not owed["best"]["swaps"]


def test_an_idle_host_never_swaps_into_more_idleness():
    """Nothing the box's other models serve is owed now: it stays put rather
    than swap for predicted work."""
    row = _live_1907(ocr_papers=0, translate_chars=0, packs=0)
    assert not any(a.get("op") == "set_model" for a in row["actions"]), row["actions"]
    assert "idle host" not in row["decision"]


def test_the_rebalance_clears_owed_work_when_the_makespan_cannot_move():
    tl = B.Option("translate", "local", MUSE, 100.0, 5, "text@local")
    cl = B.Option("curate", "local", MUSE, 1.0, 6, "text@local")
    tb = B.Option("translate", "box", Q35B, 100.0, 4, "any@box")
    tt = B.Option("table_triage", "local", MUSE, 1.0, 3, "vision@local")
    opts, groups = [tl, cl, tb, tt], {"text@local": 9, "any@box": 4, "vision@local": 3}
    lim = {"total": 20, "hosts": {"local": {"total": 6}, "box": {"total": 4}}}
    lanes = {("translate", "local"): 2, ("curate", "local"): 1,
             ("translate", "box"): 2, ("table_triage", "local"): 3}  # fmt: skip
    queues = {"tables": 30.0, "translate": 400.0, "reviews": 2.0}  # tables: 10 h, fixed
    backlog = {"translate": 400.0, "reviews": 2.0}
    args = (opts, groups, queues, lim, {}, None, 0.0, None)
    assert B._rebalance(dict(lanes), *args) == lanes, "no makespan to gain"
    moved = B._rebalance(dict(lanes), *args, backlog=backlog)
    # owed work 2 h -> 1.33 h: one local translate lane goes to reviews
    assert moved == {**lanes, ("translate", "local"): 1, ("curate", "local"): 2}


# ── OCR in pages (operator, 2026-10-11) ───────────────────────────────


def test_the_ocr_batch_is_measured_in_pages_not_papers():
    """28 screened theses (6,582 pages) were 'below the 50-paper batch' and
    would have parked behind a translation swap; two short papers still wait."""
    f = _fleet(box=PADDLE, lanes={"ocr": {"box": 1}, "translate": {"local": 5}})
    theses = _decide(f, _raw(ocr_papers=28, ocr_pages=6582, translate_chars=20_000_000))
    assert theses["held_below_batch"] == {} and theses["queues"]["ocr"] == 6582
    assert theses["best"]["models"]["box"] == PADDLE
    notes = _decide(f, _raw(ocr_papers=2, ocr_pages=30, translate_chars=20_000_000))
    assert notes["held_below_batch"] == {"ocr": 30.0}
    # downstream work is still predicted per PAPER: each brings a review
    assert theses["future"]["reviews"] == 28


def test_rates_booked_in_papers_are_dropped_when_ocr_moves_to_pages():
    old = {
        "obs": {"ocr|" + PADDLE: [40.0, 4.0, 1e9], "figtext|" + MUSE: [200.0, 2.0, 1e9]}
    }
    book = B.RateBook(old, PRIORS)
    assert ("ocr|" + PADDLE) not in book.obs, "papers/h never mixes into pages/h"
    assert ("figtext|" + MUSE) in book.obs
    assert book.rate("ocr", PADDLE, now=1e9)[0] == PRIORS[("ocr", PADDLE)]
    book.add("ocr", PADDLE, 300.0, 3600.0, now=1e9)
    again = B.RateBook(book.state(), PRIORS)
    assert ("ocr|" + PADDLE) in again.obs and book.state()["units"] == {"ocr": "pages"}


# ── missed-window repairs; holds once intake is closed (2026-10-12) ──────


def test_missed_window_repairs_send_the_box_to_gemma():
    """331 missed windows in 183 accepted papers were invisible to the plan, so
    the box stayed on translation and never repaired them."""
    f = _fleet(box=Q35, lanes={"translate": {"box": 1}, "curate": {"local": 5}})
    row = _decide(f, _raw(repairs=60, translate_chars=50_000))
    assert row["queues"]["repairs"] == 60
    assert row["best"]["models"]["box"] == GEMMA
    assert row["best"]["lanes"].get("repack@box") == 1


def test_repairs_wait_for_the_packs_the_repack_lane_takes_first():
    opts = [
        B.Option("repack", "box", GEMMA, 4.0, 1, ""),
        B.Option("curate", "local", MUSE, 4.0, 5, ""),
    ]
    lanes = {("repack", "box"): 1, ("curate", "local"): 1}
    out = B.finish_hours(lanes, opts, {"packs": 8.0, "repairs": 8.0})
    assert out["packs"] == 1.0  # 8 packs at 8/h (curate + repack)
    assert (
        out["repairs"] == 3.0
    )  # the repack lane's 4 packs first, then 8 repairs, at 4/h
    alone = B.finish_hours({("repack", "box"): 1}, opts, {"repairs": 8.0})
    assert alone["repairs"] == 2.0


def test_a_batch_hold_lifts_once_intake_is_closed():
    f = _fleet(box=PADDLE, lanes={"ocr": {"box": 1}, "translate": {"local": 5}})
    raw = _raw(ocr_papers=2, translate_chars=20_000_000)
    assert _decide(f, raw)["held_below_batch"] == {"ocr": 40.0}
    row = _decide(f, raw, intake_open=False)
    assert row["held_below_batch"] == {} and row["queues"]["ocr"] == 40


def test_intake_is_open_unless_every_pdf_lane_is_shut(tmp_path):
    assert B.intake_is_open(str(tmp_path))  # no state: as before
    (tmp_path / ".agent").mkdir()
    st = tmp_path / ".agent" / "intake_state.json"
    st.write_text(
        json.dumps({"lanes": {"catalog": 0, "recover": 0, "discover": 0, "biblio": 0}})
    )
    assert not B.intake_is_open(str(tmp_path))
    st.write_text(
        json.dumps({"lanes": {"catalog": 0, "recover": 1, "discover": 0, "biblio": 0}})
    )
    assert B.intake_is_open(str(tmp_path))
    st.write_text("{torn")
    assert B.intake_is_open(str(tmp_path))


@pytest.mark.asyncio
async def test_measure_queues_counts_papers_owing_missed_windows():
    from agent.effects.mock import MockEffects

    def rec(key, outcomes):
        return {"paper_key": key, "title": key, "review_status": "accepted", "pack_status": "packed",
                "extraction_status": "extracted", "md_path": f"databank/markdown/{key}.md",
                "pack_quality": {"window_outcomes": outcomes}}  # fmt: skip

    recs = [rec("a", [{"window": 1, "passed": False}, {"window": 2, "passed": False}, {"window": 3, "passed": True}]),
            rec("b", [{"window": 1, "passed": True}])]  # fmt: skip
    fx = MockEffects(files=databank_files(recs))
    q = await B.measure_queues(fx)
    assert q["repairs"] == 1 and q["repair_windows"] == 2


@pytest.mark.asyncio
async def test_measure_queues_counts_the_figures_and_tables_still_owed(
    monkeypatch, tmp_path
):
    """The figtext and table_triage lanes are sized from these counts: figures
    owed are a paper's figure_count less the figures its figtext sidecar has
    read (over all papers, and over the accepted ones apart); tables owed are
    the document's tables less the triage sidecar's entries. A supplement
    child adds nothing."""
    from agent.effects.local import LocalEffects

    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE", "1")

    def rec(key, **kw):
        return {"paper_key": key, "title": key, "extraction_status": "extracted",
                "figure_count": 7, **kw}  # fmt: skip

    recs = [rec("accepted", review_status="accepted", pack_status="packed"),
            rec("unreviewed"),
            rec("child", record_kind="supplement", review_status="accepted"),
            rec("tables", figure_count=0, review_status="accepted")]  # fmt: skip
    three_read = json.dumps({"figs": [{}, {}, {}]})
    table = "<table><tr><td>SiO2</td><td>51.2</td></tr></table>"
    files = {**databank_files(recs),
             **{f"databank/figtext/{k}.json": three_read for k in ("accepted", "unreviewed")},
             "databank/markdown/child.md": table,
             "databank/markdown/tables.md": "\n\n".join([table] * 4),
             "databank/table_triage/tables.json": json.dumps({"tables": [{"index": 0}]})}  # fmt: skip
    for rel, body in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(body)
    fx = LocalEffects(str(tmp_path))
    q = await B.measure_queues(fx)
    assert (q["figures_all"], q["figures_accepted"], q["tables"]) == (8, 4, 3)


@pytest.mark.asyncio
async def test_a_patch_is_sized_by_the_chunks_its_bank_still_owes(tmp_path):
    """An OCR-loop re-bank wrote no dirty_chars, and 10 % of the source undercounted a 94-chunk patch: the
    queue reads the re-bank's own PLAN and counts the chunks with no English banked yet.
    """
    from agent.databank import EXTRACTION_OWNED_FIELDS
    from agent.effects.mock import MockEffects

    chunks = ["a" * 100, "b" * 300, "c" * 600]
    src = "\n\n".join(chunks)
    (tmp_path / "databank" / "markdown").mkdir(parents=True)
    (tmp_path / "databank" / "translations").mkdir(parents=True)
    (tmp_path / "databank" / "markdown" / "p.md").write_text(src)
    bank = tmp_path / "databank" / "translations" / "p.parts.jsonl"
    rows = [{"plan": [100, 300, 600], "src_len": len(src)},
            {"idx": 0, "n": 3, "src_len": len(src), "text": "carried", "rebanked": True}]  # fmt: skip
    bank.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rec = {"paper_key": "p", "title": "p", "review_status": "accepted", "translated": True,
           "retranslate": True, "md_path": "databank/markdown/p.md", "extraction_status": "extracted",
           "retranslate_info": {"mode": "ocr_loop_repair", "chunks": 3, "carried": 1, "dirty_chunks": 2}}  # fmt: skip
    pap = {
        k: v
        for k, v in rec.items()
        if k not in EXTRACTION_OWNED_FIELDS or k == "paper_key"
    }
    ext = {
        k: v for k, v in rec.items() if k in EXTRACTION_OWNED_FIELDS or k == "paper_key"
    }
    fx = MockEffects(files={"databank/papers.jsonl": json.dumps(pap) + "\n",
                            "databank/extraction.jsonl": json.dumps(ext) + "\n"})  # fmt: skip
    fx.working_directory = str(tmp_path)
    assert (await B.measure_queues(fx))["translate_chars"] == 900  # not 10 % of 1004
    with bank.open("a") as fh:  # the patch banks the 600-character chunk
        fh.write(
            json.dumps({"idx": 2, "n": 3, "src_len": len(src), "text": "new"}) + "\n"
        )
    assert (await B.measure_queues(fx))["translate_chars"] == 300
    (tmp_path / "databank" / "markdown" / "p.md").write_text(
        src + " moved"
    )  # the plan no longer fits
    # ...the record's estimate: 10 % of the source, less the share of its 2 owed chunks banked since
    assert (await B.measure_queues(fx))["translate_chars"] == pytest.approx(
        0.1 * (len(src) + 6) * (1 - (2 - 1) / 2)
    )


# ── stall check (operator, 2026-10-14) ───────────────────────────────


def test_a_lane_that_declined_the_window_through_is_spinning():
    drain_of = {"translate_drain": "translate", "curate_drain": "curate"}
    old = {"translate": ("translate_drain", "local", 6, 1000),
           "translate2": ("translate_drain", "local", 3, 0),
           "translate3": ("translate_drain", "local", 6, 500),
           "curate": ("curate_drain", "local", 10, 50),
           "renamed": ("curate_drain", "local", 0, 0)}  # fmt: skip
    new = {"translate": ("translate_drain", "local", 6, 1300),  # declined 300, no work
           "translate2": ("translate_drain", "local", 3, 0),  # one long unit: working
           "translate3": ("translate_drain", "local", 7, 800),  # did a round: not
           "curate": ("curate_drain", "local", 10, 53),  # 3 declines: under the bar
           "renamed": ("translate_drain", "local", 0, 99),  # changed flow: skipped
           "fresh": ("translate_drain", "local", 0, 99)}  # fmt: skip
    got = B.spinning_lanes(old, new, drain_of)
    assert got == {("translate", "local"): (1, 3), ("curate", "local"): (0, 1)}


def test_spinning_lanes_are_lent_and_a_stalled_pair_never_borrows():
    opts = [B.Option("translate", "local", MUSE, 100_000.0, 5, "text@local"),
            B.Option("curate", "local", MUSE, 4.0, 6, "text@local")]  # fmt: skip
    lanes = {("translate", "local"): 3, ("curate", "local"): 3}
    backlog = {"translate": 13_000_000.0, "reviews": 60.0, "packs": 0.0}
    # unstalled: translation is owed far beyond 45 min, nothing to lend
    out, loans = B.lend_idle_lanes(lanes, opts, backlog, 0.75)
    assert out == lanes and loans == []
    out, loans = B.lend_idle_lanes(
        lanes, opts, backlog, 0.75, stalled={("translate", "local"): 2}
    )
    assert out == {("translate", "local"): 1, ("curate", "local"): 5}
    assert [(x.lender, x.borrower, x.n) for x in loans] == [
        (("translate", "local"), ("curate", "local"), 2)
    ]
    # curate has no work left: its idle lanes must not flow INTO the stall
    out, loans = B.lend_idle_lanes(
        lanes, opts, dict(backlog, reviews=0.0), 0.75,
        stalled={("translate", "local"): 0},
    )  # fmt: skip
    assert out[("translate", "local")] == 3 and loans == []


def test_decide_lends_a_stalled_drain_and_says_so():
    f, raw = _lending_case()
    raw = dict(raw, translate_chars=6_000_000)
    calm = _decide(f, raw)
    assert all(x["lender"] != "translate@local" for x in calm["loans"])
    assert calm["stalled"] == {}
    row = _decide(f, raw, spinning={("translate", "local"): (4, 4)})
    st = row["stalled"]["translate@local"]
    assert st["spinning"] == 4 and st["lanes"] == 4 and st["lent"] >= 1, row["loans"]
    # lent up to what the text pool's limits hold: curate fills to its cap (6)
    assert (
        row["assigned"]["curate@local"] == LIMITS["hosts"]["local"]["drains"]["curate"]
    )
    assert row["assigned"]["translate@local"] < row["best"]["lanes"]["translate@local"]
    assert "stalled: translate@local 4/4 lanes declining" in row["decision"]
    # nothing owed: declining lanes are idle, not stalled
    idle = _decide(
        f, dict(raw, translate_chars=0), spinning={("translate", "local"): (4, 4)}
    )
    assert idle["stalled"] == {}


def test_the_stall_check_waits_for_a_full_window():
    class _Pool:
        act: dict = {}

        def lane_activity(self):
            return dict(self.act)

    class _Sup:
        pool = _Pool()
        effects = object()

    bal = B.Balancer(_Sup())
    _Sup.pool.act = {"translate": ("translate_drain", "local", 0, 0)}
    assert bal._spinning(1000.0) == {}, "a fresh start is never a stall"
    _Sup.pool.act = {"translate": ("translate_drain", "local", 0, 100)}
    assert bal._spinning(1000.0 + 1200) == {}, "20 min is not a window"
    assert bal._spinning(1000.0 + B.STALL_WINDOW_S) == {("translate", "local"): (1, 1)}


def test_a_lane_declining_against_work_it_cannot_take_yet_is_not_stalled():
    """repack@box, 2026-10-14: 60 packs owed, every one waiting on translation
    or table triage -- the lane's 'no repack owed' is the truth."""
    f, raw = _lending_case()
    waiting = dict(raw, packs=60, packs_ready=0, papers_all=raw["reviews"] + 60)
    row = _decide(f, waiting, spinning={("repack", "box"): (1, 1)})
    assert "repack@box" not in row["stalled"]
    ready = dict(waiting, packs_ready=12)
    row = _decide(f, ready, spinning={("repack", "box"): (1, 1)})
    assert row["stalled"]["repack@box"]["owed"] == 12


# ── seat-aware reviews (2026-10-15) ──────────────────────────────────
#
# Overnight 2026-10-14/15 eight theses (122-181k tokens) sat in one `reviews` queue priced at the local
# curate lanes' rate; no local lane (131k seat) could seat one, the Mac's 262k seat was not loaded, and the
# balancer judged that swap a loss while the real finish was never.

LANES_10_15 = {"figtext": {"local": 1}, "table_triage": {"local": 3, "mac": 1},
               "translate": {"local": 4, "mac": 1}, "curate": {"local": 4},
               "repack": {"box": 1}, "recover": {"network": 1}}  # fmt: skip


def test_only_a_larger_seat_serves_the_big_reviews():
    f = _fleet(mac=QWEN)
    opts, _ = B.options_for(
        f,
        {"local": MUSE, "mac": QWEN, "box": GEMMA},
        LIMITS,
        B.RateBook(priors=PRIORS),
        set(),
    )
    q = {(o.drain, o.host): o.queues for o in opts}
    assert "reviews_big" not in q[("curate", "local")], "the 131k seat cannot hold them"
    assert {"reviews", "reviews_big", "packs"} <= set(q[("curate", "mac")])
    assert B.pair_queues(opts, ("curate", "local")) == B.QUEUES_OF["curate"]


def test_big_reviews_no_lane_can_seat_make_the_balancer_swap_the_big_seat_in():
    f = _fleet(mac=MAC, lanes=copy.deepcopy(LANES_10_15))
    raw = _raw(reviews=4, reviews_big=8, tables=40, translate_chars=3_000_000, packs=3)
    row = _decide(f, raw)
    assert row["decision"].startswith("act"), row["decision"]
    assert row["best"]["swaps"] == ["mac"]
    assert row["best"]["models"]["mac"] in (QWEN, QWEN + "-batched")
    assert (
        row["current"]["finish_h"]["reviews_big"]
        > row["best"]["finish_h"]["reviews_big"]
    )
    assert any(a["op"] == "set_model" and a["host"] == "mac" for a in row["actions"])


def test_reviews_the_local_seat_holds_never_pull_the_big_seat_in():
    f = _fleet(mac=MAC, lanes=copy.deepcopy(LANES_10_15))
    row = _decide(f, _raw(reviews=12, tables=40, translate_chars=3_000_000, packs=3))
    assert "mac" not in row["best"]["swaps"], row["decision"]


def test_a_local_curate_lane_is_not_stalled_on_reviews_it_cannot_seat():
    f = _fleet(mac=MAC, lanes=copy.deepcopy(LANES_10_15))
    raw = _raw(reviews=0, reviews_big=8, tables=40, packs=0)
    row = _decide(f, raw, spinning={("curate", "local"): (4, 4)})
    assert "curate@local" not in (row.get("stalled") or {}), "owed nothing it can serve"


@pytest.mark.asyncio
async def test_measure_queues_splits_reviews_by_the_seat_they_need(
    tmp_path, monkeypatch
):
    from agent.effects.mock import MockEffects

    def rec(key, **kw):
        return {"paper_key": key, "title": key, "review_status": "", "extraction_status": "extracted",
                "figure_count": 0, "md_path": f"databank/markdown/{key}.md", **kw}  # fmt: skip

    recs = [
        rec("small"),
        rec("marked", curate_min_seat_tokens=200_000),
        rec("sized"),
        rec("fits"),
    ]
    fx = MockEffects(
        files={"databank/papers.jsonl": "\n".join(json.dumps(r) for r in recs) + "\n"}
    )
    fx.working_directory = str(tmp_path)  # type: ignore[attr-defined]
    md = tmp_path / "databank" / "markdown"
    md.mkdir(parents=True)
    (md / "small.md").write_text("short text")
    big = "x" * int(
        cd.largest_seat_budget_chars(131_072) * 0.6
    )  # past the cheap "surely fits"
    (md / "sized.md").write_text(big)
    (md / "fits.md").write_text(big)

    async def need(effects, key, r):
        return {"sized": 150_000, "fits": 120_000}[key]  # the selector's own sizing

    monkeypatch.setattr(cd, "curate_seat_need", need)
    q = await B.measure_queues(fx, _fleet())
    assert q["reviews_big"] == 2, "the engine-refusal mark and the engine-sized floor"
    assert q["reviews"] == 2
    assert q["papers_all"] == 4
    # no fleet (no local seat known): no split, as before
    q0 = await B.measure_queues(fx, {})
    assert q0["reviews_big"] == 0 and q0["reviews"] == 4
