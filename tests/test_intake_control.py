"""The flat scraper (scraper_v3, operator 2026-10-10): intake as lanes held at the pipeline's steady state
(agent/intake_control.py), the discover / catalog lane actions and the supervision step
(agent/actions/intake_actions.py), and their wiring (flow set, pool, fleet specs, compiled flows).
"""

import json
import time
from pathlib import Path

import pytest

from agent import intake_control as IC
from agent import milestones as MS
from agent.actions import charters as ch
from agent.actions import intake_actions as IA
from agent.models import StepInput

ROOT = Path(__file__).resolve().parent.parent
SPECTRA = (ROOT / "missions" / "charters" / "spectra.yaml").read_text()


def _cs(total=4000, per=250, n=3):
    import yaml

    d = yaml.safe_load(SPECTRA)
    d["milestones"] = {
        "accepted_total": total,
        "per_charter_min": per,
        "on_complete": "stop_intake",
    }
    d["charters"] = d["charters"][:n]
    text = yaml.safe_dump(d, sort_keys=False)
    return ch.parse_charter_text(text), text


def _acc(key, aspect=None):
    tags = [{"aspect": aspect, "relevance": "exact"}] if aspect else []
    return {"paper_key": key, "review_status": "accepted", "tags": tags}


def _m(aspect, have, target, met=None, charter=None):
    return {"kind": "accepted_in_charter", "aspect": aspect, "charter": charter or aspect, "have": have,
            "target": target, "met": have >= target if met is None else met}  # fmt: skip


def _ds(**aspects):
    return {"aspects": {k: v for k, v in aspects.items()}, "days": {}}


CFG = dict(IC.DEFAULTS)
BASE = {"recover": 1, "biblio": 1}


# ── decide: the steady state and the signals ─────────────────────────


def test_runway_sets_the_discover_count():
    ms = [_m("a", 10, 250), _m("b", 300, 250)]

    def lanes(rw):
        return IC.decide(CFG, ms, rw, _ds(), 0, 0, BASE).lanes["discover"]

    assert lanes(2.0) == 2, "runway under half the setpoint: every discover lane"
    assert lanes(8.0) == 1, "under the setpoint: one lane holds the steady state"
    assert lanes(None) == 1, "no balancer reading: one lane, never a flood"
    d = IC.decide(CFG, ms, 30.0, _ds(), 0, 0, BASE)
    assert d.lanes["discover"] == 0 and [s.name for s in d.signals] == ["runway_full"]


def test_every_signal_closes_discovery_and_says_why():
    ms = [_m("a", 10, 250), _m("b", 20, 250)]
    dry = _ds(a={"dry": 2}, b={"dry": 3})
    d = IC.decide(CFG, ms, 1.0, dry, 0, 0, BASE)
    assert d.lanes["discover"] == 0 and "search_exhausted" in [
        s.name for s in d.signals
    ]
    one_dry = IC.decide(CFG, ms, 1.0, _ds(a={"dry": 2}), 0, 0, BASE)
    assert (
        one_dry.lanes["discover"] == 2 and not one_dry.signals
    ), "one live aspect keeps discovery open"
    spent = {"aspects": {}, "days": {IC._today(): CFG["discover_rounds_per_day"]}}
    d = IC.decide(CFG, ms, 1.0, spent, 0, 0, BASE)
    assert d.lanes["discover"] == 0 and [s.name for s in d.signals] == ["search_budget"]
    d = IC.decide(CFG, [], 1.0, _ds(), 0, 0, BASE)
    assert d.lanes["discover"] == 0 and [s.name for s in d.signals] == ["no_target"]
    assert all(s.reason for s in d.signals)


def test_a_candidate_stock_holds_discovery_while_the_catalog_lane_works():
    ms = [_m("a", 1, 250)]
    d = IC.decide(CFG, ms, 1.0, _ds(), CFG["candidate_stock"], 0, BASE)
    assert d.lanes == {**d.lanes, "discover": 0, "catalog": 1}
    assert [s.name for s in d.signals] == ["candidates_stocked"]
    assert IC.decide(CFG, ms, 1.0, _ds(), 5, 0, BASE).lanes["discover"] == 2


def test_milestones_met_closes_intake_but_keeps_retags():
    ms = [
        {"kind": "accepted_total", "have": 5, "target": 5, "met": True},
        _m("a", 3, 2),
    ]
    d = IC.decide(CFG, ms, 1.0, _ds(), 40, 0, BASE)
    assert d.lanes == {"recover": 0, "biblio": 0, "catalog": 0, "discover": 0}
    assert [s.name for s in d.signals] == ["milestones_met"]
    assert (
        IC.decide(CFG, ms, 1.0, _ds(), 40, 3, BASE).lanes["catalog"] == 1
    ), "retags still need tagging"


def test_catalog_runs_while_anything_waits():
    ms = [_m("a", 1, 2)]
    assert IC.decide(CFG, ms, 30.0, _ds(), 0, 0, BASE).lanes["catalog"] == 0
    assert IC.decide(CFG, ms, 30.0, _ds(), 433, 0, BASE).lanes["catalog"] == 1


def test_steering_serves_below_minimum_first_then_the_thinnest():
    ms = [{"kind": "accepted_total", "have": 10, "target": 20, "met": False},
          _m("thin_met", 260, 250), _m("short", 100, 250), _m("thick", 900, 250)]  # fmt: skip
    assert [m["aspect"] for m in IC.steerable(ms)] == ["short", "thin_met", "thick"]
    assert IC.steerable([_m("a", 3, 2)]) == []


def test_settings_take_the_charter_files_numbers():
    cfg = IC.settings({"runway_hours": 6, "discover_lanes_max": 3})
    assert cfg["runway_hours"] == 6.0 and cfg["discover_lanes_max"] == 3
    assert cfg["dry_rounds_to_stop"] == IC.DEFAULTS["dry_rounds_to_stop"]


# ── state files ──────────────────────────────────────────────────────


def test_record_round_keeps_dry_streaks_and_the_daily_count(tmp_path):
    root = str(tmp_path)
    IC.record_round(root, "a", 0)
    a = IC.record_round(root, "a", 0)
    assert a["dry"] == 2 and a["rounds"] == 2
    assert (
        IC.record_round(root, "a", 5)["dry"] == 0
    ), "a productive round resets the streak"
    assert IC.discovery_state(root)["days"][IC._today()] == 3


def test_runway_reads_the_balancers_latest_row_and_ignores_a_stale_one(tmp_path):
    (tmp_path / ".agent").mkdir()
    log = tmp_path / ".agent" / "balancer.jsonl"
    log.write_text(json.dumps({"at": time.time() - 99999, "current": {"makespan_h": 1}}) + "\n"
                   + json.dumps({"at": time.time(), "current": {"makespan_h": 7.5}}) + "\n")  # fmt: skip
    assert IC.runway_hours(str(tmp_path), 7200) == 7.5
    log.write_text(
        json.dumps({"at": time.time() - 99999, "current": {"makespan_h": 7.5}}) + "\n"
    )
    assert IC.runway_hours(str(tmp_path), 7200) is None
    assert IC.runway_hours(str(tmp_path / "nowhere"), 7200) is None


# ── the controller's cycle ───────────────────────────────────────────


class _Aspect:
    def __init__(self, name):
        self.name, self.description, self.seed_queries, self.coverage_target = (
            name,
            f"about {name}",
            [name],
            10,
        )


class _Mission:
    def __init__(self, fleet=None, aspects=()):
        class C:
            pass

        class P:
            pass

        self.goals = []
        self.config = C()
        self.config.fleet = fleet if fleet is not None else {}
        self.config.corpus_languages = ["de"]
        self.research_plan = P()
        self.research_plan.aspects = [_Aspect(a) for a in aspects]


def _fx(tmp_path):
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(tmp_path))
    fx.events, fx.notes = [], []

    async def push_event(e):
        fx.events.append(e.payload)
        return True

    async def push_note(**kw):
        fx.notes.append(kw["content"])

    async def save_mission(m):
        return None

    fx.push_event, fx.push_note, fx.save_mission = push_event, push_note, save_mission
    return fx


def _workspace(tmp_path, charter_text, records, runway=None):
    (tmp_path / ".agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".agent" / "charters.yaml").write_text(charter_text, encoding="utf-8")
    (tmp_path / "databank").mkdir(exist_ok=True)
    with open(tmp_path / "databank" / "papers.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    if runway is not None:
        with open(tmp_path / ".agent" / "balancer.jsonl", "w") as f:
            f.write(
                json.dumps({"at": time.time(), "current": {"makespan_h": runway}})
                + "\n"
            )


def _fleet(**lanes):
    base = {"recover": {"network": 1}, "biblio": {"network": 1}, "curate": {"local": 5}}
    for d, n in lanes.items():
        base[d] = {"network": n}
    return {"hosts": {"network": {"kind": "network"}}, "lanes": base}


def _apply(m, fx):
    """What handle_events does next cycle: the pushed assigns land on the mission's fleet."""
    for e in fx.events:
        m.config.fleet["lanes"].setdefault(e["drain"], {})[e["host"]] = e["n"]
    fx.events.clear()


@pytest.fixture
def clean_index():
    from agent import databank as sa

    sa._JSONL_INDEX.clear()
    IA._DISCOVER_CLAIMS.clear()
    IA._CATALOG_CLAIMS.clear()
    yield
    sa._JSONL_INDEX.clear()
    IA._DISCOVER_CLAIMS.clear()
    IA._CATALOG_CLAIMS.clear()


async def _cycle(fx, m, cs, bank):
    return await IC.cycle(fx, m, cs, MS.measure(bank, MS.specs(cs)), bank)


@pytest.mark.asyncio
async def test_cycle_opens_lanes_and_waits_for_its_own_pushes(tmp_path, clean_index):
    cs, text = _cs(total=10, per=2, n=2)
    bank = {
        "p1": _acc("p1", cs.charters[0].aspect),
        "c1": {"paper_key": "c1", "status": "candidate"},
    }
    _workspace(tmp_path, text, bank.values(), runway=1.0)
    fx, m = _fx(tmp_path), _Mission(_fleet())
    dec = await _cycle(fx, m, cs, bank)
    assert dec.lanes["discover"] == 2 and dec.lanes["catalog"] == 1
    assert sorted((e["drain"], e["n"]) for e in fx.events) == [
        ("catalog", 1),
        ("discover", 2),
    ]
    assert all(e["by"] == "intake" and e["host"] == "network" for e in fx.events)
    assert fx.notes, "a lane change leaves a note"
    fx.events.clear()
    # the events have not applied yet: in flight, not an operator change, and not pushed twice
    dec = await _cycle(fx, m, cs, bank)
    assert fx.events == [] and not [s for s in dec.signals if s.name == "operator_hold"]
    fx.events = [
        {"drain": "discover", "host": "network", "n": 2},
        {"drain": "catalog", "host": "network", "n": 1},
    ]
    _apply(m, fx)
    dec = await _cycle(fx, m, cs, bank)
    assert fx.events == [] and not dec.signals
    state = json.loads((tmp_path / ".agent" / "intake_state.json").read_text())
    assert state["last_set"]["discover"] == 2 and state["pushed"] == {}


@pytest.mark.asyncio
async def test_a_hand_set_lane_is_held_and_a_hand_set_baseline_sticks(
    tmp_path, clean_index
):
    cs, text = _cs(total=10, per=2, n=2)
    bank = {"p1": _acc("p1", cs.charters[0].aspect)}
    _workspace(tmp_path, text, bank.values(), runway=30.0)
    fx, m = _fx(tmp_path), _Mission(_fleet(discover=0, catalog=0))
    await _cycle(fx, m, cs, bank)
    assert fx.events == [], "runway full, nothing waiting: nothing to change"
    m.config.fleet["lanes"]["discover"] = {
        "network": 1
    }  # the operator opens a lane by hand
    m.config.fleet["lanes"]["recover"] = {"network": 2}
    dec = await _cycle(fx, m, cs, bank)
    held = {s.closes[0] for s in dec.signals if s.name == "operator_hold"}
    assert held == {"discover", "recover"} and fx.events == []
    assert dec.lanes["discover"] == 1 and dec.lanes["recover"] == 2
    state = json.loads((tmp_path / ".agent" / "intake_state.json").read_text())
    assert state["baseline"]["recover"] == 2
    state["holds"] = {}  # the dwell runs out
    (tmp_path / ".agent" / "intake_state.json").write_text(json.dumps(state))
    dec = await _cycle(fx, m, cs, bank)
    assert sorted((e["drain"], e["n"]) for e in fx.events) == [
        ("discover", 0)
    ], "recover keeps its hand-set count"


@pytest.mark.asyncio
async def test_a_mission_without_fleet_lanes_is_not_steered(tmp_path, clean_index):
    cs, text = _cs()
    _workspace(tmp_path, text, [])
    assert await _cycle(_fx(tmp_path), _Mission({}), cs, {}) is None


# ── the discover lane ────────────────────────────────────────────────


async def _select(fx, m):
    return await IA.action_discover_lane_select(
        StepInput(effects=fx, context={"mission": m})
    )


@pytest.mark.asyncio
async def test_discover_select_serves_the_short_charter_and_claims_it(
    tmp_path, clean_index
):
    cs, text = _cs(total=10, per=2, n=3)
    a, b, c = (x.aspect for x in cs.charters)
    _workspace(
        tmp_path,
        text,
        [_acc("p1", a), _acc("p2", a), _acc("p3", b), _acc("p4", c), _acc("p5", c)],
    )
    fx, m = _fx(tmp_path), _Mission(_fleet(), aspects=(a, b, c))
    out = await _select(fx, m)
    t = out.context_updates["discover_target"]
    assert (
        out.result["selected"] and t["aspect_name"] == b
    ), "the one charter below its minimum"
    assert t["corpus_languages"] == ["de"] and t["charter"] == cs.charters[1].id
    assert (
        f"Charter ({cs.charters[1].title})" in t["aspect_description"]
    ), "the approved scope steers the queries"
    second = await _select(fx, m)
    assert (
        second.context_updates["discover_target"]["aspect_name"] != b
    ), "a claimed aspect is not searched twice"


@pytest.mark.asyncio
async def test_discover_select_skips_dry_aspects_and_respects_the_budget(
    tmp_path, clean_index
):
    cs, text = _cs(total=10, per=2, n=2)
    a, b = (x.aspect for x in cs.charters)
    _workspace(tmp_path, text, [_acc("p1", a)])
    fx, m = _fx(tmp_path), _Mission(_fleet(), aspects=(a, b))
    for _ in range(2):
        IC.record_round(str(tmp_path), a, 0)
        IC.record_round(str(tmp_path), b, 0)
    out = await _select(fx, m)
    assert (
        "selected" not in out.result and "met, dry or claimed" in out.result["reason"]
    )
    st = IC.discovery_state(str(tmp_path))
    st["aspects"] = {}
    st["days"][IC._today()] = 999
    (tmp_path / ".agent" / "discovery_state.json").write_text(json.dumps(st))
    out = await _select(fx, m)
    assert "budget" in out.result["reason"]


@pytest.mark.asyncio
async def test_discover_record_books_a_round_and_releases_a_failed_one(
    tmp_path, clean_index
):
    fx = _fx(tmp_path)
    IA._DISCOVER_CLAIMS["asp"] = time.time() + 999
    target = {"aspect_name": "asp", "charter": "x"}
    out = await IA.action_discover_lane_record(
        StepInput(effects=fx, context={"discover_target": target})
    )
    assert "failed" in out.result["reason"] and "asp" not in IA._DISCOVER_CLAIMS
    assert (
        IC.discovery_state(str(tmp_path))["aspects"] == {}
    ), "a failed round is not evidence of a dry search"
    IA._DISCOVER_CLAIMS["asp"] = time.time() + 999
    ctx = {
        "discover_target": target,
        "discovery_stats": {"aspect": "asp", "new": 0, "total": 9},
    }
    out = await IA.action_discover_lane_record(StepInput(effects=fx, context=ctx))
    assert (
        out.result["done"] == 1
        and out.result["dry"] == 1
        and "asp" not in IA._DISCOVER_CLAIMS
    )
    assert out.context_updates["discover_summary"]["new_candidates"] == 0


# ── the catalog lane ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_catalog_lanes_never_share_a_paper(tmp_path, clean_index):
    from agent.actions.scholarly_actions import CATALOG_BATCH_SIZE

    cs, text = _cs()
    n = CATALOG_BATCH_SIZE + 3
    _workspace(
        tmp_path,
        text,
        [{"paper_key": f"c{i}", "status": "candidate"} for i in range(n)],
    )
    fx = _fx(tmp_path)
    one = await IA.action_catalog_lane_select(StepInput(effects=fx, context={}))
    two = await IA.action_catalog_lane_select(StepInput(effects=fx, context={}))
    k1, k2 = one.context_updates["catalog_keys"], two.context_updates["catalog_keys"]
    assert len(k1) == CATALOG_BATCH_SIZE and len(k2) == 3 and not set(k1) & set(k2)
    idle = await IA.action_catalog_lane_select(StepInput(effects=fx, context={}))
    assert idle.result["batch_size"] == 0
    out = await IA.action_catalog_lane_release(
        StepInput(effects=fx, context={"catalog_keys": k2})
    )
    assert out.result["done"] == 3 and not set(k2) & set(IA._CATALOG_CLAIMS)
    again = await IA.action_catalog_lane_select(StepInput(effects=fx, context={}))
    assert sorted(again.context_updates["catalog_keys"]) == sorted(k2)


@pytest.mark.asyncio
async def test_the_catalog_lane_leaves_ocr_to_the_ocr_lane(monkeypatch):
    from agent.actions import acquire_overlap_actions as ao

    seen = {}

    async def fake_ocr(step_input, max_pdfs):
        seen["max_pdfs"] = max_pdfs
        return {"attempted": 0}

    async def fake_one(step_input, rec):
        return rec

    async def fake_tags(step_input, batch):
        return []

    monkeypatch.setattr(ao, "_ocr_lane", fake_ocr)
    monkeypatch.setattr(ao, "_acquire_one", fake_one)
    monkeypatch.setattr(ao, "_tag_lane", fake_tags)
    batch = [{"paper_key": "k", "status": "candidate"}]
    try:
        await ao.action_acquire_batch(
            StepInput(context={"catalog_batch": batch}, params={"ocr_overlap": False})
        )
    except (
        Exception
    ):  # noqa: BLE001 -- booking needs effects; only the overlap choice is under test
        pass
    assert seen["max_pdfs"] == 0


# ── supervision ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_supervision_admits_the_gate_only_when_met_and_nothing_is_owed(
    tmp_path, clean_index
):
    cs, text = _cs(total=2, per=1, n=1)
    a = cs.charters[0].aspect
    _workspace(tmp_path, text, [_acc("p1", a)], runway=1.0)
    fx, m = _fx(tmp_path), _Mission(_fleet(), aspects=(a,))

    async def run():
        out = await IA.action_supervise_corpus(
            StepInput(effects=fx, context={"mission": m})
        )
        return out.result, out.observations

    r, obs = await run()
    assert r["admitted"] is False and r["milestones"]["all_met"] is False
    assert r["intake"]["discover"] == 2 and "intake" in obs
    _apply(m, fx)
    with open(tmp_path / "databank" / "papers.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(_acc("p2", a)) + "\n")
        f.write(
            json.dumps(
                {
                    "paper_key": "r1",
                    "status": "needs_retag",
                    "review_status": "accepted",
                }
            )
            + "\n"
        )
    r, _ = await run()
    assert (
        r["milestones"]["all_met"] is True
        and r["by_stage"]["retag"] == 1
        and r["admitted"] is False
    )
    with open(tmp_path / "databank" / "papers.jsonl", "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"paper_key": "r1", "status": "cataloged", "review_status": "denied"}
            )
            + "\n"
        )
    _apply(m, fx)  # handle_events lands the pushed lanes before the next supervision
    r, obs = await run()
    assert r["admitted"] is True and "gate admitted" in obs
    assert r["intake"] == {"recover": 0, "biblio": 0, "catalog": 0, "discover": 0}


# ── wiring ───────────────────────────────────────────────────────────


def test_scraper_v3_is_a_pooled_flow_set_with_compiled_lane_flows():
    from agent.flow_sets import FLOW_SETS
    from agent.scheduler.lifecycle import POOLED_FLOW_SETS

    spec = FLOW_SETS["scraper_v3"]
    assert spec.entry_flow == "research_control_v3" and "scraper_v3" in POOLED_FLOW_SETS
    assert [p.phase for p in spec.phases] == ["plan", "supervise"]
    flows = json.loads((ROOT / "flows" / "compiled.json").read_text())
    names = set(flows) if isinstance(flows, dict) else {f["flow"] for f in flows}
    names |= {
        f.get("flow")
        for f in (flows.values() if isinstance(flows, dict) else [])
        if isinstance(f, dict)
    }
    for f in (
        "research_control_v3",
        "discover_drain",
        "discover_round",
        "catalog_drain",
    ):
        assert f in names, f


def test_the_lane_actions_are_registered():
    from agent.actions.registry import build_action_registry

    reg = build_action_registry()
    for a in ("supervise_corpus", "discover_lane_select", "discover_lane_record",
              "catalog_lane_select", "catalog_lane_release"):  # fmt: skip
        assert reg.get(a) is not None


def test_network_lanes_each_get_their_own_unit():
    from agent.scheduler.fleet import desired_lanes

    fleet = {"hosts": {"local": {"admission": "full", "model": "m", "models": {"m": {"drains": []}}},
                       "network": {"kind": "network"}},
             "lanes": {"discover": {"network": 2}, "catalog": {"network": 1},
                       "recover": {"network": 1}, "biblio": {"network": 1}}}  # fmt: skip
    plan = desired_lanes(fleet, local_endpoint="http://localhost:8008/graphql")
    names = sorted(ln.name for ln in plan.lanes)
    assert names == ["biblio", "catalog", "discover", "discover2", "recover"]
    assert (
        all(ln.resource == "network" for ln in plan.lanes) and plan.caps["network"] == 5
    )
    flows = {ln.name: ln.flow for ln in plan.lanes}
    assert (
        flows["discover2"] == "discover_drain" and flows["catalog"] == "catalog_drain"
    )


def _compiled():
    return json.loads((ROOT / "flows" / "compiled.json").read_text())


def test_the_v3_controller_dispatches_no_intake_work_itself():
    rc = _compiled()["research_control_v3"]["steps"]
    targets = {(s.get("tail_call") or {}).get("flow") for s in rc.values()} | {
        s.get("flow") for s in rc.values()
    }
    targets.discard(None)
    assert targets == {"plan_research", "research_control_v3", "research_gate"}, targets


def test_the_lane_flows_end_their_unit_and_never_return_to_a_controller():
    c = _compiled()
    for flow in ("discover_drain", "catalog_drain", "discover_round"):
        steps = c[flow]["steps"]
        assert not [
            n for n, s in steps.items() if (s.get("tail_call") or {}).get("flow")
        ], flow
        assert [n for n, s in steps.items() if s.get("terminal")] == ["done"], flow
    assert c["discover_drain"]["steps"]["round"]["flow"] == "discover_round"
    assert c["catalog_drain"]["steps"]["acquire"]["params"]["ocr_overlap"] is False


@pytest.mark.asyncio
async def test_plan_researchs_return_reaches_the_v3_controller():
    from agent.loop import _route_director_return
    from agent.tail_call import FlowTailCall

    complete = _compiled()["plan_research"]["steps"]["complete"]
    target = complete["tail_call"]["flow"]
    assert target == "research_control_v3"

    class _Cfg:
        flow_set = "scraper_v3"

    class _Mission:
        config = _Cfg()

    class _Fx:
        async def load_mission(self):
            return _Mission()

    out = await _route_director_return(
        FlowTailCall(target_flow=target, inputs={}), _Fx()
    )
    assert out.target_flow == "research_control_v3"
