"""Corpus-shape milestones (operator, 2026-10-10): agent/milestones.py, gate admission and the gate's milestone
mode, intake closing and reopening, the mission YAML `charters` key."""

import json
import os
from pathlib import Path

import pytest

from agent import milestones as MS
from agent.actions import charters as ch
from agent.persistence.models import GoalRecord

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
    return ch.parse_charter_text(yaml.safe_dump(d, sort_keys=False)), yaml.safe_dump(
        d, sort_keys=False
    )


def _acc(key, aspect=None, tier="exact", **extra):
    tags = [{"aspect": aspect, "relevance": tier}] if aspect else []
    return {"paper_key": key, "review_status": "accepted", "tags": tags, **extra}


# ── specs, measures, goals ───────────────────────────────────────────


def test_specs_from_the_spectra_file():
    cs = ch.parse_charter_text(SPECTRA)
    s = MS.specs(cs)
    assert s[0] == {
        "kind": "accepted_total",
        "target": 4000,
        "signature": "milestone:accepted_total",
    }
    assert [x["charter"] for x in s[1:]] == [c.id for c in cs.charters] and all(
        x["target"] == 250 for x in s[1:]
    )


def test_measure_counts_only_the_accepted_corpus():
    cs, _ = _cs(total=3, per=2)
    libs = cs.charters[0]
    bank = {
        "a": _acc("a", libs.aspect),
        "b": _acc(
            "b", libs.aspect, tier="adjacent"
        ),  # adjacent never counts toward a charter
        "c": _acc(
            "c", charter_review={"accepted_by": libs.id}
        ),  # accepted by the charter in charter mode
        "d": _acc("d", libs.aspect, duplicate_of="a"),  # a second identity
        "e": _acc("e", libs.aspect, record_kind="supplement"),
        "f": {
            "paper_key": "f",
            "review_status": "denied",
            "tags": [{"aspect": libs.aspect, "relevance": "exact"}],
        },
    }
    m = {x["signature"]: x for x in MS.measure(bank, MS.specs(cs))}
    assert (
        m["milestone:accepted_total"]["have"] == 3
        and m["milestone:accepted_total"]["met"]
    )
    assert (
        m[f"milestone:charter:{libs.id}"]["have"] == 2
        and m[f"milestone:charter:{libs.id}"]["met"]
    )
    assert m[f"milestone:charter:{cs.charters[1].id}"]["have"] == 0


class _Mission:
    def __init__(self, goals=None, fleet=None):
        self.goals = list(goals or [])

        class C:
            pass

        self.config = C()
        self.config.fleet = fleet or {}


def test_sync_goals_is_idempotent_and_follows_the_file():
    cs, _ = _cs(n=2)
    m = _Mission(
        [
            GoalRecord(
                description="old discovery",
                type="discovery",
                finding_signature="aspect-discovery:x",
            )
        ]
    )
    assert MS.sync_goals(m, MS.specs(cs)) is True
    ms = [g for g in m.goals if g.type == "milestone"]
    assert len(ms) == 3 and all(g.origin == "milestones" for g in ms)
    assert MS.sync_goals(m, MS.specs(cs)) is False, "idempotent"
    cs2, _ = _cs(total=5000, n=1)
    assert MS.sync_goals(m, MS.specs(cs2)) is True
    total = next(
        g for g in m.goals if g.finding_signature == "milestone:accepted_total"
    )
    assert total.milestone["target"] == 5000 and "5,000" in total.description
    gone = next(
        g
        for g in m.goals
        if g.finding_signature == f"milestone:charter:{cs.charters[1].id}"
    )
    assert gone.milestone["retired"] and gone.status == "complete"
    assert any(g.type == "discovery" for g in m.goals), "other goals untouched"


def test_status_and_steering():
    cs, _ = _cs(total=10, per=2, n=3)
    a, b, c = cs.charters
    bank = {f"x{i}": _acc(f"x{i}", a.aspect) for i in range(5)}
    bank.update({f"y{i}": _acc(f"y{i}", b.aspect) for i in range(3)})
    bank["z"] = _acc("z", c.aspect)
    measures = MS.measure(bank, MS.specs(cs))
    m = _Mission()
    MS.sync_goals(m, MS.specs(cs))
    MS.apply_status(m, measures)
    st = {g.finding_signature: g.status for g in m.goals}
    assert (
        st[f"milestone:charter:{a.id}"] == "complete"
        and st[f"milestone:charter:{c.id}"] == "incomplete"
    )
    issues = MS.steer(measures)
    assert [i["aspect"] for i in issues] == [c.aspect], "a short charter is steered"
    bank["z2"] = _acc("z2", c.aspect)
    issues = MS.steer(
        MS.measure(bank, MS.specs(cs))
    )  # every charter met, total 10 short at 10? 5+3+2=10
    assert issues == []
    cs3, _ = _cs(total=50, per=2, n=3)
    issues = MS.steer(MS.measure(bank, MS.specs(cs3)))
    assert [i["aspect"] for i in issues] == [
        c.aspect,
        b.aspect,
    ], "only the total short: the thinnest charters"
    assert all(i["class"] == "coverage" for i in issues)


# ── the cycle: goals, intake ─────────────────────────────────────────


def _workspace(tmp_path, charter_text, records):
    (tmp_path / ".agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".agent" / "charters.yaml").write_text(charter_text, encoding="utf-8")
    (tmp_path / "databank").mkdir(exist_ok=True)
    with open(tmp_path / "databank" / "papers.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _fx(tmp_path):
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(tmp_path))
    fx.events, fx.notes, fx.saves = [], [], 0

    async def push_event(e):
        fx.events.append(e.payload)
        return True

    async def push_note(**kw):
        fx.notes.append(kw["content"])

    async def save_mission(m):
        fx.saves += 1

    fx.push_event, fx.push_note, fx.save_mission = push_event, push_note, save_mission
    return fx


FLEET = {
    "lanes": {
        "recover": {"network": 1},
        "biblio": {"network": 1},
        "curate": {"local": 6},
    }
}


@pytest.mark.asyncio
async def test_cycle_closes_intake_when_met_and_reopens_when_short(tmp_path):
    from agent.actions import scholarly_actions as sa

    sa._JSONL_INDEX.clear()
    cs, text = _cs(total=2, per=1, n=2)
    a, b = cs.charters
    _workspace(tmp_path, text, [_acc("p1", a.aspect)])
    fx, m = _fx(tmp_path), _Mission(fleet=FLEET)
    r = await MS.cycle(fx, m)
    assert r["all_met"] is False and r["intake"] == "open" and fx.events == []
    assert len([g for g in m.goals if g.type == "milestone"]) == 3 and fx.saves == 1

    with open(tmp_path / "databank" / "papers.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(_acc("p2", b.aspect)) + "\n")
    r = await MS.cycle(fx, m)
    assert r["all_met"] is True and r["intake"] == "closed"
    assert sorted((e["drain"], e["n"]) for e in fx.events) == [
        ("biblio", 0),
        ("recover", 0),
    ]
    assert all(e["by"] == "milestones" and e["op"] == "assign" for e in fx.events)
    hold = MS.intake_hold(str(tmp_path))
    assert hold["lanes"] == {"recover": {"network": 1}, "biblio": {"network": 1}}
    assert all(g.status == "complete" for g in m.goals if g.type == "milestone")
    fx.events.clear()
    assert (await MS.cycle(fx, m))[
        "intake"
    ] == "closed" and fx.events == [], "held: no repeat events"

    with open(tmp_path / "databank" / "papers.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({**_acc("p2", b.aspect), "review_status": "denied"}) + "\n")
    r = await MS.cycle(fx, m)
    assert r["all_met"] is False and r["intake"] == "open"
    assert sorted((e["drain"], e["n"]) for e in fx.events) == [
        ("biblio", 1),
        ("recover", 1),
    ]
    assert MS.intake_hold(str(tmp_path)) is None
    assert list(
        (tmp_path / ".agent").glob("intake_hold.released_*.json")
    ), "the hold is kept as history"
    sa._JSONL_INDEX.clear()


@pytest.mark.asyncio
async def test_no_charter_file_or_no_milestones_is_the_legacy_path(tmp_path):
    fx = _fx(tmp_path)
    assert await MS.cycle(fx, _Mission(fleet=FLEET)) is None
    cs, text = _cs()
    import yaml

    d = yaml.safe_load(text)
    d.pop("milestones")
    _workspace(tmp_path, yaml.safe_dump(d), [])
    assert await MS.cycle(fx, _Mission(fleet=FLEET)) is None


# ── gate admission and the gate's milestone mode ─────────────────────


@pytest.mark.asyncio
async def test_short_milestones_admit_the_gate_once_per_corpus_change(tmp_path):
    from agent.actions import curation_actions as ca
    from agent.actions import scholarly_actions as sa
    from agent.models import StepInput

    sa._JSONL_INDEX.clear()
    ca._LAST_SHORT_GATE.clear()
    cs, text = _cs(total=5, per=1, n=1)
    _workspace(tmp_path, text, [_acc("p1", cs.charters[0].aspect)])
    fx, m = _fx(tmp_path), _Mission(fleet=FLEET)

    async def run():
        return (
            await ca.action_check_drain_backlog(
                StepInput(effects=fx, context={"mission": m})
            )
        ).result

    first = await run()
    assert (
        first["backlog"] == 0
        and first["admitted"] is True
        and first["milestones"]["all_met"] is False
    )
    assert (await run())["admitted"] is False, "unchanged corpus: the gate stands down"
    with open(tmp_path / "databank" / "papers.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(_acc("p2")) + "\n")
    assert (await run())["admitted"] is True, "the corpus changed: one more gate"
    sa._JSONL_INDEX.clear()
    ca._LAST_SHORT_GATE.clear()


@pytest.mark.asyncio
async def test_gate_coverage_in_milestone_mode(tmp_path):
    from agent.actions import research_gate_actions as rg
    from agent.actions import scholarly_actions as sa
    from agent.models import StepInput

    sa._JSONL_INDEX.clear()
    cs, text = _cs(total=1, per=1, n=2)
    a, b = cs.charters
    _workspace(tmp_path, text, [_acc("p1", a.aspect)])
    m = _Mission()
    MS.sync_goals(m, MS.specs(cs))

    class Plan:
        aspects = []

    m.research_plan = Plan()
    out = await rg.action_check_aspect_coverage(
        StepInput(effects=_fx(tmp_path), context={"mission": m})
    )
    assert out.result["all_covered"] is False
    assert [i["aspect"] for i in out.context_updates["coverage_report"]] == [b.aspect]
    sa._JSONL_INDEX.clear()


# ── the port ─────────────────────────────────────────────────────────


def test_spectra_mission_yaml_names_its_charters():
    from agent.mission_config import load_mission_config

    c = load_mission_config(str(ROOT / "missions" / "spectra_scrape.yaml"))
    assert c.flow_set == "scraper_v2" and c.charters == "missions/charters/spectra.yaml"
    assert (
        ch.parse_charter_text((ROOT / c.charters).read_text()).milestones[
            "accepted_total"
        ]
        == 4000
    )


def test_intake_tools_refuse_while_held(tmp_path, monkeypatch, capsys):
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "intake_hold.json").write_text(
        json.dumps({"lanes": {}, "at": "x"})
    )
    assert MS.intake_hold(str(tmp_path))["at"] == "x"
    assert MS.intake_hold(str(tmp_path / "nowhere")) is None
