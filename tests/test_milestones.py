"""Corpus-shape milestones (operator, 2026-10-10): agent/milestones.py, gate admission and the gate's milestone
mode, intake closing and reopening, the mission YAML `charters` key."""

import json
import sys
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
    """The mission's own charter file parses and its milestones become specs:
    the total first, then one per charter in file order. The targets are the
    operator's numbers, read from the file, not restated here (a raised
    target broke this test and caught nothing, 2026-12-13)."""
    import yaml

    cs = ch.parse_charter_text(SPECTRA)
    declared = yaml.safe_load(SPECTRA)["milestones"]
    s = MS.specs(cs)
    assert s[0] == {
        "kind": "accepted_total",
        "target": declared["accepted_total"],
        "signature": "milestone:accepted_total",
    }
    assert [x["charter"] for x in s[1:]] == [c.id for c in cs.charters]
    assert {x["target"] for x in s[1:]} == {declared["per_charter_min"]}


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
    from agent import databank as sa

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
async def test_gate_coverage_in_milestone_mode(tmp_path):
    from agent.actions import research_gate_actions as rg
    from agent import databank as sa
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
    assert c.flow_set == "scraper_v3" and c.charters == "missions/charters/spectra.yaml"
    assert MS.specs(ch.parse_charter_text((ROOT / c.charters).read_text()))


def _held_corpus(tmp_path):
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "intake_hold.json").write_text(
        json.dumps({"lanes": {}, "at": "x"})
    )
    (tmp_path / "databank").mkdir()
    for f in ("papers.jsonl", "extraction.jsonl"):
        (tmp_path / "databank" / f).write_text("")
    return tmp_path


def test_the_intake_hold_is_read_from_its_file(tmp_path):
    assert MS.intake_hold(str(_held_corpus(tmp_path)))["at"] == "x"
    assert MS.intake_hold(str(tmp_path / "nowhere")) is None


def _listing(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_manual_intake_refuses_an_export_while_intake_is_held(
    tmp_path, monkeypatch, capsys
):
    """A closed intake (every milestone met) refuses a new fetch list: new
    papers would only lengthen the owed queue. (The test named for this ran
    no tool, 2026-12-13 audit.)"""
    import tools.manual_intake as MI

    corpus = _held_corpus(tmp_path)
    for name, path in (("CORPUS", corpus), ("DATABANK", corpus / "databank"),
                       ("INTAKE", corpus / "manual_intake"),
                       ("LEDGER", corpus / "manual_intake" / "ledger.jsonl")):  # fmt: skip
        monkeypatch.setattr(MI, name, path)
    before = _listing(corpus)
    monkeypatch.setattr(sys, "argv", ["manual_intake.py", "export"])
    assert MI.main() == 2
    assert capsys.readouterr().out.startswith("REFUSED: the mission's milestones")
    assert _listing(corpus) == before


@pytest.mark.parametrize("force", [False, True], ids=["held", "forced"])
def test_benchchem_refuses_to_book_while_intake_is_held(
    tmp_path, monkeypatch, capsys, force
):
    import tools.benchchem_refs as BR

    corpus = _held_corpus(tmp_path)
    monkeypatch.setattr(BR, "WS", corpus)
    leads = tmp_path / "leads"
    leads.mkdir()
    (leads / "labelled.jsonl").write_text("")
    before = _listing(corpus)
    argv = ["benchchem_refs.py", "--out", str(leads), "book"] + (
        ["--force"] if force else []
    )
    monkeypatch.setattr(sys, "argv", argv)
    assert BR.main() == (0 if force else 2)
    assert capsys.readouterr().out.startswith("REFUSED") is not force
    assert _listing(corpus) == before


@pytest.mark.asyncio
async def test_a_milestone_note_is_labelled_with_the_controller_flow():
    """The label on the controller's notes is its flow's name, as the flow set
    declares it."""
    from agent import milestones
    from agent.flow_sets import get_flow_set

    seen = []

    class Fx:
        async def push_note(self, **kw):
            seen.append(kw)

    await milestones._note(Fx(), "Milestones met")
    assert seen[0]["source_flow"] == get_flow_set("scraper_v3").entry_flow
