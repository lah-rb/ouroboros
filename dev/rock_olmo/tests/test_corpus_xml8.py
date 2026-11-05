"""xml8 (§30, the operator's rulings of 2026-11-05): the slot rows put the blank last (the block, then the phases),
take the elslot form (the elements line first) whenever the sample has LIBS -- lookups included, whether or not
their read is drawn (the decoupled rule) -- and are valid under schema/xml8.rng; an observed single asks the stop by
its form's share; the pair plan covers every associate and same-element pair with the common member first, walks
clean | 0.75 | 0.50 | 0.25 at two renderings, retries a skipped draw at the next floor scale, and the anneal's fresh
plan takes common x common pairs outside the graph; the census reports what was drawn; the anneal profile is the
budget's at 0.4; Gianellaite's formula loads without its style tags."""

from __future__ import annotations

import collections
import random

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml7 as x7
import corpus_xml8 as x8
import schema_check as sc


def groups(*els):
    return [{"element": e, "stage": 1, "lines": []} for e in els]


LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)
REC = {
    "A": cx.XmlRecord("A", "SiO2", "trigonal", [465, 205, 128, 355], "532", [251.61], groups("O", "Si")),
    "B": cx.XmlRecord("B", "CaCO3", "trigonal", [1086, 282, 155, 712], "532", [422.67], groups("C", "Ca", "O")),
    "C": cx.XmlRecord("C", "CaSO4", "orthorhombic", [1017, 499, 415, 628], "532", [422.67], groups("Ca", "O", "S")),
    "D": cx.XmlRecord("D", "CaSO4·2H2O", "monoclinic", [1008, 493, 414, 620], "532", [422.67], groups("Ca", "O", "S")),
    "E": cx.XmlRecord("E", "FeS2", "isometric", [379, 343, 430, 377], "532", [248.33], groups("Fe", "S")),
}
ELEMENTS = {"A": "O Si", "B": "C Ca O", "C": "Ca O S", "D": "Ca O S", "E": "Fe S"}


def mix(libs=None, rel=True) -> x2.Sample:
    """Quartz-like A (5 own bands) with calcite-like B (4) and an impurity at 300."""
    a = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    b = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(a + b + [(300, 0.05, frozenset())], 1, rel, [("A", "O Si"), ("B", "C Ca O")], libs, "mix2", {"shares": [0.9, 0.1]})


def single(libs=None) -> x2.Sample:
    b = [(1086, 1.0, frozenset({0})), (282, 0.3, frozenset({0})), (712, 0.2, frozenset({0})), (155, 0.2, frozenset({0})), (300, 0.05, frozenset())]
    return x2.Sample(b, 1, True, [("B", "C Ca O")], libs, "single", {})


def valid(row: dict) -> str:
    doc = sc.rebuild(row)
    status, err = sc.check(doc, "xml8")
    assert status == "valid", (err, doc)
    return doc


def rows(s, ex="x5:A:mix:0", seed=0, **kw):
    return x8.rows_for_sample(s, ex, random.Random(seed), val=False, elements=True, **kw)


# ── the rows ──────────────────────────────────────────────────────────
def test_the_slot_rows_put_the_blank_last_and_take_the_form_the_libs_flag_chooses():
    plain = rows(mix())
    assert [r["kind"] for r in plain] == ["x8:slot"] * 3 and [r["form"] for r in plain] == ["slot"] * 3
    assert [r["completion"] for r in plain] == ["A", "B", x8.STOP] and plain[-1]["stop"]
    assert plain[0]["ex_id"].startswith("x8:A:mix:0:x8:slot:")
    for r in plain:
        doc = valid(r)
        assert doc.startswith("<sample>\n<raman") and doc.endswith("</phase>\n</sample>") and "<elements>" not in doc
        assert doc.index("</raman>") < doc.index('<phase id="1">')
    with_libs = rows(mix(libs=LIBS))
    assert [r["kind"] for r in with_libs] == ["x8:read", "x8:elslot", "x8:elslot", "x8:elslot"]
    assert valid(with_libs[0]).startswith("<sample>\n<libs") and valid(with_libs[0]).endswith("<elements>C Ca O Si</elements>\n</sample>")
    for r in with_libs[1:]:
        doc = valid(r)
        assert doc.startswith("<sample>\n<elements>C Ca O Si</elements>\n<raman") and doc.endswith("</phase>\n</sample>")
    assert with_libs[2]["prompt"].count('<phase id="1"><species>A</species></phase><phase id="2"><species>') == 1
    assert with_libs[3]["completion"] == x8.STOP and with_libs[3]["libs"] and all(r["n_phases"] == 2 for r in with_libs)


def test_a_lookup_with_libs_takes_the_elslot_form_whether_or_not_its_read_is_drawn():
    shown = rows(single(libs=LIBS), "x5:B:lookup:e0", lookup_only=True, lookup_libs=True)
    hidden = rows(single(libs=LIBS), "x5:B:lookup:e1", lookup_only=True, lookup_libs=False)
    plain = rows(single(), "x5:B:lookup:e2", lookup_only=True, lookup_libs=False)
    assert [r["kind"] for r in shown] == ["x8:read", "x8:elslot"]
    assert [r["kind"] for r in hidden] == ["x8:elslot"]
    assert [r["kind"] for r in plain] == ["x8:slot"]
    for r in (shown[1], hidden[0], plain[0]):
        doc = valid(r)
        assert "<band>3 0 0</band>" not in doc and r["completion"] == "B" and not r["stop"]  # own bands only, no stop
    assert valid(hidden[0]).startswith("<sample>\n<elements>C Ca O</elements>\n<raman")


def test_an_observed_single_asks_the_stop_by_its_form():
    x8.STOPS.update(x8.STOP_SHARES)
    with_libs = [rows(single(libs=LIBS), "x5:B:single:e0", seed=i) for i in range(30)]
    assert all(r[-1]["stop"] and r[-1]["kind"] == "x8:elslot" for r in with_libs)
    without = [rows(single(), "x5:B:single:e0", seed=i) for i in range(200)]
    share = sum(r[-1]["stop"] for r in without) / len(without)
    assert 0.02 < share < 0.25 and all(r[-1]["kind"] == "x8:slot" for r in without)
    assert all(next(x for x in r if x["kind"] != "x8:read")["completion"] == "B" for r in with_libs + without)


# ── the plan ──────────────────────────────────────────────────────────
def toy_ctx(plan="graph", common=None, scale=0.5, avoid=None) -> dict:
    assoc = {"A": ["B"], "B": ["A", ("C", "D")], "C": [], "D": [], "E": []}  # a group entry expands to its members
    same = {"C": ["D"], "D": ["C"]}
    return {"train_names": ["A", "B", "C", "D", "E"], "assoc": assoc, "same": same, "common": common or {},
            "profile": {"plan": plan, "plan_scale": scale, "avoid": avoid}}  # fmt: skip


def test_the_graph_plan_covers_every_associate_and_same_element_pair_with_the_common_member_first():
    pairs = x8.plan_pairs(toy_ctx(common={"B": 0.9, "C": 0.5}))
    assert pairs == [("B", "A", "associate"), ("B", "C", "associate"), ("B", "D", "associate"), ("C", "D", "same_elements")]
    graph, same = x8.graph_pairs(toy_ctx())
    assert graph == {frozenset("AB"), frozenset("BC"), frozenset("BD")} and same == {frozenset("CD")}


def test_the_fresh_plan_takes_common_pairs_outside_the_graph_by_weight_product():
    common = {"A": 0.9, "B": 0.8, "E": 0.7, "C": 0.5}
    pairs = x8.plan_pairs(toy_ctx("fresh", common=common, scale=0.5))  # round(0.5 x 4 planned) = 2 pairs
    assert pairs == [("A", "E", "fresh"), ("B", "E", "fresh")]
    assert x8.avoid_pairs(toy_ctx(common={"B": 0.9}, avoid="usgs_associates")) == {frozenset("AB"), frozenset("BC"), frozenset("BD")}
    assert x8.avoid_pairs(toy_ctx(common={"B": 0.9})) == set()


def fake_single(rec, peaks, pool, *key, exact, severity, libs, impurity_exact_share, inst_floor):
    if rec.species == "C" and not exact:
        return None  # the varied clean draw under the floor: the plan retries it exact
    b = [(1086, 1.0, frozenset({0})), (282, 0.3, frozenset({0})), (712, 0.2, frozenset({0})), (155, 0.2, frozenset({0})), (300, 0.05, frozenset())]
    return x2.Sample(b, 1, True, [(rec.species, ELEMENTS[rec.species])], LIBS if libs else None, "single", {"exact": exact})


def fake_mixture(recs, peaks, *key, libs, impurity_share, pool, min_later_bands, inst_floor, major_share, floor_scale):
    if recs[1].species == "C" and major_share == 0.25 and floor_scale == 1.0:
        return None  # the floor skips this draw at its first scale: the plan retries at the next
    a = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0}))]
    b = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(a + b, 1, True, [(r.species, ELEMENTS[r.species]) for r in recs], LIBS if libs else None, "mix2",
                     {"shares": [major_share, round(1 - major_share, 3)], "k": 8, "impurities": 0})  # fmt: skip


def plan_ctx(monkeypatch, **profile) -> dict:
    monkeypatch.setattr(x2, "single_sample", fake_single)
    monkeypatch.setattr(x2, "mixture_sample", fake_mixture)
    x8.SPECIES_ELEMENTS.update(ELEMENTS)
    x8.STOPS.update(x8.STOP_SHARES)
    ctx = toy_ctx(common={"B": 0.9, "C": 0.5})
    ctx["profile"].update({"plan_shares": x8.WALK, "plan_scales": x8.SCALES, "plan_renderings": 2, "plan_clean": True, "off_graph": 0,
                           "severity": None, "real_mix_share": 0.0, **profile})
    ctx.update(lv={"elements": True, "impurity_exact_share": 1.0, "mix_impurity_share": 0.5, "min_later_bands": 1}, census=collections.Counter(),
               admit=lambda s, what: s, rf=x8.rows_for_sample, by_name=REC, canon={k: [] for k in REC}, pool=None, reals={}, val_sp=set(),
               arm=(), tag="", inst_floor=True)  # fmt: skip
    return ctx


def test_plan_rows_walk_every_pair_clean_then_three_shares_at_two_renderings_and_retry_a_skipped_draw(monkeypatch):
    ctx = plan_ctx(monkeypatch)
    out = x8.plan_rows(ctx)
    first = [r for r in out if r["phase_index"] == 0]
    clean = [r for r in first if r["n_phases"] == 1]
    mixes = [r for r in first if r["n_phases"] == 2]
    assert x8.PLAN["planned"] == {"associate": 3, "same_elements": 1} and len(clean) == 4 and len(mixes) == 4 * 3 * 2
    assert all(r["plan_share"] == 1.0 and r["plan_scale"] == 1.0 for r in clean)
    assert collections.Counter(r["plan_share"] for r in mixes) == {0.75: 8, 0.5: 8, 0.25: 8}
    assert collections.Counter(r["plan_rendering"] for r in mixes) == {0: 12, 1: 12}
    assert {r["plan_scale"] for r in mixes if r["plan_rendering"] == 1} == {0.5, 2.0}  # alternating by pair
    assert x8.PLAN["retried"] == 1 and x8.PLAN["given_up"] == [] and ctx["census"]["plan: retried at the next floor scale"] == 1
    assert x8.PLAN["clean_retried"] == 1 and x8.PLAN["clean_skipped"] == 0 and ctx["census"]["plan clean: retried exact"] == 1
    assert {r["plan_exact"] for r in clean if r["plan_pair"][0] == "C"} == {True} and {r["plan_exact"] for r in clean if r["plan_pair"][0] != "C"} == {False}
    bc = [r for r in mixes if r["plan_pair"] == ["B", "C"] and r["plan_share"] == 0.25 and r["plan_rendering"] == 0]
    assert len(bc) == 1 and bc[0]["plan_scale"] == 0.5
    for r in out:
        assert r["form"] == ("elslot" if r["plan_libs"] else "slot") and r["kind"] == "x8:" + r["form"] or r["kind"] == "x8:read"
        if r["kind"] != "x8:read":
            valid(r)
    pair_libs = {tuple(r["plan_pair"]): r["plan_libs"] for r in first}
    assert all(r["plan_libs"] == pair_libs[tuple(r["plan_pair"])] for r in first)  # the clean draw shares the pair's conditions
    assert all(r["stop"] for r in out if r["n_phases"] == 1 and r["phase_index"] == 1)  # the clean draw's stop, where asked
    assert all(any(c["phase_index"] == 1 for c in out if c["ex_id"] == r["ex_id"].replace(":x8:elslot:0", ":x8:elslot:1")) for r in clean if r["plan_libs"])


def test_the_census_reports_the_plan_coverage_and_the_element_silent_share(monkeypatch):
    ctx = plan_ctx(monkeypatch)
    out = x8.plan_rows(ctx)
    c = x8.census(out)
    assert c["plan"]["planned_pairs"] == {"associate": 3, "same_elements": 1} and c["plan"]["realized_pairs"] == {"associate": 3, "same_elements": 1}
    assert c["plan"]["zero_draw_pairs"] == {"associate": 0, "same_elements": 0} and c["plan"]["retried"] == 1 and c["plan"]["given_up"] == 0
    assert c["plan"]["clean_retried"] == 1 and c["plan"]["clean_skipped"] == 0
    assert c["plan"]["draws"]["associate share 0.75 rendering 0 scale 1.0"] == 3 and c["plan"]["draws"]["same_elements share 0.25 rendering 0 scale 1.0"] == 1
    silent = sum(v for k, v in c["multi_phase_by_form"].items() if k.endswith("silent"))
    discr = sum(v for k, v in c["multi_phase_by_form"].items() if k.endswith("discriminable"))
    assert silent == 6 and discr == 18  # C-D shares its element set; the three B pairs each add an element
    assert set(c["form_by_variant"]) <= {"single slot", "single elslot", "mix2 slot", "mix2 elslot"}
    assert x8.element_silent(["C", "D"]) and not x8.element_silent(["B", "C"]) and x8.element_silent(["B", "A", "D"]) is False
    assert x8.element_silent(["B", "Unknown"]) is None


def test_the_anneal_profile_is_the_budget_at_0_4_with_the_ring_off_and_a_fresh_plan():
    b, a = x8.PROFILES["budget30"], x8.PROFILES["anneal30"]
    assert a["lookup_exact"] == 13 and a["lookup_light"] == 26 and a["mixtures"] == 6 and a["single_varied"] == 1 and a["real_variants"] == 2
    assert a["common_mixtures"] == 0 and a["plan"] == "fresh" and a["plan_scale"] == 0.4 and a["avoid"] == "usgs_associates" and a["off_graph"] == 1
    assert a["severity"] == b["severity"] and a["plan_shares"] == b["plan_shares"] == x8.WALK and a["stop_shares"] == b["stop_shares"]
    assert b["common_mixtures"] == 32 and b["common_third_every"] == 3 and b["common_shares"] == x8.WALK and b["plan"] == "graph" and b["off_graph"] == 2
    assert b["sample_levers"]["minor_floor"] == 2 and b["sample_levers"]["floor_skip"]


def test_gianellaite_loads_without_its_style_tags_and_gets_fact_rows():
    recs = {"trained": [{"species": "Gianellaite", "formula": "[(NHg2)2](SO4)(H2O)<sub><i>x</i></sub>", "system": "isometric", "bands": [1, 2, 3, 4],
                         "laser_nm": "532", "libs": [], "libs_groups": groups("H", "Hg", "N", "O", "S")}]}  # fmt: skip
    rec = x8.load_records(recs)[0]
    assert rec.formula == "[(NHg2)2](SO4)(H2O)x"
    facts = x7.fact_rows(rec, 1, random.Random(0), val=False)
    assert [f"{r['given']}->{r['blank']}" for r in facts] == ["species->formula", "species->elements", "formula->elements"]
    for r in facts:
        valid({**r, "kind": "x8:fact"})
