"""long_report (§31e, r61): the registered rules and the dose arm's read on planted rows."""

from __future__ import annotations

import long_report as L


def test_the_registered_rules():
    old = {True: 0.641, False: 0.340}
    assert L.pays({True: 0.721, False: 0.420}, old) == "THE BUILD PAYS" and L.pays({True: 0.80, False: 0.41}, old) == "THE BUILD DOES NOT PAY EIGHT POINTS IN BOTH FORMS"
    assert L.pays({True: 0.8}, old) == "no read" and L.pays({}, old) == "no read"
    assert L.dose_holds(0.15) == "THE DOSE HOLDS" and L.dose_holds(0.149) == "THE DOSE DOES NOT HOLD FIFTEEN POINTS" and L.dose_holds(None) == "no read"
    assert L.facts_pay({"dose": 0.88, "staged": 0.90}) == "THE FACT ROWS PAY" and L.facts_pay({"dose": 0.93, "staged": 0.879}) == "THE FACT ROWS DO NOT REACH 88 ON BOTH PROBES"
    assert L.facts_pay({}) == "no read" and L.facts_pay({"dose": 0.9, "staged": None}) == "no read"
    assert L.general_ok(53.0, 30.0) == "WITHIN" and L.general_ok(52.9, 25.0) == "PAST THE BOUND" and L.general_ok(55.0, 30.1) == "PAST THE BOUND" and L.general_ok(None, 28.0) == "no read"
    assert L.within(0.99, 0.995, 0.01) == "WITHIN" and L.within(0.97, 0.995, 0.01) == "OUTSIDE" and L.within(None, 0.9, 0.01) == "no read"
    assert L.not_under(0.80, 0.817, 0.02) == "HOLDS" and L.not_under(0.79, 0.817, 0.02) == "UNDER" and L.not_under(0.95, 0.817, 0.02) == "HOLDS"


def test_the_arm_is_read_by_mineral_where_it_leads():
    rows = [{"gold": ["Lift1", "P"], "exact": True}] * 3 + [{"gold": ["Lift1", "Q"], "exact": False}]  # 0.75
    rows += [{"gold": ["Lift2", "P"], "exact": True}]  # 1.0
    rows += [{"gold": ["Held1", "P"], "exact": False}] * 2 + [{"gold": ["Held2", "Q"], "exact": True}, {"gold": ["Held2", "P"], "exact": False}]  # 0.0 and 0.5
    rows += [{"gold": ["P", "Lift1"], "exact": False}] * 5  # the partner leads: no part of the read
    a = L.arm_read(rows, {"Lift1", "Lift2"}, {"Held1", "Held2"}, "exact")
    assert a["n"] == (2, 2) and a["lifted"] == 0.875 and a["held"] == 0.25 and a["diff"] == 0.625 and a["lo"] <= a["diff"] <= a["hi"]
    assert L.arm_read(rows[:5], {"Lift1", "Lift2"}, {"Held1"}, "exact")["diff"] is None  # a group with no row: no difference


def test_the_level_bins():
    assert [L.level_bin(x) for x in (500, 599, 600, 999, 1000, 1493, 1500, 2500, 3500)] == [b[0] for b in (L.BINS[0], L.BINS[0], L.BINS[1], L.BINS[1], L.BINS[2], L.BINS[2], L.BINS[3], L.BINS[4], L.BINS[5])]
