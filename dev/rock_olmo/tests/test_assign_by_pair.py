"""assign_by_pair: the assign readout's two-phase records classed by whether their pair trained and by the probe's
association tag; the controls (the rarer phase's exposure, the paired phase-1 comparison, the OLS) separate pair
exposure from species familiarity."""

from __future__ import annotations

import random

import assign_by_pair as A


def _rec(a, b, k=0, share=0.25, acc=0.8, floor=0.65, exact=False, assoc=False, group="random", cond="mixture", sub="raman"):
    return {"gold": [a, b], "gold_n": 2, "k": k, "cond": cond, "sub": sub, "share": share, "band_acc": acc, "all_ones_acc": floor,
            "exact": exact, "precision": acc, "recall": acc, "hom_pair": assoc, "group": group, "model": "m"}


PAIRS = {frozenset(("Quartz", "Calcite")): {"pair": ["Calcite", "Quartz"], "n": 12, "n_assign": 12, "first": {"Quartz": 9, "Calcite": 3}}}


def test_classify_and_the_two_phase_filter():
    q = _rec("Quartz", "Calcite", assoc=True, group="assemblage")
    c = A.classify(q, PAIRS)
    assert c["trained"] and c["n"] == 12 and c["same_order"] and c["assoc"] and c["group"] == "assemblage"
    c2 = A.classify(_rec("Calcite", "Quartz"), PAIRS)
    assert c2["same_order"]  # Calcite was first in 3 training samples
    assert not A.classify(_rec("Albite", "Rutile"), PAIRS)["trained"]
    rows = [q, _rec("Albite", "Rutile", share=1.0), {**_rec("A", "B"), "gold_n": 1}, _rec("A", "B", cond="realmix", share=None)]
    assert len(A.two_phase(rows)) == 2  # the share-1.0 mixture and the single are not two-phase blocks


def test_report_renders_every_section():
    rows = [_rec("Quartz", "Calcite", assoc=True, group="assemblage", acc=0.9, exact=True), _rec("Quartz", "Calcite", k=1, acc=0.95),
            _rec("Albite", "Rutile"), _rec("Albite", "Rutile", k=1, acc=0.9), _rec("Quartz", "Rutile", acc=0.7)]
    text = A.report(rows, PAIRS, "t", species={"Quartz": 2000, "Calcite": 3000, "Albite": 220, "Rutile": 600}, n_boot=5)
    for head in ("## slot 1: association x trained", "## slot 2: association x trained", "draw group x trained", "by training exposure",
                 "the phase order", "rarer phase's training exposure", "Paired on the phase-1 species", "by the phase-1 mineral's own training samples"):
        assert head in text
    assert "| association, trained | 1 | 1 | 90.0 | 65.0 | +25.0 | 100.0 |" in text


def test_regress_separates_exposure_from_familiarity():
    """Lift driven only by the phase-1 species' exposure, the trained pairs drawn among the familiar species: the raw
    trained gap is large, the controlled trained term near zero, the exposure term recovered."""
    rng = random.Random(1)
    species = {f"s{i}": 200 * 2 ** (i % 5) for i in range(200)}
    rows, pairs = [], {}
    for i in range(200):
        a, b = f"s{i}", f"s{(i * 7 + 3) % 200}"
        trained = species[a] >= 1600
        if trained:
            pairs[frozenset((a, b))] = {"pair": sorted((a, b)), "n": 5, "n_assign": 5, "first": {a: 5}}
        for _ in range(6):
            lift = 0.03 * (species[a].bit_length() - 8) + rng.gauss(0, 0.02)
            rows.append(_rec(a, b, share=rng.choice((0.25, 0.5)), acc=0.65 + lift, floor=0.65))
    for r in rows:
        r["_c"] = A.classify(r, pairs)
    g = A.regress(rows, species, None, n_boot=20)
    t, e = g["terms"].index("trained"), g["terms"].index("log2 exposure, phase 1")
    assert g["lift"]["uncontrolled_trained"] > 0.05
    assert abs(g["lift"]["beta"][t]) < 0.01 and abs(g["lift"]["beta"][e] - 0.03) < 0.005
