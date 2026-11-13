"""dose_report (§31d): the between-mineral slope paired with the control, the registered verdict, the within-mineral
slope over the fork and the quarter ends, and the controls -- on a planted dose."""

from __future__ import annotations

import json
import math
import random

import dose_report as D

LEVELS = (500, 1000, 2000, 3000, 4000, 5000)


def _plan(n=12):
    m = {}
    for i in range(n * len(LEVELS)):
        lvl = LEVELS[i % len(LEVELS)]
        add = lvl - 200
        m[f"s{i}"] = {"level": lvl, "base": 200, "added": add, "total": lvl, "by_quarter": [add // 4] * 4}
    return {"minerals": m}


def _rows(plan, p_of, rng, n=24):
    out = []
    for m, v in plan["minerals"].items():
        for j in range(n):
            ex = rng.random() < p_of(m, v)
            out.append({"k": 0, "gold_n": 2, "group": "dose", "names": [m], "gold": [m, f"u{j}"], "exact": ex, "band_acc": 0.9 if ex else 0.7,
                        "gold_mask": [1, 1, 0, 0], "pred_mask": [1, 1, 0, 0] if ex else [1, 0, 1, 0]})
        out.append({"k": 0, "gold_n": 2, "group": "dose", "names": [f"u{m}"], "gold": [m, f"u{m}"], "exact": False, "band_acc": 0.7, "gold_mask": [1, 0], "pred_mask": [1, 1]})
    out += [{"k": 0, "gold_n": 2, "group": "control", "names": ["u1"], "gold": ["u1", "u2"], "exact": True, "band_acc": 1.0, "gold_mask": [1, 0], "pred_mask": [1, 0]}] * 5
    return out


def _write(d, label, rows, kind="assign"):
    (d / f"dose_{kind}_{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_a_planted_dose_reads_steep_and_a_plateau_reads_flattening(tmp_path):
    plan, rng = _plan(), random.Random(0)
    steep = lambda m, v: min(0.95, 0.15 + 0.2 * math.log2(v["total"] / 500))  # noqa: E731  +20 a doubling throughout
    _write(tmp_path, D.CTRL, _rows(plan, lambda m, v: 0.15, rng))
    _write(tmp_path, D.END, _rows(plan, steep, rng))
    for q, lab in enumerate(D.HELD):
        _write(tmp_path, lab, _rows(plan, lambda m, v, q=q: min(0.95, 0.15 + 0.2 * math.log2((200 + q * v["added"] / 4) / 200)) if q else 0.15, rng))
    text = D.report(plan, str(tmp_path))
    assert "**The registered rule: STEEP at the top.**" in text
    assert "## D2. Within minerals" in text and "Mean within-mineral slope over 72 minerals: +" in text
    assert "| p31b-s2a | 5 | 100.0 | 100.0 | 72 | 0.0 | 70.0 |" in text  # the controls: the control pairs, the unstaged partner first
    # a plateau from 2,000 up: with 36 minerals in the top half the interval is too wide to call (undetermined, as the rule
    # should say); with 240 it reads as flattening
    plateau = lambda m, v: 0.15 + 0.2 * min(math.log2(v["total"] / 500), 2.0)  # noqa: E731
    _write(tmp_path, D.END, _rows(plan, plateau, random.Random(1)))
    assert "**The registered rule: UNDETERMINED at the top.**" in D.report(plan, str(tmp_path))
    big = _plan(80)
    _write(tmp_path, D.CTRL, _rows(big, lambda m, v: 0.15, random.Random(2), n=60))
    _write(tmp_path, D.END, _rows(big, plateau, random.Random(3), n=60))
    assert "**The registered rule: FLATTENING at the top.**" in D.report(big, str(tmp_path))


def test_the_verdict_rule():
    assert D.verdict((0.30, 0.2, 0.4), (0.15, 0.04, 0.26)) == "STEEP at the top"
    assert D.verdict((0.30, 0.2, 0.4), (0.02, -0.05, 0.08)) == "FLATTENING at the top"
    assert D.verdict((0.30, 0.2, 0.4), (0.08, -0.02, 0.18)) == "UNDETERMINED at the top"
    assert D.verdict((0.05, 0.0, 0.1), (0.04, -0.03, 0.09)) == "UNDETERMINED at the top"  # below +10 but not below the lower half's estimate


def test_the_tables_are_the_reports_numbers(tmp_path):
    """tables() is what report() prints and what the demo page charts (p31d_demo): the same reads as numbers."""
    plan, rng = _plan(), random.Random(0)
    dose = lambda m, v: min(0.95, 0.15 + 0.2 * math.log2(v["total"] / 500))  # noqa: E731
    _write(tmp_path, D.CTRL, _rows(plan, lambda m, v: 0.15, rng))
    _write(tmp_path, D.END, _rows(plan, dose, rng))
    for q, lab in enumerate(D.HELD):
        _write(tmp_path, lab, _rows(plan, lambda m, v, q=q: 0.15 + 0.1 * q, rng))
    lead = [{"group": "dose", "gold_n": 2, "share": 0.9, "a": "s0", "model_first_ok": True, "model_every": False},
            {"group": "dose", "gold_n": 2, "share": 0.1, "a": "s0", "model_first_ok": False, "model_every": False},  # the partner leads: not read
            {"group": "control", "gold_n": 2, "share": 0.5, "a": "u1", "model_first_ok": False, "model_every": False}]  # fmt: skip
    _write(tmp_path, D.END, lead, kind="chain")
    T, text = D.tables(plan, str(tmp_path)), D.report(plan, str(tmp_path))
    assert T["levels"] == list(LEVELS) and [r["minerals"] for r in T["d1"]] == [12] * len(LEVELS) and T["have"] == [*D.HELD, D.END, D.CTRL]
    for r in T["d1"]:  # every D1 line of the report is its row of the table
        assert f"| {r['level']} | 12 | {r['records']:.1f} | {D.pct(r['ctrl'])} | {D.pct(r['end'])} | {D.pct(r['gain'], True)} |" in text
    assert T["verdict"] in text and len(T["slopes"]) == 3 and T["slopes"][0]["minerals"] == 72
    assert T["d2"]["n"] == 72 and len(T["points"]["s0"]) == len(D.HELD) and [b["lo"] for b in T["d2"]["pooled"]] == [lo for lo, _ in D.BINS]
    assert T["d2"]["pooled"][-1]["hi"] is None and f"points a doubling (95 % {D.pct(T['d2']['mean_slope'][1], True)} .. " in text
    c = {r["label"]: r for r in T["c1"]}
    assert c[D.CTRL]["control_n"] == 5 and c[D.CTRL]["control"] == 1.0 and c[D.CTRL]["partner_n"] == 72
    n1 = T["n1"]["rows"][0]  # s0 is a level-500 mineral: one chain it leads, the first name right
    assert n1["level"] == 500 and n1["n"] == 1 and n1["first_end"] == 1.0 and n1["first_ctrl"] is None
    assert T["n1"]["controls"] == [{"label": D.END, "n": 1, "first": 0.0, "every": 0.0}]
    assert D.leads(lead[0], plan["minerals"]) and not D.leads(lead[1], plan["minerals"]) and not D.leads(lead[2], plan["minerals"])
