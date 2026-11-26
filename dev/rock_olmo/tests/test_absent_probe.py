"""absent_probe.py and the chain's check (xml12, §31n): the answer's parser and the gates, an answer judged against the
rule's, the tuples set's asks, the tables; and drive_assign reading every name against the whole block -- a name the
report objects to gives way to the first sampled name it does not."""

from __future__ import annotations

import collections

import absent_probe as AP
import corpus_absent as A
import probe_xml7 as p7
from test_corpus_absent import ELS, REF, double
from test_probe_assign import LIBS, mix

STOP = A.STOP
hit = lambda a, m: a.strip().lower() == m.lower()  # noqa: E731


def test_the_answer_is_the_stop_the_bands_or_the_elements():
    assert A.parse_answer(STOP + "</absent>\n</sample>", "bands") == STOP and A.parse_answer("  " + STOP, "elements") == STOP
    assert A.parse_answer("<band>2 8 9</band><band>4 7 8</band></absent>\n</sample><band>9 9 9</band>", "bands") == [289, 478]  # what follows the line is not read
    assert A.parse_answer("Al Na</absent>\n</sample>", "elements") == ["Al", "Na"] and A.parse_answer("Al Na<band>", "elements") == ["Al", "Na"]
    assert A.parse_answer("", "bands") is None and A.parse_answer("Quartz", "bands") is None and A.parse_answer("</absent>", "elements") is None


def test_the_gates_read_the_report():
    assert not A.objects(STOP) and not A.objects(None) and A.objects([289]) and not A.objects([289], gate="two") and A.objects([289, 478], gate="two")
    assert A.objects(STOP, ["Al"]) and A.objects(STOP, ["Al"], gate="two") and not A.objects(STOP, STOP) and not A.objects(None, None)  # an element always objects


def test_an_answer_is_judged_against_the_rules():
    a = {"gold": "<band>2 8 9</band><band>4 7 8</band>", "content": "bands", "grid": 1}
    j = AP.judge([289, 478], a)
    assert j["exact"] and j["near"] and j["count"] and j["hit"] == 2 and j["missed"] == 0 and j["false"] == 0 and j["any"] and j["two"] and j["gold_any"] and j["gold_two"]
    j = AP.judge([290, 478], a)
    assert not j["exact"] and j["near"] and j["hit"] == 1 and j["missed"] == 1 and j["false"] == 1  # one off on a 1 cm-1 block: near
    assert not AP.judge([290, 480], {**a, "gold": "<band>2 9 5</band><band>4 8 0</band>", "grid": 5})["near"]  # a coarser grid is exact or not
    j = AP.judge([289], a)
    assert not j["exact"] and not j["near"] and not j["count"] and j["any"] and not j["two"] and j["missed"] == 1
    j = AP.judge(STOP, a)
    assert not j["exact"] and not j["any"] and j["gold_any"] and j["missed"] == 2 and not j["unusable"]
    assert AP.judge(STOP, {"gold": STOP, "content": "bands"})["exact"] and AP.judge(None, {"gold": STOP, "content": "bands"})["exact"] is False  # nothing usable is not the stop
    assert AP.judge(None, a)["unusable"] and AP.judge([289], {"gold": STOP, "content": "bands"})["false"] == 1
    e = {"gold": "Al Na", "content": "elements"}
    assert AP.judge(["Al", "Na"], e)["exact"] and not AP.judge(["Na", "Al"], e)["exact"] and AP.judge(["Na", "Al"], e)["near"] and AP.judge(["Al"], e)["missed"] == 1


def test_the_tuples_set_asks_every_member_and_every_wrong_name_on_file():
    s = double()
    blocks = {("libs", 0, 2, 0): {"names": ["Calcite", "Malachite"], "still": ["Calcite", "Malachite"]}, ("libs", 0, 2, 1): {"names": ["Calcite", "Malachite"], "still": ["Malachite"]}}
    rows = [{"form": "libs", "t": 0, "n": 2, "k": 0, "cat": "first", "greedy": "Albite"}, {"form": "libs", "t": 0, "n": 2, "k": 1, "cat": "remainder", "greedy": "albite, a feldspar"},
            {"form": "libs", "t": 0, "n": 2, "k": 1, "cat": "remainder", "greedy": "Calcite"}, {"form": "libs", "t": 0, "n": 2, "k": 0, "cat": "first", "greedy": "Malachite"},
            {"form": "libs", "t": 0, "n": 2, "k": 0, "cat": "first", "greedy": "Unobtainite"}, {"form": "libs", "t": 9, "n": 2, "k": 0, "cat": "first", "greedy": "Quartz"}]  # fmt: skip
    who = lambda a, names, j, still: "right" if any(hit(a.split(",")[0], m) for m in still) else "removed" if any(hit(a, m) for m in names[:j]) else "outside"  # noqa: E731
    lookup = lambda a, lower: lower.get(a.strip().lower()) or lower.get(a.split(",")[0].strip().lower())  # noqa: E731
    asks = AP.tuple_asks(blocks, rows, {("libs", 0, 2): s, ("raman", 0, 2): double(libs=False)}, REF, ELS, hit, who, lookup, {m.lower(): m for m in REF})
    got = [(a["form"], a["name"], a["who"], a["content"]) for a in asks]
    assert got == [("libs", "Calcite", "right", "bands"), ("libs", "Calcite", "right", "elements"), ("libs", "Malachite", "right", "bands"), ("libs", "Malachite", "right", "elements"),
                   ("libs", "Albite", "wrong", "bands"), ("libs", "Albite", "wrong", "elements"), ("raman", "Calcite", "right", "bands"), ("raman", "Malachite", "right", "bands")]  # fmt: skip
    albite = asks[4]
    assert albite["wrong_at"] == "first" and albite["gold"] == "<band>2 8 9</band><band>4 7 8</band><band>5 0 7</band>" and albite["n"] == 2 and albite["t"] == 0
    assert asks[0]["leader"] is True and asks[2]["leader"] is False and asks[0]["gold"] == STOP  # a removed mineral named again and a name with no spectrum are not wrong names


def test_the_tables_and_the_report(monkeypatch):
    def rows(n_exact, who, content="bands", **kw):
        a = {"gold": "<band>2 8 9</band>" if who == "wrong" else STOP, "content": content, "grid": 1}
        return [{**a, "who": who, "libs": False, "phases": ["a", "b", "c"], **AP.judge([289] if (i < n_exact) == (who == "wrong") else STOP, a), **kw} for i in range(4)]

    R = rows(3, "wrong") + rows(4, "right")
    T = AP.table(R, AP.VARIANT)
    assert T["the bands, a wrong name"]["n"] == 4 and T["the bands, a wrong name"]["exact"] == 3 and T["the bands, a wrong name"]["any"] == 3 and T["the bands, a wrong name"]["gold_any"] == 4
    assert T["the bands, a right name"]["exact"] == 4 and T["the bands, a right name"]["any"] == 0 and T["the bands, a right name"]["any_agree"] == 4 and AP.pct(3, 4) == "75.0" and AP.pct(0, 0) == "–"
    monkeypatch.setattr(AP.ER, "read_jsonl", lambda p: R if "_m." in p else [])
    text = AP.report(["m", "nothing on file"])
    assert text.startswith("# The absent row") and "## Held-out samples" in text and "## The §31g tuples' whole blocks" in text
    assert "| the bands, a wrong name | 4 | 75.0 · 75.0 · 75.0 · 0.0 |" in text and "| a wrong name | any | 4 | 75.0 · 100.0 · 75.0 |" in text and "| a right name | any | 4 | 0.0 · 0.0 · 100.0 |" in text
    assert "| 3 minerals | 8 | 75.0 · 0.0 | 75.0 · 100.0 |" in text


# ── the chain's check ────────────────────────────────────────────────
def _chain(monkeypatch, slots, samples, verdicts, gate="any", check="absent", tries=7):
    """drive_assign on Quartz + Calcite with LIBS: `slots` the greedy names in order, `samples` the sampled names,
    `verdicts` {name: (the elements form's answer, the bands form's)}."""
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "ASSIGN_FORM", "bands")
    monkeypatch.setattr(p7, "CHECK", check)
    monkeypatch.setattr(p7, "CHECK_GATE", gate)
    monkeypatch.setattr(p7, "CHECK_TRIES", tries)
    slots, samples, seen = iter(slots), iter(samples), collections.defaultdict(list)

    def gen(prompts, step):
        seen[step] += prompts
        if step == "read":
            return ["C Ca O Si" for _ in prompts]
        if step == "slot":
            return [next(slots) for _ in prompts]
        if step == "elements":
            return ["O Si" if "Quartz" in p else "C Ca O" for p in prompts]
        if step == "assign":
            return ["<band>1 2 8</band><band>2 0 5</band><band>2 8 2</band><band>4 6 5</band>" if "<species>Quartz" in p else "<band>1 5 6</band><band>7 1 2</band><band>1 0 8 6</band><band>1 4 3 5</band>" for p in prompts]
        if step == "absent":
            out = []
            for p in prompts:
                name = p.split("<species>")[1].split("</species>")[0]
                out.append(verdicts[name][0 if 'content="elements"' in p else 1])
            return out
        raise AssertionError(step)

    def sample(prompts, step, seed):
        seen["sample"] += prompts
        seen["seeds"].append(seed)
        return [next(samples) for _ in prompts]

    gen.sample = sample
    r = p7.drive_assign(gen, [{"cond": "mixture", "sub": "raman+libs", "gold": ["Quartz", "Calcite"], "sample": mix(LIBS)}], p7.Fmt8())[0]
    return r, seen


OK, BAD = (STOP, STOP), ("Al Na</absent>", "<band>2 8 9</band><band>5 0 7</band></absent>")


def test_a_name_the_report_objects_to_gives_way_to_a_sampled_name_it_does_not(monkeypatch):
    r, seen = _chain(monkeypatch, ["Albite", "Calcite", STOP], ["Albite", STOP, "Baryte", "Quartz"], {"Albite": BAD, "Baryte": (STOP, "<band>9 8 8</band>"), "Quartz": OK, "Calcite": OK})
    assert r["names"] == ["Quartz", "Calcite"] and r["replaced"] == [{"k": 0, "from": "Albite", "to": "Quartz", "try": 4}] and "kept_objected" not in r
    assert [(c["name"], c["objects"]) for c in r["checks"]] == [("Albite", True), ("Baryte", True), ("Quartz", False), ("Calcite", False)]  # a name tried before and the stop are not checked again
    assert r["checks"][0]["elements"] == ["Al", "Na"] and r["checks"][0]["bands"] == [289, 507] and r["checks"][2]["bands"] == STOP
    assert len(seen["sample"]) == 4 and len(set(seen["seeds"])) == 4 and all(p == seen["slot"][0] for p in seen["sample"])  # the slot's own prompt, a new seed a try
    first = seen["absent"][0]
    assert 'content="elements"' in first and "<elements>C Ca O Si</elements>" in first and '<phase id="1"><species>Albite</species></phase>\n<absent id="1" content="elements">' in first
    late = [p for p in seen["absent"] if "<species>Calcite" in p and 'content="bands"' in p][0]
    assert late.count("<band") == 9 and "4 6 5</band>" in late and "Quartz" not in late  # the second name too is read against the WHOLE block, alone
    assert len(seen["assign"]) == 2 and "<species>Quartz" in seen["assign"][0] and "Albite" not in seen["assign"][0]  # the assignment is asked of the name that stands


def test_the_name_stands_when_no_sampled_name_passes_and_the_gate_can_ask_for_two(monkeypatch):
    r, seen = _chain(monkeypatch, ["Quartz", "Calcite", STOP], ["Albite"] * 3, {"Quartz": (STOP, "<band>3 5 5</band>"), "Albite": BAD, "Calcite": OK}, tries=3)
    assert r["names"] == ["Quartz", "Calcite"] and "replaced" not in r and r["kept_objected"] == [{"k": 0, "name": "Quartz", "tried": ["Albite"]}]
    assert len(seen["sample"]) == 3  # every try is spent; a name sampled again is not checked again
    r, seen = _chain(monkeypatch, ["Quartz", "Calcite", STOP], [], {"Quartz": (STOP, "<band>3 5 5</band>"), "Calcite": OK}, gate="two")
    assert r["names"] == ["Quartz", "Calcite"] and not seen["sample"] and [c["objects"] for c in r["checks"]] == [False, False]  # one band listed does not object at `two`


def test_without_the_check_the_chain_is_as_it_was(monkeypatch):
    r, seen = _chain(monkeypatch, ["Albite", STOP, STOP], [], {}, check=None)  # the last stop answers the chain's confirm
    assert r["names"] == ["Albite"] and not seen["absent"] and not seen["sample"] and "checks" not in r
    assert p7.MAX_NEW["absent"] >= 40 and p7.CHECK is None  # three bands of four digits run under 40 tokens; off by default


def test_the_check_prompt_is_the_corpus_bytes():
    s = double()
    r = A.row(s, "Albite", "bands", "wrong", "x", __import__("random").Random(1), REF, ELS)
    import schema_check as sc

    assert sc.rebuild({"prompt": p7.absent_prompt(s, "Albite", "bands", "C Ca Cu H O"), "completion": r["completion"]}) == sc.rebuild(r)
    assert "<elements>" not in p7.absent_prompt(double(libs=False), "Albite", "bands", None)


def test_the_checks_census_and_the_chain_report(monkeypatch, tmp_path):
    row = lambda names, got, share, extra, **kw: {"kind": "chain", "form": "libs", "cap": "8 a phase", "n": len(names), "names": names, "model_names": got, "share": share, "extra": extra, **kw}  # noqa: E731
    chk = [row(["A", "B", "C"], ["A", "B"], 2 / 3, 0, checks=[{"k": 0, "name": "X", "objects": True}, {"k": 0, "name": "A", "objects": False}, {"k": 1, "name": "B", "objects": False}],
               replaced=[{"k": 0, "from": "X", "to": "A", "try": 1}]),
           row(["D", "E", "F"], ["D", "Y"], 1 / 3, 1, checks=[{"k": 0, "name": "D", "objects": True}, {"k": 1, "name": "Y", "objects": True}],
               kept_objected=[{"k": 0, "name": "D", "tried": []}, {"k": 1, "name": "Y", "tried": ["Z"]}])]  # fmt: skip
    c = AP.census(chk, hit)
    assert c["read: a right name"] == 2 and c["read: a wrong name"] == 2 and c["objected: a right name"] == 1 and c["objected: a wrong name"] == 2  # the sampled name A is not a slot's own
    assert c["replaced: wrong -> right"] == 1 and c["stood, objected: a right name"] == 1 and c["stood, objected: a wrong name"] == 1
    run_ = [row(["A", "B", "C"], ["X", "B"], 1 / 3, 1), row(["D", "E", "F"], ["D", "Y"], 1 / 3, 1)]
    files = {"chain_scaling_m.libs.jsonl": run_, "absent_chain_any_m.libs.jsonl": chk, "chain_scaling_p31g-s2a.libs.jsonl": run_}
    monkeypatch.setattr(AP.ER, "read_jsonl", lambda p: files.get(p.rsplit("/", 1)[-1], []))
    text = AP.chain_report("m")
    assert "## with LIBS" in text and "## Raman only" not in text
    assert "| 3 | the gate `any` | 2 | 33.3 → 50.0, +16.7" in text and "| 1.00 → 0.50 |" in text  # paired by sample: one chain gains a mineral and loses a wrong name
    assert "objected to 50.0 % of the right and 100.0 % of the wrong" in text and "wrong -> right 1" in text and "objected and stood: 1 right, 1 wrong" in text
    assert AP.chain_rows("nothing") == {}
