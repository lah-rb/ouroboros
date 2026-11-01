"""probe_steps (§26f): the xml4 driver's bookkeeping -- the count clamped, fills kept to bands in the remaining block,
subtraction, an empty fill stops, the remainder reported, one lookup per group -- with a scripted generator."""

from __future__ import annotations

import re

import corpus_xml2 as x2
import probe_steps as st


def test_parse_count_clamps_and_defaults():
    assert st.parse_count("2") == 2 and st.parse_count("7") == 3 and st.parse_count("0") == 1 and st.parse_count("") == 1


def test_parse_fill_keeps_only_bands_in_the_remaining_block_with_their_rel():
    rem = [(282, 0.4), (465, 1.0), (1086, 0.8)]
    got = st.parse_fill('<raman><band rel="99">4 6 5</band><band>9 9 9</band><band>4 6 5</band><band>2 8 2</band></raman></phase>', rem)
    assert got == [(282, 0.4), (465, 1.0)]  # the invented 999 dropped, the repeat dropped, rel from the observation


def test_parse_name():
    assert st.parse_name("Calcite</species>") == "Calcite" and st.parse_name(" Quartz\n") == "Quartz"


def scripted(count: str, fills: list[str]):
    """A generator: the count, then the fills in order (one per call per item), lookups named by the first band."""
    queue = list(fills)

    def gen(prompts, step):
        out = []
        for p in prompts:
            if step == "count":
                out.append(count)
            elif step == "fill":
                out.append(queue.pop(0) if queue else "")
            else:
                b = re.search(r"<band[^>]*>([\d ]+)</band>", p)
                out.append(f"N{b.group(1).replace(' ', '')}" if b else "LIBS")
        return out

    return gen


def sample() -> x2.Sample:
    bands = [(205, 0.3, frozenset({0})), (282, 0.4, frozenset({1})), (300, 0.1, frozenset()), (465, 1.0, frozenset({0})), (1086, 0.8, frozenset({1}))]
    return x2.Sample(bands, 1, True, [("Quartz", ""), ("Calcite", "")], None, "mix2")


def test_the_driver_counts_fills_subtracts_and_looks_up():
    gen = scripted("2", ["<raman><band>2 0 5</band><band>4 6 5</band></raman>", "<raman><band>2 8 2</band><band>1 0 8 6</band></raman>"])
    (r,) = st.drive(gen, [{"sample": sample()}])
    assert r["count"] == 2 and r["groups"] == [[205, 465], [282, 1086]] and r["remainder"] == [300]
    assert r["names"] == ["N205", "N282"]


def test_the_trace_records_every_call_with_what_each_fill_was_shown():
    gen = scripted("2", ["<raman><band>2 0 5</band><band>4 6 5</band></raman>", "<raman><band>2 8 2</band><band>1 0 8 6</band></raman>"])
    trace = []
    (r,) = st.drive(gen, [{"sample": sample()}], trace=trace)
    assert [t["step"] for t in trace] == ["count", "fill", "fill", "lookup", "lookup"] and all(t["i"] == 0 for t in trace)
    assert trace[0]["parsed"] == 2 and trace[0]["prompt"].startswith("<|fim_prefix|><sample num=\"")
    f0, f1 = trace[1], trace[2]
    assert (f0["k"], f0["left"], f0["remaining"], f0["parsed"]) == (0, 2, [205, 282, 300, 465, 1086], [205, 465])
    assert (f1["k"], f1["left"], f1["remaining"], f1["parsed"]) == (1, 1, [282, 300, 1086], [282, 1086])
    assert [t["parsed"] for t in trace[3:]] == r["names"] == ["N205", "N282"]
    assert st.drive(gen, [{"sample": sample()}]) is not None  # no trace: unchanged


def test_an_empty_fill_stops_the_driver_and_a_short_count_leaves_a_phase_in_the_remainder():
    (r,) = st.drive(scripted("2", ["<raman><band>2 0 5</band><band>4 6 5</band></raman>", "<raman></raman>"]), [{"sample": sample()}])
    assert r["groups"] == [[205, 465]] and r["remainder"] == [282, 300, 1086]
    (r,) = st.drive(scripted("1", ["<raman><band>2 0 5</band><band>4 6 5</band></raman>"]), [{"sample": sample()}])
    assert r["count"] == 1 and len(r["groups"]) == 1 and r["remainder"] == [282, 300, 1086]


def test_a_libs_only_sample_is_one_lookup():
    s = x2.Sample([], 1, False, [("Calcite", "C Ca O")], ([(193.09, 100.0)], 10000), "libs_only")
    (r,) = st.drive(scripted("1", []), [{"sample": s}])
    assert r["count"] is None and r["groups"] == [] and r["names"] == ["LIBS"]


def test_ordered_puts_the_strongest_phase_first_and_drops_absent_ones():
    s = x2.Sample([(465, 1.0, frozenset({1})), (282, 0.2, frozenset({0}))], 1, True, [("Calcite", ""), ("Quartz", ""), ("Gone", "")], None, "mix")
    o = st.ordered(s)
    assert [p for p, _ in o.phases] == ["Quartz", "Calcite"] and o.bands[0][2] == frozenset({0}) and o.bands[1][2] == frozenset({1})


def test_parse_elements_sorts_and_dedups():
    assert st.parse_elements("O Si C Ca O</elements>") == "C Ca O Si" and st.parse_elements("") == ""


def test_the_driver_reads_the_elements_first_and_carries_them():
    seen = []

    def gen(prompts, step):
        seen.append((step, len(prompts)))
        if step == "read":
            return ["C Ca O Si"] * len(prompts)
        if step == "count":
            assert all("<elements>C Ca O Si</elements>" in p and "<libs" not in p for p in prompts)
            return ["1"] * len(prompts)
        if step == "fill":
            return ["<raman><band>2 0 5</band><band>4 6 5</band></raman>"] * len(prompts)
        assert all("<elements>C Ca O Si</elements>" in p for p in prompts)
        return ["Quartz"] * len(prompts)

    s = sample(); s.libs = ([(193.09, 100.0)], 10000)
    (r,) = st.drive(gen, [{"sample": s}])
    assert r["elements"] == "C Ca O Si" and r["names"] == ["Quartz"] and seen[0] == ("read", 1)
    lo = x2.Sample([], 1, False, [("Calcite", "C Ca O")], ([(193.09, 100.0)], 10000), "libs_only")
    (r,) = st.drive(gen, [{"sample": lo}])
    assert r["elements"] == "C Ca O Si" and r["names"] == ["Quartz"] and r["count"] is None


def test_floored_keeps_only_answerable_items():
    import corpus_xml as cx

    def mk(bands, phases, **kw):
        return {"cond": kw.pop("cond", "mixture"), "sub": "raman", "gold": [p for p, _ in phases], "share": kw.pop("share", 0.75),
                "sample": x2.Sample(bands, 1, True, phases, None, "mix", {}), **kw}  # fmt: skip
    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0}))]
    cal4 = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.08, frozenset({1}))]
    both = mk(q + cal4, [("Quartz", ""), ("Calcite", "")])
    minor_gone = mk(q + cal4[:2], [("Quartz", ""), ("Calcite", "")])
    faint = mk(q + [(1086, 0.02, frozenset({1}))] + cal4[1:], [("Quartz", ""), ("Calcite", "")])  # a band under 3 % is not seen
    single_ok = mk(q, [("Quartz", "")], cond="single", share=1.0)
    single_short = mk(q[:3], [("Quartz", "")], cond="single", share=1.0)
    paper = {"cond": "realmix", "sub": "pack", "gold": ["Anatase", "Quartz"], "no_owners": True,
             "sample": x2.Sample([(b, 1.0, frozenset()) for b in (143, 395, 513, 636, 126, 203, 462)], 1, False, [("Anatase", ""), ("Quartz", "")], None, "realmix"),
             "paper_bands": [(143, "Anatase"), (395, "Anatase"), (513, "Anatase"), (636, "Anatase"), (126, "Quartz"), (203, "Quartz"), (462, "Quartz")]}  # fmt: skip
    out = st.floored([both, minor_gone, faint, single_ok, single_short, paper])
    kept = [(o["cond"], o["gold"]) for o in out]
    assert kept == [("mixture", ["Quartz", "Calcite"]), ("single", ["Quartz"]), ("realmix", ["Anatase"])]
    assert all(o["floor"] for o in out) and out[-1]["no_owners"] is False
    assert sorted(b for b, _, o in out[-1]["sample"].bands if not o) == [126, 203, 462]  # Quartz's three bands stay, unowned


def test_the_count_given_skips_the_count_call_and_fills_to_the_gold_n():
    """The ladder (2026-11-01): with "count" given the driver never asks for the count, takes the gold's number of
    phases (clamped to COUNT_MAX as a written count is) and fills that many times; the trace marks the given step."""
    calls, inner = [], scripted("1", ["<raman><band>2 0 5</band><band>4 6 5</band></raman>", "<raman><band>2 8 2</band><band>1 0 8 6</band></raman>"])

    def gen(prompts, step):
        calls.append(step)
        return inner(prompts, step)

    trace = []
    (r,) = st.drive(gen, [{"sample": sample()}], trace=trace, given=frozenset({"count"}))
    assert "count" not in calls and r["count"] == 2 and r["groups"] == [[205, 465], [282, 1086]] and r["names"] == ["N205", "N282"]
    assert trace[0] == {"i": 0, "step": "count", "prompt": None, "output": None, "parsed": 2, "given": True}
    assert "given" not in trace[1]  # the fills are the model's
    s = sample()
    s.phases = s.phases + [("Dolomite", ""), ("Albite", "")]  # four phases: the given count clamps like the written one
    (r,) = st.drive(scripted("1", ["<raman></raman>"]), [{"sample": s}], given=frozenset({"count"}))
    assert r["count"] == 3


def test_the_fills_given_take_the_corpus_targets_and_only_the_lookups_are_the_models():
    trace = []
    (r,) = st.drive(scripted("1", ["<raman></raman>", "<raman></raman>"]), [{"sample": sample()}], trace=trace, given=frozenset({"count", "fill"}))
    assert r["count"] == 2 and r["groups"] == [[205, 465], [282, 1086]] and r["remainder"] == [300] and r["names"] == ["N205", "N282"]
    fills = [t for t in trace if t["step"] == "fill"]
    assert [(t["k"], t["left"], t["parsed"], t["given"], t["prompt"]) for t in fills] == [(0, 2, [205, 465], True, None), (1, 1, [282, 1086], True, None)]
    assert fills[1]["remaining"] == [282, 300, 1086]  # the gold remaining after the first target is claimed
    assert [t["step"] for t in trace if "given" not in t] == ["lookup", "lookup"]


def test_a_sample_without_owners_keeps_the_models_fills_when_the_fills_are_given():
    s = sample()
    s.bands = [(b, r, frozenset()) for b, r, _ in s.bands]
    gen = scripted("1", ["<raman><band>2 0 5</band></raman>", "<raman><band>2 8 2</band></raman>"])
    (r,) = st.drive(gen, [{"sample": s, "no_owners": True}], given=frozenset({"count", "fill"}))
    assert r["count"] == 2 and r["groups"] == [[205], [282]] and r["remainder"] == [300, 465, 1086]
