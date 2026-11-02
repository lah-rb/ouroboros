"""probe_slots (§28c): the xml6 driver's prompts are corpus_xml6's rows, the labels fall into groups, the given rungs
replace the count and the slots, and the label scores match ids canonically and after permutation."""

from __future__ import annotations

import re

import corpus_xml2 as x2
import corpus_xml6 as x6
import probe_slots as pq


def sample() -> x2.Sample:
    bands = [(205, 0.3, frozenset({0})), (282, 0.4, frozenset({1})), (300, 0.1, frozenset()), (465, 1.0, frozenset({0})), (1086, 0.8, frozenset({1}))]
    return x2.Sample(bands, 1, True, [("Quartz", ""), ("Calcite", "")], None, "mix2")


def scripted(count: str, names: list[str], labels: dict[int, str]):
    def gen(prompts, step):
        out = []
        for p in prompts:
            if step == "count":
                out.append(count)
            elif step == "slot":
                out.append(names[len(re.findall(r"<phase id=", p)) - 1])
            elif step == "label":
                band = int(re.search(r'<band phase="<\|fim_suffix\|>" rel="\d+">([\d ]+)</band>', p).group(1).replace(" ", ""))
                out.append(labels[band])
            else:
                out.append("")
        return out

    return gen


def test_the_prompts_are_the_training_rows():
    s = sample()
    P = {(k, i): (pre, suf) for k, i, (pre, suf), _ in x6.pieces(s)}
    assert pq.count_prompt(s, "") == pq.x4.prompt(P[("x6:count", None)])
    assert pq.slot_prompt(s, "", 2, []) == pq.x4.prompt(P[("x6:slot", 0)])
    assert pq.slot_prompt(s, "", 2, ["Quartz"]) == pq.x4.prompt(P[("x6:slot", 1)])
    assert pq.label_prompt(s, "", 2, ["Quartz", "Calcite"], 300) == pq.x4.prompt(P[("x6:label", 2)])  # 300 is the third band in position order
    assert pq.parse_label("2</band>", 2) == 2 and pq.parse_label("7", 2) == 2 and pq.parse_label("", 2) is None
    assert pq.gold_names(s) == ["Quartz", "Calcite"] and pq.gold_labels(s) == {205: 1, 282: 2, 300: 0, 465: 1, 1086: 2}


def test_the_driver_counts_names_and_labels_and_the_groups_fall_out():
    gen = scripted("2", ["Quartz", "Calcite"], {205: "1", 282: "2", 300: "0", 465: "1", 1086: "2"})
    trace = []
    (r,) = pq.drive(gen, [{"sample": sample()}], trace=trace)
    assert r["count"] == 2 and r["names"] == ["Quartz", "Calcite"] and r["groups"] == [[205, 465], [282, 1086]] and r["remainder"] == [300]
    assert [t["step"] for t in trace] == ["count", "slot", "slot"] + ["label"] * 5
    assert pq.label_scores(r["labels"], pq.gold_labels(sample()), 2) == {"label_exact": 1.0, "label_matched": 1.0, "partition_right": True, "unparsed": 0}


def test_given_rungs_replace_the_count_and_the_slots_and_scores_match_permuted_ids():
    gen = scripted("1", ["Wrong", "Wrong"], {205: "2", 282: "1", 300: "0", 465: "2", 1086: "1"})  # the ids swapped
    (r,) = pq.drive(gen, [{"sample": sample()}], given=frozenset({"count", "slots"}))
    assert r["count"] == 2 and r["names"] == ["Quartz", "Calcite"]
    sc = pq.label_scores(r["labels"], pq.gold_labels(sample()), 2)
    assert sc["label_exact"] == 0.2 and sc["label_matched"] == 1.0 and not sc["partition_right"]
    (r,) = pq.drive(gen, [{"sample": sample()}])  # the model's own count of 1: the labels clamp to 1 and every owned band joins the one group
    assert r["count"] == 1 and r["names"] == ["Wrong"] and r["groups"] == [[205, 282, 465, 1086]] and r["remainder"] == [300]
