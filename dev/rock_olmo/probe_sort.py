#!/usr/bin/env python3
"""The sort test: does the xml2 model key in on the important bands when it writes a phase's group? (PROCEDURE §26a; rock venv)

The group step is the sort the operator wants ("groups the bands itself in one step and infers what the pick
means in the next"). Four readouts, in p26's own rendering (position-sorted observed bands with rel; the chain
prompt of probe_xml2):

  free      the first phase the model writes on a mixture (probe_mixtures' pairs, shares 0.75 / 0.5 / 0.25,
            strongest 8) and on a single with impurity bands (the T group, varied draws that carry >= 1 band no
            phase owns): the bands its group claims against the named phase's bands -- precision / recall, whether
            it claims every observed band, and (singles) whether the impurities are left out
  forced    the second phase, teacher-forced: the major phase's gold line is written, the model writes the next
            group and name -- the minor phase's bands and name, with the decision to extend taken for it
  prefer    at the first phase of a 50 / 50 mixture, log P of three candidate groups after "<phase>": the major
            phase's bands, the minor's, and every observed band -- which the model prefers, and by how much
  name      the forced group named in the next step (the trained x2:name step): from the model's own group and from
            the gold minor group -- the sorted-rendering lookup, in context
  strong    within the named phase's own bands, recall of its two strongest (by observed intensity) against the rest
--name-first (xml3, §26c): each phase is <species> then its group, with a <rest> line after it. The forced and the
name-given ("select") prompts continue the chain prompt after its FIM middle, as the chain row trains them: forced =
the gold first phase and its rest, then "<phase>"; select k = the gold lines before phase k, then phase k's name, the
model writes its bands. Mixtures also run with one impurity band added ("impurity"). The prefer candidates follow the
major's name; the separate name step is xml2's and is skipped.
--rel-in-group renders every group line (the forced prefix's major phase, the candidate groups, the named groups) with
each claimed band's rel (corpus_xml2.GROUP_REL: the next build's rendering; a zero-shot test for p26).

  ./.venv/bin/python probe_sort.py --model ~/models/rock-olmo/p26-c7-xml2-r38-s2a/final --label p26 --device cuda:0 --out bench/xml2/sort_p26.jsonl
  ./.venv/bin/python probe_sort.py --sample Quartz Calcite 0.5        # the current and the proposed rendering of one sample
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_mixtures as pm  # noqa: E402
import probe_xml2 as px  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

SHARES = (0.75, 0.5, 0.25)
DRAWS = 6
_BAND = re.compile(r"<band[^>]*>([\d ]+)</band>")


# ── samples ──────────────────────────────────────────────────────────
def mixture(by, mpeaks, a: str, b: str, share: float) -> x2.Sample:
    spec = pm.mix_spectrum(mpeaks[a], mpeaks[b], share)[:8]
    owners = [frozenset({0} if src == {"A"} else {1} if src == {"B"} else {0, 1}) for _, _, src in spec]
    major, minor = (a, b) if share >= 0.5 else (b, a)
    if share < 0.5:  # owners index the phase list, major first
        owners = [frozenset({1 - o for o in ow}) for ow in owners]
    phases = [(major, cx.record_elements(by[major])), (minor, cx.record_elements(by[minor]))]
    return px._sample([(p, r) for p, r, _ in spec], owners, phases, rel=True, kind="mix")


#: xml3 prompts end where the training text has a token boundary: "<phase><species>" is '<' 'phase' '><' 'species' '>',
#: so a prompt cut at "<phase>" ends on a lone '>' the model never saw there (the first p26c readout wrote garbage or
#: nothing after it). Forced ends after "<species>"; select after "</species><raman><band". LEAD is what the prompt
#: already opened, prefixed to the generation before parsing.
LEAD = {"forced": "<species>", "select": "<raman><band"}


def forced_prompt(s: x2.Sample, k: int = 1, name: str | None = None) -> str:
    if x2.NAME_FIRST:  # xml3: the chain row's prompt, the gold answer before phase k after its middle
        tail = f"<phase><species>{cx._esc(name)}</species><raman><band" if name else "<phase><species>"
        return px.prompt_for(s) + x2.lines_before(s, k) + tail
    return fim_wrap(x2.head(s) + x2.phase_line(s, 0) + "\n<phase>", "", "</phase>\n</sample>", "psm")


def with_impurity(s: x2.Sample, pool, key: str) -> x2.Sample:
    """The sample with one impurity band (a pool position more than 2 cm-1 from every shown band, rel 0.2)."""
    rng = random.Random(f"sort-impurity|{key}")
    taken = {b for b, _, _ in s.bands}
    for _ in range(50):
        b = int(round(rng.choice(pool)))
        if all(abs(b - t) > 2 for t in taken):
            break
    return x2.Sample(s.bands + [(b, 0.2, frozenset())], s.grid, s.show_rel, s.phases, s.libs, s.kind)


def parse_group(gen: str) -> tuple[list[int], str]:
    """(the bands the first written group claims, the species it names). A free generation starts at <phase> (xml3:
    possibly after the element reading); a forced one starts inside it; a name-given one after </species>. Every band
    up to the first </phase> is the group (xml2 writes the name after the bands, xml3 before)."""
    first = gen.split("</phase>", 1)[0]
    if "<phase>" in first:
        first = first.split("<phase>", 1)[1]
    bands = [int(b.replace(" ", "")) for b in _BAND.findall(first)]
    m = re.search(r"<species>(.*?)</species>", first, re.S)
    return bands, (m.group(1).strip() if m else "")


def phase_bands(s: x2.Sample, i: int) -> set[int]:
    return {b for b, _, o in s.bands if i in o}


def strongest_of(s: x2.Sample, i: int, k: int = 2) -> set[int]:
    return {b for b, _, _ in sorted((x for x in s.bands if i in x[2]), key=lambda x: -x[1])[:k]}


def pr(claimed: list[int], gold: set[int]) -> tuple[float, float]:
    c = set(claimed)
    return (len(c & gold) / len(c) if c else 0.0), (len(c & gold) / len(gold) if gold else 0.0)


# ── the proposed rendering ───────────────────────────────────────────
def group_proposed(s: x2.Sample, i: int) -> str:
    """The claimed bands STRONGEST FIRST, as xml1's key (<top>, then <next>), so the name step reads the key the
    model already has; the observed block stays position-sorted. Elements as before."""
    bands = [b for b, _, _ in sorted((x for x in s.bands if i in x[2]), key=lambda x: (-x[1], x[0]))]
    g = "<raman>" + f"<top>{cx.digit_str(bands[0])}</top>" + "".join(f"<next>{cx.digit_str(b)}</next>" for b in bands[1:]) + "</raman>"
    return g + (f"<elements>{s.phases[i][1]}</elements>" if s.libs else "")


def document_proposed(s: x2.Sample) -> str:
    lines = [f"<phase>{group_proposed(s, i)}<species>{cx._esc(s.phases[i][0])}</species></phase>" for i in range(len(s.phases))]
    return x2.head(s) + "\n".join(lines) + "\n</sample>"


# ── likelihood ───────────────────────────────────────────────────────
def continuation_logprobs(model, tok, prompts: list[str], conts: list[str], device: str, batch: int = 16) -> list[float]:
    """sum log P(cont | prompt), no EOS appended (a group is followed by <species>, never by the end)."""
    import torch

    out = []
    for b in range(0, len(prompts), batch):
        P = [tok(p)["input_ids"] for p in prompts[b : b + batch]]
        C = [tok(c, add_special_tokens=False)["input_ids"] for c in conts[b : b + batch]]
        seqs = [p + c for p, c in zip(P, C)]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float(), -1)
        for i, (p, c) in enumerate(zip(P, C)):
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=logp.device)
            out.append(float(logp[i, pos, torch.tensor(c, device=logp.device)].sum()))
    return out


# ── run ──────────────────────────────────────────────────────────────
def build(records: str):
    trained, _, val = pl.load(records)
    by = {r.species: r for r in trained}
    canon, _, pool = cv.load_spectra()
    mpool, mpeaks, _ = pm.load_pool(records)
    T, _ = px.groups(records)
    jobs = []
    for a, b, grp in pm.pairs_for(mpool, 150):
        for share in SHARES:
            s0 = mixture(by, mpeaks, a, b, share)
            for imp in ((False, True) if x2.NAME_FIRST else (False,)):
                s = with_impurity(s0, pool, f"{a}|{b}|{share}") if imp else s0
                base = {"cond": "mixture", "group": grp, "a": a, "b": b, "share": share, "phases": [p for p, _ in s.phases], "impurity": imp,
                        "gold": [sorted(phase_bands(s, i)) for i in range(2)], "strong": [sorted(strongest_of(s, i)) for i in range(2)],
                        "observed": sorted(b_ for b_, _, _ in s.bands), "rels": {str(b_): round(r, 3) for b_, r, _ in s.bands},
                        "head": x2.head(s) + x2.phase_line(s, 0) + "\n<phase>"}  # fmt: skip
                jobs.append({**base, "step": "free", "prompt": px.prompt_for(s)})
                jobs.append({**base, "step": "forced", "k": 1, "prompt": forced_prompt(s)})
                if x2.NAME_FIRST:
                    for k in (0, 1):
                        jobs.append({**base, "step": "select", "k": k, "prompt": forced_prompt(s, k, s.phases[k][0])})
                if share == 0.5 and not imp:
                    pre = px.prompt_for(s)
                    allb = "<raman>" + "".join(x2._band(b_, r if x2.GROUP_REL else None) for b_, r, _ in sorted(s.bands, key=lambda x: x[0])) + "</raman>"
                    lead = f"<phase><species>{cx._esc(s.phases[0][0])}</species>" if x2.NAME_FIRST else "<phase>"
                    for cand, text in (("major", x2.group(s, 0)), ("minor", x2.group(s, 1)), ("all", allb)):
                        jobs.append({**base, "step": "prefer", "cand": cand, "prompt": pre, "cont": lead + text})
    for sp in T:
        rec = by[sp]
        for d in range(DRAWS):
            s = x2.single_sample(rec, canon[sp], pool, "sort", d, exact=False, severity=(0.3, 0.6), libs=False)
            imp = sorted(b_ for b_, _, o in s.bands if not o)
            if not imp:
                continue
            s.show_rel = True
            jobs.append({"cond": "single", "species": sp, "phases": [sp], "gold": [sorted(phase_bands(s, 0))], "impurities": imp,
                         "strong": [sorted(strongest_of(s, 0))], "observed": sorted(b_ for b_, _, _ in s.bands), "step": "free",
                         "prompt": px.prompt_for(s)})  # fmt: skip
    return jobs


def run(args) -> int:
    import probe_chains as pc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    jobs = build(args.records)
    if args.limit:
        jobs = jobs[: args.limit]
    gen_jobs = [j for j in jobs if j["step"] in ("free", "forced", "select")]
    pref = [j for j in jobs if j["step"] == "prefer"]
    print(f"{len(jobs)} jobs: {dict(collections.Counter((j['cond'], j['step']) for j in jobs))}", flush=True)
    t0 = time.time()
    gens = pc.generate(args.model, [j["prompt"] for j in gen_jobs], args.device, 160)
    rows = []
    for j, g in zip(gen_jobs, gens):
        if x2.NAME_FIRST and j["step"] in LEAD:
            g = LEAD[j["step"]] + g
        claimed, named = parse_group(g)
        row = {k: v for k, v in j.items() if k != "prompt"}
        if j["step"] == "free":
            which = j["phases"].index(named) if named in j["phases"] else 0  # score against the phase it names, else the major
        else:
            which = j.get("k", 1)  # forced: the minor phase; select: the named phase
        gold = set(j["gold"][which])
        p, r = pr(claimed, gold)
        row.update(model=args.label, claimed=claimed, named=named, named_ok=named == j["phases"][which], scored_against=which,
                   precision=round(p, 3), recall=round(r, 3), all_bands=set(claimed) == set(j["observed"]),
                   strong_recall=round(len(set(claimed) & set(j["strong"][which])) / max(1, len(j["strong"][which])), 3),
                   weak_recall=round(len(set(claimed) & (gold - set(j["strong"][which]))) / max(1, len(gold - set(j["strong"][which]))), 3),
                   raw=g[:400])  # fmt: skip
        if j["cond"] == "single":
            row["impurities_claimed"] = len(set(claimed) & set(j["impurities"]))
            row["impurities_excluded"] = not (set(claimed) & set(j["impurities"]))
        rows.append(row)
    # the name step: the forced groups (own and gold) named in the next call
    forced = [r for r in rows if r["step"] == "forced" and not x2.NAME_FIRST]  # xml3's forced row already names the phase
    name_jobs = []
    for r in forced:
        for kind, bands in (("own", r["claimed"]), ("gold", r["gold"][1])):
            grp = "<raman>" + "".join(x2._band(b, float(r["rels"].get(str(b), 1.0)) if x2.GROUP_REL else None) for b in sorted(bands)) + "</raman>"
            name_jobs.append({**{k: v for k, v in r.items() if k not in ("claimed", "named", "raw", "head")}, "step": "name", "kind": kind,
                              "own_precision": r["precision"], "prompt": fim_wrap(r["head"] + grp + "<species>", "", "</species></phase>\n</sample>", "psm")})  # fmt: skip
    if name_jobs:
        for j, g in zip(name_jobs, pc.generate(args.model, [j["prompt"] for j in name_jobs], args.device, 24)):
            ans = pc.extract(g, "xml", "name")
            rows.append({**{k: v for k, v in j.items() if k != "prompt"}, "model": args.label, "answer": ans,
                         "minor_ok": pc.score("name", ans, {"name": j["phases"][1]}) == "HIT",
                         "major_again": pc.score("name", ans, {"name": j["phases"][0]}) == "HIT"})  # fmt: skip
    for r in rows:
        r.pop("head", None)
        r["rel_in_group"] = x2.GROUP_REL
    if pref:
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
        lps = continuation_logprobs(model, tok, [j["prompt"] for j in pref], [j["cont"] for j in pref], args.device)
        by = collections.defaultdict(dict)
        for j, lp in zip(pref, lps):
            by[(j["a"], j["b"])][j["cand"]] = lp
        for (a, b), d in by.items():
            if len(d) < 3:  # a --limit cut the candidate triple
                continue
            j = next(x for x in pref if x["a"] == a and x["b"] == b)
            best = max(d, key=d.get)
            rows.append({**{k: v for k, v in j.items() if k not in ("prompt", "cont", "cand")}, "model": args.label, "logp": {k: round(v, 2) for k, v in d.items()},
                         "prefers": best, "margin_major_vs_all": round(d["major"] - d["all"], 2), "margin_major_vs_minor": round(d["major"] - d["minor"], 2)})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}")
    print(report([args.out]))
    return 0


def _m(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    L = ["### sort test: which bands does the group claim?", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", "", "| condition | n | named the phase | claims every band | precision | recall | strongest-2 recall | other-band recall |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for cond, step, key, imp in (("single", "free", None, False), ("mixture", "free", 0.25, False), ("mixture", "free", 0.5, False),
                                     ("mixture", "forced", 0.25, False), ("mixture", "forced", 0.5, False),
                                     ("mixture", "free", 0.25, True), ("mixture", "free", 0.5, True),
                                     ("mixture", "forced", 0.25, True), ("mixture", "forced", 0.5, True)):
            rs = [r for r in R if r["cond"] == cond and r["step"] == step and bool(r.get("impurity")) == imp
                  and (key is None or round(min(r["share"], 1 - r["share"]), 2) == key)]
            if not rs:
                continue
            label = "single with impurities" if cond == "single" else f"mixture {step} · minor share {key:.2f}" + (" · one impurity" if imp else "")
            L.append(f"| {label} | {len(rs)} | {_m(r['named_ok'] for r in rs):.3f} | {_m(r['all_bands'] for r in rs):.3f} | "
                     f"{_m(r['precision'] for r in rs):.3f} | {_m(r['recall'] for r in rs):.3f} | {_m(r['strong_recall'] for r in rs):.3f} | {_m(r['weak_recall'] for r in rs):.3f} |")  # fmt: skip
        fo = [r for r in R if r["cond"] == "mixture" and (r["step"] == "forced" or (r["step"] == "select" and r.get("k") == 1))]
        if fo:
            def case(r):
                maj, mn = set(r["gold"][0]), set(r["gold"][1])
                return "a band shared with the first" if mn & maj else ("one band" if len(mn - maj) == 1 else "its own bands, >= 2")
            L += ["", "| second group, exact | n | forced (first phase given) | name given (select) | forced: the minor named |", "|---|---|---|---|---|"]
            for c in ("its own bands, >= 2", "a band shared with the first", "one band"):
                f = [r for r in fo if r["step"] == "forced" and case(r) == c]
                g = [r for r in fo if r["step"] == "select" and case(r) == c]
                ex = lambda rs: f"{_m(set(r['claimed']) == set(r['gold'][1]) for r in rs):.3f}" if rs else "—"  # noqa: E731
                L.append(f"| {c} | {len(f)} | {ex(f)} | {ex(g)} | {_m(r['named_ok'] for r in f):.3f} |")
        s0 = [r for r in R if r["cond"] == "mixture" and r["step"] == "select" and r.get("k") == 0]
        if s0:
            L += ["", f"first phase, its name given (select): exact {_m(set(r['claimed']) == set(r['gold'][0]) for r in s0):.3f}, "
                      f"claims every band {_m(r['all_bands'] for r in s0):.3f}, precision {_m(r['precision'] for r in s0):.3f}, "
                      f"recall {_m(r['recall'] for r in s0):.3f} (n={len(s0)})"]
        sg = [r for r in R if r["cond"] == "single"]
        if sg:
            L += ["", f"singles: impurities left out of the group {_m(r['impurities_excluded'] for r in sg):.3f} "
                      f"(impurity bands per sample {_m(len(r['impurities']) for r in sg):.2f}; claimed {_m(r['impurities_claimed'] for r in sg):.2f})"]
        nm = [r for r in R if r["step"] == "name"]
        if nm:
            L += ["", "| naming the forced second phase | minor share 0.25 | minor share 0.50 | own groups at precision >= 0.9 / below |", "|---|---|---|---|"]
            for kind in ("own", "gold"):
                rs = [r for r in nm if r["kind"] == kind]
                by = {k: [r for r in rs if round(min(r["share"], 1 - r["share"]), 2) == k] for k in (0.25, 0.5)}
                hi = [r for r in rs if r["own_precision"] >= 0.9]; lo = [r for r in rs if r["own_precision"] < 0.9]
                L.append(f"| from the {kind} group | {_m(r['minor_ok'] for r in by[0.25]):.3f} (n={len(by[0.25])}) | {_m(r['minor_ok'] for r in by[0.5]):.3f} (n={len(by[0.5])}) | "
                         + (f"{_m(r['minor_ok'] for r in hi):.3f} / {_m(r['minor_ok'] for r in lo):.3f}" if kind == "own" else "—") + " |")  # fmt: skip
            L.append(f"(the major named again: {_m(r['major_again'] for r in nm):.3f}; rel in the group lines: {nm[0].get('rel_in_group')})")
        pf = [r for r in R if r["step"] == "prefer"]
        if pf:
            c = collections.Counter(r["prefers"] for r in pf)
            L += ["", f"preference at the first phase of a 50 / 50 mixture ({len(pf)} pairs): prefers the major's group {c['major'] / len(pf):.3f}, "
                      f"the minor's {c['minor'] / len(pf):.3f}, every band {c['all'] / len(pf):.3f}; "
                      f"median log-odds major vs all {statistics.median(r['margin_major_vs_all'] for r in pf):+.1f}, major vs minor {statistics.median(r['margin_major_vs_minor'] for r in pf):+.1f}"]
        L.append("")
    return "\n".join(L)


def show_sample(a: str, b: str, share: float, records: str) -> str:
    trained, _, _ = pl.load(records)
    by = {r.species: r for r in trained}
    _, mpeaks, _ = pm.load_pool(records)
    s = mixture(by, mpeaks, a, b, share)
    return "CURRENT (xml2 as trained)\n" + x2.document(s) + "\n\nPROPOSED (the group strongest first: xml1's key)\n" + document_proposed(s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--sample", nargs=3, metavar=("A", "B", "SHARE"), help="print one sample in the current and the proposed rendering")
    ap.add_argument("--rel-in-group", action="store_true", help="group lines carry each band's rel (corpus_xml2.GROUP_REL)")
    ap.add_argument("--name-first", action="store_true", help="xml3 (§26c): name-first phases with <rest> lines")
    a = ap.parse_args()
    x2.GROUP_REL = a.rel_in_group
    x2.NAME_FIRST = a.name_first
    if a.sample:
        print(show_sample(a.sample[0], a.sample[1], float(a.sample[2]), a.records))
        return 0
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label and a.out):
        ap.error("--model, --label and --out (or --report / --sample)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
