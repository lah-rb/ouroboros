#!/usr/bin/env python3
"""The xml2 probe: give the model a sample's observed blocks and let it write the phases (PROCEDURE §26; rock venv).

Every prompt is the chain row's: <sample> + the observed Raman (position-sorted) [+ LIBS] and an open phase
list (PSM). The model writes each phase -- its group, then its name -- and decides when the sample ends. Scored on
the names it writes, in order. Conditions:

  single     the T group (probe_resolution's seeded 60): the exact canonical strongest 6, with and without rel;
             and 4 FRESH re-measurement draws each (probe-only seed namespace), with rel
  mixture    probe_mixtures' pairs (28 assemblages + 150 random), equal brightness, shares of A 1 / 0.9 / 0.75 /
             0.5 / 0.25 / 0.1 / 0: the mixture's strongest 8, with rel; at 0.5 also with the union's LIBS lines
  real       the R group (probe_resolution's 100 trained species with a held-out real RRUFF / ROD
             re-measurement): its own strongest 4 / 6 / 8, with rel; and the strongest 8 without rel
  realmix    the held-out real multi-phase pack samples (corpus_xml2's real_multiphase.json): the paper's verified
             bands, no rel, no LIBS; scored against the phases the paper reports
  lookup     (--name-first, xml3) the T group's exact strongest 6 with rel as a lookup document: the name as the blank
             with the group in the suffix (corpus_xml2's x2:lookup); scored on the name
  recall     (--name-first) the same species named, its group as the blank (x2:recall): right when the four strongest
             canonical bands are written (within 2 cm-1) and at least 3 in 4 of the written bands are canonical bands
  openset    the open-set holdout (operator, 2026-10-25; real_unseen.json): natural, ambient pack samples naming a
             phase outside the records. One Sonnet pass classed every such name (unseen_classes/classes.json):
             alias (another name of a record species: Haematite, Vermilion), group (Olivine -> its record members),
             unlisted (a species the model never saw: Kaolinite), non_mineral (carbon, dyes). A phase is found when
             the model names its record species / an alias target / any group member; samples whose phases are all
             unlisted or non-mineral report what the model writes instead (a fallback name shows as one name's share)

  ./.venv/bin/python probe_xml2.py --model ~/models/rock-olmo/p26-c7-xml2-r38-s2a/final --label p26 --device cuda:0 \\
      --realmix ~/corpora/rock-olmo-training/v7/stage2sb/real_multiphase.json --out bench/xml2/p26.jsonl
  ./.venv/bin/python probe_xml2.py --report bench/xml2/p26.jsonl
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
import synth_variance as sv  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

SEED = 20260922  # probe_resolution's groups
N_REAL = 100
DRAWS = 4
SHARES = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0)
MAX_NEW = 256
REAL_POOL = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json")
UNSEEN = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2sb/real_unseen.json")
CLASSES = os.path.expanduser("~/corpora/rock-olmo-training/v7/pack_check/unseen_classes/classes.json")
_PHASE = re.compile(r"<phase>(.*?)</phase>", re.S)
_SPECIES = re.compile(r"<species>(.*?)</species>", re.S)
_BAND = re.compile(r"<band[^>]*>([\d ]+)</band>")


def prompt_for(s: x2.Sample) -> str:
    return fim_wrap(x2.head(s), "", "\n</sample>", "psm")


def parse_phases(gen: str) -> list[dict]:
    """[{species, bands}] in the order written; stops at the end of the sample."""
    text = gen.split("</sample>", 1)[0]
    out = []
    for m in _PHASE.finditer(text):
        sp = _SPECIES.search(m.group(1))
        out.append({"species": sp.group(1).strip() if sp else "",
                    "bands": [int(b.replace(" ", "")) for b in _BAND.findall(m.group(1))]})  # fmt: skip
    return out


def groups(records: str) -> tuple[list[str], list[str]]:
    import probe_chains as pc
    import probe_pairs as pp

    g = pp.sample_species({"T": 60, "V": 19, "U": 0}, SEED)
    real = json.load(open(os.path.expanduser("~/corpora/rock-olmo-training/v6/stage2r/docs/real_remeasurements.json")))
    trained = {r["species"] for r in json.load(open(pc.RECORDS))["trained"]}
    cands = sorted(s for s in real if s in trained and s not in set(g["V"]))
    random.Random(SEED).shuffle(cands)
    return g["T"], cands[:N_REAL]


def _sample(bands_rel: list[tuple[float, float]], owners: list, phases, *, rel: bool, libs=None, kind: str) -> x2.Sample:
    top = max(r for _, r in bands_rel)
    return x2.Sample([(int(round(p)), r / top, o) for (p, r), o in zip(bands_rel, owners)], 1, rel, phases, libs, kind)


def build(records: str, realmix: str, real_pool: str = REAL_POOL) -> list[dict]:
    trained, _, val = pl.load(records)
    by = {r.species: r for r in trained}
    canon, real, pool = cv.load_spectra()
    rp = json.load(open(real_pool))["pool"] if os.path.exists(real_pool) else {}
    real_train = {sp for sp in canon if x2.real_spectra(rp, sp, canon[sp], 8)}  # species xml2 trained on real spectra of
    T, R = groups(records)
    jobs = []
    for sp in T:
        rec, pk = by[sp], canon[sp]
        top6 = sv.strongest(pk, 6)
        if x2.NAME_FIRST:  # xml3's own lookup and recall rows
            s = _sample(top6, [frozenset({0})] * len(top6), [(sp, cx.record_elements(rec))], rel=True, kind="single")
            jobs.append({"cond": "lookup", "sub": "exact·k6·rel", "gold": [sp],
                         "prompt": fim_wrap("<sample>\n<phase><species>", "", "</species>" + x2.group(s, 0) + "</phase>\n</sample>", "psm")})
            jobs.append({"cond": "recall", "sub": "name -> bands", "gold": [sp], "canon": [round(p) for p, _ in sorted(pk, key=lambda x: -x[1])],
                         "prompt": fim_wrap(f"<sample>\n<phase><species>{cx._esc(sp)}</species>", "", "</phase>\n</sample>", "psm")})  # fmt: skip
        for rel in (True, False):
            s = _sample(top6, [frozenset({0})] * len(top6), [(sp, cx.record_elements(rec))], rel=rel, kind="single")
            jobs.append({"cond": "single", "sub": f"exact·k6·{'rel' if rel else 'norel'}", "gold": [sp], "prompt": prompt_for(s)})
        for d in range(DRAWS):
            s = x2.single_sample(rec, pk, pool, "probe", d, exact=False, libs=False)
            s.show_rel = True
            jobs.append({"cond": "single", "sub": "varied·rel", "gold": [sp], "prompt": prompt_for(s)})
    mpool, mpeaks, _ = pm.load_pool(records)
    for a, b, grp in pm.pairs_for(mpool, 150):
        for share in SHARES:
            spec = pm.mix_spectrum(mpeaks[a], mpeaks[b], share)[:8]
            owners = [frozenset({0} if src == {"A"} else {1} if src == {"B"} else {0, 1}) for _, _, src in spec]
            phases = [(a, cx.record_elements(by[a])), (b, cx.record_elements(by[b]))]
            s = _sample([(p, r) for p, r, _ in spec], owners, phases, rel=True, kind="mix")
            n_b = sum(1 in o for o in owners)
            base = {"cond": "mixture", "group": grp, "a": a, "b": b, "share": share, "minor_bands": n_b if share >= 0.5 else sum(0 in o for o in owners)}
            jobs.append({**base, "sub": "raman", "gold": [a, b] if share >= 0.5 else [b, a], "prompt": prompt_for(s)})
            if share == 0.5:
                import corpus_xml_resolution as cr

                lines = cr._peaks_at(by[a].formula + by[b].formula, cx.LIBS_T)
                s.libs = (list(lines), cx.LIBS_T)
                jobs.append({**base, "sub": "raman+libs", "gold": [a, b], "prompt": prompt_for(s)})
    for sp in R:
        pk = [tuple(x) for x in real[sp]["peaks"]]
        for k, rel in ((4, True), (6, True), (8, True), (8, False)):
            top = sv.strongest(pk, k)
            s = _sample(top, [frozenset({0})] * len(top), [(sp, "")], rel=rel, kind="real")
            jobs.append({"cond": "real", "sub": f"k{k}·{'rel' if rel else 'norel'}", "gold": [sp], "real_train": sp in real_train,
                         "prompt": prompt_for(s)})  # fmt: skip
    if os.path.exists(UNSEEN) and os.path.exists(CLASSES):
        classes = json.load(open(CLASSES))
        for item in json.load(open(UNSEEN)):
            targets, kinds = {}, {}
            for n in item["phases"]:
                if n in item["record_phases"]:
                    kinds[n], targets[n] = "record", [item["record_phases"][n]]
                else:
                    c = classes.get(n) or {"kind": "unclassified", "maps_to": []}
                    kinds[n], targets[n] = c["kind"], list(c.get("maps_to") or [])
            bands = sorted({b for b, _ in item["bands"]})
            rel = {int(k): v for k, v in (item.get("rel") or {}).items()}
            s = x2.Sample([(b, rel.get(b, 1.0), frozenset()) for b in bands], 1, bool(rel), [(p, "") for p in item["phases"]], None, "openset")
            jobs.append({"cond": "openset", "sub": "all-open" if not any(targets.values()) else "partly-known", "gold": [],
                         "phases": item["phases"], "kinds": kinds, "targets": targets, "paper_key": item["paper_key"],
                         "sample": item["sample"], "prompt": prompt_for(s)})  # fmt: skip
    if realmix and os.path.exists(realmix):
        for item in json.load(open(realmix)):
            bands = sorted({b for b, _ in item["bands"]})
            rel = {int(k): v for k, v in (item.get("rel") or {}).items()}
            s = x2.Sample([(b, rel.get(b, 1.0), frozenset()) for b in bands], 1, bool(rel), [(p, "") for p in item["phases"]], None, "realmix")
            jobs.append({"cond": "realmix", "sub": "pack", "gold": list(dict.fromkeys(item["phases"])), "paper_key": item["paper_key"],
                         "sample": item["sample"], "prompt": prompt_for(s)})  # fmt: skip
    return jobs


def score_names(pred: list[str], gold: list[str]) -> dict:
    import probe_chains as pc

    hit = lambda p, g: pc.score("name", p, {"name": g}) == "HIT"  # noqa: E731
    found = [any(hit(p, g) for p in pred) for g in gold]
    extra = [p for p in pred if not any(hit(p, g) for g in gold)]
    return {"found": found, "first_ok": bool(pred) and hit(pred[0], gold[0]), "n_pred": len(pred), "n_extra": len(extra),
            "exact_set": all(found) and not extra}  # fmt: skip


def run(args) -> int:
    import probe_chains as pc

    jobs = build(args.records, args.realmix)
    if args.conds:
        jobs = [j for j in jobs if j["cond"] in args.conds.split(",")]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(jobs)} prompts: {dict(collections.Counter(j['cond'] for j in jobs))}", flush=True)
    t0 = time.time()
    gens = pc.generate(args.model, [j["prompt"] for j in jobs], args.device, MAX_NEW)
    rows = []
    for j, g in zip(jobs, gens):
        phases = parse_phases(g)
        pred = [p["species"] for p in phases]
        row = {k: v for k, v in j.items() if k != "prompt"}
        if j["cond"] == "lookup":
            pred = [re.split(r"[<\n]", g, maxsplit=1)[0].strip()]
        row.update(model=args.label, pred=pred, groups=[p["bands"] for p in phases], raw=g[:600])
        if j["cond"] == "recall":
            written = [int(b.replace(" ", "")) for b in _BAND.findall(g.split("</phase>", 1)[0])]
            near = lambda b, c: any(abs(b - x) <= 2 for x in c)  # noqa: E731
            top4 = j["canon"][:4]
            ok = bool(written) and all(near(t, written) for t in top4) and _m(near(b, j["canon"]) for b in written) >= 0.75
            row.update(written=written, found=[ok], first_ok=ok, n_pred=1, n_extra=0, exact_set=ok)
        elif j["cond"] == "openset":
            hit = lambda p, t: pc.score("name", p, {"name": t}) == "HIT"  # noqa: E731
            row["phase_found"] = {n: any(hit(p, t) for p in pred for t in ts) for n, ts in j["targets"].items() if ts}
            row["n_pred"] = len(pred)
        else:
            row.update(**score_names(pred, j["gold"]))
        rows.append(row)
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
    L = ["### xml2 probe: the model writes the phases", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", "", "| condition | n | first phase right | every gold phase named | exact set | phases written (mean) | extra phases (mean) |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
        keys = []
        for r in R:
            k = (r["cond"], r["sub"]) if r["cond"] != "mixture" else (r["cond"], f"{r['sub']} · minor share {min(r['share'], 1 - r['share']):.2f}")
            keys.append(k)
        by = collections.defaultdict(list)
        for k, r in zip(keys, R):
            by[k].append(r)
        for k in sorted((k for k in by if k[0] != "openset"), key=lambda k: (["single", "lookup", "recall", "mixture", "real", "realmix"].index(k[0]), k[1])):
            rs = by[k]
            L.append(f"| {k[0]} · {k[1]} | {len(rs)} | {_m(r['first_ok'] for r in rs):.3f} | {_m(all(r['found']) for r in rs):.3f} | "
                     f"{_m(r['exact_set'] for r in rs):.3f} | {_m(r['n_pred'] for r in rs):.2f} | {_m(r['n_extra'] for r in rs):.2f} |")  # fmt: skip
        mix = [r for r in R if r["cond"] == "mixture" and r["sub"] == "raman" and 0 < r["share"] < 1]
        if mix:
            L += ["", "mixtures (Raman only, minor share 0.10-0.50), by how many of the eight shown bands carry the minor phase", "",
                  "| minor bands shown | n | major named | minor named | both | major first |", "|---|---|---|---|---|---|"]
            bys = collections.defaultdict(list)
            for r in mix:
                bys[min(r["minor_bands"], 5)].append(r)
            for nb in sorted(bys):
                rs = bys[nb]
                L.append(f"| {nb}{'+' if nb == 5 else ''} | {len(rs)} | {_m(r['found'][0] for r in rs):.3f} | {_m(r['found'][1] for r in rs):.3f} | "
                         f"{_m(all(r['found']) for r in rs):.3f} | {_m(r['first_ok'] for r in rs):.3f} |")  # fmt: skip
        op = [r for r in R if r["cond"] == "openset"]
        if op:
            L += ["", "open set (real samples naming a phase outside the records; Sonnet-classed names)", "",
                  "| phase kind | phases | named (its species / an alias target / a group member) |", "|---|---|---|"]
            for kind in ("record", "alias", "group"):
                f = [ok for r in op for n, ok in r["phase_found"].items() if r["kinds"][n] == kind]
                L.append(f"| {kind} | {len(f)} | {_m(f):.3f} |")
            for kind in ("unlisted", "non_mineral"):
                L.append(f"| {kind} | {sum(k == kind for r in op for k in r['kinds'].values())} | (no target) |")
            allo = [r for r in op if r["sub"] == "all-open"]
            if allo:
                top = collections.Counter(p for r in allo for p in r["pred"]).most_common(5)
                L += ["", f"samples whose phases are all unlisted / non-mineral: {len(allo)}; phases written per sample "
                          f"{_m(r['n_pred'] for r in allo):.2f}; most written: " + ", ".join(f"{p} {c / len(allo):.0%}" for p, c in top)]
        real = [r for r in R if r["cond"] == "real" and "real_train" in r]
        if real:
            L += ["", "real re-measurements, by whether training showed real spectra of the species (other samples or lasers)", "",
                  "| condition | real spectra in training: n / first right | none: n / first right |", "|---|---|---|"]
            for sub in sorted({r["sub"] for r in real}):
                a = [r for r in real if r["sub"] == sub and r["real_train"]]
                b = [r for r in real if r["sub"] == sub and not r["real_train"]]
                L.append(f"| real · {sub} | {len(a)} / {_m(r['first_ok'] for r in a):.3f} | {len(b)} / {_m(r['first_ok'] for r in b):.3f} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    global UNSEEN, MAX_NEW  # the --unseen default reads UNSEEN, so the declaration comes first
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--realmix", default="")
    ap.add_argument("--unseen", default=UNSEEN, help="the open-set holdout (real_unseen.json) of the corpus the model trained on")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conds", default="", help="only these conditions, comma-separated (single,mixture,real,realmix,openset)")
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--name-first", action="store_true", help="xml3 (§26c): name-first phases with <rest> lines; adds the lookup and recall conditions")
    a = ap.parse_args()
    if a.name_first:
        x2.NAME_FIRST = x2.GROUP_REL = True
        MAX_NEW = 384  # the reading and a <rest> line after every phase
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label and a.out):
        ap.error("--model, --label and --out (or --report)")
    UNSEEN = os.path.expanduser(a.unseen)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
