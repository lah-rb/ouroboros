#!/usr/bin/env python3
"""Precompute the step demo (operator, 2026-10-30: "build a similar demo that shows the sorting ability and steps").

The xml4 driver (probe_steps.drive) runs on a curated set of the step readout's own samples (probe_steps.build:
the same singles, impurity readings, mixtures, LIBS cases and real spectra the readout scores), with its trace on,
so every call is kept: the prompt exactly as the model saw it, its raw output, what the driver parsed, and for a
fill the bands it was shown. Greedy, bf16, the readout's token caps. Each model runs in its own format: p27b with
§27's read step (probe_steps.ELEMENTS), p26f with the raw LIBS block (`raw-libs`).

Writes steps.jsonl: a meta line (the models, and their rates on the readout's full sets from
bench/xml4/steps_<label>_{a,b}.jsonl, so the page's headline numbers are the readout's, not the curated sample's),
then one line per sample with its gold (phases, the owner of every band, impurities, LIBS) and per model the trace,
the result and its score.

  cd dev/rock_olmo
  ./.venv/bin/python steps_demo/precompute.py \\
      --model "p27b=p27b (final chain)=~/models/rock-olmo/p27b-c7-xml4-r44-s2a/final" \\
      --model "p26f=p26f=~/models/rock-olmo/p26f-c7-xml4-r42-s2a/final=raw-libs"
  python3 steps_demo/build_page.py
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import corpus_xml4 as x4  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml2 as px  # noqa: E402

SETS = ("single", "impsingle", "mixture", "sortmix", "real", "realmix", "modality")
#: the page's groups, in order: (key, title, the readout conditions it draws from)
GROUPS = [
    ("single", "One mineral", [("single", "exact·k6·rel", None), ("single", "varied·rel", None)]),
    ("impurities", "With impurities", [("impsingle", "varied, impurities", None), ("sortmix", "one impurity", "0.25")]),
    ("mix90", "Mixture 90 / 10", [("mixture", "raman", "0.10")]),
    ("mix75", "Mixture 75 / 25", [("mixture", "raman", "0.25")]),
    ("mix50", "Mixture 50 / 50", [("mixture", "raman", "0.50")]),
    ("libs", "Raman + LIBS", [("modality", "both", None), ("mixture", "raman+libs", "0.50")]),
    ("libsonly", "LIBS alone", [("modality", "libs", None)]),
    ("real", "Real spectra", [("real", "k8·rel", None), ("realmix", "pack", None)]),
]


def model_spec(s: str) -> dict:
    parts = s.split("=")
    if len(parts) < 3:
        raise argparse.ArgumentTypeError("KEY=LABEL=PATH[=raw-libs]")
    return {"key": parts[0], "label": parts[1], "path": os.path.expanduser(parts[2]), "raw_libs": parts[3:] == ["raw-libs"]}


FLOOR = 4  # own bands a phase must show to be asked for (operator, 2026-10-30: "single band ID is unreliable and unrealistic")


def fair(it: dict, attributable) -> bool:
    """A sample the demo may show: every phase it was built with is in the gold and shows at least FLOOR of its own
    bands (a 90 / 10 mixture whose minor shows nothing is a single lookup in disguise); a paper sample, whose bands
    have no owners, only when every listed species matches at least FLOOR of the observed bands; LIBS alone always."""
    s = it["sample"]
    if not s.bands:
        return True
    if it.get("no_owners"):
        return all(attributable(sp, [b for b, _, _ in s.bands]) >= FLOOR for sp in it["gold"])
    n_designed = 2 if it["cond"] in ("mixture", "sortmix") and 0 < it.get("share", 1) < 1 else len(it["gold"])
    _, fills, _ = x4.steps(s)
    return len(it["gold"]) == n_designed and len(fills) == len(it["gold"]) and all(len(t) >= FLOOR for _, _, t in fills)


def attributor():
    """Observed bands within 6 cm-1 of one of a species' 12 strongest reference bands (the paper samples' owners)."""
    import corpus_xml_variation as cv

    canon = cv.load_spectra()[0]
    ref = {sp: [p for p, _ in sorted(pk, key=lambda x: -x[1])[:12]] for sp, pk in canon.items()}
    return lambda sp, bands: sum(any(abs(b - p) <= 6 for p in ref.get(sp, [])) for b in bands)


def curate(items: list[dict], per: int, seed: int) -> list[dict]:
    att = attributor()
    items = [it for it in items if fair(it, att)]
    by = collections.defaultdict(list)
    for it in items:
        by[(it["cond"], it["sub"], ps._minor(it))].append(it)
    out = []
    for gkey, _, conds in GROUPS:
        for cond in conds:
            pool = [it for (c, sb, mn), its in by.items() for it in its if (c, sb) == cond[:2] and (cond[2] is None or mn == cond[2])]
            random.Random(f"{seed}:{cond}").shuffle(pool)
            seen = set()
            for it in pool:  # one sample a gold set, so a group shows different minerals
                key = tuple(it["gold"])
                if key in seen:
                    continue
                seen.add(key)
                out.append({**it, "group": gkey, "minor": ps._minor(it)})
                if sum(1 for o in out if (o["cond"], o["sub"]) == cond[:2] and (cond[2] is None or o["minor"] == cond[2])) >= per:
                    break
    return out


def gold_of(it: dict) -> dict:
    s = it["sample"]
    libs = None
    if s.libs:
        lines, temp = s.libs
        libs = {"lines": [[round(nm, 2), round(r, 3)] for nm, r in lines], "temperature_k": temp}
    fills = rest = None
    if s.bands and not it.get("no_owners"):  # the corpus's own targets: strongest phase first, a shared band to the earlier phase
        _, steps_, rest_ = x4.steps(s)
        fills = [{"num": num, "remaining": [b for b, _ in rem], "target": sorted(b for b, _ in tgt)} for num, rem, tgt in steps_]
        rest = sorted(b for b, _ in rest_)
    return {"phases": [{"name": n, "elements": e} for n, e in s.phases], "gold": list(it["gold"]), "gold_fills": fills, "gold_rest": rest,
            "bands": [[b, round(r, 3), sorted(o)] for b, r, o in s.bands], "grid": s.grid, "show_rel": s.show_rel,
            "impurities": None if it.get("no_owners") else sorted(b for b, _, o in s.bands if not o),
            "libs": libs, "elements": x4.elements_of(s) if s.libs else None, "no_owners": bool(it.get("no_owners")),
            "element_class": None if not s.libs else ELEMENT_CLASS.get(x4.elements_of(s), [])}  # fmt: skip


def readout_rates(label: str) -> dict:
    """The model's rates on the step readout's full sets (bench/xml4/steps_<label>_{a,b}.jsonl)."""
    rows = []
    for part in ("a", "b"):
        p = os.path.join(ROOT, "bench", "xml4", f"steps_{label}_{part}.jsonl")
        if os.path.exists(p):
            rows += [json.loads(line) for line in open(p)]
    out: dict = {"e2e": {}, "count": {}, "read": None}
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("step") == "e2e":
            by[(r["cond"], r["sub"], ps._minor(r))].append(r)
    for (cond, sub, minor), rs in by.items():
        d = {"n": len(rs), "first_ok": round(sum(r["first_ok"] for r in rs) / len(rs), 3),
             "all_named": round(sum(all(r["found"]) for r in rs) / len(rs), 3),
             "exact_set": round(sum(r["exact_set"] for r in rs) / len(rs), 3)}  # fmt: skip
        if (cond, sub) == ("modality", "libs"):  # the element class right (operator, 2026-10-31: the exact bar on shared sets is retired)
            same_class = lambda r: bool(r["names"]) and SPECIES_ELEMENTS.get(r["names"][0]) == SPECIES_ELEMENTS.get(r["gold"][0], r.get("elements"))  # noqa: E731
            d["class_credit"] = round(sum(bool(r["first_ok"]) or same_class(r) for r in rs) / len(rs), 3)
        out["e2e"][f"{cond}|{sub}|{minor}"] = d
    cnt = collections.defaultdict(list)
    for r in rows:
        if r.get("step") == "count":
            cnt[r["cond"]].append(int(r["count"]) == int(r["gold_n"]))
    out["count"] = {c: round(sum(v) / len(v), 3) for c, v in cnt.items()}
    rd = [r["ok"] for r in rows if r.get("step") == "read"]
    out["read"] = round(sum(rd) / len(rd), 3) if rd else None
    return out


ELEMENT_CLASS: dict = {}  # element set -> the trained species that carry it (main() fills it)
SPECIES_ELEMENTS: dict = {}  # trained species -> its element set (main() fills it)


def run_model(spec: dict, items: list[dict], device: str) -> list[dict]:
    ps.ELEMENTS = not spec["raw_libs"]
    model = ps.Model(spec["path"], device)
    gen = lambda prompts, step: model.generate(prompts, ps.MAX_NEW[step]) if prompts else []  # noqa: E731
    trace: list = []
    t0 = time.time()
    results = ps.drive(gen, items, trace=trace)
    by = collections.defaultdict(list)
    for t in trace:
        by[t.pop("i")].append(t)
    out = []
    for i, (it, r) in enumerate(zip(items, results)):
        score = px.score_names(r["names"], it["gold"])
        imp = None if it.get("no_owners") else sorted(b for b, _, o in it["sample"].bands if not o)
        out.append({"trace": by[i], "result": r, "score": {**score, "impurities_left": None if imp is None else sorted(set(imp) & set(r["remainder"]))}})
    print(f"  {spec['key']}: {len(items)} samples, {len(trace)} calls, {time.time() - t0:.0f}s", flush=True)
    del model
    import torch

    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", type=model_spec, required=True, metavar="KEY=LABEL=PATH[=raw-libs]")
    ap.add_argument("--featured", help="the model the page opens on (default: the first)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per", type=int, default=3, help="samples per readout condition")
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.join(x4.V7, "stage2xb/real_multiphase.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "steps.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    import corpus_xml as cx

    for r in pl.load(a.records)[0]:
        ELEMENT_CLASS.setdefault(cx.record_elements(r), []).append(r.species)
        SPECIES_ELEMENTS[r.species] = cx.record_elements(r)
    items = curate([it for it in ps.build(set(SETS), a.records, a.realmix) if it["cond"] != "lookup"], a.per, a.seed)
    print(f"[{time.time() - t0:.0f}s] {len(items)} curated samples: {dict(collections.Counter(it['group'] for it in items))}", flush=True)
    runs = {spec["key"]: run_model(spec, items, a.device) for spec in a.model}
    meta = {"type": "meta", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "featured": a.featured or a.model[0]["key"],
            "runtime": "HF transformers, bf16, greedy; probe_steps.MAX_NEW caps", "seed": a.seed, "per": a.per,
            "groups": [{"key": k, "title": t, "conds": ["|".join(x for x in c if x) for c in conds]} for k, t, conds in GROUPS],
            "models": [{"key": m["key"], "label": m["label"], "path": m["path"], "read_step": not m["raw_libs"],
                        "readout": readout_rates(m["key"])} for m in a.model]}  # fmt: skip
    with open(a.out, "w") as fh:
        fh.write(json.dumps(meta) + "\n")
        for i, it in enumerate(items):
            row = {"type": "sample", "id": f"s{i:03d}", "group": it["group"], "cond": it["cond"], "sub": it["sub"], "minor": it["minor"],
                   "share": it.get("share"), "hom_pair": it.get("hom_pair"), **gold_of(it),
                   "runs": {k: runs[k][i] for k in runs}}  # fmt: skip
            fh.write(json.dumps(row) + "\n")
    print(f"[{time.time() - t0:.0f}s] wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
