#!/usr/bin/env python3
"""r61 past two minerals: the chain at 3, 5 and 7 minerals and its stops (PROCEDURE §31f; the operator, 2026-11-17:
"Currently, we should measure how well r61 extends to 3, 5, and 7 mineral sets and how often its stops are correct.
Then plan an RL stage LoRA to see if we can improve these figures as an extension of the p30 lineage results.").

Inference only. 200 tuples of seven distinct minerals (seed 1; the leaders distinct, half at r61 levels of 1,500
pairings or more, half under); a tuple's n-mineral sample is its first n, n = 1, 2, 3, 5, 7, mixed as phase_scaling
mixes them with the leader twice each other mineral; bands shown 16 and 8 a mineral (one block at n <= 2); Raman only
and with LIBS. Two asks on every sample:

  the chain      probe_xml7.drive_assign as the readouts run it (xml8, the model's read, fresh remainder names with the
                 elements left, the bands written, the minor floor 2) with MAX_PHASES 8 and the assignment's cap 384,
                 then the confirm (every kept name declared, the next slot blank)
  the gold stop  the whole block with the first k gold names declared (the leader first; the gold elements line with
                 LIBS), the next slot blank, k = 1 ... n: the stop is right at k = n; at k < n a mineral not yet
                 declared is right and the stop premature

  X1 THE CHAIN EXTENDS to n if, with LIBS and 8 bands a mineral, the share of minerals named is within 10 points of
     the same tuples' two-mineral share (n = 3, 5, 7)
  X2 THE STOP HOLDS at n if, on gold inputs with LIBS and 8 bands a mineral, the stop at k = n is >= 90 % and the
     premature stop over k < n <= 10 % (n = 2, 3, 5, 7)

  ./.venv/bin/python chain_scaling.py --run --form libs --device 0 --port 8171 &
  ./.venv/bin/python chain_scaling.py --run --form raman --device 1 --port 8172
  ./.venv/bin/python chain_scaling.py --out bench/xml10/report_chain_scaling_p31g.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics as st

import phase_scaling as P

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = P.B10
LEVELS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2a10g_levels.json")
NS, SIZE, TUPLES, SEED, TIER = (1, 2, 3, 5, 7), 7, 200, 1, 1500
SCHEME, CAPS, FORMS = "twice", P.CAPS, P.FORMS  # ("16", "8 a phase"), ("raman", "libs")
MAX_PHASES, ASSIGN_CAP, ASSIGN_MIN = 8, 384, 2
X1_WITHIN, X2_STOP, X2_EARLY = 0.10, 0.90, 0.10
MODEL, LABEL = "p31g-c7-xml10-r61-s2a", "p31g-s2a"


# ── the samples ──────────────────────────────────────────────────────
def draw(pool: list[str], high: set, n: int = TUPLES, seed: int = SEED, size: int = SIZE) -> list[list[str]]:
    """`n` tuples of `size` distinct minerals: the leaders distinct, half of them from `high`; the rest from the pool."""
    rng = random.Random(seed)
    hi, lo = sorted(m for m in pool if m in high), sorted(m for m in pool if m not in high)
    leaders = rng.sample(hi, n // 2) + rng.sample(lo, n - n // 2)
    return [[lead] + rng.sample([m for m in sorted(pool) if m != lead], size - 1) for lead in leaders]


def designs() -> list[tuple[int, str]]:
    """(n, cap) once each: at one and two minerals the two caps show the same block (8 x n <= 16)."""
    return [(n, CAPS[0]) for n in NS if n <= 2] + [(n, c) for n in NS if n > 2 for c in CAPS]


def own_counts(s) -> list[int]:
    """Each phase's bands shown that no other phase shares."""
    return [sum(o == frozenset({i}) for _, _, o in s.bands) for i in range(len(s.phases))]


def subset(ts: list, n: int) -> list:
    """`n` of the tuples at an even stride (the draw lists the high-level leaders first: a prefix would be one half)."""
    return ts if n >= len(ts) else ts[:: len(ts) // n][:n]


def pool_and_tuples(seed: int = SEED, n_tuples: int = TUPLES, size: int = SIZE):
    """(the tuples, the pool's records by name, its peaks, r61's levels). At the probe's seed the tuples are always
    the registered TUPLES-draw of SIZE, fewer an even slice of it (a draw of fewer is a different draw: its partners
    differ); at any other seed `n_tuples` of `size` are drawn."""
    import probe_mixtures as pm
    import probe_steps as ps

    by, peaks, _ = pm.load_pool(ps.pl.RECORDS)
    levels = json.load(open(LEVELS))["levels"]
    high = {m for m, v in levels.items() if v >= TIER}
    ts = subset(draw(sorted(by), high, TUPLES, SEED), n_tuples) if seed == SEED else draw(sorted(by), high, n_tuples, seed, size)
    return ts, by, peaks, levels


def mix_sample(names: list[str], by: dict, peaks: dict, cap: str, form: str, scheme: str = SCHEME):
    """The sample of `names` mixed as phase_scaling mixes them (the leader first in `names`), its phases strongest
    first; with LIBS the lines of every mineral."""
    import probe_mixtures as pm
    import probe_steps as ps

    n = len(names)
    spec = P.shown(P.mix_n([peaks[m] for m in names], P.shares(n, scheme), pm.MERGE_TOL), P.cap_of(n, cap))
    phases = [(m, ps.cx.record_elements(by[m])) for m in names]
    s = ps.ordered(ps.px._sample([(p, r) for p, r, _ in spec], [o for _, _, o in spec], phases, rel=True, kind="mix" if n > 1 else "single"))
    if form == "libs":
        s.libs = (list(ps.cr._peaks_at("".join(by[m].formula for m in names), ps.cx.LIBS_T)), ps.cx.LIBS_T)
    return s


def only_designs(args) -> list | None:
    """--ns / --cap: these designs alone (None = the registered designs)."""
    if not (args.ns or args.cap):
        return None
    ns = [int(x) for x in args.ns.split(",")] if args.ns else list(NS)
    return [(n, c) for n, c in designs() if n in ns and (not args.cap or c == args.cap or n <= 2)]


def build(seed: int = SEED, n_tuples: int = TUPLES, scheme: str = SCHEME, only: list | None = None) -> list[dict]:
    """The probe's items; `scheme` the shares the samples are mixed at (the probe's own by default), `only` the
    (n, cap) designs to keep (abundance_order.py: other curves at three sizes)."""
    ts, by, peaks, levels = pool_and_tuples(seed, n_tuples)
    items = []
    for t, names in enumerate(ts):
        for n, cap in designs() if only is None else only:
            for form in FORMS:
                s = mix_sample(names[:n], by, peaks, cap, form, scheme)
                own = dict(zip([p for p, _ in s.phases], own_counts(s)))
                items.append({"t": t, "n": n, "cap": cap, "form": form, "names": names[:n], "level": levels.get(names[0]), "sample": s,
                              "own": [own.get(m, 0) for m in names[:n]], "cond": "mixture" if n > 1 else "single"})  # fmt: skip
    return items


# ── reading a chain ──────────────────────────────────────────────────
def classify(answer: str, declared: list[str], rest: list[str], stop: str, hit) -> str:
    """A slot's answer against the names declared and the sample's others: stop / missing / repeat / outsider / empty."""
    if answer == stop:
        return "stop"
    if not answer:
        return "empty"
    if any(hit(answer, m) for m in rest):
        return "missing"
    if any(hit(answer, m) for m in declared):
        return "repeat"
    return "outsider"


def ended(r: dict, notes: list[dict], max_phases: int = MAX_PHASES) -> str:
    """How the chain stopped naming: the floor, the model's stop, a repeat / empty name, the assignment (gated / failed),
    or the cap on names."""
    if r.get("assign_failed"):
        return "gate" if r["assign_failed"] == "gated" else "assign failed"
    if r.get("model_stop"):
        return "stop"
    if any(x["step"] == "floor" for x in notes):
        return "floor"
    slots = [x for x in notes if x["step"] == "slot"]
    if slots and slots[-1].get("k") == max_phases:
        return "name cap"
    last = slots[-1]["parsed"] if slots else ""
    return "empty" if not last else "repeat"


def depth_steps(it: dict, notes: list[dict], hit, stop: str) -> list[dict]:
    """Each depth the chain reached: its name (a mineral of the sample not named before?) and its assignment (whole: the
    bands it claimed are exactly that mineral's among the bands left)."""
    s, names = it["sample"], it["names"]
    idx = {p: i for i, (p, _) in enumerate(s.phases)}
    out, before = [], []
    assigns = {x["k"]: x for x in notes if x["step"] == "assign"}
    for x in (y for y in notes if y["step"] == "slot"):
        a, k = x["parsed"], x["k"]
        cls = classify(a, before, [m for m in names if not any(hit(m, b) for b in before)], stop, hit)
        row = {"k": k, "cls": cls, "left": len(x.get("left") or [])}
        g = assigns.get(k)
        if g is not None and cls == "missing":
            gold_i = next(idx[m] for m in names if hit(a, m))
            pos = g["positions"]
            truth = [1 if any(b == bb and gold_i in o for bb, _, o in s.bands) else 0 for b in pos]
            row.update({"whole": g["parsed"] == truth, "claimed": sum(g["parsed"] or []), "own_left": sum(truth), "complete": g.get("complete", True)})
        elif g is not None:
            row.update({"whole": False, "claimed": sum(g["parsed"] or []), "complete": g.get("complete", True)})
        out.append(row)
        if cls in ("missing", "repeat", "outsider"):
            before.append(a)
    return out


def chain_row(it: dict, r: dict, notes: list[dict], score: dict, hit, stop: str) -> dict:
    names, n = it["names"], it["n"]
    got = r["model_names"]
    found = [any(hit(p, m) for p in got) for m in names]
    nameable = [m for m, o in zip(names, it["own"]) if o >= ASSIGN_MIN]
    conf = next((x for x in notes if x["step"] == "confirm"), None)
    conf_a = conf["parsed"] if conf else None
    missing = [m for m, f in zip(names, found) if not f]
    return {"kind": "chain", "t": it["t"], "n": n, "cap": it["cap"], "form": it["form"], "names": names, "level": it["level"], "own": it["own"],
            "n_bands": len(it["sample"].bands), "read": r.get("read"), "model_names": got, "found": sum(found), "share": sum(found) / n,
            "extra": score["model_n_extra"], "every": score["model_every"], "exact_set": score["model_exact_set"],
            "nameable": len(nameable), "nameable_found": sum(any(hit(p, m) for p in got) for m in nameable),
            "bands_right": score.get("bands_right"), "partition_right": score.get("partition_right"),
            "ended": ended(r, notes), "count": "short" if len(got) < n else "exact" if len(got) == n else "over",
            "confirm": conf_a, "confirm_stop": conf_a == stop, "complete": bool(score["model_every"]) and score["model_n_extra"] == 0,
            "confirm_names_missing": bool(conf_a) and conf_a != stop and any(hit(conf_a, m) for m in missing),
            "steps": depth_steps(it, notes, hit, stop), "capped": sum(1 for x in notes if x["step"] == "assign" and x.get("complete") is False),
            **{k: r[k] for k in ("checks", "replaced", "kept_objected") if k in r}}  # fmt: skip


def route_gen(base, slot=None):
    """A chain's `gen` with the slot decisions (the names, the stop, the confirm) asked of another model: the adaptor
    switched on for the decisions it trained and off for the read, the assignment and the element recall (§31g: r62
    writes names in the assign blank on blocks past the corpus's sizes)."""
    if slot is None:
        return base

    def gen(prompts: list[str], step: str) -> list[str]:
        return (slot if step == "slot" else base)(prompts, step)

    gen.calls = base.calls
    gen.slot_calls = slot.calls
    return gen


def run(args) -> int:
    import probe_steps as ps
    import probe_xml7 as p7
    import quantize_q8 as q8
    import registry

    p7.FORMAT, p7.ASSIGN_NAMES, p7.ASSIGN_FORM, p7.ASSIGN_MIN = "xml8", "fresh", "bands", ASSIGN_MIN
    p7.REMAINDER_ELEMENTS = {"none": None}.get(args.remainder_elements, args.remainder_elements)  # "left" (the corpus's form), "read" (nothing removed), none
    p7.SPARE_ELEMENTS = frozenset(x for x in args.spare_elements.split(",") if x)  # with "left": elements no name takes off the line
    p7.CHECK, p7.CHECK_GATE, p7.CHECK_TRIES = args.check or None, args.check_gate, args.check_tries  # xml12 (§31n): the absent row beside every name
    if args.remainder_elements == "noisy":  # the oracle line as a diff of --diff-scale times the old bands -> elements row's errors would write it
        import element_removal as ER

        p7.LINE_HOOK = ER.line_hook(args.diff_scale, args.diff_keep_left)
    p7.MAX_PHASES = MAX_PHASES
    p7.MAX_NEW["assign"] = ASSIGN_CAP
    p7.set_recall_form("s1prose", p7.load_refs(ps.pl.RECORDS), p7.STAGE1_DOCS)
    items = [it for it in build(n_tuples=args.tuples, scheme=args.scheme, only=only_designs(args)) if it["form"] == args.form]
    backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.model))), args.device, args.port, log=args.server_log)
    slot_backend = None
    try:
        if args.slot_model:  # the slot decisions from this model, everything else from --model
            slot_backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.slot_model))), args.device, args.port + 20, log=args.server_log + ".slot" if args.server_log else "")
        gen = route_gen(p7.make_gen(backend), p7.make_gen(slot_backend) if slot_backend else None)
        trace: list = []
        res = p7.drive_assign(gen, items, p7.Fmt8(), trace)
        asks = [(i, k) for i, it in enumerate(items) for k in range(1, it["n"] + 1)]
        P_ = [p7.slot_prompt8(items[i]["sample"], items[i]["names"][:k], p7.x4.elements_of(items[i]["sample"]) if items[i]["sample"].libs else None) for i, k in asks]
        stops = [p7.parse_slot(g) for g in gen(P_, "slot")]
    finally:
        failed = backend.failed + (slot_backend.failed if slot_backend else 0)
        backend.close()
        if slot_backend:
            slot_backend.close()
    by = collections.defaultdict(list)
    for x in trace:
        by[x["i"]].append(x)
    out = args.rows or os.path.join(B10, f"chain_scaling_{args.label}.{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for i, (it, r) in enumerate(zip(items, res)):
            fh.write(json.dumps(chain_row(it, r, by[i], p7.score_chain(it, r), p7.hit, p7.STOP), ensure_ascii=False) + "\n")
        for (i, k), a in zip(asks, stops):
            it = items[i]
            fh.write(json.dumps({"kind": "stop", "t": it["t"], "n": it["n"], "cap": it["cap"], "form": it["form"], "k": k, "answer": a,
                                 "cls": classify(a, it["names"][:k], it["names"][k:], p7.STOP, p7.hit)}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(items)} chains, {len(asks)} gold stop asks ({failed} failed asks; calls {dict(gen.calls)}) -> {out}", flush=True)
    return 1 if failed else 0


# ── the declared chain (§31g: read beside the fresh one) ─────────────
def declared_end(r: dict, last: dict | None, max_phases: int = MAX_PHASES) -> str:
    """How the declared chain stopped naming: the model's stop, the cap on names, an empty answer, or a repeat."""
    if r.get("model_stop"):
        return "stop"
    if last is not None and last.get("k") == max_phases:
        return "name cap"
    return "empty" if last is None or not last.get("parsed") else "repeat"


def run_declared(args) -> int:
    """The declared chain on the same samples: the read, then slots on the WHOLE block with every name so far declared
    (xml8's slot row, the model's read as the elements line) until the stop, a repeat, an empty answer or MAX_PHASES
    names -- no assignment and no remainder, so it does not depend on the claiming."""
    import probe_steps as ps
    import probe_xml7 as p7
    import quantize_q8 as q8
    import registry

    p7.FORMAT, p7.MAX_PHASES = "xml8", MAX_PHASES
    items = [it for it in build(n_tuples=args.tuples, scheme=args.scheme, only=only_designs(args)) if it["form"] == args.form]
    backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.model))), args.device, args.port, log=args.server_log)
    gen = p7.make_gen(backend)
    res = [{"read": None, "names": [], "model_live": True, "model_stop": False} for _ in items]
    last: dict = {}
    try:
        withl = [i for i, it in enumerate(items) if it["sample"].libs]
        for i, g in zip(withl, gen([p7.read_prompt(items[i]["sample"]) for i in withl], "read")):
            res[i]["read"] = ps.parse_elements(p7.clean(g))
            items[i]["sample"].meta["read"] = res[i]["read"]  # slot_elements: the chain's read as the line
        p7.Fmt8().full_slots(gen, items, res, lambda i, **kw: last.__setitem__(i, kw))
    finally:
        failed = backend.failed
        backend.close()
    out = args.rows or os.path.join(B10, f"chain_scaling_declared_{args.label}.{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for i, (it, r) in enumerate(zip(items, res)):
            names, got = it["names"], r["names"]
            found = [any(p7.hit(p, m) for p in got) for m in names]
            extra = sum(not any(p7.hit(p, m) for m in names) for p in got)
            fh.write(json.dumps({"kind": "declared_chain", "t": it["t"], "n": it["n"], "cap": it["cap"], "form": it["form"], "names": names, "n_bands": len(it["sample"].bands),
                                 "read": r["read"], "model_names": got, "found": sum(found), "share": sum(found) / it["n"], "extra": extra, "every": all(found),
                                 "exact_set": all(found) and not extra, "count": "short" if len(got) < it["n"] else "exact" if len(got) == it["n"] else "over",
                                 "ended": declared_end(r, last.get(i))}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(items)} declared chains ({failed} failed asks; calls {dict(gen.calls)}) -> {out}", flush=True)
    return 1 if failed else 0


def declared_report(rows: list[dict]) -> list[str]:
    D = [r for r in rows if r["kind"] == "declared_chain"]
    if not D:
        return []
    L = []
    for cap in CAPS:
        L += ["", f"## The declared chain (every name on the whole block, no assignment); bands shown: {cap}", "",
              "| n | form | every mineral named | minerals named | names not in it, a chain | exact set | short / exact / over | ended on the stop / a repeat / the name cap |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for f in FORMS[::-1]:
            for n in NS:
                v = [r for r in D if r["form"] == f and r["n"] == n and (r["cap"] == cap or n <= 2)]
                if not v:
                    continue
                c, e = collections.Counter(r["count"] for r in v), collections.Counter(r["ended"] for r in v)
                L.append(f"| {n} | {form_name(f)} | **{pct(mean(r['every'] for r in v))}** | {pct(mean(r['share'] for r in v))} | {mean(r['extra'] for r in v):.2f} | {pct(mean(r['exact_set'] for r in v))} | "
                         f"{pct(c['short'] / len(v))} / {pct(c['exact'] / len(v))} / {pct(c['over'] / len(v))} | {pct(e['stop'] / len(v))} / {pct(e['repeat'] / len(v))} / {pct(e['name cap'] / len(v))} |")  # fmt: skip
    return L


# ── pass@8 on gold inputs (a planning read: what an RL stage could harvest) ──
PASSK_NS, PASSK_K, PASSK_T = (2, 3, 5, 7), 8, 1.0


def passk_prompts(items: list[dict], slot_prompt8, elements_of) -> list[dict]:
    """Every depth of each sample's gold slot: the whole block, the first k gold names declared, k = 0 ... n (k = 0 the
    first name; any mineral of the sample is right before k = n, the stop at k = n). 8 bands a mineral (one block at
    n = 2)."""
    out = []
    for it in items:
        if it["n"] not in PASSK_NS or not (it["cap"] == CAPS[1] or it["n"] <= 2):
            continue
        s = it["sample"]
        for k in range(it["n"] + 1):
            out.append({"t": it["t"], "n": it["n"], "form": it["form"], "k": k, "names": it["names"],
                        "prompt": slot_prompt8(s, it["names"][:k], elements_of(s) if s.libs else None)})  # fmt: skip
    return out


def right(cls: str, k: int, n: int) -> bool:
    return cls == ("stop" if k == n else "missing")


def run_passk(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    p7.FORMAT = "xml8"
    asks = passk_prompts([it for it in build(n_tuples=args.tuples) if it["form"] == args.form], p7.slot_prompt8, p7.x4.elements_of)
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    samples = sampler.sample([a["prompt"] for a in asks], PASSK_K, PASSK_T, p7.MAX_NEW["slot"], args.batch)
    out = args.rows or os.path.join(B10, f"chain_scaling_passk_{args.label}.{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for a, S in zip(asks, samples):
            cls = [classify(p7.parse_slot(x), a["names"][: a["k"]], a["names"][a["k"] :], p7.STOP, p7.hit) for x in S]
            ok = [right(c, a["k"], a["n"]) for c in cls]
            fh.write(json.dumps({"kind": "passk", **{k: v for k, v in a.items() if k != "prompt"}, "classes": cls, "mean_right": sum(ok) / len(ok), "pass_k": any(ok),
                                 "k_samples": PASSK_K, "temperature": PASSK_T, "backend": "bf16"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(asks)} prompts x {PASSK_K} samples -> {out}", flush=True)
    return 0


def assign_truth(s, leader_idx: int, positions: list[int]) -> list[int]:
    """The leader's bands among `positions` (a shared band is the leader's too)."""
    own = {b for b, _, o in s.bands if leader_idx in o}
    return [1 if b in own else 0 for b in positions]


def band_f1(pred: list[int] | None, gold: list[int]) -> float:
    if not pred:
        return 0.0
    tp = sum(p and g for p, g in zip(pred, gold))
    return 2 * tp / (sum(pred) + sum(gold)) if (sum(pred) + sum(gold)) else 1.0


def run_passk_assign(args) -> int:
    """pass@8 of the first assignment on gold inputs: the leader declared on the whole block (the gold elements line
    with LIBS), its bands written; right = the mask whole. n = 2, 3, 5, 7, 8 bands a mineral."""
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    p7.FORMAT, p7.ASSIGN_FORM = "xml8", "bands"
    items = [it for it in build(n_tuples=args.tuples) if it["form"] == args.form and it["n"] in PASSK_NS and (it["cap"] == CAPS[1] or it["n"] <= 2)]
    asks = []
    for it in items:
        s = it["sample"]
        positions = [b for b, _, _ in sorted(s.bands, key=lambda x: x[0])]
        lead = [p for p, _ in s.phases].index(it["names"][0])
        asks.append({"t": it["t"], "n": it["n"], "form": it["form"], "positions": positions, "truth": assign_truth(s, lead, positions),
                     "prompt": p7.assign_prompt9(s, it["names"][:1], 0, s.bands, p7.x4.elements_of(s) if s.libs else None)})  # fmt: skip
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    samples = sampler.sample([a["prompt"] for a in asks], PASSK_K, PASSK_T, ASSIGN_CAP, max(1, args.batch // 2))
    greedy = sampler.greedy([a["prompt"] for a in asks], ASSIGN_CAP, args.batch)
    out = args.rows or os.path.join(B10, f"chain_scaling_passk_assign_{args.label}.{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for a, S, g in zip(asks, samples, greedy):
            masks = [p7.parse_written(x, a["positions"])[0] for x in S]
            gm = p7.parse_written(g, a["positions"])[0]
            whole = [m == a["truth"] for m in masks]
            fh.write(json.dumps({"kind": "passk_assign", **{k: v for k, v in a.items() if k not in ("prompt", "positions")}, "n_bands": len(a["positions"]),
                                 "greedy_whole": gm == a["truth"], "greedy_f1": band_f1(gm, a["truth"]), "mean_whole": sum(whole) / len(whole), "pass_k": any(whole),
                                 "mean_f1": sum(band_f1(m, a["truth"]) for m in masks) / len(masks), "best_f1": max(band_f1(m, a["truth"]) for m in masks),
                                 "k_samples": PASSK_K, "temperature": PASSK_T, "backend": "bf16"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(asks)} first assignments x {PASSK_K} samples -> {out}", flush=True)
    return 0


def passk_assign_report(rows: list[dict]) -> list[str]:
    R = [r for r in rows if r["kind"] == "passk_assign"]
    if not R:
        return []
    L = ["", f"## The first assignment on gold inputs: greedy and pass@{PASSK_K} (bf16, temperature {PASSK_T}; the leader declared, 8 bands a mineral)", "",
         "| form | n | prompts | greedy whole | the mean sample whole | pass@8 whole | greedy band F1 | the mean sample F1 | the best of 8 F1 |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for f in FORMS[::-1]:
        for n in PASSK_NS:
            v = [r for r in R if r["form"] == f and r["n"] == n]
            if v:
                L.append(f"| {form_name(f)} | {n} | {len(v)} | {pct(mean(r['greedy_whole'] for r in v))} | {pct(mean(r['mean_whole'] for r in v))} | **{pct(mean(r['pass_k'] for r in v))}** | "
                         f"{pct(mean(r['greedy_f1'] for r in v))} | {pct(mean(r['mean_f1'] for r in v))} | {pct(mean(r['best_f1'] for r in v))} |")  # fmt: skip
    return L


def passk_report(rows: list[dict]) -> list[str]:
    R = [r for r in rows if r["kind"] == "passk"]
    if not R:
        return []
    L = ["", f"## pass@{PASSK_K} on gold inputs (bf16, temperature {PASSK_T}, 8 bands a mineral; {len({r['t'] for r in R})} tuples): the right answer is a mineral not yet declared before k = n, the stop at k = n", "",
         "| form | n | k declared | prompts | the mean sample right | pass@8 | the samples: stop / missing / repeat / outsider |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for f in FORMS[::-1]:
        for n in PASSK_NS:
            for k in range(n + 1):
                v = [r for r in R if r["form"] == f and r["n"] == n and r["k"] == k]
                if not v:
                    continue
                c = collections.Counter(x for r in v for x in r["classes"])
                tot = sum(c.values())
                L.append(f"| {form_name(f)} | {n} | {k} | {len(v)} | {pct(mean(r['mean_right'] for r in v))} | **{pct(mean(r['pass_k'] for r in v))}** | "
                         + " / ".join(pct(c[x] / tot) for x in ("stop", "missing", "repeat", "outsider")) + " |")  # fmt: skip
    return L


# ── the report ───────────────────────────────────────────────────────
def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def mean(v) -> float | None:
    v = [float(x) for x in v if x is not None]
    return sum(v) / len(v) if v else None


def paired(rows: list[dict], n: int, key: str = "share") -> tuple[float | None, float, float]:
    """The mean over tuples of the n-mineral value less the same tuple's two-mineral value, with a 95 % bootstrap
    interval over tuples (LIBS, 8 a phase; the two-mineral block is the one cap)."""
    a = {r["t"]: r[key] for r in rows if r["n"] == n}
    b = {r["t"]: r[key] for r in rows if r["n"] == 2}
    d = [float(a[t]) - float(b[t]) for t in sorted(set(a) & set(b))]
    if not d:
        return None, 0.0, 0.0
    rng = random.Random(0)
    boots = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(1000))
    return st.fmean(d), boots[25], boots[974]


def x1(rows: list[dict], n: int) -> str:
    d = paired(rows, n)[0]
    return "no read" if d is None else "THE CHAIN EXTENDS" if d >= -X1_WITHIN - 1e-9 else "THE CHAIN FALLS"


def x2(stop_rows: list[dict], n: int) -> tuple[float | None, float | None, str]:
    at = mean(r["cls"] == "stop" for r in stop_rows if r["n"] == n and r["k"] == n)
    early = mean(r["cls"] == "stop" for r in stop_rows if r["n"] == n and r["k"] < n)
    ok = at is not None and at >= X2_STOP - 1e-9 and (early is None or early <= X2_EARLY + 1e-9)
    return at, early, "no read" if at is None else "THE STOP HOLDS" if ok else "THE STOP FAILS"


def form_name(f: str) -> str:
    return "with LIBS" if f == "libs" else "Raman only"


def report(rows: list[dict], label: str = LABEL) -> str:
    C = [r for r in rows if r["kind"] == "chain"]
    S = [r for r in rows if r["kind"] == "stop"]
    cut = lambda R, f, c, n: [r for r in R if r["form"] == f and r["n"] == n and (r["cap"] == c or n <= 2)]  # noqa: E731
    L = [f"# r61 past two minerals: the chain at 3, 5 and 7 and its stops ({label}, §31f)", "",
         f"{len({r['t'] for r in C})} tuples of seven minerals, a tuple's n-mineral sample its first n, the leader twice each other mineral. The fresh assign chain as the readouts run it with MAX_PHASES {MAX_PHASES}; the confirm after it; the stop on gold inputs. Rates in %.", ""]  # fmt: skip
    libs8 = [r for r in C if r["form"] == "libs" and (r["cap"] == CAPS[1] or r["n"] <= 2)]
    stop8 = [r for r in S if r["form"] == "libs" and (r["cap"] == CAPS[1] or r["n"] <= 2)]
    L += ["## The registered reads (with LIBS, 8 bands a mineral)", "", "| n | minerals named | against two (95 % interval) | X1 | the stop at k = n | the premature stop, k < n | X2 |", "|---|---|---|---|---|---|---|"]
    for n in NS:
        d, lo, hi = paired(libs8, n) if n > 2 else (None, 0, 0)
        at, early, v2 = x2(stop8, n)
        L.append(f"| {n} | {pct(mean(r['share'] for r in libs8 if r['n'] == n))} | {'–' if d is None else f'{100 * d:+.1f} ({100 * lo:+.1f} … {100 * hi:+.1f})'} | "
                 f"{x1(libs8, n) if n > 2 else '–'} | {pct(at)} | {pct(early)} | {v2 if n >= 2 else '–'} |")  # fmt: skip
    for cap in CAPS:
        L += ["", f"## The chain; bands shown: {cap}", "",
              "| n | form | bands | minerals with 2+ own bands | every mineral named | minerals named | names not in it, a chain | every 2+-own mineral named | bands right | partition right | short / exact / over | the confirm stops: complete | the confirm stops: short | short, the confirm names a missing one |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for f in FORMS[::-1]:
            for n in NS:
                v = cut(C, f, cap, n)
                if not v:
                    continue
                cnt = collections.Counter(r["count"] for r in v)
                comp, short = [r for r in v if r["complete"]], [r for r in v if not r["every"]]
                L.append(f"| {n} | {form_name(f)} | {mean(r['n_bands'] for r in v):.1f} | {mean(r['nameable'] for r in v):.2f} | **{pct(mean(r['every'] for r in v))}** | {pct(mean(r['share'] for r in v))} | "
                         f"{mean(r['extra'] for r in v):.2f} | {pct(mean(r['nameable_found'] == r['nameable'] for r in v))} | {pct(mean(r['bands_right'] for r in v))} | {pct(mean(r['partition_right'] for r in v))} | "
                         f"{pct(cnt['short'] / len(v))} / {pct(cnt['exact'] / len(v))} / {pct(cnt['over'] / len(v))} | {pct(mean(r['confirm_stop'] for r in comp))} | {pct(mean(r['confirm_stop'] for r in short))} | "
                         f"{pct(mean(r['confirm_names_missing'] for r in short))} |")  # fmt: skip
    ends = ("floor", "stop", "gate", "assign failed", "repeat", "empty", "name cap")
    L += ["", "## How the chain stopped naming (share of chains; bands shown 8 a mineral past two)", "", "| n | form | " + " | ".join(ends) + " |", "|---|---|" + "---|" * len(ends)]
    for f in FORMS[::-1]:
        for n in NS:
            v = cut(C, f, CAPS[1], n)
            if not v:
                continue
            c = collections.Counter(r["ended"] for r in v)
            L.append(f"| {n} | {form_name(f)} | " + " | ".join(pct(c[e] / len(v)) for e in ends) + " |")
    L += ["", "## Each depth of the chain (with LIBS, 8 bands a mineral): of the chains that reached it, the name a mineral not yet named, and its assignment whole", "",
          "| n | depth | reached | a missing mineral | a repeat | an outsider | the stop | its assignment whole (of the right names) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n in NS:
        v = [r for r in libs8 if r["n"] == n]
        for k in range(MAX_PHASES + 1):
            st_ = [s for r in v for s in r["steps"] if s["k"] == k]
            if not st_:
                continue
            c = collections.Counter(s["cls"] for s in st_)
            ok = [s for s in st_ if s["cls"] == "missing" and "whole" in s]
            L.append(f"| {n} | {k + 1} | {len(st_)} | {pct(c['missing'] / len(st_))} | {pct(c['repeat'] / len(st_))} | {pct(c['outsider'] / len(st_))} | {pct(c['stop'] / len(st_))} | {pct(mean(s['whole'] for s in ok))} |")
    for cap in CAPS:
        L += ["", f"## The stop on gold inputs; bands shown: {cap}", "", "| n | form | the stop at k = n | k < n: the premature stop | a missing mineral | a repeat | an outsider |", "|---|---|---|---|---|---|---|"]
        for f in FORMS[::-1]:
            for n in NS:
                v = cut(S, f, cap, n)
                if not v:
                    continue
                end, early = [r for r in v if r["k"] == n], [r for r in v if r["k"] < n]
                c = collections.Counter(r["cls"] for r in early)
                e = len(early) or None
                L.append(f"| {n} | {form_name(f)} | **{pct(mean(r['cls'] == 'stop' for r in end))}** | " + " | ".join(pct(c[x] / e) if e else "–" for x in ("stop", "missing", "repeat", "outsider")) + " |")
    L += ["", "## The stop on gold inputs by depth (seven minerals, 8 bands a mineral)", "", "| form | k declared | the stop | a missing mineral | a repeat | an outsider |", "|---|---|---|---|---|---|"]
    for f in FORMS[::-1]:
        for k in range(1, 8):
            v = [r for r in S if r["form"] == f and r["n"] == 7 and r["cap"] == CAPS[1] and r["k"] == k]
            c = collections.Counter(r["cls"] for r in v)
            if v:
                L.append(f"| {form_name(f)} | {k} | {pct(c['stop'] / len(v))} | {pct(c['missing'] / len(v))} | {pct(c['repeat'] / len(v))} | {pct(c['outsider'] / len(v))} |")
    hi = [r for r in libs8 if r["level"] is not None and r["level"] >= TIER]
    lo = [r for r in libs8 if r["level"] is not None and r["level"] < TIER]
    L += ["", "## By the leader's r61 level (with LIBS, 8 bands a mineral): minerals named", "", f"| n | leader at {TIER:,}+ pairings | leader under |", "|---|---|---|"]
    L += [f"| {n} | {pct(mean(r['share'] for r in hi if r['n'] == n))} | {pct(mean(r['share'] for r in lo if r['n'] == n))} |" for n in NS]
    capped = sum(r["capped"] for r in C)
    L += ["", f"Assignments cut at the {ASSIGN_CAP}-token cap: {capped}."]
    L += declared_report(rows)
    L += passk_report(rows)
    L += passk_assign_report(rows)
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run the chains and the gold stops for one form (inference)")
    ap.add_argument("--declared", action="store_true", help="§31g: the declared chain (no assignment) for one form (inference)")
    ap.add_argument("--passk", action="store_true", help="pass@8 on the gold slots for one form (bf16 sampling; a planning read)")
    ap.add_argument("--passk-assign", action="store_true", help="pass@8 of the first assignment on gold inputs for one form (bf16; a planning read)")
    ap.add_argument("--batch", type=int, default=16, help="--passk: prompts a sampling batch")
    ap.add_argument("--form", choices=FORMS, default="libs")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--slot-model", default="", help="--run: a second model that answers the slot decisions (names, stop, confirm); --model does the read, the assignment and the element recall")
    ap.add_argument("--label", default=LABEL)
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8171)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--tuples", type=int, default=TUPLES, help="fewer for a smoke run")
    ap.add_argument("--rows", default="")
    ap.add_argument("--scheme", default=SCHEME, help="--run / --declared: the shares the samples are mixed at (phase_scaling.shares; give --rows with any other than the probe's)")
    ap.add_argument("--ns", default="", help="--run / --declared: these sample sizes alone (comma list)")
    ap.add_argument("--spare-elements", default="", help="--run with --remainder-elements left: elements a name never takes off the line (comma list, e.g. O,H)")
    ap.add_argument("--diff-keep-left", action="store_true", help="--remainder-elements noisy: the line as run stays whole and the diff only puts back what the names took")
    ap.add_argument("--diff-scale", type=float, default=1.0, help="--run with --remainder-elements noisy: the share of the old bands -> elements row's per-element errors the line carries")
    ap.add_argument("--remainder-elements", choices=("left", "diff", "diff_fresh", "diff_beside", "read", "oracle", "noisy", "none"), default="left",
                    help="--run: the elements line of the later asks -- the read less what the names so far explain (the corpus's form), the line the model's own diff row writes (xml11), the whole read, the gold elements of the minerals not yet named (a ceiling), or none (element_removal.py)")
    ap.add_argument("--cap", default="", help="--run / --declared: this cap alone above two minerals")
    ap.add_argument("--check", choices=("absent",), default=None, help="--run (xml12, §31n): every name read against the whole block with the absent row (give --rows)")
    ap.add_argument("--check-gate", choices=("any", "two"), default="any", help="--check: the report objects when it lists anything, or two bands and more")
    ap.add_argument("--check-tries", type=int, default=7, help="--check: the names sampled after a name is objected to")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    if args.declared:
        return run_declared(args)
    if args.passk:
        return run_passk(args)
    if args.passk_assign:
        return run_passk_assign(args)
    rows = [json.loads(line) for f in FORMS for name in ("chain_scaling", "chain_scaling_declared", "chain_scaling_passk", "chain_scaling_passk_assign") for p in [os.path.join(B10, f"{name}_{args.label}.{f}.jsonl")]
            if os.path.exists(p) for line in open(p)]  # fmt: skip
    text = report(rows, args.label)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
