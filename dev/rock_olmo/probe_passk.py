#!/usr/bin/env python3
"""pass@k of the slot-2 decision (2026-11-06, the RL stage's first measurement): how often the right answer is among k
samples of the policy, against its greedy answer -- what GRPO has to harvest.

Two populations, the RL stage's own, in xml8's bytes (probe_xml7.FORMAT "xml8"):
  plus    the mf2 seed-1 two-phase mixtures (probe_steps.build floored, minor floor 2, scale 2, every LIBS twin): slot 2
          given the gold first name -- the elslot form when the sample has LIBS (the "+" row), the plain slot otherwise;
          right = the gold second phase (probe_xml7.slot_right)
  twins   probe_block_geometry.second_phase_items with the gold elements line: every seed-1 Raman-only two-phase sample
          (label 1: the second phase is right) beside its impurity twin (label 0: the stop is right)

Per prompt: the greedy answer and k samples at the temperature (top-p 1, no top-k: the policy's own distribution). Rows
keep every sample's class (right / stop / repeat / other / nothing). The report gives, by set and pool: greedy right,
the mean sample right (the expected reward under the policy), pass@k (any sample right), and the stop / repeat rates
of the samples.

  ./.venv/bin/python probe_passk.py --model p30b-c7-xml8-r51-s2a --label p30b-s2a --device cuda:0 --k 8 --out bench/xml8/passk_p30b-s2a_s1.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml4 as x4  # noqa: E402
import probe_block_geometry as pbg  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402

STOP = p7.STOP


def classify(answer: str, gold_second: str | None, first: str) -> str:
    """right / stop / repeat / other / nothing for one answer; gold_second None = the stop is right (a twin)."""
    if not answer:
        return "nothing"
    if answer == STOP:
        return "right" if gold_second is None else "stop"
    if gold_second is None:
        return "repeat" if p7.hit(answer, first) else "other"
    if p7.hit(answer, gold_second):
        return "right"
    return "repeat" if p7.hit(answer, first) else "other"


def plus_items(args) -> list[dict]:
    items = ps.build({"mixture"}, args.records, args.realmix, seed=args.seed, scale=args.scale, floor=True, libs_all=True, minor_floor=args.minor_floor)
    out = []
    for it in items:
        s = it["sample"]
        if len(s.phases) != 2 or not s.bands or it.get("no_owners"):
            continue
        order = p7.gold_order(s)
        out.append({"pop": "plus", "cond": it["cond"], "sub": it.get("sub"), "share": it.get("share"), "a": it.get("a"), "b": it.get("b"),
                    "libs": bool(s.libs), "first": order[0], "gold_second": order[1], "n_bands": len(s.bands),
                    "prompt": p7.slot_prompt8(s, order[:1], x4.elements_of(s) if s.libs else None), "sample": s})  # fmt: skip
    return out


def twin_items(args) -> list[dict]:
    _, _, pool = pbg.pool_species(args.records)
    out = []
    for it in pbg.second_phase_items(args.records, args.realmix, pool, seed=args.seed, elements="gold"):
        out.append({"pop": "twins", "cond": "pair" if it["label"] else "twin", "sub": "raman+line", "share": it["share"], "a": it["a"], "b": it["b"],
                    "libs": True, "first": it["first"], "gold_second": it["gold"][1] if it["label"] else None, "n_bands": it["n_bands"],
                    "prompt": it["prompt"], "sample": None})  # fmt: skip
    return out


class Sampler:
    def __init__(self, path: str, device: str):
        self.m = ps.Model(path, device)

    def greedy(self, prompts: list[str], max_new: int, batch: int) -> list[str]:
        return [p7.clean(g) for g in self.m.generate(prompts, max_new, batch=batch)]

    def sample(self, prompts: list[str], k: int, temperature: float, max_new: int, batch: int) -> list[list[str]]:
        torch, tok, model = self.m.torch, self.m.tok, self.m.model
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[list[str]] = [[] for _ in prompts]
        for b in range(0, len(order), batch):
            idx = order[b : b + batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.m.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                                     num_return_sequences=k, pad_token_id=tok.pad_token_id)  # fmt: skip
            n_in = enc["input_ids"].shape[1]
            for j, i in enumerate(idx):
                out[i] = [p7.clean(tok.decode(r[n_in:], skip_special_tokens=True)) for r in gen[j * k : (j + 1) * k]]
        return out


def set_of(r: dict) -> str:
    share = r.get("share")
    minor = f" · {min(share, 1 - share):.2f}" if share is not None and 0 < share < 1 else ""
    return f"{r['pop']} · {r['cond']} · {r.get('sub') or ''}{minor}"


def pool_of(r: dict) -> str:
    if r["pop"] == "twins":
        return "twins · " + r["cond"]
    return "plus · " + ("libs pairs" if r["libs"] else "raman pairs")


def _pct(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{100 * statistics.fmean(xs):.1f}" if xs else "–"


def report(paths: list[str]) -> str:
    rows = [json.loads(l) for p in paths for l in open(p, encoding="utf-8")]
    L = []
    for model in sorted({r["model"] for r in rows}):
        R = [r for r in rows if r["model"] == model]
        k, T = R[0]["k"], R[0]["temperature"]
        L += [f"**{model}: pass@{k} of the slot-2 decision at temperature {T} (n = {len(R)} prompts)**", "",
              "| pool / set | n | greedy right | mean sample right | pass@k | samples: stop | repeat | other | nothing |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        groups = collections.OrderedDict()
        for key in sorted({pool_of(r) for r in R}):
            groups[key] = [r for r in R if pool_of(r) == key]
        for key in sorted({set_of(r) for r in R}):
            groups["  " + key] = [r for r in R if set_of(r) == key]
        for key, G in groups.items():
            cls = [c for r in G for c in r["sample_classes"]]
            L.append(f"| {key} | {len(G)} | {_pct(r['greedy_right'] for r in G)} | {_pct(r['mean_right'] for r in G)} | {_pct(r['pass_k'] for r in G)} | "
                     f"{_pct(c == 'stop' for c in cls)} | {_pct(c == 'repeat' for c in cls)} | {_pct(c == 'other' for c in cls)} | {_pct(c == 'nothing' for c in cls)} |")  # fmt: skip
        L.append("")
    return "\n".join(L)


def run(args) -> int:
    import registry

    p7.FORMAT = "xml8"
    items = plus_items(args) + twin_items(args)
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)][: args.limit]
    path = registry.resolve(registry.load(), args.model)
    sampler = Sampler(path, args.device)
    t0 = time.time()
    P = [it["prompt"] for it in items]
    greedy = sampler.greedy(P, p7.MAX_NEW["slot"], args.batch * args.k)
    print(f"[{time.time() - t0:.0f}s] greedy on {len(P)} prompts", flush=True)
    samples = sampler.sample(P, args.k, args.temperature, p7.MAX_NEW["slot"], args.batch)
    print(f"[{time.time() - t0:.0f}s] {args.k} samples a prompt", flush=True)
    rows = []
    for it, g, S in zip(items, greedy, samples):
        ga = p7.parse_slot(g)
        sa = [p7.parse_slot(x) for x in S]
        cls = [classify(a, it["gold_second"], it["first"]) for a in sa]
        rows.append({**{k: v for k, v in it.items() if k not in ("prompt", "sample")}, "greedy": ga, "greedy_right": classify(ga, it["gold_second"], it["first"]) == "right",
                     "samples": sa, "sample_classes": cls, "mean_right": statistics.fmean(c == "right" for c in cls), "pass_k": any(c == "right" for c in cls),
                     "model": args.label, "k": args.k, "temperature": args.temperature, "seed": args.seed, "format": "xml8"})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}", flush=True)
    print(report([args.out]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="a registry name")
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--minor-floor", type=int, default=2)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16, help="prompts a generate call (x k sequences)")
    ap.add_argument("--limit", type=int, default=0, help="a smoke: this many prompts, evenly spaced")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", nargs="*")
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
        return 0
    a.label = a.label or a.model
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
