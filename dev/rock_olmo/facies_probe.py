#!/usr/bin/env python3
"""The facies first-name probe: held-out rock compositions, the first name asked (PROCEDURE §31m).

The asks are corpus_facies's (a twentieth of GEOROC's analyses and of the USGS deposits, compositions no row shows,
and separate draws of the CGI entries): a rendered sample of three minerals and more, the first slot blank. An answer
is RIGHT when it is an owner of the strongest band (the corpus's rule; a shared band has more than one), IN THE ROCK
when it is any mineral of the sample.

  ./.venv/bin/python facies_probe.py --run --model p31j-c7-xml11-r64-s2 --label p31j-s2 --device cuda:0
  ./.venv/bin/python facies_probe.py --out bench/xml10/report_facies_probe.md --pre p31j-s2 --post p31l-s2
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import element_removal as ER

B10 = ER.B10
ASKS = os.path.join(B10, "facies_asks.jsonl")
SOURCES = (("georoc", "GEOROC norms (held-out analyses)"), ("cgi", "CGI definitions (separate draws)"), ("mrds", "USGS deposits (held-out deposits)"))


# ── pure (tested) ────────────────────────────────────────────────────
def judge(answer: str | None, ask: dict, hit, stop: str) -> dict:
    """One answer against its ask: right (an owner of the strongest band), the trained name itself, a mineral of the
    rock at all, the stop."""
    said = answer if answer and answer != stop else None
    return {"right": bool(said) and any(hit(said, c) for c in ask["candidates"]), "trained": bool(said) and hit(said, ask["first"]),
            "in_rock": bool(said) and any(hit(said, m) for m in ask["phases"]), "stop": answer == stop}  # fmt: skip


def size(ask: dict) -> str:
    n = len(ask["phases"])
    return "three minerals" if n == 3 else "four" if n == 4 else "five" if n == 5 else "six and more"


def table(rows: list[dict], key) -> dict:
    """{group: [asks, right, in the rock, the stop]}."""
    out: dict = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        c = out[key(r)]
        c[0] += 1
        c[1] += r["right"]
        c[2] += r["in_rock"]
        c[3] += r["stop"]
    return dict(out)


def by_item(rows: list[dict]) -> dict:
    """{(source, the ask's number in its source): row}. The number starts again in every source, so the source is part
    of an ask's key: keyed by the number alone, a group that pools sources keeps one source's ask a number and pairs
    only those (the report's last column on its pooled rows before 2026-11-22)."""
    return {(r["source"], r.get("j", i)): r for i, r in enumerate(rows)}


# ── the read ─────────────────────────────────────────────────────────
def rows_path(label: str) -> str:
    return os.path.join(B10, f"facies_probe_{label}.jsonl")


def run(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    asks = ER.read_jsonl(args.asks)
    path = os.path.expanduser(args.path) if args.path else registry.resolve(registry.load(), args.model)
    greedy = pk.Sampler(path, args.device).greedy([p7.fim(r["doc"]) for r in asks], p7.MAX_NEW["slot"], args.batch)
    out = args.rows or rows_path(args.label)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g in zip(asks, greedy):
            a = p7.parse_slot(g)
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "doc"}, "answer": a, **judge(a, r, p7.hit, p7.STOP), "model": args.label, "backend": "bf16"}, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{len(asks)} facies asks -> {out}", flush=True)
    return 0


# ── the report ───────────────────────────────────────────────────────
def pct(k: int, n: int) -> str:
    return "–" if not n else f"{100 * k / n:.1f}"


def report(labels: list[str]) -> str:
    R = {lab: ER.read_jsonl(rows_path(lab)) for lab in labels}
    R = {k: v for k, v in R.items() if v}
    L = ["# The facies first-name probe: held-out rock compositions (facies_probe.py, §31m)", "",
         "A rendered sample of three minerals and more, the first slot blank; greedy. RIGHT: the answer owns the strongest band (the corpus's rule). IN THE ROCK: it is any mineral of the sample. Rates in %.", ""]
    if not R:
        return "\n".join(L) + "\n"
    first = next(iter(R))
    for what, key, order in (("by source", lambda r: r["source"], [s for s, _ in SOURCES]), ("by the minerals in the sample", size, ["three minerals", "four", "five", "six and more"]),
                             ("by the form", lambda r: "with LIBS" if r["libs"] else "Raman only", ["with LIBS", "Raman only"])):  # fmt: skip
        L += [f"## {what}", "", "| group | asks | " + " | ".join(f"{lab}: right | in the rock | the stop" for lab in R) + (f" | {list(R)[-1]} − {first}, right |" if len(R) > 1 else " |"),
              "|---|---|" + "---|---|---|" * len(R) + ("---|" if len(R) > 1 else "")]  # fmt: skip
        T = {lab: table(v, key) for lab, v in R.items()}
        for g in [*order, "all"]:
            cells = []
            for lab in R:
                c = [sum(x[i] for x in T[lab].values()) for i in range(4)] if g == "all" else T[lab].get(g, [0, 0, 0, 0])
                cells.append(f"{pct(c[1], c[0])} | {pct(c[2], c[0])} | {pct(c[3], c[0])}")
            n = sum(x[0] for x in T[first].values()) if g == "all" else T[first].get(g, [0])[0]
            line = f"| {dict(SOURCES).get(g, g)} | {n} | " + " | ".join(cells)
            if len(R) > 1:
                a, b = ({k: r for k, r in by_item(R[lab]).items() if g == "all" or key(r) == g} for lab in (first, list(R)[-1]))
                v = ER.versus(a, b, lambda r: float(r["right"]))
                line += " | " + ("–" if not v else f"{100 * v[2]:+.1f} ({100 * v[3]:+.1f} … {100 * v[4]:+.1f})")
            L.append(line + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="ask one model the facies asks (bf16, greedy)")
    ap.add_argument("--asks", default=ASKS)
    ap.add_argument("--model", default="")
    ap.add_argument("--path", default="", help="--run: a model folder in place of a registry name")
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rows", default="")
    ap.add_argument("--labels", default="p31j-s2", help="the reads in the report, in order, comma-separated; the last is read against the first")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    text = report([x for x in args.labels.split(",") if x])
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
