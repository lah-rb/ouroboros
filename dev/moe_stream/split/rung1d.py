#!/usr/bin/env python3
"""Rung 1d: does a placement serve texts it was not ranked on? Scores placements on routing_reader.cpp's files.

    rung1d.py check   --logs DIR --placement P.json            the replay against what the rig counted in the window
    rung1d.py across  --logs DIR --model GGUF --placement OLD  leave-one-group-out: ranked on the other groups, scored on this one
    rung1d.py predict --logs DIR --placement P.json [...]      tok/s of each text under each placement

--logs holds <name>.routing files and texts.json's groups are GROUPS below: a group is one topic or one run, so that a
text is never scored by a placement that has seen its own run. ``across`` prints, for each group, the share of loads saved
by: the old placement (one text's), the new rule held out (every other group), and the group's own (in-sample: the ceiling).

THE SPEED. rung 1 predicted from the speeds of earlier runs. The window measured the split itself, so the parts are now its
own (WINDOW below): a token is T0 + the sum over its layers of max(ms a load x local loads, the member's turn), the turn
being the exchange for n experts. ``check`` holds that to the two texts the window ran.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import placement as P

SLOTS, RAM_SLOTS, BUDGET = 12, 5278, 98304 << 20
#: text -> group
GROUPS = {
    "window_mineral": "mineral", "mineral_long": "mineral",
    "window_code": "window code", "window_code_base": "window code",
    "build_a_think": "build A", "build_a_code": "build A",
    "build_b_think": "build B", "build_b_code": "build B",
    "design_x": "design X", "design_h": "design H", "design_b": "design B",
    "critique_a": "build A", "setup_b": "setup B",
    "goals_x": "goals", "goals_h": "goals",
    "session_b": "steps B", "patch_b": "steps B",
    "docs": "docs", "lean_prose2": "docs", "repo_code": "repo code", "lean_code2": "repo code", "wiki": "wiki",
}  # fmt: skip
#: texts the placement file is never ranked on: what the next windows measure it with (the first window's 256-token text,
#: and the lean stage's three)
TESTS = (
    "window_code",
    "window_code_base",
    "lean_prose2",
    "lean_code2",
    "mineral_long",
    "wiki",
)
#: the groups that are MiMo's own turns in Ouroboros's tier arms
MISSION = {"build A", "build B", "design X", "design H", "design B", "setup B", "goals", "steps B"}  # fmt: skip
#: rung 4's first window, 2026-12-22 20:08 to 20:18, 12 slots (its loader lines; loads less the prompt's waves)
WINDOW = {
    "ms_a_load": 0.725,  # the split runs' stall a generated load (0.768 without a member)
    "ms_a_load_alone": 0.768,
    "t0_ms": 40.0,  # a token less its stalls: 38.7 alone, 40 and 34 split
    "wire_ms": 0.31,
    "c0_ms": 0.76,  # rung 2b's compute at a 2 ms pace
    "c1_ms": 0.054,
    "runs": {"window_code": (2.33, 0.1154, 3.93, 4.13), "window_mineral": (4.597, 0.0098, 2.08, 6.05)},
}  # fmt: skip


def layer_ms(loads, remote, split: bool = True):
    """Each layer visit's wait: the local loads and the member's turn overlap."""
    w = WINDOW
    local = (w["ms_a_load"] if split else w["ms_a_load_alone"]) * loads
    turn = np.where(
        remote > 0, w["wire_ms"] + w["c0_ms"] + w["c1_ms"] * np.asarray(remote, float), 0.0
    )
    return np.maximum(local, turn)


def token_ms(rep: P.Replay, layers: int, split: bool) -> float:
    return WINDOW["t0_ms"] + layers * float(layer_ms(rep.loads, rep.remote, split).mean())


def score(job) -> dict:
    """One text under one placement (None: no member)."""
    path, held = job
    log = P.read_log(path)
    rep = P.simulate(log, SLOTS, remote=held, ram_slots=RAM_SLOTS)
    return {
        "text": Path(path).stem, "tokens": log.n_tokens, "loads": int(rep.loads.sum()),
        "loads a visit": float(rep.loads.mean()), "served a visit": float(rep.remote.mean()),
        "none": float((rep.remote == 0).mean()),
        "tok/s": 1000 / token_ms(rep, len(log.layers), held is not None),
    }  # fmt: skip


def misses(path: Path) -> dict:
    """{block: card misses a token of each expert} without a member: what a placement is ranked on."""
    log = P.read_log(path)
    return P.rank_counts([log], SLOTS, "misses", [(0, log.n_tokens)])


def held_of(path: Path) -> dict:
    layers = json.loads(path.read_text())["members"][0]["layers"]
    return {int(b): ids for b, ids in layers.items()}


def pooled(tables: dict, names: list, blocks) -> dict:
    """{block: score}. Every group weighs the same, and within it every text: a long text is not the workload."""
    groups: dict = {}
    for n in names:
        groups.setdefault(GROUPS[n], []).append(n)
    return {
        b: sum(np.mean([tables[n][b] for n in ns], axis=0) for ns in groups.values())
        for b in blocks
    }


def rank(tables, names, cost, allocation="uneven", budget=BUDGET) -> dict:
    return P.choose(pooled(tables, names, cost), cost, budget, allocation)


def available(logs: Path) -> list:
    return [n for n in GROUPS if (logs / f"{n}.routing").exists()]


def cmd_check(a) -> None:
    held = held_of(a.placement[0])
    for name, (served, none, loads, tps) in WINDOW["runs"].items():
        if name not in available(a.logs):
            continue
        r = score((a.logs / f"{name}.routing", held))
        print(
            f"{name}: experts a visit {r['served a visit']:.3f} (the rig counted {served}), asking none {r['none']:.4f} ({none}), "
            f"local loads a visit {r['loads a visit']:.2f} ({loads}), tok/s {r['tok/s']:.2f} ({tps})"
        )


def cmd_across(a) -> None:
    model = P.read_model(a.model)
    cost = model.expert_bytes()
    names = available(a.logs)
    paths = {n: a.logs / f"{n}.routing" for n in names}
    old = held_of(a.placement[0])
    with ProcessPoolExecutor(a.workers) as pool:
        tables = dict(zip(names, pool.map(misses, paths.values())))
        rankable = [n for n in names if n not in TESTS]
        jobs, keys = [], []
        for n in names:
            others = [m for m in rankable if GROUPS[m] != GROUPS[n]]
            turns = [m for m in others if GROUPS[m] in MISSION]
            own = [m for m in names if GROUPS[m] == GROUPS[n]]
            for arm, held in (
                ("alone", None),
                ("old", old),
                ("held out", rank(tables, others, cost, "uneven")),
                ("held out, even", rank(tables, others, cost, "even")),
                ("turns only", rank(tables, turns, cost, "uneven")),
                ("own", rank(tables, own, cost, "uneven")),
            ):
                jobs.append((paths[n], held))
                keys.append((n, arm))
        got = dict(zip(keys, pool.map(score, jobs)))
    rows = []
    arms = ("old", "held out", "held out, even", "turns only", "own")
    for n in names:
        base = got[(n, "alone")]
        row = {"text": n, "group": GROUPS[n], "tokens": base["tokens"], "alone": base}
        for arm in arms:
            g = got[(n, arm)]
            row[arm] = {**g, "saved": 1 - g["loads"] / base["loads"]}
        rows.append(row)
    print("| text | group | tokens | loads a visit, alone | saved: old | held out | held out, even | turns only | own | tok/s: alone | old | held out | own |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        saved = " | ".join(f"{100 * r[arm]['saved']:.1f} %" for arm in arms)
        speed = " | ".join(f"{r[arm]['tok/s']:.2f}" for arm in ("alone", "old", "held out", "own"))  # fmt: skip
        print(f"| {r['text']} | {r['group']} | {r['tokens']} | {r['alone']['loads a visit']:.2f} | {saved} | {speed} |")  # fmt: skip
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    means = {arm: np.mean([np.mean([r[arm]["saved"] for r in rs]) for rs in by_group.values()]) for arm in arms}  # fmt: skip
    print("mean over the groups: " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in means.items()))  # fmt: skip
    a.out.write_text(json.dumps(rows, indent=1) + "\n")


def cmd_place(a) -> None:
    """The placement file: ranked on every group that may be."""
    model = P.read_model(a.model)
    fp = P.fingerprint(model)
    cost = model.expert_bytes()
    names = [n for n in available(a.logs) if n not in TESTS]
    with ProcessPoolExecutor(a.workers) as pool:
        tables = dict(zip(names, pool.map(misses, [a.logs / f"{n}.routing" for n in names])))  # fmt: skip
    counts = pooled(tables, names, cost)
    groups = len({GROUPS[n] for n in names})
    chosen = P.choose(counts, cost, BUDGET, a.allocation)
    doc = P.document(
        model, fp, chosen, cost, BUDGET,
        {
            "tool": "dev/moe_stream/split/rung1d.py",
            "policy": "misses", "allocation": a.allocation, "slots": SLOTS,
            "weights": "every group the same, every text of a group the same",
            "logs": [{"text": n, "group": GROUPS[n], "sha256": P.file_sha256(a.logs / f"{n}.routing")} for n in names],
        },
        {b: c / groups for b, c in counts.items()},
    )  # fmt: skip
    a.out.write_text(P.dumps(doc))
    print(f"{a.out}: {doc['hash']}, {doc['budget']['experts']} experts")


def cmd_predict(a) -> None:
    names = [n for n in available(a.logs) if not a.texts or n in a.texts.split(",")]
    for n in names:
        path = a.logs / f"{n}.routing"
        line = [f"alone {score((path, None))['tok/s']:.2f}"]
        for p in a.placement:
            r = score((path, held_of(p)))
            line.append(f"{p.stem}: {r['tok/s']:.2f} tok/s, {r['served a visit']:.2f} experts a visit, {100 * r['none']:.1f} % none, {r['loads a visit']:.2f} loads")  # fmt: skip
        print(f"{n}: " + "; ".join(line))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("check", "across", "place", "predict"))
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--placement", type=Path, action="append", default=[])
    ap.add_argument("--allocation", choices=("even", "uneven"), default="uneven")
    ap.add_argument("--texts", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    {"check": cmd_check, "across": cmd_across, "place": cmd_place, "predict": cmd_predict}[a.what](a)  # fmt: skip


if __name__ == "__main__":
    main()
