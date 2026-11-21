#!/usr/bin/env python3
"""The diff row on two-phase samples under flat levels: how far the choice of partner moves the balance away from the
common elements (PROCEDURE §31k; the operator, 2026-11-20: "Flat rows training the diff seems like the best potential
extension for this mission. sticking with singles and doubles like the rest of the corpus ... I know the balance is
not fully controlable, but can we bias away from the common elements at any significant rate?").

A two-phase sample A + B with A named first: A's elements leave the line, and the diff puts back the ones B, still in
the block, also holds. So every element of A is one decision (put back or not) and the put-back elements are A's and
B's shared ones. Flat levels fix how often each mineral is A and is B; what is free is who is paired with whom.

  ./.venv/bin/python diff_pairing.py            # the pool's table: random partners against steered ones
"""

from __future__ import annotations

import argparse
import collections
import random

COMMON = ("O", "H", "Si", "Ca", "Al")  # held by a fifth of the pool's minerals or more (element_removal.SPARES)
SHOWN = ("O", "H", "Si", "Ca", "Al", "S", "Fe", "Na", "P", "Cu", "Mg", "As", "Pb", "C", "K", "Te", "Nb", "Hg")
SCHEMES = (("random partners", 0.0, 1.0), ("steered a little", 0.2, 1.0), ("steered", 1.0, 3.0), ("steered hard", 4.0, 8.0))


def draw(elements: dict, q: int, lam: float = 0.0, gam: float = 1.0, seed: int = 1) -> list[tuple[str, str]]:
    """[(A, B)]: every mineral A `q` times and B `q` times (B's quota drawn down as it is used). A partner's weight:
    1 + lam x the sum of 1 / share-of-the-pool over the elements outside COMMON the two share (a rarer shared element
    counts more), times gam for each COMMON element of A that B lacks. lam 0 and gam 1 are random partners."""
    names = sorted(elements)
    f = collections.Counter(e for m in names for e in elements[m])
    rng = random.Random(seed)
    quota = dict.fromkeys(names, q)
    order = [m for m in names for _ in range(q)]
    rng.shuffle(order)
    rows = []
    for a in order:
        cand = [b for b in names if quota[b] > 0 and b != a]
        if not cand:
            continue
        w = [(1 + lam * sum(len(names) / f[e] for e in elements[a] & elements[b] if e not in COMMON)) * gam ** sum(e in COMMON and e not in elements[b] for e in elements[a]) * quota[b]
             for b in cand]  # fmt: skip
        b = rng.choices(cand, w)[0]
        quota[b] -= 1
        rows.append((a, b))
    return rows


def balance(rows: list[tuple[str, str]], elements: dict) -> dict:
    """What the pairs train: the elements put back a row; the shares of the put-back elements that are O, H, the other
    COMMON ones and the rest; the rows that put back nothing and only COMMON ones; for each element how often it is
    asked (A holds it) and put back (B holds it too); the distinct pairs."""
    asked, back = collections.Counter(), collections.Counter()
    none = only = 0
    for a, b in rows:
        shared = elements[a] & elements[b]
        asked.update(elements[a])
        back.update(shared)
        none += not shared
        only += bool(shared) and shared <= set(COMMON)
    total = sum(back.values())
    share = lambda els: sum(back[e] for e in els) / total if total else 0.0  # noqa: E731
    rest = [e for e in asked if e not in COMMON]
    rates = sorted(back[e] / asked[e] for e in rest)
    return {"rows": len(rows), "back_a_row": total / len(rows), "O": share(["O"]), "H": share(["H"]), "other_common": share(COMMON[2:]), "rest": share(rest),
            "none": none / len(rows), "only_common": only / len(rows), "rate": {e: back[e] / asked[e] for e in asked}, "asked": dict(asked),
            "rest_median": rates[len(rates) // 2] if rates else None, "distinct": len(set(rows)) / len(rows)}  # fmt: skip


def table(elements: dict, q: int = 12) -> str:
    out = ["| partners | put back a row | of the put-back elements: O | H | Si Ca Al | the other elements | rows that put back only common ones | nothing | distinct pairs | put back when asked: "
           + " | ".join(SHOWN) + " | the other elements' median |", "|---|---|---|---|---|---|---|---|---|" + "---|" * (len(SHOWN) + 1)]  # fmt: skip
    for name, lam, gam in SCHEMES:
        b = balance(draw(elements, q, lam, gam), elements)
        p = lambda x: f"{100 * x:.0f}"  # noqa: E731
        out.append(f"| {name} | {b['back_a_row']:.2f} | {p(b['O'])} | {p(b['H'])} | {p(b['other_common'])} | {p(b['rest'])} | {p(b['only_common'])} | {p(b['none'])} | {p(b['distinct'])} | "
                   + " | ".join(p(b["rate"].get(e, 0)) for e in SHOWN) + f" | {p(b['rest_median'])} |")  # fmt: skip
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", type=int, default=12, help="times a mineral is A and is B")
    a = ap.parse_args()
    import chain_scaling as CS
    import probe_steps as ps

    by = CS.pool_and_tuples(CS.SEED, 2)[1]
    print(table({m: frozenset(ps.cx.record_elements(by[m]).split()) for m in by}, a.q))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
