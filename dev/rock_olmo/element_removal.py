#!/usr/bin/env python3
"""Does removing a named mineral's elements from the line doom the end of the chain? (PROCEDURE §31i; the operator,
2026-11-20: "How often does the element removal remove an element still in the chain? I am wondering if the auto
removal is partly dooming the end of the chain.")

After each name the fresh chain asks the next on the remainder with the read's elements the names so far do not
explain (probe_xml7.drive_assign, REMAINDER_ELEMENTS "left"; the corpus's remainder rows carry the same line). The
subtraction takes every element of a named mineral -- also the ones a mineral still to be named shares (oxygen above
all), and the elements of a name that is no mineral of the sample.

  A  by design     (no model) the gold names removed in order, the true elements: how much of the left minerals'
                   elements the line still holds
  B  in the chain  (the fresh chains on file) the line each later ask had, rebuilt from the chain's read and its names
                   with each name's elements from the records: the elements of minerals still unfound that are
                   missing, by what took them -- a right name that shares them, a wrong name, or the read itself
  E1 the line swapped on the gold-fed cleared asks (--run-lines, bf16 greedy): as trained (`left`, on file), the
                   elements of the minerals still in the block (`true`), the whole sample's (`whole`), none (the Raman
                   only rows on file)
  E2 the chain on its own with nothing removed: chain_scaling.py --run --remainder-elements read (Q8) against the
                   chains on file

  ./.venv/bin/python element_removal.py --run-lines --line true --model p31g-c7-xml10-r61-s2a --label p31g-s2a --device cuda:0
  ./.venv/bin/python chain_scaling.py --run --remainder-elements read --ns 3,5,7 --cap "8 a phase" --tuples 100 --form libs \\
      --rows bench/xml10/element_chain_read_p31g-s2a.libs.jsonl ...
  ./.venv/bin/python element_removal.py --out bench/xml10/report_element_removal.md
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import abundance_order as AO
import chain_scaling as CS
import multi_rows as MR

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = CS.B10
NS, TUPLES, CAP = (3, 5, 7), 100, CS.CAPS[1]
# E4: the elements a removal spares. The pool's elements by the share of its 1,666 minerals that hold them: O 92 %, H 64, Si 31, Ca 26, Al 22 (then S and Fe 19).
SPARES = {"spare_O": ("O",), "spare_OH": ("O", "H"), "spare_common": ("O", "H", "Si", "Ca", "Al")}  # held by 90 % and more / half and more / a fifth and more
SPARE_FLOOR = {"spare_O": 0.90, "spare_OH": 0.50, "spare_common": 0.20}
# §31j: the oracle line as a predicted diff would write it -- wrong, element by element, at a share of the errors of the
# one bands -> elements row ever trained (xml7's b2e on p28d; RATES written by --rates from its answers on file).
DIFFS = {"diff_100": 1.0, "diff_50": 0.5, "diff_25": 0.25}  # the diff writes the whole line (in place of the removal)
BACKS = {"back_100": 1.0, "back_50": 0.5, "back_25": 0.25}  # the line as run stays and the diff only puts back elements the names took (beside the removal)
RATES = os.path.join(HERE, "bench", "xml7", "b2e_element_rates.json")
B2E_ROWS = [os.path.join(HERE, "bench", "xml7", f"shapes_p28d-s2a_s{s}.jsonl") for s in (1, 2, 3)]
B2E_CONDS, MIN_SUPPORT = ("single", "real", "modality", "impsingle"), 30  # the single-phase sets; under MIN_SUPPORT samples either way: the pooled rate
LINES = ("true", "whole", *SPARES, *DIFFS, *BACKS)  # the swapped lines run here; "left" and none are on file
MODELS = AO.MODELS
DIFF_MODELS = [("r64, held end", "p31j-s2", "p31j-c7-xml11-r64-s2"), ("r64", "p31j-s2a", "p31j-c7-xml11-r64-s2a"),
               ("r66, held end", "p31l-s2", "p31l-c7-xml11-r66-s2"), ("r66", "p31l-s2a", "p31l-c7-xml11-r66-s2a")]  # the models that train the diff row
EXPOSURE_MODEL = ("r64", "p31j-s2a")  # section I reads the diff against r64's own corpus (bench/xml10/diff_train_decisions.json)
B9 = os.path.join(HERE, "bench", "xml9")
DECISIONS = os.path.join(B10, "diff_train_decisions.json")  # section I: by element, how often the corpus's diff rows put it back and how often not (--decisions)
DIFF_CORPUS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2a11j/docs/xml_fim.jsonl")
PLAN = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2a10g_plan.json")  # r61's pairings a mineral
STANDARD = (("the diff declared, as the whole line", "-diff"), ("the diff asked fresh, as the whole line", "-fresh"), ("the diff beside the removal", "-beside"))  # the mf2 chains' label suffixes


# ── pure (tested) ────────────────────────────────────────────────────
def els(text: str | None) -> set:
    return set((text or "").split())


def line_after(read: set, removed: list[set]) -> set:
    """The remainder's line: the read's elements none of the removed minerals holds."""
    return read - set().union(*removed) if removed else set(read)


def design_step(line: set, left: list[set]) -> dict:
    """One ask against the minerals still left (their element sets, the next first): whether an element of a left
    mineral is missing from the line, the share of their elements it keeps, the share of the next mineral's it keeps,
    whether the next has none of its elements in it, whether the line is empty."""
    need = set().union(*left)
    return {"lost": bool(need - line), "kept": len(need & line) / len(need), "next_kept": len(left[0] & line) / len(left[0]), "next_none": not (left[0] & line), "empty": not line}


def chain_steps(read: set, names: list[str], gold: dict, name_els, hit) -> list[dict]:
    """The asks a chain made after its first name, with what the line lacked. `gold` = {mineral: its elements} for the
    sample, `name_els(name)` the elements removed for a name (None: nothing known, nothing removed). Each step k >= 1
    (k names given) with a mineral still unfound: the line, the elements of unfound minerals missing from it and what
    took each -- `read` (never in the chain's read), `shared` (a right name holds it), `wrong` (only names of no
    mineral of the sample hold it) -- and the unfound minerals with none of their elements in the line."""
    out = []
    for k in range(1, len(names) + 1):
        given = names[:k]
        found = [m for m in gold if any(hit(a, m) for a in given)]
        unfound = [m for m in gold if m not in found]
        if not unfound:
            continue
        right = set().union(*(gold[m] for m in found)) if found else set()
        wrong = set().union(*((name_els(a) or set()) for a in given if not any(hit(a, m) for m in gold)))
        line = read - right - wrong
        need = set().union(*(gold[m] for m in unfound))
        missing = need - line
        cause = {e: "read" if e not in read else "shared" if e in right else "wrong" for e in missing}
        out.append({"k": k, "line": len(line), "need": len(need), "missing": len(missing), **{c: sum(v == c for v in cause.values()) for c in ("read", "shared", "wrong")},
                    "unfound": len(unfound), "none_left": sum(not (gold[m] & line) for m in unfound), "empty": not line})  # fmt: skip
    return out


def summarise_steps(steps: list[dict]) -> dict:
    n = len(steps)
    if not n:
        return {"steps": 0}
    need, unf = sum(s["need"] for s in steps), sum(s["unfound"] for s in steps)
    return {"steps": n, "any": sum(s["missing"] > 0 for s in steps) / n, "kept": 1 - sum(s["missing"] for s in steps) / need,
            **{c: sum(s[c] for s in steps) / need for c in ("read", "shared", "wrong")}, "by_wrong": sum(s["wrong"] > 0 for s in steps) / n,
            "none_left": sum(s["none_left"] for s in steps) / unf, "empty": sum(s["empty"] for s in steps) / n}  # fmt: skip


def b2e_rates(rows: list[dict], min_support: int = MIN_SUPPORT) -> dict:
    """From bands -> elements answers ({"gold", "out"} element strings): for each element its recall (written when the
    sample holds it) and its false-positive rate (written when it does not), and the same pooled over every element;
    an element seen under `min_support` times on either side takes the pooled rate there."""
    held, hit_, absent, fp = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    every = sorted({e for r in rows for e in els(r["gold"]) | els(r["out"])})
    for r in rows:
        g, o = els(r["gold"]), els(r["out"])
        for e in every:
            if e in g:
                held[e] += 1
                hit_[e] += e in o
            else:
                absent[e] += 1
                fp[e] += e in o
    pooled = [sum(hit_.values()) / max(1, sum(held.values())), sum(fp.values()) / max(1, sum(absent.values()))]
    return {"pooled": pooled, "rows": len(rows),
            "elements": {e: [hit_[e] / held[e] if held[e] >= min_support else pooled[0], fp[e] / absent[e] if absent[e] >= min_support else pooled[1], held[e], absent[e]] for e in every}}  # fmt: skip


def noisy_line(candidates: set, needed: set, rates: dict, scale: float, key: str, keep: set | frozenset = frozenset()) -> set:
    """The line a diff of some quality writes: of `candidates` (the read's elements) each one still needed is kept
    unless missed, each one not needed is written by mistake, at `scale` times the element's miss and false-positive
    rates (`rates` as b2e_rates gives them); scale 0 is the oracle. The elements of `keep` (the line as the removal
    leaves it) are on the line whatever the diff says: it then judges only what the names took. Deterministic in
    (key, element)."""
    import random

    out = set(keep) & set(candidates)
    for e in sorted(set(candidates) - set(keep)):
        recall, fp = (rates["elements"].get(e) or rates["pooled"])[:2]
        u = random.Random(f"diff|{key}|{e}").random()
        if (u >= scale * (1 - recall)) if e in needed else (u < scale * fp):
            out.add(e)
    return out


def line_hook(scale: float, keep_left: bool = False):
    """probe_xml7.LINE_HOOK for the chain: the noisy line at `scale` (the key carries the scale: each level its own
    draws); `keep_left`: the line as run stays whole and the diff only puts back."""
    rates = json.load(open(RATES))
    return lambda read, needed, key, left: noisy_line(read, needed, rates, scale, f"{scale}|{key}", left if keep_left else frozenset())


def line_state(line: str | None, stop: str, second: set) -> str | None:
    """A two-phase chain's line for its second name against the second mineral's elements: "stop" (the diff ended the
    chain), "exact", "misses" (an element of the second mineral is not on it, whatever else is) or "extra" (every
    element of the second and one it lacks); None when the chain made no such line."""
    if line is None:
        return None
    if line == stop:
        return "stop"
    got = els(line)
    return "exact" if got == second else "misses" if second - got else "extra"


def shared_class(first: set, second: set) -> str:
    """What the two minerals of a pair share, as the removal sees it: nothing, oxygen alone, oxygen and hydrogen, or
    an element past those."""
    both = first & second
    return "no element" if not both else "only O" if both == {"O"} else "O and H only" if both <= {"O", "H"} else "a further element"


def standard_lines(rows: dict, base: dict, rec, hit, stop: str) -> dict:
    """The standard two-phase chains of one line mode ({key: row}) against the same model's chains as run on the same
    samples (`base`): every phase named in each; the chains by their line's state (line_state; over the chains whose
    first name is a mineral of the sample) with the share of each that named every phase; the same by what the pair
    shares; the elements of the second mineral the line lacks, by whether the first holds them ("shared") or not ("own"); and
    the chains as run named whole that this mode lost, by how they ended ("stop": the diff's stop after one name;
    "named": a second name given)."""
    out = {"n": 0, "every": 0, "base": 0, "off": 0, "state": collections.defaultdict(lambda: [0, 0]), "shared": collections.defaultdict(lambda: [0, 0, 0]),
           "missed": collections.Counter(), "lost": collections.Counter(), "won": 0}  # fmt: skip
    for k, r in rows.items():
        b = base.get(k)
        if b is None or b["gold"] != r["gold"]:
            continue
        out["n"] += 1
        out["every"] += bool(r["model_every"])
        out["base"] += bool(b["model_every"])
        names = r.get("model_names") or []
        if b["model_every"] and not r["model_every"]:
            out["lost"]["stop" if r.get("diff_stop") and len(names) == 1 else "named" if len(names) >= 2 else "other"] += 1
        out["won"] += bool(r["model_every"] and not b["model_every"])
        first = next((g for g in r["gold"] if names and hit(names[0], g)), None)
        e1, e2 = (rec(first), rec(next(g for g in r["gold"] if g != first))) if first else (None, None)
        if e1 is None or e2 is None:
            out["off"] += 1
            continue
        c = out["shared"][shared_class(e1, e2)]
        c[0] += 1
        c[1] += bool(r["model_every"])
        c[2] += bool(b["model_every"])
        state = line_state((r.get("lines") or [None])[0], stop, e2)
        if state is None:
            continue
        out["state"][state][0] += 1
        out["state"][state][1] += bool(r["model_every"])
        if state in ("misses", "extra", "exact"):
            for e in e2 - els(r["lines"][0]):
                out["missed"]["shared" if e in e1 else "own"] += 1
    return out


def paired(a: dict, b: dict) -> tuple | None:
    """The mean of b - a over the keys both hold, with its 95 % interval (normal): (mean, low, high, pairs)."""
    d = [b[k] - a[k] for k in a if k in b]
    if len(d) < 2:
        return None
    m = sum(d) / len(d)
    sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
    h = 1.96 * sd / len(d) ** 0.5
    return m, m - h, m + h, len(d)


def train_decisions(rows, rec) -> dict:
    """The corpus's diff rows ({"phases": [named, left], "prompt", "completion"}) as decisions: for each element of
    the named mineral on the row's line, whether the answer puts it back ("held": the left mineral shares it) or not
    ("gone") -- counted by element. A row whose named mineral has no record is left out."""
    held, gone, n = collections.Counter(), collections.Counter(), 0
    for r in rows:
        first = rec(r["phases"][0])
        if first is None:
            continue
        n += 1
        line, answer = els(r["prompt"].split("<elements>")[1].split("</elements>")[0]), els(r["completion"])
        for e in first & line:
            (held if e in answer else gone)[e] += 1
    return {"rows": n, "held": dict(held), "gone": dict(gone)}


def exposure_groups(held: dict) -> tuple:
    """The elements by how often the corpus put them back: oxygen, hydrogen, the three other common ones, and the
    rest by their count -- (name, test on the element)."""
    n = lambda e: held.get(e, 0)  # noqa: E731
    return (("O", lambda e: e == "O"), ("H", lambda e: e == "H"), ("Si Ca Al", lambda e: e in ("Si", "Ca", "Al")),
            ("the other elements put back 1,000 times and more", lambda e: e not in COMMON and n(e) >= 1000),
            ("put back 300 – 999 times", lambda e: e not in COMMON and 300 <= n(e) < 1000), ("put back under 300 times", lambda e: e not in COMMON and n(e) < 300))  # fmt: skip


def group_rates(rows: list[dict], test) -> dict:
    """Scored diff answers (score_diff's fields) over the elements a test keeps: the decisions where the block holds
    the element and how many were put back, where it does not and how many were put back all the same."""
    return {"elements": sorted({e for r in rows for e in (*r["held"], *r["gone"]) if test(e)}),
            "held": sum(test(e) for r in rows for e in r["held"]), "back": sum(test(e) for r in rows for e in r["back"]),
            "gone": sum(test(e) for r in rows for e in r["gone"]), "false": sum(test(e) for r in rows for e in r["false"])}  # fmt: skip


def share_ci(k: int, n: int) -> str:
    """k of n as a percentage with its 95 % half-width (normal) and the counts; a dash when nothing was asked."""
    if not n:
        return "–"
    x = k / n
    return f"{100 * x:.1f} ± {100 * 1.96 * (x * (1 - x) / n) ** 0.5:.1f} ({k} / {n})"


def versus(a: dict, b: dict, f) -> tuple | None:
    """Two models on the same items ({key: row} each): f's mean over the items both hold for each, and b - a paired:
    (mean a, mean b, the difference, low, high, items)."""
    keys = [k for k in a if k in b]
    d = paired({k: f(a[k]) for k in keys}, {k: f(b[k]) for k in keys})
    return (sum(f(a[k]) for k in keys) / len(keys), sum(f(b[k]) for k in keys) / len(keys), *d) if d else None


def versus_cells(v: tuple | None, scale: float = 100.0) -> str:
    """A versus() result as three table cells: a | b | b - a (its interval)."""
    return "– | – | –" if v is None else f"{scale * v[0]:.1f} | {scale * v[1]:.1f} | {scale * v[2]:+.1f} ({scale * v[3]:+.1f} … {scale * v[4]:+.1f})"


# ── the rows ─────────────────────────────────────────────────────────
def samples(n_tuples: int = TUPLES, ns=NS):
    """[(t, n, the LIBS sample, its gold names)] of the registered tuples at the probe's shares."""
    import probe_xml7 as p7

    p7.FORMAT = "xml8"
    ts, by, peaks, _ = CS.pool_and_tuples(CS.SEED, n_tuples)
    return [(t, n, s, p7.gold_order(s)) for t, tup in enumerate(ts) for n in ns for s in [CS.mix_sample(tup[:n], by, peaks, CAP, "libs")]], ts, by, peaks


def design() -> dict:
    """{(n, minerals left): [design_step]} over the cleared asks multi_rows builds (the gold names removed in order)."""
    out = collections.defaultdict(list)
    for _, n, s, names in samples()[0]:
        el = {m: els(e) for m, e in s.phases}
        for j in range(1, n):
            keep, still = MR.remainder_keep(s, names, j)
            if len(keep) >= MR.MIN_BANDS and still:
                out[(n, len(still))].append(design_step(els(MR.elements_left(s, names[:j])), [el[m] for m in still]))
    return out


def line_rows(line: str, n_tuples: int = TUPLES, ns=NS) -> list[dict]:
    """The cleared asks (multi_rows' remainder rows, with LIBS) with the elements line swapped: `true` = the elements
    of the minerals still in the block, `whole` = the whole sample's line, `spare_*` = the line as trained plus the
    spared elements the sample holds (what a removal that never takes them leaves). Each with the line as trained
    beside it."""
    import probe_xml7 as p7

    rows = []
    rates = json.load(open(RATES)) if line in DIFFS or line in BACKS else None
    for t, n, s, names in samples(n_tuples, ns)[0]:
        el = dict(s.phases)
        for j in range(1, n):
            keep, still = MR.remainder_keep(s, names, j)
            if len(keep) < MR.MIN_BANDS or not still:
                continue
            if line == "true":
                text = " ".join(sorted(set().union(*(els(el[m]) for m in still))))
            elif line in SPARES:
                text = " ".join(sorted(els(MR.elements_left(s, names[:j])) | (set(SPARES[line]) & els(p7.x4.elements_of(s)))))
            elif line in DIFFS or line in BACKS:  # the whole sample's elements stand for a right read; needed = the left minerals' own
                scale, stays = (DIFFS[line], frozenset()) if line in DIFFS else (BACKS[line], els(MR.elements_left(s, names[:j])))
                text = " ".join(sorted(noisy_line(els(p7.x4.elements_of(s)), set().union(*(els(el[m]) for m in still)), rates, scale, f"{scale}|{t}|{n}|{j}", stays)))
            else:
                text = p7.x4.elements_of(s)
            rows.append({"t": t, "n": n, "form": "libs", "cat": "remainder", "k": j, "phases": names[:j] + still, "declared": names[:j], "stop_due": False, "left": len(still),
                         "n_bands": len(keep), "line": line, "line_text": text, "line_left": MR.elements_left(s, names[:j]),
                         "prompt": p7.slot_prompt8(p7.remainder_sample(s, keep), [], text or None)})  # fmt: skip
    return rows


# ── the diff row itself (xml11, §31k): asked on gold names ────────────
DIFF_NS = (1, 2, 3, 5, 7)


def diff_asks(n_tuples: int = TUPLES, ns=DIFF_NS, fresh: bool = False) -> list[dict]:
    """The diff row asked on the probe's samples with the gold names: after the first j minerals (1 <= j < n) on the
    bands they leave -- the answer the elements the minerals still in the block hold -- and after all n on what an
    under-claiming assignment leaves (corpus_diff.stragglers) -- the answer the stop. Sizes one and two are the
    corpus's own (their pairs held out of it); three and more are past it. Declared (the default): every name so far
    beside the whole read. `fresh`: the cleared, asked-fresh form -- the LAST name alone beside the line that name was
    asked with (the elements of the minerals from it on), the row's own shape at every step; at j = 1 the two are one."""
    import random

    import corpus_diff as D
    import probe_xml7 as p7

    rows = []
    for t, n, s, names in samples(n_tuples, ns)[0]:
        el, whole = dict(s.phases), p7.x4.elements_of(s)
        line = lambda j: " ".join(sorted(set().union(*(els(el[m]) for m in names[j - 1 :])))) if fresh else whole  # noqa: E731
        said = lambda j: names[j - 1 : j] if fresh else names[:j]  # noqa: E731
        base = {"t": t, "n": n, "form": "libs", "ask": "fresh" if fresh else "declared"}
        for j in range(1, n):
            keep, still = MR.remainder_keep(s, names, j)
            if len(keep) < MR.MIN_BANDS or not still:
                continue
            held = set(keep)
            rows.append({**base, "read": line(j), "j": j, "kind": "back", "left": len(still), "taken": " ".join(sorted(set().union(*(els(el[m]) for m in said(j))))),
                         "truth": " ".join(sorted(set().union(*(els(el[m]) for m in still)))),
                         "prompt": p7.diff_prompt(s, said(j), [x for x in s.bands if x[0] in held], line(j))})  # fmt: skip
        block = D.stragglers(s, random.Random(f"diff-probe|{t}|{n}"))
        if len(block) >= 2:
            rows.append({**base, "read": line(n), "j": n, "kind": "done", "left": 0, "taken": line(n), "truth": p7.STOP, "prompt": p7.diff_prompt(s, said(n), block, line(n))})
    return rows


def score_diff(answer: str | None, row: dict, stop: str) -> dict:
    """One diff answer against its row: exact; the stop said; and by element of the line -- of the ones the names
    took (they hold them), put back when the block holds them (`back` of `held`) and when it does not (`false` of
    `gone`); of the ones no name took, kept (`kept` of `own`)."""
    truth = set() if row["truth"] == stop else els(row["truth"])
    wrote = set() if answer in (stop, None) else els(answer)
    taken, read = els(row["taken"]), els(row["read"])
    held, gone, own = taken & truth, (taken & read) - truth, truth - taken
    return {"exact": (answer == stop) if row["truth"] == stop else (answer not in (stop, None) and wrote == truth), "stop": answer == stop,
            "held": sorted(held), "back": sorted(held & wrote), "gone": sorted(gone), "false": sorted(gone & wrote), "own": len(own), "kept": len(own & wrote)}  # fmt: skip


def diff_path(label: str, fresh: bool = False) -> str:
    return os.path.join(B10, f"element_diff{'_fresh' if fresh else ''}_{label}.libs.jsonl")


def run_diff(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    rows = diff_asks(args.tuples, fresh=args.fresh)
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    greedy = sampler.greedy([r["prompt"] for r in rows], p7.MAX_NEW["diff"], args.batch)
    out = args.rows or diff_path(args.label, args.fresh)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g in zip(rows, greedy):
            a = p7.parse_left(g, r["read"])
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "prompt"}, "answer": a, **score_diff(a, r, p7.STOP), "model": args.label, "backend": "bf16"}, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{len(rows)} diff asks -> {out}", flush=True)
    return 0


def diff_table(rows: list[dict], rates: dict) -> list[str]:
    """The diff row by sample size and minerals left: the line exact, the stop said, the taken elements put back when
    held and when gone, the untaken ones kept -- beside what the old bands -> elements row's rates give on the same
    decisions, halved (§31j's bar)."""
    out = ["| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | "
           "the bar (half its false positives) | the elements no name took kept |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    cell: dict = collections.defaultdict(list)
    for r in rows:
        cell[(r["n"], min(r["left"], 4))].append(r)
    rate = lambda e, i: (rates["elements"].get(e) or rates["pooled"])[i]  # noqa: E731
    for (n, left), v in sorted(cell.items(), key=lambda x: (x[0][0], -x[0][1])):
        held, gone = [e for r in v for e in r["held"]], [e for r in v for e in r["gone"]]
        back, false = sum(len(r["back"]) for r in v), sum(len(r["false"]) for r in v)
        own = sum(r["own"] for r in v)
        bar_back = 1 - 0.5 * sum(1 - rate(e, 0) for e in held) / len(held) if held else None
        bar_false = 0.5 * sum(rate(e, 1) for e in gone) / len(gone) if gone else None
        out.append(f"| {n} | {'4+' if left == 4 else left if left else 'none: the stop is due'} | {len(v)} | {pct(AO.mean([r['exact'] for r in v]))} | {pct(AO.mean([r['stop'] for r in v]))} | "
                   f"{pct(back / len(held) if held else None)} ({len(held)}) | {pct(bar_back)} | {pct(false / len(gone) if gone else None)} ({len(gone)}) | {pct(bar_false)} | "
                   f"{pct(sum(r['kept'] for r in v) / own if own else None)} |")  # fmt: skip
    return out


COMMON = ("O", "H", "Si", "Ca", "Al")


def diff_standing(rows: list[dict], rates: dict, only=None) -> dict | None:
    """Where a set of diff answers stands between the old bands -> elements row and gold, on the same decisions: the
    put-back when the block holds the element (the model's, and what the old row's per-element recall gives over those
    decisions) and when it does not (the model's and the old row's false positives), and the model's errors as a share
    of the old row's -- 1.0 the old row, 0.5 §31j's bar, 0 gold. `only`: a test on the element (a subset of them)."""
    rate = lambda e, i: (rates["elements"].get(e) or rates["pooled"])[i]  # noqa: E731
    keep = only or (lambda e: True)
    held = [e for r in rows for e in r["held"] if keep(e)]
    gone = [e for r in rows for e in r["gone"] if keep(e)]
    if not held or not gone:
        return None
    back = sum(sum(keep(e) for e in r["back"]) for r in rows)
    false = sum(sum(keep(e) for e in r["false"]) for r in rows)
    old_miss, old_false = sum(1 - rate(e, 0) for e in held), sum(rate(e, 1) for e in gone)
    return {"held": len(held), "back": back / len(held), "old_back": 1 - old_miss / len(held), "miss_share": (len(held) - back) / old_miss if old_miss else None,
            "gone": len(gone), "false": false / len(gone), "old_false": old_false / len(gone), "false_share": false / old_false if old_false else None}  # fmt: skip


def standing_table(rows: list[dict], rates: dict) -> list[str]:
    """diff_standing by the minerals left in the block, every element and the uncommon ones apart."""
    out = ["| minerals left | elements | decisions (held / not) | put back when held: the model | §28d's row | gold | its misses, % of §28d's | put back when not: the model | §28d's row | gold | "
           "its false put-backs, % of §28d's |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    groups = (("one", lambda r: r["left"] == 1), ("two", lambda r: r["left"] == 2), ("three or more", lambda r: r["left"] >= 3))
    for name, test in groups:
        v = [r for r in rows if r["kind"] == "back" and test(r)]
        for what, only in (("all", None), ("O H Si Ca Al", lambda e: e in COMMON), ("the other 62", lambda e: e not in COMMON)):
            d = diff_standing(v, rates, only)
            if d:
                out.append(f"| {name} | {what} | {d['held']} / {d['gone']} | {pct(d['back'])} | {pct(d['old_back'])} | 100 | {pct(d['miss_share'])} | {pct(d['false'], 1)} | {pct(d['old_false'], 1)} | 0 | "
                           f"{pct(d['false_share'])} |")  # fmt: skip
    return out


def lines_path(line: str, label: str) -> str:
    return os.path.join(B10, f"element_lines_{line}_{label}.libs.jsonl")


def chain_path(mode: str, label: str) -> str:
    return os.path.join(B10, f"element_chain_{mode}_{label}.libs.jsonl")


def run_lines(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    rows = line_rows(args.line, args.tuples)
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    greedy = sampler.greedy([r["prompt"] for r in rows], p7.MAX_NEW["slot"], args.batch)
    out = args.rows or lines_path(args.line, args.label)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g in zip(rows, greedy):
            cls, right = MR.judge(p7.parse_slot(g), r, p7.STOP, p7.hit)
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "prompt"}, "greedy": p7.parse_slot(g), "greedy_class": cls, "greedy_right": right, "model": args.label,
                                 "backend": "bf16"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(rows)} cleared asks with the {args.line} line -> {out}", flush=True)
    return 0


def read_jsonl(p: str) -> list[dict]:
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def on_file(label: str, form: str) -> list[dict]:
    """The §31g checks' cleared asks at the probe's sizes (the line as trained with LIBS; no line Raman only)."""
    rows = MR.unique_rows([json.loads(x) for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{label}.{form}.jsonl"))) for x in open(p)])
    return [r for r in rows if r["cat"] == "remainder" and r["n"] in NS]


# ── the report ───────────────────────────────────────────────────────
def standard_chains(label: str, gold_n: int = 2, sub: str | None = "raman+libs") -> dict:
    """{(seed, place among them): row} of the standard chains on file for a label (mf2, seeds 1 - 3): the two-phase
    ones with LIBS, or another size and set (`sub` None: every set of that size)."""
    out = {}
    for seed in (1, 2, 3):
        rows = [r for r in read_jsonl(os.path.join(B9, f"chain_{label}_mf2_s{seed}.assign_fresh.jsonl")) if r["gold_n"] == gold_n and (sub is None or r["sub"] == sub)]
        out.update({(seed, i): r for i, r in enumerate(rows)})
    return out


def exposure_section(key: str, label: str) -> list[str]:
    """Section I: the diff asked fresh on gold names against exposure -- by element, the count of put-back decisions
    the corpus showed; by mineral, r61's pairings of the mineral left and of the one named, and whether the same
    model names the left mineral on the same cleared block."""
    rows = [r for r in read_jsonl(diff_path(label, True)) if r["kind"] == "back"]
    if not rows or not os.path.exists(DECISIONS):
        return []
    D = json.load(open(DECISIONS))
    span = lambda v: "–" if not v else f"{min(v):,}" if min(v) == max(v) else f"{min(v):,} – {max(v):,}"  # noqa: E731
    out = [f"### {key}: by element, against the put-back decisions the corpus showed ({D['rows']:,} diff rows)", "",
           "| minerals left | elements | how many | put back in training, an element | not put back in training | put back of the times asked in training, % | the test: put back when the block holds it | "
           "when it does not | the first less the second |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    pool = lambda E: round(100 * sum(D["held"].get(e, 0) for e in E) / max(1, sum(D["held"].get(e, 0) + D["gone"].get(e, 0) for e in E)))  # noqa: E731
    for name, test in (("one", lambda r: r["left"] == 1), ("two or more", lambda r: r["left"] >= 2)):
        v = [r for r in rows if test(r)]
        for group, keep in exposure_groups(D["held"]):
            g = group_rates(v, keep)
            if g["held"] + g["gone"]:
                j = f"{100 * (g['back'] / g['held'] - g['false'] / g['gone']):+.0f}" if g["held"] >= 20 and g["gone"] >= 20 else "–"
                out.append(f"| {name} | {group} | {len(g['elements'])} | {span([D['held'].get(e, 0) for e in g['elements']])} | {span([D['gone'].get(e, 0) for e in g['elements']])} | "
                           f"{pool(g['elements'])} | {share_ci(g['back'], g['held'])} | {share_ci(g['false'], g['gone'])} | {j} |")  # fmt: skip
    if os.path.exists(PLAN):
        level = {m: v["level"] for m, v in json.load(open(PLAN))["minerals"].items()}
        S = {(t, n): (s, names) for t, n, s, names in samples(TUPLES, DIFF_NS)[0]}
        named = {(r["t"], r["n"], r["k"]): r["greedy_right"] for r in MR.unique_rows([json.loads(x) for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{label}.libs.jsonl"))) for x in open(p)])
                 if r["cat"] == "remainder"}  # fmt: skip
        band = lambda m: None if m not in level else "under 600" if level[m] < 600 else "600 – 1,499" if level[m] < 1500 else "1,500 and more"  # noqa: E731
        G: dict = collections.defaultdict(list)
        for r in rows:
            if r["left"] != 1 or (r["t"], r["n"]) not in S:
                continue
            s, names = S[(r["t"], r["n"])]
            left = MR.remainder_keep(s, names, r["j"])[1][0]
            G[("the mineral left: r61's pairings", band(left))].append(r)
            G[("the mineral named: r61's pairings", band(names[r["j"] - 1]))].append(r)
            if (r["t"], r["n"], r["j"]) in named:
                G[("the same model's name for the same cleared block", "right" if named[(r["t"], r["n"], r["j"])] else "wrong")].append(r)
        out += ["", f"### {key}: with one mineral left, by the minerals' exposure in the base and by whether the model names the mineral left", "",
                "| split | group | asks | the line exact | put back when the block holds it | when it does not |", "|---|---|---|---|---|---|"]
        order = {"under 600": 0, "600 – 1,499": 1, "1,500 and more": 2, "right": 0, "wrong": 1}
        for (split, group), v in sorted(((k, v) for k, v in G.items() if k[1]), key=lambda x: (x[0][0], order[x[0][1]])):
            out.append(f"| {split} | {group} | {len(v)} | {share_ci(sum(r['exact'] for r in v), len(v))} | {share_ci(sum(len(r['back']) for r in v), sum(len(r['held']) for r in v))} | "
                       f"{share_ci(sum(len(r['false']) for r in v), sum(len(r['gone']) for r in v))} |")  # fmt: skip
    return out + [""]


AS_RUNS = ((("r61", CS.LABEL), ("r64", "p31j-s2a")), (("r61", CS.LABEL), ("r66", "p31l-s2a")), (("r61", CS.LABEL), ("r67", "p31m-s2a")))  # section H: the base and a model read against it, each as run


def as_run_section(old: tuple, new: tuple, hit) -> list[str]:
    """Section H: one model's chain as run against the base's on the same items, paired -- the fresh chain on the probe
    tuples, the standard sets, and the gold-fed rows of the §31g checks."""
    (ok, ol), (nk, nl) = old, new
    out, head = [], f"{ok} | {nk} | {nk} − {ok}"
    rule = "|---|---|---|" + "---|---|---|" * 3
    chain = lambda label, form: {(r["n"], tuple(r["names"])): r for r in read_jsonl(os.path.join(B10, f"chain_scaling_{label}.{form}.jsonl"))  # noqa: E731
                                 if r.get("kind") == "chain" and (r["cap"] == CAP or r["n"] <= 2)}  # fmt: skip
    first = lambda r: float(bool(r["model_names"]) and any(hit(r["model_names"][0], g) for g in r["names"]))  # noqa: E731
    rows = []
    for form, name in (("libs", "with LIBS"), ("raman", "Raman only")):
        a, b = chain(ol, form), chain(nl, form)
        for n in (2, *NS):
            sel = lambda d: {k: r for k, r in d.items() if k[0] == n}  # noqa: E731
            v = [versus(sel(a), sel(b), f) for f in (lambda r: r["share"], lambda r: float(r["share"] == 1.0), first)]
            if v[0]:
                rows.append(f"| {name} | {n} | {v[0][5]} | " + " | ".join(versus_cells(x) for x in v) + " |")
    if rows:
        out += ["### The fresh chain on the probe tuples (8 bands a mineral)", "",
                f"| form | minerals | tuples | minerals named: {head} | every mineral named: {head} | the first name a mineral of the sample: {head} |", rule] + rows + [""]  # fmt: skip
    rows = []
    same = lambda x, y: [n.strip().lower() for n in x.get("model_names") or []] == [n.strip().lower() for n in y.get("model_names") or []]  # noqa: E731
    for name, gold_n, sub, key in (("two-phase, with LIBS", 2, "raman+libs", "model_every"), ("two-phase, Raman only", 2, "raman", "model_every"), ("singles, every set", 1, None, "model_exact_set")):
        a, b = standard_chains(ol, gold_n, sub), standard_chains(nl, gold_n, sub)
        keys = [k for k in a if k in b and a[k]["gold"] == b[k]["gold"]]
        if len(keys) < 2:
            continue
        a, b = {k: a[k] for k in keys}, {k: b[k] for k in keys}
        v = [versus(a, b, f) for f in (lambda r: float(bool(r["model_every"])), lambda r: float(bool(r["model_exact_set"])), lambda r: float(bool(r.get("partition_right"))))]
        only = [sum(bool(x[k][key]) and not y[k][key] for k in keys) / len(keys) for x, y in ((a, b), (b, a))]
        rows.append(f"| {name} | {len(keys)} | " + " | ".join(versus_cells(x) for x in v) + f" | {pct(sum(same(a[k], b[k]) for k in keys) / len(keys), 1)} | {pct(only[0], 1)} / {pct(only[1], 1)} |")
    if rows:
        out += ["### The standard sets (mf2, seeds 1 – 3)", "", "`right in only one` is over every phase named for the two-phase sets and over the exact set for the singles.", "",
                f"| set | samples | every phase named: {head} | the exact set: {head} | the partition right: {head} | the same names in the same order | right in only {ok} / only {nk} |",
                rule + "---|---|"] + rows + [""]  # fmt: skip
    rows = []
    for form, name in (("libs", "with LIBS"), ("raman", "Raman only")):
        got = [{(r["cat"], r["t"], r["n"], r["k"], r.get("dilute"), r.get("junk_kind")): r for r in
                MR.unique_rows([json.loads(x) for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{label}.{form}.jsonl"))) for x in open(p)])} for label in (ol, nl)]  # fmt: skip
        for family, test in (("the first name, two and three minerals", lambda r: r["cat"] == "first" and r["n"] <= 3), ("the first name, four and five", lambda r: r["cat"] == "first" and 4 <= r["n"] <= 5),
                             ("the first name, six and seven", lambda r: r["cat"] == "first" and r["n"] >= 6), ("the cleared block asked fresh, one mineral left", lambda r: r["cat"] == "remainder" and r["left"] == 1),
                             ("the cleared block, two left", lambda r: r["cat"] == "remainder" and r["left"] == 2), ("the cleared block, three or more left", lambda r: r["cat"] == "remainder" and r["left"] >= 3),
                             ("the cleared block, every row", lambda r: r["cat"] == "remainder"), ("the declared slot, a mineral due", lambda r: r["cat"] == "declared"),
                             ("the stop, every mineral declared", lambda r: r["cat"] == "stop")):  # fmt: skip
            a, b = ({k: r for k, r in d.items() if test(r)} for d in got)
            v = versus(a, b, lambda r: float(r["greedy_right"]))
            if v:
                rows.append(f"| {name} | {family} | {v[5]} | {versus_cells(v)} |")
    if rows:
        out += ["### The gold-fed rows of the §31g checks (greedy right; with LIBS the cleared block is asked beside the removal's line)", "",
                f"| form | row | rows | {head} |", "|---|---|---|---|---|---|"] + rows + [""]  # fmt: skip
    return out


def standard_section(key: str, label: str, rec, hit, stop: str) -> list[str]:
    """Section G for one model: its standard chains under each diff wiring against its own chains as run."""
    base = standard_chains(label)
    got = [(name, standard_lines(standard_chains(label + suffix), base, rec, hit, stop)) for name, suffix in STANDARD]
    got = [(name, d) for name, d in got if d["n"]]
    if not base or not got:
        return []
    share = lambda a, b: pct(a / b, 1) if b else "–"  # noqa: E731
    out = [f"### {key}: the chains", "", "| the line | chains | every phase named | the same model as run | lost: named whole as run, not here | of them on the diff's stop after one name | "
           "of them with a second name given | won |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, d in got:
        lost = sum(d["lost"].values())
        out.append(f"| {name} | {d['n']} | {share(d['every'], d['n'])} | {share(d['base'], d['n'])} | {share(lost, d['n'])} | {share(d['lost']['stop'], d['n'])} | "
                   f"{share(d['lost']['named'], d['n'])} | {share(d['won'], d['n'])} |")  # fmt: skip
    out += ["", f"### {key}: by the line the second name was asked with (the first name a mineral of the sample)", "",
            "| the line | chains | exact: share · every phase named | misses an element of the second mineral | keeps one it lacks | the diff's stop | "
            "missed elements: shared with the first / the second's alone |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, d in got:
        n = sum(v[0] for v in d["state"].values())
        cell = lambda st: f"{share(d['state'][st][0], n)} · {share(d['state'][st][1], d['state'][st][0])}"  # noqa: E731
        out.append(f"| {name} | {n} | {cell('exact')} | {cell('misses')} | {cell('extra')} | {cell('stop')} | {d['missed']['shared']} / {d['missed']['own']} |")
    out += ["", f"### {key}: by what the pair shares", "", "| the line | the pair shares | chains | every phase named | the same model as run | the difference |", "|---|---|---|---|---|---|"]
    for name, d in got:
        for cls in ("no element", "only O", "O and H only", "a further element"):
            n, a, b = d["shared"][cls]
            if n:
                out.append(f"| {name} | {cls} | {n} | {share(a, n)} | {share(b, n)} | {100 * (a - b) / n:+.1f} |")
    return out + [""]


def pct(x, d: int = 0) -> str:
    return AO.pct(x, d)


def right_by_left(rows: list[dict]) -> dict:
    """{(n, minerals left, 4 = four and more): [right, asked]}."""
    out = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        c = out[(r["n"], min(r["left"], 4))]
        c[0] += r["greedy_class"] == "missing"
        c[1] += 1
    return out


def report() -> str:
    import probe_steps as ps
    import probe_xml7 as p7

    ss, ts, by, peaks = samples()
    lower = {m.lower(): m for m in by}
    rec = lambda a: (lambda m: els(ps.cx.record_elements(by[m])) if m else None)(AO.pool_name(a, lower))  # noqa: E731
    subset = {tuple(t[:n]) for t in ts for n in (2, *NS)}
    r61_left = {}
    out = ["# The elements line after a removal: what it loses and what that costs (element_removal.py, §31i)", "",
           "The §31f tuples (seed 1, 100) at 3, 5 and 7 minerals, the leader at twice each other mineral, 8 bands a mineral, with LIBS. Rates in %.", "",
           "## A. By design: the gold names removed in order, the true elements (no model)", "",
           "| minerals | minerals left | asks | an element of a left mineral is missing from the line | the left minerals' elements still in it | the next mineral's | the next mineral has none of its elements in it | the line is empty |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (n, left), v in sorted(design().items(), key=lambda x: (x[0][0], -x[0][1])):
        m = lambda k: AO.mean([x[k] for x in v])  # noqa: E731
        out.append(f"| {n} | {left} | {len(v)} | {pct(m('lost'))} | {pct(m('kept'))} | {pct(m('next_kept'))} | {pct(m('next_none'))} | {pct(m('empty'))} |")
    out += ["", "## B. In the chain on its own: the line each later ask had (the fresh chains on file; each name's elements from the records)", "",
            "Over the asks made after a name while a mineral of the sample is still unfound. Missing = an element of an unfound mineral that the line lacks; by what took it: a right name that shares it, "
            "a name of no mineral of the sample (alone), or the chain's read never held it.", "",
            "| model | minerals | asks | an element of an unfound mineral missing | the unfound minerals' elements still in the line | taken by a right name that shares them | taken by a wrong name alone | never in the read | asks where a wrong name took one | unfound minerals with none of their elements in the line | the line empty |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, label, _ in MODELS:
        rows = [r for r in read_jsonl(os.path.join(B10, f"chain_scaling_{label}.libs.jsonl")) if r.get("kind") == "chain" and r["cap"] == CAP and r["n"] in NS and r.get("read")]
        for n in NS:
            steps = [st for r in rows if r["n"] == n for st in chain_steps(els(r["read"]), r["model_names"], {m: els(ps.cx.record_elements(by[m])) for m in r["names"]}, rec, p7.hit)]
            s = summarise_steps(steps)
            if s["steps"]:
                out.append(f"| {key} | {n} | {s['steps']} | {pct(s['any'])} | {pct(s['kept'])} | {pct(s['shared'])} | {pct(s['wrong'])} | {pct(s['read'])} | {pct(s['by_wrong'])} | {pct(s['none_left'])} | {pct(s['empty'])} |")
    out += ["", "## E1. The gold-fed cleared asks with the line swapped: a mineral still in the block named", "",
            "`left` = the line as the corpus trains it (the elements the removed minerals do not explain; on file), `true` = the elements of the minerals still in the block, "
            "`whole` = the whole sample's line, `none` = the same blocks Raman only (on file).", "",
            "| model | minerals | minerals left | asks | none | left | true | whole | true − left | whole − left |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, label, _ in (*MODELS, *DIFF_MODELS):
        cells = {"none": right_by_left(on_file(label, "raman")), "left": right_by_left(on_file(label, "libs")), **{ln: right_by_left(read_jsonl(lines_path(ln, label))) for ln in LINES}}
        if not cells["true"] and not cells["whole"]:
            continue
        for n in NS:
            for left in (4, 3, 2, 1):
                if (n, left) not in cells["left"]:
                    continue
                v = {k: (c[(n, left)][0] / c[(n, left)][1] if c.get((n, left), [0, 0])[1] else None) for k, c in cells.items()}
                d = lambda a: "–" if v[a] is None or v["left"] is None else f"{100 * (v[a] - v['left']):+.0f}"  # noqa: E731
                out.append(f"| {key} | {n} | {'4+' if left == 4 else left} | {cells['left'][(n, left)][1]} | {pct(v['none'])} | {pct(v['left'])} | {pct(v['true'])} | {pct(v['whole'])} | {d('true')} | {d('whole')} |")
    out += ["", "## E4. The gold-fed cleared asks with the near-universal elements spared: a mineral still in the block named", "",
            "`spare_O` = the line as trained with oxygen never taken; `spare_OH` = oxygen and hydrogen; `spare_common` = O, H, Si, Ca, Al (each held by a fifth of the pool's minerals or more).", "",
            "| model | minerals | minerals left | asks | left | spare_O | spare_OH | spare_common | true | spare_O − left | spare_OH − left | spare_common − left |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, label, _ in MODELS:
        cells = {"left": right_by_left(on_file(label, "libs")), **{ln: right_by_left(read_jsonl(lines_path(ln, label))) for ln in (*SPARES, "true")}}
        if not any(cells[ln] for ln in SPARES):
            continue
        for n in NS:
            for left in (4, 3, 2, 1):
                if (n, left) not in cells["left"]:
                    continue
                v = {k: (c[(n, left)][0] / c[(n, left)][1] if c.get((n, left), [0, 0])[1] else None) for k, c in cells.items()}
                d = lambda a: "–" if v[a] is None or v["left"] is None else f"{100 * (v[a] - v['left']):+.0f}"  # noqa: E731
                out.append(f"| {key} | {n} | {'4+' if left == 4 else left} | {cells['left'][(n, left)][1]} | {pct(v['left'])} | {pct(v['spare_O'])} | {pct(v['spare_OH'])} | {pct(v['spare_common'])} | {pct(v['true'])} | "
                           f"{d('spare_O')} | {d('spare_OH')} | {d('spare_common')} |")  # fmt: skip
    if os.path.exists(RATES):
        R = json.load(open(RATES))
        common = ("O", "H", "Si", "Ca", "Al", "C", "S", "P", "As", "Fe", "Na", "Mg", "Cu", "Pb")
        out += ["", "## D. The oracle line as a predicted diff would write it (§31j)", "",
                f"Each element of the read still needed is kept unless missed, each one not needed written by mistake, at 100 / 50 / 25 % of the errors of xml7's bands → elements row on p28d "
                f"({R['rows']} single-phase answers on file; pooled recall {pct(R['pooled'][0])} %, false positives {pct(R['pooled'][1], 1)} %). Its rates, recall / false positives, %: "
                + ", ".join(f"{e} {pct(R['elements'][e][0])} / {pct(R['elements'][e][1])}" for e in common if e in R["elements"]) + ".", "",
                "`diff_*` = the diff writes the whole line, in place of the removal; `back_*` = the line as run stays and the diff only puts back elements the names took, beside the removal.", "",
                "### D1. The gold-fed cleared asks: a mineral still in the block named", "",
                "| model | minerals | minerals left | asks | left | diff_100 | diff_50 | diff_25 | back_100 | back_50 | back_25 | true | back_100 − left | back_50 − left | back_25 − left | diff_100 − left |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for key, label, _ in MODELS:
            cells = {"left": right_by_left(on_file(label, "libs")), **{ln: right_by_left(read_jsonl(lines_path(ln, label))) for ln in (*DIFFS, *BACKS, "true")}}
            if not any(cells[ln] for ln in (*DIFFS, *BACKS)):
                continue
            for n in NS:
                for left in (4, 3, 2, 1):
                    if (n, left) not in cells["left"]:
                        continue
                    v = {k: (c[(n, left)][0] / c[(n, left)][1] if c.get((n, left), [0, 0])[1] else None) for k, c in cells.items()}
                    d = lambda a: "–" if v[a] is None or v["left"] is None else f"{100 * (v[a] - v['left']):+.0f}"  # noqa: E731
                    out.append(f"| {key} | {n} | {'4+' if left == 4 else left} | {cells['left'][(n, left)][1]} | {' | '.join(pct(v[k]) for k in ('left', *DIFFS, *BACKS, 'true'))} | "
                               f"{d('back_100')} | {d('back_50')} | {d('back_25')} | {d('diff_100')} |")  # fmt: skip
    if os.path.exists(RATES):
        any_diff = [(key, label) for key, label, _ in DIFF_MODELS if read_jsonl(diff_path(label))]
        if any_diff:
            out += ["", "## F. The diff row itself (xml11, §31k): asked on gold names", "",
                    "After the first minerals are named, on the bands they leave: which of the read's elements the block still holds. Sizes one and two are the corpus's own (these pairs held out of it); "
                    "three and more are past it. `put back` is over the elements the names took.", ""]  # fmt: skip
            for key, label in any_diff:
                out += [f"### {key}: every name so far declared beside the whole read", ""] + diff_table(read_jsonl(diff_path(label)), json.load(open(RATES))) + [""]
                if read_jsonl(diff_path(label, True)):
                    out += [f"### {key}: asked fresh -- the last name alone beside the line it was asked with (added 2026-11-21)", ""] \
                        + diff_table(read_jsonl(diff_path(label, True)), json.load(open(RATES))) + [""]
                    out += [f"### {key}, asked fresh: where it stands between §28d's bands → elements row and gold (the same decisions; 100 % of §28d's errors = that row, 50 % = §31j's bar, 0 = gold)", ""] \
                        + standing_table(read_jsonl(diff_path(label, True)), json.load(open(RATES))) + [""]
    std = [x for key, label, _ in DIFF_MODELS for x in standard_section(key, label, rec, p7.hit, p7.STOP)]
    if std:
        out += ["", "## G. The standard two-phase chain under each wiring of the diff (mf2, seeds 1 – 3, with LIBS) — a reading of the rows on file, made after the results (§31k)", "",
                "The chains the readouts ran, split by the line the second name was asked with against the second mineral's elements from the records. "
                "As run the line is the read less the first name's elements; no row of this section was registered.", ""] + std  # fmt: skip
    for AS_RUN in AS_RUNS:
        run = as_run_section(*AS_RUN, p7.hit)
        if run:
            out += ["", f"## H. {AS_RUN[1][0]}'s chain as run against {AS_RUN[0][0]}'s — no diff step, the removal's line; paired on the same items (a reading of the rows on file, §31k)", "",
                    "Each difference with its 95 % interval over the pairs. About fifty intervals are read here: two or three clear of zero by chance alone are expected.", ""] + run  # fmt: skip
    dose = exposure_section(*EXPOSURE_MODEL)
    if dose:
        out += ["", "## I. Does exposure lift the diff? The diff asked fresh on gold names against what the corpus showed (a reading of the rows on file, §31k)", "",
                "The diff rows are flat by mineral (every mineral 23 – 24 times in each place), so the only exposure that varies inside the row is the element's: how often an element the name took "
                "was put back, and how often not. The stage kept no checkpoint before its last hundred steps and its validation rows hold no diff row: there is no curve over the stage.", ""] + dose  # fmt: skip
    out += ["", "## E2 / E3 / E4. The fresh chain on its own: the removal as run, nothing removed, the near-universal elements spared, and the oracle line (the same 100 tuples)", "",
            "`left` = the chain as run (on file), `read` = the whole read beside every block (nothing removed), `oracle` = the true elements of the minerals no name so far hits "
            "(E3, added after E1 and E2: a ceiling for any better removal, not a chain that could be run on an unknown sample), `spare_*` = the removal as run but never taking the spared elements (E4), `diff_*` / `back_*` = a predicted diff at 100 / 50 / 25 % of the old bands → elements row's errors, in place of the removal / beside it (§31j D2).", "",
            "| model | minerals | line | chains | minerals named | every mineral | names not in it, a chain | named, by place | the chain ends: the floor / the model's stop / a repeat / the gate / the cap of names / a failed assignment |",
            "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, label, _ in (*MODELS, *[m for m in DIFF_MODELS if m not in MODELS]):
        got = {"left": [r for r in read_jsonl(os.path.join(B10, f"chain_scaling_{label}.libs.jsonl")) if r.get("kind") == "chain" and (r["cap"] == CAP or r["n"] == 2) and tuple(r["names"]) in subset],
               "diff": [r for r in read_jsonl(chain_path("diff", label)) if r.get("kind") == "chain" and r["n"] in (2, *NS)],
               "diff_fresh": [r for r in read_jsonl(chain_path("diff_fresh", label)) if r.get("kind") == "chain" and r["n"] in (2, *NS)],
               "diff_beside": [r for r in read_jsonl(chain_path("diff_beside", label)) if r.get("kind") == "chain" and r["n"] in (2, *NS)],
               "read": [r for r in read_jsonl(chain_path("read", label)) if r.get("kind") == "chain"],
               "oracle": [r for r in read_jsonl(chain_path("oracle", label)) if r.get("kind") == "chain"],
               **{ln: [r for r in read_jsonl(chain_path(ln, label)) if r.get("kind") == "chain"] for ln in (*SPARES, *DIFFS, *BACKS)}}  # fmt: skip
        if label == CS.LABEL:
            r61_left = {tuple(r["names"]): r["share"] for r in got["left"]}
        if not any(got[m] for m in got if m != "left"):
            continue
        for n in (2, *NS) if got["diff"] else NS:
            for mode in ("left", "diff", "diff_fresh", "diff_beside", "read", *SPARES, *DIFFS, *BACKS, "oracle"):
                rows = [dict(r, abund=r["names"]) for r in got[mode] if r["n"] == n]
                if not rows:
                    continue
                s = AO.chain_read(rows, p7.hit)
                e = collections.Counter(r["ended"] for r in rows)
                out.append(f"| {key} | {n} | {mode} | {s['chains']} | {pct(s['share'], 1)} | {pct(s['every'], 1)} | {s['extra']:.2f} | {' / '.join(pct(x) for x in s['by_place'])} | "
                           f"{' / '.join(str(e[k]) for k in ('floor', 'stop', 'repeat', 'gate', 'name cap', 'assign failed'))} |")  # fmt: skip
            share = {mode: {tuple(r["names"]): r["share"] for r in got[mode] if r["n"] == n} for mode in got}
            extra = {mode: {tuple(r["names"]): r["extra"] for r in got[mode] if r["n"] == n} for mode in got}
            for mode in ("diff", "diff_fresh", "diff_beside", "read", *SPARES, *DIFFS, *BACKS, "oracle"):
                d, x = paired(share["left"], share[mode]), paired(extra["left"], extra[mode])
                if d:
                    out.append(f"| {key} | {n} | {mode} − left, paired | {d[3]} | {100 * d[0]:+.1f} ({100 * d[1]:+.1f} … {100 * d[2]:+.1f}) | | {x[0]:+.2f} ({x[1]:+.2f} … {x[2]:+.2f}) | | |")
            for mode in ("diff", "diff_fresh", "diff_beside"):  # the headline: this model's chain with its diff against r61's chain as run
                d = paired({k: v for k, v in r61_left.items() if len(k) == n}, share[mode]) if label != CS.LABEL and share[mode] else None
                if d:
                    out.append(f"| {key} | {n} | {mode} − r61's chain as run, paired | {d[3]} | {100 * d[0]:+.1f} ({100 * d[1]:+.1f} … {100 * d[2]:+.1f}) | | | | |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-lines", action="store_true", help="the cleared asks with the line swapped, one model (bf16, greedy)")
    ap.add_argument("--run-diff", action="store_true", help="the diff row asked on gold names, one model (bf16, greedy)")
    ap.add_argument("--fresh", action="store_true", help="--run-diff: asked fresh -- the last name alone beside the line it was asked with")
    ap.add_argument("--rates", action="store_true", help="write bench/xml7/b2e_element_rates.json from p28d's bands -> elements answers on file")
    ap.add_argument("--line", choices=LINES, default="true")
    ap.add_argument("--model", default=CS.MODEL)
    ap.add_argument("--label", default=CS.LABEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tuples", type=int, default=TUPLES)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--decisions", action="store_true", help=f"write {os.path.relpath(DECISIONS, HERE)} from the diff corpus: by element, the put-back decisions it shows")
    args = ap.parse_args()
    if args.decisions:
        import probe_steps as ps

        by = samples()[2]
        lower = {m.lower(): m for m in by}
        rec = lambda a: (lambda m: els(ps.cx.record_elements(by[m])) if m else None)(AO.pool_name(a, lower))  # noqa: E731
        D = train_decisions((r for r in (json.loads(x) for x in open(DIFF_CORPUS) if '"x11:diff"' in x) if r.get("variant") == "diff"), rec)
        with open(DECISIONS + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"source": "the diff rows of v7/stage2a11j (corpus_diff.diff_row): each element of the named mineral on the row's line, put back by the answer or not", **D}, fh, indent=1, sort_keys=True)
        os.replace(DECISIONS + ".tmp", DECISIONS)
        print(f"{D['rows']} diff rows; {len(set(D['held']) | set(D['gone']))} elements with a decision -> {DECISIONS}")
        return 0
    if args.rates:
        rows = [r for p in B2E_ROWS for r in read_jsonl(p) if r.get("step") == "b2e" and r.get("cond") in B2E_CONDS]
        R = b2e_rates(rows)
        with open(RATES + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"source": "xml7's bands -> elements row on p28d-s2a, the single-phase sets of bench/xml7/shapes_p28d-s2a_s{1,2,3}.jsonl", "min_support": MIN_SUPPORT, **R}, fh, indent=1, sort_keys=True)
        os.replace(RATES + ".tmp", RATES)
        print(f"{R['rows']} answers; pooled recall {R['pooled'][0]:.3f}, false positives {R['pooled'][1]:.4f}; {len(R['elements'])} elements -> {RATES}")
        return 0
    if args.run_lines:
        return run_lines(args)
    if args.run_diff:
        return run_diff(args)
    text = report()
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
