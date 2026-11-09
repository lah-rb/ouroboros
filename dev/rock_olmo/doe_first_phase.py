"""The design-of-experiments read for p31's first-phase predictor (PROCEDURE §31; operator 2026-11-09: "perform a design of
experiments analysis against the run data we have testing the simple form training factors (lines -> elements style)
against first phase prediction success"). The response is the first species named -- the chain's first step on the mf2
seed-1 sets (6,884 samples, every lineage asked in its own format), the lineage matrix's `first` ask (7,084) as the
cross-check, the shapes' slot 1 where on file -- by set: exact k6 singles, varied-rel singles, the real k8 / k6 / k4
spectra, the Raman-only and LIBS pairs, a LIBS-bearing single (modality·both) against the same single without LIBS
(modality·raman). The factors are the lineages' training-form levels (the table below, from PROCEDURE §26–§30). No
balanced design exists -- every format family is one lineage -- so the effects are read as paired contrasts between
adjacent lineages, each naming the one or two factors that changed, plus the within-lineage levers (the anneal, replay,
RL) that were varied one at a time. The numbers recorded in PROCEDURE for the lineages without a matrix (p26f, p28, the
§28 anneal arms) enter as recorded, marked.

    ./.venv/bin/python doe_first_phase.py            # writes bench/doe_first_phase/report_first_phase_doe.md
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_xml7 as p7  # noqa: E402

OUT = os.path.join(HERE, "bench", "doe_first_phase", "report_first_phase_doe.md")

# ── the models and their training-form factors (PROCEDURE §26–§30; the registry) ────────────────────────────────────
#: label -> (format, key distribution of the training rows, the elements line at the species ask, per-band label rows,
#:           fact rows, the prediction line last, the multi-species share, sort exposures, replay %, endpoint)
FACTORS = {
    "p26f-s2a": ("xml4", "top-k", "raw LIBS lines in the lookups", "no", "none", "no", "base", "Handbook pairs", "10", "anneal (recorded only)"),
    "p27b-s2a": ("xml4", "top-k", "yes (READ -> <elements> in the count and the lookups)", "no", "none", "no", "base", "base", "10", "anneal"),
    "p28-s2a": ("xml5", "the floor (every band >= 3–15 %)", "yes", "no", "the triad (species / formula / elements)", "no", "base", "base", "10", "one-epoch anneal (recorded only)"),
    "p28b-s2a": ("xml5", "the floor", "yes", "no", "the triad", "no", "base", "common associations, more mixtures a species", "10", "anneal"),
    "p28c-s2a": ("xml6", "the floor", "yes (the slot rows carry the element line)", "YES (507k label rows, 57 % of the xml tokens)", "two-field", "no", "base", "as p28b", "10", "anneal"),
    "p28d-s2a": ("xml7", "the floor", "NO (one field in, one out: bands -> species alone)", "no", "one-field pairs", "no", "base", "as p28b", "10", "anneal"),
    "p28e-s2a": ("xml7", "the floor, corrected (primary 4, others 2, short draws)", "NO", "no", "one-field pairs", "no", "2:1 (slot-2 names : stops)", "as p28b", "10", "anneal"),
    "p30-s2a": ("xml8", "the floor, corrected", "yes (`elslot`: <elements> above the bands)", "no", "one-field", "YES", "as p28e", "as p28b", "12", "anneal"),
    "p30b-s2": ("xml8", "the floor, corrected", "yes", "no", "one-field", "YES", "as p28e", "as p28b", "30", "HELD stage (no anneal)"),
    "p30b-s2a": ("xml8", "the floor, corrected", "yes", "no", "one-field", "YES", "as p28e", "as p28b", "30", "anneal"),
    "p30j-s3": ("xml8 + GRPO", "as p30b", "yes", "no", "one-field", "YES", "as p28e", "as p28b", "30", "RL on slot 2 (r55)"),
}
FACTOR_NAMES = ("format", "training key distribution", "elements line at the species ask", "per-band label rows", "fact rows", "prediction line last",
                "multi-species share", "sort exposures", "replay %", "endpoint")

#: the sets: (name, cond, sub, gold_n) on the chain / matrix / shapes rows
SETS = [("exact k6 singles", "single", "exact·k6·rel", 1), ("varied-rel singles", "single", "varied·rel", 1), ("real k8", "real", "k8·rel", 1),
        ("real k6", "real", "k6·rel", 1), ("real k4", "real", "k4·rel", 1), ("Raman pairs", "mixture", "raman", 2), ("LIBS pairs", "mixture", "raman+libs", 2),
        ("sort mixtures", "sortmix", None, 2), ("real multi-phase", "realmix", None, None), ("a single with LIBS", "modality", "both", 1), ("the same single without", "modality", "raman", 1)]
IDENT = ("exact k6 singles", "varied-rel singles", "real k8", "real k6", "real k4")  # the identification index = their mean

CHAIN_LABELS = ["p27b-s2a", "p28b-s2a", "p28c-s2a", "p28d-s2a", "p28e-s2a", "p30-s2a", "p30b-s2a", "p30e-s3", "p30g-s3", "p30i-s3", "p30j-s3"]
MATRIX_LABELS = ["p27b-s2a", "p28b-s2a", "p28d-s2a", "p28e-s2a", "p30b-s2", "p30-s2a", "p30b-s2a", "p30e-s3", "p30f-s3", "p30g-s3", "p30i-s3", "p30j-s3"]
SHAPES_LABELS = ["p28d-s2a", "p28e-s2a", "p30-s2a", "p30b-s2a", "p30e-s3", "p30i-s3", "p30j-s3"]

#: numbers PROCEDURE recorded for lineages or arms with no mf2 readout on file (the source beside each)
RECORDED = {
    "p26f-s2a (§28c tile)": {"exact k6 singles": 100, "real k8": 57, "a single with LIBS": 53, "LIBS alone": 0},
    "p27b-s2a (§28c tile)": {"exact k6 singles": 98, "real k8": 45, "a single with LIBS": 81, "LIBS alone": 67},
    "p28-s2a (§28c tile)": {"exact k6 singles": 75, "real k8": 44, "a single with LIBS": 79, "LIBS alone": 63},
    "§28 anneal 100 steps": {"exact k6 singles": 69, "real k8": 35, "clean key": 72},
    "§28 anneal 999 steps": {"exact k6 singles": 77, "real k8": 42, "clean key": 79},
    "§28 anneal 2,599 steps (= p28-s2a)": {"exact k6 singles": 79, "real k8": 45, "clean key": 81},
    "p26-s2a (§26a, its own sets)": {"exact singles": "58–62", "real mixtures' first phase": 36},
}

#: the paired contrasts: (what changed, from, to) -- read on the chain's first step where both are on file
CONTRASTS = [
    ("raw LIBS lines in the lookups -> the elements line (+ the §27 fixes)", "p26f-s2a (§28c tile)", "p27b-s2a (§28c tile)"),
    ("top-k training keys -> the instrument floor (+ the fact row; p28 one-epoch anneal)", "p27b-s2a (§28c tile)", "p28-s2a (§28c tile)"),
    ("more sort exposures, the common associations (+ the standard 1,000-step anneal)", "p28-s2a (§28c tile)", "p28b-s2a"),
    ("top-k training keys -> the floor, read on the mf2 sets (p28b carries the exposures too)", "p27b-s2a", "p28b-s2a"),
    ("the per-band label rows (xml6; 2.2x the tokens)", "p28b-s2a", "p28c-s2a"),
    ("one field in, one out: the elements line leaves the species ask (xml7)", "p28b-s2a", "p28d-s2a"),
    ("the 2:1 multi-species share + the corrected floor", "p28d-s2a", "p28e-s2a"),
    ("the elements line back above the bands + the prediction line last (xml8)", "p28e-s2a", "p30-s2a"),
    ("replay 12 % -> 30 %", "p30-s2a", "p30b-s2a"),
    ("the held stage -> the anneal endpoint (matrix)", "p30b-s2", "p30b-s2a"),
    ("RL on the slot-2 decision (r55, the series' best)", "p30b-s2a", "p30j-s3"),
]


def find(label: str, kind: str) -> str | None:
    if kind == "matrix":
        p = os.path.join(HERE, "bench", "lineage", f"matrix_{label}_s1.jsonl")
        return p if os.path.exists(p) else None
    for d in ("xml8", "xml7"):
        for suf in ((f"{kind}_{label}_mf2_s1.jsonl", f"{kind}_{label}_mf2_s1.s1prose.jsonl") if kind == "chain" else (f"{kind}_{label}_mf2_s1.jsonl",)):
            p = os.path.join(HERE, "bench", d, suf)
            if os.path.exists(p):
                return p
    return None


def rows_of(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def select(rows: list[dict], cond: str, sub: str | None, n: int | None, nkey: str) -> list[dict]:
    return [r for r in rows if r.get("cond") == cond and (sub is None or r.get("sub") == sub) and (n is None or r.get(nkey) == n)]


def chain_first(rows: list[dict]) -> dict[str, float | None]:
    """The first species the chain named, right, by set (%)."""
    out = {}
    for name, cond, sub, n in SETS:
        sel = select(rows, cond, sub, n, "gold_n")
        out[name] = 100 * sum(bool(r.get("model_names")) and bool(p7.hit(r["model_names"][0], r["gold"][0])) for r in sel) / len(sel) if sel else None
    out["pooled"] = 100 * sum(bool(r.get("model_names")) and bool(p7.hit(r["model_names"][0], r["gold"][0])) for r in rows) / len(rows)
    return out


def matrix_first(rows: list[dict]) -> dict[str, float | None]:
    f = [r for r in rows if r.get("ask") == "first"]
    out = {}
    for name, cond, sub, n in SETS:
        sel = select(f, cond, sub, n, "n")
        out[name] = 100 * sum(r["ok"] for r in sel) / len(sel) if sel else None
    out["pooled"] = 100 * sum(r["ok"] for r in f) / len(f)
    return out


def shapes_first(rows: list[dict]) -> dict[str, float | None]:
    s1 = [r for r in rows if r.get("step") == "slot" and r.get("k") == 1 and not r.get("gold_stop")]
    out = {}
    for name, cond, sub, n in SETS:
        sel = select(s1, cond, sub, n, "n")
        out[name] = 100 * sum(r["ok"] for r in sel) / len(sel) if sel else None
    ck = [r for r in rows if r.get("step") == "clean_key"]
    out["clean key"] = 100 * sum(r["ok"] for r in ck) / len(ck) if ck else None
    return out


def ident_index(d: dict) -> float | None:
    v = [d[k] for k in IDENT if d.get(k) is not None]
    return sum(v) / len(v) if v else None


def fmt(x) -> str:
    return "-" if x is None else (f"{x:.1f}" if isinstance(x, float) else str(x))


def table(title: str, cols: list[str], rows: list[tuple[str, dict]]) -> list[str]:
    L = [f"### {title}", "", "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, d in rows:
        L.append(f"| {lab} | " + " | ".join(fmt(d.get(c)) for c in cols) + " |")
    return L + [""]


def contrasts(reads: dict[str, dict]) -> list[str]:
    """Each contrast's deltas on the sets both sides have; the recorded tiles for the lineages with no mf2 readout."""
    L = ["### The paired contrasts (the first species named; to − from, points)", "",
         "| what changed | from → to | " + " | ".join(("exact k6 singles", "varied-rel singles", "real k8", "Raman pairs", "LIBS pairs", "a single with LIBS", "LIBS alone", "identification index", "pooled")) + " |",
         "|---|---|" + "---|" * 9]
    for what, a, b in CONTRASTS:
        A, B = reads.get(a) or RECORDED.get(a) or {}, reads.get(b) or RECORDED.get(b) or {}
        cells = []
        for k in ("exact k6 singles", "varied-rel singles", "real k8", "Raman pairs", "LIBS pairs", "a single with LIBS", "LIBS alone"):
            va, vb = A.get(k), B.get(k)
            cells.append(f"{va:.0f} → {vb:.0f} ({vb - va:+.0f})" if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else "-")
        ia, ib = ident_index(A), ident_index(B)
        cells.append(f"{ia:.1f} → {ib:.1f} ({ib - ia:+.1f})" if ia is not None and ib is not None and all(A.get(k) is not None and B.get(k) is not None for k in IDENT) else "-")
        pa, pb = A.get("pooled"), B.get("pooled")
        cells.append(f"{pa:.1f} → {pb:.1f} ({pb - pa:+.1f})" if pa is not None and pb is not None else "-")
        L.append(f"| {what} | {a} → {b} | " + " | ".join(cells) + " |")
    return L + ["", "The tiles marked §28c are PROCEDURE's recorded readout numbers for p26f, p27b and p28 on the xml5 readout's full sets (first named), not the mf2 sets; "
                "a contrast with one side recorded and one computed is read for its sign and size, not its last digit. The identification index is the mean of the five single-phase sets.", ""]


def main() -> int:
    chain = {lab: chain_first(rows_of(find(lab, "chain"))) for lab in CHAIN_LABELS if find(lab, "chain")}
    matrix = {lab: matrix_first(rows_of(find(lab, "matrix"))) for lab in MATRIX_LABELS if find(lab, "matrix")}
    shapes = {lab: shapes_first(rows_of(find(lab, "shapes"))) for lab in SHAPES_LABELS if find(lab, "shapes")}
    for d in (chain, matrix):
        for lab in d:
            d[lab]["identification index"] = ident_index(d[lab])
    reads = dict(chain)
    reads["p30b-s2"] = matrix["p30b-s2"]  # the held stage has no chain file; its contrast is read on the matrix
    reads["p30b-s2a"] = dict(chain["p30b-s2a"])
    cols = [s[0] for s in SETS] + ["identification index", "pooled"]
    L = ["# The first-phase predictor: a design-of-experiments read of the p26–p30 runs", "",
         "The response is the first species named (%), the chain's first step on the mf2 seed-1 sets (6,884 samples; every lineage asked in its own format, the Q8 through llama-server), "
         "the lineage matrix's `first` ask (7,084) as the cross-check and the shapes' slot 1 where on file. The factors are the lineages' training-form levels. "
         "Every format family is one lineage, so there is no balanced design: the effects are paired contrasts between adjacent lineages, each naming what changed, "
         "plus the within-lineage levers varied one at a time (the anneal's length and presence, replay, RL). `doe_first_phase.py` rebuilds this file from the jsonl rows on disk.", ""]
    L += ["## The factors", "", "| model | " + " | ".join(FACTOR_NAMES) + " |", "|---|" + "---|" * len(FACTOR_NAMES)]
    for lab, f in FACTORS.items():
        L.append(f"| {lab} | " + " | ".join(f) + " |")
    L += ["", "## The response", ""]
    L += table("The chain's first step (mf2 seed 1, 6,884 samples)", cols, list(chain.items()))
    L += table("The lineage matrix's `first` ask (7,084 samples; the held stage p30b-s2 only here)", cols, list(matrix.items()))
    L += table("The shapes' slot 1 (xml7 / xml8 models)", [s[0] for s in SETS if s[0] not in ("sort mixtures", "real multi-phase", "a single with LIBS", "the same single without")] + ["clean key"], list(shapes.items()))
    L += ["### Recorded in PROCEDURE (no mf2 readout on file)", "", "| arm | " + " | ".join(("exact k6 singles", "real k8", "a single with LIBS", "LIBS alone", "clean key", "exact singles", "real mixtures' first phase")) + " |", "|---|" + "---|" * 7]
    for lab, d in RECORDED.items():
        L.append(f"| {lab} | " + " | ".join(fmt(d.get(k)) for k in ("exact k6 singles", "real k8", "a single with LIBS", "LIBS alone", "clean key", "exact singles", "real mixtures' first phase")) + " |")
    L += [""]
    L += contrasts(reads)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
