"""The phase pairs a packed xml corpus actually trained: every multi-phase sample's phases read back from the shards
(not regenerated from the builder: its manifest records the planned pairs, not which draws fell under the floor or
lost a phase, so the packed rows are the record).

A sample's rows share the doc-id stem before the row tag (``x9:<species>:<kind>:...:x9:<row>:<i>``). Its phases are read from
the rows that declare them: a slot / elslot row at slot i declares phases 1..i as ``<species>X</species>`` and holds
phase i+1 (or the stop, a special token) as its FIM middle; an assign row at k declares phases 1..k+1. The longest
order read wins. Single-phase kinds (single, lookup, libsonly, fact) are skipped: their impurities are not phases.

    python train_pairs.py --corpus ~/corpora/rock-olmo-training/v7/stage2a9b --corpus ~/corpora/rock-olmo-training/v7/stage2a9l \
        --out bench/xml9/train_pairs_a9.json

The output: {"corpora": [...], "samples": {kind: n}, "species": {name: samples showing it as a phase, any kind}, "pairs": [{"pair": [a, b], "n": samples, "n_assign": samples
with an assign row, "first": {a: n first, b: n first}, "by_corpus": {...}, "by_kind": {...}}]} -- unordered pairs,
a three-phase sample counting once for each of its pairs.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

SEQ = 4096
MULTI_KINDS = {"mix", "cmix", "plan", "plan-off", "real", "pack"}
SPECIES = re.compile(r"<species>([^<]+)</species>")
TOK = os.path.expanduser("~/models/OLMo-2-0425-1B")


ROW_ID = re.compile(r"^(x\d+):(.+?):x\d+:([a-z]*):?(\d*)$")


def stem_kind(doc_id: str) -> tuple[str, str, str, int] | None:
    """(sample stem, sample kind, row kind, row index) for an xml row id (``x9:Foo:mix:4:x9:elslot:1``; an xml10 id
    keeps the inner row tag, ``x10:Foo:mix:4:x9:assign:0``); None for other docs and for facts (no row part)."""
    m = ROW_ID.match(doc_id)
    if not m:
        return None
    fam, body, rk, ri = m.groups()
    parts = body.split(":")
    kind = "pack" if parts[0] == "pack" else (parts[1] if len(parts) > 1 else "?")
    return f"{fam}:{body}", kind, rk, int(ri) if ri else 0


def stem_species(stem: str) -> str:
    return stem.split(":")[1]


def phases_of(text: str, row_kind: str) -> list[str]:
    """The phases one decoded row shows, in order: the declared ``<species>`` and, for a slot / elslot row, its FIM
    middle when that is a name (the stop is a special token)."""
    names = SPECIES.findall(text)
    if row_kind in ("slot", "elslot") and "<|fim_middle|>" in text:
        mid = text.split("<|fim_middle|>", 1)[1].split("<|endoftext|>", 1)[0].strip()
        if mid and not mid.startswith("<|") and "<" not in mid:
            names.append(mid)
    return names


def reveals(rk: str, idx: int) -> int:
    """How many phases a row can show: a slot / elslot row at i declares i and may hold the next as its middle; an
    assign row at k declares k+1."""
    return idx + 1 if rk in ("slot", "elslot", "assign") else 0


def corpus_samples(corpus: str, tok, per_stem: int = 2) -> tuple[dict[str, list[str]], dict[str, bool], dict[str, str]]:
    """{stem: phases in order}, {stem: has an assign row}, {stem: kind} for one packed corpus's multi-phase samples.
    Only each sample's `per_stem` most revealing rows are decoded."""
    segs: dict[str, list] = collections.defaultdict(list)
    kinds, has_assign, cands = {}, collections.defaultdict(bool), collections.defaultdict(dict)
    stems: dict[str, str] = {}  # every sample stem (all kinds) -> its named species, for the familiarity counts
    for f in sorted(glob.glob(os.path.join(corpus, "train-*.idx.json"))):
        shard = os.path.basename(f).replace(".idx.json", "")
        for b, block in enumerate(json.load(open(f))):
            for did, s, e in block:
                sk = stem_kind(did)
                if sk is not None and sk[1] not in MULTI_KINDS:
                    stems.setdefault(sk[0], stem_species(sk[0]))
                if sk is None or sk[1] not in MULTI_KINDS:
                    continue
                stem, kind, rk, idx = sk
                kinds[stem] = kind
                if rk == "assign":
                    has_assign[stem] = True
                if rk in ("slot", "elslot", "assign"):
                    segs[did].append((shard, b, s, e))
                    cands[stem][did] = (reveals(rk, idx), rk != "assign", rk)
    picked = []
    for stem, rows in cands.items():
        best = sorted(rows.items(), key=lambda kv: kv[1][:2], reverse=True)[:per_stem]
        picked += [(stem, did, v[2]) for did, v in best]
    mm: dict = {}
    out: dict[str, list[str]] = {}
    for i in range(0, len(picked), 4096):
        chunk = picked[i : i + 4096]
        seqs = []
        for stem, did, rk in chunk:
            parts = []
            for shard, b, s, e in segs[did]:
                if shard not in mm:
                    mm[shard] = np.memmap(os.path.join(corpus, shard + ".bin"), dtype="<u4", mode="r").reshape(-1, SEQ)
                parts.append(np.asarray(mm[shard][b, s:e]))
            seqs.append(np.concatenate(parts).tolist())
        for (stem, did, rk), t in zip(chunk, tok.batch_decode(seqs)):
            ph = phases_of(t, rk)
            if len(ph) > len(out.get(stem, [])):
                out[stem] = ph
    for stem, sp in stems.items():
        out.setdefault(stem, [sp])
        kinds.setdefault(stem, stem_kind(stem + ":x9:read:")[1])
    return out, dict(has_assign), kinds


def pair_table(per_corpus: dict[str, tuple]) -> dict:
    pairs: dict[frozenset, dict] = {}
    samples, species = collections.Counter(), collections.Counter()
    for cname, (phases, has_assign, kinds) in per_corpus.items():
        for stem, ph in phases.items():
            ph = list(dict.fromkeys(ph))
            species.update(ph)
            if len(ph) < 2:
                continue
            samples[f"{cname} {kinds[stem]} {len(ph)}-phase"] += 1
            for i, a in enumerate(ph):
                for b in ph[i + 1 :]:
                    p = frozenset((a, b))
                    d = pairs.setdefault(p, {"pair": sorted(p), "n": 0, "n_assign": 0, "first": collections.Counter(),
                                             "by_corpus": collections.Counter(), "by_kind": collections.Counter()})
                    d["n"] += 1
                    d["n_assign"] += bool(has_assign.get(stem))
                    d["first"][a] += 1  # a precedes b in the sample's phase order
                    d["by_corpus"][cname] += 1
                    d["by_kind"][kinds[stem]] += 1
    rows = sorted(pairs.values(), key=lambda d: (-d["n"], d["pair"]))
    for d in rows:
        for k in ("first", "by_corpus", "by_kind"):
            d[k] = dict(d[k])
    return {"samples": dict(samples), "species": dict(species.most_common()), "pairs": rows}


def load(path: str) -> dict[frozenset, dict]:
    return {frozenset(d["pair"]): d for d in json.load(open(path))["pairs"]}


def load_species(path: str) -> dict[str, int]:
    """{species: training samples showing it as a phase, any kind}."""
    return json.load(open(path)).get("species", {})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOK)
    per = {}
    for c in args.corpus:
        c = os.path.expanduser(c)
        per[os.path.basename(c.rstrip("/"))] = corpus_samples(c, tok)
        print(f"{c}: {len(per[os.path.basename(c.rstrip('/'))][0])} samples read (multi-phase decoded; single kinds counted by stem)", flush=True)
    tab = pair_table(per)
    tab["corpora"] = [os.path.expanduser(c) for c in args.corpus]
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(tab, f)
    os.replace(tmp, args.out)
    print(f"{len(tab['pairs'])} pairs; samples {tab['samples']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
