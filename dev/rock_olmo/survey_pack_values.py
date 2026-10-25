#!/usr/bin/env python3
"""What measured values do the accepted packs hold for a stage-2 sample format? (PROCEDURE §26; any venv)

Reads the spectra mission's structured packs (databank/dataset/*.json, review status "accepted") and reports:
  - the data keys by how many papers carry them, with the item count and sub-keys of list-of-record keys;
  - Raman peaks: how many name a record species (in their phase / sample / assignment text), which species,
    and how many carry an intensity;
  - samples by how many record species their peaks name (a lower bound on multi-phase samples: a sample string
    that already names its phase, "Axe 1 garnet", splits a rock into one sample per phase);
  - LIBS emission lines (with an element label), samples with oxide wt%, samples described as rock / soil / mixture.

  python3 -I survey_pack_values.py --records ~/corpora/rock-olmo-training/v7/stage2f/docs/xml_records.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re

DATASET = "/mnt/rockolmo/corpora/ouroboros-spectra/databank/dataset"
ROCKISH = re.compile(r"\b(rock|basalt|granite|soil|sediment|meteorite|regolith|ore|sandstone|limestone|schist|gneiss|eclogite|"
                     r"peridotite|tuff|mixture|mixed|assemblage)\b", re.I)  # fmt: skip


def accepted(dataset: str):
    for f in sorted(os.listdir(dataset)):
        if not f.endswith(".json"):
            continue
        try:
            p = json.load(open(os.path.join(dataset, f)))
        except (OSError, ValueError):
            continue
        if (p.get("review") or {}).get("status") == "accepted":
            yield f, p.get("data") or {}


def survey(dataset: str, records: str, top: int = 40) -> str:
    recs = json.load(open(records))
    names = sorted({r["species"] for r in recs["trained"] + recs["untouched"]}, key=len, reverse=True)
    rx = re.compile(r"\b(" + "|".join(re.escape(n) for n in names if len(n) >= 4) + r")\b", re.I)
    canon = {n.lower(): n for n in names}
    keys, items, sub = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    papers = 0
    peaks = named = with_int = 0
    named_papers, multi_papers = set(), set()
    species, sizes = collections.Counter(), collections.Counter()
    libs = libs_el = oxide = rockish = 0
    libs_papers, oxide_papers = set(), set()
    for f, d in accepted(dataset):
        papers += 1
        for k, v in d.items():
            keys[k] += 1
            if isinstance(v, list) and v and isinstance(v[0], dict):
                items[k] += len(v)
                for e in v[:50]:
                    if isinstance(e, dict):
                        sub[k].update(e.keys())
        by_sample = collections.defaultdict(set)
        for e in d.get("raman_peak_wavenumber_cm-1") or []:
            if not isinstance(e, dict):
                continue
            peaks += 1
            with_int += e.get("intensity") not in (None, "", [])
            m = rx.findall(" ".join(str(e.get(k, "")) for k in ("phase", "sample", "assignment")))
            if m:
                named += 1
                named_papers.add(f)
                species[canon[m[0].lower()]] += 1
                by_sample[str(e.get("sample", ""))].add(canon[m[0].lower()])
        for sps in by_sample.values():
            sizes[min(len(sps), 5)] += 1
            if len(sps) >= 2:
                multi_papers.add(f)
        for e in d.get("emission_line_nm") or []:
            if isinstance(e, dict):
                libs += 1
                libs_el += bool(e.get("element"))
                libs_papers.add(f)
        for s in d.get("samples") or []:
            if isinstance(s, dict):
                if any(k.endswith("_wt_percent") for k in s):
                    oxide += 1
                    oxide_papers.add(f)
                rockish += bool(ROCKISH.search(" ".join(str(s.get(k, "")) for k in ("description", "sample_type", "sample_id"))))
    L = [f"accepted packs: {papers}", "", "| papers | key | items | most common sub-keys |", "|---|---|---|---|"]
    for k, c in keys.most_common(top):
        L.append(f"| {c} | `{k}` | {items.get(k, 0) or ''} | {', '.join(s for s, _ in sub[k].most_common(5))} |")
    multi = sum(n for s, n in sizes.items() if s >= 2)
    L += ["",
          f"Raman peaks {peaks}: naming a record species {named} ({named / max(1, peaks):.0%}) in {len(named_papers)} papers, "
          f"{len(species)} distinct species; with an intensity {with_int} ({with_int / max(1, peaks):.0%})",
          f"peak-labelled samples by species named (5 = 5+): {dict(sorted(sizes.items()))}; multi-species {multi} in {len(multi_papers)} papers",
          f"most named: {', '.join(f'{s} {n}' for s, n in species.most_common(15))}",
          f"LIBS emission lines {libs} ({libs_el} with an element) in {len(libs_papers)} papers",
          f"samples with oxide wt% {oxide} in {len(oxide_papers)} papers; described as rock / soil / mixture {rockish}"]  # fmt: skip
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--records", required=True)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    print(survey(a.dataset, a.records, a.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
