#!/usr/bin/env python3
"""The real Raman re-measurements xml2 may train on (PROCEDURE §26; root venv -- needs the facts layer).

Every measurement-keyed RRUFF / ROD Raman fact of a trained species with >= 4 bands and aligned intensities,
EXCEPT the held-out real re-measurements (real_remeasurements.json: the §22h R pool, never trained) and the
canonical fact itself. `same_sample` marks a spectrum of the canonical sample at another laser or orientation
(real intensity variation of the record's own crystal); the rest are other samples of the species.

  {"held_out_samples": [...], "pool": {species: [{"sample_id", "source", "laser_nm", "same_sample", "peaks": [[pos, rel]]}]}}

  ../../.venv/bin/python export_real_pool.py --out ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RECORDS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2f/docs/xml_records.json")
REAL = os.path.expanduser("~/corpora/rock-olmo-training/v6/stage2r/docs/real_remeasurements.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from facts import build_facts

    trained = {r["species"] for r in json.load(open(RECORDS))["trained"]}
    held = {v["sample_id"] for v in json.load(open(REAL)).values()}
    facts = [f for f in build_facts(set()) if f.kind == "raman_bands" and isinstance(f.species, str) and f.species in trained]
    canon = {f.species: f.payload.get("sample_id") for f in facts if f.canonical}
    pool, census = collections.defaultdict(list), collections.Counter()
    for f in facts:
        if f.canonical:
            continue
        sid, b, r = f.payload.get("sample_id"), f.payload.get("bands_cm1") or [], f.payload.get("rel") or []
        if sid in held:
            census["held-out sample"] += 1
            continue
        if len(b) < 4 or len(r) != len(b):
            census["short or unaligned"] += 1
            continue
        same = sid == canon.get(f.species)
        census[f"usable {f.source} {'same sample' if same else 'other sample'}"] += 1
        pool[f.species].append({"sample_id": sid, "source": f.source, "laser_nm": str(f.payload.get("laser_nm") or ""),
                                "same_sample": same, "peaks": sorted([float(x), float(y)] for x, y in zip(b, r))})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"held_out_samples": sorted(held), "pool": dict(sorted(pool.items())), "census": dict(census)}, open(a.out, "w"))
    print(json.dumps(dict(census), indent=1), f"\n{sum(len(v) for v in pool.values())} spectra over {len(pool)} species -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
