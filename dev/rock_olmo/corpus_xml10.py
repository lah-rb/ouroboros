#!/usr/bin/env python3
"""xml10 (PROCEDURE §31b): xml9 with the assign row's completion written as the bands, not the bits -- form 3 as
fill-by-recall, the A/B §31a pre-registered against p31's mask ("p31b (form 3 as fill-by-recall, the bands written
out, on the same corpus plan)"; the operator 2026-11-10: "carry out p31b as planned to isolate the bit versus band
copy question"). One variable: the same samples, the same rows, the same prompts byte for byte (the build draws the
same random stream: the rendering consumes none); only the assign row's middle changes:

    <assign id="1" content="bands">▢</assign>   xml9:  1 1 0 1 0 0 0 1 1 0 1 0 0 0 1 1
                                               xml10: <band>1 8 6</band><band>2 0 2</band><band>3 6 5</band>…

phase k's bands of the block above, in block order, the position only (no rel: the position is the band's address;
the rel would add tokens and no information), so each assignment copies its band's own tokens instead of counting
to its place. Every row's kind is `x10:…`; the grammar is schema/xml10.rng (schema_check also checks the written
bands are the block's, in order).

  ./.venv/bin/python corpus_xml10.py --profile budget31 --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2a10b
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import corpus_xml8 as x8  # noqa: E402
import corpus_xml9 as x9  # noqa: E402

PROFILES = x9.PROFILES  # budget31 / anneal31: the same plan as p31's corpora


def census(rows: list[dict]) -> dict:
    """xml9's census over the rows read as x9's, plus the written bands' totals (the mask's ones, as band elements)."""
    as9 = [{**r, "kind": "x9:" + r["kind"][4:]} if r["kind"].startswith("x10:") else r for r in rows]
    out = x9.census(as9)
    train = [r for r in rows if not r["val"] and r["kind"] == "x10:assign"]
    out["assign"]["form"] = "bands"
    out["assign"]["bands_written_mean"] = round(sum(r["ones"] for r in train) / max(1, len(train)), 2)
    return out


def main(argv=None) -> int:
    import argparse

    x9.ASSIGN["form"] = "bands"
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile")
    pre.add_argument("--src")
    known, _ = pre.parse_known_args(argv)
    if known.profile in PROFILES:
        x8.STOPS.update(PROFILES[known.profile]["stop_shares"])
        x9.ASSIGN["clean_share"] = float(PROFILES[known.profile]["assign_clean_share"])
    if known.src:
        recs = json.load(open(os.path.join(os.path.expanduser(known.src), "docs", "xml_records.json")))
        x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    return x5.main(argv, version="xml10", profiles=PROFILES, fact_rows_fn=x7.fact_rows, kind_prefix="x10:", rows_fn=x9.rows_for_sample,
                   worked_fn=lambda s, el: None, census_fn=census, plan_fn=x8.plan_rows, avoid_fn=x8.avoid_pairs, records_fn=x8.load_records)


if __name__ == "__main__":
    raise SystemExit(main())
