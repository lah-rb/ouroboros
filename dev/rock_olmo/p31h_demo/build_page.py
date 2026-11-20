#!/usr/bin/env python3
"""Build the p31h chains demo: template.html + demo.jsonl (precompute.py) + the spectra demo's IBM Plex fonts, inlined
into one self-contained file that opens offline (p31h-chains.html). Local only (demos are never published).

  python3 p31h_demo/build_page.py [--data p31h_demo/demo.jsonl] [--out p31h_demo/p31h-chains.html]
"""

from __future__ import annotations

import argparse
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = os.path.join(os.path.dirname(HERE), "steps_demo", "build_page.py")


def steps_builder():
    spec = importlib.util.spec_from_file_location("steps_build_page", STEPS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", default=os.path.join(HERE, "template.html"))
    ap.add_argument("--data", default=os.path.join(HERE, "demo.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "p31h-chains.html"))
    a = ap.parse_args()
    sb = steps_builder()
    page = sb.build(open(a.template, encoding="utf-8").read(), open(a.data, encoding="utf-8").read())
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(sb.WRAP + page)
    os.replace(tmp, a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
