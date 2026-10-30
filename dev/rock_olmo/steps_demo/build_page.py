#!/usr/bin/env python3
"""Build the step demo page: template.html + steps.jsonl (precompute.py) + the spectra demo's IBM Plex fonts,
inlined, into one self-contained file that opens offline (steps-demo.html).

  python3 steps_demo/build_page.py [--steps steps_demo/steps.jsonl] [--out steps_demo/steps-demo.html] [--artifact PATH]

--artifact also writes the page without its document wrapper (no doctype / html / head), the form the claude.ai
Artifact publisher wraps itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CANDLE = os.path.join(os.path.dirname(HERE), "candle_demo", "build_page.py")
WRAP = ('<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')  # fmt: skip


def fonts_css() -> str:
    spec = importlib.util.spec_from_file_location("candle_build_page", CANDLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.font_face_css(mod.load_fonts(False))


def build(template: str, steps_jsonl: str) -> str:
    data = "\n".join(line.replace("</", "<\\/") for line in steps_jsonl.strip().splitlines())  # no "</script" inside the data
    for token, value in (("<!--@@FONTS@@-->", fonts_css()), ("@@DATA@@", data)):
        if template.count(token) != 1:
            raise SystemExit(f"template must hold {token} exactly once")
        template = template.replace(token, value)
    return template


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", default=os.path.join(HERE, "template.html"))
    ap.add_argument("--steps", default=os.path.join(HERE, "steps.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "steps-demo.html"))
    ap.add_argument("--artifact", help="also write the page without its document wrapper here")
    a = ap.parse_args()
    page = build(open(a.template, encoding="utf-8").read(), open(a.steps, encoding="utf-8").read())
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(WRAP + page)
    if a.artifact:
        with open(a.artifact, "w", encoding="utf-8") as fh:
            fh.write(page)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e3:.0f} kB)" + (f" and {a.artifact}" if a.artifact else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
