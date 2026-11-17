#!/usr/bin/env python3
"""Assemble the part-3 talk (a reveal.js deck with the chain live in the page) as one HTML file.

talk_template.html takes, from the part-2 deck (--base): its whole stylesheet (the reveal.js 4.5 CSS and the deck's
design system) and its reveal.js 4.6.0 script; and from here: chain.js (the chain's prompt builders and parsers),
talk_data.json (build_talk_data.py), the in-browser engine (../page/wasm_engine.js + ../page/spectra.wasm, base64), and
the deck's fonts as data URIs (Space Grotesk 400-700, IBM Plex Sans 400-600, IBM Plex Mono 400/500; latin, cached under
fonts/ after one download, so rebuilds are offline). The base deck's @import of Google Fonts sits after other rules,
where browsers ignore it; it is dropped and the faces are embedded instead, so the page makes no network request
except, when served, for its model file (models/<file>) and the model server's api/.

Writes <out>/rockOLMo_pt3.html with an index.html link beside it and models/ holding links to the .gguf files the
loader offers (from --models-dir). Serve the folder (python3 -m http.server, or spectra-demo serve --static <out>
--model r61=<gguf> for the model-server option) or open the file from disk and choose the .gguf when asked.

  python3 candle_demo/talk/build_talk.py --base ~/Downloads/rockOLMo_pt2.html --out ~/Downloads/rockOLMo_pt3
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent / "page"
FONTS = HERE / "fonts"
FONT_CSS = ("https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700"
            "&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap")  # fmt: skip
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


def fonts() -> list[dict]:
    """The latin faces as {family, weight, file}; downloaded once into fonts/ (a variable font serves several weights
    from one file, kept once)."""
    manifest = FONTS / "fonts.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    FONTS.mkdir(exist_ok=True)
    css = urlopen(Request(FONT_CSS, headers={"User-Agent": BROWSER_UA}), timeout=30).read().decode()
    faces, files = [], {}
    for subset, body in re.findall(r"/\*\s*([\w-]+)\s*\*/\s*@font-face\s*\{([^}]*)\}", css):
        if subset != "latin":
            continue
        fam = re.search(r"font-family:\s*'([^']+)'", body).group(1)
        wt = re.search(r"font-weight:\s*(\d+)", body).group(1)
        url = re.search(r"url\((https://[^)]+\.woff2)\)", body).group(1)
        if url not in files:
            name = f"{fam.replace(' ', '')}-latin-{len(files)}.woff2"
            (FONTS / name).write_bytes(urlopen(Request(url, headers={"User-Agent": BROWSER_UA}), timeout=30).read())
            files[url] = name
        faces.append({"family": fam, "weight": int(wt), "file": files[url]})
    manifest.write_text(json.dumps(faces, indent=1) + "\n")
    return faces


def font_css() -> str:
    out, cache = [], {}
    for f in fonts():
        if f["file"] not in cache:
            cache[f["file"]] = base64.b64encode((FONTS / f["file"]).read_bytes()).decode()
        out.append(f"@font-face{{font-family:'{f['family']}';font-style:normal;font-weight:{f['weight']};font-display:swap;"
                   f"src:url(data:font/woff2;base64,{cache[f['file']]}) format('woff2');}}")  # fmt: skip
    return "\n".join(out)


def base_parts(base: str) -> tuple[str, str]:
    """The part-2 deck's stylesheet (its @import dropped) and its reveal.js script."""
    css = re.search(r"<style>(.*?)</style>", base, re.S).group(1)
    css, n = re.subn(r"@import url\([^)]*\);\s*", "", css)
    assert n == 1, "expected the base deck's one Google Fonts @import"
    reveal = next(s for s in re.findall(r"<script>(.*?)</script>", base, re.S) if "reveal.js 4." in s[:200])
    assert "Reveal" in reveal and "</script" not in reveal
    return css, reveal


def build(base_path: str, out_dir: str, models_dir: str) -> Path:
    tpl = (HERE / "talk_template.html").read_text(encoding="utf-8")
    css, reveal = base_parts(Path(base_path).read_text(encoding="utf-8"))
    data = json.loads((HERE / "talk_data.json").read_text(encoding="utf-8"))
    data_js = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")  # inert inside <script>
    chain = (HERE / "chain.js").read_text(encoding="utf-8")
    engine = (PAGE / "wasm_engine.js").read_text(encoding="utf-8")
    wasm = base64.b64encode((PAGE / "spectra.wasm").read_bytes()).decode()
    for name, js in (("chain.js", chain), ("wasm_engine.js", engine)):
        assert "</script" not in js, name
    parts = {"/*@@BASE_CSS@@*/": font_css() + "\n" + css, "/*@@REVEAL@@*/": reveal, "/*@@WASM_ENGINE@@*/": engine, "/*@@CHAIN@@*/": chain,
             "@@DATA@@": data_js, "@@WASM@@": wasm}  # fmt: skip
    for k, v in parts.items():
        assert tpl.count(k) == 1, k
        tpl = tpl.replace(k, v)
    assert "@@" not in tpl.replace("@@STAGE_SLIDES@@", ""), "a placeholder left"  # the stage slides' marker stays: the page builds them there
    # no network beyond the page's own folder: no remote src/href, no @import, no remote fetch
    assert not re.search(r"""(src|href)\s*=\s*["']https?://""", tpl) and "@import" not in tpl
    assert not re.search(r"""fetch\(\s*["'`]https?://""", tpl)
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    page = out / "rockOLMo_pt3.html"
    tmp = page.with_suffix(".html.tmp")
    tmp.write_text(tpl, encoding="utf-8")
    os.replace(tmp, page)
    idx = out / "index.html"
    if not idx.exists():
        idx.symlink_to(page.name)
    md = out / "models"
    md.mkdir(exist_ok=True)
    for m in data["models"]:
        src, dst = Path(models_dir).expanduser() / m["file"], md / m["file"]
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
        if not src.exists():
            print(f"WARNING: {src} missing; the loader will ask for the file", file=sys.stderr)
    print(f"{page} ({page.stat().st_size / 1e6:.1f} MB); models: {sorted(p.name for p in md.iterdir())}")
    return page


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=os.path.expanduser("~/Downloads/rockOLMo_pt2.html"))
    ap.add_argument("--out", default=os.path.expanduser("~/Downloads/rockOLMo_pt3"))
    ap.add_argument("--models-dir", default=os.path.expanduser("~/models/spectra-demo"))
    args = ap.parse_args()
    build(args.base, args.out, args.models_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
