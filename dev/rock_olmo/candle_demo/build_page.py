#!/usr/bin/env python3
"""Build the demo page as ONE self-contained HTML file (standard library only; any Python 3.9+).

Inlines into page/template.html:
  - page/probe_lib.js (the prompt builders and scorers),
  - the canned probes (probes.json, trimmed to the fields the page reads),
  - IBM Plex Sans 400/500/600 and IBM Plex Mono 400/500, latin subset, as base64 woff2
    (downloaded once from Google Fonts and cached under page/fonts/, so rebuilds are offline;
    without them the page uses the system font stacks),
  - the precomputed responses (responses.jsonl, see precompute.py) in
    <script type="application/x-ndjson" id="responses">,
  - the cue-comparison species (cue_probes.json: name, the six bands with intensities, the LIBS
    peaks and their temperature; the page rebuilds the prompts) when the file exists. A cue set's response rows are
    inlined as one compact {"type":"cue_rows"} line per model, without the raw text (the page shows the answer),
  - the training story (training_story.json, build_training_story.py) for the "How it was
    trained" tab, when the file exists; without it the tab is hidden.

Writes static/index.html (what `spectra-demo serve` serves) and spectra-demo.html (the copy to
share: it opens from disk in any browser and makes no network requests). The build fails if the
output would load anything over the network.

  python3 candle_demo/build_page.py                       # from dev/rock_olmo, or anywhere
  python3 candle_demo/build_page.py --responses other.jsonl --no-fonts
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
PAGE = HERE / "page"
FONT_DIR = PAGE / "fonts"
FONT_MANIFEST = FONT_DIR / "fonts.json"
FONT_CSS_URL = (
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500"
    "&family=IBM+Plex+Sans:wght@400;500;600&display=swap"
)
# Google Fonts serves woff2 only to a browser it recognises.
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
WANT_FONTS = {"IBM Plex Sans": (400, 500, 600), "IBM Plex Mono": (400, 500)}

#: what the page reads from probes.json; ids, references, recordings and gold strings stay out
PROBE_FIELDS = ("id", "species", "pair", "target", "record", "prompt", "max_new", "stop")
SPECIES_FIELDS = ("name", "formula", "bands", "bands_rel", "lines", "peaks", "temperature_k")  # peaks: the measured LIBS block; bands_rel: the sample forms' bands (2026-10-27)
CUE_PAIRS = ("raman>name", "bands+lines>name")  # build_cue_probes.CUE_PAIRS
#: what the page reads from sample_probes.json (build_sample_probes.py)
SAMPLE_FIELDS = ("id", "kind", "title", "head", "observed", "show_rel", "grid", "phases", "libs", "shares", "source", "note")
SAMPLE_PROBE_FIELDS = ("id", "sample", "pair", "k", "prompt", "max_new", "stop")
#: the only requests the page may make, and only when served over http(s): the model server's api/, responses.jsonl
#: beside the page, and a model file under models/ for the in-browser engine
ALLOWED_FETCH = re.compile(r"""^\s*(?:(["'`])(api/[A-Za-z0-9_/-]+|responses\.jsonl)\1|`models/\$\{[A-Za-z_][A-Za-z0-9_]*\}`)""")


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


# ── fonts ────────────────────────────────────────────────────────────
def _get(url: str, timeout: float) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": BROWSER_UA}), timeout=timeout) as r:
        return r.read()


def download_fonts() -> list[dict]:
    """Fetch the latin woff2 files into page/fonts/ and write the manifest; return its faces."""
    css = _get(FONT_CSS_URL, 30).decode("utf-8")
    faces: dict[str, dict] = {}  # by file URL: a variable font serves several weights from one file
    for subset, body in re.findall(r"/\*\s*([\w-]+)\s*\*/\s*@font-face\s*\{([^}]*)\}", css):
        if subset != "latin":
            continue
        family = re.search(r"font-family:\s*'([^']+)'", body).group(1)
        style = re.search(r"font-style:\s*(\w+)", body).group(1)
        weight = int(re.search(r"font-weight:\s*(\d+)", body).group(1))
        url = re.search(r"src:\s*url\((https://[^)\s]+\.woff2)\)", body).group(1)
        urange = re.search(r"unicode-range:\s*([^;]+);", body).group(1).strip()
        if style != "normal" or weight not in WANT_FONTS.get(family, ()):
            continue
        f = faces.setdefault(url, {"family": family, "style": style, "weights": [], "unicode_range": urange, "url": url})
        f["weights"].append(weight)
    have = {(f["family"], w) for f in faces.values() for w in f["weights"]}
    missing = [(fam, w) for fam, ws in WANT_FONTS.items() for w in ws if (fam, w) not in have]
    if missing:
        raise RuntimeError(f"Google Fonts CSS has no latin woff2 for {missing}")
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for f in faces.values():
        f["weights"].sort()
        name = f"{f['family'].replace(' ', '')}-latin-{'-'.join(map(str, f['weights']))}.woff2"
        data = _get(f["url"], 60)
        if data[:4] != b"wOF2":
            raise RuntimeError(f"{f['url']} is not a woff2 file")
        (FONT_DIR / name).write_bytes(data)
        out.append({**f, "file": name, "bytes": len(data)})
    FONT_MANIFEST.write_text(
        json.dumps({"source": FONT_CSS_URL, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "faces": out}, indent=1) + "\n",
        encoding="utf-8",
    )
    return out


def load_fonts(refresh: bool) -> list[dict]:
    """The cached faces; downloads them when the cache is missing (or on --refresh-fonts)."""
    if not refresh and FONT_MANIFEST.exists():
        faces = json.loads(FONT_MANIFEST.read_text(encoding="utf-8"))["faces"]
        if all((FONT_DIR / f["file"]).exists() for f in faces):
            return faces
    try:
        faces = download_fonts()
        print(f"fonts: downloaded {len(faces)} files into {FONT_DIR}")
        return faces
    except Exception as e:  # noqa: BLE001 -- any failure means: build without the web fonts
        warn(f"could not download IBM Plex ({e}); the page falls back to the system font stacks")
        return []


def font_face_css(faces: list[dict]) -> str:
    rules = []
    for f in faces:
        ws = f["weights"]
        weight = str(ws[0]) if len(ws) == 1 else f"{ws[0]} {ws[-1]}"
        b64 = base64.b64encode((FONT_DIR / f["file"]).read_bytes()).decode("ascii")
        rules.append(
            f"@font-face {{ font-family: '{f['family']}'; font-style: {f['style']}; font-weight: {weight}; "
            f"font-display: swap;\n  src: url(data:font/woff2;base64,{b64}) format('woff2');\n"
            f"  unicode-range: {f['unicode_range']}; }}"
        )
    return "<style>\n" + "\n".join(rules) + "\n</style>" if rules else ""


# ── data ─────────────────────────────────────────────────────────────
def script_safe(text: str) -> str:
    """JSON text that cannot end its <script> element early (the escapes are valid JSON)."""
    return text.replace("<!--", "<\\u0021--").replace("</", "<\\/")


def page_probes(path: Path, cue_path: Path, sample_path: Path | None = None) -> dict:
    """The canned probes, plus the cue species as compact [name, bands_rel, peaks, temperature_k] rows."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = {
        "species": [{k: s[k] for k in SPECIES_FIELDS if k in s} for s in doc["species"]],
        "probes": [{k: p[k] for k in PROBE_FIELDS} for p in doc["probes"]],
    }
    if cue_path.exists():
        cues = json.loads(cue_path.read_text(encoding="utf-8"))
        out["cues"] = [[s["name"], s["bands_rel"], s["peaks"], s["temperature_k"]] for s in cues["species"]]
    if sample_path is not None and sample_path.exists():  # §26's samples: the page rebuilds the prompts from head + the phase lines
        sdoc = json.loads(sample_path.read_text(encoding="utf-8"))
        out["samples"] = {"samples": [{k: s[k] for k in SAMPLE_FIELDS if k in s} for s in sdoc["samples"]],
                          "probes": [{k: p[k] for k in SAMPLE_PROBE_FIELDS} for p in sdoc["probes"]]}
    return out


def cue_ids(probes: dict) -> dict[str, tuple[str, str]]:
    """{cue probe id: (species, pair)}, the ids precompute.py writes."""
    return {f"cues:{name}:{pair}": (name, pair) for name, *_ in probes.get("cues", []) for pair in CUE_PAIRS}


def page_responses(path: Path, probes: dict) -> tuple[str, str]:
    """(the JSONL to inline, a one-line summary); only canned-probe responses are kept."""
    ids = [p["id"] for p in probes["probes"]]
    known = set(ids) | {p["id"] for p in (probes.get("samples") or {}).get("probes", [])}  # the sample rows stay whole (the page parses them)
    cues = cue_ids(probes)
    cue_rows: dict[str, dict[str, dict]] = collections.defaultdict(lambda: collections.defaultdict(dict))
    meta, rows, skipped = None, [], 0
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{i}: not JSON ({e})")
        if o.get("type") == "meta":
            if meta is None:
                meta = o
            continue
        if o.get("type") != "response":
            continue
        if not isinstance(o.get("model"), str) or not isinstance(o.get("probe"), str):
            raise SystemExit(f"{path}:{i}: a response needs model and probe")
        if o["probe"] in cues:
            name, pair = cues[o["probe"]]
            cue_rows[o["model"]][name][pair] = o
            continue
        if o["probe"] not in known:
            skipped += 1
            continue
        rows.append({k: o.get(k, "") for k in ("type", "model", "probe", "text", "answer", "status")})
    if meta is None:
        raise SystemExit(f"{path}: no meta line")
    keys = [m.get("key") for m in meta.get("models") or []]
    if not keys or len(set(keys)) != len(keys) or not all(isinstance(k, str) and k for k in keys):
        raise SystemExit(f"{path}: meta.models needs unique non-empty keys, got {keys}")
    if meta.get("featured") not in keys:
        warn(f"{path}: featured {meta.get('featured')!r} is not a model key; the page features {keys[0]!r}")
    have = collections.defaultdict(set)
    for r in rows:
        have[r["model"]].add(r["probe"])
        if r["status"] not in ("HIT", "NEAR", "MISS"):
            warn(f"{r['probe']} {r['model']}: status {r['status']!r}; the page rescores it in JS")
    for k in keys:
        if len(have[k]) < len(ids):
            warn(f"model {k!r} has responses for {len(have[k])}/{len(ids)} canned probes")
    for k in set(have) - set(keys):
        warn(f"responses for {k!r}, which meta.models does not list (the page ignores them)")
    # A cue set: one compact line per model, [species, bands answer, status, +lines answer, status].
    compact, n_cue = [], 0
    for model, by_species in cue_rows.items():
        if model not in keys:
            warn(f"cue responses for {model!r}, which meta.models does not list (the page ignores them)")
        packed = []
        for name, *_ in probes["cues"]:
            got = by_species.get(name, {})
            if set(got) != set(CUE_PAIRS):
                continue
            b, ln = got[CUE_PAIRS[0]], got[CUE_PAIRS[1]]
            packed.append([name, b.get("answer", ""), b.get("status", ""), ln.get("answer", ""), ln.get("status", "")])
        if len(packed) < len(probes["cues"]):
            warn(f"model {model!r} has both cue responses for {len(packed)}/{len(probes['cues'])} cue species")
        compact.append({"type": "cue_rows", "model": model, "pairs": list(CUE_PAIRS), "rows": packed})
        n_cue += len(packed)
    if meta.get("cue_set") and not compact:
        warn(f"{path}: meta has a cue_set but no cue rows match cue_probes.json; the page shows the model view")
    text = "\n".join(json.dumps(o, ensure_ascii=False, separators=(",", ":")) for o in [meta, *rows, *compact])
    summary = f"{len(rows)} responses, models {', '.join(keys)} (featured {meta.get('featured')})"
    if compact:
        summary += f"; cue set {', '.join(c['model'] for c in compact)}: {n_cue} species (compact, no raw text)"
    if skipped:
        summary += f"; {skipped} non-canned responses left out"
    return text, summary


# ── no-network check ─────────────────────────────────────────────────
def network_problems(html: str) -> list[str]:
    """Everything in the page that could make a request beyond api/... and responses.jsonl."""
    # Inline data is inert (a model's text may well mention a URL); fonts are data: URIs.
    scan = re.sub(
        r'(<script type="application/(?:json|x-ndjson)"[^>]*>).*?(</script>)', r"\1\2", html, flags=re.S
    )
    scan = re.sub(r"url\(data:[^)]*\)", "url(data:)", scan)
    out = []
    for m in re.finditer(r"""\b(src|href|srcset|poster|action)\s*=\s*["'`]?\s*(?:https?:)?//""", scan, re.I):
        out.append(f"network URL in {m.group(1)}=: {scan[m.start():m.start() + 80]!r}")
    for m in re.finditer(r"""url\(\s*["']?\s*(?:https?:)?//""", scan, re.I):
        out.append(f"network url(): {scan[m.start():m.start() + 80]!r}")
    for m in re.finditer(r"@import\b|<script\b[^>]*\bsrc\s*=|<link\b[^>]*\bhref\s*=", scan, re.I):
        out.append(f"external resource: {scan[m.start():m.start() + 80]!r}")
    for m in re.finditer(r"\b(XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts)\b|\bimport\s*\(", scan):
        out.append(f"request API {m.group(0)!r}")
    for m in re.finditer(r"\bfetch\s*\(", scan):
        if not ALLOWED_FETCH.match(scan[m.end():m.end() + 80]):
            out.append(f"fetch of something other than api/... or responses.jsonl: {scan[m.start():m.start() + 80]!r}")
    return out


def check_data_blocks(html: str) -> tuple[int, int]:
    """Parse the inlined probes, responses and story back out of the page, as the browser will."""
    probes = re.search(r'<script type="application/json" id="probes">(.*?)</script>', html, re.S).group(1)
    n_probes = len(json.loads(probes)["probes"])
    resp = re.search(r'<script type="application/x-ndjson" id="responses">(.*?)</script>', html, re.S).group(1)
    n_lines = sum(1 for line in resp.split("\n") if line.strip() and json.loads(line))
    story = re.search(r'<script type="application/json" id="story">(.*?)</script>', html, re.S).group(1)
    if story.strip():
        json.loads(story)
    return n_probes, n_lines


def page_story(path: Path) -> tuple[str, str]:
    """(the story JSON to inline, a summary); ("", ...) when the file is absent: the tab is hidden."""
    if not path.exists():
        return "", f"none ({path.name} absent: the training tab is hidden)"
    story = json.loads(path.read_text(encoding="utf-8"))
    stages = story.get("stages") or []
    if not isinstance(stages, list) or not stages:
        warn(f"{path}: no stages; the training tab shows only the corpus")
    for st in stages:
        for e in st.get("examples") or []:
            if not (isinstance(e.get("text"), str) or (isinstance(e.get("prompt"), str) and isinstance(e.get("completion"), str))):
                warn(f"{path}: stage {st.get('key')} example {e.get('title')!r} has neither text nor prompt + completion")
    n_ex = sum(len(st.get("examples") or []) for st in stages)
    return json.dumps(story, ensure_ascii=False, separators=(",", ":")), f"{len(stages)} stages, {n_ex} examples"


# ── build ────────────────────────────────────────────────────────────
def fill(template: str, marker: str, value: str) -> str:
    if template.count(marker) != 1:
        raise SystemExit(f"template: expected one {marker}, found {template.count(marker)}")
    return template.replace(marker, value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--responses", type=Path, default=HERE / "responses.jsonl", help="precomputed responses to inline")
    ap.add_argument("--probes", type=Path, default=HERE / "probes.json", help="canned probe source")
    ap.add_argument("--cue-probes", type=Path, default=HERE / "cue_probes.json", help="cue-comparison species (optional)")
    ap.add_argument("--sample-probes", type=Path, default=HERE / "sample_probes.json", help="§26's sample probes (optional)")
    ap.add_argument("--story", type=Path, default=HERE / "training_story.json", help="the training story (optional)")
    ap.add_argument("--out", type=Path, default=HERE / "static" / "index.html", help="the page the server serves")
    ap.add_argument("--share", default=str(HERE / "spectra-demo.html"), help="the copy to share ('' to skip)")
    ap.add_argument("--wasm", type=Path, default=PAGE / "spectra.wasm", help="the in-browser engine (wasm/build.sh), inlined as base64")
    ap.add_argument("--wasm-engine", type=Path, default=PAGE / "wasm_engine.js", help="its JavaScript side")
    ap.add_argument("--no-wasm", action="store_true", help="build without the in-browser engine, quietly")
    ap.add_argument("--no-fonts", action="store_true", help="system font stacks only")
    ap.add_argument("--refresh-fonts", action="store_true", help="download the fonts again")
    args = ap.parse_args()

    template = (PAGE / "template.html").read_text(encoding="utf-8")
    lib = (PAGE / "probe_lib.js").read_text(encoding="utf-8")
    if re.search(r"</script|<!--", lib, re.I):
        raise SystemExit("probe_lib.js contains </script or <!--, which would break inlining")

    probes = page_probes(args.probes, args.cue_probes, args.sample_probes)
    if args.responses.exists():
        responses, summary = page_responses(args.responses, probes)
    else:
        responses, summary = "", "none"
        warn(f"{args.responses} does not exist: the page will have no precomputed responses "
             "(write one with precompute.py or make_bootstrap_jsonl.py)")
    story, story_summary = page_story(args.story)
    faces = [] if args.no_fonts else load_fonts(args.refresh_fonts)

    engine_js, wasm_b64, wasm_note = "", "", "none (no page/spectra.wasm: build it with wasm/build.sh)"
    if args.wasm.exists() and args.wasm_engine.exists():
        engine_js = args.wasm_engine.read_text(encoding="utf-8")
        if re.search(r"</script|<!--", engine_js, re.I):
            raise SystemExit("wasm_engine.js contains </script or <!--, which would break inlining")
        wasm_bytes = args.wasm.read_bytes()
        wasm_b64 = base64.b64encode(wasm_bytes).decode("ascii")
        wasm_note = f"{args.wasm.name} ({len(wasm_bytes) / 1e6:.1f} MB, {len(wasm_b64) / 1e6:.1f} MB as base64) + {args.wasm_engine.name}"
    elif not args.no_wasm:
        warn(f"{args.wasm} or {args.wasm_engine} is missing: the page will have no in-browser engine")

    html = fill(template, "<!--@@FONTS@@-->", font_face_css(faces))
    html = fill(html, "/*@@PROBE_LIB@@*/", lib.strip())
    html = fill(html, "/*@@WASM_ENGINE@@*/", engine_js.strip())
    html = fill(html, "@@WASM@@", wasm_b64)
    html = fill(html, "@@PROBES@@", script_safe(json.dumps(probes, ensure_ascii=False, separators=(",", ":"))))
    html = fill(html, "@@RESPONSES@@", script_safe(responses))
    html = fill(html, "@@STORY@@", script_safe(story))
    if "@@" in re.sub(r'<script type="application/(?:json|x-ndjson)"[^>]*>.*?</script>', "", html, flags=re.S):
        raise SystemExit("an @@ marker is left in the page")

    problems = network_problems(html)
    if problems:
        for p in problems:
            print("NETWORK CHECK FAILED:", p, file=sys.stderr)
        return 1
    n_probes, n_lines = check_data_blocks(html)

    targets = [args.out] + ([Path(args.share)] if args.share else [])
    for t in targets:
        t.parent.mkdir(parents=True, exist_ok=True)
        with open(t, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(html)
    size = len(html.encode("utf-8"))
    fonts = ", ".join(f"{f['family']} {'/'.join(map(str, f['weights']))}" for f in faces) or "system stacks"
    print(f"probes: {n_probes} canned ({args.probes.name})" + (f", {len(probes['cues'])} cue species ({args.cue_probes.name})" if "cues" in probes else ""))
    print(f"responses: {summary} [{args.responses.name}]; {n_lines} JSONL lines inlined")
    print(f"training story: {story_summary}")
    print(f"in-browser engine: {wasm_note}")
    print(f"fonts: {fonts}")
    print("network check: passed (no remote src/href/url(), no fetch beyond api/... and responses.jsonl)")
    for t in targets:
        print(f"wrote {t} ({size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
