#!/usr/bin/env python3
"""General XML and markdown fill probe (operator, 2026-10-23; rock venv).

WHY. The stage-0 readouts so far are prose-only: val-fim (rearranged Dolmino text) and the 402 recovery items
(one blanked number or capitalised word). Stage 1 and 2 fill MARKDOWN papers and XML records, and nothing yet says
whether PSM copy_suffix or val-fim tracks that. This probe asks the stage-0 endpoints to fill structural blanks in
documents no run trained on: system XML (AppStream metadata, polkit policies, GSettings schemas, fontconfig,
D-Bus interfaces, GtkSourceView language specs) and markdown READMEs under /usr/share/doc.

Blank kinds (a single-line answer each):
    xml  x_attr   an attribute value              name="|...|"
         x_text   one element's text              <tag>|...|</tag>
         x_close  a closing tag alone on its line |</tag>|
         x_line   a whole one-line element        |<tag a="b">text</tag>|
    md   m_cell   a table body cell               | a | |...| | c |
         m_item   a list item's text              - |...|
         m_head   a heading's text                ## |...|
         m_code   inline code                     `|...|`
         m_link   a link's URL                    [text](|...|)
Each item is classed as fim_transform does it: copy_suffix (the answer occurs only in the suffix), copy_prefix,
free, both.

Prompts, PSM and SPM, each two ways:
    0-shot   fim_wrap(prefix, "", suffix) up to <|fim_middle|>
    1-shot   one SOLVED item of the same kind from another file, as a whole FIM document and its
             <|endoftext|>, then the target: the packed stage-0 block shape
Greedy, at most --max-new tokens. Scores: exact (the generation, stripped, IS the answer, and the model stopped);
bounded (the headline: exact, OR the answer followed straight away by the suffix's first character -- the model
filled the blank and carried on into the suffix, as a FIM model whose trained middles run long does; first run
2026-10-23: stopped 0-4 % at 40 tokens); prefix (the generation starts with the answer); stopped (EOS within the budget); for x_line, `valid` (it parses
as one element of the gold tag); for m_cell, `valid` (no pipe, no newline).

  ./.venv/bin/python probe_general_fill.py --build --items bench/general_fill/items.json --n 60
  ./.venv/bin/python probe_general_fill.py --items bench/general_fill/items.json \\
      --models p24c=~/models/rock-olmo/p24c-c6-xml6-s0/final_fp32,p24g=... --device cuda:0 --out bench/general_fill/results.json
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fim_transform import classify_blank, fim_wrap  # noqa: E402

XML_GLOBS = [
    "/usr/share/metainfo/*.xml",
    "/usr/share/polkit-1/actions/*.policy",
    "/usr/share/glib-2.0/schemas/*.gschema.xml",
    "/etc/fonts/conf.d/*.conf",
    "/usr/share/dbus-1/interfaces/*.xml",
    "/usr/share/gtksourceview-*/language-specs/*.lang",
]
MD_ROOTS = ["/usr/share/doc"]  # walked without following links: glob's ** follows /usr/share/doc's symlinked dirs in loops
KINDS = {"xml": ("x_attr", "x_text", "x_close", "x_line"), "md": ("m_cell", "m_item", "m_head", "m_code", "m_link")}
EOS_TEXT = "<|endoftext|>"
PREFIX_CHARS, SUFFIX_CHARS = 1200, 800  # the target's window
EX_PREFIX_CHARS, EX_SUFFIX_CHARS = 400, 300  # the solved example's window

# (kind, pattern, group of the answer): line-anchored where the blank is a whole line
_PATTERNS = {
    "x_attr": (re.compile(r'\s[\w:.-]+="([^"\n<>]{1,60})"'), 1),
    "x_text": (re.compile(r"<([\w:.-]+)(?:\s[^<>\n]*)?>([^<>\n]{1,60})</\1>"), 2),
    "x_close": (re.compile(r"^[ \t]*(</[\w:.-]+>)[ \t]*$", re.M), 1),
    "x_line": (re.compile(r"^[ \t]*(<([\w:.-]+)(?:\s[^<>\n]*)?>[^<>\n]{1,60}</\2>)[ \t]*$", re.M), 1),
    "m_item": (re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+(\S.{2,78}\S)[ \t]*$", re.M), 1),
    "m_head": (re.compile(r"^#{1,6}[ \t]+(\S.{0,58}\S)[ \t]*$", re.M), 1),
    "m_code": (re.compile(r"(?<!`)`([^`\n]{1,40})`(?!`)"), 1),
    "m_link": (re.compile(r"\[[^\]\n]{1,60}\]\((\S{4,100}?)\)"), 1),
}
_TABLE_SEP = re.compile(r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$")


def read_text(path: str) -> str:
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="strict") as fh:
                return fh.read()
        with open(path, encoding="utf-8", errors="strict") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError, EOFError):
        return ""


def table_cells(text: str) -> list[tuple[int, int]]:
    """(start, end) of each non-empty body cell of every pipe table (rows after a separator row)."""
    out = []
    lines = text.split("\n")
    offs, o = [], 0
    for ln in lines:
        offs.append(o)
        o += len(ln) + 1
    in_table = False
    for i, ln in enumerate(lines):
        if _TABLE_SEP.match(ln):
            in_table = True
            continue
        if in_table and "|" in ln:
            for m in re.finditer(r"\|([^|\n]*)(?=\|)", ln):
                cell = m.group(1)
                s = m.start(1) + (len(cell) - len(cell.lstrip()))
                e = m.end(1) - (len(cell) - len(cell.rstrip()))
                if 1 <= e - s <= 60:
                    out.append((offs[i] + s, offs[i] + e))
        else:
            in_table = False
    return out


def candidates(text: str, kind: str) -> list[tuple[int, int]]:
    if kind == "m_cell":
        return table_cells(text)
    pat, g = _PATTERNS[kind]
    out = []
    for m in pat.finditer(text):
        s, e = m.span(g)
        if text[s:e].strip() and "\n" not in text[s:e]:
            out.append((s, e))
    return out


def window(text: str, s: int, e: int, pre_chars: int, suf_chars: int) -> tuple[str, str]:
    """The prefix and suffix around [s, e), cut back to whole lines at the far ends."""
    lo = max(0, s - pre_chars)
    if lo > 0:
        nl = text.find("\n", lo, s)
        lo = nl + 1 if nl != -1 else lo
    hi = min(len(text), e + suf_chars)
    if hi < len(text):
        nl = text.rfind("\n", e, hi)
        hi = nl if nl != -1 else hi
    return text[lo:s], text[e:hi]


def source_files(group: str) -> list[str]:
    if group == "xml":
        return sorted({p for g in XML_GLOBS for p in glob.glob(g)})
    out = set()
    for root in MD_ROOTS:
        for d, _, names in os.walk(root, followlinks=False):
            out.update(os.path.join(d, f) for f in names if f.endswith((".md", ".md.gz")) and not os.path.islink(os.path.join(d, f)))
    return sorted(out)


def build_items(n: int, seed: int, per_file: int = 2) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []
    for group in ("xml", "md"):
        files = source_files(group)
        texts = {p: t for p in files if (t := read_text(p)) and len(t) >= 600}
        for kind in KINDS[group]:
            pool = []
            for p, t in texts.items():
                cands = candidates(t, kind)
                rng.shuffle(cands)
                for s, e in cands[:per_file]:
                    pre, suf = window(t, s, e, PREFIX_CHARS, SUFFIX_CHARS)
                    xpre, xsuf = window(t, s, e, EX_PREFIX_CHARS, EX_SUFFIX_CHARS)
                    if len(pre) < 200 or len(suf) < 100:
                        continue
                    ans = t[s:e]
                    pool.append({"group": group, "kind": kind, "file": p, "answer": ans, "prefix": pre, "suffix": suf,
                                 "ex_prefix": xpre, "ex_suffix": xsuf, "class": classify_blank(ans, pre, suf)})  # fmt: skip
            rng.shuffle(pool)
            chosen, seen_files = [], {}
            for it in pool:  # spread over files: at most 2 items of a kind from one file
                if seen_files.get(it["file"], 0) >= 2:
                    continue
                seen_files[it["file"]] = seen_files.get(it["file"], 0) + 1
                chosen.append(it)
                if len(chosen) == n:
                    break
            # each item's solved example: the next chosen item of the kind from ANOTHER file
            for i, it in enumerate(chosen):
                for j in range(1, len(chosen)):
                    ex = chosen[(i + j) % len(chosen)]
                    if ex["file"] != it["file"]:
                        it["example"] = {"prefix": ex["ex_prefix"], "answer": ex["answer"], "suffix": ex["ex_suffix"], "file": ex["file"]}
                        break
            for it in chosen:
                it.pop("ex_prefix"), it.pop("ex_suffix")
            items += [it for it in chosen if "example" in it]
    return items


def prompt(it: dict, order: str, shots: int) -> str:
    target = fim_wrap(it["prefix"], "", it["suffix"], order)
    if shots == 0:
        return target
    ex = it["example"]
    return fim_wrap(ex["prefix"], ex["answer"], ex["suffix"], order) + EOS_TEXT + target


def judge(it: dict, gen: str, stopped: bool) -> dict:
    ans = it["answer"].strip()
    g = gen.strip()
    exact = bool(stopped and g == ans)
    nxt = it["suffix"][:1]  # the boundary: the suffix's first character ("\n" for whole-line blanks)
    lead = gen.lstrip(" \t")
    bounded = exact or (bool(nxt) and lead.startswith(ans + nxt))
    out = {"exact": exact, "bounded": bounded, "prefix": g.startswith(ans), "stopped": stopped}
    if it["kind"] == "x_line":
        try:
            el = ET.fromstring(g.split("\n")[0].strip())
            out["valid"] = el.tag == ET.fromstring(ans).tag
        except ET.ParseError:
            out["valid"] = False
    elif it["kind"] == "m_cell":
        out["valid"] = bool(g) and "|" not in g and "\n" not in g
    return out


def _tally(rows: list[dict]) -> dict:
    n = len(rows)
    t = {"n": n}
    for k in ("bounded", "exact", "prefix", "stopped", "valid"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            t[k] = round(sum(vals) / len(vals), 3)
    return t


def run(name: str, path: str, items: list[dict], device: str, dtype: str, batch: int, max_new: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(path)
    except (OSError, ValueError):
        tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/OLMo-2-0425-1B"))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos = tok.convert_tokens_to_ids(EOS_TEXT)
    for s in ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", EOS_TEXT):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"{s!r} tokenises to {ids}"
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dt).to(device).eval()
    for i, it in enumerate(items):
        it["i"] = i
    jobs = [(it, order, shots) for it in items for order in ("psm", "spm") for shots in (0, 1)]
    jobs.sort(key=lambda j: len(prompt(*j)))  # similar lengths per batch: less padding
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(jobs), batch):
            chunk = jobs[b : b + batch]
            enc = tok([prompt(*j) for j in chunk], return_tensors="pt", padding=True).to(device)
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos)
            cut = enc["input_ids"].shape[1]
            for (it, order, shots), r in zip(chunk, out):
                ids = r[cut:].tolist()
                stopped = eos in ids
                ids = ids[: ids.index(eos)] if stopped else ids
                gen = tok.decode(ids, skip_special_tokens=True)
                rows.append({"i": it["i"], "group": it["group"], "kind": it["kind"], "class": it["class"], "order": order, "shots": shots,
                             "answer": it["answer"], "gen": gen, **judge(it, gen, stopped)})  # fmt: skip
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    res = {"model": name, "path": path, "dtype": dtype, "seconds": round(time.time() - t0), "cells": {}}
    keys = {(r["group"], r["kind"], r["order"], r["shots"]) for r in rows}
    for g, k, o, s in sorted(keys):
        sel = [r for r in rows if (r["group"], r["kind"], r["order"], r["shots"]) == (g, k, o, s)]
        cell = _tally(sel)
        cell["by_class"] = {c: _tally([r for r in sel if r["class"] == c]) for c in sorted({r["class"] for r in sel})}
        res["cells"][f"{g}/{k}/{o}/{s}shot"] = cell
    for g in ("xml", "md"):
        for o in ("psm", "spm"):
            for s in (0, 1):
                sel = [r for r in rows if r["group"] == g and r["order"] == o and r["shots"] == s]
                res["cells"][f"{g}/ALL/{o}/{s}shot"] = {**_tally(sel), "by_class": {c: _tally([r for r in sel if r["class"] == c]) for c in sorted({r["class"] for r in sel})}}  # fmt: skip
    res["samples"] = rows
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="build --items from the local XML / markdown files and stop")
    ap.add_argument("--items", required=True)
    ap.add_argument("--n", type=int, default=60, help="items per kind (--build)")
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--models", default="", help="name=DIR[,name=DIR...]")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.build:
        items = build_items(a.n, a.seed)
        os.makedirs(os.path.dirname(os.path.abspath(a.items)), exist_ok=True)
        json.dump(items, open(a.items, "w"), indent=0, ensure_ascii=False)
        by = {}
        for it in items:
            by.setdefault(f"{it['group']}/{it['kind']}", {}).setdefault(it["class"], 0)
            by[f"{it['group']}/{it['kind']}"][it["class"]] += 1
        print(f"{len(items)} items -> {a.items}")
        for k, v in sorted(by.items()):
            print(f"  {k:12s} {sum(v.values()):3d}  {v}")
        return 0
    items = json.load(open(a.items))
    results = []
    for spec in a.models.split(","):
        name, path = spec.split("=", 1)
        r = run(name, os.path.expanduser(path), items, a.device, a.dtype, a.batch, a.max_new)
        results.append(r)
        print(f"[{name}] {r['seconds']} s")
        for key in sorted(k for k in r["cells"] if "/ALL/" in k):
            c = r["cells"][key]
            cs = c["by_class"].get("copy_suffix", {})
            print(f"  {key:18s} n={c['n']:4d} bounded {c['bounded']:.3f} prefix {c['prefix']:.3f} exact {c['exact']:.3f} stopped {c['stopped']:.3f} "
                  f"| copy_suffix bounded {cs.get('bounded', float('nan')):.3f} (n={cs.get('n', 0)})")  # fmt: skip
        if a.out:  # after every model: a long run keeps what it finished
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(results, open(a.out, "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
