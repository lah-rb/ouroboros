#!/usr/bin/env python3
"""The training XML against its RELAX NG grammars (schema/; operator, 2026-10-30: "start tracking the schema in
relax ng so these miscommunications are minimized going forward").

A FIM row is a document with one blank: prefix + middle + suffix (fim_transform.fim_unwrap) is the whole document
the row was cut from, and that document must be valid in its format. Most rows rebuild to a closed document; the
CUT kinds (CUT_KINDS) stop mid-document by design, right after the asked element, and are closed by their stack
of open tags before they are checked against the format's cut grammar. Corpora carry their format in
its docs_manifest.json ("schema"; the record corpora predate the key and are xml1); within a corpus, the x4: rows are
xml4 and the x5: rows xml5, the x2: rows the corpus's format (xml2, or xml3 under corpus_xml2's name-first flag), every other kind an
xml1 record row (the record rows xml2's corpora kept). The xml_plain bundles are checked document by document.

  ./.venv/bin/python schema_check.py --corpus ~/corpora/rock-olmo-training/v7/stage2yb [more ...] [--per-kind 2000]
  ./.venv/bin/python schema_check.py --doc some.xml --version xml4        # one file, one or more top-level elements
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lxml import etree  # noqa: E402

from fim_transform import fim_unwrap  # noqa: E402

SCHEMA_DIR = os.path.join(HERE, "schema")
VERSIONS = ("xml1", "xml2", "xml3", "xml4", "xml5", "xml6", "xml7", "xml8", "xml9", "xml10", "xml11", "xml12")
#: reserved tokens a format writes as is in its text that are not XML text: read as an element before parsing
#: (xml7's stop slot, corpus_xml7.STOP)
RESERVED = {"<|extra_id_0|>": "<stop/>"}
#: kinds whose document stops right after the blank's element (closed by their open-tag stack, then checked
#: against the version's -cut grammar)
CUT_KINDS = {"xml3": frozenset({"x2:name"})}
_TAG = re.compile(r"<(/?)([A-Za-z_][\w.-]*)(?:\s[^<>]*?)?(/?)>")


@functools.lru_cache(maxsize=None)
def grammar(version: str, cut: bool = False) -> etree.RelaxNG:
    name = f"{version}-cut" if cut else version
    return etree.RelaxNG(etree.parse(os.path.join(SCHEMA_DIR, f"{name}.rng")))


def rebuild(row: dict) -> str:
    """The whole document a FIM row was cut from."""
    prefix, middle, suffix, _ = fim_unwrap(row["prompt"] + row["completion"])
    return prefix + middle + suffix


def close_open(text: str) -> str:
    """`text` with the closing tags of whatever it leaves open, innermost first (a cut row's document)."""
    stack: list[str] = []
    for m in _TAG.finditer(text):
        closing, tag, empty = m.group(1), m.group(2), m.group(3)
        if empty:
            continue
        if closing:
            if stack and stack[-1] == tag:
                stack.pop()
        else:
            stack.append(tag)
    return text + "".join(f"</{t}>" for t in reversed(stack))


def top_level(text: str) -> list[etree._Element]:
    """The top-level elements of `text` (a row's document, or a bundle of several); raises XMLSyntaxError."""
    return [e for e in etree.fromstring(("<_doc>" + text + "</_doc>").encode()) if isinstance(e.tag, str)]  # no comments


def check(text: str, version: str, cut: bool = False) -> tuple[str, str]:
    """('valid' | 'invalid' | 'not-well-formed', the first error) for every top-level element of `text`."""
    for token, element in RESERVED.items():
        text = text.replace(token, element)
    if cut:
        text = close_open(text)
    try:
        roots = top_level(text)
    except etree.XMLSyntaxError as e:
        return "not-well-formed", str(e)
    if not roots:
        return "invalid", "no element"
    g = grammar(version, cut)
    for root in roots:
        if not g.validate(etree.ElementTree(root)):
            err = g.error_log.last_error
            return "invalid", f"{err.message} (element <{root.tag}>)" if err else "invalid"
        bad = assign_mismatch(root) or left_mismatch(root) or absent_mismatch(root)
        if bad:
            return "invalid", bad
    return "valid", ""


def assign_mismatch(root) -> str:
    """xml9's assign line: one digit a band of the block above; xml10's: band elements, each one of the block's, in
    block order, none twice. The grammar cannot count or compare, so this does. '' when consistent (or no assign)."""
    a = root.find("assign")
    if a is None:
        return ""
    items = root.findall("raman/band") if (a.get("content") or "bands") == "bands" else root.findall("libs/peak")
    written = a.findall("band")
    if written:
        block = [(b.text or "").strip() for b in items]
        pos = [(b.text or "").strip() for b in written]
        stray = [p for p in pos if p not in block]
        if stray:
            return f"assign: written band {stray[0]!r} is not in the block (element <assign>)"
        idx = [block.index(p) for p in pos]
        if idx != sorted(set(idx)):
            return "assign: written bands out of block order or repeated (element <assign>)"
        return ""
    digits = (a.text or "").split()
    return "" if len(digits) == len(items) else f"assign: {len(digits)} digits for {len(items)} {a.get('content') or 'bands'} (element <assign>)"


def left_mismatch(root) -> str:
    """xml11's diff line: every element written in <left> is one of the <elements> line above, none twice, in the
    line's own order. The grammar cannot compare the two lines, so this does. '' when consistent (or no <left>)."""
    left = root.find("left")
    if left is None or left.find("stop") is not None:
        return ""
    line, written = (root.findtext("elements") or "").split(), (left.text or "").split()
    stray = [e for e in written if e not in line]
    if stray:
        return f"left: written element {stray[0]!r} is not in the elements line (element <left>)"
    idx = [line.index(e) for e in written]
    return "" if idx == sorted(set(idx)) else "left: written elements out of the line's order or repeated (element <left>)"


def absent_mismatch(root) -> str:
    """xml12's check line: a written band is not one of the block's (it is absent from it), the bands ascend, none
    twice, at most three; a written element is not on the <elements> line, which the elements form must have, and the
    elements ascend. The grammar cannot compare the lines, so this does. '' when consistent (or no <absent>)."""
    a = root.find("absent")
    if a is None:
        return ""
    if a.get("content") == "elements":
        if root.find("elements") is None:
            return "absent: the elements form with no <elements> line (element <absent>)"
        if a.find("stop") is not None:
            return ""
        line, written = (root.findtext("elements") or "").split(), (a.text or "").split()
        on = [e for e in written if e in line]
        if on:
            return f"absent: written element {on[0]!r} is on the elements line (element <absent>)"
        return "" if written == sorted(set(written)) else "absent: written elements out of order or repeated (element <absent>)"
    if a.find("stop") is not None:
        return ""
    block = {(b.text or "").strip() for b in root.findall("raman/band")}
    pos = [(b.text or "").strip() for b in a.findall("band")]
    shown = [x for x in pos if x in block]
    if shown:
        return f"absent: written band {shown[0]!r} is in the block (element <absent>)"
    nums = [int(x.replace(" ", "")) for x in pos]
    if nums != sorted(set(nums)):
        return "absent: written bands out of position order or repeated (element <absent>)"
    return "" if len(nums) <= 3 else "absent: more than three bands written (element <absent>)"


def check_bundle(text: str, version: str) -> tuple[str, str]:
    """A reference bundle: each top-level document by its own root -- a <mineral> is an xml1 record (xml2's corpora
    bundle their kept records beside their samples under one header), a <sample> the bundle's format."""
    try:
        roots = top_level(text)
    except etree.XMLSyntaxError as e:
        return "not-well-formed", str(e)
    for root in roots:
        status, err = check(etree.tostring(root, encoding="unicode", with_tail=False), "xml1" if root.tag == "mineral" else version)
        if status != "valid":
            return status, err
    return ("valid", "") if roots else ("invalid", "no element")


def corpus_version(corpus: str) -> str:
    """The format a stage-2 corpus was built in (its docs_manifest's "schema"; the record corpora are xml1)."""
    p = os.path.join(corpus, "docs_manifest.json")
    v = json.load(open(p)).get("schema") if os.path.exists(p) else None
    return v if v in VERSIONS else "xml1"


def row_version(kind: str, corpus_fmt: str) -> str:
    if kind.startswith("x12:"):
        return "xml12"
    if kind.startswith("x11:"):
        return "xml11"
    if kind.startswith("x10:"):
        return "xml10"
    if kind.startswith("x9:"):
        return "xml9"
    if kind.startswith("x8:"):
        return "xml8"
    if kind.startswith("x7:"):
        return "xml7"
    if kind.startswith("x6:"):
        return "xml6"
    if kind.startswith("x5:"):
        return "xml5"
    if kind.startswith("x4:"):
        return "xml4"
    if kind.startswith("x2:"):
        return corpus_fmt
    return "xml1"


def audit(corpus: str, per_kind: int = 0, examples: int = 2) -> dict:
    """Every row (or the first `per_kind` of each kind) and every xml_plain bundle of a built corpus, checked."""
    fmt = corpus_version(corpus)
    by: dict = collections.defaultdict(lambda: {"version": "", "n": 0, "valid": 0, "invalid": 0, "not-well-formed": 0, "errors": []})
    seen: collections.Counter = collections.Counter()
    fim = os.path.join(corpus, "docs", "xml_fim.jsonl")
    if os.path.exists(fim):
        for line in open(fim, encoding="utf-8"):
            r = json.loads(line)
            kind = r.get("kind", "?")
            if per_kind and seen[kind] >= per_kind:
                continue
            seen[kind] += 1
            v = row_version(kind, fmt)
            status, err = check(rebuild(r), v, cut=kind in CUT_KINDS.get(v, ()))
            b = by[kind]
            b["version"], b["n"] = v, b["n"] + 1
            b[status] += 1
            if status != "valid" and len(b["errors"]) < examples:
                b["errors"].append({"id": r.get("ex_id"), "status": status, "error": err[:240], "middle": r["completion"][:160]})
    plain = os.path.join(corpus, "docs", "xml_plain.jsonl")
    if os.path.exists(plain):
        for i, line in enumerate(open(plain, encoding="utf-8")):
            if per_kind and i >= per_kind:
                break
            text = json.loads(line)["text"]
            head, _, body = text.partition("\n")
            v = {"[source: reference/xml8]": "xml8", "[source: reference/xml7]": "xml7", "[source: reference/xml6]": "xml6", "[source: reference/xml5]": "xml5", "[source: reference/xml4]": "xml4",
                 "[source: reference/xml3]": "xml3"}.get(head.strip(), fmt)  # fmt: skip
            status, err = check_bundle(body, v)
            b = by["xml_plain"]
            b["version"], b["n"] = v, b["n"] + 1
            b[status] += 1
            if status != "valid" and len(b["errors"]) < examples:
                b["errors"].append({"id": json.loads(line).get("doc_id"), "status": status, "error": err[:240]})
    return {"corpus": corpus, "format": fmt, "kinds": dict(by)}


def report(results: list[dict]) -> str:
    L = ["| corpus | format | kind | checked as | rows | valid | invalid | not well-formed |", "|---|---|---|---|---|---|---|---|"]
    for res in results:
        for kind, b in sorted(res["kinds"].items()):
            cut = " (cut)" if kind in CUT_KINDS.get(b["version"], ()) else ""
            L.append(f"| {os.path.basename(res['corpus'])} | {res['format']} | {kind} | {b['version']}{cut} | {b['n']:,} | {b['valid']:,} | "
                     f"{b['invalid']:,} | {b['not-well-formed']:,} |")
    bad = [(os.path.basename(res["corpus"]), k, e) for res in results for k, b in res["kinds"].items() for e in b["errors"]]
    if bad:
        L += ["", "First failures:"] + [f"- {c} {k} `{e['id']}` ({e['status']}): {e['error']}" for c, k, e in bad]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", nargs="*", default=[], help="built stage-2 corpus dirs (…/v7/stage2yb)")
    ap.add_argument("--per-kind", type=int, default=0, help="check the first N rows of each kind (0: every row)")
    ap.add_argument("--doc", help="one XML file to check")
    ap.add_argument("--version", choices=VERSIONS, help="the format of --doc")
    ap.add_argument("--cut", action="store_true", help="--doc is a cut row's document")
    ap.add_argument("--json", help="write the audit here")
    a = ap.parse_args()
    if a.doc:
        status, err = check(open(a.doc, encoding="utf-8").read(), a.version or "xml4", a.cut)
        print(status, err)
        return 0 if status == "valid" else 1
    results = [audit(os.path.expanduser(c), a.per_kind) for c in a.corpus]
    print(report(results))
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
    return 0 if all(b["valid"] == b["n"] for res in results for b in res["kinds"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
