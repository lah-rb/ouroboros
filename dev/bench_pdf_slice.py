"""Can the boss model slice a long PDF BEFORE OCR? Page ranges from the raw text layer, scored against the cut
Sonnet planned on the OCR'd markdown (operator, 2026-10-12).

WHY. Stage B cuts oversize documents to their corpus-worthy chapters. Cutting the PDF before OCR saves the OCR
of every cut page (15-50 minutes a thesis), but the model then reads the raw text layer -- no headings, no
tables, running heads and page furniture mixed in -- where the OCR-to-markdown stage would have cleaned the
document first. This measures that capability threshold. If it fails, the fallback test is Sonnet vs muse
cutting the OCR'd markdown.

REFERENCE: the 2026-10-11 oversize review (~/tmp/oversize_2/plans; tool-using Sonnet agents reading the
markdown) as APPLIED: databank/chapter_cuts/<key>.json gives each unit's line range and keep / dataset / cut,
and the pre-cut original (databank/markdown/_chapter_cut/<key>.md) keeps the OCR's page separators, so each
unit maps to PDF pages (42 of 43 documents agree with the PDF's page count within 2). A page is KEPT when at
least 30% of its characters sit in kept or dataset units. The three content denials of that review join as
all-cut references.

INPUT (one escalated call, the stage A path): a PAGE MAP from the PDF text layer -- every page's size, table
and figure markers, opening text and heading-like lines -- plus the opening pages and the table of contents in
full, and the charters. OUTPUT: verdict + kept page ranges + dataset page ranges.

METRICS per document: kept-content recall (reference-kept characters on pages the slice keeps; the safety
number), slice precision, and pages the slice would OCR (the saving).

    .venv/bin/python dev/bench_pdf_slice.py refs
    .venv/bin/python dev/bench_pdf_slice.py run [--concurrency 3]
    .venv/bin/python dev/bench_pdf_slice.py report
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import glob
import json
import os
import re
import sys
import time

ROOT_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_REPO)

WS = os.path.expanduser("~/corpora/ouroboros-spectra")
OUT = os.path.expanduser(os.environ.get("BENCH_OUT", "~/tmp/pdf_slice_bench"))
PLANS = os.path.expanduser("~/tmp/oversize_2/plans")
PAGE_SEP = "\n\n---\n\n"
KEEP_SHARE = 0.30

_HEAD = re.compile(
    r"^(?:(?:chapter|chapitre|kapitel|cap[ií]tulo|capitolo|part|partie|teil|appendix|annexe?|anhang|ap[ée]ndice|"
    r"references|r[ée]f[ée]rences|bibliograph\w*|literatur\w*|introduction|einleitung|conclusions?|"
    r"schlussfolgerung\w*|abstract|r[ée]sum[ée]|zusammenfassung|resumen|summary|acknowledg\w*|remerciements|"
    r"danksagung|agradecimientos|contents|table des mati[èe]res|inhaltsverzeichnis|[ií]ndice)\b"
    r"|\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+\S|[IVX]{1,4}\.\s+\S|第[0-9一二三四五六七八九十]+章)",
    re.I,
)
_TOC = re.compile(
    r"(table of contents|contents|índice|indice|sumario|содержание|оглавление|目次|目\s*次|"
    r"table des matières|sommaire|inhaltsverzeichnis|indice generale|spis treści)",
    re.I,
)


# ── reference ───────────────────────────────────────────────────────────


def ref_pages(key: str) -> dict | None:
    """{pages, kept: [page...], dataset: [...], kept_chars_by_page: {p: n}} from the applied cut."""
    prov_path = f"{WS}/databank/chapter_cuts/{key}.json"
    orig = f"{WS}/databank/markdown/_chapter_cut/{key}.md"
    if not (os.path.exists(prov_path) and os.path.exists(orig)):
        return None
    prov = json.load(open(prov_path))
    md = open(orig, encoding="utf-8").read()
    seps = [m.start() for m in re.finditer(re.escape(PAGE_SEP), md)]
    line_starts = [0] + [m.end() for m in re.finditer("\n", md)]
    n_pages = len(seps) + 1
    total = [0] * (n_pages + 1)
    kept = [0] * (n_pages + 1)
    data = [0] * (n_pages + 1)
    for u in prov["units"]:
        a = (
            line_starts[u["line_start"] - 1]
            if u["line_start"] - 1 < len(line_starts)
            else len(md)
        )
        b = line_starts[u["line_end"]] if u["line_end"] < len(line_starts) else len(md)
        pos = a
        while pos < b:
            p = bisect.bisect_right(seps, pos)  # 0-based page index
            end = min(b, seps[p] if p < len(seps) else len(md))
            n = max(0, end - pos)
            total[p + 1] += n
            if u["keep"] is True:
                kept[p + 1] += n
            elif u["keep"] == "dataset":
                data[p + 1] += n
            pos = end + (len(PAGE_SEP) if p < len(seps) and end == seps[p] else 0)
            if end == pos and n == 0:
                pos += 1
    kept_pages = [
        p
        for p in range(1, n_pages + 1)
        if total[p] and (kept[p] + data[p]) / total[p] >= KEEP_SHARE
    ]
    data_pages = [p for p in kept_pages if data[p] >= kept[p]]
    return {"pages": n_pages, "kept": kept_pages, "dataset": data_pages,
            "kept_chars": {p: kept[p] + data[p] for p in range(1, n_pages + 1) if kept[p] + data[p]}}  # fmt: skip


def refs() -> None:
    import pymupdf

    os.makedirs(OUT, exist_ok=True)
    items = []
    for p in sorted(glob.glob(f"{PLANS}/*.json")):
        plan = json.load(open(p))
        key, verdict = plan["paper_key"], plan["verdict"]
        pdf = f"{WS}/pdfs/{key}.pdf"
        if not os.path.exists(pdf):
            continue
        n_pdf = pymupdf.open(pdf).page_count
        if verdict in ("cut", "unsure"):
            r = ref_pages(key)
            if r is None:
                continue  # not applied (refused: a translation existed)
        elif verdict == "deny":
            r = {"pages": n_pdf, "kept": [], "dataset": [], "kept_chars": {}}
        else:
            continue  # wrong documents: identity's business, not a slice
        items.append({"key": key, "verdict": verdict, "pdf": pdf, "pdf_pages": n_pdf, "ref": r,
                      "title": plan.get("what_it_is", "")})  # fmt: skip
    # the MINAR proceedings (special plan, cut to the record's article)
    k = "doi_10.47832_minarcongress4-6"
    r = ref_pages(k)
    if r and os.path.exists(f"{WS}/pdfs/{k}.pdf"):
        items.append({"key": k, "verdict": "cut", "pdf": f"{WS}/pdfs/{k}.pdf",
                      "pdf_pages": pymupdf.open(f"{WS}/pdfs/{k}.pdf").page_count, "ref": r,
                      "title": "proceedings volume holding the record's LIBS article"})  # fmt: skip
    json.dump(items, open(f"{OUT}/refs.json", "w"), ensure_ascii=False, indent=0)
    off = [i["key"][:40] for i in items if abs(i["ref"]["pages"] - i["pdf_pages"]) > 2]
    print(f"{len(items)} references ({sum(1 for i in items if i['verdict'] == 'deny')} denials); "
          f"page-count mismatch >2: {off}")  # fmt: skip


# ── the page map ────────────────────────────────────────────────────────


def page_map(pdf: str) -> tuple[str, int]:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        n = doc.page_count
        rows, front, toc = [], [], ""
        for i in range(n):
            try:
                t = doc[i].get_text()
            except Exception:  # noqa: BLE001
                t = ""
            lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
            body = re.sub(r"\s+", " ", t).strip()
            heads = [ln[:90] for ln in lines if 3 <= len(ln) <= 90 and _HEAD.match(ln)][
                :4
            ]
            tables = len(
                re.findall(r"\b(?:table|tableau|tabelle|tabla|tabella)\s*\d", t, re.I)
            )
            figs = len(
                re.findall(
                    r"\b(?:fig(?:ure|\.)?|abb(?:ildung|\.)?|figura)\s*\d", t, re.I
                )
            )
            marks = (
                f"{len(body)}c"
                + (f", {tables} table refs" if tables else "")
                + (f", {figs} fig refs" if figs else "")
            )
            head = " | ".join(heads)
            rows.append(
                f"p{i + 1} [{marks}] {body[:160]}"
                + (f"  || HEADINGS: {head}" if head else "")
            )
            if i < 3:
                front.append(f"--- page {i + 1} ---\n{body[:1500]}")
            if not toc and i < 25 and _TOC.search(body[:400]):
                nxt = (
                    re.sub(r"\s+", " ", doc[i + 1].get_text()).strip()[:3000]
                    if i + 1 < n
                    else ""
                )
                toc = (
                    f"--- page {i + 1} ---\n{body[:3500]}\n--- page {i + 2} ---\n{nxt}"
                )
    parts = ["=== OPENING PAGES ===\n" + "\n".join(front)]
    if toc:
        parts.append("=== TABLE OF CONTENTS ===\n" + toc)
    parts.append("=== PAGE MAP (every page: size, table/figure references, opening text, heading-like lines) ===\n"
                 + "\n".join(rows))  # fmt: skip
    return "\n\n".join(parts), n


def page_map_md(key: str) -> tuple[str, int]:
    """The SAME page map, built from the OCR'd markdown (the pre-cut original keeps its page separators):
    the control that separates "the raw text layer is too hard" from planner variance.
    """
    path = f"{WS}/databank/markdown/_chapter_cut/{key}.md"
    if not os.path.exists(path):
        path = f"{WS}/databank/markdown/{key}.md"
    pages = open(path, encoding="utf-8").read().split(PAGE_SEP)
    rows, front, toc = [], [], ""
    for i, t in enumerate(pages):
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        body = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)).strip()
        heads = [ln.lstrip("#").strip()[:90] for ln in lines if ln.startswith("#")][:4]
        tables = t.count("<table")
        figs = t.count("<img")
        marks = (
            f"{len(body)}c"
            + (f", {tables} tables" if tables else "")
            + (f", {figs} figures" if figs else "")
        )
        head = " | ".join(heads)
        rows.append(
            f"p{i + 1} [{marks}] {body[:160]}"
            + (f"  || HEADINGS: {head}" if head else "")
        )
        if i < 3:
            front.append(f"--- page {i + 1} ---\n{body[:1500]}")
        if not toc and i < 25 and _TOC.search(body[:400]):
            nxt = (
                re.sub(r"\s+", " ", pages[i + 1]).strip()[:3000]
                if i + 1 < len(pages)
                else ""
            )
            toc = f"--- page {i + 1} ---\n{body[:3500]}\n--- page {i + 2} ---\n{nxt}"
    parts = ["=== OPENING PAGES ===\n" + "\n".join(front)]
    if toc:
        parts.append("=== TABLE OF CONTENTS ===\n" + toc)
    parts.append(
        "=== PAGE MAP (every page: size, tables/figures, opening text, headings) ===\n"
        + "\n".join(rows)
    )
    return "\n\n".join(parts), len(pages)


SLICE_PROMPT = """You are planning which PAGES of a long document get OCR'd for a training corpus. OCR is expensive (about 10 seconds a page), so pages the corpus will not use should not be OCR'd at all.

The corpus trains small language models to read and interpret measured spectra and diffraction data of minerals, rocks, regolith, pigments and related materials. These are its charters:

<charters>
{charters}
</charters>

It is used in two stages:
- Stage 1, continued pre-training on TEXT: the document's own methods, measurements and their interpretation; concise technique theory; context tied directly to the measured materials. Transfer material (the corpus's techniques on other materials, as the charters define) belongs here.
- Stage 2, recall of facts: DATASET-quality material only -- measured values on named samples, each labelled with quantity and unit -- such as appendices of analyses and tables of measurements.

Cut (do not OCR): front matter (title pages, acknowledgements, lists of figures/tables/abbreviations, the table of contents itself, a second-language abstract when the main one is kept); reference lists; generic introductions and literature reviews that are not technique exposition; history, policy, economics; chapters on subjects outside every charter; another author's work bound into a collection.

The document is "{title}", {pages} pages. You get its opening pages, its table of contents when one was found, and a PAGE MAP: one line per PDF page with its size in characters, how many table and figure references it holds, its first 160 characters and any heading-like lines. Page numbers are PDF page numbers (1 = the first page of the file), which can differ from the printed page numbers in the table of contents: use the page map's headings to place each chapter.

Decide:
- "verdict": "cut" (some pages are corpus material: keep only those), "deny" (nothing is), "unsure" (cannot tell; then keep generously).
- "keep_pages": the PDF page ranges to OCR for stage 1, as [first, last] pairs, inclusive.
- "dataset_pages": the PDF page ranges to OCR for stage 2 (appendices of measurements, large data tables).
- "notes": one or two sentences on what you kept and why.

A range that starts or ends inside a chapter is fine; when a chapter boundary is uncertain, keep the page on either side. Answer with ONE JSON object and nothing else:
{{"verdict": "...", "keep_pages": [[a, b], ...], "dataset_pages": [[a, b], ...], "notes": "..."}}

<document>
{packet}
</document>"""


def parse_slice(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

    def ranges(v):
        out = set()
        for r in v or []:
            try:
                a, b = int(r[0]), int(r[-1])
            except (TypeError, ValueError, IndexError):
                continue
            out.update(range(min(a, b), max(a, b) + 1))
        return out

    return {"verdict": str(d.get("verdict", "")), "keep": sorted(ranges(d.get("keep_pages"))),
            "dataset": sorted(ranges(d.get("dataset_pages"))), "notes": str(d.get("notes", ""))[:400]}  # fmt: skip


async def run(concurrency: int, source: str = "pdf") -> None:
    from agent.actions import long_doc_screen as lds
    from agent.actions.charters import active_charters
    from agent.actions.cloud_escalation import escalate
    from agent.effects.local import LocalEffects

    items = json.load(open(f"{OUT}/refs.json"))
    fx = LocalEffects(WS)
    charters = lds.charter_text(await active_charters(fx))
    out_path = f"{OUT}/slice_sonnet{'' if source == 'pdf' else '_md'}.jsonl"
    done = (
        {json.loads(x)["key"] for x in open(out_path)}
        if os.path.exists(out_path)
        else set()
    )
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    async def one(it):
        async with sem:
            packet, n = (
                page_map(it["pdf"]) if source == "pdf" else page_map_md(it["key"])
            )
            prompt = SLICE_PROMPT.format(
                charters=charters,
                title=it["title"] or it["key"],
                pages=n,
                packet=packet,
            )
            t0 = time.time()
            r = await escalate(
                fx, prompt, purpose="pdf_slice_bench", daily_cap=300, max_tokens=4000
            )
            plan = parse_slice(r.text) if r.ok else None
            row = {"key": it["key"], "ok": bool(plan), "plan": plan, "error": r.error or r.skipped,
                   "seconds": round(time.time() - t0, 1), "prompt_chars": len(prompt),
                   "tokens": [r.tokens_in, r.tokens_out], "text": r.text[:1500]}  # fmt: skip
            async with lock:
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{it['key'][:50]}: ok={row['ok']} {row['seconds']} s {len(prompt)} chars",
                flush=True,
            )

    todo = [i for i in items if i["key"] not in done]
    print(f"{len(todo)} to slice ({len(done)} done)", flush=True)
    await asyncio.gather(*(one(i) for i in todo))


def report(source: str = "pdf") -> None:
    items = {i["key"]: i for i in json.load(open(f"{OUT}/refs.json"))}
    path = f"{OUT}/slice_sonnet{'' if source == 'pdf' else '_md'}.jsonl"
    rows = {r["key"]: r for r in (json.loads(x) for x in open(path))}
    tot_pages = ocr_pages = ref_kept_pages = 0
    recalls, rows_out = [], []
    verdict_agree = 0
    for k, it in items.items():
        r = rows.get(k)
        if not r or not r["ok"]:
            rows_out.append(
                (k, "FAILED", it["verdict"], r.get("error") if r else "not run")
            )
            continue
        ref = it["ref"]
        kc = {int(p): c for p, c in ref["kept_chars"].items()}
        sl = set(r["plan"]["keep"]) | set(r["plan"]["dataset"])
        ref_set = set(ref["kept"])
        tot_chars = sum(kc.values())
        rec = (
            sum(c for p, c in kc.items() if p in sl) / tot_chars
            if tot_chars
            else (1.0 if not sl else 1.0)
        )
        prec = len(sl & ref_set) / len(sl) if sl else (1.0 if not ref_set else 0.0)
        tot_pages += it["pdf_pages"]
        ocr_pages += len(sl)
        ref_kept_pages += len(ref_set)
        v = r["plan"]["verdict"]
        agree = (v == "deny") == (it["verdict"] == "deny")
        verdict_agree += agree
        if tot_chars:
            recalls.append(rec)
        rows_out.append((k, f"recall {rec:.0%} precision {prec:.0%} slice {len(sl)}/{it['pdf_pages']}pp "
                            f"ref {len(ref_set)}pp", f"{it['verdict']}->{v}", r["seconds"]))  # fmt: skip
    print(
        f"{len(rows)} sliced of {len(items)}; verdict deny/keep agreement {verdict_agree}/{len(rows)}"
    )
    if recalls:
        rs = sorted(recalls)
        print(
            f"kept-content recall: mean {sum(rs) / len(rs):.0%}, median {rs[len(rs) // 2]:.0%}, "
            f"worst {rs[0]:.0%}; docs >= 90%: {sum(1 for x in rs if x >= 0.9)}/{len(rs)}"
        )
    print(f"pages to OCR: slice {ocr_pages:,} of {tot_pages:,} ({ocr_pages / max(1, tot_pages):.0%}); "
          f"the reference kept {ref_kept_pages:,}")  # fmt: skip
    for row in sorted(rows_out, key=lambda x: x[1]):
        print("  ", row[0][:55], "|", *row[1:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("refs")
    r = sub.add_parser("run")
    r.add_argument("--concurrency", type=int, default=3)
    r.add_argument("--source", choices=("pdf", "md"), default="pdf")
    rp = sub.add_parser("report")
    rp.add_argument("--source", choices=("pdf", "md"), default="pdf")
    a = ap.parse_args()
    if a.cmd == "refs":
        refs()
    elif a.cmd == "run":
        asyncio.run(run(a.concurrency, a.source))
    else:
        report(a.source)


if __name__ == "__main__":
    main()
