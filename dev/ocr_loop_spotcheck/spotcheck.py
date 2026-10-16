#!/usr/bin/env python3
"""Spot check: can a varied re-read fix quarantined OCR-loop repairs, or are the misses systematic?
(operator, 2026-10-16)

OvisOCR2 reads greedily, so a plain re-run repeats its read. For a sample of quarantined documents
(the backup looped too, the reads shared no text, the removed tail was too long, or the judge found real
content missing or garbled) each marked page is re-read under up to three variants, in order:

  A  dpi220   the page rendered at 220 dpi instead of 160 (greedy)
  B  halves   top and bottom halves (12 % overlap) read apart at 220 dpi and joined (greedy)
  C  t0.3     160 dpi, temperature 0.3 (sampling can leave a greedy repetition loop)

The first variant whose reads splice every marker goes to the same Sonnet judge; judged complete, the
document is released through the pipeline's own booking (ocr_loop_actions.book_release) -- the same bar
the lane holds. Otherwise the next variant. Every attempt is written to results.jsonl.

    .venv/bin/python dev/ocr_loop_spotcheck/spotcheck.py --keys K ... [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402

CORPUS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
OUT = Path(__file__).resolve().parent / "results.jsonl"
VARIANTS = ("dpi220", "halves", "t0.3")


def _read(endpoint: str, png: bytes, temperature: float = 0.0) -> str:
    q = "mutation V($r: VisionCompletionRequest!) { visionCompletion(request: $r) { text visionModel } }"
    r = {
        "prompt": M.PROMPT,
        "images": [{"url": "data:image/png;base64," + base64.b64encode(png).decode()}],
        "model": M.MODEL,
        "maxTokens": 16000,
        "temperature": temperature,
    }
    return M._gql(endpoint, q, {"r": r})["visionCompletion"].get("text") or ""


def _join(top: str, bottom: str) -> str:
    """Join two half-page reads, dropping the bottom's leading lines the top already ends with."""
    t = [ln for ln in top.splitlines() if ln.strip()]
    b = [ln for ln in bottom.splitlines() if ln.strip()]
    tail = {ln.strip() for ln in t[-8:]}
    k = 0
    while k < len(b) and k < 8 and b[k].strip() in tail:
        k += 1
    return "\n\n".join(t + b[k:])


def _render(doc, j: int, variant: str) -> list[bytes]:
    import pymupdf

    page = doc[j]
    if variant == "halves":
        r = page.rect
        cut = r.height * 0.56
        top = pymupdf.Rect(r.x0, r.y0, r.x1, cut)
        bottom = pymupdf.Rect(r.x0, r.height * 0.44, r.x1, r.y1)
        return [page.get_pixmap(dpi=220, clip=c).tobytes("png") for c in (top, bottom)]
    return [page.get_pixmap(dpi=220 if variant == "dpi220" else M.DPI).tobytes("png")]


def _variant_reads(
    endpoint: str, doc, pages_needed: list[int], variant: str
) -> dict[int, str]:
    reads = {}
    for j in pages_needed:
        pngs = _render(doc, j, variant)
        t = 0.3 if variant == "t0.3" else 0.0
        parts = [_read(endpoint, p, t) for p in pngs]
        reads[j] = _join(*parts) if len(parts) == 2 else parts[0]
    return reads


async def check(fx, key: str, rec: dict, apply: bool) -> dict:
    import pymupdf

    from agent.actions.cloud_escalation import escalate_agent

    endpoint = M.reader_endpoint()
    st = rec.get("ocr_loops") or {}
    md = (CORPUS / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages, marked = md.split(O.PAGE_SEP), O.marker_pages(md)
    pdf = M.pdf_file(CORPUS, key, rec)
    doc = pymupdf.open(str(pdf))
    where = M.pdf_pages_for(CORPUS, key, pages, marked, doc)
    if isinstance(where, str):
        return {"key": key, "skip": where}
    extra = M.furniture_pages(set(where.values()), doc.page_count)
    stage = CORPUS / ".agent" / "ocr_loop_spotcheck" / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    attempts = []
    for variant in VARIANTS:
        t0 = time.time()
        try:
            reads = await asyncio.to_thread(
                _variant_reads,
                endpoint,
                doc,
                sorted(set(where.values()) | extra),
                variant,
            )
        except Exception as e:  # noqa: BLE001
            attempts.append({"variant": variant, "outcome": f"read failed: {e}"[:200]})
            continue
        furniture = O.furniture_lines(reads)
        splices, new_pages, why = [], list(pages), ""
        for i in marked:
            repaired, done = O.repair_page(pages[i], reads[where[i]], furniture)
            for s in done:
                s.meta["page"] = i + 1
            if not done or not done[-1].ok:
                why = f"page {i + 1}: {done[-1].why if done else 'nothing to splice'}"
                break
            splices += done
            new_pages[i] = repaired
        row = {"variant": variant, "read_s": round(time.time() - t0, 1)}
        if why:
            attempts.append({**row, "outcome": "no splice", "why": why})
            continue
        for i in marked:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
        (stage / "repair.md").write_text(O.repair_brief(splices), encoding="utf-8")
        (stage / "BRIEF.md").write_text(O.JUDGE_BRIEF, encoding="utf-8")
        esc = await escalate_agent(
            fx, "Follow BRIEF.md in this directory.", purpose=M.JUDGE_PURPOSE,
            daily_cap=M.JUDGE_DAILY_CAP, working_dir=str(stage), max_turns=12, timeout_s=900,
        )  # fmt: skip
        verdicts = O.parse_judgement(esc.text, len(splices)) if esc.ok else None
        if verdicts is None:
            attempts.append({**row, "outcome": "judge unavailable or unparsed"})
            continue
        summary = [
            {"page": s.meta.get("page"), "mode": s.mode, "inserted_chars": len(s.inserted),
             "verdict": v["verdict"], "loop_kind": v.get("loop_kind", ""), "note": v.get("note", "")[:200]}
            for s, v in zip(splices, verdicts)
        ]  # fmt: skip
        ok = all(v["verdict"] == "complete" for v in verdicts)
        attempts.append(
            {**row, "outcome": "complete" if ok else "rejected", "repairs": summary}
        )
        if ok:
            if apply:
                res = await M.book_release(
                    fx, key, rec, md=md, new_md=O.PAGE_SEP.join(new_pages), marked=marked,
                    summary=summary, provenance={"spotcheck_variant": variant},
                )  # fmt: skip
                attempts[-1]["booked"] = res.get("outcome")
            break
    doc.close()
    out = {"key": key, "category": st.get("reason", "")[:80], "attempts": attempts}
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    return out


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(CORPUS))
    db = await read_databank(fx)
    M.ensure_reader(M.reader_endpoint())
    for key in a.keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "quarantined":
            print(json.dumps({"key": key, "skip": "not quarantined"}), flush=True)
            continue
        res = await check(fx, key, rec, a.apply)
        brief = [
            (x["variant"], x["outcome"], x.get("why", "")[:60])
            for x in res.get("attempts", [])
        ]
        print(json.dumps({"key": key, "attempts": brief, **({"skip": res["skip"]} if "skip" in res else {})},
                         ensure_ascii=False), flush=True)  # fmt: skip
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
