"""Restore the 7 page separators the 09-19 residual loop collapse swallowed in the
chapter-cut ORIGINAL of doi_10.25903_5b5f9837eec5f (PDF pages 241-248, 1-based: the
"Content has been removed due to copyright restrictions" placeholders).

The text restored is the pre-collapse OCR of those very pages, saved by the loop-repair
tool itself (databank/_loop_repair/backup/<key>.md, == the joined .part_ files). Nothing
comes from the PDF text layer (those pages have none). Dry run unless --apply.
"""
import json, os, re, shutil, sys, hashlib
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/home/lah-rb/Repos/ouroboros")
import pymupdf  # noqa: E402
from agent import ocr_loops as O  # noqa: E402
from tools import chapter_cut as C  # noqa: E402

KEY = "doi_10.25903_5b5f9837eec5f"
WS = Path.home() / "corpora/ouroboros-spectra"
SEP = O.PAGE_SEP
ORIG = WS / "databank/markdown/_chapter_cut" / f"{KEY}.md"
LIVE = WS / "databank/markdown" / f"{KEY}.md"
PROV = WS / "databank/chapter_cuts" / f"{KEY}.json"
LOOP_BK = WS / "databank/_loop_repair/backup" / f"{KEY}.md"
PDF = WS / "pdfs" / f"{KEY}.pdf"
apply = "--apply" in sys.argv

o = ORIG.read_text(encoding="utf-8")
b = LOOP_BK.read_text(encoding="utf-8")
prov = json.loads(PROV.read_text(encoding="utf-8"))
op, bp = o.split(SEP), b.split(SEP)
n_pdf = pymupdf.open(str(PDF)).page_count

# ── preconditions ────────────────────────────────────────────────────────
assert C.sha256(o) == prov["original_sha256"], "original does not match the record"
assert len(op) == 241 and len(bp) == 248 == n_pdf, (len(op), len(bp), n_pdf)
marker = op[240]
assert re.fullmatch(r" \*\[degenerate OCR run collapsed: 71 repeated words of 'Content has been removed due to copyrigh' — content at this location was not read\]\*", marker), marker
diff = [i for i in range(240) if op[i] != bp[i]]
assert diff == [6, 8], diff  # the two loop-repair re-OCR'd pages, nothing else
tail = bp[240:248]
assert all(re.fullmatch(r"Content has been removed\s+due to copyright restrictions", p) for p in tail), tail
# exactly the inverse of collapse_loops: out[:start] + " " + marker + out[end:]
start = len(SEP.join(op[:240]) + SEP)
assert o == o[:start] + marker and o[:start] == SEP.join(op[:240]) + SEP
new = o[:start] + SEP.join(tail)
np_ = new.split(SEP)
assert len(np_) == n_pdf == 248
assert np_[:240] == op[:240] and np_[240:] == tail
# the restored span is exactly what the whole-document collapse removed
assert new == SEP.join(op[:240]) + SEP + SEP.join(bp[240:])

# ── the cut record ───────────────────────────────────────────────────────
gran = C.granularity(prov.get("granularity"))
u_old = C.split_units(o, **gran)
u_new = C.split_units(new, **gran)
rec_units = prov["units"]
assert [(u["unit"], u["line_start"]) for u in u_old] == [(u["unit"], u["line_start"]) for u in rec_units]
assert [(u["unit"], u["line_start"]) for u in u_new] == [(u["unit"], u["line_start"]) for u in rec_units], "unit split shifts"
for uo, ur in zip(u_old, rec_units):
    for k in ("line_end", "chars", "est_tokens", "headings"):
        assert uo[k] == ur[k], (ur["unit"], k, uo[k], ur[k])
changes = []
new_units = []
for un, ur in zip(u_new, rec_units):
    upd = dict(ur)
    for k in ("line_end", "chars", "est_tokens", "headings"):
        if un[k] != ur[k]:
            changes.append((ur["unit"], k, ur[k], un[k]))
            upd[k] = un[k]
    new_units.append(upd)
cut_ids = set(prov["cut_units"])
assert prov["cut_tokens"] == sum(u["est_tokens"] for u in rec_units if u["unit"] in cut_ids)
assert prov["kept_tokens"] == sum(u["est_tokens"] for u in rec_units if u["unit"] in set(prov["kept_units"]))
new_cut_tokens = sum(u["est_tokens"] for u in new_units if u["unit"] in cut_ids)
new_kept_tokens = sum(u["est_tokens"] for u in new_units if u["unit"] in set(prov["kept_units"]))
assert new_kept_tokens == prov["kept_tokens"]

# the reduced text must not change (the restored pages lie in cut unit 20)
keep = {u["unit"] for u in rec_units if u.get("keep") is True}
dataset = frozenset(u["unit"] for u in rec_units if u.get("keep") == "dataset")
red_old, _ = C.reduce(o, u_old, keep, KEY, dataset, references=True)
red_new, _ = C.reduce(new, u_new, keep, KEY, dataset, references=True)
assert red_old == red_new, "reduced text would change"

stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
bk = WS / "databank/_page_audit_fix" / f"{stamp}_25903"
now = datetime.now(timezone.utc).isoformat()
new_prov = dict(prov)
new_prov["original_sha256"] = C.sha256(new)
new_prov["original_chars"] = len(new)
new_prov["units"] = new_units
new_prov["cut_tokens"] = new_cut_tokens
new_prov.setdefault("original_repairs", []).append({
    "at": now,
    "by": "page audit 2026-10-16 (doi_10.25903 follow-up)",
    "why": "the 09-19 loop repair's whole-document residual collapse (tools/pdf_extract/ocr_loop_repair.py) "
           "read PDF pages 241-248's eight identical 'Content has been removed due to copyright restrictions' "
           "placeholders as one loop and replaced them, with their 7 page separators, by one marker; "
           "the pages and separators are restored from the pre-collapse OCR (databank/_loop_repair/backup), "
           "so the original again has the PDF's 248 pages",
    "prior_original_sha256": prov["original_sha256"],
    "prior_original_chars": prov["original_chars"],
    "prior_pages": len(op), "pages": len(np_),
    "units_changed": sorted({c[0] for c in changes}),
    "prior_cut_tokens": prov["cut_tokens"],
    "backup": str(bk.relative_to(WS)),
})

print("pages", len(op), "->", len(np_), "(PDF", n_pdf, ")")
print("chars", len(o), "->", len(new), "lines", len(o.splitlines()), "->", len(new.splitlines()))
print("sha", prov["original_sha256"][:16], "->", new_prov["original_sha256"][:16])
print("unit changes", changes)
print("cut_tokens", prov["cut_tokens"], "->", new_cut_tokens, "kept_tokens", prov["kept_tokens"], "(unchanged)")
print("reduced text unchanged:", red_old == red_new, "live == reduced:", LIVE.read_text(encoding="utf-8") == red_old)
if not apply:
    print("dry run: nothing written")
    sys.exit(0)

bk.mkdir(parents=True, exist_ok=False)
shutil.copy2(ORIG, bk / ORIG.name)
shutil.copy2(PROV, bk / f"chapter_cuts__{PROV.name}")
# record first (nothing in the lanes reads it), the original (which the lanes read) last
tmp = PROV.with_name(PROV.name + ".tmp")
tmp.write_text(json.dumps(new_prov, ensure_ascii=False, indent=1), encoding="utf-8")
os.replace(tmp, PROV)
tmp = ORIG.with_name(ORIG.name + ".tmp")
tmp.write_text(new, encoding="utf-8")
shutil.copystat(bk / ORIG.name, tmp)  # keep the mode; mtime refreshed below
os.utime(tmp, None)
os.replace(tmp, ORIG)
assert C.sha256(ORIG.read_text(encoding="utf-8")) == json.loads(PROV.read_text(encoding="utf-8"))["original_sha256"]
print("written; backups in", bk)
