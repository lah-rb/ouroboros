#!/usr/bin/env python3
"""A Sonnet swarm checks the packs' Raman peaks against their papers (PROCEDURE §26; root venv).

The packs' values come from LLM extraction under the curator gates; a peak's phase label is a claim, not a
gold label (flagged-but-kept values audited 55 % correct). Before any pack peak becomes an xml2 training row
or a held-out real sample, one read-only Sonnet reader per paper checks every extracted Raman peak against
the paper itself:

  found      the wavenumber is reported in the paper for that sample (±1 cm-1)
  measured   measured in the paper's own work -- not quoted from a reference / database, not calculated
  phase      the mineral the PAPER assigns the band to (most specific species it supports, else a group, else null)
  sample     the sample it was measured on
and, per sample: every phase the paper reports in it (major first when stated), natural vs synthetic /
treated, ambient vs non-ambient conditions.

Papers: accepted packs with at least one Raman peak naming a record species (survey_pack_values.py), most
named peaks first. Each reader gets a work directory holding the paper (doc.md: the English markdown when the
paper was translated), peaks.json and TASK.md, and only Read / Grep / Glob (agent.actions.cloud_escalation's
reader: the model and effort come from the LLMVP boss entry). Results append to results.jsonl, one row per
paper; a rerun skips papers already answered. A provider limit ("session limit", returned as TEXT) latches the
swarm: no new paper starts, and the paper that hit it is not recorded.

  ../../.venv/bin/python pack_check_swarm.py select            # write papers.json
  ../../.venv/bin/python pack_check_swarm.py run --limit 3      # smoke
  setsid nohup ../../.venv/bin/python -u pack_check_swarm.py run --workers 8 > .../run.log 2>&1 & disown
  ../../.venv/bin/python pack_check_swarm.py report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # the repo root: agent.actions

WORKSPACE = Path("/mnt/rockolmo/corpora/ouroboros-spectra")
DATASET = WORKSPACE / "databank" / "dataset"
RECORDS = Path.home() / "corpora/rock-olmo-training/v7/stage2f/docs/xml_records.json"
OUT = Path.home() / "corpora/rock-olmo-training/v7/pack_check"
MAX_TURNS = 40
TIMEOUT_S = 1500
CHUNK = 150  # peaks per reader: a paper with more is checked in chunks (the indices stay the paper's own)

TASK = """# Check a paper's extracted Raman peaks

`doc.md` is a scientific paper (OCR'd: table columns may be misaligned). `peaks.json` holds the Raman peaks an
automated extractor attributed to this paper -- each with an index `i`, the wavenumber, and the sample / phase /
assignment text it extracted -- plus the extractor's sample list. Check every peak against `doc.md` (use Grep
for the numbers; read the tables and captions around them):

1. `found`: the wavenumber is reported in the paper for that sample, within 1 cm-1 (text, table or caption).
2. `measured`: it was measured in THIS paper's own work -- not quoted from a reference, database or earlier
   study, and not calculated (DFT, lattice dynamics).
3. `phase`: the mineral phase the PAPER assigns this band to, as the most specific mineral species name the
   paper supports ("Diopside", "Calcite"); a group name when the paper only gives a group ("clinopyroxene");
   null when the paper does not attribute it. The paper's attribution, never your own guess.
4. `sample`: the sample the band was measured on (the paper's own label).

Then, for every sample that at least one peak belongs to:
- `phases`: every mineral phase the paper reports in that sample, by any method (Raman, XRD, microscopy),
  major first when the paper says which is major;
- `natural`: true for natural material; false for synthetic, doped, treated, heated, pressurised, irradiated
  or otherwise prepared material;
- `ambient`: true when its Raman spectra were measured at room temperature and pressure.

Reply with ONLY this JSON -- no prose, no code fence:
{"peaks": [{"i": 0, "found": true, "measured": true, "phase": "Calcite", "sample": "S1", "note": ""}],
 "samples": [{"sample": "S1", "phases": ["Calcite", "Quartz"], "natural": true, "ambient": true}]}
Every peak index must appear once. Leave "note" empty unless something is wrong (at most 15 words).
"""
PROMPT = "Do the task in TASK.md (this directory). Your final message must be only the JSON it asks for."


def _species_rx(records: Path):
    recs = json.load(open(records))
    names = sorted({r["species"] for r in recs["trained"] + recs["untouched"]}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(n) for n in names if len(n) >= 4) + r")\b", re.I)


def _databank() -> dict[str, dict]:
    recs: dict[str, dict] = {}
    for fn in ("papers.jsonl", "extraction.jsonl"):
        p = WORKSPACE / "databank" / fn
        if not p.exists():
            continue
        for raw in open(p, "rb"):
            raw = raw.strip(b"\x00\r\n ")
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except ValueError:
                continue  # a torn tail
            if d.get("paper_key"):
                recs.setdefault(d["paper_key"], {}).update(d)
    return recs


def doc_path(row: dict) -> Path | None:
    for k in ("md_en_path", "md_path"):
        p = row.get(k)
        if p:
            q = Path(p) if os.path.isabs(p) else WORKSPACE / p
            if q.is_file():
                return q
    return None


def select(records: Path = RECORDS) -> list[dict]:
    """[{paper_key, named, peaks, doc}] for accepted packs with a peak naming a record species and a paper on disk."""
    rx, db = _species_rx(records), _databank()
    out = []
    for f in sorted(DATASET.glob("*.json")):
        try:
            p = json.load(open(f))
        except ValueError:
            continue
        if (p.get("review") or {}).get("status") != "accepted":
            continue
        peaks = [e for e in (p.get("data") or {}).get("raman_peak_wavenumber_cm-1") or [] if isinstance(e, dict)]
        named = sum(bool(rx.search(" ".join(str(e.get(k, "")) for k in ("phase", "sample", "assignment")))) for e in peaks)
        key = p.get("paper_key") or f.stem
        doc = doc_path(db.get(key, {}))
        if named and doc:
            out.append({"paper_key": key, "named": named, "peaks": len(peaks), "doc": str(doc)})
    out.sort(key=lambda r: (-r["named"], r["paper_key"]))
    return out


def jobs(papers: list[dict]) -> list[dict]:
    """One job per paper, or per CHUNK peaks of a longer paper: {**paper, job, lo, hi}."""
    out = []
    for p in papers:
        n = max(1, -(-p["peaks"] // CHUNK))
        for c in range(n):
            out.append({**p, "job": p["paper_key"] if n == 1 else f"{p['paper_key']}#{c}", "lo": c * CHUNK, "hi": (c + 1) * CHUNK})
    return out


def stage(paper: dict) -> Path:
    """The reader's work directory: doc.md, peaks.json (this job's peaks, paper indices), TASK.md."""
    p = json.load(open(DATASET / f"{paper['paper_key']}.json"))
    d = p.get("data") or {}
    peaks = [e for e in d.get("raman_peak_wavenumber_cm-1") or [] if isinstance(e, dict)]
    lo, hi = paper.get("lo", 0), paper.get("hi", len(peaks))
    samples = [{k: v for k, v in s.items() if k in ("sample_id", "description", "sample_type", "composition_formula", "location")}
               for s in d.get("samples") or [] if isinstance(s, dict)]  # fmt: skip
    work = OUT / "work" / paper.get("job", paper["paper_key"])[:150].replace("#", "__c")
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paper["doc"], work / "doc.md")
    (work / "TASK.md").write_text(TASK, encoding="utf-8")
    (work / "peaks.json").write_text(json.dumps({"title": p.get("title", ""), "peaks": [{"i": i, **e} for i, e in enumerate(peaks) if lo <= i < hi],
                                                 "samples": samples}, indent=1, ensure_ascii=False), encoding="utf-8")  # fmt: skip
    return work


def parse_reply(text: str) -> dict | None:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").split("\n", 1)[-1]
    i, j = t.find("{"), t.rfind("}")
    try:
        d = json.loads(t[i : j + 1])
    except ValueError:
        return None
    return d if isinstance(d, dict) and isinstance(d.get("peaks"), list) else None


async def check_one(paper: dict, sem: asyncio.Semaphore, latch: asyncio.Event, out_fh) -> None:
    from agent.actions.cloud_escalation import agent_command
    from agent.actions.cloud_limits import is_provider_limit

    async with sem:
        if latch.is_set():
            return
        work = stage(paper)
        t0 = time.time()
        proc = await asyncio.create_subprocess_exec(*agent_command(PROMPT, max_turns=MAX_TURNS), cwd=str(work),
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)  # fmt: skip
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), TIMEOUT_S)
        except asyncio.TimeoutError:
            proc.terminate()
            await proc.wait()
            stdout, stderr = b"", b"timed out"
        raw = stdout.decode("utf-8", "replace")
        try:
            data = json.loads(raw or "{}")
        except ValueError:
            data = {}
        text = str(data.get("result") or "") if isinstance(data, dict) else ""
        reply = parse_reply(text) if text else None
        # a limit only explains a FAILED run: a good reply quoting "429" (a Raman band) is no limit
        if reply is None and (is_provider_limit(text) or is_provider_limit(stderr.decode("utf-8", "replace"))
                              or (not text and is_provider_limit(raw))):
            latch.set()
            print(f"[{time.strftime('%H:%M:%S')}] PROVIDER LIMIT at {paper['job'][:60]}: latched ({(text or raw)[-120:]!r})", flush=True)
            return
        u = (data.get("usage") or {}) if isinstance(data, dict) else {}
        row = {"job": paper["job"], "paper_key": paper["paper_key"], "ok": reply is not None, "seconds": round(time.time() - t0, 1),
               "tokens_out": int(u.get("output_tokens") or 0), "reply": reply,
               "error": "" if reply is not None else (text or raw or stderr.decode("utf-8", "replace"))[-400:]}  # fmt: skip
        out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_fh.flush()
        n = len(reply["peaks"]) if reply else 0
        want = min(paper["hi"], paper["peaks"]) - paper["lo"]
        print(f"[{time.strftime('%H:%M:%S')}] {'ok ' if reply else 'BAD'} {row['seconds']:6.0f}s {n:4d}/{want:<4d} {paper['job'][:70]}", flush=True)


async def run(workers: int, limit: int, smallest: bool = False) -> int:
    papers = json.load(open(OUT / "papers.json"))
    if smallest:
        papers = sorted(papers, key=lambda p: (p["peaks"], p["paper_key"]))
    done = set()
    res = OUT / "results.jsonl"
    if res.exists():
        done = {json.loads(x)["job"] for x in open(res) if x.strip() and json.loads(x).get("ok")}
    todo = [j for j in jobs(papers) if j["job"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"[{time.strftime('%H:%M:%S')}] {len(papers)} papers, {len(done)} jobs done, {len(todo)} to check, {workers} workers", flush=True)
    sem, latch = asyncio.Semaphore(workers), asyncio.Event()
    with open(res, "a", encoding="utf-8") as fh:
        await asyncio.gather(*(check_one(p, sem, latch, fh) for p in todo))
    print(f"[{time.strftime('%H:%M:%S')}] {'LATCHED (provider limit): rerun to resume' if latch.is_set() else 'DONE'}", flush=True)
    return 2 if latch.is_set() else 0


def report() -> str:
    rows = {}
    for x in open(OUT / "results.jsonl"):
        r = json.loads(x)
        if r.get("ok") or r["job"] not in rows:
            rows[r["job"]] = r  # the last answered row per job
    ok = [r for r in rows.values() if r["ok"]]
    peaks = [p for r in ok for p in r["reply"]["peaks"] if isinstance(p, dict)]
    good = [p for p in peaks if p.get("found") and p.get("measured") and p.get("phase")]
    samples = [s for r in ok for s in r["reply"].get("samples") or [] if isinstance(s, dict)]
    multi = [s for s in samples if len(s.get("phases") or []) >= 2]
    return (f"jobs answered {len(ok)} / {len(rows)} attempted ({len({r['paper_key'] for r in ok})} papers); peaks judged {len(peaks)}: found {sum(bool(p.get('found')) for p in peaks)}, "
            f"measured {sum(bool(p.get('measured')) for p in peaks)}, found + measured + phase {len(good)}\n"
            f"samples {len(samples)}: multi-phase {len(multi)}, natural {sum(bool(s.get('natural')) for s in samples)}, "
            f"ambient {sum(bool(s.get('ambient')) for s in samples)}; mean {sum(r['seconds'] for r in ok) / max(1, len(ok)):.0f} s per paper")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("select", "run", "report"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smallest", action="store_true", help="smoke runs: the papers with the fewest peaks first")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "select":
        papers = select()
        (OUT / "papers.json").write_text(json.dumps(papers, indent=1), encoding="utf-8")
        print(f"{len(papers)} papers ({sum(p['named'] for p in papers)} named peaks, {sum(p['peaks'] for p in papers)} peaks) -> {OUT / 'papers.json'}")
        return 0
    if a.cmd == "run":
        return asyncio.run(run(a.workers, a.limit, a.smallest))
    print(report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
