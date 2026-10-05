"""Restore md_path (and wiped translation fields) that partial sidecar rows erased.

Found 2026-10-05: 195 records had their OCR markdown on disk at the canonical
databank/markdown/<key>.md but no md_path -- bulk partial rows (2026-09-02,
09-06, 09-19) replaced their sidecar records. md_path gates translation
selection (seven accepted theses never translated), the training-corpus
builders (emit.py, corpus_stage1.py skip accepted papers without it) and the
repair worklists. Six had a gated .en.md whose translated / md_en_path /
translation_quality fields went with it.

Restores md_path to the canonical file; restores the translation fields only
from that paper's own last historical row that carried md_en_path. Backs up
every touched merged record first, appends FULL merged records, then re-checks
after a minute and re-applies any a live lane overwrote.

    .venv/bin/python dev/repair_lost_md_path.py [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.actions.scholarly_actions import (  # noqa: E402
    append_extraction_records,
    read_databank,
)
from agent.effects.local import LocalEffects  # noqa: E402

W = os.path.expanduser("~/corpora/ouroboros-spectra")
OUT = os.path.join(W, "databank", "_md_path_repair")
TR_FIELDS = ("md_en_path", "translated", "translation_quality", "translate_epoch")


def _lost(bank: dict) -> list[str]:
    return sorted(
        k
        for k, r in bank.items()
        if not r.get("md_path")
        and os.path.exists(os.path.join(W, "databank", "markdown", f"{k}.md"))
    )


def _last_translation_rows(keys: set[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(os.path.join(W, "databank", "extraction.jsonl"), errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("paper_key") in keys and r.get("md_en_path"):
                out[r["paper_key"]] = r
    return out


def _rows(bank: dict, keys: list[str], hist: dict[str, dict]) -> list[dict]:
    rows = []
    for k in keys:
        row = {**bank[k], "paper_key": k, "md_path": f"databank/markdown/{k}.md"}
        en = os.path.join(W, "databank", "markdown", f"{k}.en.md")
        if os.path.exists(en) and not bank[k].get("md_en_path") and k in hist:
            for f in TR_FIELDS:
                if f in hist[k]:
                    row[f] = hist[k][f]
        rows.append(row)
    return rows


async def main(dry_run: bool) -> None:
    fx = LocalEffects(W)
    bank = await read_databank(fx)
    keys = _lost(bank)
    with_en = {k for k in keys if os.path.exists(os.path.join(W, "databank", "markdown", f"{k}.en.md"))}
    hist = _last_translation_rows(with_en)
    print(f"lost md_path: {len(keys)} | with .en.md: {len(with_en)} | translation row found: {len(hist)}")
    if dry_run:
        return
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with open(os.path.join(OUT, f"backup_{stamp}.jsonl"), "w") as fh:
        for k in keys:
            fh.write(json.dumps(bank[k], ensure_ascii=False) + "\n")
    await append_extraction_records(fx, _rows(bank, keys, hist))
    print(f"appended {len(keys)} restored records (backup_{stamp}.jsonl)")
    time.sleep(60)
    bank = await read_databank(fx)
    again = [k for k in keys if not bank.get(k, {}).get("md_path")]
    if again:
        await append_extraction_records(fx, _rows(bank, again, hist))
    print(f"re-check: {len(again)} overwritten by a live lane, re-applied")
    left = _lost(await read_databank(fx))
    print(f"lost md_path now: {len(left)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    asyncio.run(main(ap.parse_args().dry_run))
