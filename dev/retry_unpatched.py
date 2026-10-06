"""Retry re-translation patches that ended without patching (2026-10-05).

Six of 194 patches ended with the old English kept: four with one gap chunk
(the server's loop guard aborted it twice), one at numeric preservation 0.932,
one with an extra <img>. Re-arming alone repeats the result: within an epoch
the drain reuses every banked chunk and counts every banked failure toward the
chunk's cap. So for each paper this finds the OFFENDING chunks --

  gap      no banked translation (failures only)
  numeric  banked English keeps < 0.95 of the chunk's numbers
  img      <img> count differs from the source chunk
  rows     table row count differs from the source chunk (translation drops
           table rows: 2026-10-05 audit, ~1-2 % of rows in 44 of 531 papers)

-- removes their rows at the current epoch from the parts file (backed up
first), and re-arms the patch (retranslate True, retranslate_failed cleared,
written as the full merged record). The drain then translates only those
chunks. A paper with no offending chunk is reported and left alone.

    .venv/bin/python dev/retry_unpatched.py [--dry-run] [--keys K ...]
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.actions import translation_actions as ta  # noqa: E402
from agent.actions.scholarly_actions import (  # noqa: E402
    append_extraction_records,
    read_databank,
)
from agent.effects.local import LocalEffects  # noqa: E402
from agent.translation_rebank import chunks_from_plan  # noqa: E402

W = os.path.expanduser("~/corpora/ouroboros-spectra")
TDIR = os.path.join(W, "databank", "translations")


def _rows(t: str) -> int:
    return len(re.findall(r"<tr[\s>]", t))


def _imgs(t: str) -> int:
    return len(re.findall(r"<img\b", t))


def offending(src_chunks: list[str], lines: list[dict], epoch: int) -> dict[int, str]:
    n, src_len = len(src_chunks), None
    text: dict[int, str] = {}
    failed: set[int] = set()
    for d in lines:
        if (
            "idx" not in d
            or int(d.get("n", -1)) != n
            or int(d.get("attempt", -1)) != epoch
        ):
            continue
        src_len = src_len or d.get("src_len")
        i = int(d["idx"])
        if d.get("failed") or not str(d.get("text") or "").strip():
            failed.add(i)
        else:
            text[i] = str(d["text"])  # last banked wins, as in _load_parts
    out: dict[int, str] = {}
    for i, src in enumerate(src_chunks):
        if i not in text:
            if i in failed:
                out[i] = "gap"
            continue
        en = text[i]
        if _imgs(src) != _imgs(en):
            out[i] = f"img {_imgs(en)}!={_imgs(src)}"
        elif _rows(src) != _rows(en):
            out[i] = f"rows {_rows(en)}!={_rows(src)}"
        elif ta._numeric_preservation(src, en) < 0.95:
            out[i] = f"numeric {ta._numeric_preservation(src, en):.3f}"
    return out


async def main(a) -> None:
    fx = LocalEffects(W)
    bank = await read_databank(fx)
    keys = a.keys or sorted(k for k, r in bank.items() if r.get("retranslate_failed"))
    rearm = []
    for key in keys:
        rec = bank[key]
        src = open(os.path.join(W, rec["md_path"]), encoding="utf-8").read()
        plan = await ta._load_plan(fx, key, src)
        parts_p = os.path.join(TDIR, f"{key}.parts.jsonl")
        if plan is None or not os.path.exists(parts_p):
            print(f"{key[:60]}: no fitting plan -- skipped")
            continue
        chunks = chunks_from_plan(src, plan)
        raw = open(parts_p, encoding="utf-8").read().splitlines()
        lines = []
        for x in raw:
            try:
                lines.append(json.loads(x))
            except ValueError:
                lines.append({})
        epoch = int(rec.get("translate_epoch") or 0)
        bad = offending(chunks, lines, epoch)
        print(f"{key[:60]}: {len(chunks)} chunks, epoch {epoch}, was "
              f"'{rec['retranslate_failed'][:50]}' -> offending {bad}")  # fmt: skip
        if not bad or a.dry_run:
            continue
        keep = [
            x
            for x, d in zip(raw, lines)
            if not (
                "idx" in d
                and int(d.get("idx", -1)) in bad
                and int(d.get("attempt", -1)) == epoch
                and int(d.get("n", -1)) == len(chunks)
            )
        ]
        bdir = os.path.join(TDIR, "_retry_backup")
        os.makedirs(bdir, exist_ok=True)
        shutil.copy2(
            parts_p, os.path.join(bdir, f"{key}.{int(time.time())}.parts.jsonl")
        )
        tmp = parts_p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("\n".join(keep) + "\n")
        os.replace(tmp, parts_p)
        # translate_attempts back to 0: the drain counts rounds without
        # progress against it, and a re-armed patch that kept its old count
        # was ended after ONE failed round (the 2026-10-05 retry of 14).
        rearm.append(
            {**rec, "paper_key": key, "retranslate": True, "retranslate_failed": "",
             "translate_attempts": 0}  # fmt: skip
        )
    if rearm:
        await append_extraction_records(fx, rearm)
    print(f"re-armed {len(rearm)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keys", nargs="*")
    asyncio.run(main(ap.parse_args()))
