#!/usr/bin/env python3
"""Sonnet translates the chunks a retired translation patch could not (operator, 2026-10-16).

A patch books with at most _PATCH_MAX_GAPS chunks left in the source language (operator, 2026-10-05). Beyond
that it is retired (`retranslate_failed: "N of M chunks would be gaps"`): the English translated from the
damaged source stands, the pack cut from it stands, and an OCR-loop repair's `repack_after_patch` never
fires. Seven of the 2026-10-16 OCR-loop patches retired this way, 3-5 gap chunks each, nearly all the hard
cases the drain's own model fails on: tables, number-only tables, CJK labels, untranslated Cyrillic.

Here the reader (boss-sonnet-reader, read-only) translates each missing chunk under the drain's own
constraints (prompts/scraper/translate_chunk.yaml). Every answer goes through the drain's per-chunk check
(translation_actions._span_problem after unfence + reinsert_missing_imgs); a truncated, table-broken or
non-English answer is never banked, the drain's rule. Passing chunks are banked at the paper's epoch (the
row carries `filled_by`), then the patch is re-armed (`retranslate` true, the failure cleared): the drain
assembles it, gates the whole paper and books it as usual, queuing the repack.

    .venv/bin/python dev/translation_gaps/fill_gaps.py [--keys K ...] [--list | --apply]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.actions import translation_actions as T  # noqa: E402
from agent.actions.cloud_escalation import escalate_agent, reader_cli  # noqa: E402
from agent.language import strip_table_decoration  # noqa: E402
from agent.translation_rebank import chunks_from_plan, plan_fits  # noqa: E402

WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
PURPOSE, CAP = "translation_gap_fill", 40
OUT = Path(__file__).resolve().parent / "results.jsonl"
REPO = Path(__file__).resolve().parents[2]
#: The drain never banks these (translation_actions.translate_text): content lost or the wrong language.
BLOCKED = ("output truncated", "table", "tables", "output not English")
#: Source characters per reader call: the replies stay well inside one answer.
GROUP_CHARS = 30_000
_ANSWER_RE = re.compile(r"<<<CHUNK (\d+)>>>[ \t]*\n(.*?)\n[ \t]*<<<END \1>>>", re.S)


def _rules() -> str:
    """The drain's translator role and constraints, verbatim from its prompt template."""
    import yaml

    spec = yaml.safe_load((REPO / "prompts/scraper/translate_chunk.yaml").read_text())
    by_id = {s["id"]: s["content"] for s in spec["sections"]}
    return by_id["system_role"].strip() + "\n\n" + by_id["constraints"].strip()


BRIEF = """{rules}

The chunks are the files `chunk_<N>.md` in this directory: read each one and translate ALL of it (every
chunk listed below). Chunks: {listing}.

Answer with ONLY the translations, each between its own markers, nothing before, between or after them:

<<<CHUNK N>>>
(the English markdown of chunk N)
<<<END N>>>
"""


def _bank_state(key: str, src: str) -> tuple[list[int], int] | None:
    """(the bank's PLAN, its chunk count) when the plan tiles this source, else None."""
    path = WS / T._parts_path(key)
    plan = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "plan" in row:
            plan = row
    if not plan or plan.get("src_len") != len(src) or not plan_fits(src, plan["plan"]):
        return None
    return plan["plan"], len(plan["plan"])


async def fill(fx, key: str, rec: dict, apply: bool, listing: bool = False) -> dict:
    src = (WS / rec["md_path"]).read_text(encoding="utf-8")
    state = _bank_state(key, src)
    if state is None:
        return {"key": key, "skip": "the bank holds no plan for the current source"}
    plan, n = state
    epoch = int(rec.get("translate_epoch") or 0)
    raw = chunks_from_plan(src, plan)
    # the drain's cleaning: what it prompts with and checks against
    chunks = [strip_table_decoration(T.collapse_source_loops(c)[0]) for c in raw]
    done = await T._load_parts(fx, key, n, len(src), epoch)
    ref = T.reference_chunk_indices(src, raw)
    # A REFERENCE LIST RIDES THROUGH UNTRANSLATED, as the drain does: copied, never sent to a model (a
    # chapter's list after a page break was missed by the drain's detector until 2026-10-16).
    ride = {i: chunks[i] for i in sorted(ref) if i not in done}
    missing = [i for i in range(n) if i not in done and i not in ref]
    if not missing and not ride:
        return {"key": key, "skip": "no chunk is missing"}
    if listing:
        return {"key": key, "chunks": n, "epoch": epoch, "ride": sorted(ride),
                "missing": {i: len(chunks[i]) for i in missing}}  # fmt: skip
    stage = WS / ".agent" / "translation_gaps" / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    groups, cur, size = [], [], 0
    for i in missing:
        if cur and size + len(chunks[i]) > GROUP_CHARS:
            groups.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += len(chunks[i])
    if cur:
        groups.append(cur)
    answers: dict[int, str] = {}
    notes = []
    for g in groups:
        for i in g:
            (stage / f"chunk_{i}.md").write_text(chunks[i], encoding="utf-8")
        (stage / "BRIEF.md").write_text(
            BRIEF.format(rules=_rules(), listing=", ".join(f"chunk_{i}.md" for i in g)),
            encoding="utf-8",
        )
        esc = await escalate_agent(
            fx,
            "Follow BRIEF.md in this directory.",
            purpose=PURPOSE,
            daily_cap=CAP,
            working_dir=str(stage),
            max_turns=10 + 2 * len(g),
            timeout_s=900 + 300 * len(g),
        )
        if not esc.ok:
            notes.append(
                f"chunks {g}: reader unavailable: {(esc.error or esc.skipped)[:120]}"
            )
            continue
        got = {int(m.group(1)): m.group(2) for m in _ANSWER_RE.finditer(esc.text or "")}
        if not set(g) <= set(got):
            (stage / f"reply_{g[0]}.txt").write_text(esc.text or "", encoding="utf-8")
            notes.append(
                f"chunks {sorted(set(g) - set(got))}: no answer in the reply (kept)"
            )
        answers.update({i: t for i, t in got.items() if i in g})
    banked, refused = {}, {}
    for i, text in sorted(answers.items()):
        text = T.unfence(chunks[i], text)
        text, _ = T.reinsert_missing_imgs(chunks[i], text)
        problem = (
            T._span_problem(chunks[i], text)
            if text.strip()
            else "empty translation text"
        )
        if problem.startswith(BLOCKED) or problem == "empty translation text":
            refused[i] = problem
        else:
            banked[i] = text
            if problem:
                notes.append(
                    f"chunk {i}: banked with '{problem}' (the assembly gate decides)"
                )
    by = reader_cli()[1]
    now = datetime.now(timezone.utc).isoformat()
    out = {
        "key": key,
        "chunks": n,
        "missing": missing,
        "ride": sorted(ride),
        "banked": sorted(banked),
        "refused": refused,
        "notes": notes,
    }
    if apply and (banked or ride):
        # BANK FIRST, RE-ARM LAST: no lane sees the patch owed before its chunks are on disk.
        await fx.append_file(
            T._parts_path(key),
            "".join(
                json.dumps({"idx": i, "n": n, "src_len": len(src), "attempt": epoch, "text": t,
                            "filled_by": by, "at": now}, ensure_ascii=False) + "\n"
                for i, t in sorted(banked.items())
            )
            + "".join(
                json.dumps({"idx": i, "n": n, "src_len": len(src), "attempt": epoch, "text": t,
                            "filled_by": "reference ride", "at": now}, ensure_ascii=False) + "\n"
                for i, t in ride.items()
            ),
        )  # fmt: skip
        info = dict(rec.get("retranslate_info") or {})
        info["gap_fill"] = {"by": by, "at": now, "banked": sorted(banked), "reference_ride": sorted(ride),
                            "refused": sorted(refused), "retired_as": rec.get("retranslate_failed", "")}  # fmt: skip
        from agent.actions.scholarly_actions import append_extraction_records

        await append_extraction_records(
            fx,
            [
                {
                    **rec,
                    "retranslate": True,
                    "retranslate_failed": "",
                    "retranslate_info": info,
                }
            ],
        )
        out["rearmed"] = True
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    return out


def _retired_gap_patches(db: dict) -> list[str]:
    return [
        k
        for k, r in db.items()
        if not r.get("retranslate")
        and "would be gaps" in str(r.get("retranslate_failed") or "")
        and (r.get("retranslate_info") or {})
        .get("mode", "")
        .startswith("ocr_loop_repair")
        and r.get("translated")
        and r.get("md_path")
    ]


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(WS))
    db = await read_databank(fx)
    keys = a.keys or _retired_gap_patches(db)
    sem = asyncio.Semaphore(3)

    async def one(key: str) -> None:
        async with sem:
            rec = db.get(key) or {}
            if rec.get("retranslate") or not rec.get("translated"):
                res = {"key": key, "skip": "not a retired patch"}
            else:
                res = await fill(fx, key, rec, a.apply, a.list)
            print(json.dumps(res, ensure_ascii=False)[:700], flush=True)

    await asyncio.gather(*(one(k) for k in keys))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument(
        "--list", action="store_true", help="show the missing chunks; call nothing"
    )
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
