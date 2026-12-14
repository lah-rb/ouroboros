"""Chunk-level re-translation (2026-10-04): carry translated work onto a changed
source and translate only what changed.

An OCR page repair rewrote sources under 199 finished translations and under
pending banks; the drain bound every banked chunk to (chunk count, source
length), so one repaired page cost the whole paper. agent/translation_rebank
carries the unchanged units across, and the drain translates the rest by a
stored chunk plan, patching a finished translation without un-booking it.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.translation_actions import (
    _load_plan,
    _retranslation_pending,
    action_translate_drain_batch,
    chunk_markdown,
)
from agent.translation_rebank import (
    PAGE_SEP,
    align_pages,
    chunks_from_plan,
    plan_fits,
    plan_rebank,
    units_from_bank,
    units_from_translation,
)
from tests.conftest import (
    clear_translation_sets,
    last_extraction_row,
    patched_paper,
    rebank_english,
    rebank_page,
    translate_step,
)


def _prose(i: int) -> str:
    """A page with no number at all: an UNANCHORED page."""
    return " ".join(
        ["the method of analysis was applied to the samples"] * (20 + 7 * i)
    )


# ── plan ──────────────────────────────────────────────────────────────────


def test_a_plan_tiles_its_source_exactly():
    src = "a\n\nbb\n\n---\n\nccc"
    plan = [1, 2, 8]
    assert plan_fits(src, plan)
    assert chunks_from_plan(src, plan) == ["a", "bb", "---\n\nccc"]
    assert "\n\n".join(chunks_from_plan(src, plan)) == src
    assert not plan_fits(src, [1, 2, 7])  # short
    assert not plan_fits(src, [2, 1, 8])  # cuts where there is no blank line
    assert not plan_fits(src, [])


# ── alignment ─────────────────────────────────────────────────────────────


def test_alignment_survives_a_dropped_page_separator():
    pages = [rebank_page(i) for i in range(6)]
    segs = pages[:2] + [pages[2] + "\n\n" + pages[3]] + pages[4:]
    runs = align_pages(pages, [rebank_english(s) for s in segs])
    assert [r["pages"] for r in runs] == [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6)]


def test_a_patch_carries_unchanged_pages_and_leaves_the_changed_one():
    pages = [rebank_page(i) for i in range(6)]
    old = PAGE_SEP.join(pages)
    en = rebank_english(old)
    new_pages = list(pages)
    new_pages[3] = rebank_page(3) + " repaired"
    new = PAGE_SEP.join(new_pages)

    units, stats = units_from_translation(old, en)
    assert stats["trusted"] == 6
    res = plan_rebank(old, new, units)
    chunks = chunks_from_plan(new, res["plan"])
    assert "\n\n".join(chunks) == new
    missing = [i for i in range(len(chunks)) if i not in res["parts"]]
    assert len(missing) == 1 and "repaired" in chunks[missing[0]]
    # Each carried English unit is the translation of exactly its chunk.
    for i, t in res["parts"].items():
        assert t == rebank_english(chunks[i])
    assert res["changed_pages"] == [3]


def test_unanchored_prose_with_a_dropped_separator_is_carried_as_one_unit():
    """Pages 1-4 have no numbers; one separator inside them was dropped, so
    which two merged is unknowable page by page — but the stretch between the
    two anchored pages maps as a whole."""
    pages = [rebank_page(0)] + [_prose(i) for i in range(1, 5)] + [rebank_page(5)]
    old = PAGE_SEP.join(pages)
    segs = [pages[0], pages[1], pages[2] + "\n\n" + pages[3], pages[4], pages[5]]
    en = PAGE_SEP.join(rebank_english(s) for s in segs)

    units, stats = units_from_translation(old, en)
    assert stats["merged_stretches"] == 1
    assert stats["trusted"] == stats["units"] == 3
    res = plan_rebank(old, old, units)
    assert len(res["parts"]) == len(res["plan"])  # nothing to translate

    changed = list(pages)
    changed[2] = _prose(2) + " repaired"
    res = plan_rebank(old, PAGE_SEP.join(changed), units)
    chunks = chunks_from_plan(PAGE_SEP.join(changed), res["plan"])
    dirty = "".join(c for i, c in enumerate(chunks) if i not in res["parts"])
    assert "repaired" in dirty and _prose(4) in dirty  # the whole stretch


def test_a_misaligned_or_untranslated_unit_is_never_carried():
    pages = [rebank_page(i) for i in range(4)]
    old = PAGE_SEP.join(pages)
    segs = [rebank_english(p) for p in pages]
    segs[2] = "Nur ein deutscher Satz ohne Zahlen, der nichts übersetzt hat. " * 40
    units, stats = units_from_translation(old, PAGE_SEP.join(segs))
    carried = [u for u in units if u[2] is not None]
    # Conservative by design: the alignment may fold the German page into a
    # neighbour, which then fails its own numbers and is re-translated too.
    assert len(carried) >= 2
    assert all("deutscher" not in u[2] for u in carried)
    for s, e, en in carried:
        assert en == rebank_english(old[s:e])


def test_a_stale_bank_is_carried_wherever_its_pages_did_not_change():
    pages = [rebank_page(i, 110) for i in range(8)]  # ~6 kB a page: chunks span pages
    old = PAGE_SEP.join(pages)
    old_chunks = chunk_markdown(old)
    parts = {i: rebank_english(c) for i, c in enumerate(old_chunks)}
    new_pages = list(pages)
    new_pages[4] = rebank_page(4, 60) + " repaired"
    new = PAGE_SEP.join(new_pages)

    res = plan_rebank(old, new, units_from_bank(old, parts))
    chunks = chunks_from_plan(new, res["plan"])
    assert "\n\n".join(chunks) == new
    assert res["carried"] >= len(old_chunks) - 2
    for i, t in res["parts"].items():
        assert t == rebank_english(chunks[i])
    assert all("repaired" not in chunks[i] for i in res["parts"])


def test_a_page_count_change_is_refused():
    old = PAGE_SEP.join(rebank_page(i) for i in range(3))
    new = PAGE_SEP.join(rebank_page(i) for i in range(4))
    assert "error" in plan_rebank(old, new, units_from_bank(old, {}))


# Empty pages and blank lines at a page's edge (2026-12-14). An empty page is a
# point and a blank line between two units can hold a page's first or last
# character; the planner missed both, and these papers were refused (the first
# two found by lane r-corpus's fuzz, the rest by lane r-follow's). Each is
# planned now, by the same rules: what is carried is a unit's exact source,
# touching no changed page, and the plan tiles the new source.


def _small_units(old: str, target: int) -> list:
    """units_from_bank's units at a small chunk size: every chunk with
    English but an empty one (the drain banks no empty text)."""
    units, o = [], 0
    for i, c in enumerate(chunk_markdown(old, target)):
        units.append((o, o + len(c), f"EN{i}" if c else None))
        o += len(c) + 2
    return units


@pytest.mark.parametrize(
    "old_pages, new_pages, target, units_at",
    [
        (["\n\n gamma gamma\n\n \n\n\n ", "alpha "],
         ["\n\n gamma gamma\n\n \n\n\n ", "alpha \n\nqq"], 12, None),
        (["x |a|b| \n \n\n x", "|a|b|beta \n\n\n\n\n gamma---x \n ", "beta ---|a|b|", ""],
         ["x |a|b| \n \n\n x", "|a|b|beta \n\n\n\n\n gamma---x \n ", "beta ---|a|b|", "\n"], 12, None),
        (["", "\n------", "gamma|a|b|\n\nbeta\n", "gamma ---alpha---gamma"],
         ["", "\n------", "---|a|b|beta", "gamma ---alpha---gamma"], 8, 8),
        (["x\n gamma ", "\n\n\n\n\n\nbeta"], ["", "\n\n\n\n\n\nbeta"], 12, 12),
        (["|a|b| ", "gamma\n", "x", "--- "], ["|a|b| ", "", "x", "--- "], 8, 8),
        (["intro text", "more text", "the end"], ["intro text", "more text", ""], 4, 4),
        (["text", "beta \n\n"], ["text more", "beta \n\n"], 4, 4),
        (["text", "", "beta"], ["text", "\n", "beta"], 6, 6),
    ],
    ids=[
        "an-empty-paragraph-where-the-recut-falls",
        "an-empty-last-page-the-new-source-fills",
        "a-blank-line-holding-a-changed-pages-last-character",
        "a-page-emptied",
        "two-blank-lines-meeting-where-a-page-emptied",
        "the-last-page-emptied",
        "an-empty-chunk-in-the-old-cut",
        "an-empty-page-filled-between-two-units",
    ],
)  # fmt: skip
def test_empty_pages_and_blank_lines_at_a_page_edge_are_planned(
    old_pages, new_pages, target, units_at
):
    old, new = PAGE_SEP.join(old_pages), PAGE_SEP.join(new_pages)
    units = (
        units_from_bank(old, {0: "EN0"})
        if units_at is None
        else _small_units(old, units_at)
    )
    res = plan_rebank(old, new, units, target_chars=target)
    assert "error" not in res, res
    chunks = chunks_from_plan(new, res["plan"])
    assert "\n\n".join(chunks) == new and all(chunks)
    changed = [i for i, (a, b) in enumerate(zip(old_pages, new_pages)) if a != b]
    page_spans, o = [], 0
    for page in old_pages:
        page_spans.append((o, o + len(page)))
        o += len(page) + len(PAGE_SEP)
    for i, en in res["parts"].items():
        s, e = next((s, e) for s, e, t in units if t == en)
        assert chunks[i] == old[s:e]  # a carried chunk is its unit's source
        assert not any(a <= e and s <= b for a, b in (page_spans[p] for p in changed))


def test_what_an_empty_page_beside_it_does_not_touch_is_still_carried():
    pages = [rebank_page(i, 110) for i in range(4)] + [""]
    old = PAGE_SEP.join(pages)
    parts = {i: rebank_english(c) for i, c in enumerate(chunk_markdown(old))}
    new = PAGE_SEP.join(pages[:4] + ["a page the repair found"])
    res = plan_rebank(old, new, units_from_bank(old, parts))
    chunks = chunks_from_plan(new, res["plan"])
    assert "\n\n".join(chunks) == new
    assert res["carried"] == len(parts) - 1  # the unit holding the empty page goes
    assert "a page the repair found" not in "".join(chunks[i] for i in res["parts"])


def test_a_whole_retranslation_plan_never_holds_an_empty_chunk():
    """The OCR-loop lane's fallback when no English can be carried: an empty
    paragraph where chunk_markdown's cut fell made an empty chunk, no plan
    fitted, and the repair was not released (rebank_failed)."""
    from agent.actions.ocr_loop_actions import full_retranslation_plan

    new = "|a|" * 4_000 + "\n\n\n\n" + "|b|" * 4_000  # two full-chunk tables
    assert "" in chunk_markdown(new)
    plan = full_retranslation_plan(new, "no alignment")
    assert plan is not None and plan_fits(new, plan["plan"])
    assert plan["parts"] == {} and plan["dirty_chunks"] == len(plan["plan"])


# ── the drain ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_drain_patches_only_the_changed_span_and_leaves_the_pack(monkeypatch):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    fx, new, res = patched_paper(rebank_page(3, 110) + " repaired")
    assert await _load_plan(fx, "p1", new) == res["plan"]

    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == "patched"
    # Only the span carrying the changed page was sent to the model.
    assert len(fx.asked) == len(res["plan"]) - len(res["parts"])
    assert all("repaired" in c or "series 3" in c for c in fx.asked)
    assert fx._files["databank/markdown/p1.en.md"] == rebank_english(new)
    side = last_extraction_row(fx)
    assert side["translated"] is True and side["retranslate"] is False
    assert side["translation_quality"]["patched_at"]
    # No repack queued: the papers side was never appended to.
    assert fx._files["databank/papers.jsonl"].count("\n") == 1


async def _run_until_settled(fx) -> str:
    status = ""
    for _ in range(8):  # rounds until the chunk exhausts retries and salvage
        clear_translation_sets()
        out = await action_translate_drain_batch(translate_step(fx))
        status = out.result.get("status", "")
        if status in ("patch_failed", "patched", "patched_with_gaps"):
            break
    return status


@pytest.mark.asyncio
async def test_a_patch_keeps_its_good_chunks_and_flags_the_bad_one(monkeypatch):
    """Operator, 2026-10-05: keep the good chunks, flag the bad for inspection
    -- a patch books with up to _PATCH_MAX_GAPS gaps, each kept in the source
    language behind gap markers and listed in translation_quality.gaps."""
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    fx, new, _ = patched_paper("BAD " + rebank_page(3, 110))
    assert await _run_until_settled(fx) == "patched_with_gaps"
    en = fx._files["databank/markdown/p1.en.md"]
    assert "translation gap: chunk" in en and "BAD" in en
    side = last_extraction_row(fx)
    assert side["retranslate"] is False and not side["retranslate_failed"]
    assert side["translation_quality"]["gap_chunks"] == 1
    assert side["translation_quality"]["gaps"][0]["reason"]
    assert fx._files["databank/papers.jsonl"].count("\n") == 1  # no repack queued


@pytest.mark.asyncio
async def test_a_patch_over_its_gap_limit_keeps_its_english_and_waits_for_fill_gaps(
    monkeypatch,
):
    """Three of six chunks stay gaps, over the patch limit of two: the patch
    retires and the English it would replace stays. The drain books WHY as a
    typed value (retranslate_info.retired_on), and fill-gaps selects on it:
    it used to select on the words of the drain's message ("would be gaps"),
    so a reworded message would have left it finding nothing (2026-12-13)."""
    import tools.translation_rebank as TR
    from agent.databank import read_databank

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    bad = {i: "BAD " + rebank_page(i, 110) for i in (1, 5)}
    fx, new, _ = patched_paper(
        "BAD " + rebank_page(3, 110), more=bad, info={"mode": "ocr_loop_repair"}
    )
    before = fx._files["databank/markdown/p1.en.md"]
    assert await _run_until_settled(fx) == "patch_failed"
    assert fx._files["databank/markdown/p1.en.md"] == before
    side = last_extraction_row(fx)
    assert side["translated"] is True and side["extraction_status"] == "extracted"
    assert side["retranslate"] is False and side["retranslate_failed"]
    assert side["retranslate_info"] == {"mode": "ocr_loop_repair", "retired_on": "gaps"}
    assert fx._files["databank/papers.jsonl"].count("\n") == 1
    assert TR._retired_gap_patches(await read_databank(fx)) == ["p1"]


@pytest.mark.asyncio
async def test_a_patch_without_a_plan_for_its_source_stands_down():
    import tools.translation_rebank as TR
    from agent.databank import read_databank

    fx, new, _ = patched_paper(
        rebank_page(3, 110) + " repaired", info={"mode": "ocr_loop_repair"}
    )
    fx._files["databank/markdown/p1.md"] = new + " moved again"
    await action_translate_drain_batch(translate_step(fx))
    assert fx.asked == []
    side = last_extraction_row(fx)
    assert side["retranslate"] is False and "re-bank" in side["retranslate_failed"]
    assert side["translated"] is True
    assert (
        TR._retired_gap_patches(await read_databank(fx)) == []
    ), "a re-bank's, not fill-gaps'"


# ── the re-bank driver (tools/translation_rebank.py) ──────────────────────
#
# The tool that rewrote about 200 translations after the OCR repair: per
# paper it picks a mode, skips a bank touched in the last ten minutes (the
# drain may be appending to it), and writes the bank BEFORE the record that
# arms it. It ran in no test (2026-12-13 audit).


def _rebank_workspace(tmp_path):
    """Three accepted papers whose sources an OCR repair changed (page 3), the
    old sources under the repair's backup: `fin` and `busy` finished their
    translations (busy's bank was touched just now), `stale` is mid-way with a
    bank bound to the old source."""
    import os
    import time

    from tests.conftest import databank_files

    pages = [rebank_page(i, 110) for i in range(6)]
    old = PAGE_SEP.join(pages)
    new = PAGE_SEP.join(pages[:3] + [rebank_page(3, 110) + " repaired"] + pages[4:])
    db = tmp_path / "databank"
    for d in ("markdown", "translations", "_injection_repair/backup"):
        (db / d).mkdir(parents=True)
    recs = []
    for key in ("fin", "busy", "stale"):
        (db / "markdown" / f"{key}.md").write_text(new)
        (db / "_injection_repair" / "backup" / f"{key}.md").write_text(old)
        rec = {"paper_key": key, "review_status": "accepted", "md_path": f"databank/markdown/{key}.md",
               "language": "es", "translate_epoch": 1}  # fmt: skip
        if key == "stale":
            rec.update(extraction_status="extract_lingual")
        else:
            (db / "markdown" / f"{key}.en.md").write_text(rebank_english(old))
            rec.update(extraction_status="extracted", translated=True,
                       md_en_path=f"databank/markdown/{key}.en.md")  # fmt: skip
        recs.append(rec)
    chunks = chunk_markdown(old)
    stale_bank = "".join(
        json.dumps({"idx": i, "n": len(chunks), "src_len": len(old), "attempt": 1,
                    "text": rebank_english(c)}) + "\n"
        for i, c in enumerate(chunks)
    )  # fmt: skip
    (db / "translations" / "stale.parts.jsonl").write_text(stale_bank)
    (db / "translations" / "busy.parts.jsonl").write_text("")
    hour_ago = time.time() - 3600
    os.utime(db / "translations" / "stale.parts.jsonl", (hour_ago, hour_ago))
    for rel, body in databank_files(recs).items():
        (tmp_path / rel).write_text(body)
    return tmp_path


def _rebank_args(ws, **flags):
    import argparse

    import tools.translation_rebank as TR

    a = dict(workspace=str(ws), keys=None, finished=False, stale_banks=False,
             audit_tables=False, audit_labels=False, audit_language=False,
             backup_dir=TR.BACKUP_DIRS[0], dry_run=False)  # fmt: skip
    return argparse.Namespace(**{**a, **flags})


def _rebank_state(ws) -> dict:
    """Each paper's bank text and extraction rows, as the files hold them."""
    tr = ws / "databank" / "translations"
    side = (ws / "databank" / "extraction.jsonl").read_text().splitlines()
    return {
        key: (
            (
                (tr / f"{key}.parts.jsonl").read_text()
                if (tr / f"{key}.parts.jsonl").is_file()
                else None
            ),
            [ln for ln in side if json.loads(ln)["paper_key"] == key],
        )
        for key in ("fin", "busy", "stale")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["finished", "stale_banks"])
async def test_the_re_bank_driver_writes_each_bank_before_its_record(
    tmp_path, monkeypatch, mode
):
    import tools.translation_rebank as TR
    from agent.databank import _JSONL_INDEX, read_databank
    from agent.effects.local import LocalEffects

    _JSONL_INDEX.clear()
    ws = _rebank_workspace(tmp_path)
    before = _rebank_state(ws)
    assert await TR.main_async(_rebank_args(ws, dry_run=True, **{mode: True})) == 0
    assert _rebank_state(ws) == before, "--dry-run writes nothing"

    real = TR.append_extraction_records
    bank_at_record: dict[str, list] = {}

    async def booking(fx, recs):
        for r in recs:  # what the bank already holds when the record lands
            bank_at_record[r["paper_key"]] = _bank_lines(ws, r["paper_key"])
        await real(fx, recs)

    monkeypatch.setattr(TR, "append_extraction_records", booking)
    _JSONL_INDEX.clear()
    assert await TR.main_async(_rebank_args(ws, **{mode: True})) == 0

    key = "fin" if mode == "finished" else "stale"
    assert list(bank_at_record) == [key], "the busy bank and the other mode are skipped"
    after = _rebank_state(ws)
    assert after["busy"] == before["busy"]
    assert (
        after[[k for k in ("fin", "stale") if k != key][0]]
        == before[[k for k in ("fin", "stale") if k != key][0]]
    )
    banked = bank_at_record[key]
    assert banked == _bank_lines(ws, key) and any(r.get("rebanked") for r in banked)
    _JSONL_INDEX.clear()
    rec = (await read_databank(LocalEffects(str(ws))))[key]
    if mode == "finished":  # the patch is armed at the next epoch
        assert rec["retranslate"] is True and rec["translate_epoch"] == 2
        assert {r["attempt"] for r in banked if "idx" in r} == {2}
        assert _retranslation_pending(rec)
    else:  # the bank is carried onto the new source at its own epoch
        assert rec["rebank_info"]["mode"] == "stale_bank"
        assert {r["attempt"] for r in banked if "idx" in r} == {1}
        assert {r["src_len"] for r in banked if "idx" in r} == {
            len((ws / "databank/markdown/stale.md").read_text())
        }


def _bank_lines(ws, key: str) -> list[dict]:
    path = ws / "databank" / "translations" / f"{key}.parts.jsonl"
    text = path.read_text() if path.is_file() else ""
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


@pytest.mark.asyncio
async def test_a_patch_of_an_ocr_loop_repair_sends_its_english_pack_back_once(
    monkeypatch,
):
    """An OCR-loop repair re-banked the translation of a damaged source, so
    the ENGLISH pack cut from it must be repacked once the patch books (the
    flag is spent, so it never queues twice). The drain's half ran in no test
    (2026-12-13 audit; tests/test_ocr_loop_lane.py checks the booking helper
    alone)."""
    from agent.databank import read_databank

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    fx, new, _ = patched_paper(rebank_page(3, 110) + " repaired")
    rec = json.loads(fx._files["databank/papers.jsonl"])
    rec.update(
        pack_language="en", ocr_loops={"status": "released", "repack_after_patch": True}
    )
    fx._files["databank/papers.jsonl"] = json.dumps(rec) + "\n"
    assert await _run_until_settled(fx) == "patched"
    booked = (await read_databank(fx))["p1"]
    assert booked["pack_status"] == "needs_repack"
    assert booked["ocr_loops"]["repack_after_patch"] is False
    assert booked["ocr_loops"]["repack_queued_at"]
