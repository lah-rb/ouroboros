"""The translate drain's reference chunks, fences and failed packs: reference
chunks ride through untranslated, a code fence the source lacks is unwrapped,
a patch that completes a paper with a FAILED pack re-arms it, and the re-bank
never carries a page of a gap block. (From the gap audit of 2026-10-09; the
file was named for that date until 2026-12-13.)"""

from __future__ import annotations

import json

import pytest

from agent.actions.translation_actions import (
    action_translate_drain_batch,
    chunk_markdown,
    reference_chunk_indices,
    ride_through_indices,
)
from agent.markdown_fence import unwrap_fence
from agent.translation_rebank import PAGE_SEP, gap_spans, units_from_translation
from tests.conftest import (
    TranslatorEffects,
    clear_translation_sets,
    last_extraction_row,
    lingual_paper,
    patched_paper,
    rebank_english,
    rebank_page,
    translate_step,
    translation_para,
    translator_fx,
)

REFS = "## References\n\n" + "\n\n".join(
    f"[{i}] BAD Autor A., Titulo del articulo numero {i}, Revista de Mineralogia {i} (2001) 1-10."
    for i in range(320)
)


def test_unfence_strips_only_a_fence_the_source_lacks():
    assert (
        unwrap_fence("```markdown\nHello world\n```", source="Hola mundo")
        == "Hello world"
    )
    assert unwrap_fence("```\nHello\n```\n", source="Hola") == "Hello"
    src = "```python\nprint(1)\n```"
    assert (
        unwrap_fence("```python\nprint(1)\n```", source=src)
        == "```python\nprint(1)\n```"
    )
    assert unwrap_fence("Hello ``` world", source="Hola") == "Hello ``` world"


def test_reference_chunks_are_found_in_the_reference_section_only():
    src = (
        translation_para(1, n=300) + "\n\n" + translation_para(2, n=300) + "\n\n" + REFS
    )
    chunks = chunk_markdown(src)
    refs = reference_chunk_indices(src, chunks)
    assert refs and max(refs) == len(chunks) - 1
    assert 0 not in refs, "body chunks are never copied"
    assert not reference_chunk_indices(
        translation_para(1), chunk_markdown(translation_para(1))
    )


def test_a_chapter_reference_list_after_a_page_break_is_a_reference_chunk():
    """2026-10-16: each chapter's "Références bibliographiques" chunk began at the page separator five
    characters before its span, so none counted; all four went to the model, failed the language gate
    as names and titles, and retired an OCR-loop patch."""
    refs = "## Références bibliographiques\n\n" + "\n\n".join(
        f"({i}) Auteur, A.; Second, B., J. Raman Spectrosc. {1990 + i % 30}, {i}, {100 + i}."
        for i in range(1, 41)
    )
    chapter2 = "---\n\n## Chapitre 2\n\n" + translation_para(
        2, n=300
    )  # the next chapter ends the list
    chunks = [translation_para(1, n=300), "---\n\n" + refs, chapter2]
    src = "\n\n".join(chunks)
    assert reference_chunk_indices(src, chunks) == {1}


@pytest.mark.asyncio
async def test_a_reference_list_rides_through_without_a_model_call(monkeypatch):
    """Before: every reference chunk went to the model; here each would fail
    (BAD) and end as a gap. Now copied: no gap, the paper translates."""
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "40")
    src = (
        translation_para(1, n=300) + "\n\n" + translation_para(2, n=300) + "\n\n" + REFS
    )
    fx = translator_fx(src, lingual_paper())
    for _ in range(6):
        out = await action_translate_drain_batch(translate_step(fx))
        if out.result.get("status") in ("translated", "failed"):
            break
    side = json.loads(fx._files["databank/extraction.jsonl"].strip().splitlines()[-1])
    assert side["translated"] is True, out.result
    en = fx._files["databank/markdown/p1.en.md"]
    assert "translation gap" not in en and "[319] BAD Autor" in en


CYR_REFS = "## References\n\n" + "\n\n".join(
    f"[{i}] Иванов А. А., Спектры комбинационного рассеяния кристалла номер {i}, Журнал минералогии {i} (2001) 1-10."
    for i in range(320)
)


@pytest.mark.asyncio
async def test_the_gate_does_not_judge_a_copied_reference_list(monkeypatch):
    """A copied chunk is source by construction, so the gate leaves it out
    of what it judges. Judged, a reference list in the source's script fails
    the paper on the language check (here Cyrillic is most of the letters)
    however good the translation of the body is."""
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "40")
    src = (
        translation_para(1, n=300)
        + "\n\n"
        + translation_para(2, n=300)
        + "\n\n"
        + CYR_REFS
    )
    fx = translator_fx(src, lingual_paper())
    for _ in range(6):
        out = await action_translate_drain_batch(translate_step(fx))
        if out.result.get("status") in ("translated", "failed"):
            break
    assert last_extraction_row(fx).get("translated") is True, out.result
    assert fx.call_count("run_inference") == 2  # the two body chunks, once each
    en = fx._files["databank/markdown/p1.en.md"]
    assert "[319] Иванов" in en and "translation gap" not in en


# ── a chunk with no text rides through as well ────────────────────────
#
# Found 2026-12-14 (lane r-follow): chunk_markdown's cut makes a chunk of a
# lone whitespace paragraph beside a chunk-filling one, and a re-bank's plan
# can hold one. It was sent to the translator, which answered nothing; the
# chunk failed three times, failed its salvage and became a gap. Nothing to
# translate: its translation is itself, with no model call.

BLANKS = ["", " ", " \t "]


@pytest.mark.parametrize("blank", BLANKS, ids=["empty", "space", "spaces-tab"])
def test_a_chunk_with_no_text_rides_through_beside_the_reference_chunks(blank):
    src = "\n\n".join(
        [translation_para(1, n=320), blank, translation_para(2, n=320), REFS]
    )
    chunks = chunk_markdown(src)
    assert chunks[1] == blank, "the cut leaves the paragraph a chunk of its own"
    refs = reference_chunk_indices(src, chunks)
    assert refs and 1 not in refs
    assert ride_through_indices(src, chunks) == {1} | refs


class _NoBlankSpans(TranslatorEffects):
    """TranslatorEffects that fails the test when it is asked to translate
    a span with no text."""

    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        if not prompt.rsplit("):\n\n", 1)[-1].strip():
            pytest.fail("a span with no text was sent to the translator")
        return await super().run_inference(prompt, config, **k)


def _whole_retranslation_fx(src: str) -> _NoBlankSpans:
    """A finished translation the OCR-loop lane re-armed for a WHOLE
    re-translation (full_retranslation_plan): the plan banked, no part."""
    from agent.actions.ocr_loop_actions import full_retranslation_plan
    from agent.actions.translation_actions import _parts_path

    plan = full_retranslation_plan(src, "no English carried")["plan"]
    rec = lingual_paper(
        extraction_status="extracted",
        md_en_path="databank/markdown/p1.en.md",
        translated=True,
        retranslate=True,
        translate_epoch=1,
    )
    return _NoBlankSpans(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
            "databank/markdown/p1.en.md": "The old English.",
            _parts_path("p1"): json.dumps({"plan": plan, "src_len": len(src)}) + "\n",
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", BLANKS[1:], ids=["space", "spaces-tab"])
@pytest.mark.parametrize("arm", ["first translation", "whole re-translation"])
async def test_a_chunk_with_no_text_is_never_sent_and_never_a_gap(
    monkeypatch, arm, blank
):
    """The drain's chunk cut and the OCR-loop lane's whole re-translation
    plan (an empty chunk is joined to a neighbour there; whitespace is not)
    both hold the blank chunk."""
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "40")
    src = "\n\n".join([translation_para(1, n=320), blank, translation_para(2, n=320)])
    if arm == "first translation":
        fx = _NoBlankSpans(
            files={
                "databank/papers.jsonl": json.dumps(lingual_paper()) + "\n",
                "databank/markdown/p1.md": src,
            }
        )
    else:
        fx = _whole_retranslation_fx(src)
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result["status"] == (
        "translated" if arm == "first translation" else "patched"
    ), out.result
    assert out.result["chunks"] == 3
    side = last_extraction_row(fx)
    assert side["translation_quality"]["gap_chunks"] == 0
    assert fx._files["databank/markdown/p1.en.md"] == src
    assert fx.call_count("run_inference") == 2, "only the two chunks with text"


@pytest.mark.asyncio
async def test_a_salvage_piece_with_no_text_is_not_sent(monkeypatch):
    """A chunk that fails whole is salvaged in pieces; a whitespace piece
    among them was sent, failed, and made the whole chunk a gap. (Chunk 0
    translates, so the paper is not retired before its salvage.)"""
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "40")
    big = [translation_para(i, marker="BIG", n=105) for i in (1, 2)]
    failing = "\n\n".join([big[0], " ", big[1]])
    src = translation_para(0, n=320) + "\n\n" + failing
    assert 8000 < len(failing) <= 12_000 and all(4000 < len(b) < 8000 for b in big)
    assert chunk_markdown(src)[1] == failing, "too big to translate whole"
    fx = _NoBlankSpans(
        files={
            "databank/papers.jsonl": json.dumps(lingual_paper()) + "\n",
            "databank/markdown/p1.md": src,
        }
    )
    for _ in range(4):
        out = await action_translate_drain_batch(translate_step(fx))
        if out.result.get("status") in ("translated", "failed"):
            break
    assert out.result["status"] == "translated", out.result
    assert last_extraction_row(fx)["translation_quality"]["gap_chunks"] == 0
    assert fx._files["databank/markdown/p1.en.md"] == src


class _Fenced(TranslatorEffects):
    async def run_inference(self, prompt, config=None, **k):  # noqa: D102
        r = await super().run_inference(prompt, config, **k)
        if r.text:
            r.text = "```markdown\n" + r.text + "\n```"
        return r


@pytest.mark.asyncio
async def test_a_fenced_answer_is_banked_without_its_fence(monkeypatch):
    clear_translation_sets()
    src = translation_para(1, n=200)
    fx = _Fenced(
        files={
            "databank/papers.jsonl": json.dumps(lingual_paper()) + "\n",
            "databank/markdown/p1.md": src,
        }
    )
    for _ in range(4):
        out = await action_translate_drain_batch(translate_step(fx))
        if out.result.get("status") in ("translated", "failed"):
            break
    assert "```" not in fx._files["databank/markdown/p1.en.md"]


@pytest.mark.asyncio
async def test_a_patch_that_completes_a_paper_with_a_failed_pack_re_arms_it(
    monkeypatch,
):
    clear_translation_sets()
    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    fx, new, res = patched_paper(rebank_page(3, 110) + " repaired")
    fx._files["databank/papers.jsonl"] = fx._files["databank/papers.jsonl"].replace(
        '"pack_status": "packed"', '"pack_status": "pack_failed"'
    )
    out = await action_translate_drain_batch(translate_step(fx))
    assert (
        out.result["status"] == "patched"
        and last_extraction_row(fx)["translated"] is True
    )
    last = json.loads(fx._files["databank/papers.jsonl"].strip().splitlines()[-1])
    assert last["pack_status"] == "needs_repack"


def test_the_rebank_never_carries_a_page_of_a_gap_block():
    pages = [rebank_page(i, 110) for i in range(6)]
    old = PAGE_SEP.join(pages)
    segs = rebank_english(old).split(PAGE_SEP)
    segs[2] = (
        "<!-- translation gap: chunk 2 of 5 kept in the source language (x) -->\n"
        + pages[2]
        + "\n<!-- end translation gap -->"
    )
    en = PAGE_SEP.join(segs)
    units, stats = units_from_translation(old, en)
    assert stats.get("untrusted: gap") == 1
    gap_unit = [u for u in units if pages[2][:40] in old[u[0] : u[1]]]
    assert gap_unit and all(u[2] is None for u in gap_unit)
    assert sum(u[2] is not None for u in units) == len(units) - len(gap_unit)
    # an unclosed gap ends at its page
    unclosed = en.replace("\n<!-- end translation gap -->", "")
    (span,) = gap_spans(unclosed)
    assert unclosed[span[1] : span[1] + len(PAGE_SEP)] == PAGE_SEP
