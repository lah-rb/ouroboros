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
