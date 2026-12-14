"""Source-language PASSAGES in mostly English text (leak scan 2026-10-08).

The document-level test (_output_language_problem) reads a 1,000-char
untranslated paragraph or a foreign abstract as noise in an English whole: 153
finished translations and ~140 English papers carried 1.57 MB of such text
into packs and training. foreign_blocks finds the passages; the drain fails a
chunk on one (rescuing an earlier epoch's English version first); the
re-bank's language audit patches the units that carry one.
"""

from __future__ import annotations

import pytest

from agent.actions.translation_actions import (
    _span_problem,
    foreign_passage,
)
from agent.language import foreign_blocks
from agent.translation_rebank import language_only

EN = (
    "The Raman spectrum of the sample was measured with a 785 nm laser and the "
    "bands at 1086 and 712 cm-1 are assigned to calcite in this work. "
) * 6
ES = (
    "Los resultados de las muestras obtenidas para el análisis muestran que la "
    "composición del material es estable con la temperatura del horno. "
) * 6
HR = (
    "Kako bi se utvrdila širina zabranjene zone uzoraka, izmjereni su spektri koji "
    "su prikazani na slici, a rezultati su za sve uzorke nakon žarenja isti. "
) * 6
JA = "アミドキシム化反応は逐次反応であり、アミドキシム基が導入されることがわかる。" * 12


def _doc(*blocks):
    return "\n\n".join(blocks)


def test_a_foreign_abstract_in_an_english_paper_is_a_passage():
    runs = foreign_blocks(_doc(EN, ES, EN))
    assert len(runs) == 1 and runs[0][2] == "es"
    assert foreign_blocks(_doc(EN, JA, EN))[0][2] == "CJK"
    # a language the extraction vote cannot name (the Tauc-method thesis)
    assert foreign_blocks(_doc(EN, HR, EN))[0][2] == "hr"


def test_english_science_and_furniture_are_not_passages():
    table = "<table>" + "<tr><td>Muestra</td><td>12 μm</td></tr>" * 30 + "</table>"
    refs = "\n\n".join(
        f"[{i}] I. Иванов, Спектры комбинационного рассеяния, Журнал 5 (201{i % 10}) 1-10."
        for i in range(20)
    )
    byline = "（昭和38年5月27日受理） 掘部利泰·桑原千三"  # a short native byline
    assert foreign_blocks(_doc(EN, table, EN, byline, EN, refs)) == []
    bib = "## References\n\n" + "\n\n".join([ES[:300]] * 5)  # a bibliography section
    assert foreign_blocks(_doc(EN, bib)) == []
    # an affiliation in the source language: Spanish by the block judge, but
    # furniture by its length (the floor keeps every English paper with a
    # foreign address from reading as carrying a passage)
    aff = ("Departamento de Geología de la Universidad de Oviedo, calle de Jesús Arias de Velasco, Oviedo, "
           "España; Instituto de los Materiales de la Universidad, con el apoyo del Ministerio de Ciencia y "
           "de la Junta del Principado para el estudio de las rocas y los minerales del norte")  # fmt: skip
    assert foreign_blocks(_doc(EN, aff, EN), min_chars=len(aff) - 1)[0][2] == "es"
    assert foreign_blocks(_doc(EN, aff, EN)) == []


def test_tables_and_neutral_blocks_neither_break_nor_fill_a_run():
    table = "<table><tr><td>1</td><td>2</td></tr></table>"
    half = ES[: len(ES) // 2]
    # two halves under the floor apart, joined across a table: one passage
    runs = foreign_blocks(_doc(EN, half, table, half, EN), min_chars=len(half) + 10)
    assert len(runs) == 1
    # an English block between them ends the run: neither half reaches the floor
    assert foreign_blocks(_doc(EN, half, EN, half, EN), min_chars=len(half) + 10) == []


def test_a_chunk_with_an_untranslated_paragraph_fails_the_span_check():
    src = _doc(EN * 6, ES)
    out = _doc(EN * 6, ES)  # under 15 % of the chunk: the whole-span test passes it
    assert foreign_passage(out).startswith("output not English: a es passage")
    assert _span_problem(src, out).startswith("output not English")
    assert _span_problem(src, _doc(EN * 6, EN)) == ""


def test_the_language_audit_blames_units_but_never_reference_sections():
    assert language_only("x", _doc(EN, ES)).startswith("output not English")
    assert language_only("x", _doc(EN, ES), in_references=True) == ""
    assert language_only("x", _doc(EN, EN)) == ""


@pytest.mark.asyncio
async def test_a_chunk_still_foreign_after_its_retry_is_a_failure_not_a_part():
    """Before: banked, and only the paper gate (15 % of the whole) could
    catch it -- one echoed chunk in a long paper passed. Now: a recorded
    failure (retry later, salvage, then a marked gap), never a banked part."""
    import json

    from agent.actions.translation_actions import (
        action_translate_drain_batch,
        chunk_markdown,
    )
    from tests.conftest import (
        cyr_para,
        lingual_paper,
        translate_step,
        translation_para,
        translator_fx,
    )

    src = translation_para(1, n=220) + "\n\n" + cyr_para(2, n=220)
    assert len(chunk_markdown(src)) >= 2
    fx = translator_fx(src, lingual_paper())  # identity: the Cyrillic chunk echoes
    out = await action_translate_drain_batch(translate_step(fx))
    assert out.result.get("failing", 0) >= 1, out.result
    parts = fx._files.get("databank/translations/p1.parts.jsonl", "")
    rows = [json.loads(x) for x in parts.splitlines() if x.strip()]
    banked = [r["text"] for r in rows if "text" in r]
    failures = [r for r in rows if "text" not in r]
    assert banked and not any("спектры" in t for t in banked)
    assert any("output not English" in json.dumps(r) for r in failures), failures
