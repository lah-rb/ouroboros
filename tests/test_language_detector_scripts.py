"""Greek and the other uncounted alphabets read as non-English (2026-10-08).

_output_language_problem counted only CJK, Cyrillic and Hangul by character,
and its function-word ratio reads Latin words only -- so a Greek thesis
(doi_10.12681_eadd_49863, 63% Greek letters) whose references and formulas
are Latin-script English read as English, and would have been packed from
Greek. Those alphabets now count by WORD: English science writes single Greek
letters everywhere (μm, 2θ, α-quartz) but never Greek words.
"""

from __future__ import annotations

from agent.actions.translation_actions import _output_language_problem

ENGLISH = "The Raman spectrum of the sample was measured with a 785 nm laser. " * 40
GREEK = (
    "Η φασματοσκοπία Raman εφαρμόστηκε στις τοιχογραφίες για την ταυτοποίηση "
    "των χρωστικών και των υλικών του υποστρώματος. "
) * 40
REFS = (
    "Smith J., Raman spectroscopy of pigments, J. Raman Spectrosc. 41 (2010) 1-10. "
    * 30
)


def test_a_greek_doc_with_english_references_is_not_english():
    assert "Greek" in _output_language_problem(GREEK + REFS)


def test_single_greek_letters_in_english_science_are_english():
    table = (
        "<table>"
        + "".join(
            f"<tr><td>{i} μm</td><td>2θ = {i}.5°</td><td>α-quartz, Δν = {i}</td></tr>"
            for i in range(60)
        )
        + "</table>"
    )
    assert _output_language_problem(table) == ""
    prose = (
        "The α-quartz and β-cristobalite bands at 2θ = 26.6° show Δν ≈ 3 cm−1 per μm. "
        * 40
    )
    assert _output_language_problem(ENGLISH + prose) == ""


def test_other_uncounted_alphabets_are_caught():
    arabic = "تم قياس طيف رامان للعينة باستخدام ليزر بطول موجي معين في المختبر. " * 40
    assert "non-Latin" in _output_language_problem(arabic + REFS)


def test_a_short_greek_abstract_in_an_english_paper_is_english():
    abstract = "Περίληψη: η φασματοσκοπία Raman εφαρμόστηκε στις τοιχογραφίες. " * 2
    assert _output_language_problem(abstract + ENGLISH * 3) == ""


def test_a_numeric_list_with_few_function_words_is_english():
    """A chunk that is mostly numbers (an analysis list, a pipe table outside
    <table>) has 200+ Latin unit and oxide words and almost no function
    words; judged by the function-word ratio, a correct translation of it
    would be rejected and retried forever."""
    rows = "".join(
        f"Spot {i}: 51.{i} 12.{i} 0.{i}5 3.2{i} 1.1{i} wt% SiO2 Al2O3 MgO FeO CaO\n"
        for i in range(40)
    )
    assert _output_language_problem(rows) == ""
    # the same words without the numbers are judged by the ratio
    assert _output_language_problem(
        "".join("Spot wt SiO Al O MgO FeO CaO\n" for _ in range(40))
    )
