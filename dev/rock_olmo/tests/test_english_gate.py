"""The stage-1 builder trains on English only (leak scan 2026-10-08).

It took every accepted paper's markdown -- the original whenever no English
existed -- so the 20 papers held for translation and two whose translation
failed entered training untranslated, and 1.57 MB of foreign abstracts and
untranslated chunks rode inside English documents. Now: held/failed papers
are out, translation gaps and foreign passages are cut, a document whose
passages are a quarter of it is out (it is owed a translation)."""

import json

from corpus_stage1 import english_only, merged_databank, render_papers

EN = (
    "The Raman spectrum of the sample was measured with a 785 nm laser and the "
    "bands at 1086 and 712 cm-1 are assigned to calcite in this work. "
) * 8
ES = (
    "Los resultados de las muestras obtenidas para el análisis muestran que la "
    "composición del material es estable con la temperatura del horno. "
) * 6
GAP = (
    "<!-- translation gap: chunk 3 of 9 kept in the source language (x) -->\n\n"
    "Спектры комбинационного рассеяния образца.\n\n<!-- end translation gap -->"
)


def _ws(tmp_path, docs: dict[str, tuple[str, dict]]):
    root = tmp_path / "ws"
    (root / "databank" / "markdown").mkdir(parents=True)
    rows = []
    for key, (text, extra) in docs.items():
        (root / "databank" / "markdown" / f"{key}.md").write_text(text)
        rows.append({"paper_key": key, "review_status": "accepted",
                     "md_path": f"databank/markdown/{key}.md", **extra})  # fmt: skip
    (root / "databank" / "papers.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    return str(root)


def test_english_only_cuts_gaps_and_foreign_passages():
    text, cut = english_only("\n\n".join([EN, ES, EN, GAP, EN]))
    assert "resultados" not in text and "Спектры" not in text and "calcite" in text
    assert cut["passages"] == 1 and cut["gap_chars"] > 0 and cut["foreign_chars"] > 0


def test_held_failed_and_foreign_papers_stay_out(tmp_path):
    root = _ws(tmp_path, {
        "english": ("\n\n".join([EN * 3, ES, EN * 3]), {}),  # an abstract
        "held": (ES * 4, {"extraction_status": "extract_lingual"}),
        "failed": (EN, {"extraction_status": "translate_failed"}),
        "translated_ok": (EN, {"extraction_status": "extracted", "translated": True}),
        "mostly_foreign": ("\n\n".join([EN, ES, ES, ES]), {}),
    })  # fmt: skip
    docs, stats = render_papers(merged_databank(root), corpus=root)
    kept = {d["doc_id"] for d in docs}
    assert kept == {"paper:english", "paper:translated_ok"}
    assert stats["held_untranslated"] == 2 and stats["foreign_doc"] == 1
    assert stats["docs_trimmed"] == 1 and stats["foreign_chars_cut"] > 0
    english = next(d for d in docs if d["doc_id"] == "paper:english")
    assert "resultados" not in english["text"]


def test_an_english_data_supplement_is_not_excluded_for_its_function_words(tmp_path):
    """SI dumps (XRD measurement logs) carry almost no function words; with no
    foreign passage in them the floor alone must not exclude them."""
    log = "\n\n".join(
        f"Dataset Name Rvdth-{i} File name I:\\xrd\\{i}.raw Scan Axis Gonio "
        f"Start Position 2.0050 End Position 69.9950 Step Size 0.0100 Anode Cu"
        for i in range(40)
    )
    root = _ws(tmp_path, {"si": (log, {"record_kind": "supplement"})})
    docs, stats = render_papers(merged_databank(root), corpus=root)
    assert [d["doc_id"] for d in docs] == ["paper:si"] and stats["non_english"] == 0
