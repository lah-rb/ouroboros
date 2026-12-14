"""The lingual pipeline: script detection, verdict routing, translation gate.

Pins the contracts that stop the two failure modes this work exists for:
faithful non-Latin extractions being booked terminal by an English-prose
metric (verdict routing → extract_lingual), and translations silently
dropping quantitative content (the deterministic gate: numeric
preservation, img-tag equality, repetition, length ratio).
"""

from __future__ import annotations

import pytest

from agent.actions.extraction_actions import (
    LINGUAL_NONLATIN_MIN,
    _translation_pending,
    markdown_script_profile,
    script_nonlatin_frac,
)
from agent.actions.translation_actions import (
    chunk_markdown,
    translation_gate,
)

RU = "Спектральный анализ образцов показал значительное поглощение при 532 нм."
ZH = "样品的光谱分析显示在532纳米处有明显吸收，温度为300开尔文。"
KO = "시료의 분광 분석 결과 532 나노미터에서 강한 흡수를 보였다."
EN = "Spectral analysis of the samples showed strong absorption at 532 nm."


# ── script census ─────────────────────────────────────────────────────


def test_script_profile_classifies_scripts():
    assert markdown_script_profile(RU)["cyrillic"] > 0.8
    assert markdown_script_profile(ZH)["cjk"] > 0.8
    assert markdown_script_profile(KO)["hangul"] > 0.8
    en = markdown_script_profile(EN)
    assert en["latin"] > 0.95 and en["nonlatin"] < 0.05
    assert markdown_script_profile("123 456 --- ...")["nonlatin"] == 0.0


def test_mixed_document_nonlatin_fraction():
    mixed = (EN + "\n\n") * 3 + (ZH + "\n\n") * 3
    prof = markdown_script_profile(mixed)
    assert LINGUAL_NONLATIN_MIN < prof["nonlatin"] < 0.9
    assert script_nonlatin_frac(prof) == prof["nonlatin"]
    assert script_nonlatin_frac({}) == 0.0
    assert script_nonlatin_frac(None) == 0.0


# ── verdict routing (through the real policy) ─────────────────────────


@pytest.mark.asyncio
async def test_verdict_routes_lingual_vs_english(monkeypatch, tmp_path):
    """High-numeric/low-span books extract_lingual ONLY on non-Latin docs;
    the same metrics on an English doc keep the retry ladder."""
    import json

    from agent.actions.extraction_actions import action_extract_pdf_batch
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    def rep(key: str, profile: dict) -> str:
        return json.dumps(
            {
                "paper_key": key,
                "md_path": f"markdown/{key}.md",
                "pages": 5,
                "verified_pages": 5,
                "numeric_match_rate": 0.95,
                "span_pass_rate": 0.30,
                "script_profile": profile,
                "max_repeat_words": 0,
                "oversize": False,
                "figures_kept": 1,
                "error": "",
            }
        )

    bank = "\n".join(
        json.dumps(
            {
                "paper_key": k,
                "access_status": "oa_pdf",
                "pdf_path": f"pdfs/{k}.pdf",
            }
        )
        for k in ("ru_paper", "en_paper")
    )
    from agent.effects.protocol import CommandResult

    stdout = (
        rep("ru_paper", {"cyrillic": 0.6, "latin": 0.4, "nonlatin": 0.6})
        + "\n"
        + rep("en_paper", {"latin": 1.0, "nonlatin": 0.0})
    )

    class _ToolEffects(MockEffects):
        async def run_command(self, command, working_dir=None, timeout=30):
            return CommandResult(
                return_code=0, stdout=stdout, stderr="", command=" ".join(command)
            )

    fx = _ToolEffects(files={"databank/papers.jsonl": bank})
    si = StepInput(
        context={},
        params={},
        inputs={
            "paper_keys": ["ru_paper", "en_paper"],
            "working_directory": str(tmp_path),
        },
        meta=FlowMeta(flow_name="t", step_id="x"),
        effects=fx,
    )
    await action_extract_pdf_batch(si)
    from agent.databank import read_databank

    bank_after = await read_databank(fx)
    assert bank_after["ru_paper"]["extraction_status"] == "extract_lingual"
    assert "queued for translation" in bank_after["ru_paper"]["failure_reason"]
    assert bank_after["en_paper"]["extraction_status"] == "needs_reextract"


def test_translation_pending_predicate():
    """POST-ACCEPTANCE (2026-08-29): only papers the curator ACCEPTED spend
    translate seats — the 2026-08-22 closure finding executed as selection
    (5 of 27 verdicted translations had gone to papers then denied)."""
    assert _translation_pending(
        {
            "extraction_status": "extract_lingual",
            "md_path": "x.md",
            "review_status": "accepted",
        }
    )
    # unreviewed lingual: waits for the curate lane, not a defect
    assert not _translation_pending(
        {"extraction_status": "extract_lingual", "md_path": "x.md"}
    )
    # denied: never translated — the exact waste the closure measured
    assert not _translation_pending(
        {
            "extraction_status": "extract_lingual",
            "md_path": "x.md",
            "review_status": "denied",
        }
    )
    assert not _translation_pending(
        {"extraction_status": "extract_lingual", "review_status": "accepted"}
    )
    assert not _translation_pending(
        {
            "extraction_status": "extracted",
            "md_path": "x.md",
            "review_status": "accepted",
        }
    )


# ── chunker ───────────────────────────────────────────────────────────


def test_chunker_reassembly_identity_and_boundaries():
    md = "\n\n".join(f"Paragraph {i} " + "x" * 50 for i in range(40))
    chunks = chunk_markdown(md, target_chars=500)
    assert len(chunks) > 1
    assert "\n\n".join(chunks) == md  # identity on reassembly
    assert all(len(c) <= 500 + 70 for c in chunks)  # one block overshoot max


def test_chunker_never_splits_a_block():
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| {i} | {i*2} |" for i in range(50))
    md = "intro\n\n" + table + "\n\nafter"
    chunks = chunk_markdown(md, target_chars=100)
    assert any(table in c for c in chunks)  # the table stayed whole


# ── translation gate ──────────────────────────────────────────────────

SRC = (
    "Результаты при 532 нм и 300 К.\n\n"
    '<img src="../figures/k/fig_00.png" />\n\n'
    "Таблица: 1.25, 3.7e-4, 950."
)
GOOD = (
    "Results at 532 nm and 300 K.\n\n"
    '<img src="../figures/k/fig_00.png" />\n\n'
    "Table: 1.25, 3.7e-4, 950."
)


def test_gate_passes_faithful_translation():
    g = translation_gate(SRC, GOOD)
    assert g["passed"], g["problems"]
    assert g["numeric_preservation"] == 1.0


def test_gate_catches_dropped_numbers_and_figures():
    no_table = GOOD.replace("Table: 1.25, 3.7e-4, 950.", "Table omitted.")
    g = translation_gate(SRC, no_table)
    assert not g["passed"] and any("numeric" in p for p in g["problems"])

    no_img = GOOD.replace('<img src="../figures/k/fig_00.png" />', "")
    g2 = translation_gate(SRC, no_img)
    assert not g2["passed"] and any("img" in p for p in g2["problems"])


def test_gate_catches_degeneration_and_bloat():
    looped = GOOD + " loop" * 400
    g = translation_gate(SRC, looped)
    assert not g["passed"]
    tiny = "532 300 1.25 3.7e-4 950 <img />"
    g2 = translation_gate(SRC, tiny)
    assert not g2["passed"] and any("ratio" in p or "img" in p for p in g2["problems"])


# ── selection/claims ──────────────────────────────────────────────────


def test_script_profile_covers_arabic_hebrew():
    from agent.actions.extraction_actions import markdown_script_profile

    fa = markdown_script_profile("طیف‌سنجی نمونه‌ها در ۵۳۲ نانومتر")
    assert fa["nonlatin"] > 0.9 and fa["arabic"] > 0.9
    he = markdown_script_profile("ספקטרוסקופיה של דגימות")
    assert he["hebrew"] > 0.9


@pytest.mark.asyncio
async def test_translate_drain_partial_progress_two_rounds(monkeypatch):
    """A paper over the round budget BANKS chunks instead of blocking.

    The original whole-paper budget check head-of-line-blocked the lane:
    deterministic selection re-offered the same over-budget paper every
    window and declined it, freezing `translated` while the lingual queue
    grew. Round 1 must bank a slice; round 2 completes, gates, books.
    """
    import json

    from agent.databank import read_databank
    from agent.actions.translation_actions import (
        _TRANSLATE_CLAIMS,
        _parts_path,
        action_translate_drain_batch,
        chunk_markdown,
    )
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "2")
    # Three ~12k-char paragraphs, VARIED wording (the gate's degeneration
    # check rightly rejects `"x " * 500` fixtures) with distinct numerics.
    paras = [
        " ".join(
            f"sample{j} of series {i} yields {i * 1000 + j} counts" for j in range(300)
        )
        for i in range(3)
    ]
    src = "\n\n".join(paras)
    chunks = chunk_markdown(src)
    assert len(chunks) == 3
    rec = {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
        "script_profile": {"cjk": 0.6},
    }
    fx = MockEffects(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
        },
        # Identity "translations" pass the deterministic gate (numeric 1.0,
        # ratio 1.0, no img tags either side).
        inference_responses=[chunks[0], chunks[1], chunks[2]],
    )

    def _si():
        return StepInput(
            context={},
            params={},
            inputs={},
            meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
            effects=fx,
        )

    _TRANSLATE_CLAIMS.clear()
    out1 = await action_translate_drain_batch(_si())
    assert out1.result["status"] == "progress" and out1.result["banked"] == 2
    parts = (await fx.read_file(_parts_path("p1"))).content.strip().splitlines()
    assert len(parts) == 2
    assert not _TRANSLATE_CLAIMS

    out2 = await action_translate_drain_batch(_si())
    assert out2.result["status"] == "translated"
    bank = await read_databank(fx)
    assert bank["p1"]["extraction_status"] == "extracted"
    assert bank["p1"]["translated"] is True
    # Parts reclaimed after the verdict.
    assert not (await fx.read_file(_parts_path("p1"))).content.strip()
    assert not _TRANSLATE_CLAIMS


@pytest.mark.asyncio
async def test_translate_chunk_img_mismatch_is_repaired_without_a_retry(monkeypatch):
    """A chunk that drops its <img> tag has the tag put back MECHANICALLY
    before the span is judged (2026-09-19: every dropped tag measured sat in
    an image-only div whose caption survived), so no retry is spent on it —
    the live failure mode was 7/9 tags surviving and burning both
    whole-paper attempts on single-chunk drops."""
    import json

    from agent.actions.translation_actions import (
        _TRANSLATE_CLAIMS,
        action_translate_drain_batch,
    )
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = (
        "Результаты при 532 нм.\n\n"
        '<img src="../figures/p1/fig_00.png" />\n\n'
        "Таблица: 1.25 и 950."
    )
    good = (
        "Results at 532 nm.\n\n"
        '<img src="../figures/p1/fig_00.png" />\n\n'
        "Table: 1.25 and 950."
    )
    dropped = good.replace('<img src="../figures/p1/fig_00.png" />', "(figure)")
    rec = {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
    }
    fx = MockEffects(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
        },
        inference_responses=[dropped, good],  # retry rescues the tag
    )
    si = StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
        effects=fx,
    )
    _TRANSLATE_CLAIMS.clear()
    out = await action_translate_drain_batch(si)
    assert out.result["status"] == "translated", out.result
    from agent.databank import read_databank

    bank = await read_databank(fx)
    assert bank["p1"]["translated"] is True
    # one call: the dropped tag was reinserted, not re-asked for
    assert len([c for c in fx.calls if c.method == "run_inference"]) == 1
    assert (
        '<img src="../figures/p1/fig_00.png" />'
        in fx._files["databank/markdown/p1.en.md"]
    )
    assert bank["p1"]["translation_quality"]["img_tags"] == [1, 1]


# ── furniture-aware gate + relevance ordering ─────────────────────────


def test_refs_section_stripped_across_languages():
    from agent.actions.translation_actions import strip_reference_section

    for heading in (
        "## 参考文献",
        "## 文 献",
        "## References",
        "# REFERENCES.",
        "### 참 고 문 헌",
        "## Список литературы",
        # 2026-10-03: missed by the old pattern, failing correct translations
        "## 7. References",
        "### **REFERENCES**",
        "## Referências Bibliográficas",
        "## REFERÊNCIAS",
        "## Bibliografía",
        "## Références bibliographiques",
        "## Literature Cited",
        "## Литература",
        "## Notes and References",
        "## VI. Bibliography:",
    ):
        md = "body 532 nm\n\n" + heading + "\n\n[1] Author, 2020, 42(6): 276-277."
        assert strip_reference_section(md).strip() == "body 532 nm", heading
    # No heading -> full text stands (never over-strip).
    plain = "body 532 nm\n\n[1] Author, 2020."
    assert strip_reference_section(plain) == plain
    # Only the reference SECTION goes: an annex after it still counts
    # (SPECTRHABENT, 2026-10-03), and so does each later chapter.
    md = "# Report\n\nbody 532\n\n## Bibliographie\n\n[1] A, 2010, 12.\n\n## Annexe 1\n\nTable 1086 cm-1\n"
    assert (
        strip_reference_section(md)
        == "# Report\n\nbody 532\n\n## Annexe 1\n\nTable 1086 cm-1\n"
    )
    md = "## Ch 1\n\n41\n\n### References\n\n[1] 1999\n\n## Ch 2\n\n77\n\n### References\n\n[2] 2001\n"
    assert strip_reference_section(md) == "## Ch 1\n\n41\n\n## Ch 2\n\n77\n\n"
    # A heading that merely CONTAINS the word is a section, not the list.
    for heading in (
        "## Reference materials",
        "## Results and references to prior work",
    ):
        md = "body\n\n" + heading + "\n\ntext 532"
        assert strip_reference_section(md) == md, heading


def test_gate_ignores_reference_furniture_but_guards_body():
    """Citation reformatting must not fail the gate; dropped BODY numbers
    still must. This is the live failure class: 46-69% of failed papers'
    numeric tokens were reference-list years/volumes/pages."""
    src = (
        "Raman peak at 1085 and 532 nm.\n\n"
        "## 参考文献\n\n"
        "[1] 现代语言学, 2025, 13(8): 955-963.\n"
        "[2] Anal. Chem., 2016, 88(21): 10530-10537.\n"
    )
    # Translation keeps the body, consolidates/reformats every citation.
    out_refs_mangled = (
        "Raman peak at 1085 and 532 nm.\n\n## References\n\n[1-2] (refs)."
    )
    g = translation_gate(src, out_refs_mangled)
    assert g["numeric_preservation"] == 1.0
    assert g["passed"], g["problems"]
    # A body number lost is still a failure.
    out_body_loss = "Raman peak at 532 nm.\n\n## References\n\n[1-2] (refs)."
    g2 = translation_gate(src, out_body_loss)
    assert not g2["passed"] and any("numeric" in p for p in g2["problems"])


@pytest.mark.asyncio
async def test_translate_chunk_numeric_miss_gets_one_retry(monkeypatch):
    """A chunk that drops body numbers is retried once at chunk level."""
    import json

    from agent.actions.translation_actions import (
        _TRANSLATE_CLAIMS,
        action_translate_drain_batch,
    )
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "8")
    src = "Измерения при 532 нм показали пик на 1085 и ширину 14.2."
    good = "Measurements at 532 nm showed a peak at 1085 and a width of 14.2."
    truncated = "Measurements at 532 nm."  # dropped 1085 and 14.2
    rec = {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
    }
    fx = MockEffects(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
        },
        inference_responses=[truncated, good],
    )
    si = StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
        effects=fx,
    )
    _TRANSLATE_CLAIMS.clear()
    out = await action_translate_drain_batch(si)
    assert out.result["status"] == "translated", out.result
    assert len([c for c in fx.calls if c.method == "run_inference"]) == 2


# ── which paper the translate lane takes next ─────────────────────────
#
# select_translation_paper orders the eligible papers by (not a patch,
# deferred, tag strength, size, key); claimed and set-aside (unreadable)
# papers are not eligible. One row per decision: (bank, claimed, deferred,
# unreadable, the paper taken).


def _lingual(pages: int | None = None, tag: str | None = None, **kw) -> dict:
    rec = {"extraction_status": "extract_lingual", "md_path": "x.md",
           "review_status": "accepted"}  # fmt: skip
    if pages is not None:
        rec["extraction_quality"] = {"pages": pages}
    if tag is not None:
        rec["tags"] = [{"relevance": tag}]
    return {**rec, **kw}


_PATCH = {"retranslate": True, "translated": True, "md_path": "x",
          "review_status": "accepted"}  # fmt: skip
_TAGGED = {"a_stray": _lingual(tag="adjacent"), "z_close": _lingual(tag="close"),
           "m_untagged": _lingual()}  # fmt: skip
_TWO = {"aaa_wedged": _lingual(), "zzz_fresh": _lingual()}
_SIZES = {"big": _lingual(300), "small": _lingual(10), "mid": _lingual(40)}
_HEAD = {"a": _lingual(1), "b": _lingual(5)}
_SELECTION = {
    # relevance first: z_close wins despite sorting last alphabetically
    "strong_tag_first": (_TAGGED, (), (), (), "z_close"),
    "claimed_is_skipped": (_TAGGED, ("z_close",), (), (), "a_stray"),
    # THE head-of-line bug: a chunk failing every retry re-offered its paper
    # forever (live: one degenerating chunk held the lane for hours while 87
    # papers sat at zero attempts). A deferred paper sorts last, not banned.
    "undeferred_by_key": (_TWO, (), (), (), "aaa_wedged"),
    "deferred_sorts_last": (_TWO, (), ("aaa_wedged",), (), "zzz_fresh"),
    "deferred_alone_still_taken": (
        {"aaa_wedged": _lingual()}, (), ("aaa_wedged",), (), "aaa_wedged"),
    # recovered packs per hour: the shortest of equal tags first
    "smallest_first": (_SIZES, (), (), (), "small"),
    "tag_outranks_size": (
        {**_SIZES, "big": _lingual(300, tag="exact")}, (), (), (), "big"),
    # 2026-10-14: an unreadable head is set aside for the process (a restart,
    # an empty set, tries it again); with only set-aside papers, nothing
    "head_first": (_HEAD, (), (), (), "a"),
    "unreadable_head_set_aside": (_HEAD, (), (), ("a",), "b"),
    "only_unreadable_left": ({"a": _lingual(1)}, (), (), ("a",), None),
    # operator ruling 2026-10-05: the injection repair's patches go ahead of
    # papers with no English at all (seven theses had queued ahead of them)
    "patch_first": ({"patch": _PATCH, "first": _lingual()}, (), (), (), "patch"),
    "first_translation_after_patches": ({"first": _lingual()}, (), (), (), "first"),
    "patch_without_markdown_owes_nothing": (
        {"patch": {**_PATCH, "md_path": ""}}, (), (), (), None),
}  # fmt: skip


@pytest.mark.parametrize(
    "bank,claimed,deferred,unreadable,taken",
    list(_SELECTION.values()),
    ids=list(_SELECTION),
)
def test_the_translate_lane_takes_papers_in_order(
    bank, claimed, deferred, unreadable, taken
):
    from agent.actions import translation_actions as ta

    ta._TRANSLATE_CLAIMS.update(claimed)
    ta._TRANSLATE_DEFERRED.update(deferred)
    ta._TRANSLATE_UNREADABLE.update(unreadable)
    assert ta.select_translation_paper(bank) == taken


@pytest.mark.asyncio
async def test_a_chunk_is_banked_as_it_lands_not_at_the_end_of_the_round(monkeypatch):
    """Under continuous scheduling a round of eight chunks can run 20+
    minutes against a contended server (observed on the first v2 mileage
    run). Banking only after the round's gather means a stop anywhere in
    that window discards every completed chunk — the same class of loss
    that per-item extraction fixed."""
    import json

    from agent.actions.translation_actions import (
        _TRANSLATE_CLAIMS,
        action_translate_drain_batch,
        chunk_markdown,
    )
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", "3")
    paras = [
        " ".join(f"item{j} of set {i} reads {i * 100 + j} units" for j in range(300))
        for i in range(3)
    ]
    src = "\n\n".join(paras)
    chunks = chunk_markdown(src)
    rec = {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
    }

    banked_when = []

    class _Watching(MockEffects):
        async def append_file(self, path, content):
            if "translations" in path:
                # How many chunk inferences had completed at this point?
                banked_when.append(self._done)
            return await super().append_file(path, content)

        _done = 0

        async def run_inference(self, *a, **k):
            out = await super().run_inference(*a, **k)
            self._done += 1
            return out

    fx = _Watching(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
        },
        inference_responses=list(chunks),
    )
    si = StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
        effects=fx,
    )
    _TRANSLATE_CLAIMS.clear()
    await action_translate_drain_batch(si)

    # One append per chunk, each landing while the round was still in
    # flight — not a single batched write at the end.
    assert len(banked_when) >= len(chunks), banked_when
    assert banked_when[0] < len(chunks), (
        f"first bank happened after {banked_when[0]} of {len(chunks)} chunks "
        "— that is end-of-round batching, not per-chunk durability"
    )


# ── exact-token output budgets ────────────────────────────────────────


def _budget_fixture(monkeypatch, n_chunks=2):
    """A claimable lingual paper whose chunks are ready to translate."""
    import json

    from agent.actions.translation_actions import _TRANSLATE_CLAIMS, chunk_markdown
    from agent.effects.mock import MockEffects

    monkeypatch.setenv("OUROBOROS_TRANSLATE_CHUNKS", str(n_chunks))
    paras = [
        " ".join(f"probe{j} of run {i} gives {i * 1000 + j} counts" for j in range(300))
        for i in range(n_chunks)
    ]
    src = "\n\n".join(paras)
    chunks = chunk_markdown(src)
    assert len(chunks) == n_chunks
    rec = {
        "paper_key": "p1",
        "extraction_status": "extract_lingual",
        "md_path": "databank/markdown/p1.md",
        "review_status": "accepted",
        "script_profile": {"cjk": 0.6},
    }
    fx = MockEffects(
        files={
            "databank/papers.jsonl": json.dumps(rec) + "\n",
            "databank/markdown/p1.md": src,
        },
        inference_responses=list(chunks),
    )
    _TRANSLATE_CLAIMS.clear()
    return fx, chunks


def _budgets_sent(fx):
    return [
        c.args["config_overrides"]["max_tokens"]
        for c in fx.calls
        if c.method == "run_inference"
    ]


@pytest.mark.asyncio
async def test_translate_budget_uses_exact_tokens_when_the_server_answers(monkeypatch):
    """THE fix for the moving-target char heuristic. len(chunk)/2 erred in
    BOTH directions by script: ~1.75x source tokens for Latin/Cyrillic
    (live: a 13,236-token chunk entitled max_gen=22,686 and starved the
    pool) and BELOW expected output length for dense CJK — silent
    truncation that drops trailing numbers and reads as a numeric-gate
    failure. With exact counts the budget is tokens * margin, per chunk."""
    from agent.actions.translation_actions import (
        _TRANSLATE_OUT_MARGIN,
        action_translate_drain_batch,
    )
    from agent.models import FlowMeta, StepInput

    fx, chunks = _budget_fixture(monkeypatch)
    fx._token_counts = [3000, 5000]

    await action_translate_drain_batch(
        StepInput(
            context={},
            params={},
            inputs={},
            meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
            effects=fx,
        )
    )
    assert _budgets_sent(fx) == [
        int(3000 * _TRANSLATE_OUT_MARGIN),
        int(5000 * _TRANSLATE_OUT_MARGIN),
    ]
    # One BATCHED count for the round's slice, not one call per chunk.
    assert len([c for c in fx.calls if c.method == "token_count"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("counts", [[], [3000]], ids=["server_silent", "short_answer"])
async def test_translate_budget_degrades_whole_to_the_char_heuristic(
    monkeypatch, counts
):
    """[] means "the server would not say" — the documented degrade path,
    not an error. The estimate there is curation's SCRIPT-AWARE one (the old
    len/2 gave dense CJK about a third of what its English needs) times the
    margin, as the exact path multiplies the exact count (2026-10-05). A
    count list SHORTER than the slice (the server answered for one of two
    chunks) falls back whole too: zipped partway, a half-exact,
    half-heuristic round would misbudget chunks silently, and which half got
    which answer would be unrecoverable afterwards."""
    from agent.actions.curate_doc import estimate_doc_tokens
    from agent.actions.translation_actions import (
        _TRANSLATE_OUT_MARGIN,
        action_translate_drain_batch,
    )
    from tests.conftest import translate_step

    fx, chunks = _budget_fixture(monkeypatch)
    fx._token_counts = counts
    await action_translate_drain_batch(translate_step(fx))
    want = [
        max(1024, int(estimate_doc_tokens(c) * _TRANSLATE_OUT_MARGIN)) for c in chunks
    ]
    assert _budgets_sent(fx) == want


# ── chunk-failure deferral ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_drain_round_itself_defers_and_forgives(monkeypatch):
    """End-to-end through the action: a chunk failure adds the paper to
    the deferred set; a later clean round removes it."""
    from agent.actions.translation_actions import (
        _TRANSLATE_DEFERRED,
        action_translate_drain_batch,
    )
    from agent.models import FlowMeta, StepInput

    fx, chunks = _budget_fixture(monkeypatch)
    fx._inference_responses = ["", ""]  # every chunk comes back empty -> raises

    def _si():
        return StepInput(
            context={},
            params={},
            inputs={},
            meta=FlowMeta(flow_name="translate_drain", step_id="drain"),
            effects=fx,
        )

    _TRANSLATE_DEFERRED.clear()
    out = await action_translate_drain_batch(_si())
    # Both chunks failed: a progress round with two recorded failures.
    assert out.result["status"] == "progress" and out.result["failing"] == 2
    assert "p1" in _TRANSLATE_DEFERRED

    # The retry ladder consumed 2 responses per failing chunk; reload with
    # clean identity translations and the SAME paper (alone -> still last
    # -> still selected) completes and is forgiven.
    fx._inference_responses = list(chunks)
    fx._inference_index = 0
    out2 = await action_translate_drain_batch(_si())
    assert out2.result["status"] == "translated"
    assert "p1" not in _TRANSLATE_DEFERRED


# ── Latin-script language vote ────────────────────────────────────────


def test_latin_language_vote_separates_the_census_cases():
    """Script is not language: the lingual gate keys on non-Latin LETTERS,
    so 168 Spanish/French/Portuguese/German papers sailed through as
    "English" — 22 already packed for a 1B trainee that must not eat
    mixed-language record cards. The vote separates on stopwords."""
    from agent.actions.extraction_actions import (
        LINGUAL_LATIN_MIN_CONF,
        latin_language_vote,
    )

    es = (
        "los resultados de las muestras obtenidas para el análisis "
        "muestran que la composición del material con más fases entre "
    ) * 30
    en = (
        "the results and the spectra were measured with this method "
        "that was applied from which regions have been selected "
    ) * 30
    lg, conf = latin_language_vote(es)
    assert lg == "es" and conf >= LINGUAL_LATIN_MIN_CONF
    lg, conf = latin_language_vote(en)
    assert lg == "en"
    # Too short to judge -> no guess, never a route.
    assert latin_language_vote("tabla 1 2 3") == ("", 0.0)


@pytest.mark.asyncio
async def test_a_clean_spanish_batch_extraction_routes_to_lingual(tmp_path):
    """The forward fix: an extraction whose METRICS pass (numerics, span,
    no loop) but whose text votes Spanish books extract_lingual, not
    extracted — the metrics measure fidelity, never language, and the
    script gate cannot see Latin-script languages at all."""
    import json as _json
    import os as _os

    from agent.actions.extraction_actions import action_extract_pdf_batch
    from agent.databank import read_databank
    from agent.effects.mock import MockEffects
    from agent.effects.protocol import CommandResult
    from agent.models import FlowMeta, StepInput

    es_text = (
        "los resultados de las muestras obtenidas para el análisis "
        "muestran que la composición del material con más fases entre "
    ) * 30
    (tmp_path / "databank" / "markdown").mkdir(parents=True)
    (tmp_path / "databank" / "markdown" / "p1.md").write_text(es_text, encoding="utf-8")
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "p1.pdf").write_bytes(b"%PDF-1.4 x")

    rec = {
        "paper_key": "p1",
        "access_status": "oa_pdf",
        "pdf_path": "pdfs/p1.pdf",
        "title": "T",
    }
    report = {
        "paper_key": "p1",
        "md_path": _os.path.join("markdown", "p1.md"),
        "pages": 4,
        "total_pages": 4,
        "verified_pages": 4,
        "numeric_match_rate": 1.0,
        "span_pass_rate": 0.95,
        "max_repeat_words": 3,
        "figures_kept": 0,
        "script_profile": {"latin": 0.99, "nonlatin": 0.01},
    }
    fx = MockEffects(files={"databank/papers.jsonl": _json.dumps(rec) + "\n"})

    async def fake_run_command(command, working_dir=None, timeout=30):
        return CommandResult(
            return_code=0,
            stdout=_json.dumps(report) + "\n",
            stderr="",
            command=" ".join(command),
        )

    fx.run_command = fake_run_command

    await action_extract_pdf_batch(
        StepInput(
            context={},
            params={},
            inputs={"working_directory": str(tmp_path), "paper_keys": ["p1"]},
            meta=FlowMeta(flow_name="acquire", step_id="extract"),
            effects=fx,
        )
    )
    bank = await read_databank(fx)
    assert bank["p1"]["extraction_status"] == "extract_lingual"
    assert bank["p1"].get("language") == "es"


#: (case, the record's pack fields, outcome, pack_status after). Operator ruling
#: 2026-09-06: packs must be English. A pack cut from the original goes to
#: needs_repack when the English lands; no English can exist after a failure,
#: so an accepted paper's pack is pack_failed (an original-language pack must
#: not stay `packed`). 2026-10-03: a pack VERIFIED ENGLISH (cut from the
#: original straight into English, dev/pack_failed_sonnet.py) stands through
#: any later outcome. A denied paper's pack is not booked, and a SUPPLEMENT
#: child is never packed alone (two English children mis-tagged fr/es were
#: booked pack_failed, 2026-10-15).
PACK_AFTER_TRANSLATION = [
    ("original_pack_translated", {"pack_status": "packed"}, "translated", "needs_repack"),
    ("english_pack_translated", {"pack_status": "packed", "pack_language": "en"}, "translated", "packed"),
    ("english_pack_failed", {"pack_status": "packed", "pack_language": "en"}, "failed", "packed"),
    ("original_pack_failed", {"pack_status": "packed"}, "failed", "pack_failed"),
    ("unpacked_failed", {"pack_status": ""}, "failed", "pack_failed"),
    ("denied_failed", {"review_status": "denied", "pack_status": ""}, "failed", ""),
    ("supplement_failed", {"record_kind": "supplement", "pack_status": "pack_skipped_supplement"},
     "failed", "pack_skipped_supplement"),
    ("supplement_translated", {"record_kind": "supplement", "pack_status": "pack_skipped_supplement"},
     "translated", "pack_skipped_supplement"),
]  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, outcome, after",
    [c[1:] for c in PACK_AFTER_TRANSLATION],
    ids=[c[0] for c in PACK_AFTER_TRANSLATION],
)
async def test_a_translation_outcome_books_the_pack_the_language_allows(
    fields, outcome, after
):
    """Booked on the papers side, which the extraction-side append cannot
    carry (pack_status is not an extraction-owned field)."""
    from agent.actions.translation_actions import _book_pack_state_after_translation
    from agent.databank import read_databank
    from agent.effects.mock import MockEffects
    from tests.conftest import databank_files

    rec = {"paper_key": "p", "review_status": "accepted", "dataset_path": "d.json",
           "extraction_status": "extracted" if outcome == "translated" else "translate_failed",
           **fields}  # fmt: skip
    fx = MockEffects(files=databank_files([rec]))
    await _book_pack_state_after_translation(fx, dict(rec), outcome, "translation: why")
    booked = (await read_databank(fx))["p"]
    assert booked.get("pack_status", "") == after
    assert booked["review_status"] == rec["review_status"]
    if after == "pack_failed":
        assert "translation" in booked["failure_reason"]


def test_gate_rejects_output_that_is_not_english():
    """A model that echoes its source (or half-translates) must fail the gate.
    Nine packs had been cut from .en.md files still in Russian, Japanese or
    Spanish because the gate never looked at the language."""
    from agent.actions.translation_actions import translation_gate

    ru = "Спектры комбинационного рассеяния кварца были получены при 532 нм. " * 40
    assert not translation_gate(ru, ru)["passed"]
    assert any("not English" in p for p in translation_gate(ru, ru)["problems"])
    es = (
        "Los espectros Raman del cuarzo se obtuvieron a 532 nm con un láser verde. "
        * 40
    )
    en = "The Raman spectra of quartz were obtained at 532 nm with a green laser. " * 40
    assert any("not English" in p for p in translation_gate(es, es)["problems"])
    assert not any("not English" in p for p in translation_gate(es, en)["problems"])
    # a numeric table is not judged by function words
    table = "| 465.2 | 1085.1 | 0.93 | 12.4 |\n" * 120
    assert not any(
        "not English" in p for p in translation_gate(table, table)["problems"]
    )
