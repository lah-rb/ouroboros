"""Page-shape text mode: the canonical OCR routing (2026-08-29).

Pins the auto-mode contract in dev/OCR_LANE_2026-08-29.md: text-rich Latin
pages take ONE full-page VL request (the region pipeline is never invoked
for them), no-text-layer and CJK-heavy pages route to the region pipeline,
a failed page-shape call falls back to the region path for THAT page, and
text_mode="region" — the parameter default and the operator rollback —
never touches the page path at all.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

_TOOL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools",
    "pdf_extract",
    "extract_batch.py",
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("_extract_batch_textmode", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eb = _load_tool()
fitz = pytest.importorskip("pymupdf")


LATIN = (
    "The Raman spectrum of quartz exhibits a dominant band at 464 cm-1 "
    "arising from the symmetric Si-O-Si bending mode, with weaker features "
    "at 128, 206, 355, 394, 696, 796, 808, 1063 and 1160 cm-1. "
) * 6
CJK = "この研究では四六四カイザーのラマンバンドを解析した。石英の対称伸縮による。" * 20


class _Result:
    def __init__(self, text):
        self.markdown = {"markdown_texts": text, "markdown_images": {}}


class _FakePipe:
    """Records every predict() so a test can assert which pages reached the
    region pipeline; answers `text` for every page."""

    def __init__(self, text: str = "region-pipeline output 464 cm-1"):
        self.calls: list[str] = []
        self.text = text

    def predict(self, png, **kw):
        self.calls.append(os.path.basename(png))
        return [_Result(self.text)]


def _pdf(tmp_path, pages: list[str], fontname: str = "helv") -> str:
    """A real PDF: one page per entry ('' = blank page, no text layer)."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(
                fitz.Rect(50, 50, 550, 780), text, fontsize=11, fontname=fontname
            )
    p = str(tmp_path / "t.pdf")
    doc.save(p)
    doc.close()
    return p


# ── the router policy (pure function) ────────────────────────────────


def test_router_policy():
    assert eb._route_page("short") == "region", "no text layer -> region"
    assert eb._route_page(LATIN) == "page"
    assert eb._route_page(CJK) == "region", "the measured one-shot failure"
    assert eb._route_page(LATIN + "研究" * 3) == "page", "small admixture stays"


# ── auto mode orchestration ──────────────────────────────────────────


def test_auto_routes_latin_to_page_and_blank_to_region(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path, [LATIN, ""])  # page 0 text-rich, page 1 blank
    pipe = _FakePipe()
    monkeypatch.setattr(eb, "_page_transcribe", lambda *a, **k: "page-shape 464 cm-1")
    rep = eb.extract_paper(
        pipe, pdf, "k1", str(tmp_path / "db"), dpi=72, text_mode="auto"
    )
    assert rep["error"] == ""
    assert rep["pages_page_mode"] == 1
    assert rep["pages_region_mode"] == 1
    assert rep["page_mode_fallbacks"] == 0
    assert len(pipe.calls) == 1, "the Latin page must never reach the pipeline"
    md = open(tmp_path / "db" / rep["md_path"]).read()
    assert "page-shape 464" in md and "region-pipeline output" in md


def test_page_mode_failure_falls_back_to_region_for_that_page(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path, [LATIN])
    pipe = _FakePipe()

    def _boom(*a, **k):
        raise RuntimeError("server hiccup")

    monkeypatch.setattr(eb, "_page_transcribe", _boom)
    rep = eb.extract_paper(
        pipe, pdf, "k2", str(tmp_path / "db"), dpi=72, text_mode="auto"
    )
    assert rep["error"] == ""
    assert rep["page_mode_fallbacks"] == 1
    assert rep["pages_region_mode"] == 1
    assert rep["pages_page_mode"] == 0
    assert len(pipe.calls) == 1, "the fallback is the region pipeline"
    md = open(tmp_path / "db" / rep["md_path"]).read()
    assert "region-pipeline output" in md


def test_the_report_carries_why_each_figure_was_dropped(tmp_path, monkeypatch):
    """The paper's report holds the drop records _collect_figures returns
    (tests/test_pdf_extract_figures.py), beside the counts."""
    drops = [{"crop": "a.png", "reason": "size", "bytes": 10}]
    monkeypatch.setattr(
        eb, "_collect_figures", lambda src, dest, start=0: (0, drops, {})
    )
    rep = eb.extract_paper(
        _FakePipe(), _pdf(tmp_path, [LATIN]), "k4", str(tmp_path / "db"), dpi=72
    )
    assert rep["error"] == ""
    assert (rep["figures_dropped"], rep["figure_drops"]) == (1, drops)


def test_region_mode_never_touches_the_page_path(tmp_path, monkeypatch):
    """The rollback contract: text_mode='region' (also the parameter
    default) must be the historical pipeline exactly."""
    pdf = _pdf(tmp_path, [LATIN])
    pipe = _FakePipe()

    def _forbidden(*a, **k):
        raise AssertionError("page path entered in region mode")

    monkeypatch.setattr(eb, "_page_transcribe", _forbidden)
    rep = eb.extract_paper(pipe, pdf, "k3", str(tmp_path / "db"), dpi=72)
    assert rep["error"] == ""
    assert rep["pages_region_mode"] == 1 and rep["pages_page_mode"] == 0
    assert len(pipe.calls) == 1


# ── the document-level backstops ─────────────────────────────────────


def test_a_loop_the_region_guard_missed_is_collapsed_in_the_file_on_disk(tmp_path):
    """The backstop for loops no region guard sees (across a page boundary,
    page mode, a spawned backend): the report's repeat count is taken on the
    collapsed text, so the file must hold that text, or the agent's gate
    passes a markdown that still loops."""
    loop = " ".join(["the band at 464 cm-1 is"] * 60)  # 360 words, back to back
    pipe = _FakePipe(text=loop)
    rep = eb.extract_paper(
        pipe, _pdf(tmp_path, [""]), "k", str(tmp_path / "db"), dpi=72
    )
    assert rep["error"] == "" and rep["degen_collapsed_words"] > 0
    on_disk = open(tmp_path / "db" / rep["md_path"]).read()
    assert (
        eb._max_repeat_words(on_disk) == rep["max_repeat_words"] <= eb.MAX_REPEAT_WORDS
    )


def test_a_volume_over_the_page_ceiling_is_referred_not_read(tmp_path, monkeypatch):
    """A dispatch shares one timeout across its batch: a book read whole
    burns its companions' budget. It is measured and referred, never OCR'd."""
    monkeypatch.setattr(eb, "_MAX_EXTRACT_PAGES", 2)
    pipe = _FakePipe()
    rep = eb.extract_paper(
        pipe, _pdf(tmp_path, ["", "", ""]), "k", str(tmp_path / "db"), dpi=72
    )
    assert rep["oversize"] is True and rep["error"] == "" and rep["total_pages"] == 3
    assert pipe.calls == [] and not os.listdir(tmp_path / "db" / "markdown")


def test_a_segment_reads_exactly_its_pages_into_its_part_file(tmp_path, monkeypatch):
    """An assembled book is read in segments; an off-by-one drops or doubles
    a page with no error. A segment is never referred as oversize."""
    monkeypatch.setattr(eb, "_MAX_EXTRACT_PAGES", 2)
    pipe = _FakePipe()
    pdf = _pdf(tmp_path, ["", "", "", ""])
    rep = eb.extract_paper(
        pipe, pdf, "k", str(tmp_path / "db"), dpi=72, page_range=(1, 3)
    )
    assert rep["error"] == "" and not rep["oversize"]
    assert pipe.calls == ["p1.png", "p2.png"] and rep["pages"] == 2
    assert rep["md_path"] == os.path.join("markdown", "k.part_0001.md")


class _BlockResult(_Result):
    """A region result that also lists its layout blocks, as paddle's does."""

    def __init__(self, text, blocks):
        super().__init__(text)
        self._blocks = blocks

    def __getitem__(self, name):
        return {"parsing_res_list": self._blocks}[name]


def test_the_blocks_the_ocr_left_out_are_written_where_the_rescore_reads_them(tmp_path):
    """reverify charges every missing word to the markdown unless it excludes
    what the OCR excluded by label; the sidecar the extraction writes is the
    one the rescore loads (writer and reader drift otherwise unseen)."""
    footnote = {"block_label": "footnote", "block_bbox": [72, 720, 288, 744]}
    body = {"block_label": "text", "block_bbox": [72, 72, 500, 400]}

    class Pipe(_FakePipe):
        def predict(self, png, **kw):
            self.calls.append(os.path.basename(png))
            return [_BlockResult("body text 464 cm-1", [body, footnote])]

    rep = eb.extract_paper(
        Pipe(), _pdf(tmp_path, [""]), "k", str(tmp_path / "db"), dpi=72
    )
    assert rep["error"] == ""
    assert eb.load_ignored_regions(str(tmp_path / "db"), "k") == {
        0: [[72.0, 720.0, 288.0, 744.0, "footnote"]]
    }


def test_the_injection_guard_follows_the_documents_own_script(tmp_path):
    """A document written in a non-Latin script legitimately glues native
    words to digits on its Latin-heavy pages; its text layer says which it is,
    and only a Latin document is guarded."""

    class Recognizer:
        guard_injections = None

    russian = "Гранитоиды первой фазы и второй фазы. " * 30
    for text, guarded in ((LATIN, True), (russian, False)):
        pipe = _FakePipe()
        pipe._ouro_recognizer = Recognizer()
        pdf = _pdf(tmp_path, [text], fontname="china-s")  # a font with Cyrillic glyphs
        eb.extract_paper(pipe, pdf, "k", str(tmp_path / "db"), dpi=72)
        assert pipe._ouro_recognizer.guard_injections is guarded


def test_a_paper_that_fails_mid_read_reports_why_and_leaves_no_empty_figure_folder(
    tmp_path,
):
    class Down(_FakePipe):
        def predict(self, png, **kw):
            raise ConnectionError("the layout server went away")

    figs = tmp_path / "db" / "figures" / "k"
    figs.mkdir(parents=True)  # an earlier attempt's, empty
    rep = eb.extract_paper(
        Down(), _pdf(tmp_path, [""]), "k", str(tmp_path / "db"), dpi=72
    )
    assert rep["error"].startswith("ConnectionError") and rep["error_kind"]
    assert not figs.exists()
