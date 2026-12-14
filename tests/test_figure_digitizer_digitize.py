"""tools/figure_digitizer/digitize.py: each candidate figure of a paper
becomes one record, and what cannot be sourced says why. The full-page leak
(a crop the size of its page) relocates perfectly and would otherwise sail
through as a plot."""

from __future__ import annotations

import json

import fitz  # pymupdf
import numpy as np
from PIL import Image

from tools.figure_digitizer import digitize as D
from tools.figure_digitizer import source as S

_FIGTEXT = (
    "A line plot. The x-axis shows wavelength in nm from 380 to 450 with tick "
    "marks every 10 nm. The y-axis shows intensity in arbitrary units. Several sharp peaks."
)


def _crop(doc, pno: int, rect, out) -> None:
    pm = doc[pno].get_pixmap(dpi=int(S.CROP_DPI))
    img = Image.frombytes("RGB", (pm.width, pm.height), pm.samples)
    k = S.CROP_DPI / S.PT_PER_INCH
    img.crop(tuple(int(v * k) for v in (rect.x0, rect.y0, rect.x1, rect.y1))).save(out)


def test_each_candidate_figure_is_sourced_or_says_why_not(tmp_path):
    doc = fitz.open()
    for pno in range(3):
        page = doc.new_page(width=400, height=500)
        page.insert_text((50, 60), f"page {pno} " * 6, fontsize=11)
        if pno == 1:
            shape = page.new_shape()
            shape.draw_rect(fitz.Rect(80, 200, 320, 380))
            pts = [(80 + i * 2.4, 340 - (40 if i % 17 else 120)) for i in range(101)]
            shape.draw_polyline([fitz.Point(*p) for p in pts])
            shape.finish(width=1.0)
            shape.commit()
    (tmp_path / "pdfs").mkdir()
    doc.save(tmp_path / "pdfs" / "k.pdf")
    figs = tmp_path / "databank" / "figures" / "k"
    figs.mkdir(parents=True)
    _crop(doc, 1, fitz.Rect(80, 200, 320, 380), figs / "fig_01.png")
    # the full-page leak: the page as the extractor rendered it
    doc[2].get_pixmap(dpi=int(S.CROP_DPI)).save(figs / "fig_02.png")
    (figs / "fig_04.png").write_bytes(b"\x89PNG\r\n\x1a\n not an image")
    # a crop from another document: nowhere on these pages
    noise = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    Image.fromarray(noise).save(figs / "fig_05.png")
    doc.close()
    names = ("fig_01.png", "fig_02.png", "fig_03.png", "fig_04.png", "fig_05.png")
    (tmp_path / "databank" / "figtext").mkdir()
    (tmp_path / "databank" / "figtext" / "k.json").write_text(json.dumps({
        "paper_key": "k",
        "figs": [{"fig": n, "caption": "Fig. 2 LIBS spectrum of the sample", "figtext": _FIGTEXT} for n in names],
    }))  # fmt: skip

    rec = D.process_paper(str(tmp_path), "k")
    got = {f["fig"]: (f["status"], f["reject_reason"]) for f in rec["figs"]}
    assert got == {
        "fig_01.png": ("sourced", None),
        "fig_02.png": ("not_a_plot", "full_page_render"),
        "fig_03.png": ("rejected", "crop_missing"),
        "fig_04.png": ("rejected", "crop_unreadable"),
        "fig_05.png": ("rejected", "not_relocated"),
    }
