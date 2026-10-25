"""The forgetting-bench page (operator, 2026-10-14): checkpoints grouped by registry lineage in registry
order, a dagger where the interval includes zero, and the hand-written notes kept across regenerations.
"""

import json
from pathlib import Path

import bench_forgetting_report as B

DATA = Path(__file__).resolve().parent.parent / "bench" / "forgetting_cpu.json"


def test_the_page_groups_by_lineage_in_registry_order(tmp_path):
    out = json.loads(DATA.read_text())
    page = B.render_markdown(out)
    cpt, xml = page.index("**cpt1-r1 lineage (corpus c4)**"), page.index(
        "**xml1-r1 lineage (corpus c6)**"
    )
    assert (
        cpt
        < page.index("`p19-c4-cpt1-r1-s1-e093` |")
        < page.index("`p19-c4-cpt1-r1-s2` |")
        < xml
    )
    assert xml < page.index("`p22c-c6-xml1-r1-s1` |") < page.index("`p22l-c6-xml1-r1-s2` |")
    assert "| base | — | 11.5 | 66.2 avg | 70.4 avg | 38.2 |" in page
    assert (
        "| -0.5† |"
        in page.split("`p19-c4-cpt1-r1-s1-e093` |", 1)[1].split("\n", 1)[0] + "|"
    )


def test_hand_written_notes_survive_a_regeneration(tmp_path):
    out = json.loads(DATA.read_text())
    page = tmp_path / "page.md"
    B.write_markdown(str(page), out)
    page.write_text(page.read_text() + "\n## Findings\n\nkept\n")
    B.write_markdown(str(page), out)
    text = page.read_text()
    assert text.count("## Findings") == 1 and text.rstrip().endswith("kept")
    assert text.count(B.NOTES_MARK) == 1


def test_regeneration_is_idempotent(tmp_path):
    out = json.loads(DATA.read_text())
    page = tmp_path / "page.md"
    B.write_markdown(str(page), out)
    page.write_text(page.read_text() + "\n## Notes\n\nkept\n")
    B.write_markdown(str(page), out)
    once = page.read_text()
    B.write_markdown(str(page), out)
    assert page.read_text() == once
