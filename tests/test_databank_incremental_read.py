"""The databank's incremental JSONL index (2026-10-10): every read parsed the whole 426 MB append-only file on the
mission's event-loop thread; now a read parses only appended bytes and returns fresh objects.
"""

import json
import os

import pytest

from agent.actions import scholarly_actions as sa
from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects


def _write(path, rows, mode="a", newline=True):
    with open(path, mode, encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + ("\n" if newline else ""))


@pytest.fixture
def ws(tmp_path):
    sa._JSONL_INDEX.clear()
    (tmp_path / "databank").mkdir()
    yield tmp_path
    sa._JSONL_INDEX.clear()


@pytest.mark.asyncio
async def test_last_record_wins_and_appends_are_read_incrementally(ws):
    p = ws / "databank" / "papers.jsonl"
    _write(
        p,
        [
            {"paper_key": "a", "v": 1},
            {"paper_key": "b", "v": 1},
            {"paper_key": "a", "v": 2},
        ],
    )
    fx = LocalEffects(str(ws))
    db = await sa.read_databank(fx)
    assert db["a"]["v"] == 2 and db["b"]["v"] == 1
    offset = sa._JSONL_INDEX[str(p)]["offset"]
    assert offset == os.path.getsize(p)
    await sa.append_records(fx, [{"paper_key": "b", "v": 3}])
    db = await sa.read_databank(fx)
    assert db["b"]["v"] == 3 and db["a"]["v"] == 2
    assert sa._JSONL_INDEX[str(p)]["offset"] == os.path.getsize(p) > offset


@pytest.mark.asyncio
async def test_results_are_fresh_objects(ws):
    _write(ws / "databank" / "papers.jsonl", [{"paper_key": "a", "tags": ["x"]}])
    fx = LocalEffects(str(ws))
    first = await sa.read_databank(fx)
    first["a"]["tags"].append("MUTATED")
    first["a"]["review_status"] = "denied"
    second = await sa.read_databank(fx)
    assert second["a"] == {"paper_key": "a", "tags": ["x"]}


@pytest.mark.asyncio
async def test_unterminated_tail_waits_for_its_newline(ws):
    p = ws / "databank" / "papers.jsonl"
    _write(p, [{"paper_key": "a", "v": 1}])
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"paper_key": "a", "v"')  # a writer mid-append
    fx = LocalEffects(str(ws))
    assert (await sa.read_databank(fx))["a"]["v"] == 1
    with open(p, "a", encoding="utf-8") as f:
        f.write(": 2}\n")
    assert (await sa.read_databank(fx))["a"]["v"] == 2


@pytest.mark.asyncio
async def test_rewritten_or_truncated_file_rebuilds(ws):
    p = ws / "databank" / "papers.jsonl"
    _write(p, [{"paper_key": "a", "v": 1}, {"paper_key": "b", "v": 1}])
    fx = LocalEffects(str(ws))
    await sa.read_databank(fx)
    tmp = ws / "databank" / "papers.jsonl.tmp"
    _write(tmp, [{"paper_key": "c", "v": 9}], mode="w")
    os.replace(tmp, p)  # compaction: new inode
    assert set(await sa.read_databank(fx)) == {"c"}
    _write(p, [{"paper_key": "d", "v": 1}], mode="w")  # truncated in place
    assert set(await sa.read_databank(fx)) == {"d"}
    os.remove(p)
    assert await sa.read_databank(fx) == {}


@pytest.mark.asyncio
async def test_garbage_lines_are_skipped_and_extraction_overlays(ws):
    p = ws / "databank" / "papers.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        f.write('{"paper_key": "a", "title": "T"}\nnot json\n[1, 2]\n')
    _write(ws / "databank" / "extraction.jsonl", [{"paper_key": "a", "extraction_status": "extracted"},
                                                  {"paper_key": "orphan", "extraction_status": "failed"}])  # fmt: skip
    db = await sa.read_databank(LocalEffects(str(ws)))
    assert db["a"] == {"paper_key": "a", "title": "T", "extraction_status": "extracted"}
    assert db["orphan"]["extraction_status"] == "failed"


@pytest.mark.asyncio
async def test_mock_effects_keep_reading_their_own_files():
    fx = MockEffects(
        files={"databank/papers.jsonl": json.dumps({"paper_key": "m", "v": 1}) + "\n"}
    )
    assert (await sa.read_databank(fx))["m"]["v"] == 1
    assert not sa._JSONL_INDEX
