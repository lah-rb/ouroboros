"""The databank's incremental JSONL index (2026-10-10): every read parsed the whole 426 MB append-only file on the
mission's event-loop thread; now a read parses only appended bytes and returns fresh objects.
"""

import json
import os

import pytest

from agent import databank as sa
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


# ── the line rules: one reader for the agent and the host tools ──────────


def _raw(path, data: bytes):
    with open(path, "ab") as f:
        f.write(data)


def test_nul_padding_is_stripped_and_the_row_read(ws):
    """A power cut leaves NUL bytes where an unflushed append was; the next row
    lands after them on the same line. That row is read, not skipped."""
    p = ws / "databank" / "papers.jsonl"
    _raw(p, b'{"paper_key": "a", "v": 1}\n')
    _raw(p, b"\x00" * 64 + b'{"paper_key": "b", "v": 1}\n')
    _raw(p, b'{"paper_key": "c", "v": 1}\x00\x00\n')
    _raw(p, b'{"paper_key": "a", "v": 2,\x00 "w": 1}\n')  # NULs inside: no row
    rows = sa.jsonl_rows(p)
    assert rows == {
        "a": {"paper_key": "a", "v": 1},
        "b": {"paper_key": "b", "v": 1},
        "c": {"paper_key": "c", "v": 1},
    }


@pytest.mark.asyncio
async def test_nul_padding_reads_the_same_without_a_disk():
    fx = MockEffects(
        files={"databank/papers.jsonl": "\x00\x00" + json.dumps({"paper_key": "m"})}
    )
    assert (await sa.read_databank(fx)) == {"m": {"paper_key": "m"}}


def test_a_row_holding_next_line_or_line_separator_is_one_row(ws):
    """Split on b"\\n" only: str.splitlines() breaks a row at U+0085 / U+2028
    (spectra's papers.jsonl holds 50 such rows)."""
    p = ws / "databank" / "papers.jsonl"
    rows = [
        {"paper_key": "a", "title": "Raman\u0085spectra"},
        {"paper_key": "b", "title": "line sep"},
    ]
    _raw(p, b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows))
    assert sa.jsonl_rows(p) == {r["paper_key"]: r for r in rows}


def test_undecodable_line_is_skipped_and_the_earlier_row_stays(ws):
    p = ws / "databank" / "papers.jsonl"
    _raw(p, b'{"paper_key": "a", "v": 1}\n{"paper_key": "a", "v": "\xff\xfe"}\n')
    assert sa.jsonl_rows(p) == {"a": {"paper_key": "a", "v": 1}}


def test_keyless_row_is_keyed_by_paper_key_and_non_objects_skipped(ws):
    p = ws / "databank" / "papers.jsonl"
    _write(p, [{"doi": "10.1/X"}, [1, 2], "text"])
    assert sa.jsonl_rows(p) == {"doi_10.1_x": {"doi": "10.1/X"}}


def test_jsonl_rows_waits_for_an_unterminated_tail(ws):
    p = ws / "databank" / "papers.jsonl"
    _write(p, [{"paper_key": "a", "v": 1}, {"paper_key": "a", "v": 2}], newline=False)
    assert sa.jsonl_rows(p) == {"a": {"paper_key": "a", "v": 1}}


def test_missing_file_reads_empty_unless_required(ws):
    p = ws / "databank" / "papers.jsonl"
    assert sa.jsonl_rows(p) == {}
    with pytest.raises(FileNotFoundError):
        sa.jsonl_rows(p, required=True)


@pytest.mark.asyncio
async def test_databank_rows_is_read_databank_for_a_root(ws):
    _write(ws / "databank" / "papers.jsonl", [{"paper_key": "a", "title": "T", "x": 1},
                                             {"paper_key": "a", "title": "T2"}])  # fmt: skip
    _write(ws / "databank" / "extraction.jsonl", [{"paper_key": "a", "extraction_status": "extracted"},
                                                  {"paper_key": "o", "extraction_status": "failed"}])  # fmt: skip
    merged = sa.databank_rows(ws)
    # the last row REPLACES (x is gone), the sidecar lays over it, an orphan stays
    assert merged == {
        "a": {"paper_key": "a", "title": "T2", "extraction_status": "extracted"},
        "o": {"paper_key": "o", "extraction_status": "failed"},
    }
    assert merged == await sa.read_databank(LocalEffects(str(ws)))
