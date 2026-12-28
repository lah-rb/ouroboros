"""`history show <turn> --tokens`: a turn's token record as text (2026-12-25).

LLMVP writes the record beside a reply (llmvp/inference/token_record.py, which
documents the layout and is the module that reads it here) and the turn stores
where: a path on the SERVING host, so this runs there. A slip shows as a token
written at a low probability, hence the two filters.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from agent.paths import llmvp_lib


def read_turn_record(turn: dict) -> Any:
    """The turn's token_record.TokenRecord. ValueError says why there is none:
    no reference on the row, no such file here, or not the file the row means."""
    path = turn.get("token_record_path")
    if not path:
        raise ValueError(
            f"turn {turn['turn_id']} has no token record: "
            f"{turn.get('token_record_absent') or 'the server said nothing of one'}"
        )
    lib = llmvp_lib("inference/token_record")
    try:
        return lib.read_record(path, sha256=turn.get("token_record_sha256"))
    except lib.TokenRecordError as e:
        raise ValueError(f"{e} (served by {turn.get('endpoint') or '?'})") from e


def _text(record: Any, token: int) -> str:
    return repr(record.piece(token).decode("utf-8", errors="replace"))


def _prob(logprob: float) -> str:
    p = math.exp(logprob)
    return f"{p:.4f}" if p >= 0.00005 else f"{p:.1e}"


def _leans(header: dict) -> list[str]:
    """The routing lean the rows were written at, and those of the cells
    before them; nothing for a model that is not streamed."""
    if header.get("lean") is None:
        return []
    cached = " · ".join(
        f"{run['tokens']} at {'?' if run['lean'] is None else run['lean']}"
        for run in header["cached_leans"]
    )
    return [f"routing lean {header['lean']}  ·  cached cells: {cached or 'none'}"]


def _recorded(record: Any, entry: dict) -> str:
    """An always-recorded text in the record's head. Of several tokens the rows
    hold the FIRST one's probability (token_record.py says what that is), so
    the head says which they are and where all of them were written."""
    said = f"{entry['name']} {'+'.join(map(str, entry['ids']))} {entry['text']!r}"
    if len(entry["ids"]) < 2:
        return said
    at = ", ".join(map(str, record.written(entry["name"]))) or "no row"
    return f"{said} ({entry['why']}; written at {at})"


def format_record(
    record: Any,
    *,
    span: slice = slice(None),
    rank_above: Optional[int] = None,
    prob_below: Optional[float] = None,
    top: int = 5,
) -> str:
    """The record's head, then a line a token of ``span``: position, id, text,
    the probability and rank the model gave it (before any sampler stage), the
    ``top`` likeliest tokens there, and the always-recorded ones. With
    ``rank_above`` / ``prob_below``, only the tokens either one catches."""
    h, rows = record.header, record.rows
    end, prompt = h["end"], h["prompt"]
    known = [(i, a) for i, a in enumerate(h["always"]) if a["id"] is not None]
    lines = [
        f"{h['model'].get('name')}  request {h['request_id']}  {h['created']}",
        f"prompt {prompt['tokens']} tokens ({prompt['cached']} cached)  ·  "
        f"{record.generated} generated  ·  ended {end['reason']}"
        + (", on the end token (the last row)" if end["by_end_token"] else "")
        + (f": {end['error']}" if end["error"] else ""),
        *_leans(h),
        "always recorded: "
        + " · ".join(
            (
                _recorded(record, a)
                if a["id"] is not None
                else f"{a['name']}: not recorded ({a['why']})"
            )
            for a in h["always"]
        ),
        "",
        f"{'pos':>6} {'id':>7}  {'text':<16} {'prob':>8} {'rank':>6}  "
        "likeliest | always recorded",
    ]
    shown = 0
    for at in range(len(rows))[span]:
        row = rows[at]
        filters = []
        if rank_above is not None:
            filters.append(int(row["rank"]) > rank_above)
        if prob_below is not None:
            filters.append(math.exp(row["logprob"]) < prob_below)
        if filters and not any(filters):
            continue
        shown += 1
        others = "  ".join(
            f"{_prob(lp)} {_text(record, int(t))}"
            for t, lp in zip(row["top_ids"][:top], row["top_logprobs"][:top])
        )
        always = "  ".join(
            f"{a['name']} {_prob(row['always_logprobs'][i])}" for i, a in known
        )
        token = int(row["token"])
        lines.append(
            f"{at:>6} {token:>7}  {_text(record, token):<16} "
            f"{_prob(row['logprob']):>8} {int(row['rank']):>6}  {others} | {always}"
        )
    lines += ["", f"{shown} of {len(rows)} rows"]
    return "\n".join(lines)
