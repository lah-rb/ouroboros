"""Exa web search, shared by every action that searches the web: the
research flow's exa_search, deep_search, deep_research, and the escalation
seed that says whether web_search is offered.

Each caller keeps its own connect and error policy (zero results, a session
correction, a degraded wave); the call, the hit normalisation and the
mission's web_research switch are here.
"""

from __future__ import annotations

import re


async def web_research_enabled(effects) -> bool:
    """The mission's ``config.web_research`` (off for hermetic missions such
    as SWE). With no mission to read, search is assumed enabled: the missing
    ``~/.exa_key`` is the hard backstop at connect time."""
    try:
        mission = await effects.load_mission()
    except Exception:  # noqa: BLE001 - no mission: assume enabled
        return True
    return bool(getattr(getattr(mission, "config", None), "web_research", True))


async def exa_search(effects, conn_id: str, query: str, num_results: int) -> list[dict]:
    """Run one query on a connected Exa MCP server: its hits that carry
    content, as ``{url, title, content}``. Raises what the MCP call raises."""
    mcp_result = await effects.mcp_call_tool(
        conn_id, "web_search_exa", {"query": query, "numResults": num_results}
    )
    return [
        {
            "url": h.get("url", ""),
            "title": h.get("title", ""),
            "content": h.get("content", ""),
        }
        for h in extract_exa_hits(mcp_result)
        if h.get("content", "").strip()
    ]


def bounded(s: str, n: int) -> str:
    """The text stripped, cut to n characters with a visible marker."""
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + " …[truncated]"


def extract_exa_hits(mcp_result: object) -> list[dict]:
    """The hits of an Exa MCP tool response, as ``{url, title, content}``.

    Exa answers in a text envelope: the MCP client returns its text block as
    ``{"content": "<formatted string>"}``, one hit per block separated by
    ``\\n\\n---\\n\\n``, each block formatted as::

        Title: <title>
        URL: <url>
        Published: <date or N/A>
        Author: <author or N/A>
        Highlights:
        <content body, multi-line>

    Any other shape holds no hits. (The readers of a structured
    ``{"results": [...]}``, MCP content blocks and a bare list went on
    2026-12-14: every recorded call in the history stores, 33 of them, was
    this envelope, and the MCP client returns no other shape for Exa's text.)
    """
    content = mcp_result.get("content") if isinstance(mcp_result, dict) else None
    return _parse_exa_text_format(content) if isinstance(content, str) else []


def _parse_exa_text_format(text: str) -> list[dict]:
    """Parse Exa's formatted text envelope into hit dicts.

    Splits on ``\\n---\\n`` (with optional blank-line padding) to get
    per-hit blocks. Within each block, the fields Title/URL/Published/Author
    appear on their own lines; ``Highlights:`` is followed by a multi-line
    content body that runs to end-of-block.
    """
    if not text:
        return []

    # Split on --- separators. Use a regex so we tolerate any
    # surrounding whitespace around the separator.
    blocks = re.split(r"\n\s*---\s*\n", text)
    hits: list[dict] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        title = ""
        url = ""
        content_lines: list[str] = []
        in_highlights = False
        for line in block.split("\n"):
            if in_highlights:
                content_lines.append(line)
                continue
            stripped = line.strip()
            if stripped.startswith("Title:"):
                title = stripped[len("Title:") :].strip()
            elif stripped.startswith("URL:"):
                url = stripped[len("URL:") :].strip()
            elif stripped.startswith("Highlights:"):
                # Everything after this line is content body.
                in_highlights = True
            # Published:/Author: are metadata we don't use downstream.
        content = "\n".join(content_lines).strip()
        if title or url or content:
            hits.append({"title": title, "url": url, "content": content})
    return hits
