"""Exa web search, shared by every action that searches the web: the
research flow's exa_search, deep_search, deep_research, and the escalation
seed that says whether web_search is offered.

Each caller keeps its own connect and error policy (zero results, a session
correction, a degraded wave); the call, the hit normalisation and the
mission's web_research switch are here.
"""

from __future__ import annotations

import json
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
    """Normalize an Exa MCP tool response into a flat list of hit dicts.

    Exa's MCP server returns results in a text-formatted envelope: a
    dict ``{"content": "<formatted string>"}`` where the string contains
    one hit per block separated by ``\\n\\n---\\n\\n``, each block formatted as::

        Title: <title>
        URL: <url>
        Published: <date or N/A>
        Author: <author or N/A>
        Highlights:
        <content body, multi-line>

    We also accept several defensive alternative shapes so a minor SDK
    shift or response-format change doesn't silently drop all results:

    - ``{"content": "<formatted string>"}`` — Exa's current format
    - ``{"results": [...]}`` — direct list of hit dicts
    - ``{"content": [{"type": "text", "text": "..."}]}`` — MCP envelope
      with content blocks (may contain JSON-serialized payload)
    - ``list[dict]`` — already unwrapped

    Each returned hit has ``url``, ``title``, and ``content`` keys
    (empty strings when absent).
    """

    def _normalize_hits(raw: object) -> list[dict]:
        if isinstance(raw, dict):
            raw_list = raw.get("results") or raw.get("hits") or []
        elif isinstance(raw, list):
            raw_list = raw
        else:
            return []
        out: list[dict] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            # Exa uses "text" for the content body when extraction is
            # bundled; older responses used "content". Accept both.
            content = item.get("text") or item.get("content") or ""
            out.append(
                {
                    "url": str(item.get("url", "")),
                    "title": str(item.get("title", "")),
                    "content": str(content),
                }
            )
        return out

    def _parse_exa_text_format(text: str) -> list[dict]:
        """Parse Exa's formatted text envelope into hit dicts.

        Splits on ``\\n---\\n`` (with optional blank-line padding) to
        get per-hit blocks. Within each block, the fields Title/URL/
        Published/Author appear on their own lines; ``Highlights:`` is
        followed by a multi-line content body that runs to end-of-block.
        """
        if not text or not isinstance(text, str):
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

    # Case 1: Exa's text-envelope format — dict with "content" string
    if isinstance(mcp_result, dict):
        content_field = mcp_result.get("content")
        if isinstance(content_field, str) and content_field:
            hits = _parse_exa_text_format(content_field)
            if hits:
                return hits

    # Case 2: already-unwrapped dict/list with structured hit list
    if isinstance(mcp_result, (dict, list)):
        hits = _normalize_hits(mcp_result)
        if hits:
            return hits

    # Case 3: MCP envelope with content blocks (list of {type, text})
    content_blocks = None
    if isinstance(mcp_result, dict):
        content_blocks = mcp_result.get("content")
    elif hasattr(mcp_result, "content"):
        content_blocks = getattr(mcp_result, "content")

    if isinstance(content_blocks, list):
        for block in content_blocks:
            text = None
            if isinstance(block, dict):
                text = block.get("text")
            elif hasattr(block, "text"):
                text = getattr(block, "text")
            if not text:
                continue
            # Try JSON first (structured payload in the text block)
            try:
                parsed = json.loads(text)
            except (ValueError, TypeError):
                # Not JSON — try Exa's text format
                hits = _parse_exa_text_format(text)
                if hits:
                    return hits
                continue
            hits = _normalize_hits(parsed)
            if hits:
                return hits

    return []
