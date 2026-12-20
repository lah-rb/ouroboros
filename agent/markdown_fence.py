"""Reading fenced code blocks out of model output: the one fence parser.

Blocks are found by a CommonMark parse (markdown-it-py), which handles:
- Language tags (```python, ```yaml, ``` python title=a.py, etc.)
- Nested fences (a longer fence holding shorter ones)
- Tilde fences (~~~)
- Missing closing fences (the block runs to the end of the text)
- Mixed fence formats in the same response

Where a caller needs something other than CommonMark's blocks, the
difference is a named function here: ``unwrap_fence`` (a reply wrapped whole
in one fence, inner fences kept), ``text_outside_fences``,
``ends_inside_fence``, the FILE-marker recoveries of ``parse_file_blocks``,
and ``block_for_path`` (the one file a turn writes, its path the flow's).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

_MD_PARSER = MarkdownIt()


@dataclass
class FencedBlock:
    """A single fenced code block extracted from markdown. ``closed``: the
    block ended on a closing fence line; False when it ran to the end of the
    text (a reply cut off, or an opener longer than every later fence line)."""

    language: str
    content: str
    closed: bool = True

    @property
    def tag(self) -> str:
        """The first word of the info string, lowercased ("python" for
        ``` Python title=a.py)."""
        return self.language.split()[0].lower() if self.language.split() else ""


def _fence_tokens(text: str) -> list:
    """Every fence token of the CommonMark parse, in order."""
    return [t for t in _MD_PARSER.parse(text or "") if t.type == "fence"]


def _is_closed(token) -> bool:
    """Did the fence end on a closing fence line? (An unclosed fence runs to
    the end of the text or of its container: its line span holds the opener
    and the content only.)"""
    content = token.content
    lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
    return token.map[1] - token.map[0] == lines + 2


def extract_fenced_blocks(text: str, *, keep_empty: bool = False) -> list[FencedBlock]:
    """Every fenced code block of a markdown text, in order.

    An empty block (```python then ```) is left out unless ``keep_empty``.
    """
    return [
        FencedBlock(
            language=t.info.strip() if t.info else "",
            content=t.content,
            closed=_is_closed(t),
        )
        for t in _fence_tokens(text)
        if keep_empty or t.content
    ]


def mentions_fence(text: str) -> bool:
    """Does the text carry a fence marker anywhere? Wider than a CommonMark
    parse on purpose: ``parse_file_blocks`` also reads fences a strict parser
    rejects (one opened at the end of a prose line), so its callers ask this
    to tell a fenced reply from plain prose."""
    return "```" in (text or "") or "~~~" in (text or "")


def text_outside_fences(text: str) -> str:
    """The text with every fenced block (opener, body and closer lines)
    removed: the prose a reply carries between its blocks."""
    lines = (text or "").split("\n")
    inside: set[int] = set()
    for t in _fence_tokens(text):
        inside.update(range(t.map[0], t.map[1]))
    return "\n".join(ln for i, ln in enumerate(lines) if i not in inside)


def ends_inside_fence(text: str) -> bool:
    """Does the text end inside a fence that never closed (a reply cut off
    mid-block)?"""
    tokens = _fence_tokens(text)
    if not tokens or _is_closed(tokens[-1]):
        return False
    rest = (text or "").split("\n")[tokens[-1].map[1] :]
    return not "".join(rest).strip()


def _opener(line: str):
    """The fence token a line opens, or None when the line opens no fence."""
    tokens = _fence_tokens(line)
    return tokens[0] if tokens else None


def unwrap_fence(text: str, source: str = "") -> str:
    """A reply wrapped whole in one fence, without the wrapper.

    The wrapper is the first non-blank line when it opens a fence, and the
    last non-blank line when it closes that fence. Everything between is kept
    verbatim, fences included: a wrapped markdown file's own code blocks
    survive, which a CommonMark parse (it closes the wrapper at the first
    inner bare fence) would cut. Text that does not open with a fence comes
    back unchanged; a wrapper that never closed loses its opener only.

    ``source``: the text the reply was made from (a translation's original).
    An opener is dropped only when the source does not open with a fence, and
    a closer only when the source does not end with a bare fence line, so a
    fence the source itself has is kept.
    """
    lines = (text or "").split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is None or _opener(lines[first]) is None:
        return text
    src_lines = [ln for ln in (source or "").split("\n") if ln.strip()]
    if src_lines and _opener(src_lines[0]) is not None:
        return text
    body = lines[first + 1 :]
    last = next((i for i in range(len(body) - 1, -1, -1) if body[i].strip()), None)
    if last is not None:
        pair = _fence_tokens(lines[first] + "\n" + body[last])
        src_closes = bool(src_lines) and _is_bare_fence_line(src_lines[-1])
        if pair and _is_closed(pair[0]) and not src_closes:
            body = body[:last]
    return "\n".join(body)


def _is_bare_fence_line(line: str) -> bool:
    """Is the line a fence line with no info string (a closer's shape)?"""
    token = _opener(line)
    return token is not None and not token.info.strip()


def strip_fences(text: str) -> str:
    """Strip markdown fences from text that contains a single code block.

    If the text contains exactly one fenced block, returns its content.
    If multiple blocks, returns the largest one.
    If no blocks found, returns the text as-is (stripped).
    """
    blocks = extract_fenced_blocks(text)
    if not blocks:
        return text.strip()
    return _largest(blocks).content


def _largest(blocks: list[FencedBlock]) -> FencedBlock:
    """The block with the longest content (the first of equals)."""
    return max(blocks, key=lambda b: len(b.content))


def _is_meaningful_content(content: str) -> bool:
    """Check if content is meaningful code/data, not just fence markers or placeholders.

    Rejects content that is only backticks, whitespace, or generic placeholder
    text that LLMs sometimes echo from prompt instructions.
    """
    stripped = content.strip()
    if not stripped:
        return False
    # Reject content that is only fence markers (e.g., "```\n```")
    if not stripped.replace("`", "").replace("~", "").strip():
        return False
    # Reject common placeholder echoes from prompt templates
    placeholder_patterns = [
        "# complete modified file content",
        "# new implementation",
        "# your code here",
    ]
    lower = stripped.lower()
    for pattern in placeholder_patterns:
        if lower == pattern:
            return False
    return True


def _looks_like_empty_fence(raw_content: str) -> bool:
    """Detect raw content that is just markdown fence markers with no body.

    Matches patterns like:
        ```python\\n```
        ```\\n```
        ``` python \\n ```
        ~~~yaml\\n~~~

    These occur when the LLM wraps an intentionally empty file
    (e.g., ``__init__.py``) in markdown fences.  The fence extractor
    correctly returns no content, but the caller needs to distinguish
    "empty fence" (write empty file) from "no fence at all" (use raw text).
    """
    stripped = raw_content.strip()
    # Remove all whitespace, backticks, tildes, and common language tags
    residue = stripped
    for char in "`~ \t\n\r":
        residue = residue.replace(char, "")
    # After stripping fence characters and whitespace, only a language
    # tag (e.g., "python", "yaml") should remain — or nothing at all.
    lang_tags = {
        "python",
        "yaml",
        "yml",
        "json",
        "toml",
        "javascript",
        "js",
        "typescript",
        "ts",
        "rust",
        "go",
        "java",
        "c",
        "cpp",
        "sh",
        "bash",
        "markdown",
        "md",
        "txt",
        "ini",
        "cfg",
        "xml",
        "html",
        "css",
        "sql",
        "ruby",
        "rb",
        "perl",
        "lua",
        "r",
        "swift",
        "kotlin",
        "scala",
        "php",
    }
    return residue.lower() in lang_tags or residue == ""


# Pattern matching the FILE marker as the first line inside a fenced
# block. Tolerates multiple comment prefixes so the same protocol works
# across languages: `#` (Python, TOML, YAML, Makefile, Markdown), `//`
# (JS/TS/C family), `--` (SQL, Lua), or no prefix at all.
_FILE_MARKER_RE = re.compile(r"^\s*(?:#|//|--)?\s*===\s*FILE:\s*(.+?)\s*===\s*$")


def _without_fence_tail(path: str, lines: list[str]) -> list[str]:
    """A file's ``lines`` without the run of fence lines at their end, for a
    file cut out of a wrapper fence that never closed.

    A wrapper opened with four backticks and "closed" with three does not
    close (a closer is at least as long as its opener): it runs on over every
    later file's own fence, and the cut at the FILE markers left each file
    with the closer of its own fence and the opener of the next. Shipped by
    muse-glimmer-30b-cuda's scaffolding reply on 2026-12-15 and 2026-12-19: a
    README ending "```" + "```gitignore", a ``.python-version`` reading
    "3.11" + "```" (tests/test_markdown_fence_unclosed_wrapper.py).

    Those lines are the reply's punctuation. A markdown file that ends on a
    block of its own has that block's closer in the same run, so one closer
    goes back when the file would otherwise end inside a block it opened. Any
    other file has no fence line of its own at its end.
    """
    kept = list(lines)
    while kept and not kept[-1].strip():
        kept.pop()
    body = len(kept)
    while kept and (not kept[-1].strip() or _opener(kept[-1]) is not None):
        kept.pop()
    if len(kept) == body:
        return lines
    opened = sum(1 for ln in kept if _opener(ln) is not None)
    if path.endswith(".md") and opened % 2 == 1:
        kept.append("```")
    return kept


def _segment_lines(
    lines: list[str], start: int, *, wrapper_closed: bool = True
) -> list[tuple[str, str]]:
    """Split fence-body ``lines`` into (path, content) at every FILE marker.

    ``start`` is the index of a line ALREADY known to be a FILE marker, which
    is what licenses the split: a fence whose first substantive line is a
    marker is unambiguously in multi-file protocol, so further markers in it
    are separators rather than content.

    Callers must not use this on a body that does not begin with a marker.
    Generated files legitimately contain marker-looking text — ``renderers.py``
    emits exactly this syntax — and splitting those would corrupt them. The
    first-line gate keeps that case on the untouched single-file path.

    ``wrapper_closed`` is False for the body of a fence that never closed
    (FencedBlock.closed): each file then loses the fence lines at its end
    (_without_fence_tail). A wrapper that closed is cut exactly at its
    markers, as before.
    """
    out: list[tuple[str, str]] = []
    path = _FILE_MARKER_RE.match(lines[start]).group(1).strip()  # type: ignore[union-attr]
    buf: list[str] = []

    def _emit() -> None:
        body = buf if wrapper_closed else _without_fence_tail(path, buf)
        out.append((path, _join_body(list(body))))

    for line in lines[start + 1 :]:
        nxt = _FILE_MARKER_RE.match(line)
        if nxt:
            _emit()
            path, buf = nxt.group(1).strip(), []
            continue
        buf.append(line)
    _emit()
    return out


def _join_body(lines: list[str]) -> str:
    """Trim leading blanks, rstrip, and terminate with exactly one newline."""
    while lines and not lines[0].strip():
        lines.pop(0)
    content = "\n".join(lines).rstrip() + "\n"
    return "" if content == "\n" else content


# ── Markdown truncation re-stitch (OPEN_TASKS §20) ───────────────────
#
# CommonMark cannot nest same-length fences: a ```-wrapped markdown FILE whose
# body contains its own ``` blocks is terminated at the body's FIRST interior
# close, and everything after — in every observed case the "how to run"
# section — is silently discarded. 11 of 12 campaign READMEs shipped truncated
# this way, and blind judges docked the models for it. That is CommonMark's
# rule, so the guard runs post-hoc on the raw reply text rather than inside
# the parser.

_FENCE_LINE_RE = re.compile(r"^\s{0,3}`{3,}")
_BARE_CLOSE_RE = re.compile(r"^\s{0,3}```\s*$")

# A fence opener that does NOT start its line: `Let's produce final.```python`.
# CommonMark says that is inline code, not a fence, and _FENCE_LINE_RE agrees
# — so the file inside it is invisible to the block scan. Requiring non-space
# BEFORE the ticks is what distinguishes this from a well-formed opener (a
# real fence line has at most three spaces there, never text).
_INLINE_FENCE_OPEN_RE = re.compile(r"^.*\S[ \t]*`{3,}[ \t]*[A-Za-z0-9_+.-]*[ \t]*$")


def _fence_parity_odd(content: str) -> bool:
    return sum(1 for ln in content.split("\n") if _FENCE_LINE_RE.match(ln)) % 2 == 1


def _restitch_truncated_md(
    text: str, path: str, content: str
) -> tuple[str, int] | None:
    """Repair a fence-truncated markdown file from the raw reply.

    Trigger: the extracted content of a ``.md`` target has ODD fence parity —
    the signature of an interior close having been read as the outer close.
    Repair: re-read the raw reply from this file's FILE marker up to the next
    FILE marker (stopping before that marker's own fence opener) or end of
    reply, then peel the true outer close — the LAST bare ``` in the span —
    keeping it only if parity demands it (the model never closed the outer
    fence).

    Returns ``(repaired_content, resume_line_idx)`` where ``resume_line_idx``
    is the line in ``text`` from which parsing should RESUME — the truncation
    does not only amputate the markdown file, it re-pairs every fence after it
    (a bare close swallows the next block's opener), so blocks following the
    md file are mis-parsed too and must be re-read from the boundary. Returns
    None to leave the original alone: non-.md targets, even parity, an
    unlocatable marker, a repair that does not extend the original, or one
    that cannot reach even parity all decline.
    """
    if not path.endswith(".md") or not _fence_parity_odd(content):
        return None

    lines = text.split("\n")
    marker_idx = None
    for i, ln in enumerate(lines):
        m = _FILE_MARKER_RE.match(ln)
        if m and m.group(1).strip() == path:
            marker_idx = i
            break
    if marker_idx is None:
        return None

    # Boundary: the next FILE marker's fence opener (or the marker itself when
    # no opener precedes it), else end of reply.
    end = len(lines)
    for j in range(marker_idx + 1, len(lines)):
        if _FILE_MARKER_RE.match(lines[j]):
            end = j - 1 if j > 0 and _FENCE_LINE_RE.match(lines[j - 1]) else j
            break
    span = lines[marker_idx + 1 : end]
    while span and not span[-1].strip():
        span.pop()
    if not span:
        return None

    # Peel the outer close: prefer dropping the LAST bare ``` line; keep it
    # only if parity needs it (unterminated outer fence at end of reply).
    last_close = None
    for k in range(len(span) - 1, -1, -1):
        if _BARE_CLOSE_RE.match(span[k]):
            last_close = k
            break
    for candidate_lines in (
        [] if last_close is None else span[:last_close],
        span,
    ):
        if not candidate_lines:
            continue
        repaired = _join_body(list(candidate_lines))
        if _fence_parity_odd(repaired):
            continue
        # The repair must EXTEND the truncated content, never replace it —
        # guards against anchoring on a lookalike marker elsewhere in the reply.
        if repaired.startswith(content.rstrip("\n")) and len(repaired) > len(content):
            return repaired, end
    return None


def parse_file_blocks(text: str, fallback_path: str = "") -> list[tuple[str, str]]:
    """Parse text containing fenced code blocks with `# === FILE: path ===`
    markers as the first comment line inside each fence.

    This is the main entry point for multi-file LLM output parsing.
    Scans every fenced block for a FILE marker on its first line; when
    present, strips that line from the block body and uses the captured
    path. Blocks without a marker fall back to `fallback_path` (useful
    for single-file sites where the path comes from the flow input).

    Deduplicates by path: first MEANINGFUL block wins. This prevents
    LLM-generated duplicate FILE markers (e.g., an echo of prompt
    instructions) from overwriting valid content — but an EMPTY block
    never shadows a later meaningful one for the same path. That shadow
    cost the 2026-08-14/15 muse session walks 7 of their 9 "missing"
    files: muse echoed the instruction's exemplar (a fence whose whole
    body is the marker line) or doubled the marker line, the empty
    declaration claimed the path, and the real content was skipped as a
    duplicate — at DEBUG level, invisible twice. `_upgrade_block` below
    is the repair: empty-then-meaningful upgrades in place; the
    intentionally-empty-file affordance (__init__.py) survives because a
    path nothing upgrades stays an empty file.

    The marker pattern tolerates comment styles `#`, `//`, `--`, or
    none at all — the FILE marker works regardless of which language
    tag the fence uses.

    Returns list of (path, content) tuples.
    """
    blocks: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    # Paths claimed by an explicit `# === FILE: x ===` marker, as opposed to
    # paths assumed from ``fallback_path``. A declaration is stronger evidence
    # than an assumption, and the inline-fence recovery below uses this to
    # decide whether it may replace an incumbent block.
    marker_sourced: set[str] = set()

    def _upgrade_block(path: str, content: str) -> bool:
        """Replace a retained EMPTY block with meaningful content for
        the same path. Returns True if an upgrade happened; the caller
        skips (logging the duplicate) when it did not."""
        if not content or not _is_meaningful_content(content):
            return False
        for i, (p, c) in enumerate(blocks):
            if p == path:
                if c:
                    return False  # first meaningful block genuinely wins
                blocks[i] = (path, content)
                logger.warning(
                    "Empty FILE block for %r upgraded by a later meaningful "
                    "block (%d chars) — an exemplar echo or doubled marker "
                    "claimed the path first",
                    path,
                    len(content),
                )
                return True
        return False

    # Line indices to RESUME parsing from after a §20 markdown re-stitch — the
    # truncation re-pairs every fence after the md file, so blocks following
    # it were mis-parsed on this pass and are recovered by a re-parse below.
    restitch_resumes: list[int] = []

    for fenced in extract_fenced_blocks(text):
        body = fenced.content
        if not body:
            # Empty fence — could be an intentionally empty file if the
            # caller supplied a fallback_path (single-file site).
            # Without a path, we skip.
            if fallback_path and fallback_path not in seen_paths:
                blocks.append((fallback_path, ""))
                seen_paths.add(fallback_path)
            continue

        # Peek at the first non-blank line for a FILE marker.
        lines = body.split("\n")
        first_nonblank_idx = None
        for idx, line in enumerate(lines):
            if line.strip():
                first_nonblank_idx = idx
                break

        if first_nonblank_idx is None:
            # All blank — treat as empty fence.
            if fallback_path and fallback_path not in seen_paths:
                blocks.append((fallback_path, ""))
                seen_paths.add(fallback_path)
            continue

        marker = _FILE_MARKER_RE.match(lines[first_nonblank_idx])
        if marker:
            # The marker line is stripped so the written file contains only
            # the actual source. A fence in this protocol may carry MORE than
            # one file: "one fence per file" and "one fence, files separated
            # by markers" are both reasonable readings of the instruction, and
            # models pick either. Laguna-S-2.1 emitted all 7 files in a single
            # fence, which used to parse as 0 usable files (2026-07-26).
            # Splitting here is unambiguous because the marker syntax is
            # explicit — see _segment_lines for why the first-line gate above
            # is what makes it safe.
            candidates = _segment_lines(
                lines, first_nonblank_idx, wrapper_closed=fenced.closed
            )
            for cand_path, cand_content in candidates:
                if not cand_path or cand_path in seen_paths:
                    if cand_path in seen_paths and not _upgrade_block(
                        cand_path, cand_content
                    ):
                        logger.debug(
                            "Skipping duplicate FILE block for %r (first kept)",
                            cand_path,
                        )
                    continue
                # Empty content under a DECLARED path is an intentionally empty
                # file (__init__.py is the common case) — the marker is the
                # declaration, so emit it. Reject only non-empty content that
                # is placeholder echo ("# complete modified file content").
                if not cand_content or _is_meaningful_content(cand_content):
                    restitched = _restitch_truncated_md(text, cand_path, cand_content)
                    if restitched is not None:
                        repaired, resume_at = restitched
                        logger.info(
                            "Re-stitched fence-truncated markdown for %r "
                            "(%d -> %d chars) — see OPEN_TASKS §20",
                            cand_path,
                            len(cand_content),
                            len(repaired),
                        )
                        cand_content = repaired
                        restitch_resumes.append(resume_at)
                    blocks.append((cand_path, cand_content))
                    seen_paths.add(cand_path)
                    marker_sourced.add(cand_path)
            if len(candidates) > 1:
                logger.info(
                    "Fence carried %d FILE markers; split into %d files",
                    len(candidates),
                    len(candidates),
                )
            continue
        else:
            # No marker — use fallback_path if provided.
            if not fallback_path:
                logger.debug(
                    "Fenced block with no FILE marker and no fallback_path; "
                    "skipping. Fence language tag: %r",
                    fenced.language,
                )
                continue
            file_path = fallback_path
            content = body.strip()
            if content and not content.endswith("\n"):
                content += "\n"

        if not file_path:
            continue
        if file_path in seen_paths:
            if not _upgrade_block(file_path, content):
                logger.debug(
                    "Skipping duplicate FILE block for %r (first block kept)",
                    file_path,
                )
            continue

        if content or _is_meaningful_content(body):
            blocks.append((file_path, content))
            seen_paths.add(file_path)

    # §20 resume: re-parse the reply from each re-stitched md file's true end.
    # The fence re-pairing after a truncated md mis-parses every subsequent
    # block on the pass above (a bare close swallows the next block's opener),
    # so files after the md would otherwise be dropped as unmarked content.
    # Dedup-by-path makes this safe: only paths not already seen are added.
    if restitch_resumes:
        all_lines = text.split("\n")
        for resume_at in restitch_resumes:
            tail = "\n".join(all_lines[resume_at:])
            if not tail.strip():
                continue
            for sub_path, sub_content in parse_file_blocks(tail):
                if sub_path not in seen_paths:
                    logger.info(
                        "Recovered %r from the post-restitch tail "
                        "(mis-paired by the §20 truncation)",
                        sub_path,
                    )
                    blocks.append((sub_path, sub_content))
                    seen_paths.add(sub_path)
                else:
                    _upgrade_block(sub_path, sub_content)

    # INLINE-OPENED FENCE RECOVERY (2026-09-20). A fence is only a fence when
    # its opener starts the line. A model that ends a sentence and opens the
    # fence on the same line — `Let's produce final.```python` — is writing
    # inline code as far as CommonMark is concerned, so the file inside it is
    # invisible to the scan above and the path falls to whatever unmarked
    # draft came earlier.
    #
    # WHAT IT COST: qwen3.8-flash-next wrote a complete, valid 9,007-char
    # parser.py behind exactly that malformation. The scan returned ONE block
    # — a 355-char fragment from a mid-deliberation draft fence, prose bleeding
    # through a line of it — and that is what was written to disk. Neither
    # structural gate caught it (the syntax tier is skipped before the env
    # phase, and the AST typecheck returns [] on SyntaxError), so a file that
    # could not parse was reported "clean" and the goal was scored complete.
    #
    # SAFETY. Three conditions, all required, keep this from firing on prose:
    # the line must carry text AND a trailing fence opener; the next
    # substantive line must be a fully-anchored FILE marker; and the recovered
    # body must be meaningful. A marker-sourced path is never overwritten —
    # only an unseen path, or one assumed from fallback_path, can be claimed.
    # This is recovery, not a relaxation: the protocol is still "open the
    # fence on its own line".
    _all_lines = text.split("\n")
    _recovered: dict[str, str] = {}
    for _i, _line in enumerate(_all_lines):
        if not _INLINE_FENCE_OPEN_RE.match(_line):
            continue
        _j = next(
            (k for k in range(_i + 1, len(_all_lines)) if _all_lines[k].strip()),
            None,
        )
        if _j is None or not _FILE_MARKER_RE.match(_all_lines[_j]):
            continue
        _end = next(
            (
                k
                for k in range(_j + 1, len(_all_lines))
                if _BARE_CLOSE_RE.match(_all_lines[k])
            ),
            len(_all_lines),
        )
        for _path, _body in _segment_lines(_all_lines[_j:_end], 0):
            # LONGEST WINS, not first. A 170k-char deliberation can open a
            # draft of the same file mid-thought and refine it later; the
            # observed case put the real file last. Length is the only
            # ordering this module can judge without knowing the language.
            if (
                _path
                and _is_meaningful_content(_body)
                and len(_body) > len(_recovered.get(_path, ""))
            ):
                _recovered[_path] = _body

    for _path, _body in _recovered.items():
        if _path in marker_sourced:
            continue  # a properly fenced declaration already won
        if _path in seen_paths:
            for _bi, (_bp, _bc) in enumerate(blocks):
                if _bp == _path:
                    logger.warning(
                        "Inline-opened fence: %r recovered (%d chars) and "
                        "REPLACES a %d-char block that only had the path by "
                        "fallback — the model opened its fence mid-line, so "
                        "the real file parsed as inline code",
                        _path,
                        len(_body),
                        len(_bc),
                    )
                    blocks[_bi] = (_path, _body)
                    break
        else:
            logger.warning(
                "Inline-opened fence: recovered %r (%d chars) from a fence "
                "opened mid-line",
                _path,
                len(_body),
            )
            blocks.append((_path, _body))
            seen_paths.add(_path)
        marker_sourced.add(_path)

    # UNFENCED MULTI-FILE RECOVERY (2026-08-03). A model can honour the FILE
    # marker protocol and omit the fences: DeepSeek-V4's first batch emitted
    # all six declared files, each under a correct `# === FILE: path ===`
    # marker, every one of them compiling — and zero backticks. The slicer
    # found no fenced blocks, wrote nothing, and 10,220 tokens of correct
    # code were rebuilt serially. Worse, `deliberation_chars` measures text
    # OUTSIDE fences, so with no fences it reported the six source files as
    # 42,795 chars of "open deliberation" — a metric reading its own blind
    # spot back as a behavioural finding.
    #
    # The wrapper exists because most models cannot reliably delimit a file
    # without it, so it stays the instruction. This is recovery, not a
    # relaxation.
    #
    # SAFETY — the same gate the fenced path uses. Only fires when the text
    # carries NO fence at all AND its first substantive line IS a marker,
    # which puts it unambiguously in multi-file protocol. _FILE_MARKER_RE is
    # fully anchored, so a generated line like `MARKER = "# === FILE: ..."`
    # cannot split a file (renderers.py emits exactly that syntax); only a
    # line that is nothing but a marker separates.
    if not blocks and "```" not in text:
        _lines = text.split("\n")
        _first = next((i for i, ln in enumerate(_lines) if ln.strip()), None)
        if _first is not None and _FILE_MARKER_RE.match(_lines[_first]):
            recovered = [
                (path, body)
                for path, body in _segment_lines(_lines, _first)
                if _is_meaningful_content(body)
            ]
            if recovered:
                logger.warning(
                    "Unfenced FILE markers: recovered %d file(s) from a "
                    "response that used the marker protocol without fences "
                    "(%s)",
                    len(recovered),
                    ", ".join(p for p, _ in recovered),
                )
                for path, body in recovered:
                    if path not in seen_paths:
                        blocks.append((path, body))
                        seen_paths.add(path)

    # Final fallback: no fences extracted. Two sub-cases:
    #   - An intentionally empty fence (```lang\n```) — the LLM meant an
    #     empty file. Detected via _looks_like_empty_fence.
    #   - Bare text with no fences — legacy behavior, wrap in the file.
    # Both require a fallback_path to know where to write.
    if not blocks and fallback_path:
        if _looks_like_empty_fence(text):
            blocks = [(fallback_path, "")]
        else:
            content = strip_fences(text)
            if _is_meaningful_content(content):
                if not content.endswith("\n"):
                    content += "\n"
                blocks = [(fallback_path, content)]

    return blocks


def block_for_path(text: str, path: str) -> tuple[str | None, list[str]]:
    """The content a reply gives for ``path``, the one file its turn writes,
    and the other paths it gives blocks for.

    For a turn whose file is named by the flow (a walk's current file, a
    menu pick's path), not by the model: a fence without a FILE marker is
    that file's, and a block marked for another file is not. A reply with no
    fence at all is prose (a refusal, an apology), never the file:
    ``parse_file_blocks``' last fallback would take bare text for it. Paths
    compare without leading ``./`` and ``/``. The content is None when the
    reply has no block for ``path``; "" is a block that is empty.
    """
    blocks = parse_file_blocks(text, fallback_path=path if mentions_fence(text) else "")
    want = path.lstrip("./")
    body: str | None = None
    others: list[str] = []
    for block_path, content in blocks:
        norm = str(block_path or "").lstrip("./")
        if norm == want and not body:
            body = content
        else:
            others.append(norm)
    return body, others


# ── Text content extraction ──────────────────────────────────────


def extract_first_text_content(text: str, max_length: int | None = None) -> str:
    """Extract the first substantive text content from markdown.

    Uses markdown-it-py to parse the token stream and find the first
    inline content that isn't a bare heading label or empty paragraph.
    This handles whatever format the model chose — bold headers, list
    items, plain paragraphs — without opinionated heuristics.

    Args:
        text: Raw markdown text (e.g. from an LLM response).
        max_length: Truncate result to this many characters; None (the
            default) keeps the whole first block.

    Returns:
        The first substantive text found, or the first non-empty line of
        the input if parsing yields nothing.
    """
    if not text or not text.strip():
        return ""
    result = _extract_text_with_markdown_it(text)
    if result:
        return result[:max_length]
    first = next(line.strip() for line in text.splitlines() if line.strip())
    return first[:max_length]


def _extract_text_with_markdown_it(text: str) -> str:
    """Walk markdown-it tokens for first substantive inline content.

    Skips heading tokens and empty paragraphs. Extracts text from
    paragraph, list item, and blockquote inline children.
    """
    tokens = _MD_PARSER.parse(text)

    for token in tokens:
        # inline tokens carry the actual text content of block elements.
        # Their parent (previous token) tells us the block type.
        if token.type != "inline" or not token.content:
            continue

        content = token.content.strip()
        if not content:
            continue

        # Strip bold/italic markers for a clean summary string
        clean = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", content)
        clean = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\1", clean)
        clean = clean.strip()

        # Skip lines that are ONLY a heading-style label with no info
        # e.g. "Error location" alone isn't useful, but
        # "Error location: parser.py line 42" is.
        # Heuristic: if it's short and has no punctuation / path chars,
        # it's likely a bare label.
        if len(clean) < 40 and not any(c in clean for c in ":./-_()"):
            continue

        return clean

    return ""


#: Chat-template end tokens a reply can carry, whole or cut short.
_END_TOKENS = (
    "<|im_end|>",
    "<|im_end|",
    "<|im_end",
    "<|endoftext|>",
    "<|endoftext|",
    "<|endoftext",
    "<|end|>",
    "<|end|",
    "<|end",
    "<|eot_id|>",
    "<|eot_id|",
)


def extract_code(text: str) -> str:
    """Extract code from an LLM response, handling multiple wrapper formats.

    Tries multiple extraction strategies in priority order:
    1. The content of the single fenced block (CommonMark: ``extract_fenced_blocks``)
    2. The largest fenced block if there are several
    3. Remove obvious non-code lines (explanations, commentary)
    4. Fall back to raw response

    Returns the best-effort extracted code.

    Whitespace handling is deliberate: we strip wrapper/outer whitespace
    (e.g., blank lines before the fence) but NEVER leading whitespace
    within a code block. The first line of an extracted block may be
    indented — most commonly a decorator or method inside a class body —
    and that indentation carries meaning for downstream splice logic.
    Only trailing whitespace is safe to remove.
    """
    text = str(text).strip()
    for token in _END_TOKENS:
        text = text.replace(token, "").strip()

    # Strategies 1-2: the one fenced block, or the largest of several. An
    # empty fence counts: a reply that is one empty fence is an empty body.
    # Leading blank lines and trailing whitespace go; the first code line's
    # indentation stays.
    blocks = extract_fenced_blocks(text, keep_empty=True)
    if blocks:
        return re.sub(r"\A(?:[ \t]*\n)+", "", _largest(blocks).content).rstrip()

    # Strategy 3: Remove obvious non-code lines
    lines = text.splitlines()
    code_lines = []
    skip_prefixes = (
        "here is",
        "here's",
        "i've ",
        "i have ",
        "the following",
        "this code",
        "this implementation",
        "below is",
        "note:",
        "explanation:",
        "i changed",
        "i fixed",
        "i modified",
        "i added",
        "i updated",
        "i structured",
    )
    for line in lines:
        stripped_lower = line.strip().lower()
        if stripped_lower and any(stripped_lower.startswith(p) for p in skip_prefixes):
            continue
        code_lines.append(line)

    # If we stripped lines, return the cleaned version
    if len(code_lines) < len(lines):
        return "\n".join(code_lines).rstrip()

    # Strategy 4: Return as-is
    return text
