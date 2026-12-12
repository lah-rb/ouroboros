"""Section-bounded windows for staged data packing, and the merge of their packs.

WHY. Pack success collapses with document length -- measured 2026-09-02 over
1,941 accepted papers: 96% packed at 10-25k tokens, 87% at 25-50k, 58% at
50-100k, 36% over 100k, and the failures over 50k are dominated by the
grounding gate rejecting numbers the paper never states. Every model shows
it; the parked pool merely put qwen3-next exclusively in the failing regime.
A pack turn over a window the model can actually attend to is the lever.

THE CUTTING RULE (operator, 2026-09-02): a window ends on a SECTION boundary,
never at a length. Then a fact split across two windows requires the author
to have split it across two sections -- a failure of the paper's organisation,
not of our cutter. Sections are markdown headings; figure readings are inlined
as blockquotes below the paragraph that cites them, so they ride inside the
section that references them.

SIZING. Windows are filled with whole sections up to a target, sized from the
same measurement: the 10-25k band is where packing works.

A SECTION OVER THE HARD CAP IS DIVIDED AT ITS OWN BLOCK BOUNDARIES (operator,
2026-10-09, amending "never cut"): between tables first -- a table is never
divided -- and at paragraph breaks only where a stretch of prose alone is over
the cap. An undivided giant section made one window of up to 121k tokens: a
thesis's "FULL LA-ICP-MS DATA OF BERYL" appendix (one heading, eight tables,
397k chars) was refused by the 131k seat with the prompt, and the refusal
parked the whole accepted paper "review by hand" for three days. Every part
after the first carries the section's heading in its preface ("... (continued)").
A single block still over the cap -- one huge table, one endless paragraph --
remains an oversize window of its own, flagged. A reference list is never
divided: it is recorded and skipped whole (is_bibliography).

MERGE. Packs are flat-ish JSON objects with list-valued keys carrying the
corpus's most valuable content (peak tables). Lists concatenate with exact-
duplicate removal; dicts merge recursively; scalars keep the FIRST value and
record every disagreement, so a conflict is visible rather than silently
resolved. Grounding of the merged pack against the whole document holds by
construction when each window's pack was grounded against its own window --
a strictly stricter check than the whole-document one, and the one that
closes the fabrication mode directly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agent.actions.curate_doc import estimate_doc_tokens
from agent.actions.curation_actions import _type_name
from agent.bibliography import BIBLIOGRAPHY_HEADING
from agent.knobs import KNOBS

# The pack window knobs' defaults (agent/knobs.py), sized from the corpus
# measurement: 10-25k tokens is the 96% band.
DEFAULT_TARGET_TOKENS = KNOBS["OUROBOROS_PACK_WINDOW_TOKENS"].default
DEFAULT_MAX_TOKENS = KNOBS["OUROBOROS_PACK_WINDOW_CAP"].default

_HEADING = re.compile(r"^#{1,6} +\S", re.M)


@dataclass
class Window:
    index: int
    text: str
    tokens: int
    section_count: int
    first_heading: str
    oversize: bool = False  # over the hard cap: one block that cannot be divided
    part: int = 0  # 1.. when the window is a part of one divided section, else 0


@dataclass
class MergeReport:
    conflicts: list[dict] = field(default_factory=list)
    list_keys: list[str] = field(default_factory=list)
    scalar_keys: list[str] = field(default_factory=list)


def split_sections(doc: str) -> list[str]:
    """The document as a list of sections, each starting at a markdown heading.

    Text before the first heading (title block, catalogue lines) is its own
    leading section. Sections are returned verbatim and in order, so
    ``"".join(split_sections(d)) == d``.
    """
    if not doc:
        return []
    starts = [m.start() for m in _HEADING.finditer(doc)]
    if not starts:
        return [doc]
    bounds = ([0] if starts[0] > 0 else []) + starts + [len(doc)]
    out = [doc[a:b] for a, b in zip(bounds, bounds[1:])]
    return [s for s in out if s]


def _heading_of(section: str) -> str:
    m = _HEADING.search(section)
    if not m:
        return section.strip().splitlines()[0][:80] if section.strip() else ""
    line = section[m.start() :].splitlines()[0]
    return line.lstrip("#").strip()[:80]


#: The reference-list heading: agent/bibliography.py (one definition).
_BIBLIOGRAPHY_HEADING = BIBLIOGRAPHY_HEADING
_PIPE_TABLE_RULE = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", re.M)


def is_bibliography(text: str) -> bool:
    """True when a window is NOTHING BUT a reference list (2026-10-03).

    Every section must open with a reference-list heading, and the window
    must hold no table -- three References-headed windows did, and a table
    there may be appendix data under a heading the OCR missed. Measured over
    the multi-window packs: 93 such windows; 25 failed their gates and alone
    made 24 of 60 partial packs partial (the repack lane then retried them
    on gemma), and 60 "passed" by packing years, volumes and pages, which
    ground because the list prints them -- one leaked into a booked pack as
    a Raman peak intensity, and the repack lane once booked a pack on a
    reference-list window alone (doi_10.7498_aps.73.20240186). A reference
    list holds nothing to pack. Keyed to HEADINGS, not citation density: a
    citation-density rule also flagged 97 body windows that carried data."""
    if "<table" in text or _PIPE_TABLE_RULE.search(text):
        return False
    secs = [s for s in split_sections(text) if s.strip()]
    if not secs:
        return False
    for sec in secs:
        head = sec.lstrip().splitlines()[0]
        if not _BIBLIOGRAPHY_HEADING.match(head):
            return False
    return True


def bibliography_windows(doc: str, windows: list[Window]) -> set[int]:
    """Indices of the windows that hold nothing but reference list.

    is_bibliography's heading test, OR (2026-10-20) a window lying wholly
    inside one of the document's reference-list spans: a long list runs on
    into a window with no heading of its own, and references 239-388 of a
    Karlsruhe thesis went to a model as a window to pack. The windows tile
    ``doc`` in order (window_sections), so each one's offset is the running
    length of those before it; a window holding a table is never a list."""
    from agent.bibliography import bibliography_spans

    spans = bibliography_spans(doc)
    out: set[int] = set()
    pos = 0
    for w in windows:
        start, end = pos, pos + len(w.text)
        pos = end
        if is_bibliography(w.text):
            out.add(w.index)
            continue
        body = w.text.strip()
        if not body or "<table" in w.text or _PIPE_TABLE_RULE.search(w.text):
            continue
        start += len(w.text) - len(w.text.lstrip())
        end -= len(w.text) - len(w.text.rstrip())
        if any(a <= start and end <= b for a, b in spans):
            out.add(w.index)
    return out


def window_sections(
    doc: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[Window]:
    """Group whole sections into windows of about ``target_tokens``.

    A section is appended to the open window while the window stays within
    ``target_tokens``, or -- when the window is empty -- unconditionally. A
    section that alone exceeds ``max_tokens`` is divided at its block
    boundaries into parts of about ``target_tokens`` (_divide_section), each a
    window of its own; a block that cannot be divided and is over the cap is
    an oversize window. The windows tile the document exactly, in order.
    """
    if target_tokens <= 0 or max_tokens < target_tokens:
        raise ValueError("need 0 < target_tokens <= max_tokens")
    sections = split_sections(doc)
    windows: list[Window] = []
    cur: list[str] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens
        if not cur:
            return
        text = "".join(cur)
        windows.append(
            Window(
                index=len(windows),
                text=text,
                tokens=cur_tokens,
                section_count=len(cur),
                first_heading=_heading_of(cur[0]),
                oversize=cur_tokens > max_tokens,
            )
        )
        cur, cur_tokens = [], 0

    for sec in sections:
        t = estimate_doc_tokens(sec)
        if t > max_tokens:
            flush()
            if is_bibliography(sec):
                cur, cur_tokens = [sec], t
                flush()
                continue
            heading = _heading_of(sec)
            parts = _divide_section(sec, target_tokens)
            for i, (text, tokens) in enumerate(parts):
                windows.append(
                    Window(
                        index=len(windows),
                        text=text,
                        tokens=tokens,
                        section_count=1,
                        first_heading=heading if i == 0 else f"{heading} (continued)",
                        oversize=tokens > max_tokens,
                        part=i + 1 if len(parts) > 1 else 0,
                    )
                )
            continue
        if cur and cur_tokens + t > target_tokens:
            flush()
        cur.append(sec)
        cur_tokens += t
    flush()
    return windows


_TABLE_BLOCK = re.compile(r"<table\b.*?</table>", re.S | re.I)


def _blocks(section: str) -> list[str]:
    """A section as consecutive blocks that tile it exactly: every <table> is
    one block (never divided), and the text between tables is divided after
    each blank line (a paragraph boundary)."""
    out: list[str] = []
    pos = 0
    for m in _TABLE_BLOCK.finditer(section):
        out.extend(_paragraphs(section[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.extend(_paragraphs(section[pos:]))
    return [b for b in out if b]


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"(?<=\n\n)", text)
    return [p for p in parts if p]


def _divide_section(section: str, target_tokens: int) -> list[tuple[str, int]]:
    """(text, tokens) parts of one over-cap section, in order, tiling it: blocks
    fill a part up to `target_tokens`; a block alone over the target is a part
    of its own. A heading never ends a part: it stays with the block after it.
    Token counts are re-estimated on each part's own text."""
    parts: list[str] = []
    cur = ""
    cur_tokens = 0
    cur_body = False  # the open part holds more than heading lines
    for b in _blocks(section):
        t = estimate_doc_tokens(b)
        if cur and cur_body and cur_tokens + t > target_tokens:
            parts.append(cur)
            cur, cur_tokens, cur_body = "", 0, False
        cur += b
        cur_tokens += t
        lines = b.strip().splitlines()
        cur_body = cur_body or not (len(lines) == 1 and _HEADING.match(lines[0]))
    if cur:
        parts.append(cur)
    return [(p, estimate_doc_tokens(p)) for p in parts]


def _dedupe(items: list) -> list:
    seen: set[str] = set()
    out = []
    for it in items:
        key = json.dumps(it, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def merge_packs(
    packs: list[dict], report: MergeReport | None = None, _path: str = ""
) -> dict:
    """Merge per-window packs into one. Lists concatenate (exact duplicates
    dropped), dicts merge recursively, scalars keep the first value and log
    every disagreement to ``report.conflicts``."""
    report = report if report is not None else MergeReport()
    out: dict = {}
    for pack in packs:
        if not isinstance(pack, dict):
            continue
        for k, v in pack.items():
            p = f"{_path}.{k}" if _path else k
            if k not in out:
                out[k] = list(v) if isinstance(v, list) else v
                (
                    report.list_keys if isinstance(v, list) else report.scalar_keys
                ).append(p)
                continue
            cur = out[k]
            if isinstance(cur, list) and isinstance(v, list):
                out[k] = _dedupe(cur + v)
            elif isinstance(cur, list) and v is not None:
                out[k] = _dedupe(cur + [v])
            elif isinstance(v, list) and cur is not None:
                out[k] = _dedupe([cur] + v)
            elif isinstance(cur, dict) and isinstance(v, dict):
                out[k] = merge_packs([cur, v], report, p)
            elif cur is None:
                out[k] = v
            elif v is None or cur == v:
                continue
            else:
                report.conflicts.append({"path": p, "kept": cur, "dropped": v})
    return out


# ── Shape repair ─────────────────────────────────────────────────────────
#
# Measured on the 2026-09-02 staged-pack run: of the windows the gates
# rejected, four failed ONLY on registry shape -- a peak list returned as bare
# numbers where the registry holds list[object] -- and together carried 1,236
# grounded values at grounding >= 0.996. The eight fabrication failures sat at
# 0.35-0.91. The two populations do not overlap, so re-shaping a grounded list
# is safe: the numbers were in the paper; only the wrapper was missing.


def _field_affinity(field: str, key: str) -> int:
    """How strongly a field name belongs to a registry key. Higher is better."""
    f = re.sub(r"[^a-z0-9]+", " ", field.lower()).split()
    k = re.sub(r"[^a-z0-9]+", " ", key.lower()).split()
    shared = len(set(f) & set(k))
    # "peak"/"value"/"wavelength" name the POSITION a bare list carries;
    # a condition field ("sintering_temperature_c") names something else
    # entirely and must never win by being listed first.
    return shared * 10 + (3 if f and f[0] in ("peak", "value", "wavelength") else 0)


def _exemplar_field(entry: dict, key: str = "") -> str | None:
    """The exemplar field a bare list's values belong in.

    CHOSEN BY NAME AFFINITY WITH THE KEY, not by position. Measured
    2026-09-03: the exemplar for `xrd_peaks_2theta_deg` is
    `{"sintering_temperature_c": 850, "phase": ..., "peak_2theta_deg": 34.32}`,
    and taking the first numeric field wrapped 2-theta values as SINTERING
    TEMPERATURES -- a silent corruption, and worse than not repairing at all.
    """
    ex = entry.get("exemplar")
    if isinstance(ex, str):
        try:
            ex = json.loads(ex)
        except Exception:
            # exemplars are TRUNCATED strings; recover the first object
            m = re.search(r"\{[^{}]*\}", ex)
            if not m:
                return None
            try:
                ex = json.loads(m.group(0))
            except Exception:
                return None
    if isinstance(ex, list):
        ex = next((e for e in ex if isinstance(e, dict)), None)
    if not isinstance(ex, dict):
        return None
    numeric = [
        k
        for k, v in ex.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if not numeric:
        return next(iter(ex), None)
    best = max(numeric, key=lambda f: _field_affinity(f, key))
    if key and _field_affinity(best, key) == 0 and len(numeric) > 1:
        # Several numeric fields and none of them belongs to this key: any
        # choice would be a guess, and a guess here mislabels real data.
        return None
    return best


def repair_shapes(data: dict, registry: dict) -> tuple[dict, list[dict]]:
    """Coerce grounded values into the registry's declared shape where that is
    a pure re-wrapping; never invent a value, and never drop one that exists.

    Handled: registry ``list[object]`` met by a list containing non-object
    items (wrap each scalar as ``{<exemplar field>: value}``), or by a bare
    scalar/object (wrap into a one-element list). Anything else is left for
    the registry check to judge. Returns (repaired data, repairs made)."""
    out = dict(data)
    repairs: list[dict] = []
    for key, value in data.items():
        # A null is "not reported", not a value in the wrong shape, so removing
        # the key removes nothing -- there was never a value under it. Left in
        # place it is FATAL: _type_name(None) is "NoneType", which equals no
        # declared type and which _types_compatible cannot rescue, so the key
        # lands in type_mismatches and takes the whole window down with it.
        # Measured 2026-09-05: doi_10.2351_1.4792615 lost BOTH its windows to
        # four unreported laser/XRD parameters the model honestly emitted as
        # null.
        if value is None:
            out.pop(key, None)
            repairs.append({"key": key, "from": "null", "to": "dropped", "n": 0})
            continue
        entry = registry.get(key)
        want = str(entry.get("type") or "") if entry else ""
        # A SHALLOW list wants the bare value wrapped, not boxed in an object:
        # registry list[string] met by "Renishaw inVia" becomes ["Renishaw
        # inVia"]. Only list[object] needs the exemplar-field boxing below.
        if want in ("list[string]", "list[number]", "list") and not isinstance(
            value, list
        ):
            elem = want[5:-1] if want.startswith("list[") else ""
            if elem and _type_name(value) != elem:
                continue  # a number under list[string] is drift, not a shape
            out[key] = [value]
            repairs.append({"key": key, "from": "scalar", "to": want, "n": 1})
            continue
        if want != "list[object]":
            continue
        field = _exemplar_field(entry, key)
        if isinstance(value, list):
            if all(isinstance(v, dict) for v in value):
                continue
            if not field:
                continue
            fixed = [v if isinstance(v, dict) else {field: v} for v in value]
            out[key] = fixed
            repairs.append(
                {"key": key, "from": "list", "to": "list[object]", "n": len(value)}
            )
        elif isinstance(value, dict):
            out[key] = [value]
            repairs.append({"key": key, "from": "object", "to": "list[object]", "n": 1})
        elif field:
            out[key] = [{field: value}]
            repairs.append({"key": key, "from": "scalar", "to": "list[object]", "n": 1})
    return out, repairs
