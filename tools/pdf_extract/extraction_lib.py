"""The extraction verdict's measures and thresholds: stdlib only.

The OCR tool (extract_batch.py) measures its markdown with these, reverify.py re-applies the
gate with them and fig_review reads figure numerics with NUM_RE; each imports this module
from this directory (the tools run in their own venvs and cannot import the agent package).
The agent loads this file by path (agent.paths.pdf_extract_lib) and reads its names:
extraction_actions (the thresholds, the script profile, the degenerate-run collapse),
curation_actions (NUM_RE, norm) and translation_actions (NUM_RE). expected_page_extent has
an agent twin that still differs: extraction_actions' raises on a non-string page where
this one reads it.
"""

from __future__ import annotations

import re

# Numeric tokens: integers/decimals incl. signs and exponents. Single
# digits are excluded — they collide with list markers and footnote
# labels the engine legitimately restructures.
NUM_RE = re.compile(r"-?\d+\.\d+(?:[eE][+-]?\d+)?|-?\d{2,}")

# The gate. The rates are a FLOOR AGAINST CATASTROPHE, not a quality bar: at
# 0.75/0.70 every paper judged fit to train is admitted and the four worst
# documents of the 2026-08-14 audit are still caught
# (dev/EXTRACTION_GATE_CALIBRATION_2026-08-14.md).
MIN_NUMERIC_RATE = 0.75
MIN_SPAN_RATE = 0.70
# DEGENERATE DECODE: the longest back-to-back repeat across all 19 papers judged
# fit to train was 19 words; the two degenerate documents scored 675 and 1598.
MAX_REPEAT_WORDS = 200
# TRUNCATED ACQUISITION: a PDF holding at most this fraction of the article's
# published page extent is a fragment, not the paper.
TRUNCATED_FRACTION = 0.5
#: The longest phrase treated as a loop unit.
REPEAT_MAX_PERIOD = 24


def norm(s: str) -> str:
    """Lower-cased text with markdown punctuation as spaces, whitespace squeezed:
    the form every verification check compares."""
    s = re.sub(r"[#*_`|\[\]()>~\-]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def expected_page_extent(rec: dict) -> int:
    """Pages the publisher says the article runs to, or 0 if unknowable.

    Only a clean numeric pair is an extent. Article numbers ("e01505",
    "153904"), roman front matter and supplement pages all appear in
    OpenAlex biblio and none of them is a page count.
    """
    first = str(rec.get("first_page") or "").strip()
    last = str(rec.get("last_page") or "").strip()
    if not (first.isdigit() and last.isdigit()):
        return 0
    extent = int(last) - int(first) + 1
    return extent if 1 <= extent <= 200 else 0


# Script census over the produced markdown. The span metric is an
# English-prose instrument, so the VERDICT layer needs to know when a low span
# score means "non-Latin paper" rather than "unfaithful extraction" —
# numerics are the language-invariant anchor either way.
SCRIPT_RANGES = (
    ("latin", ((0x0041, 0x024F),)),
    ("cyrillic", ((0x0400, 0x04FF),)),
    ("greek", ((0x0370, 0x03FF),)),
    # Han + kana + CJK punctuation/fullwidth.
    ("cjk", ((0x3000, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xFF00, 0xFFEF))),
    ("hangul", ((0xAC00, 0xD7AF), (0x1100, 0x11FF))),
    (
        "arabic",
        ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    ),
    ("hebrew", ((0x0590, 0x05FF),)),
    ("thai", ((0x0E00, 0x0E7F),)),
    ("devanagari", ((0x0900, 0x097F),)),
)


def script_profile(text: str) -> dict:
    """Letter-class fractions of ``text`` (digits/punct/space excluded).

    Returns {"latin": f, "cyrillic": f, ..., "nonlatin": f} rounded to 3
    places; all zeros for text with no classified letters.
    """
    counts = {name: 0 for name, _ in SCRIPT_RANGES}
    total = 0
    for ch in text:
        cp = ord(ch)
        for name, ranges in SCRIPT_RANGES:
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[name] += 1
                total += 1
                break
    if not total:
        return {**{k: 0.0 for k in counts}, "nonlatin": 0.0}
    out = {k: round(v / total, 3) for k, v in counts.items()}
    out["nonlatin"] = round(1.0 - counts["latin"] / total, 3)
    return out


def collapse_degenerate_runs(
    text: str,
    limit: int = MAX_REPEAT_WORDS,
    max_period: int = REPEAT_MAX_PERIOD,
    unit_filter=None,
) -> tuple[str, int]:
    """Collapse back-to-back periodic word repeats longer than ``limit`` into one
    unit plus an explicit marker. Returns (text, words_collapsed).

    A decode loop is a localized artifact: the degen census (2026-08-16) showed
    faithful documents condemned wholesale for one looping region, so a run the
    verdict would condemn becomes one unit + a marker saying the model read
    nothing there. ``unit_filter(unit_text) -> bool`` keeps only the runs it
    accepts (a caller collapsing shorter runs must exclude markup).
    """
    toks = list(re.finditer(r"\S+", text))
    if len(toks) < limit:
        return text, 0
    words = [t.group() for t in toks]
    spans = []
    for period in range(1, max_period + 1):
        run = 0
        for i in range(period, len(words) + 1):
            if i < len(words) and words[i] == words[i - period]:
                run += 1
            else:
                if run + period > limit:
                    # Keep the first unit; junk = the repeats after it.
                    start = i - run
                    if unit_filter is None or unit_filter(
                        " ".join(words[start : start + period])
                    ):
                        spans.append((start, i, period))
                run = 0
    if not spans:
        return text, 0
    # Merge overlaps (different periods can flag the same region); splice the
    # ORIGINAL string by character positions, from the end.
    spans.sort()
    merged = [list(spans[0])]
    for a, b, pp in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b, pp])
    collapsed = 0
    out = text
    for a, b, pp in reversed(merged):
        unit = " ".join(words[a : a + pp])
        marker = (
            f"*[degenerate OCR run collapsed: {b - a} repeated words of "
            f"{unit[:40]!r} — content at this location was not read]*"
        )
        out = out[: toks[a].start()] + marker + out[toks[b - 1].end() :]
        collapsed += b - a
    return out, collapsed


def max_repeat_words(md: str, max_period: int = REPEAT_MAX_PERIOD) -> int:
    """Words spanned by the longest back-to-back repeated block.

    The gate's rate metrics are RECALL — "does this number appear anywhere on
    the page" — so they are blind to the VLM's worst failure mode: a decode
    that falls into a loop and emits the same clause hundreds of times. Every
    number is still present, so the rates stay clean while the document is
    ruined. Measured on the audit sample: the longest repeat across all 19
    papers judged fit to train was 19 words; the two degenerate documents
    scored 675 and 1598.

    For a period p, a run of L consecutive positions with w[i] == w[i+p] means
    a p-word block repeats; the repeated region spans L + p words. L >= p is
    required so one coincidental match cannot register as a loop.
    """
    words = re.findall(r"\S+", md)
    best = 0
    for p in range(1, max_period + 1):
        if len(words) <= p:
            break
        run = 0
        for i in range(len(words) - p):
            if words[i] == words[i + p]:
                run += 1
                if run >= p:
                    best = max(best, run + p)
            else:
                run = 0
    return best
