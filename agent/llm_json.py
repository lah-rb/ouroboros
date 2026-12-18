"""Centralized LLM JSON parsing — single entry point for all structured
extraction from model responses.

Pipeline:
  0. Strict decoding first: a reply that IS valid JSON (the whole text, or
     its first object inside a fence or after prose) is read as written.
     json_repair is not a no-op on valid JSON it does not take whole: given
     a fenced answer it applied its heuristics to a correct 20k-character
     architecture and split one long string at its commas (Inkling 2
     Small's tier arm, 2026-12-17: seven modules stored as two).
  1. json_repair.loads() on what does not decode — robust against stop
     tokens, harmony format markers, and minor syntax errors.
  2. Source-span recovery whenever anything surrounds the repaired object
     (prose before it, a fence or a second object after it) — works around
     an upstream quirk: json_repair then strips trailing whitespace from
     string values (``"text": "\\n"`` comes back ``""``).
  3. Optional pydantic model validation for typed results.

Usage:
    from agent.llm_json import parse_llm_json

    # Untyped — returns dict, list, or None
    data = parse_llm_json(raw_llm_text)

    # Typed — returns a pydantic model instance or None
    from pydantic import BaseModel
    class EvalResult(BaseModel):
        goal_met: bool
        summary: str = ""

    result = parse_llm_json(raw_llm_text, model=EvalResult)
    if result:
        print(result.goal_met)  # True/False, validated

`decode_braced` is the strict counterpart for judgement replies that must be
rejected rather than repaired: the text from the first `{` to the last `}`,
decoded as-is or after a named repair, else None.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar, Type, overload

import json_repair
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _balanced_spans(text: str):
    """Yield the source span of every top-level balanced ``{...}`` in
    ``text``, in order.

    Tracks brace depth while ignoring braces inside string literals
    (handles ``\\"`` escaping); a span ends at the ``}`` that returns
    depth to zero.
    """
    depth = 0
    in_str = False
    esc = False
    start = -1
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if in_str and ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start : i + 1]


def _isolate_first_json(text: str) -> str | None:
    """Return the source span of the first balanced ``{...}`` in ``text``,
    or None if there is none (see _balanced_spans)."""
    return next(_balanced_spans(text), None)


def _is_json_array(text: str) -> bool:
    """Return True if the first JSON structure char in ``text`` is ``[``.

    Used to distinguish a legitimate JSON array (which contains
    multiple ``{...}`` objects as elements) from a multi-JSON
    sequence (e.g., the model emitted two top-level objects). For
    arrays we want to preserve the whole structure; for sequences
    we want only the first object.

    Skips leading whitespace and any harmony-format wrapper text.
    """
    for ch in text.lstrip():
        if ch in "{[":
            return ch == "["
    return False


def _recover_from_source(raw: str, data: dict | list) -> dict | list:
    """The object json_repair found, re-parsed from its own source span.

    json_repair strips trailing whitespace from string values whenever the
    object does not stand alone in ``raw``: a second JSON object or a closing
    fence after it, or prose BEFORE it. The eaten character is, for an
    interactive command, its trailing ``\\n`` — an unterminated line leaves
    the program's ``input()`` blocked (the "phantom" PTY hang), and a bare
    Enter (``"text": "\\n"``) becomes an empty input that ends the play-test
    session as a failure (GLM placement cycle 6, the "press Enter" goal).

    The span re-parsed is the first balanced ``{...}`` whose keys are those
    of the object json_repair returned (its first dict, for a multi-JSON
    list: the model's first decision is the intended one), so braces in
    prose before the object are skipped. Returns ``data`` unchanged when the
    object stands alone or no span matches.
    """
    found = data
    if isinstance(data, list):
        found = next((d for d in data if isinstance(d, dict)), None)
    if not isinstance(found, dict):
        return data
    for span in _balanced_spans(raw):
        if span == raw:
            return data  # nothing around it: json_repair read the source whole
        recovered = _try_parse(span)
        if isinstance(recovered, dict) and recovered.keys() == found.keys():
            return recovered
    return data


_ONE_FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\n(.*)\n[ \t]*```", re.S)


def _strict_decode(raw: str) -> dict | list | None:
    """``raw`` decoded as the JSON it already is, or None when it is not.

    Tried in order, each with ``json.loads`` and no leniency:
      * the whole text;
      * the whole text inside its one code fence (the usual reply);
      * the FIRST balanced ``{...}`` span, when it decodes to an object that
        holds something: the object after a sentence of prose or ahead of a
        second object (the model's first object is the intended one).
    Only the first span is tried: when it needs repair it is still the one
    the model meant, and a valid object after it must not displace it. An
    empty first span (a ``{}`` in the prose) and an array met in the prose
    decide nothing here: those replies go on to the repair path below.
    """
    candidates: list[tuple[str, bool]] = [(raw, True)]
    fenced = _ONE_FENCE.fullmatch(raw)
    if fenced:
        candidates.append((fenced.group(1), True))
    if not _is_json_array(raw):
        first = _isolate_first_json(raw)
        if first is not None:
            candidates.append((first, False))
    for candidate, whole in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, (dict, list)) and (
            whole or (isinstance(data, dict) and data)
        ):
            return data
    return None


# ── Main entry point ──────────────────────────────────────────────────


@overload
def parse_llm_json(raw: str) -> dict | list | None: ...


@overload
def parse_llm_json(raw: str, model: Type[T]) -> T | None: ...


def parse_llm_json(
    raw: str,
    model: Type[T] | None = None,
) -> T | dict | list | None:
    """Parse JSON from LLM output, optionally into a pydantic model.

    A reply that is strictly valid JSON is decoded as written
    (``_strict_decode``); only a reply that is not goes to ``json_repair``,
    which handles the range of LLM quirks:
    - Markdown code fences (```json ... ```)
    - Thinking preamble before JSON
    - Trailing explanation after JSON
    - Minor syntax errors (trailing commas, unquoted keys)
    - Chat template stop tokens and harmony format markers

    A previous ``_clean_llm_text`` preprocessing pass was removed —
    json_repair handles fences, stop tokens, and ``<|...|>`` harmony
    markers internally, and the regex stripping was actively harmful
    in one case: it conflated the analysis text between two
    ``<|channel|>final`` blocks with the JSON content. The first-JSON
    isolation below now handles multi-JSON scenarios directly.

    Source-span recovery (_recover_from_source): whenever the object does
    not stand alone (prose before it, a fence or a second object after
    it), json_repair strips trailing whitespace from its string values,
    and for several objects it returns a list. The object is re-parsed
    from its own balanced ``{...}`` span — the first one, the model's
    first decision being the intended one.

    Args:
        raw: Raw LLM output text.
        model: Optional pydantic BaseModel subclass. If provided, the
               parsed dict is validated into this model. Returns None
               on validation failure.

    Returns:
        - If model is None: parsed dict, list, or None on failure.
        - If model is given: validated model instance or None on failure.
    """
    if not raw or not isinstance(raw, str):
        return None

    raw = raw.strip()
    if not raw:
        return None

    # ── Phase 0: valid JSON is read as written, never repaired ──
    data = _strict_decode(raw)

    if data is None:
        # ── Phase 1: Try json_repair on the raw text ──
        data = _try_parse(raw)

        # ── Phase 2: Source-span recovery ──
        # A JSON array (raw starts with ``[``) legitimately contains multiple
        # objects and is preserved as-is.
        if data is not None and not _is_json_array(raw):
            data = _recover_from_source(raw, data)

    # Final unwrap for the rare case where json_repair returns a
    # list of dicts but we couldn't isolate (e.g., model emitted
    # JSON inside a string field that broke our brace counter).
    if isinstance(data, list) and any(isinstance(item, dict) for item in data):
        for item in data:
            if isinstance(item, dict):
                data = item
                break

    if data is None:
        logger.debug("parse_llm_json: could not extract JSON from: %s", raw[:200])
        return None

    # ── Phase 3: Optional pydantic validation ──
    if model is not None:
        if isinstance(data, dict):
            try:
                return model(**data)
            except Exception as e:
                logger.debug(
                    "parse_llm_json: pydantic validation failed for %s: %s",
                    model.__name__,
                    e,
                )
                return None
        else:
            # Model expects a dict but we got a list or primitive
            logger.debug(
                "parse_llm_json: expected dict for %s, got %s",
                model.__name__,
                type(data).__name__,
            )
            return None

    return data


def _try_parse(text: str) -> dict | list | None:
    """Attempt to parse text as JSON using json_repair."""
    try:
        result = json_repair.loads(text)
        if isinstance(result, (dict, list)):
            return result
        return None
    except (ValueError, TypeError):
        return None


_BRACED = re.compile(r"\{.*\}", re.S)


def decode_braced(
    text: str,
    *,
    strict: bool = True,
    repairs: tuple[tuple[str, str], ...] = (),
) -> Any | None:
    """The JSON object from the first ``{`` to the last ``}`` in ``text``.

    Decodes that span as-is, then after each ``(pattern, replacement)``
    repair in turn (``re.sub`` on the span), and returns the first that
    decodes; None when there is no span or none decodes. ``strict=False``
    admits control characters (a raw newline or tab) inside strings. No
    json_repair leniency: a reply that does not decode is rejected.
    """
    m = _BRACED.search(text or "")
    if not m:
        return None
    span = m.group()
    decoder = json.JSONDecoder(strict=strict)
    for candidate in (span, *(re.sub(p, r, span) for p, r in repairs)):
        try:
            return decoder.decode(candidate)
        except json.JSONDecodeError:
            continue
    return None
