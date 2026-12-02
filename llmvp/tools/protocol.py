"""
Tool-Calling Protocol

Model-agnostic text-based protocol for tool use during inference.
The LLM emits a simple XML marker when it needs a tool result;
the server detects it, executes the tool, and re-injects the answer.

Markers::

    <tool_call>{"name": "keal_damage_bonus", "params": {"attacker": "Cenozoic", "defender": "Decrepit"}}</tool_call>

This module provides:
  - Marker constants
  - Parser for extracting tool calls from model output
  - Formatter for tool results (injected back into the conversation)
  - Instruction generator for system-prompt inclusion
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from tools.registry import get_registry

log = logging.getLogger("llm-mvp")

# ------------------------------------------------------------------
# Marker constants
# ------------------------------------------------------------------
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"

# A call runs to its closer, or — when the model ended its turn on the call
# without writing one — to the end of the text. Flint does both (2026-11-22):
# its turn ends on the tool reply's opener, a stop token, and the closing tag
# before it is sometimes left off.
#
# It also ends where ANOTHER call opens. Qwen 3.8 27B, thinking off, wrote
# several calls in one turn with no closer between them, and the opener twice
# over (2026-11-25, Kippa's expanded run: 5 generations, in 3 answers of 131):
#
#     <tool_call>
#     {"name": "card_lookup", "params": {"query": "liliel"}}
#     <tool_call>
#     {"name": "keal_means_check", "params": {...}}
#
#     <tool_call>
#     <tool_call>
#     {"name": "card_lookup", "params": {"query": "Tejas"}}
#
# Read to the end of the text, the first call's body held the next call too
# ("Extra data") or began with a tag ("Expecting value"); the call was dropped
# as unreadable and the player got no answer. One call is run per round, so
# the first call WITH A BODY is the call, and what follows it is not read.
_TOOL_CALL_RE = re.compile(
    re.escape(TOOL_CALL_START)
    + r"(.*?)(?:"
    + re.escape(TOOL_CALL_END)
    + r"|(?="
    + re.escape(TOOL_CALL_START)
    + r")|\Z)",
    re.DOTALL,
)


# ------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------
@dataclass
class ToolCallRequest:
    """Parsed tool call from model output."""

    name: str
    params: Dict[str, Any]
    raw_match: str  # The full <tool_call>...</tool_call> text


# ------------------------------------------------------------------
# Parsing
# ------------------------------------------------------------------
def parse_tool_call(text: str) -> Optional[ToolCallRequest]:
    """
    Extract the first ``<tool_call>...</tool_call>`` from *text*.

    *text* is a FINISHED generation: a call whose closer never came is read
    to the end of the text (the turn ended on it). A caller still receiving
    the stream must wait for the closer or for the stream's end.

    An opener with nothing after it but another opener is not a call: the
    first call with a body is read, and ``raw_match`` starts at the first
    opener, so that a stray one is never counted among the words before it.

    Returns ``None`` if no tool call is found or if parsing fails.
    """
    first = match = None
    for found in _TOOL_CALL_RE.finditer(text):
        first = first or found
        if found.group(1).strip():
            match = found
            break
    if match is None:
        if first is not None:
            log.warning("⚠️ Tool call with an empty body")
        return None
    raw_match = text[first.start() : match.end()]

    raw_json = _unfenced(match.group(1))
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        # Not our JSON: the model may have written the call in the form IT
        # was trained on (see _parse_arg_key_form).
        native = _parse_arg_key_form(raw_json)
        if native is not None:
            name, params = native
            return ToolCallRequest(
                name=name, params=_fit_params(name, params), raw_match=raw_match
            )
        # Or it wrote the call, left the closer off, and WENT ON WRITING: the
        # result it expected, made up, and an answer built on it (Qwen 3.8
        # 27B, 2026-11-25: the call, then "Based on the search results, here
        # are the dragon cards ..."). The call is the object the body opens
        # with; what follows it was never the tool's and is not kept.
        opened = _leading_object(match.group(1))
        if opened is None:
            log.warning(
                "⚠️ Tool call JSON parse error: %s; body %r", exc, raw_json[:200]
            )
            return None
        payload, length = opened
        raw_match = text[first.start() : match.start(1) + length]

    if not isinstance(payload, dict):
        log.warning("⚠️ Tool call is not a JSON object")
        return None
    name = payload.get("name")
    # "params" is this protocol's word. "arguments" is what the chatml/hermes
    # models were trained to write inside the same <tool_call> tags, and
    # "args" is Inkling's; a model that falls back on its habit is still
    # making a valid call.
    params = {}
    for key in ("params", "arguments", "args"):
        if isinstance(payload.get(key), dict):
            params = payload[key]
            break

    if not isinstance(name, str) or not name:
        log.warning("⚠️ Tool call missing 'name' field")
        return None
    if not params:
        params = _bare_value_params(payload) or params
    params = _with_stray_parameters(name, payload, params)

    return ToolCallRequest(
        name=_named_tool(name, params), params=params, raw_match=raw_match
    )


#: What a model writes for the name when it copies the format and not the
#: tool: the instructions' own placeholder, or the tag's name (Inkling,
#: 2026-11-25: {"name": "tool_call", "params": {"cards": ["Arctechnic
#: Wonderer"]}}).
_PLACEHOLDER_NAMES = {"tool_name", "tool_call", "tool", "function"}


def _named_tool(name: str, params: Dict[str, Any]) -> str:
    """*name*, or — when it is a placeholder and not a tool — the ONE
    registered tool these parameters fit: every key one of its parameters,
    every required parameter there. Anything less clear is left as written,
    for the registry to refuse."""
    registry = get_registry()
    if name not in _PLACEHOLDER_NAMES or registry.get(name) is not None or not params:
        return name
    fits = []
    for tool in registry.list_tools():
        schema = getattr(tool, "parameters", None) or {}
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        if set(params) <= set(properties) and set(required) <= set(params):
            fits.append(tool.name)
    return fits[0] if len(fits) == 1 else name


# ── A call written inside a Markdown code fence ──────────────────────
# format_tool_instructions() shows the call's format inside a ``` fence, and a
# model may copy the fence along with the format. Qwen 3.8 27B did, 2026-11-24
# (Kippa's gold Q036, 3 tries in 10):
#
#     ```
#     <tool_call>
#     {"name": "card_lookup", "params": {"query": "duty"}}
#     ```
#
# and ended its turn there, the closer left off. The call is read to the end
# of the text, so its body was the JSON plus the closing fence; json refused
# it ("Extra data"), the call was dropped as unreadable, and the reader was
# given the words before it: the opening fence, and nothing else. Both fences
# are the model's formatting, not the call's: a fence around the body (inside
# the tags, or closing after a call left open) is not part of it, and a fence
# opened just before the call is not words for the reader.
_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*```")
# A fence's opener: a language tag and its line break, or the body right after.
_BODY_FENCE_OPEN_RE = re.compile(r"\A```(?:[\w+.-]*[ \t]*(?:\n|\Z)|(?=[\[{]))")
_BODY_FENCE_CLOSE_RE = re.compile(r"\s*```[ \t]*\Z")
# At the start of its own line, so the line break before it stays with the
# words: the streaming reader gets the next round's answer right after them.
_TRAILING_FENCE_RE = re.compile(r"(?m)^[ \t]*```[\w+.-]*[ \t]*\n?\Z")


def _leading_object(body: str) -> Optional[tuple]:
    """(the JSON object *body* opens with, how far into *body* it runs), or
    None when it does not open with a whole one that names a tool. A code
    fence opened before the object is passed over."""
    lead = len(body) - len(body.lstrip())
    fence = _BODY_FENCE_OPEN_RE.match(body[lead:])
    if fence:
        lead += fence.end()
        lead += len(body[lead:]) - len(body[lead:].lstrip())
    try:
        payload, end = json.JSONDecoder().raw_decode(body, lead)
    except json.JSONDecodeError:
        mended = _OBJECT_OPENED_AS_LIST_RE.sub(r"\1{\2", body, count=1)
        mended = _closers_mended(mended, lead)
        if mended == body:
            return None
        try:
            payload, end = json.JSONDecoder().raw_decode(mended, lead)
        except json.JSONDecodeError:
            return None
        # A closer to spare, left after the call by the slip mended: the
        # call's, not words for the reader.
        end += len(re.match(r"[\]}]*", mended[end:]).group(0))
    if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
        return None
    return payload, end


# The object of parameters opened with a list's bracket and closed with a
# brace (Qwen 3.8 27B, thinking off, 2026-11-28, the whole of an answer):
#
#     {"name": "card_lookup", "params": ["cards": ["Self Care"]}}
#
# A key and its colon right after the bracket is no list: the bracket is a
# slip for a brace, and with it put right the call reads. One character for
# one, so every position in the text stays what it was.
_OBJECT_OPENED_AS_LIST_RE = re.compile(
    r"""("(?:params|arguments|args)"\s*:\s*)\[(\s*"(?:[^"\\]|\\.)*"\s*:)"""
)


# ... and closed with a list's bracket too, once with one to spare (Qwen 3.8
# 27B, low thinking, 2026-12-02, Kippa's gold C011, two answers in eight):
#
#     {"name": "card_lookup", "params": ["cards": ["To Catch a Spirit"]]}
#     {"name": "card_lookup", "params": ["cards": ["To Catch a Spirit"]]]}
#
# With the opener put right, a bracket that closes a brace is a slip for one.
def _closers_mended(body: str, start: int) -> str:
    """*body* with each ``]`` that closes a ``{`` (outside strings) made a
    ``}``, from *start* to the end of the object that opens there. One
    character for one, so every position in the text stays what it was."""
    out = list(body)
    stack: List[str] = []
    in_string = escaped = False
    for i in range(start, len(body)):
        c = body[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if not stack:
                break
            if stack.pop() == "{" and c == "]":
                out[i] = "}"
            if not stack:
                break
    return "".join(out)


# ── A call with no tags at all ───────────────────────────────────────
# Qwen 3.8 27B, 2026-11-25, twice in some 130 answers and never in 700
# before the tool instructions were rewritten that day: the whole answer was
#
#     ```json
#     {"name": "card_lookup", "params": {"cards": ["Arctechnic Wonderer"]}}
#     ```
#
# the call's body in the fence the instructions show a tool's parameters in,
# and no <tool_call>. With no tag there was no call, and the asker was shown
# the JSON. It is read as a call when it is the FIRST thing in the answer and
# names a registered tool; an answer that merely shows some JSON further down
# is left alone.
_BARE_CALL_CAP = 800  # characters held back while it may still be a call


def _bare_call(text: str):
    """(the object, where it ends in *text*) when *text* opens with a whole
    call that names a registered tool, written with no tags; else None."""
    if TOOL_CALL_START in text:
        return None
    opened = _leading_object(text)
    if opened is None:
        return None
    payload, end = opened
    tool = get_registry().get(payload["name"])
    if tool is None:
        return None
    if _bare_value_params(payload) is not None:
        return payload, end
    if not any(
        isinstance(payload.get(k), dict) for k in ("params", "arguments", "args")
    ):
        # No parameters. For a tool that REQUIRES one that is a mention, not
        # a call. For a tool that requires none it is the call with nothing
        # to pass: Qwen 3.8 27B, 2026-11-26, asked for every motive, answered
        # with {"name": "motive_check"} in its fence and nothing else, and
        # the asker was shown it. Only the name alone counts: an object with
        # other keys is some JSON that happens to have a "name".
        if set(payload) != {"name"} or tool.parameters.get("required"):
            return None
    return payload, end


def _bare_call_at(text: str, anywhere: bool):
    """(where it starts, the object, where it ends) for the first call in
    *text* written with no tags: at the very start, or — ``anywhere``, the
    JSON call format — at the start of any line."""
    if TOOL_CALL_START in text:
        return None
    starts = [0]
    if anywhere:
        starts += [m.end() for m in re.finditer(r"\n", text)]
    for q in starts:
        if q and not text[q:].lstrip(" \t").startswith(("{", "`")):
            continue
        found = _bare_call(text[q:])
        if found is not None:
            return q, found[0], q + found[1]
    return None


def bare_call_as_tagged(text: str, anywhere: bool = False) -> str:
    """*text*, with a call it wrote without tags put inside them, so that
    every reader of calls reads it. Unchanged otherwise.

    Under the markup format only a call the answer OPENS with is one (a model
    that fell into JSON; see above). Under the JSON format (``anywhere``)
    that is how calls are written, and one is read wherever it starts a
    line: words before it are the model's to say."""
    found = _bare_call_at(text, anywhere)
    if found is None:
        return text
    start, payload, end = found
    # The closing of the fence it was written in is the call's, not words.
    rest = re.sub(r"\A\s*```[ \t]*", "", text[end:], count=1)
    return text[:start] + TOOL_CALL_START + json.dumps(payload) + TOOL_CALL_END + rest


def bare_call_hold_from(text: str, anywhere: bool = False) -> int:
    """Where in *text*, the answer so far, something begins that may yet turn
    out to be a call written without tags; ``len(text)`` when nothing does.
    A streaming reader is shown the text before that point and not what
    follows it, until it is a call (and never shown) or is not (and is)."""
    if TOOL_CALL_START in text:
        return len(text)
    starts = [0]
    if anywhere:
        floor = max(0, len(text) - _BARE_CALL_CAP)
        starts += [m.end() for m in re.finditer(r"\n", text) if m.end() >= floor]
    for q in starts:
        if may_open_bare_call(text[q:]):
            return q
    return len(text)


def unreadable_bare_call_from(text: str, anywhere: bool = False) -> int:
    """Where in *text*, a FINISHED answer, something begins that set out to
    be a call written without tags and cannot be read as one; -1 when there
    is nothing of the kind.

    It opens as a call does (a fence or a brace, then ``{"name": "`` and the
    whole name of a registered tool) and is no call: its JSON does not parse,
    or gives no parameters to a tool that requires one. While the answer was
    being written it was held back as what may yet be a call
    (bare_call_hold_from); at the end it used to be handed to the reader,
    JSON and all (Qwen 3.8 27B, 2026-11-28, three answers in some hundred).
    It is an unreadable call like one written in tags: the reader gets the
    words before it and never the JSON."""
    if TOOL_CALL_START in text:
        return -1
    starts = [0]
    if anywhere:
        starts += [m.end() for m in re.finditer(r"\n", text)]
    names = {t.name for t in get_registry().list_tools()}
    for q in starts:
        rest = text[q:]
        if not may_open_bare_call(rest):
            continue
        opened = rest.lstrip()
        fence = _BODY_FENCE_OPEN_RE.match(opened)
        if fence:
            opened = opened[fence.end() :]
        squeezed = re.sub(r"\s+", "", opened)
        lead = '{"name":"'
        if (
            squeezed.startswith(lead)
            and squeezed[len(lead) :].split('"', 1)[0] in names
        ):
            if '"' in squeezed[len(lead) :]:
                return q
    return -1


def may_open_bare_call(text: str) -> bool:
    """Whether *text*, the answer so far, may yet turn out to open with a call
    written without tags: a fence or a brace first, and nothing so far that a
    call could not begin with. While this holds nothing of it is shown."""
    if TOOL_CALL_START in text or len(text) > _BARE_CALL_CAP:
        return False
    rest = text.lstrip()
    if not rest:
        return False
    if rest.startswith("`"):
        fence = _BODY_FENCE_OPEN_RE.match(rest)
        if fence is None or rest.rstrip("`").rstrip() == "":
            # "`", "``", "```", "```js" with no line break yet: still a fence
            # being opened, if it is only backticks and a language word.
            return re.fullmatch(r"`{1,3}[\w+.-]*[ \t]*", rest) is not None
        rest = rest[fence.end() :].lstrip()
        if not rest:
            return True
    if not rest.startswith("{"):
        return False
    squeezed = re.sub(r"\s+", "", rest)
    lead = '{"name":"'
    if len(squeezed) < len(lead):
        return lead.startswith(squeezed)
    if not squeezed.startswith(lead):
        return False
    # A name is being or has been written: is it a tool's, or may it become one?
    name = squeezed[len(lead) :].split('"', 1)
    names = [t.name for t in get_registry().list_tools()]
    if len(name) == 1:
        return any(n.startswith(name[0]) for n in names)
    return name[0] in names and _bare_call(text) is None


def open_call_is_whole(text: str) -> bool:
    """Whether the call *text* opens with (from its ``<tool_call>``) already
    holds a whole JSON call, though no closer has come. A stream need not be
    read further: whatever the model writes after it is not the call's."""
    if not text.startswith(TOOL_CALL_START):
        return False
    return _leading_object(text[len(TOOL_CALL_START) :]) is not None


def _unfenced(body: str) -> str:
    """A call's body without a code fence around it."""
    body = _BODY_FENCE_OPEN_RE.sub("", body.strip(), count=1)
    return _BODY_FENCE_CLOSE_RE.sub("", body, count=1).strip()


def open_fence_start(text: str) -> int:
    """Where a code fence opened at the very end of *text* begins, or
    ``len(text)`` when none is. *text* is the words before a tool call: a
    fence opened there was opened for the call (see above), and the reader
    must not be left inside it. A fence that CLOSES a block of the model's
    own (an even number of fence lines) is the model's, and stays."""
    m = _TRAILING_FENCE_RE.search(text)
    if m is None or len(_FENCE_LINE_RE.findall(text)) % 2 == 0:
        return len(text)
    return m.start()


_ARG_PAIR_RE = re.compile(
    r"<arg_key>(.*?)</arg_key>\s*(?:<arg_value>)?(.*?)"
    r"(?:</arg_value>|(?=<arg_key>)|\Z)",
    re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r"[A-Za-z_][\w.-]*")


def _parse_arg_key_form(body: str):
    """``name<arg_key>k</arg_key><arg_value>v</arg_value>…`` -> (name, params).

    The native tool-call form of the GLM-4 and Flint families, which share
    this protocol's ``<tool_call>`` tags (they are special tokens there) but
    not its JSON body. Flint, told to send
    ``{"name": "card_lookup", "params": {"query": …}}``, wrote
    ``card_lookup<arg_key>params</arg_key><arg_value>{"query": "Liliel"}`` —
    the tool's whole parameter object as ONE argument, its closing tag left
    off (2026-11-22). Both are accepted: a value is read up to its closer,
    the next key, or the end; and a single argument named params / arguments
    / args that holds an object IS the parameter object.

    Seen from the same model over 100 questions, and read too: the value
    without its ``<arg_value>`` opener (``…</arg_key>{"query": "hilbert"}``),
    and the bare tool name with no argument at all (a call with no
    parameters — the tool answers what it needs).

    Returns None when the body is not this form.
    """
    head, sep, rest = body.partition("<arg_key>")
    name = head.strip()
    if not _TOOL_NAME_RE.fullmatch(name):
        return None
    if not sep:
        return name, {}
    params: Dict[str, Any] = {}
    for key, value in _ARG_PAIR_RE.findall(sep + rest):
        value = value.strip()
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            pass  # a bare string argument
        params[key.strip()] = value
    if len(params) == 1:
        ((key, value),) = params.items()
        if key in ("params", "arguments", "args") and isinstance(value, dict):
            params = value
    return name, params


def _fit_params(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """A lone argument named params / arguments / args whose value is NOT an
    object, given to a tool where it can mean only one parameter (see
    _lone_parameter), is that parameter:
    ``card_search<arg_key>params</arg_key><arg_value>boat`` means
    ``{"query": "boat"}``. Anything less clear is left as the model wrote it,
    for the tool to refuse."""
    if len(params) != 1:
        return params
    ((key, value),) = params.items()
    if key not in ("params", "arguments", "args") or isinstance(value, dict):
        return params
    lone = _lone_parameter(name)
    if lone is None:
        return params
    return {lone: value}


def _lone_parameter(name: str) -> Optional[str]:
    """The one parameter a value given to tool *name* without a key can only
    mean: the tool's only parameter, or the only one it requires. None when
    *name* is not a tool or the choice would be a guess."""
    tool = get_registry().get(name)
    schema = getattr(tool, "parameters", None) or {}
    properties = schema.get("properties") or {}
    if len(properties) == 1:
        return next(iter(properties))
    required = [r for r in schema.get("required") or [] if r in properties]
    return required[0] if len(required) == 1 else None


# ── The parameters written as a bare value ───────────────────────────
# Qwen 3.8 27B, thinking off, 2026-11-28, twice in 75 answers (the JSON call
# format): the whole answer was
#
#     ```json
#     {"name": "card_lookup", "params": ["Losetany Steppes"]}
#     ```
#
# the card's name given AS the parameters, not under "cards". With no object
# under "params" that was a mention and not a call, and the asker was shown
# the JSON. The value is the tool's one required parameter: there is nothing
# else it could be.
def _bare_value_params(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The parameters of a call that gives a bare value (a list, a string, a
    number) where the object of parameters belongs, when the tool it names
    leaves no doubt which parameter is meant; else None."""
    name = payload.get("name")
    if not isinstance(name, str):
        return None
    for key in ("params", "arguments", "args"):
        value = payload.get(key)
        if isinstance(value, dict):
            return None
        if value is None or value == "" or value == []:
            continue
        lone = _lone_parameter(name)
        if lone is None:
            return None
        if isinstance(value, list) and len(value) > 1 and value[0] == lone:
            # The parameter's name written as the list's first item (Qwen
            # 3.8 27B, 2026-12-02, Kippa's gold C011: ["cards", "To Catch a
            # Spirit"]): a key, not a value, and no card by that name.
            value = value[1:]
        return {lone: value}
    return None


def _with_stray_parameters(
    name: str, payload: Dict[str, Any], params: Dict[str, Any]
) -> Dict[str, Any]:
    """*params*, and beside them any parameter of tool *name* written next to
    the parameters instead of inside them (Qwen 3.8 27B, 2026-12-02, Kippa's
    gold C011: {"name": "card_lookup", "params": ["To Catch a Spirit"],
    "fields": ["game_effects"]}). Only a key the tool declares is taken, and
    never over one the parameters give."""
    tool = get_registry().get(name)
    properties = (getattr(tool, "parameters", None) or {}).get("properties") or {}
    stray = {
        key: value
        for key, value in payload.items()
        if key in properties
        and key not in ("name", "params", "arguments", "args")
        and key not in params
    }
    return {**params, **stray} if stray else params


def has_tool_call(text: str) -> bool:
    """Whether a FINISHED generation contains a tool call. The opener alone
    counts: a model that ends its turn on the call may leave the closer off
    (see _TOOL_CALL_RE)."""
    return TOOL_CALL_START in text


def strip_tool_calls(text: str) -> str:
    """*text* up to its first tool call. What a reader is given when a call
    cannot be run (unreadable, or the loop is out of rounds): the words
    before it, never the markup, nor a code fence opened for the call."""
    start = text.find(TOOL_CALL_START)
    if start == -1:
        return text
    before = text[:start]
    return before[: open_fence_start(before)].rstrip()


# ------------------------------------------------------------------
# Formatting
# ------------------------------------------------------------------
# Under the result read by a tool loop's last round. A call written in that
# round is never run (no generation is left to read its result), and when
# the model wrote nothing before it the answer is empty: on Kippa, 2026-12-02,
# a question that needed three cards and their matchup spent both of its
# calls on the cards, wrote a third in the last round, and came back empty
# on both tries. The model is told before that round that it is the last.
LAST_CALL_NOTE = (
    "That was the last tool call this answer can make: no other call will be "
    "run. Answer now from what you have."
)


def format_tool_result(name: str, result_json: str, last: bool = False) -> str:
    """
    Format a tool result for injection into the conversation.

    ``last``: the round that reads it is the loop's last, where no call can
    be run; the result says so (LAST_CALL_NOTE).

    Returns a string suitable for a follow-up user message.
    """
    text = f"Tool result for {name}: {result_json}"
    return f"{text}\n\n{LAST_CALL_NOTE}" if last else text


def format_tool_instructions(call_format: str = "markup") -> str:
    """
    Generate a system-prompt fragment that teaches the model
    how to use tools and lists all registered tools.

    ``call_format`` is config.tools.call_format: the markup tags, or fenced
    JSON and nothing else (the wording of the latter follows the conventions
    Ouroboros's own JSON prompts are written to: the exact shape, a right and
    a wrong example, one line of reinforcement at the end).

    Returns empty string if no tools are registered.
    """
    registry = get_registry()
    tools = registry.list_tools()
    if not tools:
        return ""

    shape = '{"name": "tool_name", "params": {"key": "value"}}'
    if call_format == "json":
        lines = [
            "## Tool Use",
            "",
            "When you need to look up or calculate data that a tool provides,",
            "reply with a JSON object inside a fenced code block, in this exact format:",
            "",
            "```json",
            shape,
            "```",
            "",
            "✅ CORRECT — the fenced JSON and nothing else.",
            "",
            "❌ WRONG — do not add explanation before or after:",
            "Let me look that up for you:",
            "```json",
            shape,
            "```",
            "",
            "The system will execute the tool and provide the result.",
            "Then use the result to complete your answer.",
            "Only call one tool at a time.",
            "When you call a tool, return ONLY the fenced JSON.",
            "",
        ]
    else:
        lines = [
            "## Tool Use",
            "",
            "When you need to look up or calculate data that a tool provides,",
            "emit a tool call in your response using this exact format:",
            "",
            "```",
            f"{TOOL_CALL_START}{shape}{TOOL_CALL_END}",
            "```",
            "",
            "The system will execute the tool and provide the result.",
            "Then use the result to complete your answer.",
            "Only call one tool at a time.",
            "",
        ]

    # Append the registry's tool descriptions
    lines.append(registry.tools_system_prompt())

    return "\n".join(lines)
