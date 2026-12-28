"""Structural atom featurizer for model output sequences.

Converts raw model output text into a sequence of discrete observation
atoms. The featurizer recognizes structural atoms from multiple model
families:

  - Harmony (GPT-OSS): <|channel|>, <|start|>, <|end|>, <|message|>, <|return|>, <|call|>
  - ChatML (Qwen):     <|im_start|>, <|im_end|>, <think>, </think>
  - Mistral:           [INST], [/INST], </s>, [END], [/END]

Each atom is classified into an observation category. The FSM labeller
in core.fsm_labeller walks the atom stream and emits D/T/C/E labels
based on current phase and family-specific transition rules.

Design: the featurizer operates on text (post-detokenization), not
token IDs. This keeps it decoupled from any specific tokenizer and
usable across model families.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterator


class ObsCategory(str, Enum):
    """Observation categories for structural atoms.

    These are the discrete atom types the FSM labeller observes.
    Kept deliberately coarse — phase decisions depend on sequences of
    these categories, not fine-grained subtypes.
    """

    # Structural markers
    ANGLE_PIPE_OPEN = "APO"  # <|
    ANGLE_PIPE_CLOSE = "APC"  # |>
    ANGLE_OPEN = "AO"  # < (not followed by |)
    ANGLE_CLOSE = "AC"  # > (not preceded by |)
    BRACKET_OPEN = "BO"  # [
    BRACKET_CLOSE = "BC"  # ]
    SLASH = "SL"  # / (inside tags)

    # Known marker words (between delimiters)
    MARKER_CHANNEL = "M_CH"  # channel
    MARKER_START = "M_ST"  # start
    MARKER_END = "M_EN"  # end
    MARKER_MESSAGE = "M_MG"  # message
    MARKER_RETURN = "M_RT"  # return
    MARKER_CALL = "M_CL"  # call
    MARKER_CONSTRAIN = "M_CN"  # constrain
    MARKER_THINK = "M_TK"  # think
    MARKER_IM_START = "M_IS"  # im_start
    MARKER_IM_END = "M_IE"  # im_end
    MARKER_INST = "M_IN"  # INST
    MARKER_END_TAG = "M_ET"  # END, /END, /INST
    # A framing token the family's format spec declares whole (see
    # _learned_framing) that opens rather than closes: a role header such as
    # <｜Assistant｜> or <|assistant|>, the sequence start. Changes no phase.
    MARKER_FRAME = "M_FR"

    # The tags of a family whose reasoning and answer are elements (Kimi K3's
    # <|open|>think<|sep|>), each read whole (_learned_framing).
    THINK_OPEN = "T_OP"
    THINK_CLOSE = "T_CL"
    ANSWER_OPEN = "A_OP"

    # Channel names (after channel marker)
    CHAN_ANALYSIS = "C_AN"  # analysis
    CHAN_FINAL = "C_FI"  # final
    CHAN_TOOL = "C_TL"  # tool, functions

    # Content
    WORD = "W"  # normal text word
    NEWLINE = "NL"  # \n
    WHITESPACE = "WS"  # spaces/tabs (collapsed)
    PUNCTUATION = "PN"  # .,;:!? etc
    NUMBER = "NM"  # numeric content
    CODE_CHAR = "CC"  # braces, parens, equals, etc

    # Boundary
    EOS = "EOS"  # end of sequence


@dataclass(frozen=True, slots=True)
class Atom:
    """A single structural atom with its observation category."""

    text: str
    category: ObsCategory
    offset: int  # character offset in original text
    length: int  # character length in original text


# ── Known marker words ────────────────────────────────────────────────
# Map lowercase marker text to observation category.

_MARKER_WORDS: dict[str, ObsCategory] = {
    "channel": ObsCategory.MARKER_CHANNEL,
    "start": ObsCategory.MARKER_START,
    "end": ObsCategory.MARKER_END,
    "message": ObsCategory.MARKER_MESSAGE,
    "return": ObsCategory.MARKER_RETURN,
    "call": ObsCategory.MARKER_CALL,
    "constrain": ObsCategory.MARKER_CONSTRAIN,
    "think": ObsCategory.MARKER_THINK,
    "im_start": ObsCategory.MARKER_IM_START,
    "im_end": ObsCategory.MARKER_IM_END,
    "inst": ObsCategory.MARKER_INST,
    "/inst": ObsCategory.MARKER_END_TAG,
    "/end": ObsCategory.MARKER_END_TAG,
}

_CHANNEL_NAMES: dict[str, ObsCategory] = {
    "analysis": ObsCategory.CHAN_ANALYSIS,
    "final": ObsCategory.CHAN_FINAL,
    "tool": ObsCategory.CHAN_TOOL,
    "functions": ObsCategory.CHAN_TOOL,
}


def _recipient_form(channel_token: str) -> tuple[str, str]:
    """Split a BARE-TEXT channel token into (word, separator).

    Harmony names its channel with a special token — ``<|channel|>final`` —
    and the atom pattern hands that to us pre-delimited. Muse-Glimmer names
    the same concept as a RECIPIENT in plain text: ``<|start|>assistant
    to=self<|message|>``. There is no ``<|`` to open a marker context, so the
    delimiter-aware recognition below never fires and the channel name is
    just another content word.

    Returns ("", "") for any token carrying ``<|`` (i.e. every family that
    already worked), which is what keeps this a no-op for them.
    """
    tok = (channel_token or "").strip()
    if not tok or "<|" in tok:
        return "", ""
    # Trailing non-word char is the separator; the leading word is the anchor.
    if not tok[-1].isalnum() and tok[:-1].isalnum():
        return tok[:-1].lower(), tok[-1]
    return "", ""


def _at_recipient_head(atoms: list["Atom"]) -> bool:
    """Is the recipient separator sitting at a genuine MESSAGE HEAD?

    ``to=`` is not a special token, so unlike ``<|channel|>`` it can occur in
    ordinary generated code (``call(to=user)``, ``return to==x``). Treating it
    as structural everywhere would label the identifier D and DELETE it from
    written files — the same class of corruption the bare-``<`` note above
    records. So the recipient form only counts where the grammar can actually
    put it: immediately after ``<|start|>ROLE`` , or at the head of the stream
    (our generation prompt ends with ``<|start|>assistant``, so the model's
    first emitted atoms are `` to=self``).
    """
    if len(atoms) <= 2:
        return True
    tail = atoms[-5:]
    if len(tail) < 5:
        return False
    return [a.category for a in tail] == [
        ObsCategory.MARKER_START,
        ObsCategory.ANGLE_PIPE_CLOSE,
        ObsCategory.WORD,  # role, e.g. "assistant"
        ObsCategory.WHITESPACE,
        ObsCategory.WORD,  # the recipient anchor, e.g. "to"
    ]


def _channel_vocab(
    family: str | None,
) -> tuple[dict[str, ObsCategory], str, str, set[str], bool]:
    """(channel names, recipient word, recipient separator, close words,
    inverted-channel flag).

    DERIVED from ``formats/<family>.yaml``, never hardcoded. The channel
    *shape* was already derived (see fsm_labeller._ThinkShape); the channel
    *vocabulary* was not, and that gap is what shipped Muse-Glimmer with
    every completion empty: the FSM starts in DELIM and leaves it only when a
    channel name it recognises is followed by ``<|message|>``. Muse's names
    are "self"/"user", so no transition ever fired and the whole stream —
    reasoning AND the correct answer — was labelled D and discarded.

    Falls back to the Harmony table for unknown/absent families, so callers
    that pass no family behave exactly as before.
    """
    names = dict(_CHANNEL_NAMES)
    if not family:
        return names, "", "", set(), False
    try:
        from formats.registry import load_schema

        s = load_schema(family)
    except Exception:  # noqa: BLE001 — extraction must survive a bad family
        return names, "", "", set(), False
    think = s.thinking
    # INVERTED channel form (gemma-4): <|channel>NAME ... <channel|> — the
    # same opener/name/body/closer grammar as Harmony with the pipe on the
    # inner side of each marker. Derive the channel name from the declared
    # open_tag so the vocabulary stays spec-owned (the Muse lesson above).
    inv_channel = False
    _ot = (think.open_tag or "") if getattr(think, "open_tag", None) else ""
    if think.style == "inline_tags" and _ot.startswith("<|channel>"):
        inv_channel = True
        _nm = _ot.split(">", 1)[1].strip().lower()
        if _nm:
            names[_nm] = ObsCategory.CHAN_ANALYSIS
    if think.channel_name:
        names[think.channel_name.lower()] = ObsCategory.CHAN_ANALYSIS
    if think.content_channel:
        names[think.content_channel.lower()] = ObsCategory.CHAN_FINAL
    word, sep = _recipient_form(think.channel_token)
    # Every terminator the family declares is a phase close, exactly like
    # Harmony's <|end|>. Muse needs BOTH: <|eom|> closes the reasoning message
    # and <|eot|> closes the turn — neither is in _MARKER_WORDS, so without
    # this the turn never resets, `eot` leaks into content as a bare word, and
    # the single_turn seal never fires (the model's post-answer orbit then
    # concatenates onto the real answer).
    closes = {
        (getattr(s.tokens, name, "") or "").strip("<|>").lower()
        for name in ("thinking_close", "msg_close", "gen_stop", "history_close")
    }
    # The REST of the stop set closes a turn just as surely: the extra
    # terminators a family declares, and the opener of a turn the model must
    # not write, when that opener is one pipe token. Flint (and glm4) end an
    # assistant turn ON <|user|>, not on EOS — so a stream that ran past its
    # stop had nothing to close the answer with: `user` leaked into content as
    # a bare word and the model's next self-played answer was concatenated
    # onto the real one (flint onboarding, 2026-11-22: C == "943user944").
    # Only whole `<|word|>` tokens count; an opener like `<|start|>user` is
    # two atoms and is left to the markers it already has.
    _stops = list(getattr(s.tokens, "extra_gen_stops", None) or [])
    for _role in ("user", "system"):
        _rt = (getattr(s, "role_tokens", None) or {}).get(_role)
        if _rt is not None:
            _stops.append(getattr(_rt, "msg_open", "") or "")
    for _tok in _stops:
        _m = re.fullmatch(r"<\|(\w+)\|>", _tok or "")
        if _m:
            closes.add(_m.group(1).lower())
    closes.discard("")
    return names, word, sep, closes - set(_MARKER_WORDS), inv_channel


# A declared framing token is read whole only when it is spelled as a special
# token: <|...|>, the pair the pattern below already treats as structural, or
# <｜...｜> (full-width bars), DeepSeek's and Hunyuan's spelling of it.
# Ordinary text holds neither. A token in plain characters (laguna's
# <assistant>, tekken's and paddleocr's </s>, paddleocr's "Assistant:") is
# also ordinary text a model writes (XML, HTML), so it is never read as
# framing.
_SPECIAL_TOKEN = re.compile(r"<\|[^|\s]+\|>|<｜[^｜\s]+｜>")

#: spec -> (the spec it was derived from, {token: category}, its pattern, the
#: element tags among them)
_FRAMING: dict = {}


def _declared_elements(spec) -> dict:
    """{tag: category} of every element tag the spec's framing is written with,
    for a family whose answer is an element (thinking.content_open); {} for any
    other. A tag is several tokens around an ordinary word ("think",
    "response"), so it is known whole or not at all: read a piece at a time,
    the word would be the answer's or the reasoning's.

    The tags that close something, and a user's or system's message opener,
    are MARKER_END, by _learned_framing's own rule; the assistant's header is
    MARKER_FRAME."""
    from formats.schema import ELEMENT_TAG

    t, tokens, roles = spec.thinking, spec.tokens, spec.role_tokens or {}
    if not t.content_open:
        return {}
    ends = [tokens.msg_close]
    ends += [rt.msg_close for rt in roles.values()]
    ends += [rt.msg_open for role, rt in roles.items() if role in ("user", "system")]
    header = tokens.msg_open + spec.roles["assistant"] + tokens.msg_content
    found = {tag: ObsCategory.MARKER_FRAME for tag in ELEMENT_TAG.findall(header)}
    found |= {
        tag: ObsCategory.MARKER_END
        for text in ends
        for tag in ELEMENT_TAG.findall(text)
    }
    found[t.open_tag] = ObsCategory.THINK_OPEN
    found[t.close_tag] = ObsCategory.THINK_CLOSE
    found[t.content_open] = ObsCategory.ANSWER_OPEN
    return found


_CONTROL = re.compile(r"<\|\w+\|>")


def _unfinished_tag_at(text: str, tags: tuple) -> int:
    """Where ``text`` ends inside one of ``tags``, its first token written and
    not its last; len(text) when it does not. A stream is read while it is
    being written, and a tag of several tokens takes as many steps: read
    between two of them, its word would be shown as text and taken back."""
    if tags:
        near = max(0, len(text) - max(map(len, tags)))
        for found in _CONTROL.finditer(text, near):
            rest = text[found.start() :]
            if any(tag != rest and tag.startswith(rest) for tag in tags):
                return found.start()
    return len(text)


def _learned_framing(family: str | None, recognised: set) -> tuple[dict, object, tuple]:
    """The framing tokens ``family``'s format spec declares that the pattern
    below cannot read, each mapped to the one atom it becomes, a pattern that
    finds them (None when there are none), and those of them that are element
    tags, of several tokens each (_declared_elements).

    DATA THE SPEC DECLARES, never a family's name: every token its framing is
    written with (tokens.*, extra_gen_stops, each role's role_tokens) that is
    spelled as a special token (_SPECIAL_TOKEN) and is not already read
    (an ASCII <|word|> whose word is a marker, a close word or a channel
    name, ``recognised``). What closes a turn becomes MARKER_END, a phase
    close like Harmony's <|end|>: the end tokens, every message closer, and
    a user or system turn's opener, by the rule _channel_vocab states for
    the one-pipe-token stops. Every other opener (the assistant's header, the
    sequence start) becomes MARKER_FRAME, framing that changes no phase.

    Until 2026-12-14 a stream carrying such a token returned it as content:
    deepseek4 / deepseek41 / hunyuan3 their header and end token whole
    (<｜Assistant｜>answer<｜end▁of▁sentence｜>), glm4 / glm5 / flint
    "assistantanswer"."""
    if not family:
        return {}, None, ()
    try:
        from formats.registry import load_schema

        spec = load_schema(family)
    except Exception:  # noqa: BLE001 — extraction must survive a bad family
        return {}, None, ()
    cached = _FRAMING.get(family)
    if cached is not None and cached[0] is spec:
        return cached[1:]
    tokens = spec.tokens
    roles = spec.role_tokens or {}
    closers = [
        tokens.thinking_close,
        tokens.msg_close,
        tokens.gen_stop,
        tokens.history_close,
        *(tokens.extra_gen_stops or []),
        *(rt.msg_close for rt in roles.values()),
        *(rt.msg_open for role, rt in roles.items() if role in ("user", "system")),
    ]
    openers = [tokens.bos] + [
        rt.msg_open for role, rt in roles.items() if role not in ("user", "system")
    ]
    learned: dict = {}
    for category, declared in (
        (ObsCategory.MARKER_FRAME, openers),
        (ObsCategory.MARKER_END, closers),
    ):
        for token in declared:
            token = (token or "").strip()
            if not _SPECIAL_TOKEN.fullmatch(token):
                continue
            if token.startswith("<|") and token[2:-2].lower() in recognised:
                continue
            learned[token] = category
    elements = _declared_elements(spec)
    learned.update(elements)
    pattern = (
        re.compile(
            "|".join(re.escape(t) for t in sorted(learned, key=len, reverse=True))
        )
        if learned
        else None
    )
    _FRAMING[family] = (spec, learned, pattern, tuple(elements))
    return learned, pattern, tuple(elements)


def _scan(text: str, learned_pattern) -> "Iterator[tuple[str, str, int]]":
    """(kind, text, offset) of every atom of ``text``: a learned framing token
    whole (kind "learned"), the pattern below between them."""
    pos = 0
    if learned_pattern is not None:
        for found in learned_pattern.finditer(text):
            for m in _ATOM_PATTERN.finditer(text, pos, found.start()):
                yield m.lastgroup, m.group(), m.start()
            yield "learned", found.group(), found.start()
            pos = found.end()
    for m in _ATOM_PATTERN.finditer(text, pos):
        yield m.lastgroup, m.group(), m.start()


# ── Tokenization regex ────────────────────────────────────────────────
# Splits text into structural atoms. Order matters — more specific
# patterns must come before general ones.

_ATOM_PATTERN = re.compile(
    r"""
    (?P<angle_pipe_open><\|)        |  # <| (Harmony/ChatML opener)
    (?P<angle_pipe_close>\|>)       |  # |> (Harmony/ChatML closer)
    (?P<bracket_open>\[)            |  # [ (Mistral opener)
    (?P<bracket_close>\])           |  # ] (Mistral closer)
    (?P<angle_slash></(?=\w))       |  # </ (closing tag start, e.g. </think>)
    (?P<angle_open><(?!\|))         |  # < not followed by |
    (?P<angle_close>(?<!\|)>)       |  # > not preceded by |
    (?P<slash>/)                    |  # standalone /
    (?P<newline>\n)                 |  # newline
    (?P<whitespace>[ \t]+)          |  # whitespace (collapsed)
    (?P<number>\d+(?:\.\d+)?)       |  # numbers
    (?P<punctuation>[.,;:!?])       |  # common punctuation
    (?P<code_char>[{}()\[\]=+\-*&^%$@~`\\|]) |  # code characters
    (?P<word>\w+)                   |  # word (letters, digits, underscore)
    (?P<other>.)                       # anything else
    """,
    re.VERBOSE,
)


def featurize(text: str, family: str | None = None) -> list[Atom]:
    """Convert raw model output text into a sequence of structural atoms.

    Marker words are only classified as markers when they appear inside
    a structural delimiter context. The recognition is delimiter-aware:

      - Inside ``<|...|>`` (Harmony) or ``<...>`` (ChatML), lowercase
        marker words like ``start``, ``end``, ``message``, ``channel``,
        ``return``, ``call``, ``think`` are valid — these are how the
        respective grammars name their structural tokens.
      - Inside ``[...]`` (Mistral), ONLY case-sensitive uppercase
        ``INST`` / ``END`` are recognized. Lowercase identifiers
        ``[start]`` / ``[end]`` / ``[message]`` etc. pass through as
        content. This is required because Python and JSON commonly
        contain expressions like ``tokens[start:]``, ``state[message]``,
        ``arr[end]`` — and Mistral's actual markers are uppercase.
      - Outside any delimiter, every word is content.

    The bare word ``return`` in Python code is classified as a regular
    WORD; only ``<|return|>`` is MARKER_RETURN.

    Channel names are family-derived (see ``_channel_vocab``). Families whose
    channel is a RECIPIENT in plain text (``to=self``) rather than a special
    token (``<|channel|>analysis``) are recognised through the same
    ``after_channel_marker`` path, set by the recipient separator instead of
    by ``<|channel|>``.

    Args:
        text: Raw model output (before any delimiter stripping).
        family: Format family driving the channel vocabulary. ``None`` keeps
            the Harmony table — the historical behaviour for every caller.

    Returns:
        List of Atom objects, each with a text span and observation category.
    """
    chan_names, recip_word, recip_sep, close_words, inv_channel = _channel_vocab(family)
    learned, learned_pattern, element_tags = _learned_framing(
        family, set(_MARKER_WORDS) | close_words | set(chan_names)
    )
    atoms: list[Atom] = []
    # Track which delimiter opened the current marker context.
    # The trigger matters because Mistral's bracket-delimited markers
    # ([INST], [/INST], [END], [/END]) use uppercase identifiers, while
    # Harmony's angle-pipe markers (<|start|>, <|end|>, <|message|>...)
    # and ChatML's angle-bracket markers (<think>, </think>) use
    # lowercase. Conflating these into one bool caused lowercase
    # identifiers in brackets — `tokens[start:]`, `state[message]`,
    # `arr[end]` — to be misclassified as Mistral markers and stripped
    # as structural by the FSM. The 17b challenge run hit this on
    # `tokens[start:]` and stalled an entire mission on a "fix" that
    # the model wrote correctly but LLMVP corrupted before it reached
    # disk.
    #
    # State values:
    #   None         — outside any marker context
    #   "angle_pipe" — last opener was <|, lowercase markers valid
    #   "angle"      — last opener was < or </, lowercase markers valid
    #   "bracket"    — last opener was [, ONLY uppercase Mistral
    #                  markers (INST/END) valid; lowercase passes
    #                  through as content
    marker_context: str | None = None
    # Track whether we just closed a <|channel|> sequence, so the
    # next word can be recognized as a channel name (e.g. "final").
    after_channel_marker = False

    # a tag still being written is framing already (see _unfinished_tag_at)
    whole = _unfinished_tag_at(text, element_tags)
    for kind, raw, offset in _scan(text[:whole], learned_pattern):
        length = len(raw)

        if kind == "learned":
            # A whole framing token the spec declares (_learned_framing).
            cat = learned[raw]
            marker_context = None
            after_channel_marker = False
        elif kind == "angle_pipe_open":
            cat = ObsCategory.ANGLE_PIPE_OPEN
            marker_context = "angle_pipe"
        elif kind == "angle_pipe_close":
            cat = ObsCategory.ANGLE_PIPE_CLOSE
            # Check if we just closed a <|channel|> — next word is a channel name
            if len(atoms) >= 2 and atoms[-1].category == ObsCategory.MARKER_CHANNEL:
                after_channel_marker = True
            marker_context = None
        elif kind == "bracket_open":
            cat = ObsCategory.BRACKET_OPEN
            marker_context = "bracket"  # Mistral [INST] / [END] style
        elif kind == "bracket_close":
            cat = ObsCategory.BRACKET_CLOSE
            marker_context = None
        elif kind == "angle_slash":
            cat = ObsCategory.ANGLE_OPEN
            marker_context = "angle"  # </think> style
        elif kind == "angle_open":
            cat = ObsCategory.ANGLE_OPEN
            marker_context = "angle"  # <think> style
        elif kind == "angle_close":
            cat = ObsCategory.ANGLE_CLOSE
            # Inverted-channel opener (gemma): '>' completing <|channel> puts
            # the stream one word before the channel name, exactly like
            # Harmony's '|>' completing <|channel|>.
            if (
                inv_channel
                and atoms
                and atoms[-1].category == ObsCategory.MARKER_CHANNEL
            ):
                after_channel_marker = True
            marker_context = None
        elif kind == "slash":
            cat = ObsCategory.SLASH
            # Don't reset context — slash can appear inside markers like [/INST]
        elif kind == "newline":
            cat = ObsCategory.NEWLINE
            marker_context = None  # Newline breaks marker context
        elif kind == "whitespace":
            cat = ObsCategory.WHITESPACE
            # Don't reset — whitespace between <| and marker word is ok
            # e.g. <| channel |> shouldn't happen but be safe
        elif kind == "number":
            cat = ObsCategory.NUMBER
            marker_context = None
        elif kind == "punctuation":
            cat = ObsCategory.PUNCTUATION
            marker_context = None
        elif kind == "code_char":
            cat = ObsCategory.CODE_CHAR
            marker_context = None
            # Recipient form (`to=`): the separator plays the structural role
            # <|channel|> plays for Harmony, so the NEXT word is a channel
            # name. Anchored on the preceding word so a bare `=` in code is
            # untouched, and never set for families with a `<|`-delimited
            # channel token (recip_sep is "" for them).
            if (
                recip_sep
                and raw == recip_sep
                and atoms
                and atoms[-1].text.lower() == recip_word
                and _at_recipient_head(atoms)
            ):
                after_channel_marker = True
        elif kind == "word":
            lower = raw.lower()
            cat = ObsCategory.WORD  # default — most words are content

            if marker_context == "bracket":
                # Strict uppercase recognition for Mistral. Lowercase
                # identifiers like 'start', 'end', 'return', 'message'
                # appearing in `arr[start:]` / `state[message]` etc.
                # are content, not markers. If Mistral's grammar ever
                # changes to accept lowercase, this is the line to
                # update.
                if raw == "INST":
                    cat = ObsCategory.MARKER_INST
                elif raw == "END":
                    cat = ObsCategory.MARKER_END_TAG
                elif raw == "THINK":
                    # Mistral / Tekken Magistral-style [THINK] / [/THINK]
                    # — uppercase between brackets, just like INST / END.
                    cat = ObsCategory.MARKER_THINK
            elif marker_context == "angle_pipe":
                # Genuine Harmony delimiter territory (<|start|> <|end|>
                # <|message|> <|channel|> ...): full marker + channel lookup.
                if lower in _MARKER_WORDS:
                    cat = _MARKER_WORDS[lower]
                elif lower in close_words:
                    # Family-declared terminator (<|eom|> / <|eot|>) — a phase
                    # close, same role as Harmony's <|end|>.
                    cat = ObsCategory.MARKER_END
                elif lower in chan_names:
                    cat = chan_names[lower]
            elif marker_context == "angle":
                # Inverted-channel CLOSER (gemma): '<' + 'channel' + '|>'.
                # Recognised ONLY as the exact contiguous trigram — the '<'
                # must touch the word (no `x < channel`) and the very next
                # characters must be '|>' (checked by lookahead) — so bare
                # comparisons in generated code stay content. This is the
                # same caution as the bare-'<' rule below; see the
                # module-top corruption note.
                if (
                    inv_channel
                    and lower == "channel"
                    and atoms
                    and atoms[-1].category == ObsCategory.ANGLE_OPEN
                    and atoms[-1].offset + atoms[-1].length == offset
                    and text[offset + length : offset + length + 2] == "|>"
                ):
                    cat = ObsCategory.MARKER_CHANNEL
                # Bare '<' / '</': the ONLY marker that legitimately uses a bare
                # angle bracket is the ChatML inline tag <think>/</think>. The
                # Harmony pipe-markers (start/end/message/return/channel/call/
                # constrain) REQUIRE '<|'. A bare '<' before one of those words
                # is a comparison in generated code — `x < end`, `if k < start:`
                # — NOT a delimiter. Tagging it structural made the FSM strip/
                # truncate valid code before it reached disk (e.g. a B+tree
                # range method: `start <= key < end`). See the module-top
                # corruption note.
                if lower == "think":
                    cat = ObsCategory.MARKER_THINK
            elif after_channel_marker and lower in chan_names:
                # Channel name right after <|channel|> (Harmony: "final",
                # "analysis") or after the recipient separator (Muse: "self",
                # "user").
                cat = chan_names[lower]

            marker_context = None
            after_channel_marker = False
        else:
            cat = ObsCategory.PUNCTUATION  # fallback for 'other'
            marker_context = None

        atoms.append(Atom(text=raw, category=cat, offset=offset, length=length))

    if whole < len(text):
        atoms.append(
            Atom(text[whole:], ObsCategory.MARKER_FRAME, whole, len(text) - whole)
        )

    # Append EOS marker
    atoms.append(
        Atom(
            text="",
            category=ObsCategory.EOS,
            offset=len(text),
            length=0,
        )
    )

    return atoms
